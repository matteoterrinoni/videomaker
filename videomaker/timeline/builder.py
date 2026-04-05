"""Timeline builder — reference drives duration, music fits reference, clips match both."""

from __future__ import annotations

from dataclasses import dataclass, field

from videomaker.analysis.reference import ReferenceAnalysis, ReferenceSection
from videomaker.audio.analysis import AudioAnalysis, get_beats_in_range
from videomaker.audio.music_selector import MusicFitResult
from videomaker.db import ClipRecord
from videomaker.search.clip_search import ClipSearchEngine, SearchQuery


@dataclass
class TimelineClip:
    """A clip placed on the timeline."""
    clip_id: int
    source_file: str
    timeline_start: float  # position on timeline in seconds
    timeline_end: float
    source_start: float  # in/out points in source
    source_end: float
    track: int = 1
    transition_in: str = "cut"
    transition_out: str = "cut"


@dataclass
class TimelineAudioClip:
    """An audio clip on the timeline."""
    source_file: str
    timeline_start: float
    timeline_end: float
    source_start: float
    source_end: float
    track: int = 1
    crossfade_in: float = 0.0
    crossfade_out: float = 0.0


@dataclass
class Timeline:
    clips: list[TimelineClip] = field(default_factory=list)
    audio_clips: list[TimelineAudioClip] = field(default_factory=list)
    duration: float = 0.0
    fps: float = 24.0

    def add_clip(self, clip: TimelineClip) -> None:
        self.clips.append(clip)
        self.duration = max(self.duration, clip.timeline_end)

    def add_audio_clip(self, clip: TimelineAudioClip) -> None:
        self.audio_clips.append(clip)
        self.duration = max(self.duration, clip.timeline_end)

    def insert_clip_at(self, clip: TimelineClip) -> None:
        """Insert a clip, shifting existing clips if needed."""
        clip_duration = clip.timeline_end - clip.timeline_start
        # Shift clips that start at or after the insertion point
        for existing in self.clips:
            if existing.timeline_start >= clip.timeline_start:
                existing.timeline_start += clip_duration
                existing.timeline_end += clip_duration
        self.clips.append(clip)
        self.clips.sort(key=lambda c: c.timeline_start)
        self.duration = max(c.timeline_end for c in self.clips) if self.clips else 0.0

    def remove_clip(self, clip_id: int) -> TimelineClip | None:
        for i, clip in enumerate(self.clips):
            if clip.clip_id == clip_id:
                return self.clips.pop(i)
        return None

    def get_clip_at(self, time: float) -> TimelineClip | None:
        for clip in self.clips:
            if clip.timeline_start <= time <= clip.timeline_end:
                return clip
        return None

    def to_summary(self) -> str:
        """Text summary for AI context."""
        lines = [f"Timeline: {self.duration:.1f}s, {len(self.clips)} video clips, "
                 f"{len(self.audio_clips)} audio clips, {self.fps} fps"]
        lines.append("\nVideo:")
        for c in sorted(self.clips, key=lambda x: x.timeline_start):
            lines.append(
                f"  [{c.timeline_start:.1f}-{c.timeline_end:.1f}s] "
                f"clip#{c.clip_id} ({c.transition_in}) from {c.source_file}"
            )
        lines.append("\nAudio:")
        for a in sorted(self.audio_clips, key=lambda x: x.timeline_start):
            cf = ""
            if a.crossfade_in > 0:
                cf += f" crossfade_in={a.crossfade_in:.1f}s"
            if a.crossfade_out > 0:
                cf += f" crossfade_out={a.crossfade_out:.1f}s"
            lines.append(
                f"  [{a.timeline_start:.1f}-{a.timeline_end:.1f}s] {a.source_file}{cf}"
            )
        return "\n".join(lines)


class TimelineBuilder:
    """Build a timeline where:
    - Reference video defines the target duration and section structure
    - Music is selected and fitted to match the reference mood/duration
    - Footage clips are selected to match reference style, cut on music beats
    """

    def __init__(
        self,
        search_engine: ClipSearchEngine,
        reference: ReferenceAnalysis,
        music_fits: list[MusicFitResult],
        music_analyses: dict[str, AudioAnalysis],
        target_duration: float | None = None,
        fps: float = 24.0,
    ):
        self.search = search_engine
        self.reference = reference
        self.music_fits = music_fits
        self.music_analyses = music_analyses
        self.target_duration = target_duration or reference.duration
        self.fps = fps

    def build(self) -> Timeline:
        """Build the full timeline."""
        timeline = Timeline(fps=self.fps)

        # 1. Place audio clips from music selection
        self._place_audio(timeline)

        # 2. Build a combined beat map from all placed audio
        beat_map = self._build_beat_map()

        # 3. For each reference section, find matching footage and place on beats
        self._place_video_clips(timeline, beat_map)

        return timeline

    def _place_audio(self, timeline: Timeline) -> None:
        """Place music tracks on the audio timeline with crossfades."""
        for i, fit in enumerate(self.music_fits):
            timeline.add_audio_clip(TimelineAudioClip(
                source_file=str(fit.track_path),
                timeline_start=fit.timeline_start,
                timeline_end=fit.timeline_end,
                source_start=fit.start_offset,
                source_end=fit.end_offset,
                track=i + 1,
                crossfade_in=fit.crossfade_in,
                crossfade_out=fit.crossfade_out,
            ))

    def _build_beat_map(self) -> list[float]:
        """Combine beats from all placed audio clips into a single sorted list."""
        all_beats: list[float] = []

        for fit in self.music_fits:
            analysis = fit.analysis
            if not analysis:
                continue

            # Get beats within the used portion of this track
            for beat_time in analysis.beats.times:
                if fit.start_offset <= beat_time <= fit.end_offset:
                    # Map beat time from track space to timeline space
                    timeline_beat = fit.timeline_start + (beat_time - fit.start_offset)
                    if 0 <= timeline_beat <= self.target_duration:
                        all_beats.append(timeline_beat)

        all_beats.sort()

        # Remove duplicates (beats from crossfade overlap)
        if all_beats:
            deduped = [all_beats[0]]
            for b in all_beats[1:]:
                if b - deduped[-1] > 0.05:  # 50ms tolerance
                    deduped.append(b)
            return deduped

        return all_beats

    def _place_video_clips(self, timeline: Timeline, beat_map: list[float]) -> None:
        """Place video clips section by section, matching reference style."""
        if not beat_map:
            return

        used_clip_ids: set[int] = set()

        for section in self.reference.sections:
            # Scale section times to target duration
            ref_duration = self.reference.duration
            scale = self.target_duration / ref_duration if ref_duration > 0 else 1.0
            section_start = section.start_time * scale
            section_end = section.end_time * scale

            # Get beats in this section
            section_beats = [b for b in beat_map if section_start <= b < section_end]
            if not section_beats:
                continue

            # Determine cut rhythm from reference editing style for this section
            # Reference avg_cut_duration tells us how often to cut
            # Scale it but also factor in pacing curve
            ref_cut_duration = section.avg_cut_duration
            if ref_cut_duration <= 0:
                ref_cut_duration = self.reference.editing_style.avg_cut_duration

            # Find how many beats roughly match the reference cut duration
            avg_beat_interval = (
                (section_beats[-1] - section_beats[0]) / len(section_beats)
                if len(section_beats) > 1 else 1.0
            )
            beats_per_cut = max(1, round(ref_cut_duration / avg_beat_interval))

            # Build search query from reference section
            query = SearchQuery(count=max(3, len(section_beats) // beats_per_cut + 1))

            if section.energy > 0.6:
                query.min_energy = 0.4
            elif section.energy < 0.3:
                query.max_energy = 0.5

            if section.tags:
                query.tags = section.tags[:3]
            if section.emotion:
                query.emotion = section.emotion
            if section.description:
                query.text_query = section.description

            # Search for matching clips
            results = self.search.search(query)
            if not results:
                continue

            # Filter out already-used clips (prefer variety)
            available = [r for r in results if r.clip.id not in used_clip_ids]
            if not available:
                available = results  # reuse if we must

            # Place clips on beats
            result_idx = 0
            i = 0
            while i < len(section_beats):
                cut_start = section_beats[i]
                cut_end_idx = min(i + beats_per_cut, len(section_beats) - 1)
                cut_end = (
                    section_beats[cut_end_idx]
                    if cut_end_idx < len(section_beats)
                    else section_end
                )
                # Ensure minimum duration
                if cut_end - cut_start < 0.2:
                    i += beats_per_cut
                    continue

                clip_result = available[result_idx % len(available)]
                clip = clip_result.clip
                clip_duration = cut_end - cut_start

                # Use portion of source that fits
                source_start = clip.start_time
                source_end = min(clip.start_time + clip_duration, clip.end_time)

                timeline.add_clip(TimelineClip(
                    clip_id=clip.id,
                    source_file=clip.source_file,
                    timeline_start=cut_start,
                    timeline_end=cut_end,
                    source_start=source_start,
                    source_end=source_end,
                ))

                used_clip_ids.add(clip.id)
                result_idx += 1
                i += beats_per_cut
