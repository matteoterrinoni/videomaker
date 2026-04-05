"""Reference video analysis — extract editing style, mood arc, and section structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from videomaker.audio.analysis import AudioAnalysis, analyze_audio
from videomaker.audio.music_selector import MoodProfile, extract_mood_profile
from videomaker.ingest.scenes import DetectedScene, compute_scene_metrics, detect_scenes


@dataclass
class EditingStyle:
    """Editing characteristics extracted from a reference video."""
    avg_cut_duration: float = 0.0  # average scene length in seconds
    min_cut_duration: float = 0.0
    max_cut_duration: float = 0.0
    cut_duration_variance: float = 0.0
    cuts_per_minute: float = 0.0
    # How cut pacing varies through the video (normalized 0-1 timeline)
    pacing_curve: list[float] = field(default_factory=list)


@dataclass
class ReferenceSection:
    """A section of the reference video with its own style/mood."""
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    avg_cut_duration: float = 0.0  # editing pace in this section
    energy: float = 0.0
    mood: str = ""  # from AI or inferred from metrics
    scenes: list[DetectedScene] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    # AI-enriched fields (populated if AI is available)
    description: str = ""
    emotion: str = ""
    subjects: str = ""


@dataclass
class ReferenceAnalysis:
    """Complete analysis of a reference video."""
    duration: float = 0.0
    total_scenes: int = 0
    editing_style: EditingStyle = field(default_factory=EditingStyle)
    mood_profile: MoodProfile = field(default_factory=MoodProfile)
    sections: list[ReferenceSection] = field(default_factory=list)
    audio_analysis: AudioAnalysis | None = None
    # Per-scene data for matching
    scenes: list[DetectedScene] = field(default_factory=list)


def analyze_reference(
    video_path: Path,
    scene_threshold: float = 27.0,
    num_sections: int = 0,
) -> ReferenceAnalysis:
    """Analyze a reference video to extract editing style, mood arc, and sections.

    Args:
        video_path: Path to reference video
        scene_threshold: Sensitivity for scene detection
        num_sections: Number of sections to divide into (0 = auto based on duration)
    """
    # Scene detection
    scenes = detect_scenes(video_path, threshold=scene_threshold)

    # Get video duration
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = total_frames / fps if fps > 0 else 0
    cap.release()

    # Compute scene metrics
    for scene in scenes:
        metrics = compute_scene_metrics(str(video_path), scene.start_time, scene.end_time)
        scene.avg_brightness = metrics["avg_brightness"]
        scene.motion_score = metrics["motion_score"]

    # Editing style
    editing_style = _extract_editing_style(scenes, duration)

    # Try to extract audio for mood profile
    audio_analysis = None
    mood_profile = MoodProfile()
    try:
        audio_analysis = analyze_audio(video_path)
        mood_profile = extract_mood_profile(audio_analysis)
    except Exception:
        # Reference might not have audio, or format not supported
        # Fall back to visual energy as mood proxy
        mood_profile = _visual_mood_profile(scenes, duration)

    # Divide into sections
    if num_sections <= 0:
        # Auto: roughly one section per 15-30 seconds
        num_sections = max(2, int(duration / 20))

    sections = _build_sections(scenes, duration, num_sections)

    return ReferenceAnalysis(
        duration=duration,
        total_scenes=len(scenes),
        editing_style=editing_style,
        mood_profile=mood_profile,
        sections=sections,
        audio_analysis=audio_analysis,
        scenes=scenes,
    )


def _extract_editing_style(scenes: list[DetectedScene], duration: float) -> EditingStyle:
    """Extract editing pace and rhythm from scene data."""
    if not scenes:
        return EditingStyle()

    durations = [s.duration for s in scenes]
    arr = np.array(durations)

    # Pacing curve: how cut frequency changes through the video
    # Divide timeline into 20 bins, count cuts per bin
    num_bins = 20
    bin_size = duration / num_bins
    pacing = []
    for i in range(num_bins):
        bin_start = i * bin_size
        bin_end = (i + 1) * bin_size
        cuts_in_bin = sum(
            1 for s in scenes
            if bin_start <= s.start_time < bin_end
        )
        pacing.append(cuts_in_bin / bin_size * 60)  # cuts per minute

    # Normalize pacing curve to 0-1
    max_pace = max(pacing) if pacing else 1
    pacing_normalized = [p / max_pace for p in pacing] if max_pace > 0 else pacing

    return EditingStyle(
        avg_cut_duration=float(np.mean(arr)),
        min_cut_duration=float(np.min(arr)),
        max_cut_duration=float(np.max(arr)),
        cut_duration_variance=float(np.var(arr)),
        cuts_per_minute=len(scenes) / (duration / 60) if duration > 0 else 0,
        pacing_curve=pacing_normalized,
    )


def _visual_mood_profile(scenes: list[DetectedScene], duration: float) -> MoodProfile:
    """Build a mood profile from visual metrics when audio is unavailable."""
    if not scenes:
        return MoodProfile()

    # Use motion scores as energy proxy
    energy_curve = []
    for scene in scenes:
        # Repeat the scene's motion score for its duration (normalized)
        num_samples = max(1, int(scene.duration * 2))  # 2 samples per second
        energy_curve.extend([scene.motion_score] * num_samples)

    # Normalize
    arr = np.array(energy_curve)
    if arr.max() > 0:
        arr = arr / arr.max()

    return MoodProfile(
        energy_curve=arr.tolist(),
        avg_energy=float(np.mean(arr)),
        energy_variance=float(np.var(arr)),
        bpm=0.0,
        mood_arc="visual",
    )


def _build_sections(
    scenes: list[DetectedScene],
    duration: float,
    num_sections: int,
) -> list[ReferenceSection]:
    """Divide the reference into sections based on scene boundaries and timing."""
    if not scenes:
        return []

    section_duration = duration / num_sections
    sections = []

    for i in range(num_sections):
        start = i * section_duration
        end = (i + 1) * section_duration if i < num_sections - 1 else duration

        # Find scenes that fall in this section
        section_scenes = [
            s for s in scenes
            if s.start_time < end and s.end_time > start
        ]

        avg_cut = (
            np.mean([s.duration for s in section_scenes])
            if section_scenes else section_duration
        )
        avg_motion = (
            np.mean([s.motion_score for s in section_scenes])
            if section_scenes else 0.0
        )

        # Infer energy from motion + cut pace
        energy = min(1.0, float(avg_motion) / 30.0 + (1.0 / max(avg_cut, 0.5)) / 10.0)

        sections.append(ReferenceSection(
            start_time=start,
            end_time=end,
            duration=end - start,
            avg_cut_duration=float(avg_cut),
            energy=energy,
            scenes=section_scenes,
        ))

    return sections
