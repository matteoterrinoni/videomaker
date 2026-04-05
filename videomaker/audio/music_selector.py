"""Music selection and fitting — choose and arrange tracks to match target duration and mood."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np

from videomaker.audio.analysis import AudioAnalysis, AudioSegment, analyze_audio


@dataclass
class MoodProfile:
    """Mood/energy profile for a time range — used to compare reference vs music."""
    energy_curve: list[float] = field(default_factory=list)
    avg_energy: float = 0.0
    energy_variance: float = 0.0
    bpm: float = 0.0
    has_buildup: bool = False
    has_drop: bool = False
    mood_arc: str = ""  # e.g. "calm→build→peak→calm"


@dataclass
class MusicFitResult:
    """How a track (or portion) fits the target."""
    track_path: Path = Path()
    analysis: AudioAnalysis | None = None
    start_offset: float = 0.0  # where to start in the track
    end_offset: float = 0.0  # where to end
    used_duration: float = 0.0
    mood_similarity: float = 0.0  # 0-1, how well the mood matches
    timeline_start: float = 0.0  # where this goes on the final timeline
    timeline_end: float = 0.0
    crossfade_in: float = 0.0  # seconds of crossfade from previous track
    crossfade_out: float = 0.0  # seconds of crossfade into next track


def extract_mood_profile(analysis: AudioAnalysis, start: float = 0, end: float = -1) -> MoodProfile:
    """Extract a mood profile from an audio analysis within a time range."""
    if end < 0:
        end = analysis.duration

    # Get energy values in range
    energies = []
    for t, e in zip(analysis.energy_times, analysis.energy_curve):
        if start <= t <= end:
            energies.append(e)

    if not energies:
        return MoodProfile()

    arr = np.array(energies)

    # Detect buildup: sustained energy increase
    has_buildup = False
    has_drop = False
    if len(arr) > 20:
        # Split into quarters and check energy trend
        quarters = np.array_split(arr, 4)
        quarter_means = [float(np.mean(q)) for q in quarters]
        # Buildup: energy increases across at least 2 consecutive quarters
        for i in range(len(quarter_means) - 1):
            if quarter_means[i + 1] > quarter_means[i] * 1.3:
                has_buildup = True
        # Drop: sudden energy increase > 2x
        for i in range(len(quarter_means) - 1):
            if quarter_means[i + 1] > quarter_means[i] * 2.0:
                has_drop = True

    # Build mood arc string
    if len(arr) > 10:
        thirds = np.array_split(arr, 3)
        labels = []
        for t in thirds:
            m = float(np.mean(t))
            if m > 0.7:
                labels.append("peak")
            elif m > 0.4:
                labels.append("mid")
            else:
                labels.append("calm")
        mood_arc = "→".join(labels)
    else:
        mood_arc = "flat"

    return MoodProfile(
        energy_curve=energies,
        avg_energy=float(np.mean(arr)),
        energy_variance=float(np.var(arr)),
        bpm=analysis.beats.bpm,
        has_buildup=has_buildup,
        has_drop=has_drop,
        mood_arc=mood_arc,
    )


def compute_mood_similarity(profile_a: MoodProfile, profile_b: MoodProfile) -> float:
    """Compare two mood profiles. Returns 0-1 similarity score."""
    score = 0.0
    weights_total = 0.0

    # Energy level similarity (weight: 3)
    energy_diff = abs(profile_a.avg_energy - profile_b.avg_energy)
    score += (1.0 - min(energy_diff, 1.0)) * 3.0
    weights_total += 3.0

    # Energy variance similarity (weight: 2) — both dynamic or both flat
    var_diff = abs(profile_a.energy_variance - profile_b.energy_variance)
    score += (1.0 - min(var_diff * 5, 1.0)) * 2.0
    weights_total += 2.0

    # BPM similarity (weight: 2)
    if profile_a.bpm > 0 and profile_b.bpm > 0:
        bpm_ratio = min(profile_a.bpm, profile_b.bpm) / max(profile_a.bpm, profile_b.bpm)
        score += bpm_ratio * 2.0
    weights_total += 2.0

    # Structural similarity (weight: 2) — buildup/drop matching
    if profile_a.has_buildup == profile_b.has_buildup:
        score += 1.0
    if profile_a.has_drop == profile_b.has_drop:
        score += 1.0
    weights_total += 2.0

    # Energy curve shape similarity via correlation (weight: 3)
    if len(profile_a.energy_curve) > 5 and len(profile_b.energy_curve) > 5:
        # Resample both to same length for comparison
        target_len = 50
        a_resampled = np.interp(
            np.linspace(0, 1, target_len),
            np.linspace(0, 1, len(profile_a.energy_curve)),
            profile_a.energy_curve,
        )
        b_resampled = np.interp(
            np.linspace(0, 1, target_len),
            np.linspace(0, 1, len(profile_b.energy_curve)),
            profile_b.energy_curve,
        )
        correlation = float(np.corrcoef(a_resampled, b_resampled)[0, 1])
        # Map correlation from [-1, 1] to [0, 1]
        score += ((correlation + 1) / 2) * 3.0
    weights_total += 3.0

    return score / weights_total if weights_total > 0 else 0.0


def select_and_fit_music(
    track_analyses: list[tuple[Path, AudioAnalysis]],
    reference_profile: MoodProfile,
    target_duration: float,
    crossfade_duration: float = 2.0,
) -> list[MusicFitResult]:
    """Select and arrange music tracks to fill the target duration, matching the reference mood.

    Strategy:
    1. Score each track (and portions of long tracks) against the reference mood
    2. Pick the best-fitting track/portion for each section of the target duration
    3. If one track covers the whole duration, use it (with trimming to end on a beat)
    4. If multiple tracks needed, arrange with crossfades

    Returns ordered list of MusicFitResult describing the final audio arrangement.
    """
    if not track_analyses:
        return []

    # Score every track's overall fit
    scored_tracks: list[tuple[float, Path, AudioAnalysis]] = []
    for path, analysis in track_analyses:
        track_profile = extract_mood_profile(analysis)
        similarity = compute_mood_similarity(reference_profile, track_profile)
        scored_tracks.append((similarity, path, analysis))

    scored_tracks.sort(key=lambda x: x[0], reverse=True)

    results = []
    remaining_duration = target_duration
    timeline_pos = 0.0

    # Strategy A: single track covers everything
    best_score, best_path, best_analysis = scored_tracks[0]
    if best_analysis.duration >= target_duration * 0.9:
        # Find best starting point — align energy arcs
        fit = _find_best_portion(best_analysis, reference_profile, target_duration)
        results.append(MusicFitResult(
            track_path=best_path,
            analysis=best_analysis,
            start_offset=fit["start"],
            end_offset=fit["end"],
            used_duration=fit["end"] - fit["start"],
            mood_similarity=best_score,
            timeline_start=0.0,
            timeline_end=fit["end"] - fit["start"],
            crossfade_in=0.0,
            crossfade_out=0.0,
        ))
        return results

    # Strategy B: multiple tracks with crossfades
    used_tracks = set()
    for score, path, analysis in scored_tracks:
        if remaining_duration <= 0:
            break
        if path in used_tracks:
            continue

        used_duration = min(analysis.duration, remaining_duration + crossfade_duration)

        # Find best portion of this track
        fit = _find_best_portion(analysis, reference_profile, used_duration)
        actual_duration = fit["end"] - fit["start"]

        cf_in = crossfade_duration if timeline_pos > 0 else 0.0
        effective_start = timeline_pos - cf_in

        results.append(MusicFitResult(
            track_path=path,
            analysis=analysis,
            start_offset=fit["start"],
            end_offset=fit["end"],
            used_duration=actual_duration,
            mood_similarity=score,
            timeline_start=max(0, effective_start),
            timeline_end=effective_start + actual_duration,
            crossfade_in=cf_in,
            crossfade_out=0.0,
        ))

        # Set crossfade_out on previous track
        if len(results) > 1:
            results[-2].crossfade_out = cf_in

        used_tracks.add(path)
        timeline_pos += actual_duration - cf_in
        remaining_duration -= actual_duration - cf_in

    return results


def _find_best_portion(
    analysis: AudioAnalysis,
    reference_profile: MoodProfile,
    target_duration: float,
) -> dict:
    """Find the best starting point in a track to match the reference mood arc."""
    if analysis.duration <= target_duration:
        return {"start": 0.0, "end": analysis.duration}

    best_start = 0.0
    best_score = -1.0
    step = max(1.0, target_duration / 10)  # check every ~10% of target

    t = 0.0
    while t + target_duration <= analysis.duration:
        portion_profile = extract_mood_profile(analysis, t, t + target_duration)
        score = compute_mood_similarity(reference_profile, portion_profile)
        if score > best_score:
            best_score = score
            best_start = t
        t += step

    end = best_start + target_duration

    # Snap end to nearest beat for clean cut
    beat_times = analysis.beats.times
    if beat_times:
        nearest_beat = min(beat_times, key=lambda b: abs(b - end))
        if abs(nearest_beat - end) < 2.0:  # snap if within 2 seconds
            end = nearest_beat

    return {"start": best_start, "end": end}
