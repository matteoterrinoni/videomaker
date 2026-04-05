"""Audio analysis using librosa — beat tracking, energy, structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np


@dataclass
class BeatInfo:
    times: list[float] = field(default_factory=list)  # beat timestamps in seconds
    bpm: float = 0.0


@dataclass
class AudioSegment:
    """A segment of audio with energy/mood characteristics."""
    start_time: float = 0.0
    end_time: float = 0.0
    avg_energy: float = 0.0
    peak_energy: float = 0.0
    label: str = ""  # e.g. "intro", "buildup", "drop", "verse", "outro"


@dataclass
class AudioAnalysis:
    duration: float = 0.0
    sample_rate: int = 22050
    beats: BeatInfo = field(default_factory=BeatInfo)
    energy_curve: list[float] = field(default_factory=list)  # energy per frame
    energy_times: list[float] = field(default_factory=list)  # timestamps for energy values
    segments: list[AudioSegment] = field(default_factory=list)
    onsets: list[float] = field(default_factory=list)  # onset timestamps


def analyze_audio(audio_path: Path) -> AudioAnalysis:
    """Full audio analysis: beats, energy, structure."""
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)

    # Beat tracking
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    bpm = float(tempo) if np.isscalar(tempo) else float(tempo[0])

    # Energy curve (RMS)
    rms = librosa.feature.rms(y=y)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr).tolist()
    rms_normalized = (rms / (rms.max() + 1e-8)).tolist()

    # Onset detection
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr).tolist()

    # Structural segmentation using energy-based approach
    segments = _detect_segments(rms_normalized, rms_times, duration)

    return AudioAnalysis(
        duration=duration,
        sample_rate=sr,
        beats=BeatInfo(times=beat_times, bpm=bpm),
        energy_curve=rms_normalized,
        energy_times=rms_times,
        segments=segments,
        onsets=onset_times,
    )


def _detect_segments(
    energy: list[float], times: list[float], duration: float
) -> list[AudioSegment]:
    """Simple energy-based segmentation."""
    if not energy:
        return []

    arr = np.array(energy)
    # Smooth energy curve
    kernel_size = min(50, len(arr) // 4)
    if kernel_size > 0:
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(arr, kernel, mode="same")
    else:
        smoothed = arr

    # Find segments by energy thresholds
    mean_energy = float(np.mean(smoothed))
    high_threshold = mean_energy * 1.5
    low_threshold = mean_energy * 0.5

    segments = []
    current_start = 0.0
    current_label = _energy_label(smoothed[0], high_threshold, low_threshold)

    for i in range(1, len(smoothed)):
        label = _energy_label(smoothed[i], high_threshold, low_threshold)
        if label != current_label:
            t = times[i] if i < len(times) else duration
            seg_energy = smoothed[max(0, i - 10) : i]
            segments.append(AudioSegment(
                start_time=current_start,
                end_time=t,
                avg_energy=float(np.mean(seg_energy)) if len(seg_energy) > 0 else 0.0,
                peak_energy=float(np.max(seg_energy)) if len(seg_energy) > 0 else 0.0,
                label=current_label,
            ))
            current_start = t
            current_label = label

    # Final segment
    segments.append(AudioSegment(
        start_time=current_start,
        end_time=duration,
        avg_energy=float(np.mean(smoothed[-10:])),
        peak_energy=float(np.max(smoothed[-10:])),
        label=current_label,
    ))

    # Merge very short segments (< 2 seconds)
    merged = []
    for seg in segments:
        if merged and (seg.end_time - seg.start_time) < 2.0:
            merged[-1].end_time = seg.end_time
        else:
            merged.append(seg)

    return merged


def _energy_label(value: float, high: float, low: float) -> str:
    if value >= high:
        return "high_energy"
    elif value <= low:
        return "low_energy"
    return "medium_energy"


def get_beats_in_range(analysis: AudioAnalysis, start: float, end: float) -> list[float]:
    """Get beat timestamps within a time range."""
    return [t for t in analysis.beats.times if start <= t <= end]


def get_energy_at_time(analysis: AudioAnalysis, time: float) -> float:
    """Get the energy level at a specific timestamp."""
    if not analysis.energy_times:
        return 0.0
    idx = np.searchsorted(analysis.energy_times, time)
    idx = min(idx, len(analysis.energy_curve) - 1)
    return analysis.energy_curve[idx]
