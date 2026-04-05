"""Scene detection and keyframe extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scenedetect import ContentDetector, SceneManager, open_video


@dataclass
class DetectedScene:
    start_time: float
    end_time: float
    duration: float
    scene_score: float
    avg_brightness: float
    motion_score: float


def detect_scenes(video_path: Path, threshold: float = 27.0) -> list[DetectedScene]:
    """Detect scenes in a video file using content-based detection."""
    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video)

    scene_list = scene_manager.get_scene_list()
    if not scene_list:
        # If no cuts detected, treat entire video as one scene
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        return [DetectedScene(
            start_time=0.0,
            end_time=duration,
            duration=duration,
            scene_score=0.0,
            avg_brightness=0.0,
            motion_score=0.0,
        )]

    scenes = []
    for start, end in scene_list:
        start_sec = start.get_seconds()
        end_sec = end.get_seconds()
        scenes.append(DetectedScene(
            start_time=start_sec,
            end_time=end_sec,
            duration=end_sec - start_sec,
            scene_score=0.0,
            avg_brightness=0.0,
            motion_score=0.0,
        ))

    return scenes


def extract_keyframe(video_path: Path, timestamp: float, output_path: Path) -> Path:
    """Extract a single frame at a given timestamp."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError(f"Failed to extract frame at {timestamp}s from {video_path}")

    cv2.imwrite(str(output_path), frame)
    return output_path


def compute_scene_metrics(video_path: Path, start_time: float, end_time: float) -> dict:
    """Compute brightness and motion metrics for a scene segment."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)

    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)

    brightnesses = []
    prev_frame = None
    motion_scores = []

    # Sample up to 10 frames from the scene
    duration = end_time - start_time
    sample_interval = max(1, int(duration * fps / 10))
    frame_idx = 0

    while cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 < end_time:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightnesses.append(float(np.mean(gray)))

            if prev_frame is not None:
                diff = cv2.absdiff(prev_frame, gray)
                motion_scores.append(float(np.mean(diff)))
            prev_frame = gray

        frame_idx += 1

    cap.release()

    return {
        "avg_brightness": float(np.mean(brightnesses)) if brightnesses else 0.0,
        "motion_score": float(np.mean(motion_scores)) if motion_scores else 0.0,
    }
