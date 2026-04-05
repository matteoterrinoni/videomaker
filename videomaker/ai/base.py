"""Abstract base for AI providers."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class VisionResponse:
    description: str = ""
    tags: list[str] = field(default_factory=list)
    subjects: str = ""
    action: str = ""
    emotion: str = ""
    location: str = ""
    lighting: str = ""
    energy: float = 0.5


@dataclass
class BatchVisionResponse:
    """Response for a batch of images analyzed in a single call."""
    clips: list[VisionResponse] = field(default_factory=list)


@dataclass
class MusicSelectionAdvice:
    """AI reasoning about which music fits best."""
    recommended_track_index: int = 0
    reasoning: str = ""
    suggested_start_offset: float = 0.0
    mood_description: str = ""
    energy_arc_description: str = ""


@dataclass
class TimelineBuildAdvice:
    """AI creative direction for building a timeline section."""
    clip_ids: list[int] = field(default_factory=list)
    reasoning: str = ""
    cut_style: str = ""  # "fast_cuts", "slow_holds", "rhythmic", "building"
    transition_suggestions: list[str] = field(default_factory=list)
    pacing_notes: str = ""


class AIClient(abc.ABC):
    """Base class for AI providers. AI is a core requirement — all providers must
    implement the full interface."""

    @abc.abstractmethod
    async def describe_image(self, image_path: Path, context: str = "") -> VisionResponse:
        """Analyze a keyframe image and return structured metadata."""

    @abc.abstractmethod
    async def describe_image_batch(
        self, image_paths: list[Path], context: str = ""
    ) -> BatchVisionResponse:
        """Analyze multiple keyframes in a single call using a grid image.

        The implementation should compose images into a grid and ask the AI
        to describe each cell. This reduces API calls by ~6x.
        """

    @abc.abstractmethod
    async def query_to_search(self, user_query: str, available_tags: list[str]) -> dict:
        """Translate a natural language query into search parameters."""

    @abc.abstractmethod
    async def suggest_timeline_edits(
        self, user_instruction: str, current_timeline: str, audio_info: str
    ) -> str:
        """Given a user instruction, suggest timeline modifications as structured JSON."""

    @abc.abstractmethod
    async def advise_music_selection(
        self,
        reference_description: str,
        track_descriptions: list[str],
        target_duration: float,
    ) -> MusicSelectionAdvice:
        """Advise on which music track best fits the reference mood and why."""

    @abc.abstractmethod
    async def advise_timeline_section(
        self,
        section_description: str,
        available_clips: list[dict],
        audio_segment_description: str,
        reference_style: str,
    ) -> TimelineBuildAdvice:
        """Creative direction for a timeline section: which clips, what style."""
