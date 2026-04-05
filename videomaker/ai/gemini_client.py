"""Google Gemini AI provider."""

from __future__ import annotations

import io
import json
from pathlib import Path

from videomaker.ai.base import (
    AIClient,
    BatchVisionResponse,
    MusicSelectionAdvice,
    TimelineBuildAdvice,
    VisionResponse,
)
from videomaker.ai.prompts import (
    DESCRIBE_BATCH_SYSTEM,
    DESCRIBE_IMAGE_SYSTEM,
    MUSIC_SELECTION_SYSTEM,
    QUERY_TO_SEARCH_SYSTEM,
    TIMELINE_EDIT_SYSTEM,
    TIMELINE_SECTION_SYSTEM,
)


def _parse_vision_response(data: dict) -> VisionResponse:
    return VisionResponse(
        description=data.get("description", ""),
        tags=data.get("tags", []),
        subjects=data.get("subjects", ""),
        action=data.get("action", ""),
        emotion=data.get("emotion", ""),
        location=data.get("location", ""),
        lighting=data.get("lighting", ""),
        energy=float(data.get("energy", 0.5)),
    )


class GeminiClient(AIClient):
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model

    async def _call_text(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        from google.genai import types

        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
            ),
        )
        return response.text

    async def _call_vision(
        self, system: str, image_bytes: bytes, mime_type: str, prompt: str, max_tokens: int = 1024
    ) -> str:
        from google.genai import types

        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        types.Part.from_text(text=prompt),
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
            ),
        )
        return response.text

    async def describe_image(self, image_path: Path, context: str = "") -> VisionResponse:
        image_bytes = image_path.read_bytes()
        mime = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        prompt = "Analyze this video frame."
        if context:
            prompt += f" Context: {context}"

        text = await self._call_vision(DESCRIBE_IMAGE_SYSTEM, image_bytes, mime, prompt)
        return _parse_vision_response(json.loads(text))

    async def describe_image_batch(
        self, image_paths: list[Path], context: str = ""
    ) -> BatchVisionResponse:
        from videomaker.ai.grid import create_grid_image

        grid, _, _ = create_grid_image(image_paths)
        buffer = io.BytesIO()
        grid.save(buffer, format="JPEG", quality=85)

        prompt = f"This grid contains {len(image_paths)} numbered keyframes. Analyze each one."
        if context:
            prompt += f" Context: {context}"

        text = await self._call_vision(
            DESCRIBE_BATCH_SYSTEM, buffer.getvalue(), "image/jpeg", prompt, max_tokens=4096
        )
        data = json.loads(text)
        clips = [_parse_vision_response(c) for c in data.get("clips", [])]
        while len(clips) < len(image_paths):
            clips.append(VisionResponse())
        return BatchVisionResponse(clips=clips)

    async def query_to_search(self, user_query: str, available_tags: list[str]) -> dict:
        text = await self._call_text(
            QUERY_TO_SEARCH_SYSTEM.format(available_tags=", ".join(available_tags)),
            user_query,
            max_tokens=512,
        )
        return json.loads(text)

    async def suggest_timeline_edits(
        self, user_instruction: str, current_timeline: str, audio_info: str
    ) -> str:
        return await self._call_text(
            TIMELINE_EDIT_SYSTEM.format(current_timeline=current_timeline, audio_info=audio_info),
            user_instruction,
            max_tokens=2048,
        )

    async def advise_music_selection(
        self,
        reference_description: str,
        track_descriptions: list[str],
        target_duration: float,
    ) -> MusicSelectionAdvice:
        tracks_text = "\n".join(f"Track {i}: {desc}" for i, desc in enumerate(track_descriptions))
        text = await self._call_text(
            MUSIC_SELECTION_SYSTEM.format(
                reference_description=reference_description,
                target_duration=target_duration,
                track_descriptions=tracks_text,
            ),
            "Select the best music for this video.",
            max_tokens=1024,
        )
        data = json.loads(text)
        return MusicSelectionAdvice(
            recommended_track_index=data.get("recommended_track_index", 0),
            reasoning=data.get("reasoning", ""),
            suggested_start_offset=data.get("suggested_start_offset", 0.0),
            mood_description=data.get("mood_description", ""),
            energy_arc_description=data.get("energy_arc_description", ""),
        )

    async def advise_timeline_section(
        self,
        section_description: str,
        available_clips: list[dict],
        audio_segment_description: str,
        reference_style: str,
    ) -> TimelineBuildAdvice:
        clips_text = json.dumps(available_clips[:30], indent=1)
        text = await self._call_text(
            TIMELINE_SECTION_SYSTEM.format(
                section_description=section_description,
                reference_style=reference_style,
                audio_segment=audio_segment_description,
                available_clips=clips_text,
            ),
            "Make creative decisions for this section.",
            max_tokens=1024,
        )
        data = json.loads(text)
        return TimelineBuildAdvice(
            clip_ids=data.get("clip_ids", []),
            reasoning=data.get("reasoning", ""),
            cut_style=data.get("cut_style", ""),
            transition_suggestions=data.get("transition_suggestions", []),
            pacing_notes=data.get("pacing_notes", ""),
        )
