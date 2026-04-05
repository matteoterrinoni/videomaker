"""Interactive editing session — chat-based timeline refinement.

Holds all context in memory: reference analysis, footage metadata, audio analysis,
current timeline state. The user talks in natural language to refine the result.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from videomaker.ai.base import AIClient
from videomaker.analysis.reference import ReferenceAnalysis
from videomaker.audio.analysis import AudioAnalysis
from videomaker.db import ClipDatabase
from videomaker.search.clip_search import ClipSearchEngine, SearchQuery
from videomaker.timeline.builder import Timeline, TimelineClip

console = Console()


@dataclass
class SessionState:
    """All context needed for interactive editing."""
    project_dir: Path = Path()
    timeline: Timeline = field(default_factory=Timeline)
    reference: ReferenceAnalysis | None = None
    audio_analyses: list[AudioAnalysis] = field(default_factory=list)
    db: ClipDatabase | None = None
    search_engine: ClipSearchEngine | None = None
    ai_client: AIClient | None = None

    # Conversation history for AI context
    chat_history: list[dict] = field(default_factory=list)

    def build_context_prompt(self) -> str:
        """Build a context string describing the current state for the AI."""
        parts = []

        # Timeline state
        parts.append("## Current Timeline")
        parts.append(self.timeline.to_summary())

        # Reference info
        if self.reference:
            parts.append(f"\n## Reference Video")
            parts.append(f"Duration: {self.reference.duration:.1f}s")
            parts.append(f"Scenes: {self.reference.total_scenes}")
            parts.append(f"Avg cut: {self.reference.editing_style.avg_cut_duration:.1f}s")
            parts.append(f"Mood arc: {self.reference.mood_profile.mood_arc}")
            for i, sec in enumerate(self.reference.sections):
                desc = sec.description or sec.emotion or f"energy={sec.energy:.1f}"
                parts.append(f"  Section {i+1} [{sec.start_time:.1f}-{sec.end_time:.1f}s]: {desc}")

        # Audio info
        if self.audio_analyses:
            parts.append(f"\n## Audio")
            for i, aa in enumerate(self.audio_analyses):
                parts.append(f"Track {i+1}: {aa.duration:.1f}s, {aa.beats.bpm:.0f} BPM, "
                             f"{len(aa.segments)} segments")

        # Clip database summary
        if self.db:
            all_clips = self.db.get_all_clips()
            enriched = [c for c in all_clips if c.description]
            all_tags = set()
            for c in all_clips:
                for t in c.tags.split(","):
                    if t.strip():
                        all_tags.add(t.strip())

            parts.append(f"\n## Available Footage")
            parts.append(f"Total clips: {len(all_clips)}")
            parts.append(f"AI-described: {len(enriched)}")
            if all_tags:
                parts.append(f"Tags: {', '.join(sorted(all_tags)[:30])}")

        return "\n".join(parts)


EDIT_SYSTEM_PROMPT = """You are a professional video editor AI assistant. The user is refining a video timeline interactively.

You have access to the current state of the project (timeline, reference, audio, footage).
When the user asks for changes, respond with a JSON object describing the action(s) to take.

Available actions:
- {"action": "search", "query": "...", "count": N} — search for clips matching a description
- {"action": "insert", "clip_id": N, "at": "MM:SS" or beat_number, "duration": seconds}
- {"action": "insert_sequence", "query": "...", "at": "MM:SS", "count": N, "cut_on_beats": true, "clip_duration": seconds}
- {"action": "remove", "at": "MM:SS"} — remove clip at that position
- {"action": "replace", "at": "MM:SS", "query": "..."} — replace clip at position with a different one
- {"action": "move", "from": "MM:SS", "to": "MM:SS"}
- {"action": "info"} — just provide information, no changes
- {"action": "reorder_section", "from": "MM:SS", "to": "MM:SS", "style": "faster"|"slower"|"shuffle"}

You can return multiple actions as a JSON array.

IMPORTANT: Always respond with EXACTLY this format:
{"message": "your human-readable explanation", "actions": [...]}

The "message" is shown to the user. The "actions" are executed by the system."""


class InteractiveSession:
    """Chat-based timeline editing session."""

    def __init__(self, state: SessionState):
        self.state = state

    async def handle_message(self, user_message: str) -> str:
        """Process a user message and return a response."""
        self.state.chat_history.append({"role": "user", "content": user_message})

        if self.state.ai_client is None:
            return self._handle_offline(user_message)

        # Build full context for the AI
        context = self.state.build_context_prompt()
        full_messages = self._build_ai_messages(context, user_message)

        # Get AI response
        response_text = await self.state.ai_client.suggest_timeline_edits(
            user_message, context, self._audio_summary()
        )

        # Parse and execute actions
        try:
            response = json.loads(response_text)
            message = response.get("message", "")
            actions = response.get("actions", [])

            results = []
            for action in actions:
                result = self._execute_action(action)
                results.append(result)

            self.state.chat_history.append({"role": "assistant", "content": message})

            # Format response
            output = message
            if results:
                output += "\n" + "\n".join(results)

            return output

        except (json.JSONDecodeError, KeyError) as e:
            # AI returned non-JSON — treat as informational
            self.state.chat_history.append({"role": "assistant", "content": response_text})
            return response_text

    def _execute_action(self, action: dict) -> str:
        """Execute a single timeline action."""
        action_type = action.get("action", "")

        if action_type == "search":
            return self._action_search(action)
        elif action_type == "insert":
            return self._action_insert(action)
        elif action_type == "insert_sequence":
            return self._action_insert_sequence(action)
        elif action_type == "remove":
            return self._action_remove(action)
        elif action_type == "replace":
            return self._action_replace(action)
        elif action_type == "info":
            return ""
        else:
            return f"⊘ Unknown action: {action_type}"

    def _action_search(self, action: dict) -> str:
        """Search for clips and display results."""
        if not self.state.search_engine:
            return "⊘ Search engine not available"

        query = SearchQuery(
            text_query=action.get("query", ""),
            count=action.get("count", 5),
        )
        results = self.state.search_engine.search(query)

        if not results:
            return "⊘ No matching clips found"

        lines = [f"Found {len(results)} clips:"]
        for i, r in enumerate(results, 1):
            desc = r.clip.description[:50] or f"tags: {r.clip.tags[:30]}"
            lines.append(f"  {i}. clip#{r.clip.id} [{r.clip.start_time:.1f}-{r.clip.end_time:.1f}s] "
                        f"({r.combined_score:.2f}) {desc}")
        return "\n".join(lines)

    def _action_insert(self, action: dict) -> str:
        """Insert a single clip at a position."""
        clip_id = action.get("clip_id")
        at = self._parse_time(action.get("at", "0:00"))
        duration = action.get("duration")

        if not self.state.db:
            return "⊘ Database not available"

        clip = self.state.db.get_clip(clip_id)
        if not clip:
            return f"⊘ Clip #{clip_id} not found"

        clip_duration = duration or clip.duration
        tc = TimelineClip(
            clip_id=clip.id,
            source_file=clip.source_file,
            timeline_start=at,
            timeline_end=at + clip_duration,
            source_start=clip.start_time,
            source_end=min(clip.start_time + clip_duration, clip.end_time),
        )
        self.state.timeline.add_clip(tc)
        return f"✓ Inserted clip#{clip_id} at {self._format_time(at)} ({clip_duration:.1f}s)"

    def _action_insert_sequence(self, action: dict) -> str:
        """Insert a sequence of clips matching a query, cut on beats."""
        if not self.state.search_engine:
            return "⊘ Search engine not available"

        query_text = action.get("query", "")
        at = self._parse_time(action.get("at", "0:00"))
        count = action.get("count", 4)
        clip_duration = action.get("clip_duration", 0.5)
        cut_on_beats = action.get("cut_on_beats", True)

        # Search for clips
        query = SearchQuery(text_query=query_text, count=count * 2)
        results = self.state.search_engine.search(query)

        if not results:
            return f"⊘ No clips found matching '{query_text}'"

        # Get beats near the insertion point if beat-syncing
        if cut_on_beats and self.state.audio_analyses:
            beats = self.state.audio_analyses[0].beats.times
            nearby_beats = [b for b in beats if b >= at][:count + 1]
        else:
            nearby_beats = [at + i * clip_duration for i in range(count + 1)]

        inserted = 0
        for i in range(min(count, len(results), len(nearby_beats) - 1)):
            clip = results[i].clip
            beat_start = nearby_beats[i]
            beat_end = nearby_beats[i + 1] if i + 1 < len(nearby_beats) else beat_start + clip_duration
            dur = beat_end - beat_start

            tc = TimelineClip(
                clip_id=clip.id,
                source_file=clip.source_file,
                timeline_start=beat_start,
                timeline_end=beat_end,
                source_start=clip.start_time,
                source_end=min(clip.start_time + dur, clip.end_time),
            )
            self.state.timeline.add_clip(tc)
            inserted += 1

        end_time = nearby_beats[min(inserted, len(nearby_beats) - 1)]
        return (f"✓ Inserted {inserted} clips from {self._format_time(at)} "
                f"to {self._format_time(end_time)}, synced to beats")

    def _action_remove(self, action: dict) -> str:
        """Remove clip at a timeline position."""
        at = self._parse_time(action.get("at", "0:00"))
        clip = self.state.timeline.get_clip_at(at)
        if not clip:
            return f"⊘ No clip at {self._format_time(at)}"

        self.state.timeline.remove_clip(clip.clip_id)
        return f"✓ Removed clip#{clip.clip_id} from {self._format_time(at)}"

    def _action_replace(self, action: dict) -> str:
        """Replace clip at position with one matching query."""
        at = self._parse_time(action.get("at", "0:00"))
        query_text = action.get("query", "")

        existing = self.state.timeline.get_clip_at(at)
        if not existing:
            return f"⊘ No clip at {self._format_time(at)}"

        if not self.state.search_engine:
            return "⊘ Search engine not available"

        query = SearchQuery(text_query=query_text, count=3)
        results = self.state.search_engine.search(query)
        if not results:
            return f"⊘ No clips found matching '{query_text}'"

        # Pick first result that's different from current
        new_clip = None
        for r in results:
            if r.clip.id != existing.clip_id:
                new_clip = r.clip
                break
        if not new_clip:
            new_clip = results[0].clip

        # Keep same timeline position, replace source
        duration = existing.timeline_end - existing.timeline_start
        existing.clip_id = new_clip.id
        existing.source_file = new_clip.source_file
        existing.source_start = new_clip.start_time
        existing.source_end = min(new_clip.start_time + duration, new_clip.end_time)

        return (f"✓ Replaced with clip#{new_clip.id} at {self._format_time(at)}: "
                f"{new_clip.description[:40] or new_clip.tags[:30]}")

    def _handle_offline(self, message: str) -> str:
        """Handle messages without AI — basic command parsing."""
        msg = message.lower().strip()

        if msg.startswith("show") or msg.startswith("status"):
            return self.state.timeline.to_summary()
        elif msg.startswith("search "):
            query_text = message[7:].strip()
            return self._action_search({"query": query_text, "count": 5})
        else:
            return ("AI provider not configured. Available commands:\n"
                    "  show — display current timeline\n"
                    "  search <query> — search for clips\n"
                    "\nFor natural language editing, configure an AI provider with --ai-provider")

    def _audio_summary(self) -> str:
        """Build audio summary for AI context."""
        if not self.state.audio_analyses:
            return "No audio tracks loaded."
        parts = []
        for i, aa in enumerate(self.state.audio_analyses):
            parts.append(f"Track {i+1}: {aa.duration:.1f}s, {aa.beats.bpm:.0f} BPM")
            for seg in aa.segments:
                parts.append(f"  {seg.start_time:.1f}-{seg.end_time:.1f}s: {seg.label} "
                           f"(energy={seg.avg_energy:.2f})")
        return "\n".join(parts)

    def _build_ai_messages(self, context: str, user_message: str) -> list[dict]:
        """Build conversation messages for AI call."""
        messages = [{"role": "system", "content": EDIT_SYSTEM_PROMPT + "\n\n" + context}]
        # Include recent chat history for continuity
        for msg in self.state.chat_history[-10:]:
            messages.append(msg)
        return messages

    @staticmethod
    def _parse_time(time_str: str) -> float:
        """Parse MM:SS or seconds into float seconds."""
        if isinstance(time_str, (int, float)):
            return float(time_str)
        time_str = str(time_str).strip()
        if ":" in time_str:
            parts = time_str.split(":")
            if len(parts) == 2:
                return int(parts[0]) * 60 + float(parts[1])
            elif len(parts) == 3:
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return float(time_str)

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format seconds as MM:SS."""
        m = int(seconds) // 60
        s = seconds - m * 60
        return f"{m}:{s:05.2f}"
