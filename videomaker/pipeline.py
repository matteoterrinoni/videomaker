"""Core pipeline — orchestrates ingest, analysis, search, and timeline building.

AI is a core requirement. Every creative decision is AI-assisted.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.console import Console

from videomaker.ai import create_ai_client
from videomaker.ai.base import AIClient
from videomaker.analysis.embeddings import CLIPEmbedder
from videomaker.analysis.enrichment import enrich_all_clips
from videomaker.analysis.reference import ReferenceAnalysis, analyze_reference
from videomaker.audio.analysis import analyze_audio, AudioAnalysis
from videomaker.audio.music_selector import (
    MusicFitResult,
    extract_mood_profile,
    select_and_fit_music,
)
from videomaker.config import AppSettings, ProjectConfig
from videomaker.db import ClipDatabase, ClipRecord
from videomaker.ingest.proxy import generate_all_proxies
from videomaker.ingest.scenes import compute_scene_metrics, detect_scenes, extract_keyframe
from videomaker.search.clip_search import ClipSearchEngine
from videomaker.search.vector_store import VectorStore
from videomaker.session import InteractiveSession, SessionState
from videomaker.timeline.builder import Timeline, TimelineBuilder
from videomaker.timeline.davinci import export_fcpxml, export_via_resolve_api

console = Console()


class Pipeline:
    def __init__(self, project_dir: Path, settings: AppSettings | None = None):
        self.project_dir = project_dir
        self.settings = settings or AppSettings()
        self.project = ProjectConfig.load(project_dir)
        self.project.resolve_paths(project_dir)

        self.db = ClipDatabase(self.project.db_path)
        self.embedder: CLIPEmbedder | None = None
        self.vector_store: VectorStore | None = None
        self.search_engine: ClipSearchEngine | None = None
        self.ai_client: AIClient | None = None
        self.audio_analyses: list[AudioAnalysis] = []
        self.reference: ReferenceAnalysis | None = None
        self.music_fits: list[MusicFitResult] = []
        self.timeline: Timeline | None = None

    def _ensure_ai(self) -> AIClient:
        """AI is required — fail fast if not configured."""
        if not self.ai_client:
            self.ai_client = create_ai_client(self.settings.ai)
        if not self.ai_client:
            raise RuntimeError(
                "AI provider is required. Set --ai-provider and --ai-key.\n"
                "Supported providers: claude, openai, gemini"
            )
        return self.ai_client

    def ingest(self) -> int:
        """Phase 1: Generate proxies, detect scenes, extract keyframes."""
        console.print("[bold]Phase 1: Ingest[/bold]")

        console.print("  Generating proxies...")
        pairs = generate_all_proxies(
            self.project.footage_dir,
            self.project.proxy_dir,
            self.settings.proxy,
        )
        console.print(f"  ✓ {len(pairs)} proxy files ready")

        console.print("  Detecting scenes...")
        total_clips = 0
        keyframes_dir = self.project_dir / "keyframes"

        for source, proxy in pairs:
            scenes = detect_scenes(proxy, threshold=self.settings.scene_threshold)

            for i, scene in enumerate(scenes):
                metrics = compute_scene_metrics(
                    str(proxy), scene.start_time, scene.end_time
                )

                midpoint = (scene.start_time + scene.end_time) / 2
                kf_path = keyframes_dir / f"{source.stem}_scene{i:04d}.jpg"
                extract_keyframe(proxy, midpoint, kf_path)

                clip = ClipRecord(
                    source_file=str(source),
                    proxy_file=str(proxy),
                    start_time=scene.start_time,
                    end_time=scene.end_time,
                    duration=scene.duration,
                    keyframe_path=str(kf_path),
                    scene_score=scene.scene_score,
                    avg_brightness=metrics["avg_brightness"],
                    motion_score=metrics["motion_score"],
                )
                self.db.insert_clip(clip)
                total_clips += 1

        console.print(f"  ✓ {total_clips} clips extracted from {len(pairs)} files")
        return total_clips

    def compute_embeddings(self) -> int:
        """Phase 2a: Generate CLIP embeddings (offline, GPU-accelerated)."""
        console.print("[bold]Phase 2a: CLIP Embeddings[/bold]")

        self._ensure_embedder()

        clips = self.db.get_all_clips()
        clips_to_embed = [c for c in clips if not self.vector_store.has_embedding(c.id)]

        if not clips_to_embed:
            console.print("  ✓ All clips already have embeddings")
            return 0

        keyframe_paths = [Path(c.keyframe_path) for c in clips_to_embed]
        clip_ids = [c.id for c in clips_to_embed]

        console.print(f"  Embedding {len(clips_to_embed)} keyframes...")
        embeddings = self.embedder.embed_images_batch(keyframe_paths)
        self.vector_store.add_embeddings_batch(clip_ids, embeddings)

        for cid in clip_ids:
            self.db.update_clip(cid, has_embedding=True)

        console.print(f"  ✓ {len(clips_to_embed)} embeddings generated")
        return len(clips_to_embed)

    def enrich(self) -> int:
        """Phase 2b: AI enrichment — batch processing with keyframe grids.

        Groups keyframes into grids (default 6 per image) and sends one API call
        per grid. For 600 clips, this means ~100 API calls instead of 600.
        """
        console.print("[bold]Phase 2b: AI Enrichment[/bold]")
        ai = self._ensure_ai()

        batch_size = self.settings.ai.batch_size
        concurrency = self.settings.ai.concurrency

        count = asyncio.run(
            enrich_all_clips(ai, self.db, batch_size=batch_size, concurrency=concurrency)
        )
        console.print(f"  ✓ {count} clips enriched with AI metadata")
        return count

    def analyze_reference(self) -> ReferenceAnalysis | None:
        """Phase 3a: Analyze reference video — editing style, mood, sections.

        AI is used to describe reference sections and extract the visual style,
        which guides all downstream decisions.
        """
        if not self.project.reference_video:
            console.print("  ⊘ No reference video configured")
            return None

        console.print("[bold]Phase 3a: Reference Analysis[/bold]")
        ai = self._ensure_ai()
        ref_path = self.project.reference_video
        console.print(f"  Analyzing {ref_path.name}...")

        self.reference = analyze_reference(ref_path, self.settings.scene_threshold)

        console.print(
            f"  ✓ Reference: {self.reference.duration:.1f}s, "
            f"{self.reference.total_scenes} scenes, "
            f"{self.reference.editing_style.cuts_per_minute:.1f} cuts/min"
        )

        # AI: describe reference sections using batch grid
        if self.reference.sections:
            console.print("  AI analyzing reference style...")
            ref_keyframes_dir = self.project_dir / "ref_keyframes"
            keyframe_paths = []

            for i, section in enumerate(self.reference.sections):
                if section.scenes:
                    mid_scene = section.scenes[len(section.scenes) // 2]
                    midpoint = (mid_scene.start_time + mid_scene.end_time) / 2
                    kf_path = ref_keyframes_dir / f"ref_section{i:04d}.jpg"
                    try:
                        extract_keyframe(ref_path, midpoint, kf_path)
                        keyframe_paths.append((i, kf_path))
                    except Exception:
                        pass

            # Batch process reference keyframes
            if keyframe_paths:
                paths = [p for _, p in keyframe_paths]
                batch_resp = asyncio.run(ai.describe_image_batch(paths, context="reference video"))
                for (section_idx, _), vision in zip(keyframe_paths, batch_resp.clips):
                    section = self.reference.sections[section_idx]
                    section.description = vision.description
                    section.emotion = vision.emotion
                    section.subjects = vision.subjects
                    section.tags = vision.tags

            console.print(f"  ✓ {len(keyframe_paths)} reference sections described")

        console.print(f"  Mood arc: {self.reference.mood_profile.mood_arc}")
        return self.reference

    def analyze_audio_tracks(self) -> list[AudioAnalysis]:
        """Phase 3b: Analyze audio tracks (offline — librosa)."""
        console.print("[bold]Phase 3b: Audio Analysis[/bold]")

        self.audio_analyses = []
        for audio_path in self.project.audio_tracks:
            console.print(f"  Analyzing {audio_path.name}...")
            analysis = analyze_audio(audio_path)
            self.audio_analyses.append(analysis)
            console.print(
                f"  ✓ {audio_path.name}: {analysis.duration:.1f}s, "
                f"{analysis.beats.bpm:.0f} BPM, "
                f"{len(analysis.segments)} segments"
            )

        return self.audio_analyses

    def select_music(self, target_duration: float | None = None) -> list[MusicFitResult]:
        """Phase 3c: Select and fit music — AI advises, algorithm executes.

        AI reasons about which track fits the reference mood. The algorithm
        then handles the technical fitting (offset, duration, crossfades).
        """
        console.print("[bold]Phase 3c: Music Selection[/bold]")
        ai = self._ensure_ai()

        if not self.audio_analyses:
            self.analyze_audio_tracks()
        if not self.audio_analyses:
            console.print("  [red]No audio tracks![/red]")
            return []

        # Target duration from reference, or user override
        duration = target_duration
        if duration is None and self.reference:
            duration = self.reference.duration
        if duration is None:
            duration = min(a.duration for a in self.audio_analyses)
            console.print(f"  No reference — using shortest track: {duration:.1f}s")

        # AI: advise on music selection
        ref_desc = "No reference video."
        if self.reference and self.reference.sections:
            section_descs = []
            for s in self.reference.sections:
                section_descs.append(
                    f"[{s.start_time:.0f}-{s.end_time:.0f}s] "
                    f"{s.description or 'no description'} (energy={s.energy:.1f})"
                )
            ref_desc = "Reference sections:\n" + "\n".join(section_descs)

        track_descs = []
        for path, analysis in zip(self.project.audio_tracks, self.audio_analyses):
            seg_labels = ", ".join(
                f"{s.label}({s.start_time:.0f}-{s.end_time:.0f}s)"
                for s in analysis.segments
            )
            track_descs.append(
                f"{path.name}: {analysis.duration:.0f}s, {analysis.beats.bpm:.0f} BPM, "
                f"segments: [{seg_labels}]"
            )

        console.print("  AI advising on music selection...")
        advice = asyncio.run(ai.advise_music_selection(ref_desc, track_descs, duration))
        console.print(f"  AI reasoning: {advice.reasoning}")
        console.print(f"  Target mood: {advice.mood_description}")
        console.print(f"  Energy arc: {advice.energy_arc_description}")

        # Use AI advice to inform algorithmic selection
        ref_mood = (
            self.reference.mood_profile
            if self.reference
            else __import__("videomaker.audio.music_selector", fromlist=["MoodProfile"]).MoodProfile(
                avg_energy=0.5, energy_variance=0.1
            )
        )

        track_data = list(zip(self.project.audio_tracks, self.audio_analyses))

        # Reorder tracks to prefer AI's recommendation
        if 0 <= advice.recommended_track_index < len(track_data):
            preferred = track_data[advice.recommended_track_index]
            track_data.remove(preferred)
            track_data.insert(0, preferred)

        self.music_fits = select_and_fit_music(track_data, ref_mood, duration)

        # Apply AI's suggested start offset if applicable
        if self.music_fits and advice.suggested_start_offset > 0:
            self.music_fits[0].start_offset = advice.suggested_start_offset

        for fit in self.music_fits:
            console.print(
                f"  ✓ {fit.track_path.name}: "
                f"using {fit.start_offset:.1f}-{fit.end_offset:.1f}s "
                f"(mood match: {fit.mood_similarity:.0%})"
                + (f" crossfade_in={fit.crossfade_in:.1f}s" if fit.crossfade_in else "")
            )

        return self.music_fits

    def build_timeline(self, target_duration: float | None = None) -> Timeline:
        """Phase 4: Build the timeline — AI makes creative decisions per section.

        For each section, AI picks clips and suggests cut style based on:
        - Reference editing style at that point
        - Audio energy/mood at that point
        - Available footage metadata
        """
        console.print("[bold]Phase 4: Building Timeline[/bold]")
        ai = self._ensure_ai()

        self._ensure_embedder()
        self._ensure_search_engine()

        if not self.reference:
            self.analyze_reference()
        if not self.audio_analyses:
            self.analyze_audio_tracks()
        if not self.music_fits:
            self.select_music(target_duration)

        if not self.reference:
            console.print("  [red]No reference analysis available![/red]")
            return Timeline()

        music_analyses = {}
        for path, analysis in zip(self.project.audio_tracks, self.audio_analyses):
            music_analyses[str(path)] = analysis

        builder = TimelineBuilder(
            search_engine=self.search_engine,
            reference=self.reference,
            music_fits=self.music_fits,
            music_analyses=music_analyses,
            target_duration=target_duration,
        )

        # Build base timeline with algorithm
        self.timeline = builder.build()

        # AI: refine each section with creative decisions
        console.print("  AI refining creative decisions...")
        self._ai_refine_timeline(ai)

        console.print(
            f"  ✓ Timeline: {self.timeline.duration:.1f}s, "
            f"{len(self.timeline.clips)} video clips, "
            f"{len(self.timeline.audio_clips)} audio clips"
        )
        return self.timeline

    def _ai_refine_timeline(self, ai: AIClient) -> None:
        """Ask AI to refine clip selection and transitions for each section."""
        if not self.reference or not self.timeline:
            return

        ref_style = (
            f"Avg cut: {self.reference.editing_style.avg_cut_duration:.1f}s, "
            f"{self.reference.editing_style.cuts_per_minute:.0f} cuts/min, "
            f"Mood arc: {self.reference.mood_profile.mood_arc}"
        )

        scale = (self.timeline.duration / self.reference.duration
                 if self.reference.duration > 0 else 1.0)

        for section in self.reference.sections:
            sec_start = section.start_time * scale
            sec_end = section.end_time * scale

            # Get clips currently in this section
            section_clips = [
                c for c in self.timeline.clips
                if sec_start <= c.timeline_start < sec_end
            ]
            if not section_clips:
                continue

            # Get available clips from DB for potential swaps
            all_clips = self.db.get_all_clips()
            available = [
                {
                    "id": c.id,
                    "description": c.description[:80],
                    "tags": c.tags,
                    "emotion": c.emotion,
                    "energy": c.energy,
                    "duration": c.duration,
                }
                for c in all_clips
                if c.description  # only AI-enriched clips
            ]

            # Audio segment info
            audio_desc = "No audio info"
            if self.audio_analyses:
                aa = self.audio_analyses[0]
                matching_segs = [
                    s for s in aa.segments
                    if s.start_time < sec_end and s.end_time > sec_start
                ]
                if matching_segs:
                    audio_desc = ", ".join(
                        f"{s.label}(energy={s.avg_energy:.2f})"
                        for s in matching_segs
                    )

            section_desc = (
                f"Section [{sec_start:.1f}-{sec_end:.1f}s]: "
                f"{section.description or 'no description'}, "
                f"emotion={section.emotion or 'unknown'}, "
                f"energy={section.energy:.1f}"
            )

            try:
                advice = asyncio.run(ai.advise_timeline_section(
                    section_desc, available, audio_desc, ref_style
                ))

                # Apply AI's clip choices if they're valid
                if advice.clip_ids:
                    valid_ids = {c["id"] for c in available}
                    ai_clips = [cid for cid in advice.clip_ids if cid in valid_ids]

                    for i, tc in enumerate(section_clips):
                        if i < len(ai_clips):
                            new_clip = self.db.get_clip(ai_clips[i])
                            if new_clip:
                                dur = tc.timeline_end - tc.timeline_start
                                tc.clip_id = new_clip.id
                                tc.source_file = new_clip.source_file
                                tc.source_start = new_clip.start_time
                                tc.source_end = min(new_clip.start_time + dur, new_clip.end_time)

                # Apply transition suggestions
                if advice.transition_suggestions:
                    for i, tc in enumerate(section_clips):
                        if i < len(advice.transition_suggestions):
                            tc.transition_in = advice.transition_suggestions[i]

            except Exception:
                # AI refinement is best-effort — algorithm result is the fallback
                pass

    def export(self, timeline: Timeline | None = None, output_name: str | None = None) -> Path:
        """Phase 5: Export to DaVinci Resolve."""
        console.print("[bold]Phase 5: Export[/bold]")

        timeline = timeline or self.timeline
        if not timeline:
            raise RuntimeError("No timeline to export. Run build_timeline first.")

        name = output_name or self.project.name

        console.print("  Trying DaVinci Resolve API...")
        if export_via_resolve_api(timeline, project_name=name):
            console.print(f"  ✓ Project '{name}' created in DaVinci Resolve")
            return Path(name)

        console.print("  Resolve not running, exporting FCPXML...")
        output_path = self.project_dir / f"{name}.fcpxml"
        result = export_fcpxml(timeline, output_path, project_name=name)
        console.print(f"  ✓ Exported: {result}")
        console.print("  Import this file into DaVinci Resolve via File > Import > Timeline")
        return result

    def start_interactive_session(self) -> InteractiveSession:
        """Start an interactive chat session with full project context."""
        self._ensure_embedder()
        self._ensure_search_engine()

        state = SessionState(
            project_dir=self.project_dir,
            timeline=self.timeline or Timeline(),
            reference=self.reference,
            audio_analyses=self.audio_analyses,
            db=self.db,
            search_engine=self.search_engine,
            ai_client=self._ensure_ai(),
        )

        return InteractiveSession(state)

    def run_full(
        self,
        output_name: str | None = None,
        target_duration: float | None = None,
        interactive: bool = False,
    ) -> Path | None:
        """Run the complete pipeline end-to-end."""
        self.ingest()
        self.compute_embeddings()
        self.enrich()
        self.analyze_reference()
        self.analyze_audio_tracks()
        self.select_music(target_duration)
        self.build_timeline(target_duration)

        if interactive:
            return None

        return self.export(output_name=output_name)

    def _ensure_embedder(self) -> None:
        if not self.embedder:
            self.embedder = CLIPEmbedder(
                model_name=self.settings.clip_model,
                pretrained=self.settings.clip_pretrained,
            )
        if not self.vector_store:
            self.vector_store = VectorStore(
                self.project.vector_dir,
                embedding_dim=self.embedder.embedding_dim,
            )

    def _ensure_search_engine(self) -> None:
        self._ensure_embedder()
        if not self.search_engine:
            self.search_engine = ClipSearchEngine(
                self.db, self.vector_store, self.embedder
            )

    def close(self) -> None:
        self.db.close()
