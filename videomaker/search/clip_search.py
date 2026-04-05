"""Hybrid search: vector similarity + metadata filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from videomaker.analysis.embeddings import CLIPEmbedder
from videomaker.db import ClipDatabase, ClipRecord
from videomaker.search.vector_store import VectorStore


@dataclass
class SearchResult:
    clip: ClipRecord
    vector_score: float = 0.0
    metadata_score: float = 0.0
    combined_score: float = 0.0


@dataclass
class SearchQuery:
    text_query: str = ""
    tags: list[str] = field(default_factory=list)
    subjects: str = ""
    action: str = ""
    emotion: str = ""
    location: str = ""
    min_energy: float | None = None
    max_energy: float | None = None
    count: int = 10


class ClipSearchEngine:
    def __init__(
        self,
        db: ClipDatabase,
        vector_store: VectorStore,
        embedder: CLIPEmbedder,
    ):
        self.db = db
        self.vector_store = vector_store
        self.embedder = embedder

    def search(self, query: SearchQuery) -> list[SearchResult]:
        """Hybrid search combining vector similarity and metadata matching."""
        # Vector search if we have a text query
        vector_results: dict[int, float] = {}
        if query.text_query:
            text_embedding = self.embedder.embed_text(query.text_query)
            raw_results = self.vector_store.search(text_embedding, limit=query.count * 3)
            for r in raw_results:
                vector_results[r["clip_id"]] = r["score"]

        # Get all candidate clips
        if vector_results:
            candidate_ids = set(vector_results.keys())
        else:
            # No text query — start from all clips
            candidate_ids = {c.id for c in self.db.get_all_clips()}

        # Metadata filtering & scoring
        results = []
        for clip_id in candidate_ids:
            clip = self.db.get_clip(clip_id)
            if clip is None:
                continue

            meta_score = self._metadata_score(clip, query)
            vec_score = vector_results.get(clip_id, 0.0)

            # Combined score: weight vector similarity higher when text query is present
            if query.text_query:
                combined = 0.6 * (1.0 - vec_score) + 0.4 * meta_score
            else:
                combined = meta_score

            results.append(SearchResult(
                clip=clip,
                vector_score=vec_score,
                metadata_score=meta_score,
                combined_score=combined,
            ))

        results.sort(key=lambda r: r.combined_score, reverse=True)
        return results[: query.count]

    def _metadata_score(self, clip: ClipRecord, query: SearchQuery) -> float:
        """Score a clip based on metadata match with query."""
        score = 0.0
        max_score = 0.0

        if query.tags:
            max_score += 1.0
            clip_tags = set(clip.tags.lower().split(","))
            query_tags = set(t.lower() for t in query.tags)
            if clip_tags & query_tags:
                score += len(clip_tags & query_tags) / len(query_tags)

        if query.subjects:
            max_score += 1.0
            if query.subjects.lower() in clip.subjects.lower():
                score += 1.0

        if query.action:
            max_score += 1.0
            if query.action.lower() in clip.action.lower():
                score += 1.0

        if query.emotion:
            max_score += 1.0
            if query.emotion.lower() in clip.emotion.lower():
                score += 1.0

        if query.location:
            max_score += 0.5
            if query.location.lower() in clip.location.lower():
                score += 0.5

        if query.min_energy is not None:
            max_score += 0.5
            if clip.energy >= query.min_energy:
                score += 0.5

        if query.max_energy is not None:
            max_score += 0.5
            if clip.energy <= query.max_energy:
                score += 0.5

        return score / max_score if max_score > 0 else 0.0
