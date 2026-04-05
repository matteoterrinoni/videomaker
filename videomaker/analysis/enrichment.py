"""AI-powered clip enrichment — batch processing with keyframe grids."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

from videomaker.ai.base import AIClient
from videomaker.db import ClipDatabase, ClipRecord

# 6 keyframes per grid = 6x fewer API calls
DEFAULT_BATCH_SIZE = 6


async def enrich_clip(client: AIClient, clip: ClipRecord, db: ClipDatabase) -> None:
    """Enrich a single clip with AI-generated metadata (fallback for single clips)."""
    if not clip.keyframe_path:
        return

    keyframe = Path(clip.keyframe_path)
    if not keyframe.exists():
        return

    response = await client.describe_image(keyframe)

    db.update_clip(
        clip.id,
        description=response.description,
        tags=",".join(response.tags),
        subjects=response.subjects,
        action=response.action,
        emotion=response.emotion,
        location=response.location,
        lighting=response.lighting,
        energy=response.energy,
    )


async def enrich_batch(
    client: AIClient,
    clips: list[ClipRecord],
    db: ClipDatabase,
) -> int:
    """Enrich a batch of clips in a single API call using grid image."""
    image_paths = []
    valid_clips = []

    for clip in clips:
        kf = Path(clip.keyframe_path) if clip.keyframe_path else None
        if kf and kf.exists():
            image_paths.append(kf)
            valid_clips.append(clip)

    if not valid_clips:
        return 0

    response = await client.describe_image_batch(image_paths)

    enriched = 0
    for clip, vision in zip(valid_clips, response.clips):
        if not vision.description:
            continue

        db.update_clip(
            clip.id,
            description=vision.description,
            tags=",".join(vision.tags),
            subjects=vision.subjects,
            action=vision.action,
            emotion=vision.emotion,
            location=vision.location,
            lighting=vision.lighting,
            energy=vision.energy,
        )
        enriched += 1

    return enriched


async def enrich_all_clips(
    client: AIClient,
    db: ClipDatabase,
    batch_size: int = DEFAULT_BATCH_SIZE,
    concurrency: int = 3,
) -> int:
    """Enrich all clips that don't have AI metadata yet.

    Uses batch processing: groups keyframes into grids of `batch_size`,
    sends one API call per grid. With batch_size=6, this reduces API calls by ~6x.

    Returns the number of clips enriched.
    """
    clips = db.get_clips_without_enrichment()
    if not clips:
        return 0

    # Split into batches
    batches = [clips[i : i + batch_size] for i in range(0, len(clips), batch_size)]

    total_enriched = 0
    semaphore = asyncio.Semaphore(concurrency)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
    ) as progress:
        task = progress.add_task(
            f"Enriching {len(clips)} clips ({len(batches)} API calls)...",
            total=len(batches),
        )

        async def _process_batch(batch: list[ClipRecord]) -> int:
            async with semaphore:
                try:
                    count = await enrich_batch(client, batch, db)
                    return count
                except Exception as e:
                    # Fallback: try individual clips if batch fails
                    count = 0
                    for clip in batch:
                        try:
                            await enrich_clip(client, clip, db)
                            count += 1
                        except Exception:
                            pass
                    return count

        tasks = [_process_batch(batch) for batch in batches]
        for coro in asyncio.as_completed(tasks):
            count = await coro
            total_enriched += count
            progress.advance(task)

    return total_enriched
