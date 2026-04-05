"""Compose keyframe images into grids for batch AI analysis."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image


def create_grid_image(
    image_paths: list[Path],
    cell_size: tuple[int, int] = (384, 216),
    max_cols: int = 3,
    label: bool = True,
) -> tuple[Image.Image, int, int]:
    """Compose multiple images into a labeled grid.

    Args:
        image_paths: Paths to keyframe images
        cell_size: Size of each cell (width, height)
        max_cols: Maximum columns in the grid
        label: Whether to add numeric labels to each cell

    Returns:
        (grid_image, rows, cols)
    """
    n = len(image_paths)
    cols = min(n, max_cols)
    rows = math.ceil(n / cols)

    cell_w, cell_h = cell_size
    # Add space for labels
    label_h = 24 if label else 0
    total_cell_h = cell_h + label_h

    grid = Image.new("RGB", (cols * cell_w, rows * total_cell_h), (30, 30, 30))

    # Try to import for labels
    draw = None
    if label:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(grid)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        except (OSError, IOError):
            font = ImageFont.load_default()

    for i, path in enumerate(image_paths):
        row = i // cols
        col = i % cols
        x = col * cell_w
        y = row * total_cell_h

        try:
            img = Image.open(path).convert("RGB")
            img = img.resize(cell_size, Image.LANCZOS)
            grid.paste(img, (x, y + label_h))
        except Exception:
            # Blank cell if image fails to load
            pass

        if draw:
            draw.text((x + 4, y + 2), f"#{i + 1}", fill=(255, 255, 100), font=font)

    return grid, rows, cols


def save_grid_image(
    image_paths: list[Path],
    output_path: Path,
    **kwargs,
) -> Path:
    """Create and save a grid image."""
    grid, _, _ = create_grid_image(image_paths, **kwargs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(output_path), "JPEG", quality=85)
    return output_path
