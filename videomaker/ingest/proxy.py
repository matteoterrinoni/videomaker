"""Proxy video generation from raw footage using ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

from rich.progress import Progress, SpinnerColumn, TextColumn

from videomaker.config import ProxySettings

# Common raw video extensions (Blackmagic, RED, Canon, Sony, etc.)
RAW_EXTENSIONS = {
    ".braw", ".r3d", ".crm", ".mxf", ".ari",
    ".mov", ".mp4", ".avi", ".mkv", ".mts", ".m2ts",
}


def find_footage_files(footage_dir: Path) -> list[Path]:
    """Find all video files in the footage directory."""
    files = []
    for ext in RAW_EXTENSIONS:
        files.extend(footage_dir.rglob(f"*{ext}"))
        files.extend(footage_dir.rglob(f"*{ext.upper()}"))
    return sorted(set(files))


def generate_proxy(
    source: Path,
    proxy_dir: Path,
    settings: ProxySettings,
) -> Path:
    """Convert a single video file to a proxy version."""
    proxy_dir.mkdir(parents=True, exist_ok=True)

    # Maintain subdirectory structure
    relative = source.name
    proxy_path = proxy_dir / f"{Path(relative).stem}_proxy.{settings.format}"

    if proxy_path.exists():
        return proxy_path

    width, height = settings.resolution.split("x")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(source),
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        "-c:v", settings.codec,
        "-crf", str(settings.crf),
        "-preset", "fast",
        "-an",  # no audio for proxies
        "-movflags", "+faststart",
        str(proxy_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {source}: {result.stderr[:500]}")

    return proxy_path


def generate_all_proxies(
    footage_dir: Path,
    proxy_dir: Path,
    settings: ProxySettings,
) -> list[tuple[Path, Path]]:
    """Generate proxies for all footage files. Returns list of (source, proxy) pairs."""
    files = find_footage_files(footage_dir)
    if not files:
        raise FileNotFoundError(f"No video files found in {footage_dir}")

    results = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        task = progress.add_task("Generating proxies...", total=len(files))
        for source in files:
            progress.update(task, description=f"Converting {source.name}...")
            proxy = generate_proxy(source, proxy_dir, settings)
            results.append((source, proxy))
            progress.advance(task)

    return results
