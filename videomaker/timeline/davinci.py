"""DaVinci Resolve project export.

Two export strategies:
1. DaVinci Resolve Scripting API (requires Resolve running) — preferred
2. FCPXML export (universal, can be imported into Resolve) — fallback
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from videomaker.timeline.builder import Timeline, TimelineAudioClip, TimelineClip


def export_fcpxml(timeline: Timeline, output_path: Path, project_name: str = "Videomaker") -> Path:
    """Export timeline as FCPXML 1.11 (importable by DaVinci Resolve)."""
    fps = timeline.fps
    fps_num = int(fps * 1000)
    fps_den = 1000

    fcpxml = ET.Element("fcpxml", version="1.11")

    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(resources, "format", {
        "id": "r1",
        "name": f"FFVideoFormat{int(fps)}p",
        "frameDuration": f"{fps_den}/{fps_num}s",
        "width": "1920",
        "height": "1080",
    })

    # Collect unique video source files
    asset_counter = 2
    source_files = {}
    for clip in timeline.clips:
        if clip.source_file not in source_files:
            asset_id = f"r{asset_counter}"
            source_files[clip.source_file] = asset_id
            ET.SubElement(resources, "asset", {
                "id": asset_id,
                "name": Path(clip.source_file).stem,
                "src": f"file://{clip.source_file}",
                "hasVideo": "1",
                "format": "r1",
            })
            asset_counter += 1

    # Audio assets from audio_clips
    audio_assets = {}
    for ac in timeline.audio_clips:
        if ac.source_file not in audio_assets:
            audio_id = f"a{len(audio_assets) + 1}"
            audio_assets[ac.source_file] = audio_id
            ET.SubElement(resources, "asset", {
                "id": audio_id,
                "name": Path(ac.source_file).stem,
                "src": f"file://{ac.source_file}",
                "hasAudio": "1",
            })

    # Library > Event > Project > Sequence
    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name=project_name)
    project = ET.SubElement(event, "project", name=project_name)

    sequence = ET.SubElement(project, "sequence", {
        "format": "r1",
        "duration": _to_rational_time(timeline.duration, fps),
        "tcStart": "0/1s",
        "tcFormat": "NDF",
    })

    spine = ET.SubElement(sequence, "spine")

    # Add video clips to spine
    sorted_clips = sorted(timeline.clips, key=lambda c: c.timeline_start)
    current_time = 0.0

    for clip in sorted_clips:
        if clip.timeline_start > current_time + 0.01:
            gap_duration = clip.timeline_start - current_time
            ET.SubElement(spine, "gap", {
                "offset": _to_rational_time(current_time, fps),
                "duration": _to_rational_time(gap_duration, fps),
            })

        asset_id = source_files[clip.source_file]
        clip_duration = clip.timeline_end - clip.timeline_start

        ET.SubElement(spine, "asset-clip", {
            "ref": asset_id,
            "offset": _to_rational_time(clip.timeline_start, fps),
            "duration": _to_rational_time(clip_duration, fps),
            "start": _to_rational_time(clip.source_start, fps),
            "name": Path(clip.source_file).stem,
        })

        current_time = clip.timeline_end

    # Add audio clips as connected storyline on lane -1
    first_spine_elem = spine.find("*")
    for ac in sorted(timeline.audio_clips, key=lambda a: a.timeline_start):
        audio_id = audio_assets.get(ac.source_file)
        if not audio_id or first_spine_elem is None:
            continue

        attrs = {
            "ref": audio_id,
            "lane": str(-ac.track),
            "offset": _to_rational_time(ac.timeline_start, fps),
            "duration": _to_rational_time(ac.timeline_end - ac.timeline_start, fps),
            "start": _to_rational_time(ac.source_start, fps),
            "name": Path(ac.source_file).stem,
        }
        audio_elem = ET.SubElement(first_spine_elem, "audio", attrs)

        # Add crossfade transitions
        if ac.crossfade_in > 0:
            ET.SubElement(audio_elem, "transition", {
                "name": "Cross Dissolve",
                "duration": _to_rational_time(ac.crossfade_in, fps),
            })

    # Write XML
    output_path = output_path.with_suffix(".fcpxml")
    tree = ET.ElementTree(fcpxml)
    ET.indent(tree, space="  ")
    tree.write(str(output_path), xml_declaration=True, encoding="UTF-8")

    return output_path


def export_via_resolve_api(
    timeline: Timeline,
    project_name: str = "Videomaker",
) -> bool:
    """Export using DaVinci Resolve Scripting API (requires Resolve running)."""
    try:
        import DaVinciResolveScript as dvr
    except ImportError:
        return False

    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        return False

    pm = resolve.GetProjectManager()
    project = pm.CreateProject(project_name)
    if project is None:
        project = pm.LoadProject(project_name)
        if project is None:
            return False

    mp = project.GetMediaPool()
    root_folder = mp.GetRootFolder()

    # Import all media files
    all_files = list({c.source_file for c in timeline.clips})
    all_files.extend({ac.source_file for ac in timeline.audio_clips})
    mp.ImportMedia(all_files)

    # Create timeline
    resolve_timeline = mp.CreateEmptyTimeline(f"{project_name}_timeline")
    if resolve_timeline is None:
        return False

    project.SetSetting("timelineFrameRate", str(timeline.fps))

    # Build media map
    media_map = {}
    for item in root_folder.GetClipList():
        file_path = item.GetClipProperty("File Path")
        media_map[file_path] = item

    # Add video clips
    for clip in sorted(timeline.clips, key=lambda c: c.timeline_start):
        media_item = media_map.get(clip.source_file)
        if media_item is None:
            continue

        mp.AppendToTimeline([{
            "mediaPoolItem": media_item,
            "startFrame": int(clip.source_start * timeline.fps),
            "endFrame": int(clip.source_end * timeline.fps),
            "mediaType": 1,
            "trackIndex": clip.track,
        }])

    # Add audio clips
    for ac in sorted(timeline.audio_clips, key=lambda a: a.timeline_start):
        media_item = media_map.get(ac.source_file)
        if media_item is None:
            continue

        mp.AppendToTimeline([{
            "mediaPoolItem": media_item,
            "startFrame": int(ac.source_start * timeline.fps),
            "endFrame": int(ac.source_end * timeline.fps),
            "mediaType": 2,
            "trackIndex": ac.track,
        }])

    return True


def _to_rational_time(seconds: float, fps: float) -> str:
    """Convert seconds to FCPXML rational time format."""
    frames = round(seconds * fps)
    fps_int = int(fps * 1000)
    return f"{frames * 1000}/{fps_int}s"
