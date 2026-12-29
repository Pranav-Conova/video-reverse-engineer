"""Export an Edit AST as an OpenTimelineIO timeline (``.otio``).

OpenTimelineIO (OTIO) is an open JSON format for edit decisions that several
editing apps read and write themselves. The file is written by hand, so the
``opentimelineio`` package is not needed; the tests check the result with it when
it is installed.

The content is that of :func:`editast.export.to_fcpxml`: one clip per shot from a
placeholder source per ``source_group``, gaps for holes, cross-dissolves for
dissolves and fades, and markers on sections, beats, the drop and styled
transitions. Where OTIO leaves room, the file follows the apps that read it:

* Clips are ``Clip.2``, as in files saved by Resolve, Premiere Pro and Kdenlive.
  The OTIO library reads those since version 0.15.
* Media is a plain absolute path, not a ``file://`` URL. Resolve saves paths, and
  Kdenlive (25.04.3 to 26.08) looks for media by path only.
* Markers belong to the timeline, not to the clips. For a clip marker, OTIO counts
  time from the start of the media, but Resolve and Kdenlive from that of the clip.
* A marker's label is its name and its comment, because Kdenlive shows the comment.

OTIO has no fields for the frame size and for effects, so they are kept in
``metadata["editast"]``. That includes speed changes: the clips are cut from the
finished video, which has them already, so a time warp would apply them twice.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Optional

import editast
from editast.ast.nodes import Edit, Shot
from editast.export import (
    DISSOLVE_KINDS, PLACEHOLDER_EXT, _check_clip_groups, _clips, _markers, _timeline_fps, _title, _transition_frames,
    frame_duration,
)

__all__ = ["to_otio"]


def to_otio(edit: Edit, fps: Optional[float] = None, title: Optional[str] = None,
            media_dir: Optional[Path] = None, beat_markers: bool = True,
            clips: Optional[Mapping[str, Path]] = None) -> str:
    """Return the edit as an OpenTimelineIO document. The arguments are those of ``to_fcpxml``."""
    fd = frame_duration(_timeline_fps(edit, fps))
    _check_clip_groups(edit, clips)
    timeline = _clips(edit, fd)
    media_dir = Path(media_dir) if media_dir is not None else Path.cwd()
    total = timeline[-1].end
    source_frames = max(total, round(Fraction(edit.media.duration) / fd))

    clips_by_id = {c.shot.id: c for c in timeline if c.shot.id}
    dissolves = {
        tr.to_shot: tr for tr in edit.transitions()
        if tr.kind in DISSOLVE_KINDS and tr.to_shot in clips_by_id and tr.from_shot in clips_by_id
    }
    children: list[dict[str, Any]] = []
    cursor = 0
    for i, clip in enumerate(timeline):
        # Items have no position of their own: each starts where the one before it ends.
        # So a hole needs a gap, and an overlap has to go or all later clips would be late.
        start = max(clip.start, cursor)
        if start >= clip.end:
            continue
        if start > cursor:
            children.append(_item("Gap.1", "", _range(0, start - cursor, fd)))
        tr = dissolves.get(clip.shot.id) if i else None
        if tr is not None and timeline[i - 1].end == clip.start:
            frames = _transition_frames(tr, fd, clips_by_id)
            half = frames // 2
            children.append({
                "OTIO_SCHEMA": "Transition.1", "metadata": {"editast": {"kind": tr.kind}}, "name": "Cross Dissolve",
                "in_offset": _time(half, fd), "out_offset": _time(frames - half, fd),
                "transition_type": "SMPTE_Dissolve",
            })
        path = _media_path(media_dir, clip.group, clips)
        media = {
            "OTIO_SCHEMA": "ExternalReference.1", "metadata": {}, "name": path.name,
            "available_range": _range(0, source_frames, fd), "available_image_bounds": None, "target_url": str(path),
        }
        children.append({
            # The source in-point is the shot's time in the analysed video, as in the other formats.
            **_item("Clip.2", f"{clip.shot.id or f's{i + 1}'} ({clip.group})", _range(start, clip.end - start, fd),
                    metadata={"shot": clip.shot.id, "effects": _effects(clip.shot)}),
            "media_references": {"DEFAULT_MEDIA": media}, "active_media_reference_key": "DEFAULT_MEDIA",
        })
        cursor = clip.end

    markers = [_marker(frame, label, chapter, fd) for frame, label, chapter in _markers(edit, fd, beat_markers)
               if 0 <= frame < total]
    track = {**_item("Track.1", "V1", None), "children": children, "kind": "Video"}
    stack = {**_item("Stack.1", "tracks", None, markers=markers), "children": [track]}
    about = {"version": editast.__version__, "width": edit.media.width, "height": edit.media.height,
             "bpm": edit.music.bpm if edit.music is not None else None}
    document = {
        "OTIO_SCHEMA": "Timeline.1", "metadata": {"editast": about}, "name": _title(edit, title),
        "global_start_time": _time(0, fd), "tracks": stack,
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _time(frames: int, fd: Fraction) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(1 / fd), "value": float(frames)}


def _range(start: int, length: int, fd: Fraction) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "TimeRange.1", "duration": _time(length, fd), "start_time": _time(start, fd)}


def _item(schema: str, name: str, source_range: Optional[dict[str, Any]], markers: Optional[list[Any]] = None,
          metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The fields that clips, gaps, tracks and stacks share."""
    return {
        "OTIO_SCHEMA": schema, "metadata": {"editast": metadata} if metadata else {}, "name": name,
        "source_range": source_range, "effects": [], "markers": markers or [], "enabled": True,
    }


def _marker(frame: int, label: str, chapter: bool, fd: Fraction) -> dict[str, Any]:
    color = "RED" if chapter else "YELLOW" if "transition" in label else "BLUE"
    return {"OTIO_SCHEMA": "Marker.2", "metadata": {}, "name": label, "color": color,
            "marked_range": _range(frame, 1, fd), "comment": label}


def _media_path(media_dir: Path, group: str, clips: Optional[Mapping[str, Path]]) -> Path:
    if clips and group in clips:
        return Path(clips[group]).expanduser().resolve()
    return (media_dir / f"{group}{PLACEHOLDER_EXT}").resolve()


def _effects(shot: Shot) -> list[dict[str, Any]]:
    """The shot's effects in seconds of the video, without their sampled curves and analysis details."""
    skip = {"id", "type", "start", "end", "confidence", "keyframes", "params"}
    return [{"type": fx.type, "start": fx.start, "end": fx.end,
             **fx.model_dump(mode="json", exclude=skip, exclude_defaults=True)} for fx in shot.effects]
