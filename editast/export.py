"""Export an Edit AST as a timeline that editing apps can open.

Four formats:

``edl``     CMX 3600 EDL: cuts only. Opens almost everywhere (DaVinci Resolve,
            Premiere Pro, Avid, Final Cut via converters).
``otio``    OpenTimelineIO: the content of ``fcpxml`` as open JSON that
            several apps read (see :mod:`editast.otio`).
``fcpxml``  FCPXML 1.10: clips, cross-dissolves for dissolves and fades, and
            markers on sections, beats, the drop and styled transitions.
            Opens in DaVinci Resolve and Final Cut Pro.
``xml``     Final Cut Pro 7 XML (xmeml version 5): the same clips,
            cross-dissolves and markers. Premiere Pro cannot read FCPXML,
            but it imports this older format, and DaVinci Resolve reads it too.

Every shot becomes a clip from a placeholder source named after the shot's
``source_group`` (``A``, ``B`` ...). Shots without a group use ``SRC``. The
clip's source in-point is the shot's time in the analysed video, so the
timeline replays the original edit when the placeholders are relinked to the
original video, and becomes a template when they are relinked to new footage.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path
from typing import Literal, Mapping, Optional
from urllib.parse import quote
from xml.etree import ElementTree as ET

from editast.ast.nodes import Edit, Shot, Transition

ExportFormat = Literal["edl", "fcpxml", "otio", "xml"]
FORMATS: tuple[ExportFormat, ...] = ("edl", "fcpxml", "otio", "xml")

#: Transition kinds exported as a cross-dissolve in FCPXML. Other styled
#: transitions (whip, zoom, spin ...) are effects an editor rebuilds by hand,
#: so they become markers instead.
DISSOLVE_KINDS = frozenset({"dissolve", "fade_black", "fade_white"})

#: Final Cut Pro's built-in Cross Dissolve.
CROSS_DISSOLVE_UID = "FxPlug:4731E73A-8DAC-4113-9A30-AE85B1761265"

PLACEHOLDER_GROUP = "SRC"
PLACEHOLDER_EXT = ".mov"


class ExportError(ValueError):
    """The edit cannot be exported (for example, it has no shots)."""


# --------------------------------------------------------------------------- frame grid


def frame_duration(fps: float) -> Fraction:
    """Exact frame duration for a frame rate, snapping NTSC rates to x/1001.

    >>> frame_duration(29.97), frame_duration(30), frame_duration(23.976)
    (Fraction(1001, 30000), Fraction(1, 30), Fraction(1001, 24000))
    """
    if fps <= 0:
        raise ExportError(f"frame rate must be positive, got {fps}")
    base = round(fps * 1.001)
    if base > 0 and abs(fps - base / 1.001) < 0.005 and abs(fps - base) > 0.005:
        return Fraction(1001, base * 1000)
    return Fraction(1, max(1, round(fps)))


@dataclass(frozen=True)
class _Clip:
    shot: Shot
    group: str
    start: int  # timeline frame, inclusive
    end: int  # timeline frame, exclusive

    @property
    def length(self) -> int:
        return self.end - self.start


def _group(shot: Shot) -> str:
    return (shot.source_group or PLACEHOLDER_GROUP).strip() or PLACEHOLDER_GROUP


def _clips(edit: Edit, fd: Fraction) -> list[_Clip]:
    """Shots snapped to the frame grid; shots shorter than one frame are dropped."""
    shots = sorted(edit.shots(), key=lambda s: s.start)
    if not shots:
        raise ExportError("the edit has no shots to export")
    clips = []
    for shot in shots:
        start = round(Fraction(shot.start) / fd)
        end = round(Fraction(shot.end) / fd)
        if end > start:
            clips.append(_Clip(shot, _group(shot), start, end))
    if not clips:
        raise ExportError("every shot is shorter than one frame")
    return clips


def _check_clip_groups(edit: Edit, clips: Optional[Mapping[str, Path]]) -> None:
    """Reject mapped source groups that the edit does not use."""
    if not clips:
        return
    known = {_group(shot) for shot in edit.shots()}
    unknown = sorted(set(clips) - known)
    if unknown:
        listed = ", ".join(sorted(known)) or "none"
        names = ", ".join(unknown)
        raise ExportError(f"unknown source group {names}; this edit has {listed}")


def _timeline_fps(edit: Edit, fps: Optional[float]) -> float:
    return fps or edit.media.fps or edit.media.analysis_fps or 30.0


def _title(edit: Edit, title: Optional[str]) -> str:
    if title:
        return title
    source = edit.media.source.rstrip("/\\")
    name = source.replace("\\", "/").rsplit("/", 1)[-1] if source else ""
    return Path(name).stem or name or "editast"


# --------------------------------------------------------------------------- EDL


def _timecode(frame: int, base: int, drop: int = 0) -> str:
    if drop:
        # Each ten-minute block starts with a full minute. The next nine
        # skip the first two or four labels without losing any frames.
        full = base * 60
        short = full - drop
        blocks, rest = divmod(frame, full + 9 * short)
        short_minutes = 9 * blocks
        if rest >= full:
            short_minutes += 1 + (rest - full) // short
        frame += drop * short_minutes
    seconds, ff = divmod(frame, base)
    minutes, ss = divmod(seconds, 60)
    hh, mm = divmod(minutes, 60)
    sep = ";" if drop else ":"
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ff:02d}"


def _reel(group: str) -> str:
    """CMX 3600 reel names: at most 8 characters, letters, digits and underscores."""
    cleaned = "".join(c if c.isalnum() else "_" for c in group.upper())
    return (cleaned or PLACEHOLDER_GROUP)[:8]


def to_edl(edit: Edit, fps: Optional[float] = None, title: Optional[str] = None,
           record_start: str = "01:00:00:00", drop_frame: bool = False,
           clips: Optional[Mapping[str, Path]] = None) -> str:
    """Return the edit as a CMX 3600 EDL (cuts only).

    The source timecode of each event is the shot's position in the analysed
    video, starting at 00:00:00:00. Set drop_frame at 29.97 or 59.94 fps
    to use drop-frame timecodes on both source and record timelines.
    """
    rate = fps if drop_frame and fps is not None else _timeline_fps(edit, fps)
    if drop_frame and not isfinite(rate):
        raise ExportError("frame rate must be finite")
    fd = frame_duration(rate)
    base = round(1 / fd)
    drop = 0
    if drop_frame:
        if fd not in (Fraction(1001, 30000), Fraction(1001, 60000)):
            raise ExportError("drop-frame timecode requires 29.97 or 59.94 fps")
        drop = 2 if base == 30 else 4
        record_start = record_start.replace(";", ":")
    _check_clip_groups(edit, clips)
    timeline = _clips(edit, fd)
    hh, mm, ss, ff = (int(p) for p in record_start.split(":"))
    minutes = hh * 60 + mm
    rec0 = (minutes * 60 + ss) * base + ff
    if drop:
        if minutes % 10 and ss == 0 and ff < drop:
            raise ExportError(f"record start uses a skipped frame number: {record_start}")
        # Convert the starting label to a frame offset before adding clip times.
        rec0 -= drop * (minutes - minutes // 10)
    mode = "DROP FRAME" if drop else "NON-DROP FRAME"
    lines = [f"TITLE: {_title(edit, title)[:70]}", f"FCM: {mode}", ""]
    for n, clip in enumerate(timeline, 1):
        src_in, src_out = clip.start, clip.end
        rec_in, rec_out = rec0 + clip.start, rec0 + clip.end
        lines.append(
            f"{n:03d}  {_reel(clip.group):<8} V     C        "
            f"{_timecode(src_in, base, drop)} {_timecode(src_out, base, drop)} "
            f"{_timecode(rec_in, base, drop)} {_timecode(rec_out, base, drop)}"
        )
        if clips and clip.group in clips:
            clip_name = Path(clips[clip.group]).name
        else:
            clip_name = f"{clip.group}{PLACEHOLDER_EXT}"
        lines.append(f"* FROM CLIP NAME: {clip_name}")
        lines.append(f"* COMMENT: {clip.shot.id or f's{n}'}")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- FCPXML


def _t(frames: int, fd: Fraction) -> str:
    """Rational FCPXML time for a whole number of frames, e.g. ``36/30s``."""
    if frames == 0:
        return "0s"
    value = frames * fd
    if value.denominator == 1:
        return f"{value.numerator}s"
    # Keep the frame denominator (FCP expects multiples of the frame duration).
    return f"{frames * fd.numerator}/{fd.denominator}s"


def _media_url(media_dir: Path, group: str, clips: Optional[Mapping[str, Path]] = None) -> str:
    if clips and group in clips:
        source = Path(clips[group]).expanduser()
    else:
        source = media_dir / f"{group}{PLACEHOLDER_EXT}"
    posix = source.resolve().as_posix()
    if not posix.startswith("/"):  # Windows drive path: C:/...
        posix = "/" + posix
    return "file://" + quote(posix, safe="/:")


def _transition_frames(tr: Transition, fd: Fraction, clips_by_id: dict[str, _Clip]) -> int:
    """Dissolve length in frames: the detected span, at least 2 and at most what both clips allow."""
    frames = max(2, round(Fraction(tr.end - tr.start) / fd))
    a, b = clips_by_id.get(tr.from_shot or ""), clips_by_id.get(tr.to_shot or "")
    if a and b:
        frames = min(frames, a.length, b.length)
    return frames


def to_fcpxml(edit: Edit, fps: Optional[float] = None, title: Optional[str] = None,
              media_dir: Optional[Path] = None, beat_markers: bool = True,
              clips: Optional[Mapping[str, Path]] = None) -> str:
    """Return the edit as an FCPXML 1.10 document.

    ``media_dir`` is where the placeholder sources (``A.mov``, ``B.mov`` ...)
    are expected; they do not have to exist, the app shows them as offline
    media to relink. Defaults to the current folder.
    """
    rate = _timeline_fps(edit, fps)
    fd = frame_duration(rate)
    _check_clip_groups(edit, clips)
    timeline = _clips(edit, fd)
    name = _title(edit, title)
    media_dir = Path(media_dir) if media_dir is not None else Path.cwd()
    total = timeline[-1].end
    source_frames = max(total, round(Fraction(edit.media.duration) / fd))
    width = edit.media.width or 1080
    height = edit.media.height or 1920

    root = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(resources, "format", id="r1", frameDuration=_t(1, fd), width=str(width), height=str(height))
    ET.SubElement(resources, "effect", id="r2", name="Cross Dissolve", uid=CROSS_DISSOLVE_UID)
    asset_ids: dict[str, str] = {}
    for clip in timeline:
        if clip.group in asset_ids:
            continue
        asset_id = f"r{3 + len(asset_ids)}"
        asset_ids[clip.group] = asset_id
        asset = ET.SubElement(resources, "asset", id=asset_id, name=clip.group, start="0s",
                              duration=_t(source_frames, fd), hasVideo="1", format="r1",
                              videoSources="1")
        ET.SubElement(asset, "media-rep", kind="original-media", src=_media_url(media_dir, clip.group, clips))

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name=name)
    project = ET.SubElement(event, "project", name=name)
    sequence = ET.SubElement(project, "sequence", format="r1", duration=_t(total, fd),
                             tcStart="0s", tcFormat="NDF")
    spine = ET.SubElement(sequence, "spine")

    markers = _markers(edit, fd, beat_markers)
    clips_by_id = {c.shot.id: c for c in timeline if c.shot.id}
    dissolves = {
        tr.to_shot: tr for tr in edit.transitions()
        if tr.kind in DISSOLVE_KINDS and tr.to_shot in clips_by_id and tr.from_shot in clips_by_id
    }
    cursor = 0
    for i, clip in enumerate(timeline):
        if clip.start > cursor:  # hole in the analysed timeline
            ET.SubElement(spine, "gap", name="Gap", offset=_t(cursor, fd), start="0s",
                          duration=_t(clip.start - cursor, fd))
        tr = dissolves.get(clip.shot.id) if i else None
        if tr is not None and timeline[i - 1].end == clip.start:
            frames = _transition_frames(tr, fd, clips_by_id)
            half = frames // 2
            transition = ET.SubElement(spine, "transition", name="Cross Dissolve",
                                       offset=_t(clip.start - half, fd), duration=_t(frames, fd))
            ET.SubElement(transition, "filter-video", ref="r2", name="Cross Dissolve")
        el = ET.SubElement(spine, "asset-clip", ref=asset_ids[clip.group], offset=_t(clip.start, fd),
                           name=f"{clip.shot.id or f's{i + 1}'} ({clip.group})",
                           start=_t(clip.start, fd), duration=_t(clip.length, fd), format="r1",
                           tcFormat="NDF")
        # Clip-local marker time = source time, and source start == timeline offset here.
        for frame, value, chapter in markers:
            if clip.start <= frame < clip.end:
                tag = "chapter-marker" if chapter else "marker"
                ET.SubElement(el, tag, start=_t(frame, fd), duration=_t(1, fd), value=value)
        cursor = clip.end

    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n\n' + body + "\n"


def _markers(edit: Edit, fd: Fraction, beats: bool) -> list[tuple[int, str, bool]]:
    """``(frame, label, is_chapter)`` for sections, the drop, styled transitions and beats."""
    out: dict[int, tuple[list[str], bool]] = {}

    def add(t: float, label: str, chapter: bool = False) -> None:
        frame = round(Fraction(t) / fd)
        labels, was_chapter = out.setdefault(frame, ([], False))
        if label not in labels:
            labels.append(label)
        out[frame] = (labels, was_chapter or chapter)

    for section in edit.timeline.sections:
        add(section.start, section.role.capitalize(), chapter=True)
    for tr in edit.transitions():
        if tr.kind not in DISSOLVE_KINDS and tr.kind not in ("cut", "unknown"):
            add(tr.start, f"{tr.kind} transition")
    if edit.music is not None:
        for drop in edit.music.drops:
            add(drop.time, "Drop", chapter=True)
        if beats:
            downbeats = {round(Fraction(t) / fd) for t in edit.music.downbeats}
            for t in edit.music.beats:
                add(t, "Downbeat" if round(Fraction(t) / fd) in downbeats else "Beat")
    return [(frame, " / ".join(labels), chapter) for frame, (labels, chapter) in sorted(out.items())]


# --------------------------------------------------------------------------- FCP 7 XML (xmeml)


def _xmeml_rate(parent: ET.Element, fd: Fraction) -> None:
    """``<rate>`` with an integer timebase; NTSC rates (x/1001) set ``ntsc`` to TRUE."""
    ntsc = fd.numerator == 1001  # frame_duration() snaps NTSC rates to 1001/N
    rate = ET.SubElement(parent, "rate")
    ET.SubElement(rate, "timebase").text = str(round(1 / fd))
    ET.SubElement(rate, "ntsc").text = "TRUE" if ntsc else "FALSE"


def _xmeml_dissolve_overlaps(
    timeline: list[_Clip],
    dissolves: dict[str, Transition],
    clips_by_id: dict[str, _Clip],
    fd: Fraction,
    source_frames: int,
) -> tuple[list[int], list[int], list[Optional[tuple[int, int]]]]:
    """Head/tail overlap frames and transition ranges for each clip.

    A clipitem followed by a transition uses ``end`` -1, and one preceded by a
    transition uses ``start`` -1. Source ``in``/``out`` grow by that overlap,
    matching Apple's FCP 7 XML notes and OpenTimelineIO's FCP XML writer.
    Overlaps shrink when the analysed source has no spare frames, and a
    transition is dropped when either side cannot contribute a handle.
    """
    head = [0] * len(timeline)
    tail = [0] * len(timeline)
    transitions: list[Optional[tuple[int, int]]] = [None] * len(timeline)
    for i, clip in enumerate(timeline):
        if i == 0:
            continue
        tr = dissolves.get(clip.shot.id)
        previous = timeline[i - 1]
        if tr is None or previous.end != clip.start:
            continue
        frames = _transition_frames(tr, fd, clips_by_id)
        half = frames // 2
        start = max(0, clip.start - half)
        end = start + frames
        # Centre alignment: incoming overlap is the frames before the cut,
        # outgoing overlap is the frames after it (they differ when frames is odd).
        in_offset = clip.start - start
        out_offset = end - clip.start
        in_offset = min(in_offset, clip.start)
        out_offset = min(out_offset, max(0, source_frames - previous.end))
        if in_offset < 1 or out_offset < 1:
            continue
        transitions[i] = (clip.start - in_offset, clip.start + out_offset)
        head[i] = in_offset
        tail[i - 1] = out_offset
    return head, tail, transitions


def to_xmeml(edit: Edit, fps: Optional[float] = None, title: Optional[str] = None,
             media_dir: Optional[Path] = None, beat_markers: bool = True,
             clips: Optional[Mapping[str, Path]] = None) -> str:
    """Return the edit as a Final Cut Pro 7 XML document (``<xmeml version="5">``).

    Premiere Pro imports this format, with the cross-dissolves and markers that
    the EDL cannot carry. ``media_dir`` and ``beat_markers`` work as in
    :func:`to_fcpxml`.
    """
    rate = _timeline_fps(edit, fps)
    fd = frame_duration(rate)
    _check_clip_groups(edit, clips)
    timeline = _clips(edit, fd)
    name = _title(edit, title)
    media_dir = Path(media_dir) if media_dir is not None else Path.cwd()
    total = timeline[-1].end
    source_frames = max(total, round(Fraction(edit.media.duration) / fd))
    width = edit.media.width or 1080
    height = edit.media.height or 1920

    root = ET.Element("xmeml", version="5")
    sequence = ET.SubElement(root, "sequence", id="sequence-1")
    ET.SubElement(sequence, "name").text = name
    ET.SubElement(sequence, "duration").text = str(total)
    _xmeml_rate(sequence, fd)
    video = ET.SubElement(ET.SubElement(sequence, "media"), "video")
    characteristics = ET.SubElement(ET.SubElement(video, "format"), "samplecharacteristics")
    _xmeml_rate(characteristics, fd)
    ET.SubElement(characteristics, "width").text = str(width)
    ET.SubElement(characteristics, "height").text = str(height)
    track = ET.SubElement(video, "track")

    markers = _markers(edit, fd, beat_markers)
    clips_by_id = {c.shot.id: c for c in timeline if c.shot.id}
    dissolves = {
        tr.to_shot: tr for tr in edit.transitions()
        if tr.kind in DISSOLVE_KINDS and tr.to_shot in clips_by_id and tr.from_shot in clips_by_id
    }
    head_overlap, tail_overlap, planned = _xmeml_dissolve_overlaps(
        timeline, dissolves, clips_by_id, fd, source_frames)
    defined_files: dict[str, str] = {}
    for i, clip in enumerate(timeline):
        planned_tr = planned[i]
        if planned_tr is not None:
            start, end = planned_tr
            transition = ET.SubElement(track, "transitionitem")
            ET.SubElement(transition, "start").text = str(start)
            ET.SubElement(transition, "end").text = str(end)
            ET.SubElement(transition, "alignment").text = "center"
            _xmeml_rate(transition, fd)
            effect = ET.SubElement(transition, "effect")
            ET.SubElement(effect, "name").text = "Cross Dissolve"
            ET.SubElement(effect, "effectid").text = "Cross Dissolve"
            ET.SubElement(effect, "effectcategory").text = "Dissolve"
            ET.SubElement(effect, "effecttype").text = "transition"
            ET.SubElement(effect, "mediatype").text = "video"

        item = ET.SubElement(track, "clipitem", id=f"clipitem-{i + 1}")
        ET.SubElement(item, "name").text = f"{clip.shot.id or f's{i + 1}'} ({clip.group})"
        ET.SubElement(item, "duration").text = str(source_frames)
        _xmeml_rate(item, fd)
        ET.SubElement(item, "start").text = "-1" if head_overlap[i] else str(clip.start)
        ET.SubElement(item, "end").text = "-1" if tail_overlap[i] else str(clip.end)
        # Source in/out are the shot's position in the analysed video, extended
        # by the dissolve overlap so each clip covers the transition handles.
        ET.SubElement(item, "in").text = str(clip.start - head_overlap[i])
        ET.SubElement(item, "out").text = str(clip.end + tail_overlap[i])
        if clip.group in defined_files:
            ET.SubElement(item, "file", id=defined_files[clip.group])  # defined earlier; refer to it by id
            continue
        file_id = f"file-{len(defined_files) + 1}"
        defined_files[clip.group] = file_id
        file_el = ET.SubElement(item, "file", id=file_id)
        if clips and clip.group in clips:
            file_name = Path(clips[clip.group]).name
        else:
            file_name = f"{clip.group}{PLACEHOLDER_EXT}"
        ET.SubElement(file_el, "name").text = file_name
        ET.SubElement(file_el, "pathurl").text = _media_url(media_dir, clip.group, clips)
        _xmeml_rate(file_el, fd)
        ET.SubElement(file_el, "duration").text = str(source_frames)
        file_chars = ET.SubElement(
            ET.SubElement(ET.SubElement(file_el, "media"), "video"), "samplecharacteristics")
        _xmeml_rate(file_chars, fd)
        ET.SubElement(file_chars, "width").text = str(width)
        ET.SubElement(file_chars, "height").text = str(height)

    for frame, value, _chapter in markers:
        marker = ET.SubElement(sequence, "marker")
        ET.SubElement(marker, "name").text = value
        ET.SubElement(marker, "in").text = str(frame)
        ET.SubElement(marker, "out").text = "-1"

    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n\n' + body + "\n"


# --------------------------------------------------------------------------- entry point


def export(edit: Edit, fmt: ExportFormat, **kwargs) -> str:
    """Render ``edit`` in ``fmt`` (``"edl"``, ``"fcpxml"``, ``"otio"`` or ``"xml"``)."""
    if fmt == "edl":
        kwargs.pop("media_dir", None)
        kwargs.pop("beat_markers", None)
        return to_edl(edit, **kwargs)
    if fmt == "otio":
        from editast.otio import to_otio  # that module builds on this one

        if kwargs.pop("drop_frame", False):
            raise ExportError("drop-frame timecode is only available for EDL")
        return to_otio(edit, **kwargs)
    if fmt == "fcpxml":
        if kwargs.pop("drop_frame", False):
            raise ExportError("drop-frame timecode is only available for EDL")
        return to_fcpxml(edit, **kwargs)
    if fmt == "xml":
        if kwargs.pop("drop_frame", False):
            raise ExportError("drop-frame timecode is only available for EDL")
        return to_xmeml(edit, **kwargs)
    raise ExportError(f"unknown export format {fmt!r}; choose one of {', '.join(FORMATS)}")
