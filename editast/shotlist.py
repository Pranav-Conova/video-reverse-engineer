"""Shot list: what you have to film to remake an edit with your own footage.

The Edit AST holds the measured half of a shot list; this module says it in plain
words. There is one entry per *clip*, in order of first use, because shots with the
same ``source_group`` are pieces of one clip. ``render`` uses the same mapping and
the same order, so entry 3 is the third file of its ``--clips`` folder.

* **Footage** is what :mod:`editast.render.compiler` asks a clip for: less than the
  time on screen for slow motion and freezes, more for a speed-up, plus the frames a
  dissolve or slide shows before and after a shot. Lengths are rounded up.
* **Slow motion** is mostly found from repeated frames. Footage filmed at a lower
  frame rate than the edit repeats frames too, so where the rate fits normal 24 to
  30 fps footage the list says so, and the camera frame rate is advice.
* **Film it / in the edit**: effects with ``params["source"] == "camera"`` and zooms
  with ``digital=False`` are filmed, all others are added later. But the motion
  analyzer sees how the picture moves, not who moved it: a pan, turn or unclassified
  zoom of an *analysed* shot (one with a ``motion`` summary) may be either, and is
  listed as such.
* **Directions** of camera moves are the camera's, which are opposite to those of the
  picture that ``Pan`` and ``Rotate`` hold: content that moves right means that the
  camera turned left.
* **Text** comes from OCR, so it can be wrong or part of the scene (a licence plate).
  Weak readings and watermarks are left out, the rest is quoted with a question mark.
"""

from __future__ import annotations

import csv
import io
import math
import textwrap
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from editast.ast.nodes import (
    Blur, Edit, EffectBase, Flash, Freeze, Invert, Look, MediaInfo, MotionSummary, Pan, Rotate, Shot, Speed,
    TextOverlay, Transition, Zoom,
)
from editast.render.compiler import _is_descriptive, _plan_timeline, output_format, source_positions
from editast.render.sources import _group_key

CAMERA_RATES = (24, 25, 30, 50, 60, 120, 240)  # frame rates that phones and cameras offer
SLOW, FAST = 0.95, 1.05  # playback rates beyond these are slow motion / a speed-up
TEXT_CONFIDENCE = 0.6  # weaker OCR readings are mostly noise in the example edits
SMALL_TEXT_CONFIDENCE = 0.75  # small or unclassified text is more often part of the scene
TEXT_SECONDS = 0.15  # text that only touches a shot (a caption ending a few frames late) is not in it
BLIP_SECONDS = 0.15  # shorter "shots" are the frames of a flash or glitch, not footage
BLACK, DARK, TINTED = 0.03, 0.15, 0.25  # Look.brightness (two limits) and Look.temperature


# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class SlowPart:
    """The slow motion of a shot."""

    rate: float  # slowest playback rate
    camera_fps: int  # frame rate that keeps it smooth
    enough: bool  # False: even the highest camera rate is below what the rate asks for
    maybe_normal: bool  # it may just be footage filmed at 24 to 30 fps


@dataclass(frozen=True)
class ListedShot:
    """One shot of the edit in a creator's words."""

    number: int  # position in the edit, from 1
    start: float
    end: float
    footage: float  # seconds of footage it uses up
    slow: Optional[SlowPart]
    film: tuple[str, ...]  # done by the camera
    either: tuple[str, ...]  # seen in the picture: filmed or added later
    edit: tuple[str, ...]  # added later
    text: tuple[tuple[str, str], ...]  # (place, words or "")
    look: tuple[str, ...]
    starts_with: str  # transition into the shot
    frame_at: float  # a moment that shows the footage, away from transitions and flashes
    to_film: bool = False  # it has a camera move that ``render`` does not add

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class Clip:
    """One piece of footage to film and the shots that are cut from it."""

    number: int  # order of first use, from 1
    shots: tuple[ListedShot, ...]

    @property
    def footage(self) -> float:
        """Seconds the clip must last: each shot takes new footage."""
        return sum(s.footage for s in self.shots)

    @property
    def longest(self) -> ListedShot:
        return max(self.shots, key=lambda s: s.footage)

    @property
    def slow(self) -> Optional[SlowPart]:
        return min((s.slow for s in self.shots if s.slow), key=lambda p: p.rate, default=None)

    @property
    def is_blip(self) -> bool:
        return all(s.seconds < BLIP_SECONDS for s in self.shots)


@dataclass(frozen=True)
class ShotList:
    seconds: float
    frame: str  # e.g. "vertical 9:16"
    clips: tuple[Clip, ...]

    @property
    def shots(self) -> list[ListedShot]:
        """All shots in the order of the edit."""
        return sorted((s for c in self.clips for s in c.shots), key=lambda s: s.number)

    @property
    def footage(self) -> float:
        return sum(c.footage for c in self.clips)


def shot_list(edit: Edit) -> ShotList:
    """What to film for ``edit``; no clips when the edit has no shots or no length."""
    frame = _frame_format(edit.media)
    try:
        _, fps, n = output_format(edit, size=(2, 2))
    except ValueError:  # nothing to render
        return ShotList(0.0, frame, ())
    if not edit.shots():
        return ShotList(n / fps, frame, ())
    plan = _plan_timeline(edit, fps, n)
    transitions = edit.transitions()
    into = {t.to_shot: t.kind.replace("_", " ") for t in transitions if t.to_shot}
    clips: dict[str, list[ListedShot]] = {}
    for i, (shot, own, pre, post) in enumerate(zip(plan.shots, plan.own, plan.pre, plan.post)):
        positions = source_positions(shot, fps, own)
        # Same sum as in compiler._ShotRenderer / _Footage; tests compare it with what render asks for.
        frames = math.ceil(pre + positions[-1] + post - 1e-6) + 1 if positions.size else 0
        film, either, added, to_film = _moves(shot, edit.media, np.diff(positions))
        clips.setdefault(_group_key(shot), []).append(ListedShot(
            number=i + 1, start=shot.start, end=shot.end, footage=frames / fps,
            slow=_slow_part(shot, np.diff(positions), fps, max(fps, edit.media.fps)),
            film=film, either=either, edit=added, text=_texts(shot, edit.overlays), look=_look(shot),
            starts_with=into.get(shot.id, ""), frame_at=_clear_moment(shot, transitions),
            to_film=to_film))
    return ShotList(n / fps, frame, tuple(Clip(k, tuple(shots)) for k, shots in enumerate(clips.values(), 1)))


# --------------------------------------------------------------------------- one shot


def _slow_part(shot: Shot, rates: np.ndarray, fps: float, edit_fps: float) -> Optional[SlowPart]:
    """Slow motion from the playback rate of every frame (0 = frozen) and the camera rate it asks for."""
    slow = rates[(rates > 1e-6) & (rates < SLOW)]
    if not slow.size:
        return None
    rate = float(slow.min())
    need = edit_fps / rate / 1.01  # a rate measured a little too low must not ask for the next step
    camera = next((c for c in CAMERA_RATES if c >= need), None)
    repeats = any(isinstance(e, Speed) and e.params.get("method") == "frame_repeat" for e in shot.effects)
    return SlowPart(rate, camera or CAMERA_RATES[-1], camera is not None, repeats and 23 <= rate * fps <= 31)


def _moves(shot: Shot, media: MediaInfo,
           rates: np.ndarray) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]:
    """What the camera does, what may be camera or edit, what is added in the edit, and :attr:`ListedShot.to_film`."""
    aspect = media.height / media.width if media.width > 0 and media.height > 0 else 1.0
    film: list[str] = []
    either: list[str] = []
    added: list[str] = []
    edited: set[str] = set()  # kinds of movement that the edit adds
    for e in sorted(shot.effects, key=lambda e: e.start):
        if isinstance(e, Speed):  # told by the playback rates
            continue
        if _is_descriptive(e) or (isinstance(e, Zoom) and e.digital is False):
            film.append(_words(e, aspect, camera=True))
        elif shot.motion is not None and (isinstance(e, (Pan, Rotate)) or (isinstance(e, Zoom) and e.digital is None)):
            either.append(_words(e, aspect, camera=True))
        else:
            edited.add(e.type)
            added.append(_words(e, aspect, camera=False))
    only_filmed = any(_is_descriptive(e) for e in shot.effects)
    if rates.size and rates.max() > FAST:
        added.append(f"speed-up to {rates.max():.2g}x")
    if _is_black(shot.look) or shot.duration < BLIP_SECONDS:  # a title card, a flash: no camera work
        film, either = [], []
    elif shot.motion is not None and not film and not either:
        film, either = _camera(shot.motion, edited, aspect)
        only_filmed = film != ["still camera"]  # no effect stands for the move, so ``render`` cannot repeat it
    film, either, added = (list(dict.fromkeys(filter(None, words))) for words in (film, either, added))
    return tuple(film), tuple(w for w in either if w not in film), tuple(added), only_filmed and bool(film or either)


def _camera(motion: MotionSummary, edited: set[str], aspect: float) -> tuple[list[str], list[str]]:
    """The camera of a shot without a listed move, from its motion summary.

    The summary also holds moves too small or too messy to become an effect: only
    clear ones get a name.
    """
    kind = motion.camera
    if kind == "static" or kind in edited or (kind == "handheld" and "shake" in edited):
        return ["still camera"], []
    if kind == "handheld":
        return ["handheld camera"], []
    named = []
    if "zoom" not in edited and not 1 / 1.1 < motion.zoom_ratio < 1.1:
        named.append("zoom in" if motion.zoom_ratio > 1 else "zoom out")
    if "pan" not in edited and max(map(abs, motion.pan)) >= 0.1:
        named.append(_pan_words(*motion.pan, aspect, camera=True))
    if named:
        return [], named
    if kind == "complex":
        return ([] if edited else ["moving camera"]), []
    return ["still camera"], []


def _words(e: EffectBase, aspect: float, camera: bool) -> str:
    """Plain words for an effect; movements as the camera makes them or as the picture shows them."""
    if isinstance(e, Zoom):
        return "" if e.scale_to == e.scale_from else "zoom in" if e.scale_to > e.scale_from else "zoom out"
    if isinstance(e, Pan):
        return _pan_words(e.dx, e.dy, aspect, camera)
    if isinstance(e, Rotate):  # positive = the picture turns counter-clockwise
        clockwise = (e.angle_to > e.angle_from) == camera
        return f"{'turn' if camera else 'picture turns'} {'clockwise' if clockwise else 'counter-clockwise'}"
    if isinstance(e, Flash):
        level = sum(e.color) / 3
        return "black flash" if level < 64 else "white flash" if level > 190 else "colour flash"
    if isinstance(e, Freeze):
        return f"{e.duration:.1f} s freeze frame"
    return {"shake": "handheld camera" if camera else "camera shake", "rgb_split": "RGB split",
            "invert": "inverted colours"}.get(e.type, e.type)


def _pan_words(dx: float, dy: float, aspect: float, camera: bool) -> str:
    """Direction of a pan: the main axis, and the other one when it is at least 40 % of it."""
    dy *= aspect  # both in frame widths
    big = max(abs(dx), abs(dy))
    sign = -1 if camera else 1  # the picture moves the other way
    across = "" if abs(dx) < 0.4 * big or not big else "right" if sign * dx > 0 else "left"
    along = "" if abs(dy) < 0.4 * big or not big else "down" if sign * dy > 0 else "up"
    if camera:
        return " and ".join(w for w in (across and f"pan {across}", along and f"tilt {along}") if w)
    return f"picture moves {' and '.join(w for w in (across, along) if w)}" if across or along else ""


def _texts(shot: Shot, overlays: Iterable[TextOverlay]) -> tuple[tuple[str, str], ...]:
    """``(place, words)`` of the text on screen during ``shot``, the surest reading first."""
    shown = [ov for ov in overlays if ov.role != "watermark"
             and ov.confidence >= (SMALL_TEXT_CONFIDENCE if ov.role in ("label", "unknown") else TEXT_CONFIDENCE)
             and ov.overlap(shot.start, shot.end) >= min(TEXT_SECONDS, 0.5 * shot.duration) > 0]
    shown.sort(key=lambda ov: -ov.confidence)
    return tuple(dict.fromkeys((_place(ov), _readable(ov.text or "")) for ov in shown))


def _readable(text: str) -> str:
    """``text`` on one line, or "" for the likes of "AEAEAEAE" that OCR reads into a pattern.

    Control characters are dropped: a terminal would act on them.
    """
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    letters = [c for c in text.lower() if c.isalnum()]
    return text if len(letters) <= 3 or len(set(letters)) > 3 else ""


def _place(ov: TextOverlay) -> str:
    x, _, w, _ = ov.bbox
    side = "" if w <= 0 else " left" if x + w <= 0.5 else " right" if x >= 0.5 else ""
    name = "middle" if ov.position == "center" else ov.position
    return name + side if side or name not in ("upper", "lower") else f"{name} third"


def _is_black(look: Optional[Look]) -> bool:
    return look is not None and look.brightness <= BLACK and look.contrast <= 0.1


def _look(shot: Shot) -> tuple[str, ...]:
    """Only what is pronounced: most shots have no entry."""
    look = shot.look
    if shot.duration < BLIP_SECONDS:
        return (f"under {BLIP_SECONDS} s, probably a flash or a glitch",)
    if look is None:
        return ()
    if _is_black(look):
        return ("almost black, maybe a title card with nothing to film",)
    words = ["black and white or almost no colour"] if look.bw else []
    if look.brightness < DARK:
        words.append("dark")
    if not look.bw and abs(look.temperature) >= TINTED:
        words.append("warm colours" if look.temperature > 0 else "cold colours")
    return tuple(words)


def _clear_moment(shot: Shot, transitions: Iterable[Transition]) -> float:
    """A moment near the middle of ``shot`` that no transition, flash, blur or invert covers."""
    start, end = shot.start, shot.end
    for t in transitions:
        if t.start <= start < t.end:
            start = t.end
        if t.start < end <= t.end:
            end = t.start
    if end <= start:
        start, end = shot.start, shot.end
    covered = [e for e in shot.effects if isinstance(e, (Flash, Blur, Invert))]
    moments = [start + share * (end - start) for share in (0.5, 0.35, 0.65, 0.2, 0.8)]
    return next((m for m in moments if not any(e.contains(m) for e in covered)), moments[0])


def _frame_format(media: MediaInfo) -> str:
    w, h = media.width, media.height
    if w <= 0 or h <= 0:
        return ""
    shape = "vertical" if h > 1.05 * w else "horizontal" if w > 1.05 * h else "square"
    parts = media.aspect.split(":")
    common = len(parts) == 2 and all(p.isdigit() and int(p) <= 21 for p in parts)
    return f"{shape} {media.aspect if common else f'{w}x{h}'}"


# --------------------------------------------------------------------------- words


def seconds(value: float) -> str:
    """``value`` rounded up to a tenth of a second, so that a clip of this length is long enough."""
    return f"{math.ceil(10 * value - 1e-6) / 10:.1f} s"


def clock(t: float) -> str:
    tenths = int(10 * t + 1e-6)
    return f"{tenths // 600}:{tenths // 10 % 60:02d}.{tenths % 10}"


def headline(shots: ShotList) -> str:
    n, k = len(shots.shots), len(shots.clips)
    parts = [f"{shots.seconds:.1f} s", f"{n} shot{'s' * (n != 1)} from {k} clip{'s' * (k != 1)}",
             f"at least {seconds(shots.footage)} to film", shots.frame]
    return ", ".join(p for p in parts if p)


def need(clip: Clip) -> str:
    """How much to film, e.g. ``at least 6.3 s in 6 pieces, the longest 1.4 s``."""
    text = f"at least {seconds(clip.footage)}"
    if len(clip.shots) > 1:
        return f"{text} in {len(clip.shots)} pieces, the longest {seconds(clip.longest.footage)}"
    shown = clip.shots[0].seconds
    return f"{text} ({shown:.1f} s on screen)" if abs(shown - clip.footage) > max(0.25, 0.1 * shown) else text


def facts(clip: Clip) -> list[tuple[str, str]]:
    """``(label, text)`` lines of one clip; parts that not all of its shots have name their shots."""
    texts: dict[str, str] = {}
    for shot in clip.shots:
        for place, words in shot.text:
            texts.setdefault(place, words)
    slow = clip.slow
    lines = [
        ("Film it", _merge(clip, lambda s: s.film)),
        ("Film it or add it later", _merge(clip, lambda s: s.either)),
        ("Slow motion", _slow_words(slow, [s.number for s in clip.shots if s.slow], len(clip.shots)) if slow else ""),
        ("In the edit", _merge(clip, lambda s: s.edit)),
        ("Keep free for text", _join(f"{p} (\"{textwrap.shorten(w, 30, placeholder='...')}\"?)" if w else p
                                     for p, w in texts.items())),
        ("Look", _merge(clip, lambda s: s.look)),
    ]
    return [(label, text) for label, text in lines if text]


def _slow_words(slow: SlowPart, numbers: list[int], total: int) -> str:
    where = "" if len(numbers) == total else f" in {_shot_numbers(numbers)}"
    text = f"about {slow.rate:.2g}x{where}. Film at {slow.camera_fps} fps{'' if slow.enough else ' or more'}"
    return text + (", unless this is normal 24 to 30 fps footage" if slow.maybe_normal else " to keep it smooth")


def _merge(clip: Clip, pick: Callable[[ListedShot], Sequence[str]]) -> str:
    found: dict[str, list[int]] = {}
    for shot in clip.shots:
        for phrase in pick(shot):
            found.setdefault(phrase, []).append(shot.number)
    return _join(phrase if len(set(numbers)) == len(clip.shots) else f"{phrase} ({_shot_numbers(numbers)})"
                 for phrase, numbers in found.items())


def _join(phrases: Iterable[str]) -> str:
    phrases = list(phrases)
    return ("; " if any("," in p or "(" in p for p in phrases) else ", ").join(phrases)


def _shot_numbers(numbers: Iterable[int]) -> str:
    unique = list(dict.fromkeys(numbers))
    return f"shot{'s' * (len(unique) != 1)} {', '.join(map(str, unique))}"


def notes(shots: ShotList) -> list[str]:
    """What the list cannot know, and how the clips go into ``render``."""
    out = []
    blips = [c.number for c in shots.clips if c.is_blip]
    if blips:
        many = len(blips) > 1
        out.append(f"Clip{'s' * many} {', '.join(map(str, blips))} last{'s' * (not many)} under {BLIP_SECONDS} s: "
                   "probably a flash or a glitch, nothing to film.")
    out.append("This list does not know who or what is in the picture, the shot size, the light or the place: "
               "look at the original video for that. Shots that look alike count as one clip.")
    if any(s.text for s in shots.shots):
        out.append("Text is read by software: it can be wrong, or part of the scene like a licence plate.")
    if any(w.startswith(("pan", "tilt", "turn")) for s in shots.shots for w in s.film + s.either):
        out.append("Directions are the camera's: when it pans left, the picture moves to the right.")
    digits = max(2, len(str(len(shots.clips))))
    render = (f"For `editast render`, name your clips {1:0{digits}}.mp4, {2:0{digits}}.mp4 ... after their numbers "
              f"here{', with any footage in place of those you do not film' if blips else ''}.")
    to_film = [s.number for s in shots.shots if s.to_film]
    if len(to_film) < len(shots.shots):
        render += " It adds the zooms, pans and turns itself, so film with a still camera for it"
        render += f", except {_shot_numbers(to_film)}: film the moves listed there." if to_film else "."
    elif to_film:
        render += " It does not add the camera moves listed here, so film those."
    return [*out, render]


def summary_lines(shots: ShotList, width: int = 80) -> list[str]:
    """The shot list for a terminal that is ``width`` columns wide."""
    lines = [headline(shots), ""]
    for clip in shots.clips:
        if clip.is_blip:
            continue
        numbers = _shot_numbers(s.number for s in clip.shots).capitalize()
        used = f"{numbers}{', the first' if len(clip.shots) > 1 else ''} at {clock(clip.shots[0].start)}"
        entry = [f"Clip {clip.number}: {need(clip)}. {used}"]
        if len(entry[0]) > width:
            entry = [f"Clip {clip.number}: {need(clip)}", used]
        entry += [f"{label}: {text}" for label, text in facts(clip)]
        for k, line in enumerate(entry):
            lines += textwrap.wrap(line, width, initial_indent="  " * (k > 0), subsequent_indent="    ",
                                   break_on_hyphens=False)
    lines.append("")
    for note in notes(shots):
        lines += textwrap.wrap(note, width, break_on_hyphens=False)
    return lines


# --------------------------------------------------------------------------- CSV


COLUMNS = ("shot", "clip", "starts at second", "seconds on screen", "seconds to film", "fps for slow motion",
           "film it", "film it or add it later", "in the edit", "starts with", "text on screen?", "text position",
           "look")


def to_csv(shots: ShotList) -> str:
    """One row per shot, for Google Sheets or Notion."""
    clip_of = {s.number: c.number for c in shots.clips for s in c.shots}
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    for s in shots.shots:
        writer.writerow([_cell(v) for v in (
            s.number, clip_of[s.number], f"{s.start:.2f}", f"{s.seconds:.2f}",
            f"{math.ceil(100 * s.footage - 1e-6) / 100:.2f}",  # up, so that the sum is enough too
            s.slow.camera_fps if s.slow else "", _join(s.film), _join(s.either), _join(s.edit),
            s.starts_with, " / ".join(w for _, w in s.text if w), ", ".join(dict.fromkeys(p for p, _ in s.text)),
            _join(s.look))])
    return out.getvalue()


def _cell(value: object) -> str:
    """Spreadsheets run cells that start like a formula; on-screen text must never do that."""
    text = str(value)
    return "'" + text if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text
