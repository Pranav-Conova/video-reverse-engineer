"""X-ray: play a video with its edit running underneath, in sync.

A still timeline shows what an edit contains, but not how it feels when a cut lands on the beat.
:func:`render_xray` writes a video with the original on top and, below it, the timeline of its Edit
AST moving past a fixed playhead, like an editing program during playback. Use it to explain an edit,
or to check an analysis by eye and ear: a cut that was missed or invented is obvious when it plays.

The panel, from top to bottom:

* the section, what the edit does right now, the tempo (the dot jumps on every beat) and the cut count;
* the rule behind it (:attr:`Edit.patterns`), while it applies;
* **beats** (tall = first beat of a bar), with the drop;
* **cuts**: every change of shot, with its kind unless it is a hard cut. A filled dot is on the beat,
  a ring is off the beat, no dot means that there is no beat grid;
* **clips**: the shots as a film strip. Shots with the same letter come from the same source clip; the
  letters of the clip on screen light up, so you can see when the edit comes back to it;
* **effects** and **text**;
* the whole video in one strip.

The effect and text lanes have room for a few that overlap. ``+2`` beside a lane means that two more are
in view but not drawn; the line that says what the edit does right now counts all effects.

Lanes without content are left out, which leaves more room for the picture. The panel is drawn with
OpenCV's built-in font, which has ASCII letters only: other characters of on-screen texts are dropped.
"""

from __future__ import annotations

import bisect
import functools
import math
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence, Union

import cv2
import numpy as np

from editast.ast.nodes import Edit, EffectBase, Shot, Speed, Transition, Zoom
from editast.media import MediaError, VideoWriter, fit_size, iter_video, probe
from editast.report.html import SECTION_ROLES

__all__ = ["render_xray", "xray_frames", "canvas_size"]

Size = tuple[int, int]  # (width, height)
Color = tuple[int, int, int]
ProgressFn = Callable[[str], None]

PORTRAIT, LANDSCAPE = (1080, 1920), (1920, 1080)
MIN_SIDE = 240  # px; the letters cannot be read below this

# The dark colours of the HTML report (report/html.py).
PAGE, SURFACE, STRIPE, GRID, AXIS = (13, 13, 13), (26, 26, 25), (32, 32, 30), (44, 44, 42), (74, 74, 70)
INK, INK2, MUTED = (240, 239, 236), (195, 194, 183), (137, 135, 129)
HUES: tuple[Color, ...] = ((57, 135, 229), (217, 89, 38), (25, 158, 112), (201, 133, 0),
                           (213, 81, 129), (0, 131, 0), (144, 133, 233), (230, 103, 103))
EFFECT, CUT, ON_BEAT, DROP, TEXT, PLAYHEAD = HUES[0], HUES[1], HUES[2], HUES[3], HUES[6], HUES[7]

SECONDS_SHOWN = {False: 5.0, True: 8.0}  # by "is the canvas wide?"
HOLD = 0.45  # s an event stays readable in the headline, even when it lasts one frame
RULE_SECONDS = 4.0  # several rules that apply at the same time take turns
FONT = cv2.FONT_HERSHEY_DUPLEX


def canvas_size(width: int, height: int, size: Optional[Size] = None) -> Size:
    """``size`` made even, or full HD in the orientation of the video (a square one gets a portrait canvas)."""
    if size is None:
        return LANDSCAPE if width > height else PORTRAIT
    if min(size) < MIN_SIDE:
        raise ValueError(f"the X-ray needs at least {MIN_SIDE} px on each side, got {size[0]}x{size[1]}")
    return size[0] // 2 * 2, size[1] // 2 * 2


# --------------------------------------------------------------------------- drawing helpers


@functools.lru_cache(maxsize=4096)
def _measure(text: str, cap: int) -> tuple[float, int, int]:
    """Font scale, thickness and width of ``text`` with capitals ``cap`` px tall."""
    (_, base), _ = cv2.getTextSize("H", FONT, 1.0, 1)
    scale = cap / base
    thickness = max(1, round(scale * 1.3))
    return scale, thickness, cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def _write(img: np.ndarray, text: str, x: float, y: float, cap: int, color: Color, align: str = "left") -> int:
    """Draw ``text`` centred vertically on ``y`` and return its width."""
    scale, thickness, width = _measure(text, cap)
    x -= {"left": 0, "center": width / 2, "right": width}[align]
    cv2.putText(img, text, (round(x), round(y + cap / 2)), FONT, scale, color, thickness, cv2.LINE_AA)
    return width


def _box(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, color: Color, line: int = cv2.FILLED) -> None:
    cv2.rectangle(img, (round(x0), round(y0)), (max(round(x0), round(x1) - 1), round(y1) - 1), color, line)


def _mix(color: Color, share: float, ground: Color = SURFACE) -> Color:
    """``share`` of ``color`` on ``ground``."""
    return tuple(round(share * c + (1 - share) * g) for c, g in zip(color, ground))  # type: ignore[return-value]


def _ascii(text: Optional[str]) -> str:
    return " ".join((text or "").encode("ascii", "ignore").decode().split())


def _cut_name(kind: str) -> str:
    if kind == "cut":
        return "cut"
    if kind.startswith("fade_"):
        return f"fade through {kind[5:]}"
    return "transition" if kind == "unknown" else f"{kind} transition"


def _effect_name(effect: EffectBase) -> str:
    """``zoom in``, ``slow motion 0.5x``, ``camera pan`` (a move of the filming camera, not an effect)."""
    if isinstance(effect, Zoom):
        name = "zoom in" if effect.scale_to >= effect.scale_from else "zoom out"
    elif isinstance(effect, Speed):
        rates = (effect.rate_from, effect.rate_to)
        if abs(rates[0] - rates[1]) > 0.05:
            return "speed ramp"
        return f"{'slow motion' if rates[0] < 1 else 'speed up'} {rates[0]:.2g}x"
    else:
        name = effect.type.replace("_", " ")
    return f"camera {name}" if effect.params.get("source") == "camera" else name


# --------------------------------------------------------------------------- panel


class _Panel:
    """Draws the panel for any moment of the edit."""

    def __init__(self, edit: Edit, size: Size, aspect: float) -> None:
        width, height = size
        self.edit, self.width, self.wide = edit, width, width > height
        self.shots: list[Shot] = edit.shots()
        self.starts = [s.start for s in self.shots]
        self.duration = max(edit.media.duration, self.shots[-1].end)
        self.cuts = _shot_changes(edit)
        music = edit.music
        self.beats: list[float] = sorted(music.beats) if music else []
        self.downbeats = {round(t, 3) for t in music.downbeats} if music else set()
        self.drops: list[float] = [d.time for d in music.drops] if music else []
        self.bpm = music.bpm if music else None
        effects = [(e.start, e.end, _effect_name(e)) for _, e in edit.effects()]
        texts = [(o.start, o.end, _ascii(o.text) or "text") for o in edit.overlays]
        self.all_effects = sorted(effects)
        self.effects, self.more_effects = _stack(effects, 2 if self.wide else 3)
        self.texts, self.more_texts = _stack(texts, 1 if self.wide else 2)
        n_effects, n_texts = len(self.effects), len(self.texts)
        self.rules = _rule_spans(edit, self.drops, self.duration)

        unit = height * (0.032 if self.wide else 0.024)
        self.cap = max(4, round(0.40 * unit))
        rows = [("head", 1.6), ("beats", 0.9 if self.beats or self.drops else 0), ("cuts", 1.0 if self.cuts else 0),
                ("clips", 3.4), ("effects", 0.95 * n_effects), ("text", 0.95 * n_texts), ("whole", 1.5)]
        rows.insert(1, ("rule", (1.0 if self.wide else 1.9) if self.rules else 0))
        if not self.wide:  # a wide canvas has room for the headline in the first row
            rows.insert(1, ("now", 1.7))
        self.rows: dict[str, tuple[int, int]] = {}
        y = 0.35 * unit
        for name, units in rows:
            if units:
                self.rows[name] = (round(y), round(y + units * unit))
                y += units * unit
        self.height = min(round(y + 0.35 * unit) // 2 * 2, height // 2)

        self.margin = round(0.4 * unit)
        names = ["beats", "clips", "effects"] + ["text +9"] * (len(self.texts) == 1 and bool(self.more_texts))
        self.left = self.margin + max(_measure(name, self.cap)[2] for name in names) + self.margin
        self.right = width - self.margin
        self.head = self.left + round(0.35 * (self.right - self.left))  # x of the playhead
        self.pps = (self.right - self.left) / SECONDS_SHOWN[self.wide]
        y0, y1 = self.rows["clips"]
        tile_h = max(2, y1 - y0 - 4)
        self.tile: Size = (max(2, round(tile_h * aspect)), tile_h)
        self.strip: list[list[np.ndarray]] = [[] for _ in self.shots]  # film strip of every shot, dimmed
        self.lit: list[list[np.ndarray]] = [[] for _ in self.shots]
        self.base = self._background()

    # The film strip is collected in a first, small pass over the video.

    def tile_times(self) -> list[tuple[float, int]]:
        """``(time, shot index)`` of every picture of the film strip, in order of time."""
        step = self.tile[0] / self.pps
        out = []
        for i, shot in enumerate(self.shots):
            for k in range(max(1, math.ceil(shot.duration / step - 1e-6))):
                a, b = shot.start + k * step, min(shot.end, shot.start + (k + 1) * step)
                out.append((0.5 * (a + b), i))
        return sorted(out)

    def add_tile(self, shot: int, picture: np.ndarray) -> None:
        self.lit[shot].append(picture.copy())
        self.strip[shot].append((picture * 0.45).astype(np.uint8))

    # Drawing.

    def _background(self) -> np.ndarray:
        img = np.full((self.height, self.width, 3), SURFACE, np.uint8)
        for i, name in enumerate(n for n in ("beats", "cuts", "clips", "effects", "text") if n in self.rows):
            y0, y1 = self.rows[name]
            if i % 2 == 0:
                _box(img, self.left, y0, self.right, y1, STRIPE)
            if name not in ("effects", "text"):  # these two change
                _write(img, name, self.left - self.margin, 0.5 * (y0 + y1), self.cap, MUTED, "right")
        return img

    def draw(self, t: float) -> np.ndarray:
        """The panel at ``t`` seconds."""
        img = self.base.copy()
        self._grid(img, t)
        if "beats" in self.rows:
            self._beats(img, t)
        if "cuts" in self.rows:
            self._cuts(img, t)
        self._clips(img, t)
        self._bars(img, t, "effects", self.effects, EFFECT, self.more_effects)
        self._bars(img, t, "text", self.texts, TEXT, self.more_texts)
        y0 = next(self.rows[n][0] for n in ("beats", "cuts", "clips") if n in self.rows)
        y1 = self.rows["whole"][0]
        w = max(2, round(0.10 * self.cap)) * 2
        _box(img, self.head - w / 2, y0, self.head + w / 2, y1 - 4, PLAYHEAD)
        self._headline(img, t)
        self._whole(img, t)
        return img

    def _x(self, time: float, t: float) -> float:
        """Horizontal position in the lanes (0 = their left edge) of ``time`` when the playhead is at ``t``."""
        return self.head - self.left + (time - t) * self.pps

    def _lane(self, img: np.ndarray, name: str) -> np.ndarray:
        """View of one lane: drawing on it is clipped to the lane."""
        y0, y1 = self.rows[name]
        return img[y0:y1, self.left:self.right]

    def _visible(self, start: float, end: float, t: float) -> bool:
        return self._x(end, t) >= 0 and self._x(start, t) <= self.right - self.left

    def _grid(self, img: np.ndarray, t: float) -> None:
        """Thin lines on the beats through all lanes, so that a cut on the beat is easy to see."""
        y0 = self.rows["beats"][0] if "beats" in self.rows else 0
        lanes = img[y0:self.rows["whole"][0] - 4, self.left:self.right]
        for time in self.beats:
            if self._visible(time, time, t):
                x = self._x(time, t)
                _box(lanes, x, 0, x + 2, lanes.shape[0], AXIS if round(time, 3) in self.downbeats else GRID)
        for time in self.drops:
            if self._visible(time, time, t):
                x = self._x(time, t)
                _box(lanes, x - 1, 0, x + 3, lanes.shape[0], _mix(DROP, 0.6))

    def _beats(self, img: np.ndarray, t: float) -> None:
        lane = self._lane(img, "beats")
        h = lane.shape[0]
        for time in self.beats:
            if self._visible(time, time, t):
                x, first = self._x(time, t), round(time, 3) in self.downbeats
                _box(lane, x - 1, h * (0.15 if first else 0.45), x + (3 if first else 1), h * 0.85, INK if first else MUTED)
        for time in self.drops:
            x = self._x(time, t)
            if -8 * self.cap < x <= lane.shape[1]:
                r = 0.32 * h
                points = np.array([(x - r, 0.12 * h), (x + r, 0.12 * h), (x, 0.12 * h + 1.6 * r)])
                cv2.fillPoly(lane, [np.round(points).astype(np.int32)], DROP, cv2.LINE_AA)
                _write(lane, "drop", x + 1.6 * r, 0.5 * h, self.cap, DROP)

    def _cuts(self, img: np.ndarray, t: float) -> None:
        lane = self._lane(img, "cuts")
        h, r = lane.shape[0], max(2, round(0.45 * self.cap))
        for cut, following in zip(self.cuts, [*self.cuts[1:], None]):
            x = self._x(cut.time, t)
            if not -12 * self.cap < x <= lane.shape[1] + r:
                continue
            color = INK2 if cut.kind == "cut" else CUT
            if cut.on_beat is None:
                _box(lane, x - 1, 0.25 * h, x + 1, 0.75 * h, color)
            else:
                cv2.circle(lane, (round(x), round(0.5 * h)), r, ON_BEAT if cut.on_beat else color,
                           cv2.FILLED if cut.on_beat else 2, cv2.LINE_AA)
            if cut.kind != "cut":  # named when there is room before the next dot
                room = math.inf if following is None else (following.time - cut.time) * self.pps - 4 * r
                name = cut.kind.replace("_", " ")
                cap = next((c for c in (self.cap, round(0.8 * self.cap)) if _measure(name, c)[2] <= room), None)
                if cap:
                    _write(lane, name, x + 2 * r, 0.5 * h, cap, CUT)

    def _clips(self, img: np.ndarray, t: float) -> None:
        lane = self._lane(img, "clips")
        h, now = lane.shape[0], self.shot_at(t)
        group = self.shots[now].source_group
        order = [i for i in range(len(self.shots)) if i != now] + [now]  # the frame of the current shot goes on top
        for i in order:
            shot = self.shots[i]
            if not self._visible(shot.start, shot.end, t):
                continue
            x0, x1 = self._x(shot.start, t) + 1, self._x(shot.end, t) - 1
            block = lane[2:h - 2, max(0, round(x0)):max(0, round(x1))]
            if not block.size:
                continue
            block[:] = STRIPE
            for k, picture in enumerate(self.lit[i] if i == now else self.strip[i]):
                a = round(x0) + k * self.tile[0] - max(0, round(x0))
                b = min(a + self.tile[0], block.shape[1])
                if b > 0 and a < block.shape[1]:
                    block[:, max(a, 0):b] = picture[:block.shape[0], max(-a, 0):b - a]
            letter = _ascii(shot.source_group)
            if letter:
                w = _measure(letter, self.cap)[2] + self.cap
                same = shot.source_group == group
                if block.shape[1] >= w:
                    _box(block, 0, 0, w, 1.8 * self.cap, PLAYHEAD if same else PAGE)
                    _write(block, letter, w / 2, 0.9 * self.cap, self.cap, PAGE if same else INK2, "center")
            if i == now:
                _box(lane, x0 - 1, 1, x1 + 1, h - 1, INK, max(2, round(0.15 * self.cap)))

    def _bars(self, img: np.ndarray, t: float, name: str, rows: Sequence[Sequence[tuple[float, float, str]]],
              color: Color, more: Sequence[tuple[float, float, str]]) -> None:
        if name not in self.rows:
            return
        y0, y1 = self.rows[name]
        x, y, hidden = self.left - self.margin, 0.5 * (y0 + y1), self.not_drawn(more, t)
        if hidden and len(rows) == 1:
            _write(img, f"{name} +{hidden}", x, y, self.cap, INK, "right")
        else:
            _write(img, name, x, y - 0.8 * self.cap * bool(hidden), self.cap, MUTED, "right")
            if hidden:
                _write(img, f"+{hidden}", x, y + 0.8 * self.cap, self.cap, INK, "right")
        lane = self._lane(img, name)
        h = lane.shape[0] / len(rows)
        for i, row in enumerate(rows):
            for start, end, label in row:
                if not self._visible(start, end, t):
                    continue
                x0, x1 = self._x(start, t), max(self._x(end, t), self._x(start, t) + 4)
                active = start <= t < max(end, start + 0.05)
                _box(lane, x0, (i + 0.12) * h, x1, (i + 0.88) * h, color if active else _mix(color, 0.45))
                at = max(x0, 0) + 0.5 * self.cap  # the name stays in view while its bar leaves on the left
                room = int(x1 - at - 0.3 * self.cap)
                label = _fit(label, self.cap, room) if name == "text" else _first_words(label, self.cap, room)
                if label:
                    _write(lane, label, at, (i + 0.5) * h, self.cap, INK)

    def shot_at(self, t: float) -> int:
        return max(0, bisect.bisect_right(self.starts, t + 1e-6) - 1)

    def not_drawn(self, more: Sequence[tuple[float, float, str]], t: float) -> int:
        """How many of the spans without a place in their lane would be in view at ``t``."""
        return sum(self._visible(start, end, t) for start, end, _ in more)

    def happening(self, t: float) -> tuple[str, str]:
        """The transition and the effects to name at ``t``; each stays for at least :data:`HOLD` seconds."""
        cut = next((c for c in reversed(self.cuts) if c.start <= t < max(c.end, c.start + HOLD)), None)
        names = [label for start, end, label in self.all_effects if start <= t < max(end, start + HOLD)]
        return ("" if cut is None else _cut_name(cut.kind)), ", ".join(dict.fromkeys(names))

    def rule_at(self, t: float) -> str:
        """The rule of the edit to show at ``t``, or an empty string."""
        rules = [text for start, end, text in self.rules if start <= t < end]
        return rules[int(t / RULE_SECONDS) % len(rules)] if rules else ""

    def _headline(self, img: np.ndarray, t: float) -> None:
        y = 0.5 * sum(self.rows["head"])
        big = round(1.35 * self.cap)
        section = next((s for s in reversed(self.edit.timeline.sections) if s.start <= t + 1e-6), None)
        if section is not None:
            _box(img, self.margin, y - big / 2, self.margin + 0.3 * big, y + big / 2 + 1, _section_color(section.role))
            _write(img, section.role.upper(), self.margin + 0.7 * big, y, big, INK)
        done = sum(1 for c in self.cuts if c.time <= t + 1e-6)
        right = self.right - _write(img, f"{t:.1f} s", self.right, y, self.cap, INK2, "right") - 2 * self.margin
        right -= _write(img, f"cut {done}/{len(self.cuts)}", right, y, self.cap, INK, "right") + 2 * self.margin
        if self.bpm:
            right -= _write(img, f"{self.bpm:.0f} BPM", right, y, self.cap, INK, "right") + 1.6 * self.cap
            i = bisect.bisect_right(self.beats, t + 1e-6) - 1
            pulse = math.exp(-(t - self.beats[i]) / 0.10) if i >= 0 else 0.0
            cv2.circle(img, (round(right + 0.5 * self.cap), round(y)), round(self.cap * (0.35 + 0.45 * pulse)), ON_BEAT,
                       cv2.FILLED, cv2.LINE_AA)
        cut, effects = self.happening(t)
        if self.wide:
            x, end = self.left + 0.12 * (self.right - self.left), right - self.margin
        else:
            x, end, y, big = self.margin, self.right, 0.5 * sum(self.rows["now"]), round(1.7 * self.cap)
        if cut:
            x += _write(img, cut, x, y, big, CUT) + 1.2 * big
        effects = _names(effects, big, end - x)
        if effects:
            _write(img, effects, x, y, big, INK)
        if "rule" in self.rows:
            y0, y1 = self.rows["rule"]
            lines = _wrap(self.rule_at(t), self.cap, self.right - self.margin, 1 if self.wide else 2)
            for i, line in enumerate(lines):
                _write(img, line, self.margin, y0 + (0.45 if self.wide else 0.22 + 0.42 * i) * (y1 - y0), self.cap, INK2)

    def _whole(self, img: np.ndarray, t: float) -> None:
        y0, y1 = self.rows["whole"]
        y0 += round(0.3 * (y1 - y0))
        view = img[y0:y1, self.margin:self.right]
        h, w = view.shape[:2]

        def x(time: float) -> float:
            return min(max(time / self.duration, 0.0), 1.0) * w

        for section in self.edit.timeline.sections:
            color = _section_color(section.role)
            _box(view, x(section.start), 0, x(section.end) - 2, h, _mix(color, 0.35))
            _box(view, x(section.start), 0, x(section.end) - 2, max(2, 0.12 * h), color)
            if _measure(section.role, self.cap)[2] <= x(section.end) - x(section.start) - self.cap:
                _write(view, section.role, x(section.start) + 0.5 * self.cap, 0.38 * h, self.cap, INK)
        for cut in self.cuts:
            _box(view, x(cut.time), 0.68 * h, x(cut.time) + 2, h, INK2)
        _box(view, x(t) - 2, 0, x(t) + 2, h, PLAYHEAD)


def _section_color(role: str) -> Color:
    """The hue that the HTML report gives this kind of section."""
    return HUES[SECTION_ROLES.index(role)] if role in SECTION_ROLES else HUES[7]


def _shot_changes(edit: Edit) -> list[Transition]:
    """One transition per change of shot; shots that simply follow each other have a hard cut."""
    changes: list[Transition] = []
    before: Optional[Shot] = None
    between: Optional[Transition] = None
    for item in (item for section in edit.timeline.sections for item in section.items):
        if isinstance(item, Transition):
            between = item
            continue
        if before is not None:
            changes.append(between or Transition(start=item.start, end=item.start, on_beat=item.on_beat))
        before, between = item, None
    return changes


def _rule_spans(edit: Edit, drops: Sequence[float], duration: float) -> list[tuple[float, float, str]]:
    """``(start, end, text)`` of every rule: its own span, from the drop on, or the whole edit."""
    spans = []
    for pattern in edit.patterns:
        text = _ascii(pattern.description)
        start, end = pattern.start, pattern.end
        if start is None:  # a rule about the drop makes no sense before the drop
            start = drops[0] if drops and "drop" in pattern.rule else 0.0
        if text:
            spans.append((start, max(duration if end is None else end, start + 0.5 * RULE_SECONDS), text))
    return spans


def _stack(items: list[tuple[float, float, str]],
           limit: int) -> tuple[list[list[tuple[float, float, str]]], list[tuple[float, float, str]]]:
    """Sort overlapping spans into at most ``limit`` rows; also returns the spans that found no place."""
    rows: list[list[tuple[float, float, str]]] = []
    more: list[tuple[float, float, str]] = []
    for item in sorted(items):
        row = next((r for r in rows if r[-1][1] <= item[0] + 1e-9), None)
        if row is not None:
            row.append(item)
        elif len(rows) < limit:
            rows.append([item])
        else:
            more.append(item)
    return rows, more


def _names(text: str, cap: int, room: float) -> str:
    """As many of the names in ``text`` (separated by commas) as fit into ``room`` px, and how many do not."""
    names = text.split(", ") if text else []
    for shown in range(len(names), -1, -1):
        rest = [f"+{len(names) - shown}"] if shown < len(names) else []
        line = ", ".join([*names[:shown], *rest])
        if _measure(line, cap)[2] <= room:
            return line
    return ""


def _first_words(text: str, cap: int, room: float) -> str:
    """As many whole words of ``text`` as fit into ``room`` px."""
    words = text.split()
    while words and _measure(" ".join(words), cap)[2] > room:
        words.pop()
    return " ".join(words)


def _wrap(text: str, cap: int, room: int, limit: int) -> list[str]:
    """``text`` in at most ``limit`` lines of ``room`` px."""
    lines = []
    while text and len(lines) < limit:
        line = _first_words(text, cap, room) if len(lines) < limit - 1 else _fit(text, cap, room)
        if not line:
            break
        lines.append(line)
        text = text[len(line):].strip()
    return lines


def _fit(text: str, cap: int, room: float) -> str:
    """``text`` cut to ``room`` px, or nothing when not even three letters fit."""
    if _measure(text, cap)[2] <= room:
        return text
    while len(text) > 3:
        text = text[:-1].rstrip(" ,")
        if _measure(text + "..", cap)[2] <= room:
            return text + ".."
    return ""


# --------------------------------------------------------------------------- video


def xray_frames(edit: Edit, video: Union[str, Path], size: Optional[Size] = None,
                progress: Optional[ProgressFn] = None) -> Iterator[np.ndarray]:
    """RGB frames of the X-ray at the frame rate of ``video``.

    Every frame is the same buffer, so copy it if you keep it. The video ends with
    the edit: when only the start of a video was analysed, the rest is not shown.
    """
    info = probe(video)
    if not info.has_video:
        raise MediaError(f"{video} has no video stream")
    if not edit.shots():
        raise ValueError("the edit has no shots to show")
    width, height = canvas_size(info.width, info.height, size)
    panel = _Panel(edit, (width, height), info.width / info.height)
    wanted = panel.tile_times()
    if progress is not None:
        progress("reading the video")
    frame = None
    for n, frame in enumerate(iter_video(video, fps=info.fps, size=panel.tile, duration=panel.duration)):
        while wanted and wanted[0][0] * info.fps < n + 1:
            panel.add_tile(wanted.pop(0)[1], frame)
    if frame is None:
        raise MediaError(f"no frames decoded from {video}")
    for _, shot in wanted:  # the video ends a little before the edit does
        panel.add_tile(shot, frame)

    space = height - panel.height
    gap = round(0.012 * height)
    scale = min((width - 2 * gap) / info.width, (space - 2 * gap) / info.height)
    w, h = max(2, round(info.width * scale) // 2 * 2), max(2, round(info.height * scale) // 2 * 2)
    x, y = (width - w) // 2, (space - h) // 2
    canvas = np.full((height, width, 3), PAGE, np.uint8)
    total = max(1, round(panel.duration * info.fps))
    for n, frame in enumerate(iter_video(video, fps=info.fps, size=(w, h), duration=panel.duration)):
        canvas[y:y + h, x:x + w] = frame
        canvas[space:] = panel.draw((n + 0.5) / info.fps)
        yield canvas
        if progress is not None and 10 * (n + 1) // total > 10 * n // total:
            progress(f"drawing {10 * (10 * (n + 1) // total)}%")


def render_xray(edit: Edit, video: Union[str, Path], out_path: Union[str, Path], size: Optional[Size] = None,
                progress: Optional[ProgressFn] = None) -> Path:
    """Write the X-ray of ``video`` with its ``edit`` to ``out_path`` (H.264, with the video's sound)."""
    info = probe(video)
    width, height = canvas_size(info.width, info.height, size)
    out_path = Path(out_path)
    with VideoWriter(out_path, width, height, info.fps, audio_path=video if info.has_audio else None) as writer:
        for frame in xray_frames(edit, video, (width, height), progress):
            writer.write(frame)
    return out_path
