"""Flash check: does a finished video flash more than the photosensitivity guidelines allow?

Fast flashing can trigger seizures in people with photosensitive epilepsy, and
flashes are a staple of viral edits (7 of the 10 in ``examples/youtube-car-edits``
have flash frames). :func:`check_flashes` measures the pixels of a video at its
own frame rate and lists where it flashes too fast. Given the video's Edit AST it
also names the edit decisions in those places, so they can be changed before
publishing.

This is a screening aid, **not** a certified test such as Harding FPA, and it
never says that a video is safe, only that it found nothing above the limits.

**The limits** come from WCAG 2.2 (success criterion 2.3.1, `general flash and
red flash thresholds
<https://www.w3.org/TR/WCAG22/#dfn-general-flash-and-red-flash-thresholds>`_)
and from Recommendation `ITU-R BT.1702-3 <https://www.itu.int/rec/R-REC-BT.1702-3-202311-I>`_
for television:

* A *general flash* is "a pair of opposing changes in relative luminance of 10%
  or more of the maximum relative luminance (1.0) where the relative luminance
  of the darker image is below 0.80".
* A *red flash* is a pair of opposing transitions, one "to or from a state with
  a value R/(R + G + B) that is greater than or equal to 0.8", where "the
  difference between states is more than 0.2 (unitless) in the CIE 1976 UCS
  chromaticity diagram". R, G and B are linear, as in relative luminance.
* A video is over the limit with "more than three flashes (i.e. six changes in
  luminance ...) within any one-second period" when "the combined area of
  flashes occurring concurrently occupies more than 25% of the displayed screen
  area" (ITU; WCAG has the same count). Fast cuts count when they make areas of
  the screen flash.
* ITU adds that flashing for "more than five seconds might constitute a risk
  even when it complies". It does not say how fast, so two flashes a second
  (:data:`EXTENDED_CHANGES`) for that long give a warning, not a failure.

**How it is measured.** Frames are decoded small (:data:`LONG_SIDE`), which also
averages out the fine, balanced patterns that WCAG exempts. Every pixel keeps
its brightest and darkest moment since its last counted change, and counts an
opposing change once it moved back far enough. When more than a quarter of the
frame changed the same way within :data:`GATHER` seconds, that is one change of
the frame. Changes of the frame alternate, so two of them are a flash.

Areas that flash in turn, or a light that sweeps over the picture, may never change
a quarter of the frame at once. So the frame is also divided into blocks
(:data:`BLOCKS`), and a video is over the limit too when blocks that cover more than a
quarter of it each changed more than six times within the same second. This reads ITU's
"concurrently" as "in the same second", the careful reading. Blocks, because detail that
moves makes single pixels flicker but hardly changes the average of a block. Large things
that move fast can still be reported, and flashing stripes narrower than a block missed.

A video with a variable frame rate is checked at its base rate instead of its average
rate, which can be so low that flashes fall between two frames.

**What it does not cover.** The area rule is ITU's: a quarter of the whole frame.
WCAG asks for a quarter of any 10 degree field of view, which on a large screen
is a small part of the picture, so a small flashing area can pass here and fail
there. Stripes and other regular patterns (ITU guideline 2) are not checked,
and colours are read as standard dynamic range sRGB.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, Literal, Optional, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

import editast
from editast.ast.nodes import Edit
from editast.media import MediaError, fit_size, iter_video, probe

__all__ = ["FlashReport", "FlashInterval", "FlashChange", "EditDecision", "check_flashes", "check_frames",
           "summary_lines"]

REPORT_VERSION = "1.0"

LONG_SIDE = 96  # px; the area that flashes matters, not detail
LUMINANCE_CHANGE = 0.10  # of the maximum relative luminance
DARKER_BELOW = 0.80  # relative luminance of the darker image
RED_RATIO = 0.8  # R / (R + G + B) of a saturated red
RED_DISTANCE = 0.2  # in the CIE 1976 UCS diagram
AREA = 0.25  # share of the frame that has to change
MAX_CHANGES = 6  # opposing changes in one second: three flashes
EXTENDED_CHANGES = 4  # changes in one second that count as continuous flashing
EXTENDED_SECONDS = 5.0
BLOCKS = 12  # along the long side of the frame, to find areas that flash in turn
MAX_FPS = 240.0  # a base rate above this is the clock of the file, not the rate of its frames
FALLBACK_FPS = 120.0  # used for a variable frame rate then

#: Changes of pixels this close together (s) belong to one change of the frame: a
#: flash fades out sooner in some pixels than in others. It is half a period at 3
#: flashes a second, so it cannot join two changes of a flash that matters.
GATHER = 1.0 / 6.0
#: R + G + B (linear) below this is black, whatever its hue: compression noise.
BLACK = 0.02

SCOPE = ("This is a screening aid, not a certified test (such as Harding FPA). It does not check stripes or HDR, and "
         "a flashing area under a quarter of the frame can still be too much on a large screen.")

FlashKind = Literal["general", "red"]
Verdict = Literal["over_limit", "extended", "within_limits"]

_LEVELS = np.arange(256) / 255.0
_LINEAR = np.where(_LEVELS <= 0.04045, _LEVELS / 12.92, ((_LEVELS + 0.055) / 1.055) ** 2.4).astype(np.float32)
#: Linear sRGB to CIE XYZ (D65). The Y row is the formula of relative luminance.
_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126, 0.7152, 0.0722], [0.0193339, 0.1191920, 0.9503041]],
                np.float32)
_NEUTRAL = (1.0 / 3.0, 0.1978, 0.4683)  # R / (R + G + B), u' and v' of white, grey and black
_EPS = 1e-6


# =========================================================================== report


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FlashChange(_Model):
    """More than a quarter of the frame changed the same way; two opposing changes are one flash."""

    time: float = Field(description="s, when the change passed the area limit")
    kind: FlashKind
    direction: Literal["up", "down"] = Field(description="up = brighter (general) or turning red (red)")
    area: float = Field(description="share of the frame that changed, 0..1")


class EditDecision(_Model):
    id: str
    kind: str = Field(description="transition kind or effect type, e.g. flash, cut, invert")
    role: Literal["transition", "effect"]
    start: float
    end: float


class FlashInterval(_Model):
    level: Literal["over_limit", "extended"]
    kind: FlashKind
    start: float = Field(description="s, first change")
    end: float = Field(description="s, last change")
    flashes: float = Field(description="flashes from start to end (two changes are one flash)")
    flashes_per_second: float = Field(description="flashes in the interval's fastest second; the limit is 3")
    area: float = Field(description="median share of the frame that changes, 0..1; with in_turn, the largest share "
                                    "whose pixels each flash too fast")
    in_turn: bool = Field(default=False, description="the areas flash one after the other, not all at once")
    decisions: Optional[list[EditDecision]] = Field(
        default=None, description="cuts, other transitions, flash and invert effects of the edit in this interval; "
                                  "null when no edit was given")


class FlashReport(_Model):
    """The content of ``<video>.flashes.json``."""

    report_version: str = REPORT_VERSION
    editast_version: str = editast.__version__
    source: str
    duration: float
    fps: float
    frames: int = Field(description="frames checked")
    frame_size: tuple[int, int] = Field(description="width and height the frames were checked at")
    verdict: Verdict = Field(description="over_limit: more than 3 flashes in a second; extended: within that limit, but "
                                         "flashing for more than 5 s; within_limits: neither was found")
    peak_flashes: float = Field(description="flashes in the fastest second of the video")
    peak_time: Optional[float] = Field(description="s, start of that second; null without any change")
    intervals: list[FlashInterval]
    changes: list[FlashChange] = Field(description="every change of the frame that was counted")
    warnings: list[str] = Field(default_factory=list)


# =========================================================================== changes of pixels


class _LuminanceMeter:
    """Opposing changes in relative luminance, pixel by pixel."""

    def __init__(self) -> None:
        self.last: Optional[np.ndarray] = None  # direction of each pixel's last change; 0 = none yet
        self.low = self.high = np.zeros(0)  # extremes since that change

    def step(self, linear: np.ndarray) -> np.ndarray:
        """+1 / -1 for the pixels that became brighter / darker with this frame, else 0."""
        y = linear @ _XYZ[1]
        if self.last is None:
            self.last, self.low, self.high = np.zeros(y.shape, np.int8), y.copy(), y.copy()
            return self.last.copy()
        np.minimum(self.low, y, out=self.low)
        np.maximum(self.high, y, out=self.high)
        step = LUMINANCE_CHANGE - _EPS
        up = (self.last <= 0) & (y - self.low >= step) & (self.low < DARKER_BELOW)
        down = (self.last >= 0) & (self.high - y >= step) & (y < DARKER_BELOW)
        change = up.astype(np.int8) - down.astype(np.int8)
        turned = change != 0
        for state, value in ((self.last, change), (self.low, y), (self.high, y)):
            np.copyto(state, value, where=turned)
        return change


class _RedMeter:
    """Transitions to and from a saturated red, pixel by pixel."""

    def __init__(self) -> None:
        self.red: Optional[np.ndarray] = None  # was the last transition to red?
        self.state = np.zeros((0, 3))  # (R ratio, u', v') to compare with: the most or least red one since then

    def step(self, linear: np.ndarray) -> np.ndarray:
        """+1 / -1 for the pixels that turned red / stopped being red with this frame, else 0."""
        total = linear.sum(axis=1)
        x, y, z = (linear @ row for row in _XYZ)
        scale = 1.0 / np.maximum(x + 15.0 * y + 3.0 * z, _EPS)
        now = np.stack([linear[:, 0] / np.maximum(total, _EPS), 4.0 * x * scale, 9.0 * y * scale], axis=1)
        now[total < BLACK] = _NEUTRAL
        if self.red is None:
            self.red, self.state = now[:, 0] >= RED_RATIO, now.copy()
            return np.zeros(len(now), np.int8)
        further = np.where(self.red, now[:, 0] > self.state[:, 0], now[:, 0] < self.state[:, 0])
        np.copyto(self.state, now, where=further[:, None])
        far = np.hypot(now[:, 1] - self.state[:, 1], now[:, 2] - self.state[:, 2]) > RED_DISTANCE
        turned = far & (self.red | (now[:, 0] >= RED_RATIO))
        change = np.where(turned, np.where(self.red, -1, 1), 0).astype(np.int8)
        self.red ^= turned
        np.copyto(self.state, now, where=turned[:, None])
        return change


# =========================================================================== changes of the frame


@dataclass
class _Change:
    frame: int
    direction: int
    area: float


class _FrameChanges:
    """Joins the changes of single pixels into alternating changes of the frame."""

    def __init__(self, fps: float) -> None:
        self.gather = max(1, round(GATHER * fps))
        self.found: list[_Change] = []
        self.when = self.direction = self.part = np.zeros(0)

    def step(self, frame: int, change: np.ndarray) -> None:
        if not self.when.size:
            self.when = np.full(change.shape, -self.gather)  # frame of each pixel's last change not yet used
            self.direction = np.zeros(change.shape, np.int8)
            self.part = np.zeros(change.shape, bool)  # pixels that took part in the last change of the frame
        turned = change != 0
        if not turned.any():
            return
        self.when[turned] = frame
        self.direction[turned] = change[turned]
        last = self.found[-1] if self.found else None
        if last is not None and frame - last.frame < self.gather:  # its slower pixels
            self.part |= change == last.direction
            last.area = float(self.part.mean())
        recent = self.when > frame - self.gather
        best = None
        for direction in (1, -1):
            if last is None or direction != last.direction:
                part = recent & (self.direction == direction)
                area = float(part.mean())
                if area > AREA and (best is None or area > best.area):
                    best, self.part = _Change(frame, direction, area), part
        if best is not None:
            self.found.append(best)
            # Use up all pixels, or those that changed the other way at the same cut would count as the next change.
            self.when.fill(frame - self.gather)


@dataclass
class _Run:
    """A stretch in which more than a quarter of the blocks each changed too often."""

    first: int  # frame of the first change that counts
    last: int
    before: np.ndarray  # changes of every block before the stretch
    changes: int  # changes that a quarter of the blocks have in it
    peak: int  # the same in its fastest second
    area: float


class _BlockCounts:
    """Counts the changes of every block within one second, whatever the other blocks do."""

    def __init__(self, second: int) -> None:
        self.second = second
        self.recent: deque[np.ndarray] = deque()  # which blocks changed, for each frame of the last second
        self.count = self.total = np.zeros(0, np.int32)
        self.peak, self.peak_frame = 0, 0
        self.runs: list[_Run] = []

    def step(self, frame: int, change: np.ndarray) -> None:
        turned = change != 0
        if not self.count.size:
            self.count, self.total = np.zeros(turned.size, np.int32), np.zeros(turned.size, np.int32)
        if len(self.recent) == self.second:
            self.count -= self.recent.popleft()
        self.recent.append(turned)
        if not turned.any():
            return
        self.count += turned
        self.total += turned
        level = _reached(self.count)
        if level > self.peak:
            self.peak, self.peak_frame = level, self._first(frame, self.count >= level)
        if level <= MAX_CHANGES:
            return
        over = self.count > MAX_CHANGES
        first = self._first(frame, over)
        if not self.runs or first > self.runs[-1].last:
            self.runs.append(_Run(first, frame, self.total - self.count, 0, 0, 0.0))
        run = self.runs[-1]
        run.last, run.changes = frame, _reached(self.total - run.before)
        run.peak, run.area = max(run.peak, level), max(run.area, float(over.mean()))

    def _first(self, frame: int, blocks: np.ndarray) -> int:
        """The first frame of the last second in which some of ``blocks`` changed."""
        start = frame - len(self.recent) + 1
        return next(start + i for i, turned in enumerate(self.recent) if turned[blocks].any())


def _reached(count: np.ndarray) -> int:
    """The largest number that more than :data:`AREA` of the blocks reach."""
    at = count.size - 1 - int(AREA * count.size)
    return int(np.partition(count, at)[at])


# =========================================================================== report


def check_flashes(path: str | Path, edit: Optional[Edit] = None) -> FlashReport:
    """Check a video file. ``edit`` is the Edit AST of the same video, used only to name the decisions."""
    info = probe(path)
    if not info.has_video:
        raise MediaError(f"{path} has no video stream")
    size = fit_size(info.width, info.height, LONG_SIDE)
    fps = info.fps
    if info.base_fps > 1.01 * fps:  # the frame rate varies: repeated frames do no harm, skipped ones hide flashes
        fps = info.base_fps if info.base_fps <= MAX_FPS else max(fps, FALLBACK_FPS)
    return check_frames(iter_video(path, fps=fps, size=size), fps, edit, source=Path(path).name)


def check_frames(frames: Iterable[np.ndarray], fps: float, edit: Optional[Edit] = None, source: str = "") -> FlashReport:
    """Check RGB ``uint8`` frames shown at ``fps``; they are read one at a time."""
    second = max(1, math.ceil(fps - 1e-6))  # changes fewer frames apart than this are within one second
    meters = {"general": (_LuminanceMeter(), _FrameChanges(fps), _LuminanceMeter(), _BlockCounts(second)),
              "red": (_RedMeter(), _FrameChanges(fps), _RedMeter(), _BlockCounts(second))}
    n, shape = 0, (0, 0)
    for frame in frames:
        shape = frame.shape[:2]
        linear = _LINEAR[frame.reshape(-1, 3)]
        coarse = _blocks(linear.reshape(*shape, 3))
        for meter, joined, block_meter, blocks in meters.values():
            joined.step(n, meter.step(linear))
            blocks.step(n, block_meter.step(coarse))
        n += 1
    if not n:
        raise MediaError(f"no frames decoded from {source or 'the video'}")

    intervals: list[FlashInterval] = []
    changes: list[FlashChange] = []
    peak, peak_frame = 0, None
    for kind, (_, joined, _, blocks) in meters.items():
        found = joined.found
        changes += [FlashChange(time=_time(c.frame, fps), kind=kind, direction="up" if c.direction > 0 else "down",
                                area=round(c.area, 4)) for c in found]
        count, start = _busiest(found, second)
        if count > peak:
            peak, peak_frame = count, start
        if blocks.peak > peak:
            peak, peak_frame = blocks.peak, blocks.peak_frame
        over = _runs(found, second, MAX_CHANGES + 1)
        intervals += [_interval("over_limit", kind, run, second, fps, edit) for run in over]
        intervals += [_in_turn(kind, r, fps, edit) for r in blocks.runs
                      if not any(o[0].frame - second <= r.first and r.last <= o[-1].frame + second for o in over)]
        for run in _runs(found, second, EXTENDED_CHANGES):
            covered = any(o[0].frame <= run[0].frame and run[-1].frame <= o[-1].frame for o in over)
            if run[-1].frame - run[0].frame > EXTENDED_SECONDS * fps and not covered:
                intervals.append(_interval("extended", kind, run, second, fps, edit))
    levels = {i.level for i in intervals}
    duration = round(n / fps, 4)
    warnings = []
    if edit is not None and abs(edit.media.duration - duration) > max(0.5, 0.02 * duration):
        warnings.append(f"the edit is {edit.media.duration:.1f} s long and the video {duration:.1f} s: "
                        "is it the edit of this video?")
    return FlashReport(
        source=source, duration=duration, fps=round(fps, 4), frames=n, frame_size=(shape[1], shape[0]),
        verdict="over_limit" if "over_limit" in levels else "extended" if levels else "within_limits",
        peak_flashes=peak / 2, peak_time=None if peak_frame is None else _time(peak_frame, fps),
        intervals=sorted(intervals, key=lambda i: (i.level != "over_limit", i.start)),
        changes=sorted(changes, key=lambda c: c.time), warnings=warnings,
    )


def _blocks(linear: np.ndarray) -> np.ndarray:
    """The average colour of every block of a frame, one per row."""
    h, w = linear.shape[:2]
    scale = min(1.0, BLOCKS / max(h, w))
    return cv2.resize(linear, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA).reshape(-1, 3)


def _time(frame: int, fps: float) -> float:
    return round(frame / fps, 4)


def _busiest(changes: Sequence[_Change], second: int) -> tuple[int, Optional[int]]:
    """Most changes within any one second (``second`` frames), and the frame of the first of them."""
    best, at = 0, None
    first = 0
    for i, change in enumerate(changes):
        while change.frame - changes[first].frame >= second:
            first += 1
        if i - first + 1 > best:
            best, at = i - first + 1, changes[first].frame
    return best, at


def _runs(changes: Sequence[_Change], second: int, count: int) -> list[Sequence[_Change]]:
    """Longest stretches in which every ``count`` changes in a row fit in one second."""
    spans: list[list[int]] = []
    for i in range(len(changes) - count + 1):
        if changes[i + count - 1].frame - changes[i].frame < second:
            if spans and i <= spans[-1][1]:
                spans[-1][1] = i + count - 1
            else:
                spans.append([i, i + count - 1])
    return [changes[a:b + 1] for a, b in spans]


def _interval(level: Literal["over_limit", "extended"], kind: FlashKind, run: Sequence[_Change], second: int,
              fps: float, edit: Optional[Edit]) -> FlashInterval:
    start, end = _time(run[0].frame, fps), _time(run[-1].frame, fps)
    return FlashInterval(
        level=level, kind=kind, start=start, end=end, flashes=len(run) / 2,
        flashes_per_second=_busiest(run, second)[0] / 2, area=round(median(c.area for c in run), 4),
        decisions=_decisions(edit, start - 2.0 / fps, end + 2.0 / fps) if edit is not None else None,
    )


def _in_turn(kind: FlashKind, run: _Run, fps: float, edit: Optional[Edit]) -> FlashInterval:
    start, end = _time(run.first, fps), _time(run.last, fps)
    return FlashInterval(
        level="over_limit", kind=kind, start=start, end=end, flashes=run.changes / 2, flashes_per_second=run.peak / 2,
        area=round(run.area, 4), in_turn=True,
        decisions=_decisions(edit, start - 2.0 / fps, end + 2.0 / fps) if edit is not None else None,
    )


def _decisions(edit: Edit, start: float, end: float) -> list[EditDecision]:
    """What the edit does between ``start`` and ``end`` that can change the brightness of the whole frame."""
    found = [EditDecision(id=t.id, kind=t.kind, role="transition", start=t.start, end=t.end)
             for t in edit.transitions() if t.start <= end and t.end >= start]
    found += [EditDecision(id=e.id, kind=e.type, role="effect", start=e.start, end=e.end)
              for shot in edit.shots() for e in shot.effects
              if e.type in ("flash", "invert") and e.start <= end and e.end >= start]
    return sorted(found, key=lambda d: (d.start, d.end))


def summary_lines(report: FlashReport) -> list[str]:
    """The result in words. It ends with what the check does not cover."""
    peak = "" if report.peak_time is None else \
        f"{report.peak_flashes:g} flashes in the second from {report.peak_time:.2f} s"
    if report.verdict == "over_limit":
        lines = [f"over the limit: {peak} (3 are allowed)"]
    else:
        lines = ["no flashing above the limits found" + (f" (fastest: {peak}; 3 are allowed)" if peak else "")]
    if any(i.level == "extended" for i in report.intervals):
        lines.append("it keeps flashing for more than 5 s, which might be a risk even within the limits (ITU-R BT.1702)")
    for i in report.intervals:
        how = ", prolonged" if i.level == "extended" else ", in turn or a fast movement" if i.in_turn else ""
        line = f"- {i.start:.2f}-{i.end:.2f} s: up to {i.flashes_per_second:g} flashes a second over " \
               f"{i.area:.0%} of the frame ({i.kind}{how})"
        if i.decisions is not None:
            line += f"; in the edit: {_describe(i.decisions)}" if i.decisions else \
                "; the edit has no cut or flash there, so the footage itself flashes"
        lines.append(line)
    if report.verdict == "over_limit":
        lines.append("flashes that start at least 0.36 s apart stay within the limits at any brightness (ITU-R BT.1702)")
    return [*lines, SCOPE]


def _describe(decisions: Sequence[EditDecision], limit: int = 6) -> str:
    """``3 flash transitions (t4, t5, t6), 1 cut (t7)``"""
    ids: dict[str, list[str]] = {}
    for d in decisions:
        ids.setdefault("cut" if d.kind == "cut" else f"{d.kind.replace('_', ' ')} {d.role}", []).append(d.id)
    names = sorted(ids, key=lambda name: ("flash" not in name, name == "cut", name))
    return ", ".join(f"{len(ids[name])} {name}{'' if len(ids[name]) == 1 else 's'} "
                     f"({', '.join(ids[name][:limit])}{' ...' if len(ids[name]) > limit else ''})" for name in names)
