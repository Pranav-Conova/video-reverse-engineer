"""Which edit decision sits where viewers leave: an audience-retention curve joined to an Edit AST.

A retention curve (YouTube Studio: *Audience retention*) says when viewers leave,
the Edit AST says what the edit did at that moment. :func:`read_retention` reads
the curve and :func:`join_retention` puts the two together:

* **Moments.** For every step of the curve, the share of the remaining viewers
  that left is compared with the steps around it (a median over :data:`WINDOW`
  steps on both sides, so a curve that falls steadily has no moments, however
  steep it is). A step that loses clearly more is a *drop-off*; one that loses
  clearly less, or gains viewers, is a *peak* (rewatched, or skipped to). Clearly
  means :data:`THRESHOLD` times the noise and at least :data:`MIN_EXCESS` of the
  viewers. The noise is how much the curve jitters by itself, or how much it has
  to jitter with so few viewers left, whichever is more.
* **Decisions.** Each moment lists what the edit did from :data:`REACTION` seconds
  before it (nobody leaves on the exact frame) until its end, which shot was on
  screen and for how long nothing had changed.
* **Sections and shots.** How many of the viewers who saw a section or shot start
  were gone at its end.

The opening is reported on its own: every video loses viewers in its first
seconds, so that is not a finding about one cut.

The export does not say how many views it is made of, but its rounding does: every
value is a share ``k / N`` of the ``N`` views, and for curves from up to
:data:`MAX_VIEWS` views only the right ``N`` makes all of them whole numbers.

The curve has about 100 points, so it resolves 1% of the video: 0.3 s of a 30 s
Short, 6 s of a 10 minute video. A drop-off next to a cut is a lead to test, not
proof that the cut caused it.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Optional, Sequence, TypeVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

import editast
from editast.ast.nodes import Edit, Section, Shot
from editast.bench.evaluate import boundaries

REPORT_VERSION = "1.0"

WINDOW = 7  # steps on each side that say what loss is normal at a point of the curve
THRESHOLD = 4.0  # times the noise of the curve (robust standard deviation)
MIN_EXCESS = 0.01  # share of the remaining viewers
REACTION = 1.0  # seconds a viewer may take to react to something
OPENING = 3.0  # seconds
MIN_POINTS = 20
MAX_VIEWS = 2000  # with more, too many numbers of views fit the rounded values
FEW_VIEWS = 100  # below this the report warns

_POSITION = re.compile(r"video position|elapsedvideotimeratio|^position|^time|^second", re.I)
_RETENTION = re.compile(r"absolute audience retention|audiencewatchratio|^retention|^viewers.*%", re.I)
_SECONDS = re.compile(r"^time|^second", re.I)
_TIME_UNIT = re.compile(r"(\b|_)(s|secs?|seconds?|ms|min|minutes?)\b", re.I)
_UNREADABLE = (UnicodeDecodeError, csv.Error, zipfile.BadZipFile, zlib.error, EOFError,
               RuntimeError)  # a zip with a password or an unknown compression
_T = TypeVar("_T", Shot, Section)


class RetentionError(ValueError):
    """The file holds no retention curve that can be read."""


# =========================================================================== the curve


@dataclass(frozen=True)
class Curve:
    """Share of viewers still watching, at evenly spaced moments of a video."""

    times: np.ndarray  # seconds
    values: np.ndarray  # 1.0 = everyone; more when parts are rewatched
    source: str
    views: Optional[int] = None  # None: more than MAX_VIEWS, or not known
    warnings: tuple[str, ...] = ()
    rounding: float = 0.0  # the values are rounded to multiples of this

    @property
    def step(self) -> float:
        return float(self.times[1] - self.times[0])

    def at(self, t: float) -> float:
        return float(np.interp(t, self.times, self.values))


def read_retention(path: str | Path, duration: float) -> Curve:
    """The retention curve of a ``duration`` seconds long video.

    Reads what YouTube Studio exports (a ``.zip`` or one of the ``.csv`` files in
    it), a result of the YouTube Analytics API (``.json``, or a ``.csv`` with its
    column names), and any ``.csv`` with a ``time`` column in seconds and a
    ``retention`` column. A header in another language is fine as long as the
    first two columns are the position in % and the retention. Positions may also
    run from 0 to 1. What cannot be a share of the viewers per position is an error.
    """
    path = Path(path)
    if duration <= 0:
        raise RetentionError("the edit has no duration")
    try:
        if zipfile.is_zipfile(path):
            return _from_zip(path, duration)
        if path.suffix.lower() == ".json":
            return _parse(_api_rows(path.read_text(encoding="utf-8-sig")), duration, path.name)
        return _parse(_csv_rows(path.read_bytes()), duration, path.name)
    except RetentionError as exc:
        raise RetentionError(f"{path.name}: {exc}") from None
    except (OSError, *_UNREADABLE) as exc:
        raise RetentionError(f"cannot read {path}: {exc}") from exc


def full_duration(edit: Edit) -> float:
    """Length of the analysed video, which turns the curve's percentages into seconds.

    Raises when the analysis stopped at its ``--max-duration``: then the edit
    covers only the start of the video and does not know how long the rest is.
    """
    limit = (edit.provenance.get("config") or {}).get("max_duration")
    frame = 1.0 / max(edit.media.analysis_fps, 1.0)  # the analysis may stop one frame late
    if isinstance(limit, (int, float)) and abs(edit.media.duration - limit) < max(0.05, frame):
        raise RetentionError(f"the analysis stopped after {limit:g} s, so the length of the whole video is unknown: "
                             "give it with --duration, or analyze again with a higher --max-duration")
    return edit.media.duration


def _csv_rows(data: bytes) -> list[list[str]]:
    text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig").lstrip("\r\n")
    if text[:4].lower() == "sep=":  # a line that tells Excel the delimiter
        text = text.partition("\n")[2]
    first = text.partition("\n")[0]
    delimiter = max(",;\t", key=first.count)
    return [row for row in csv.reader(io.StringIO(text), delimiter=delimiter) if any(cell.strip() for cell in row)]


def _api_rows(text: str) -> list[list[str]]:
    """Header and rows of an Analytics API ``reports.query`` response."""
    try:
        data = json.loads(text)
        header = [str(column["name"]) for column in data["columnHeaders"]]
        return [header, *([str(cell) for cell in row] for row in data["rows"])]
    except (ValueError, KeyError, TypeError) as exc:
        raise RetentionError("not a YouTube Analytics API response with columnHeaders and rows") from exc


def _from_zip(path: Path, duration: float) -> Curve:
    """The curve over all viewers if the export has one, else the first file with a curve."""
    curves, problems = [], []
    with zipfile.ZipFile(path) as archive:
        for name in sorted((n for n in archive.namelist() if n.lower().endswith(".csv")),
                           key=lambda n: (Path(n).stem.lower() != "all", n)):
            try:
                curves.append(_parse(_csv_rows(archive.read(name)), duration, f"{path.name}/{name}"))
            except (RetentionError, *_UNREADABLE) as exc:
                problems.append(f" ({name}: {exc})")
    if not curves:
        raise RetentionError("no .csv file with an audience retention column in it" + "".join(problems[:1]))
    best, *others = curves
    if others:
        names = [Path(c.source).name for c in curves]
        best = replace(best, warnings=(f"the export has {len(names)} curves: I read {names[0]}, not "
                                       + ", ".join(names[1:]), *best.warnings))
    return best


def _number(cell: str) -> float:
    """``"98.7 %" -> 98.7``, ``"98,7" -> 98.7``; NaN when it is not a number."""
    try:
        return float(cell.strip().rstrip("%").strip().replace(",", "."))
    except ValueError:
        return math.nan


def _looks_like_percent(rows: Sequence[Sequence[str]]) -> bool:
    """Position in % and a retention, whatever the columns are called (the activity counts have four columns)."""
    if not rows or len(rows[0]) not in (2, 3):
        return False
    positions = [_number(row[0]) for row in rows[1:] if len(row) > 1]
    return len(positions) >= MIN_POINTS and positions == sorted(positions) \
        and 0 <= positions[0] <= 1 and 95 <= positions[-1] <= 100


def _parse(rows: Sequence[Sequence[str]], duration: float, source: str) -> Curve:
    if len(rows) < 2:
        raise RetentionError("the file is empty")
    header, warnings = [cell.strip() for cell in rows[0]], []
    x = next((i for i, cell in enumerate(header) if _POSITION.search(cell)), None)
    y = next((i for i, cell in enumerate(header) if _RETENTION.search(cell) and i != x), None)
    if x is None or y is None:
        if not _looks_like_percent(rows):
            raise RetentionError("expected the columns 'Video position (%)' and 'Absolute audience retention (%)', "
                                 f"or 'time' (seconds) and 'retention'; found {_short(', '.join(header), 200)}")
        x, y = 0, 1
        warnings.append(f"unknown column names, so I read '{header[0]}' as the position and "
                        f"'{header[1]}' as the retention")
    if any(cell.strip() for row in rows[1:] for cell in row[len(header):]):
        raise RetentionError("a row has more cells than the header (decimal commas need ';' between the columns)")
    points = np.array([(_number(row[x]), _number(row[y])) for row in rows[1:] if len(row) > max(x, y)], float)
    points = points[np.isfinite(points).all(axis=1)] if points.size else points.reshape(0, 2)
    points = points[np.unique(points[:, 0], return_index=True)[1]]
    if len(points) < MIN_POINTS:
        raise RetentionError(f"only {len(points)} points of a retention curve; {MIN_POINTS} are needed")
    position, values = points.T

    percent = "%" in header[x]
    if _SECONDS.search(header[x]) and not percent:
        times = position
        if times[-1] > 1.1 * duration:
            warnings.append(f"the curve runs to {times[-1]:.1f} s but the video is {duration:.1f} s long")
    elif position[-1] > 100.0 or (_TIME_UNIT.search(header[x]) and not percent):
        raise RetentionError(f"'{header[x]}' is not a position in %: call a column with seconds 'time'")
    else:
        whole = 1.0 if position[-1] <= 1.0 else 100.0
        # The API gives the end of each step, Studio its start (0..99); 0..100 are points.
        shift = -0.5 if "ratio" in header[x].lower() else 0.5 if position[-1] < whole else 0.0
        times = (position + shift * np.median(np.diff(position))) / whole * duration
    if values.max() > 5.0:  # percent; as a ratio that would be every viewer watching five times
        values = values / 100.0
    if values.max() > 5.0:
        raise RetentionError(f"the retention runs to {values.max():.0%}: it has to be a share of the viewers, "
                             "not their number")
    if values.max() <= 0 or values.min() < 0:
        raise RetentionError("the retention values are not percentages or shares of viewers")
    decimals = _decimals(100.0 * values)
    views = _count_views(100.0 * values, decimals)
    grid = np.linspace(times[0], times[-1], len(times))  # even steps, whatever was missing
    values = np.interp(grid, times, values)
    many = len(grid) // 100
    if many > 1:  # in finer steps too few viewers leave to see it
        grid, values = (v[:len(v) // many * many].reshape(-1, many).mean(axis=1) for v in (grid, values))
    return Curve(grid, values, source, views, tuple(warnings), 10.0 ** -decimals / 100.0)


def _decimals(percent: np.ndarray) -> int:
    """How many decimals the percentages are rounded to; 9 if they are not."""
    return next((d for d in range(9) if np.allclose(percent, percent.round(d), rtol=0, atol=1e-9)), 9)


def _count_views(percent: np.ndarray, decimals: int) -> Optional[int]:
    """The smallest number of views ``N`` that makes every rounded percentage a whole number of viewers ``k / N``.

    None if that says little, because most percentages with so few decimals fit ``N``:
    every whole one is close enough to some ``k / 80``.
    """
    seen = np.unique(percent)
    possible = np.arange(0.0, 100.0, 10.0 ** -min(decimals, 3))

    def fits(values: np.ndarray, n: np.ndarray) -> np.ndarray:
        viewers = values * n / 100.0
        return np.abs(viewers - viewers.round()) <= 0.5 * 10.0 ** -decimals * n / 100.0 + 1e-6

    numbers = np.arange(2, min(MAX_VIEWS + 1, 100 * 10 ** decimals))  # from there on, everything fits
    for n in numbers[fits(seen, numbers[:, None]).all(axis=1)].tolist():
        if (fits(possible, n).mean() + 1e-6) ** len(seen) < 1e-4:
            return n
    return None


# =========================================================================== the report


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Decision(_Model):
    """Something the edit did."""

    time: float
    what: str = Field(description="in words, e.g. `whip transition`, `zoom`, `text \"WAIT\"`, `music drop`")
    id: str = Field(default="", description="AST node, for `editast show` or `Edit.find`")


class Moment(_Model):
    kind: Literal["drop-off", "peak"]
    start: float
    end: float
    change: float = Field(description="change in the number of viewers over the moment, as a share of those "
                                      "watching at its start")
    expected: float = Field(description="the same, if the moment were like the parts around it")
    strength: float = Field(description="largest deviation in it, in multiples of the curve's noise")
    section: str = Field(description="role of the section it starts in")
    shot: str = Field(description="shot on screen when it starts")
    shot_age: float = Field(description="seconds that shot had been on screen")
    still_for: float = Field(description="seconds since the edit last did anything: a cut, an effect, a text")
    decisions: list[Decision]


class Span(_Model):
    """A section or a shot."""

    id: str
    role: str = ""
    start: float
    end: float
    viewers_start: float = Field(description="share of all viewers, 1.0 = everyone")
    viewers_end: float
    change: float = Field(description="change in the number of viewers, as a share of those at its start")


class RetentionReport(_Model):
    """The content of ``<name>.retention.json``."""

    report_version: str = REPORT_VERSION
    editast_version: str = editast.__version__
    video: str
    curve: str = Field(description="file the curve was read from")
    duration: float
    step: float = Field(description="seconds between two points of the curve: nothing shorter can be seen")
    views: Optional[int] = Field(description=f"views the curve is made of, worked out from its rounding; null when "
                                             f"that does not tell (over {MAX_VIEWS} views, or not rounded)")
    average: float = Field(description="average share of the video that was watched (average percentage viewed)")
    opening: float = Field(description="length of the opening, in seconds")
    opening_viewers: float = Field(description="share of all viewers still watching after the opening")
    noise: float = Field(description="how much the loss per step jitters by itself (robust standard deviation)")
    moments: list[Moment] = Field(description="strongest first")
    sections: list[Span]
    shots: list[Span] = Field(description="shots that are at least one step long")
    warnings: list[str] = Field(default_factory=list)


# =========================================================================== joining


def join_retention(edit: Edit, curve: Curve, name: str = "") -> RetentionReport:
    """Find the moments where viewers leave (or come back) and what the edit did there."""
    shots = edit.shots()
    if not shots:
        raise RetentionError("the edit has no shots")
    duration = edit.media.duration or shots[-1].end
    loss, normal, noise = _losses(curve)
    first, last = np.searchsorted(curve.times, [min(OPENING, 0.1 * duration), duration])
    decisions = edit_decisions(edit)
    excess = loss - normal
    excess[:first] = excess[last:] = 0.0  # the opening, and what the edit does not cover
    moments = [_moment(edit, decisions, curve, loss, normal, noise, a, b) for a, b in _runs(excess, noise)]
    opening = min(OPENING, 0.5 * duration)
    warnings = list(curve.warnings)
    if curve.views is not None and curve.views < FEW_VIEWS:
        warnings.append(f"the curve is made of only {curve.views} views, so one person leaving moves it by "
                        f"{1 / curve.views:.1%}: wait for more views before you act on it")
    if curve.step > 2.0:
        warnings.append(f"one step of the curve is {curve.step:.1f} s, so a moment can cover many decisions")
    spans = [_span(curve, s.id, s.role, s.start, s.end) for s in edit.timeline.sections]
    return RetentionReport(
        video=name or edit.media.source, curve=curve.source, duration=_round(duration), step=_round(curve.step),
        views=curve.views, average=_round(curve.values.mean()), opening=_round(opening),
        opening_viewers=_round(curve.at(opening)), noise=_round(noise.min()),
        moments=sorted(moments, key=lambda m: -m.strength), sections=spans,
        shots=[_span(curve, s.id, "", s.start, s.end) for s in shots if s.duration >= curve.step],
        warnings=warnings,
    )


def _losses(curve: Curve) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per step: the share of the viewers that left, the share that is normal there, and the noise.

    Normal is the median of the steps around it. The window shrinks towards the
    ends but stays symmetric, so that the steep start of a curve is compared with
    a trend and not only with the flatter part behind it.
    """
    watching = np.maximum(curve.values[:-1], 1e-6)
    loss = 1.0 - curve.values[1:] / watching
    n = len(loss)
    normal = np.empty(n)
    for i in range(n):
        half = min(WINDOW, i, n - 1 - i)
        normal[i] = np.median(loss[i - half:i + half + 1])
    noise = np.full(n, max(1.4826 * float(np.median(np.abs(loss - normal)[2:n - 2])), 1e-3))
    if curve.views is not None:  # so many people leave by chance: binomial, with at least one of them expected
        viewers = np.maximum(watching * curve.views, 1.0)
        noise = np.maximum(noise, np.sqrt(np.maximum(normal, 1.0 / viewers) / viewers))
    return loss, normal, noise


def _runs(excess: np.ndarray, noise: np.ndarray) -> list[tuple[int, int]]:
    """``[a, b)`` runs of neighbouring steps that all lose, or all keep, clearly more viewers than normal."""
    limit = np.maximum(THRESHOLD * noise, MIN_EXCESS)
    flags = np.where(excess >= limit, 1, np.where(excess <= -limit, -1, 0))
    edges = [0, *(np.flatnonzero(np.diff(flags)) + 1).tolist(), len(flags)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if flags[a]]


def _moment(edit: Edit, decisions: Sequence[Decision], curve: Curve, loss: np.ndarray,
            normal: np.ndarray, noise: np.ndarray, a: int, b: int) -> Moment:
    start, end = float(curve.times[a]), float(curve.times[b])  # step i runs from point i to point i + 1
    shot, section = _last_started(edit.shots(), start), _last_started(edit.timeline.sections, start)
    last = max((d.time for d in decisions if d.time <= start), default=0.0)
    excess = loss[a:b] - normal[a:b]
    return Moment(
        kind="drop-off" if excess[0] > 0 else "peak", start=_round(start), end=_round(end),
        change=_round(np.prod(1.0 - loss[a:b]) - 1.0), expected=_round(np.prod(1.0 - normal[a:b]) - 1.0),
        strength=round(float((np.abs(excess) / noise[a:b]).max()), 1), section=section.role, shot=shot.id,
        shot_age=_round(start - shot.start), still_for=_round(start - last),
        decisions=[d for d in decisions if start - REACTION <= d.time <= end],
    )


def _last_started(nodes: Sequence[_T], t: float) -> _T:
    return next((n for n in reversed(nodes) if n.start <= t), nodes[0])


def _span(curve: Curve, node_id: str, role: str, start: float, end: float) -> Span:
    a, b = curve.at(start), curve.at(end)
    return Span(id=node_id, role=role, start=_round(start), end=_round(end), viewers_start=_round(a),
                viewers_end=_round(b), change=_round(b / a - 1.0 if a > 0 else 0.0))


def edit_decisions(edit: Edit) -> list[Decision]:
    """Everything the edit does at a point in time, in order: cuts, effects, texts, sections, the drop."""
    out = [Decision(time=_round(t), what="cut" if kind == "cut" else f"{_words(kind)} transition",
                    id=_node_at(edit, t, kind)) for t, kind, _ in boundaries(edit)]
    out += [Decision(time=_round(e.start), what=_words(e.type), id=e.id) for _, e in edit.effects()]
    for text in edit.overlays:
        label = f' "{_short(text.text)}"' if text.text else ""
        out.append(Decision(time=_round(text.start), what=f"text{label}", id=text.id))
    out += [Decision(time=_round(s.start), what=f"{s.role} section starts", id=s.id)
            for s in edit.timeline.sections[1:]]
    if edit.music is not None:
        out += [Decision(time=_round(d.time), what="music drop") for d in edit.music.drops]
    return sorted(out, key=lambda d: d.time)


def _node_at(edit: Edit, t: float, kind: str) -> str:
    """The transition at ``t``, or the shot that a hard cut starts."""
    nodes = edit.shots() if kind == "cut" else [tr for tr in edit.transitions() if tr.kind == kind]
    return min(nodes, key=lambda n: abs(n.start - t)).id if nodes else ""


def _words(name: str) -> str:
    return name.replace("_", " ")


def _short(text: Optional[str], limit: int = 24) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _round(x: float) -> float:
    return round(float(x), 4)


# =========================================================================== in words


def summary_lines(report: RetentionReport, limit: int = 5) -> list[str]:
    """The report in sentences, strongest moments first."""
    lines = [f"average viewed: {report.average:.0%} of the video; still watching after {report.opening:g} s: "
             f"{report.opening_viewers:.0%}" + (f"; {report.views} views" if report.views else "")]
    for m in report.moments[:limit]:
        what = "viewers leave" if m.kind == "drop-off" else "viewers stay or come back"
        lines.append(f"{m.start:.2f}-{m.end:.2f} s, {m.section}: {what}, {_change(m.change)} "
                     f"(normal here: {_change(m.expected)})")
        on_screen = f"  on screen: shot {m.shot} for {m.shot_age:.1f} s"
        lines.append(on_screen + (f"; nothing had changed for {m.still_for:.1f} s" if m.still_for >= 1.5 else ""))
        if m.decisions:
            lines.append("  the edit: " + _listed(m.decisions))
    if len(report.moments) > limit:
        lines.append(f"and {len(report.moments) - limit} weaker moments")
    if not report.moments:
        lines.append("no moment stands out from how the curve jitters anyway")
    return lines


def _change(change: float) -> str:
    return f"{100 * change:+.1f}%"


def _listed(decisions: Sequence[Decision], limit: int = 4) -> str:
    """``7.70 s: flash transition + zoom, 8.10 s: text "WAIT"``: decisions made together share one time."""
    groups: list[list[Decision]] = []
    for d in decisions:
        if groups and d.time - groups[-1][0].time <= 0.05:
            groups[-1].append(d)
        else:
            groups.append([d])
    shown = [f"{g[0].time:.2f} s: {' + '.join(dict.fromkeys(d.what for d in g))}" for g in groups[:limit]]
    return ", ".join(shown) + (f" and {len(groups) - limit} more" if len(groups) > limit else "")


def report_signals(curve: Curve, duration: float) -> dict[str, tuple[np.ndarray, float]]:
    """The curve and the loss per step as extra lanes for :func:`editast.report.html.write_report`."""
    grid = np.arange(0.0, duration + 0.5 * curve.step, curve.step)
    loss, normal, _ = _losses(curve)
    middles = 0.5 * (curve.times[1:] + curve.times[:-1])
    return {"viewers": (np.interp(grid, curve.times, curve.values), curve.step),
            "leaving": (np.interp(grid, middles, np.maximum(loss - normal, 0.0), left=0.0, right=0.0), curve.step)}
