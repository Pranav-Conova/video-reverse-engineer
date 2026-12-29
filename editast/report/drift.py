"""Self-contained HTML view of a :class:`~editast.drift.DriftReport`.

Every number is drawn as one dot per video, baseline above recent on one scale,
with the middle half of the videos shaded and the median marked, so that a shift
can be judged by eye next to its statistics. Mixes and patterns are drawn as one
line per kind from its old share to its new one, of the cuts or effects or of the
videos, whichever moved more clearly. Style and tooltips come from the
edit report (:mod:`editast.report.html`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from editast.drift import (
    DriftReport, Feature, candidate_lines, format_change, format_value, kind_label, kinds_moved,
)
from editast.report.html import _CSS, _JS, _e, _f, _tip

__all__ = ["write_drift_report", "drift_html"]

WIDTH = 440  # px of a plot, before scaling to the page
PAD = 8  # px kept free left and right for the outermost dots
MAX_KINDS = 10  # kinds drawn per mix; drift.json has them all

_STYLE = """
main{max-width:900px}
.ft{display:grid;grid-template-columns:minmax(0,190px) minmax(0,1fr) 96px;gap:4px 16px;align-items:center;
padding:10px 0;border-top:1px solid var(--grid)}
.ft:first-of-type{border-top:0}.ft h3{margin:0;color:var(--ink)}
.ft svg{display:block;width:100%;height:auto}
.num{text-align:right;font-variant-numeric:tabular-nums}.num b{display:block;font-size:15px}
.num,.chip{font-size:12px;color:var(--ink2)}
.chip::before{content:"";display:inline-block;width:8px;height:8px;border-radius:4px;margin-right:6px;background:var(--muted)}
.chip.drifting::before{background:var(--c4)}.chip.saturated::before{background:var(--c8)}.chip.stable::before{background:var(--c3)}
.old{fill:var(--muted)}.new{fill:var(--c1)}.dot{stroke:var(--surface);stroke-width:2}
.half{fill-opacity:.18}.mid{stroke:var(--ink);stroke-width:2}
.mine{fill:var(--c2);stroke:var(--surface);stroke-width:2}.rail{stroke:var(--grid)}.link{stroke:var(--axis);stroke-width:2}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;color:var(--ink2);font-size:12px;margin:0 0 4px}
.legend svg{width:10px;height:10px;margin-right:6px}
ul.lines{margin:0;padding-left:18px}ul.lines li{margin:4px 0;overflow-wrap:anywhere}
@media (max-width:640px){.ft{grid-template-columns:minmax(0,1fr) auto}.ft>svg,.ft>.empty{grid-column:1/-1;grid-row:2}}
"""


_EXPLAIN = ("Drift: 0 is what chance alone gives with this many videos (or a change too small to notice), 1 means "
            "that the two sets do not overlap. Stable means that no shift was found: a small set can miss one. "
            "q is the evidence: the expected share of false alarms if everything up to this value is called a shift.")


def _strip(f: Feature, report: DriftReport) -> str:
    """One dot per video: baseline in the upper row, recent in the lower one."""
    mine = next((x.value for x in report.candidate.numbers if x.key == f.key), None) if report.candidate else None
    known = [v for v in (*f.baseline_values, *f.recent_values, mine) if v is not None]
    if not known:
        return '<p class="empty">No video has it.</p>'
    low, high = min(known), max(known)

    def x(value: float) -> float:
        return PAD + (WIDTH - 2 * PAD) * (value - low) / (high - low) if high > low else WIDTH / 2

    out = []
    for row, (cls, cohort, values, q) in enumerate((("old", report.baseline, f.baseline_values, f.baseline),
                                                    ("new", report.recent, f.recent_values, f.recent))):
        y = 14 + 28 * row
        out.append(f'<line class="rail" x1="0" x2="{WIDTH}" y1="{y}" y2="{y}"/>')
        if q is not None:
            left, right = x(q.q1), x(q.q3)
            out.append(f'<rect class="half {cls}" x="{_f(left)}" y="{y - 10}" width="{_f(max(1.0, right - left))}" '
                       'height="20" rx="4"/>')
        for i, (video, value) in enumerate(zip(cohort.videos, values)):
            if value is not None:  # dots on three levels, so that equal values stay visible
                out.append(f'<circle class="dot {cls}" cx="{_f(x(value))}" cy="{y + 4 * (i % 3 - 1)}" r="5" '
                           f'data-tip="{_tip([video, format_value(value, f.unit)])}"/>')
        if q is not None:
            out.append(f'<line class="mid" x1="{_f(x(q.median))}" x2="{_f(x(q.median))}" y1="{y - 12}" y2="{y + 12}"/>')
    if mine is not None:
        tip = _tip([f"candidate {report.candidate.video}", format_value(mine, f.unit)])  # type: ignore[union-attr]
        out.append(f'<path class="mine" d="M{_f(x(mine))} 21l7 7l-7 7l-7 -7z" data-tip="{tip}"/>')
    out.append(f'<text class="axis" x="0" y="70">{_e(format_value(low, f.unit))}</text>'
               f'<text class="axis" x="{WIDTH}" y="70" text-anchor="end">{_e(format_value(high, f.unit))}</text>')
    label = f"{f.label} of every video, baseline above recent"
    return f'<svg viewBox="0 0 {WIDTH} 74" role="img" aria-label="{_e(label)}">{"".join(out)}</svg>'


def _shares(f: Feature) -> str:
    """One line per kind, from its share in the baseline to its share in the recent videos."""
    kinds = kinds_moved(f)[:MAX_KINDS]
    details = {s.name: s for s in f.shares}
    if not kinds:
        return '<p class="empty">None found.</p>'
    left, width = 190, WIDTH - 190 - 92

    def x(share: float) -> float:
        return left + width * share

    out = []
    for i, (kind, old, new) in enumerate(kinds):
        y, s = 12 + 22 * i, details[kind]
        name = kind.replace("_", " ") if f.kind == "patterns" else kind_label(kind)
        tip = [name, f"used in {s.baseline_videos:.0%} → {s.recent_videos:.0%} of the videos"]
        if f.kind == "mix":
            tip.append(f"{s.baseline:.1%} → {s.recent:.1%} of the {f.key} of a video")
        out.append(f'<g data-tip="{_tip(tip)}"><rect class="hit" x="0" y="{y - 11}" width="{WIDTH}" height="22"/>'
                   f'<text class="lbl" x="0" y="{y + 4}">{_e(name)}</text>'
                   f'<line class="rail" x1="{left}" x2="{left + width}" y1="{y}" y2="{y}"/>'
                   f'<line class="link" x1="{_f(x(old))}" x2="{_f(x(new))}" y1="{y}" y2="{y}"/>'
                   f'<circle class="dot old" cx="{_f(x(old))}" cy="{y}" r="5"/>'
                   f'<circle class="dot new" cx="{_f(x(new))}" cy="{y}" r="5"/>'
                   f'<text class="lbl" x="{WIDTH}" y="{y + 4}" text-anchor="end">{old:.0%} → {new:.0%}'
                   '</text></g>')
    y = 12 + 22 * len(kinds)
    out.append(f'<text class="axis" x="{left}" y="{y + 4}">0%</text>'
               f'<text class="axis" x="{left + width}" y="{y + 4}" text-anchor="end">100%</text>')
    of = "a video's " + f.key if f.basis == "share" else "the videos"
    label = f"{f.label}: share of {of} for each kind, baseline and recent"
    return f'<svg viewBox="0 0 {WIDTH} {y + 8}" role="img" aria-label="{_e(label)}">{"".join(out)}</svg>'


def _feature(f: Feature, report: DriftReport) -> str:
    evidence = [f"drift {f.drift:.2f}" if f.drift is not None else "",
                f"q = {f.q_value:.3f}" if f.q_value is not None else ""]
    plot = _strip(f, report) if f.kind == "number" else _shares(f)
    counts = f"{f.n_baseline} and {f.n_recent} videos"
    title = f"{f.label}, share of videos" if f.basis == "videos" else f.label
    return (f'<div class="ft"><div><h3>{_e(title)}</h3><span class="chip {f.status}">{f.status}</span></div>{plot}'
            f'<div class="num" data-tip="{_tip([f.summary, counts])}"><b>{_e(format_change(f))}</b>'
            f'{"<br>".join(e for e in evidence if e)}</div></div>')


def _tiles(report: DriftReport) -> str:
    o = report.overall

    def number(value: Optional[float]) -> str:
        return "–" if value is None else f"{value:.2f}"

    tiles = [
        ("Overall drift", number(o.drift), o.status),
        ("Drifting", str(len(o.drifting)), f"of {len(report.features)} features"),
        ("Saturated", str(len(o.saturated)), "nearly everyone does it the same way"),
        ("Similarity between videos", f"{number(report.baseline.similarity)} → {number(report.recent.similarity)}",
         "1 = same editing"),
    ]
    if report.candidate is not None:
        tiles.append(("Candidate novelty", number(report.candidate.novelty), report.candidate.verdict))
    return "".join(f'<div class="tile"><div class="tl-label">{_e(k)}</div><div class="tl-value">{_e(v)}</div>'
                   f'<div class="tl-cap">{_e(c)}</div></div>' for k, v, c in tiles)


def _legend(report: DriftReport, numbers: bool) -> str:
    marks = [('<circle class="old" cx="5" cy="5" r="5"/>', f"baseline ({report.baseline.n} videos)"),
             ('<circle class="new" cx="5" cy="5" r="5"/>', f"recent ({report.recent.n} videos)")]
    if numbers:
        marks.append(('<path class="mid" d="M5 0v10"/>', "median, with the middle half of the videos shaded"))
    if numbers and report.candidate is not None:
        marks.append(('<path class="mine" d="M5 0l5 5l-5 5l-5 -5z"/>', f"candidate {report.candidate.video}"))
    items = "".join(f'<span><svg viewBox="0 0 10 10" aria-hidden="true">{mark}</svg>{_e(text)}</span>'
                    for mark, text in marks)
    return f'<p class="legend">{items}</p>'


def _card(title: str, body: str) -> str:
    return f'<section class="card"><h2>{_e(title)}</h2>{body}</section>'


def _lines(lines: list[str]) -> str:
    items = "".join(f"<li>{_e(line.replace('->', '→'))}</li>" for line in lines)
    return f'<ul class="lines">{items}</ul>'


def drift_html(report: DriftReport) -> str:
    """The report as an HTML string (see :func:`write_drift_report`)."""
    moved = [f.summary for f in report.shifts() if f.status in ("drifting", "saturated")]
    cards = [_card("Read this first", _lines(report.warnings))] if report.warnings else []
    cards.append(_card("What shifted", _lines(moved) if moved else
                       '<p class="empty">Nothing moved by more than chance explains with this many videos.</p>'))
    if report.candidate is not None:
        head, *rest = candidate_lines(report.candidate, report.recent.n)
        cards.append(_card(head[0].upper() + head[1:], _lines([line.removeprefix("- ") for line in rest])))
    for title, numbers in (("Numbers, one dot per video", True), ("Mixes and patterns", False)):
        rows = "".join(_feature(f, report) for f in report.features if (f.kind == "number") is numbers)
        cards.append(_card(title, _legend(report, numbers) + rows))
    data = _e(report.model_dump_json(indent=2))
    title = f"{report.baseline.n} baseline vs {report.recent.n} recent videos"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Format drift: {_e(title)} · editast</title>
<style>{_CSS}{_STYLE}</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">editast · drift report</div>
<h1>{_e(title)}</h1>
<p class="sub">{_e(_EXPLAIN)}</p>
<div class="tiles">{_tiles(report)}</div>
</header>
{"".join(cards)}
<details class="card"><summary>Report JSON</summary><pre>{data}</pre></details>
</main>
<div id="tip" role="tooltip" hidden></div>
<script>{_JS}</script>
</body>
</html>
"""


def write_drift_report(report: DriftReport, path: str | Path) -> Path:
    """Write ``report`` as one self-contained HTML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(drift_html(report), encoding="utf-8")
    return path
