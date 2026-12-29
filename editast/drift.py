"""Format drift and saturation: how the edits of a niche change between two sets of videos.

:func:`compare_cohorts` compares a *baseline* cohort of analysed edits (last
quarter's top videos, say) with a *recent* one and reports, feature by feature,
whether the way the videos are edited moved. It is plain statistics on the Edit
ASTs: nothing is trained and no video is decoded.

**Features.** The unit is always the video, so one busy edit cannot outvote the rest.

* Numbers, one per video (:data:`METRICS`): length of the opening shot, median
  shot, cut rate, drop position, cut rate before and after the drop, their
  ratio, cuts on the beat, effect rate. A number a video does not have (no
  drop, no music) is left out, not counted as zero. The *drop* is the first
  music drop, else the start of the first ``drop`` section, that has at least
  :data:`MIN_LEAD` seconds of video on both sides.
* Mixes: the kinds of transition and of effect, looked at in two ways: as shares
  of each video's own transitions and effects, averaged over the cohort, and as
  the share of videos that use a kind at all.
* Patterns: the share of videos in which each inferred rule was found, or that
  have music or a drop at all (:data:`HABITS`).

**Distance**, 0 (same) to 1 (nothing in common): the Kolmogorov-Smirnov distance
for numbers, the Jensen-Shannon distance (base 2) for the shares of a mix, and the
largest change in a share of videos for its users and for patterns. The clearer of
the two looks at a mix counts, with its p-value doubled. Unlike PSI or KL
divergence, Jensen-Shannon needs no smoothing for a kind missing on one side.

**Size** of a number's change: the area between the two distributions (Wasserstein
distance), relative to the baseline median, or in points for a share. The distance
only says how cleanly the cohorts separate, the size whether anyone would notice.
A change smaller than :data:`SMALL_CHANGE` counts as no drift, whatever the test says.

**Drift.** Two small cohorts drawn from the *same* videos are already some distance
apart. So the videos are split at random into two groups of the same sizes, many
times (every possible split when there are few), and

* ``drift`` = (distance - mean random distance) / (1 - mean random distance),
  floored at 0: 0 is what chance alone gives, 1 is complete separation;
* ``p_value`` = the share of splits at least as far apart as the real cohorts;
  ``q_value`` is that corrected for testing many features (Benjamini-Hochberg).

**Status** of a feature:

* ``drifting``: a distance of at least :data:`MATERIAL` with ``q_value`` up to
  :data:`FALSE_DISCOVERY_RATE`, and for a number a size of at least :data:`SMALL_CHANGE`.
* ``saturated``: the same, and the recent videos converged on one way of doing it,
  the sign of a worn-out format. For a number, its interquartile range at least
  halved (relative to the median if that shrank) by more than chance explains; for
  mixes and patterns, one kind went from optional to near-universal (in
  :data:`UNIVERSAL` of the recent videos).
* ``stable``: no shift found, or one too small to matter. Small sets can miss one.
* ``inconclusive``: looks shifted (drift of at least :data:`MATERIAL`, a median that
  moved by at least :data:`LARGE_CHANGE`, or a share of videos or of a mix that moved
  by at least :data:`LARGE_SHARE`), but chance could explain it; or fewer than
  :data:`SMALL_COHORT` videos on a side have the feature, because the set is small
  or because the habit is gone. A drop that is gone shows up under patterns.

**Candidate.** :func:`compare_cohorts` can also place one edit against the recent
cohort. Its ``saturation`` is its mean :func:`~editast.bench.evaluate.similarity`
to the three most similar recent videos and its ``novelty`` is one minus that. With
at least :data:`SMALL_COHORT` recent videos, a saturation of :data:`LOOKALIKE` or
more is ``saturated``. Else, with at least :data:`MIN_PEERS`, the candidate and the
recent videos are scored as one pool, and it is ``novel`` or ``saturated`` when it is
among the :data:`EXTREME` of the pool with the lowest or highest saturation.

The result is a :class:`DriftReport`; its fields are the keys of ``drift.json``.
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field
from pathlib import PureWindowsPath
from typing import Any, Callable, Hashable, Literal, Mapping, Optional, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.special import rel_entr
from scipy.stats import false_discovery_control, fisher_exact, wasserstein_distance

import editast
from editast.ast.nodes import Edit
from editast.bench.evaluate import BEAT_WINDOW, boundaries, edit_signature, signature_similarity
from editast.fetch import is_url
from editast.pipeline import STAGES, pattern_key, pattern_phrase
from editast.report.tree import edit_duration, edit_metrics

REPORT_VERSION = "1.0"

SMALL_COHORT = 5  # videos per cohort a verdict needs; the report warns below this
MIN_VALUES = 3  # videos per cohort needed to measure the drift at all
MIN_LEAD = 1.0  # s of video needed on both sides of a drop to compare the pace around it
MATERIAL = 0.2  # distance that matters: two normal distributions half a standard deviation apart
SMALL_CHANGE = (0.05, 0.03)  # size of a number's change that never matters: of the baseline median, or in points
LARGE_CHANGE = (0.25, 0.10)  # change of a median that is not called stable, even if chance could explain it
LARGE_SHARE = 0.5  # the same for a kind or pattern: from half of the videos to none, say
FALSE_DISCOVERY_RATE = 0.1  # expected share of false alarms among the flagged features
MAX_SPLITS = 5000  # random splits when there are too many to try them all
CONVERGED = 0.5  # recent / baseline interquartile range at which a number has converged
UNIVERSAL = 0.8  # share of the recent videos that makes a kind near-universal ...
RISE = 0.2  # ... when it rose by at least this much
SPREAD_P = 0.05  # evidence needed to call a change convergence
LOOKALIKE = 0.8  # similarity of two takes on one edit; unrelated edits of a niche are near 0.6
NEIGHBOURS = 3  # recent videos a candidate is compared with
EXTREME = 0.1  # part of the pool, at either end, that is novel or saturated
MIN_PEERS = 9  # recent videos needed to rank a candidate: in a pool of 10, any video is at one end 1 time in 10
HABITS = {"has_music": "have music with a beat", "has_drop": "have a drop"}  # counted next to the inferred patterns
_NONE = "none"  # the mix of a video without any transition / effect
_EPS = 1e-9

Status = Literal["stable", "drifting", "saturated", "inconclusive"]
Verdict = Literal["novel", "typical", "saturated", "inconclusive"]
NamedEdit = tuple[str, Edit]


# =========================================================================== report


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Quartiles(_Model):
    """A number's distribution over the videos of one cohort."""

    median: float
    q1: float
    q3: float


class Share(_Model):
    """One kind of transition or effect, or one pattern, in both cohorts (all 0..1)."""

    name: str
    baseline: float = Field(description="mixes: average share of a video's transitions / effects; "
                                        "patterns: share of videos")
    recent: float
    change: float = Field(description="recent - baseline")
    baseline_videos: float = Field(description="share of the videos in which it occurs at all")
    recent_videos: float


class Feature(_Model):
    """How one editing habit differs between the cohorts."""

    key: str
    label: str
    kind: Literal["number", "mix", "patterns"]
    unit: str = Field(description="s, share (0..1), /min or x")
    status: Status
    drift: Optional[float] = Field(description="0 = chance level or a change too small to matter, 1 = complete "
                                               "separation; null when too few videos have the feature")
    distance: Optional[float] = Field(description="raw distance between the cohorts, 0..1")
    size: Optional[float] = Field(default=None, description="numbers: area between the two distributions, relative to "
                                                            "the baseline median (the largest value if that is 0), or "
                                                            "in points (0..1) for a share")
    basis: Optional[Literal["share", "videos"]] = Field(
        default=None, description="mixes: which look was clearer and gave the drift, distance and p_value: the `share` "
                                  "of a video's transitions / effects, or the `videos` that use a kind")
    p_value: Optional[float]
    q_value: Optional[float] = Field(description="p_value corrected for the number of features tested")
    n_baseline: int = Field(description="baseline videos that have the feature")
    n_recent: int
    baseline: Optional[Quartiles] = Field(default=None, description="numbers only")
    recent: Optional[Quartiles] = None
    baseline_values: list[Optional[float]] = Field(default_factory=list, description="numbers: every video's value, in "
                                                                                     "the order of `baseline.videos`")
    recent_values: list[Optional[float]] = Field(default_factory=list)
    change: Optional[float] = Field(default=None, description="numbers: recent median - baseline median")
    relative_change: Optional[float] = Field(default=None, description="change / baseline median")
    shares: list[Share] = Field(default_factory=list, description="mixes and patterns: largest change first")
    saturated_kinds: list[str] = Field(default_factory=list, description="mixes and patterns with status saturated: "
                                                                         "the kinds that became near-universal")
    summary: str = Field(default="", description="the change in one line")


class Cohort(_Model):
    n: int
    videos: list[str]
    similarity: Optional[float] = Field(description="mean pairwise `editast compare` similarity: how alike "
                                                    "the videos are (1 = same editing; not tested against chance)")


class Overall(_Model):
    drift: Optional[float] = Field(description="mean drift of the features that could be tested, 0..1")
    status: Literal["stable", "drifting", "inconclusive"] = Field(
        description="drifting: a feature is drifting or saturated; inconclusive: none is, but the mean drift is at "
                    "least 0.2, most tested features are inconclusive, or a side has fewer than 5 videos")
    drifting: list[str] = Field(description="feature keys by status")
    saturated: list[str]
    stable: list[str]
    inconclusive: list[str]


class Neighbour(_Model):
    video: str
    similarity: float


class CandidateNumber(_Model):
    key: str
    label: str
    unit: str
    value: float
    recent_median: float
    percentile: float = Field(description="share of the recent videos below this value (ties count half)")
    unusual: bool = Field(description="known for 5 or more recent videos, more than 1.5 interquartile ranges outside "
                                      "their middle half, and at least 5% (3 points for a share) off their median")


class CandidateKind(_Model):
    feature: str = Field(description="transitions, effects or patterns")
    name: str
    recent_videos: float = Field(description="share of the recent videos that also use it")


class Candidate(_Model):
    video: str
    verdict: Verdict
    saturation: float = Field(description="mean similarity to the most similar recent videos, 0..1")
    novelty: float = Field(description="1 - saturation")
    crowding: Optional[float] = Field(description="share of the recent videos that are less similar to their own "
                                                  "nearest neighbours than the candidate is to its (ties count half)")
    peer_novelty: Optional[Quartiles] = Field(description="novelty of the recent videos, scored in the same way with "
                                                          "the candidate as one of their possible neighbours")
    nearest: list[Neighbour]
    numbers: list[CandidateNumber]
    kinds: list[CandidateKind]


class DriftReport(_Model):
    """The content of ``drift.json``."""

    report_version: str = REPORT_VERSION
    editast_version: str = editast.__version__
    baseline: Cohort
    recent: Cohort
    overall: Overall
    features: list[Feature]
    candidate: Optional[Candidate] = None
    warnings: list[str] = Field(default_factory=list)

    def shifts(self) -> list[Feature]:
        """The features by how much they moved: supported changes first, then by drift."""
        flagged = ("saturated", "drifting")
        return sorted((f for f in self.features if f.drift is not None),
                      key=lambda f: (f.status not in flagged, -f.drift))  # type: ignore[operator]


# =========================================================================== features of one edit


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str
    rises: str  # what a higher / lower value means, in words
    falls: str


METRICS: tuple[Metric, ...] = (
    Metric("opening_shot", "hook (opening shot)", "s", "got longer", "got shorter"),
    Metric("median_shot", "median shot", "s", "got longer", "got shorter"),
    Metric("cut_rate", "cut rate", "/min", "rose", "fell"),
    Metric("drop_position", "drop position", "share", "moved later", "moved earlier"),
    Metric("cut_rate_before_drop", "cut rate before drop", "/min", "rose", "fell"),
    Metric("cut_rate_after_drop", "cut rate after drop", "/min", "rose", "fell"),
    Metric("drop_acceleration", "speed-up at the drop", "x", "rose", "fell"),
    Metric("cuts_on_beat", "cuts on the beat", "share", "rose", "fell"),
    Metric("effect_rate", "effect rate", "/min", "rose", "fell"),
)
MIXES: dict[str, str] = {"transitions": "transition mix", "effects": "effect mix"}


@dataclass
class EditFeatures:
    """What :func:`compare_cohorts` compares, for one video."""

    metrics: dict[str, Optional[float]]
    mixes: dict[str, dict[str, float]]  # "transitions" / "effects" -> kind -> share of the video's own
    patterns: set[str] = field(default_factory=set)  # keys as in `batch`, e.g. cut_every_n_beats[n=1]
    habits: set[str] = field(default_factory=set)  # which of HABITS it has

    def kinds(self, feature: str) -> set[str]:
        return self.patterns | self.habits if feature == "patterns" else set(self.mixes[feature]) - {_NONE}


def edit_features(edit: Edit) -> EditFeatures:
    """The features of one edit (see the module docstring)."""
    m = edit_metrics(edit)
    metrics: dict[str, Optional[float]] = {
        "opening_shot": m.first_cut, "median_shot": m.median_shot, "cut_rate": m.cuts_per_minute,
        "cuts_on_beat": m.on_beat_ratio,
        "effect_rate": 60.0 * sum(m.effect_counts.values()) / m.duration if m.duration > 0 else None,
    }
    drop = _drop_time(edit, m.duration)
    if drop is not None:
        cuts = edit.cut_times()
        after = sum(t >= drop - BEAT_WINDOW for t in cuts)  # editors cut a little ahead of the drop
        before = len(cuts) - after
        rest = m.duration - drop
        metrics |= {
            "drop_position": drop / m.duration,
            "cut_rate_before_drop": 60.0 * before / drop,
            "cut_rate_after_drop": 60.0 * after / rest,
            # Half a cut on each side keeps the ratio finite when nothing is cut before the drop.
            "drop_acceleration": ((after + 0.5) / rest) / ((before + 0.5) / drop),
        }
    kinds = [kind for _, kind, _ in boundaries(edit)]
    has = {"has_music": edit.music is not None and edit.music.bpm is not None, "has_drop": drop is not None}
    metrics = {key: v for key, v in metrics.items() if v is not None and math.isfinite(v)}  # NaN in a file: unknown
    return EditFeatures(
        metrics={metric.key: metrics.get(metric.key) for metric in METRICS},
        mixes={"transitions": _mix({k: kinds.count(k) for k in kinds}), "effects": _mix(m.effect_counts)},
        patterns={pattern_key(p.rule, p.params) for p in edit.patterns},
        habits={habit for habit in HABITS if has[habit]},
    )


def _drop_time(edit: Edit, duration: float) -> Optional[float]:
    times = sorted(d.time for d in edit.music.drops) if edit.music is not None else []
    times += [s.start for s in edit.timeline.sections if s.role == "drop"]
    return next((t for t in times if MIN_LEAD <= t <= duration - MIN_LEAD), None)


def _mix(counts: Mapping[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    return {k: n / total for k, n in counts.items()} if total else {_NONE: 1.0}


# =========================================================================== statistics


@functools.lru_cache(maxsize=4)
def _splits(n_a: int, n_b: int) -> np.ndarray:
    """Ways to deal ``n_a + n_b`` videos into the two cohorts: boolean rows, ``True`` = baseline.

    Row 0 is the real split (the first ``n_a`` videos). The other rows are every
    other split, or a fixed random sample of them when there are too many.
    """
    n = n_a + n_b
    if math.comb(n, n_a) <= MAX_SPLITS:
        picks = np.array(list(itertools.combinations(range(n), n_a)))
        rows = np.zeros((len(picks), n), bool)
        np.put_along_axis(rows, picks, True, axis=1)
        return rows
    real = np.arange(n) < n_a
    shuffled = np.random.default_rng(0).permuted(np.tile(real, (MAX_SPLITS - 1, 1)), axis=1)
    return np.vstack([real, shuffled])


@dataclass
class _Test:
    distance: float
    drift: float
    p_value: float


def _test(distances: Callable[[np.ndarray], np.ndarray], n_a: int, n_b: int) -> Optional[_Test]:
    """Compare the real split's distance with that of random splits (``None``: too few videos)."""
    if min(n_a, n_b) < MIN_VALUES:
        return None
    d = distances(_splits(n_a, n_b))
    observed, chance = float(d[0]), float(d.mean())
    drift = max(0.0, (observed - chance) / (1.0 - chance)) if chance < 1.0 - _EPS else 0.0
    return _Test(observed, drift, float(np.mean(d >= observed - _EPS)))


def _ks_distance(values: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Two-sample Kolmogorov-Smirnov distance of each split of ``values``."""
    order = np.argsort(values, kind="stable")
    distinct = np.append(np.diff(values[order]) > _EPS, True)  # compare the CDFs after each run of ties

    def distances(splits: np.ndarray) -> np.ndarray:
        in_a = splits[:, order]
        cdf_a = np.cumsum(in_a, axis=1) / in_a.sum(axis=1, keepdims=True)
        cdf_b = np.cumsum(~in_a, axis=1) / (~in_a).sum(axis=1, keepdims=True)
        return np.abs(cdf_a - cdf_b)[:, distinct].max(axis=1)

    return distances


def _cohort_means(splits: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the per-video ``rows`` over the baseline and over the recent videos of each split."""
    a = splits.astype(float)
    return a @ rows / a.sum(axis=1, keepdims=True), (1.0 - a) @ rows / (1.0 - a).sum(axis=1, keepdims=True)


def _mix_distance(shares: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Jensen-Shannon distance between the average mixes of each split (rows = videos, columns = kinds)."""

    def distances(splits: np.ndarray) -> np.ndarray:
        a, b = _cohort_means(splits, shares)
        middle = 0.5 * (a + b)
        divergence = (rel_entr(a, middle) + rel_entr(b, middle)).sum(axis=1) / (2.0 * math.log(2.0))
        return np.sqrt(np.clip(divergence, 0.0, 1.0))  # rounding can take equal mixes a hair below 0

    return distances


def _usage_distance(used: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Largest change in any column's share of videos, for each split."""

    def distances(splits: np.ndarray) -> np.ndarray:
        a, b = _cohort_means(splits, used)
        return np.abs(a - b).max(axis=1)

    return distances


def _quartiles(values: np.ndarray) -> Quartiles:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return Quartiles(median=_round(median), q1=_round(q1), q3=_round(q3))


def _size(gap: float, a: np.ndarray, b: np.ndarray, unit: str) -> float:
    """``gap`` relative to the median of ``a`` (the largest value if that is 0), or as it is for a share."""
    scale = 1.0 if unit == "share" else float(np.median(a)) or float(max(a.max(), b.max()))
    return float(gap) / scale if scale > _EPS else 0.0


def _small(size: Optional[float], unit: str) -> bool:
    """Is a change of this :func:`_size` too small for anyone to notice?"""
    return size is not None and size < SMALL_CHANGE[unit == "share"]


def _converged(a: np.ndarray, b: np.ndarray) -> bool:
    """Did the interquartile range at least halve from ``a`` to ``b``, by more than chance?

    Each cohort is centred on its median, so that a shift alone does not count, and
    divided by it when the median shrank: edits that all became twice as fast are as
    varied as before. A number that fell to 0 is gone, not converged.
    """
    mid_a, mid_b = np.median(a), np.median(b)
    if mid_b <= _EPS:
        return False
    a, b = ((a - mid_a) / mid_a, (b - mid_b) / mid_b) if mid_b < mid_a else (a - mid_a, b - mid_b)
    range_a, range_b = (np.subtract(*np.percentile(v, [75, 25])) for v in (a, b))
    if range_a <= _EPS or range_b > CONVERGED * range_a + _EPS:
        return False
    pooled = np.concatenate([a, b])

    def recent_part(splits: np.ndarray) -> np.ndarray:  # iqr(b) / (iqr(a) + iqr(b))
        rows = np.broadcast_to(pooled, splits.shape)
        iqr_a, iqr_b = (np.subtract(*np.percentile(rows[part].reshape(len(splits), -1), [75, 25], axis=1))
                        for part in (splits, ~splits))
        return np.where(iqr_a + iqr_b > _EPS, iqr_b / np.maximum(iqr_a + iqr_b, _EPS), 0.5)

    part = recent_part(_splits(a.size, b.size))
    return bool(np.mean(part <= part[0] + _EPS) <= SPREAD_P)


def _saturating(share: Share, n_a: int, n_b: int) -> bool:
    """Did this kind go from optional to near-universal, by more than chance (Fisher's exact test)?"""
    if share.name in (_NONE, "cut") or share.recent_videos < UNIVERSAL - _EPS \
            or share.recent_videos - share.baseline_videos < RISE - _EPS:
        return False
    used_a, used_b = round(share.baseline_videos * n_a), round(share.recent_videos * n_b)
    return bool(fisher_exact([[used_a, n_a - used_a], [used_b, n_b - used_b]], alternative="less")[1] <= SPREAD_P)


def _round(x: float) -> float:
    return round(float(x), 4)


# =========================================================================== cohorts


def compare_cohorts(baseline: Sequence[NamedEdit], recent: Sequence[NamedEdit],
                    candidate: Optional[NamedEdit] = None) -> DriftReport:
    """Compare two cohorts of ``(name, edit)`` pairs (see the module docstring).

    Repeats of one video within a cohort count once. ``candidate`` is scored
    against the recent cohort, which leaves out the candidate itself. Raises
    ``ValueError`` when a cohort has no edit with shots.
    """
    warnings: list[str] = []
    base, new = _unique("baseline", baseline, warnings), _unique("recent", recent, warnings)
    if candidate is not None:
        others = [(name, edit) for name, edit in new if _video_id(edit) != _video_id(candidate[1])]
        if len(others) < len(new):
            warnings.append(f"the candidate {candidate[0]} is one of the recent videos, so it was left out of them")
            new = others
    for role, cohort in (("baseline", base), ("recent", new)):
        if not cohort:
            raise ValueError("; ".join([f"no {role} edits to compare", *warnings]))
    warnings += _cohort_warnings(base, new)

    fa, fb = [edit_features(e) for _, e in base], [edit_features(e) for _, e in new]
    features = [_number_feature(m, fa, fb) for m in METRICS]
    features += [_mix_feature(key, label, fa, fb) for key, label in MIXES.items()]
    features.append(_pattern_feature(fa, fb))
    _set_statuses(features)
    gone: dict[str, list[str]] = {}  # numbers that one side does not have at all
    for f in features:
        known = f.n_baseline, f.n_recent
        if min(known) < SMALL_COHORT <= min(len(base), len(new)) and any(known):
            have = f"{f.n_baseline} of {len(base)} baseline and {f.n_recent} of {len(new)} recent videos"
            if min(known):
                warnings.append(f"{f.label}: only {have} have it")
            else:
                gone.setdefault(have, []).append(f.label)
    warnings += [f"not compared, because only one side has them ({have}): {', '.join(labels)}"
                 for have, labels in gone.items()]

    similar_a, similar_b = _pairwise(base), _pairwise(new)
    return DriftReport(
        baseline=Cohort(n=len(base), videos=[name for name, _ in base], similarity=_mean_pairwise(similar_a)),
        recent=Cohort(n=len(new), videos=[name for name, _ in new], similarity=_mean_pairwise(similar_b)),
        overall=_overall(features, len(base), len(new)),
        features=features,
        candidate=_score_candidate(candidate, new, fb, similar_b) if candidate is not None else None,
        warnings=warnings,
    )


def _video_id(edit: Edit) -> Hashable:
    """Identifies the analysed video: its URL, or its file name (without the folder), length and cuts."""
    source = edit.media.source
    if is_url(source):
        return source
    return PureWindowsPath(source).name, round(edit.media.duration, 1), tuple(round(t, 2) for t in edit.cut_times())


def _unique(role: str, cohort: Sequence[NamedEdit], warnings: list[str]) -> list[NamedEdit]:
    """The cohort's edits that have something to compare, one per video."""
    seen: dict[Hashable, NamedEdit] = {}
    repeats = 0
    for name, edit in cohort:
        if missing := _missing(edit):
            warnings.append(f"{role}: skipped {name}, which has no {missing}")
            continue
        repeats += _video_id(edit) in seen
        seen.setdefault(_video_id(edit), (name, edit))
    if repeats:
        warnings.append(f"{role}: {_count(repeats, 'file')} repeated a video that was already counted")
    return list(seen.values())


def _missing(edit: Edit) -> str:
    """What an edit lacks to be compared at all (empty: nothing)."""
    return "shots" if not edit.shots() else "length" if edit_duration(edit) <= 0 else ""


def _cohort_warnings(base: Sequence[NamedEdit], new: Sequence[NamedEdit]) -> list[str]:
    out = []
    small = [f"{len(c)} {role}" for role, c in (("baseline", base), ("recent", new)) if len(c) < SMALL_COHORT]
    if small:
        out.append(f"only {' and '.join(small)} video(s): too few to tell a trend from chance, "
                   f"so read every number below as an anecdote (use {SMALL_COHORT} or more a side, better 20)")
    ids = {_video_id(edit) for _, edit in base}
    shared = [name for name, edit in new if _video_id(edit) in ids]
    if shared:
        out.append(f"{_count(len(shared), 'video')} in both cohorts ({_some(shared)}), which hides drift")
    differences = _analysis_differences([e for _, e in base], [e for _, e in new])
    if differences:
        out.append(f"the cohorts were analysed differently ({'; '.join(differences)}), which can look like drift: "
                   "re-analyse both with the same version and options")
    return out


def _analysis_differences(base: Sequence[Edit], new: Sequence[Edit]) -> list[str]:
    """Differences in tool version, settings and analyzer coverage, from the edits' provenance."""

    def seen(edits: Sequence[Edit], get: Callable[[Mapping[str, Any]], Any]) -> list[str]:
        return sorted({str(v) for v in (get(e.provenance) for e in edits) if v is not None})

    def nested(section: str, key: str) -> Callable[[Mapping[str, Any]], Any]:
        return lambda p: p[section].get(key) if isinstance(p.get(section), dict) else None

    out = []
    settings = {"version": lambda p: p.get("version")}
    settings |= {k: nested("config", k) for k in ("analysis_long_side", "target_fps", "max_duration", "beat_tolerance")}
    for name, get in settings.items():
        a, b = seen(base, get), seen(new, get)
        if a and b and a != b:
            out.append(f"{name} {'/'.join(a)} vs {'/'.join(b)}")
    for stage in STAGES:
        ran = [[str(s).startswith("ok") for s in (nested("analyzers", stage)(e.provenance) for e in edits)
                if s is not None] for edits in (base, new)]
        if all(ran) and abs(np.mean(ran[0]) - np.mean(ran[1])) >= RISE:
            out.append(f"{stage} analysis ran on {np.mean(ran[0]):.0%} vs {np.mean(ran[1]):.0%} of the videos")
    return out


# --------------------------------------------------------------------------- features

# These builders leave a feature "saturated" if the recent videos converged on it, else "drifting";
# _set_statuses then keeps that only where the evidence supports a change at all.


def _number_feature(metric: Metric, fa: Sequence[EditFeatures], fb: Sequence[EditFeatures]) -> Feature:
    a, b = _known(metric, fa), _known(metric, fb)
    test = _test(_ks_distance(np.concatenate([a, b])), a.size, b.size)
    size = _round(_size(wasserstein_distance(a, b), a, b, metric.unit)) if a.size and b.size else None
    if test and _small(size, metric.unit):
        test.drift = 0.0
    qa, qb = (_quartiles(v) if v.size else None for v in (a, b))
    change = _round(qb.median - qa.median) if qa and qb else None
    return _feature(
        metric.key, metric.label, "number", metric.unit, a.size, b.size, test,
        converged=test is not None and _converged(a, b), size=size, baseline=qa, recent=qb,
        baseline_values=_values(metric, fa), recent_values=_values(metric, fb), change=change,
        relative_change=_round(change / qa.median) if qa and change is not None and qa.median > 0 else None,
    )


def _known(metric: Metric, features: Sequence[EditFeatures]) -> np.ndarray:
    return np.array([v for f in features if (v := f.metrics[metric.key]) is not None], float)


def _values(metric: Metric, features: Sequence[EditFeatures]) -> list[Optional[float]]:
    return [None if (v := f.metrics[metric.key]) is None else _round(v) for f in features]


def _mix_feature(key: str, label: str, fa: Sequence[EditFeatures], fb: Sequence[EditFeatures]) -> Feature:
    names = sorted({k for f in (*fa, *fb) for k in f.mixes[key]})
    rows = np.array([[f.mixes[key].get(k, 0.0) for k in names] for f in (*fa, *fb)])
    shares = _shares(names, rows, rows > 0, len(fa))
    looks = {"share": _test(_mix_distance(rows), len(fa), len(fb)),
             "videos": _test(_usage_distance((rows > 0).astype(float)), len(fa), len(fb))}
    # The clearer look: one that matters before one that does not, then the lower p-value.
    basis, test = min(looks.items(), key=lambda look: (look[1].distance < MATERIAL, look[1].p_value) if look[1] else ())
    if test:
        test.p_value = min(1.0, 2.0 * test.p_value)  # two looks, two chances of a false alarm
    full = [s.name for s in shares if _saturating(s, len(fa), len(fb))]
    return _feature(key, label, "mix", "share", len(fa), len(fb), test, converged=bool(full), basis=basis,
                    shares=shares, saturated_kinds=full)


def _pattern_feature(fa: Sequence[EditFeatures], fb: Sequence[EditFeatures]) -> Feature:
    names = sorted(set().union(*(f.kinds("patterns") for f in (*fa, *fb))))
    used = np.array([[k in f.kinds("patterns") for k in names] or [False] for f in (*fa, *fb)], float)
    shares = _shares(names, used, used > 0, len(fa))
    test = _test(_usage_distance(used), len(fa), len(fb))
    full = [s.name for s in shares if _saturating(s, len(fa), len(fb))]
    return _feature("patterns", "patterns", "patterns", "share", len(fa), len(fb), test, converged=bool(full),
                    shares=shares, saturated_kinds=full)


def _feature(key: str, label: str, kind: Any, unit: str, n_a: int, n_b: int, test: Optional[_Test],
             converged: bool, **details: Any) -> Feature:
    return Feature(key=key, label=label, kind=kind, unit=unit, n_baseline=n_a, n_recent=n_b,
                   status="saturated" if converged else "drifting",
                   drift=_round(test.drift) if test else None, distance=_round(test.distance) if test else None,
                   p_value=_round(test.p_value) if test else None, q_value=None, **details)


def _shares(names: Sequence[str], rows: np.ndarray, used: np.ndarray, n_a: int) -> list[Share]:
    out = []
    for name, col, hit in zip(names, rows.T, used.T):
        a, b = float(col[:n_a].mean()), float(col[n_a:].mean())
        out.append(Share(name=name, baseline=_round(a), recent=_round(b), change=_round(b - a),
                         baseline_videos=_round(hit[:n_a].mean()), recent_videos=_round(hit[n_a:].mean())))
    return sorted(out, key=lambda s: (-abs(s.change), s.name))


def _set_statuses(features: Sequence[Feature]) -> None:
    """Fill in every feature's ``q_value``, final ``status`` (see the module docstring) and ``summary``."""
    tested = [f for f in features if f.p_value is not None]
    if tested:
        for f, q in zip(tested, false_discovery_control([f.p_value for f in tested])):
            f.q_value = _round(q)
    for f in features:
        if f.distance is None or f.drift is None or f.q_value is None \
                or min(f.n_baseline, f.n_recent) < SMALL_COHORT:
            f.status = "inconclusive"
        elif _small(f.size, f.unit):
            f.status = "stable"
        elif f.distance < MATERIAL or f.q_value > FALSE_DISCOVERY_RATE:
            f.status = "inconclusive" if _looks_shifted(f) else "stable"
        if f.status != "saturated":
            f.saturated_kinds = []
        f.summary = _summary(f)


def _looks_shifted(f: Feature) -> bool:
    """Is the change, as the table shows it, large enough to mention even if chance could explain it?"""
    if (f.drift or 0.0) >= MATERIAL:
        return True
    if f.kind != "number":
        return any(abs(new - old) >= LARGE_SHARE - _EPS for _, old, new in kinds_moved(f))
    change = f.change if f.unit == "share" or f.relative_change is None else f.relative_change
    return change is not None and abs(change) >= LARGE_CHANGE[f.unit == "share"]


def _overall(features: Sequence[Feature], n_a: int, n_b: int) -> Overall:
    drifts = [f.drift for f in features if f.drift is not None]
    by_status: dict[str, list[str]] = {s: [f.key for f in features if f.status == s]
                                       for s in ("drifting", "saturated", "stable", "inconclusive")}
    mean = _round(np.mean(drifts)) if drifts else None
    unsure = sum(f.status == "inconclusive" and f.drift is not None for f in features)
    if by_status["drifting"] or by_status["saturated"]:
        status: Any = "drifting"
    elif mean is None or mean >= MATERIAL or min(n_a, n_b) < SMALL_COHORT or unsure > len(by_status["stable"]):
        status = "inconclusive"
    else:
        status = "stable"
    return Overall(drift=mean, status=status, **by_status)


# --------------------------------------------------------------------------- wording


def format_value(value: float, unit: str) -> str:
    """``0.41, "share" -> "41%"``; ``2.1, "s" -> "2.10 s"``; ``61.3, "/min" -> "61/min"``."""
    if unit == "share":
        return f"{100 * value:.0f}%"
    return {"s": f"{value:.2f} s", "/min": f"{value:.0f}/min", "x": f"{value:.1f}x"}[unit]


def format_change(feature: Feature) -> str:
    """The change of a number's median, or of the kind that moved most: ``-52%`` or ``+24 pts``."""
    if feature.kind != "number":
        return next((_points(new - old) for _, old, new in kinds_moved(feature)), "-")
    if feature.change is None:
        return "-"
    if feature.unit == "share":
        return _points(feature.change)
    if feature.relative_change is None:
        return f"{'+' if feature.change >= 0 else '-'}{format_value(abs(feature.change), feature.unit)}"
    return f"{100 * feature.relative_change:+.0f}%"


def _points(change: float) -> str:
    return f"{100 * change:+.0f} pts"


def _summary(f: Feature) -> str:
    """The feature's change in one line."""
    if f.kind == "number":
        return _number_summary(f)
    moved = [kind for kind in kinds_moved(f) if abs(kind[2] - kind[1]) >= 0.01]
    if not moved:
        return f"{f.label}: no change" if f.shares else f"{f.label}: none found"
    if f.kind == "patterns":
        return "; ".join(f"{new:.0%} of the recent videos {HABITS.get(name) or pattern_phrase(name)} ({old:.0%} before)"
                         for name, old, new in moved[:max(1, len(f.saturated_kinds))])
    if f.basis == "videos":
        return ", ".join(f"{_kind_phrase(name, f.key)} in {old:.0%} -> {new:.0%} of the videos"
                         for name, old, new in moved[:3])
    text = f"{f.key}: " + ", ".join(f"{kind_label(name)} {_points(new - old)} ({old:.0%} -> {new:.0%})"
                                    for name, old, new in moved[:3])
    return text + "".join(f"; {kind_label(s.name)} now in {s.recent_videos:.0%} of the videos "
                          f"({s.baseline_videos:.0%} before)" for s in f.shares if s.name in f.saturated_kinds)


def kinds_moved(f: Feature) -> list[tuple[str, float, float]]:
    """``(kind, baseline, recent)`` in the terms the feature was judged by: saturated kinds, then the largest change."""
    kinds = [(s.name, s.baseline_videos, s.recent_videos) if f.basis == "videos" else (s.name, s.baseline, s.recent)
             for s in f.shares]
    return sorted(kinds, key=lambda k: (k[0] not in f.saturated_kinds, -abs(k[2] - k[1])))


def _kind_phrase(name: str, feature: str) -> str:
    """``"flash", "transitions" -> "flash transitions"``."""
    return f"no {feature}" if name == _NONE else f"{kind_label(name)} {feature}"


def _number_summary(f: Feature) -> str:
    if f.baseline is None or f.recent is None or f.change is None:
        return f"{f.label}: unknown in the {'baseline' if f.baseline is None else 'recent'} videos"
    old, new = format_value(f.baseline.median, f.unit), format_value(f.recent.median, f.unit)
    if old == new:
        text = f"{f.label}: same median ({new})"
    else:
        metric = next(m for m in METRICS if m.key == f.key)
        text = f"{f.label} {metric.rises if f.change > 0 else metric.falls}: {old} -> {new} ({format_change(f)})"
    middle = f.change if f.unit == "share" or f.relative_change is None else f.relative_change
    spread = abs(middle) < (f.size or 0.0) / 2  # the median tells less than half of the change
    if f.status == "saturated" or (spread and f.status != "stable"):
        was, now = (f"{format_value(q.q1, f.unit)} to {format_value(q.q3, f.unit)}" for q in (f.baseline, f.recent))
        text += f"; half of the recent videos are at {now} ({was} before)"
    return text


def kind_label(name: str) -> str:
    """``rgb_split -> "rgb split"``, ``cut -> "hard cut"``."""
    return {"cut": "hard cut", _NONE: "none at all"}.get(name, name.replace("_", " "))


def moved(feature: Feature) -> tuple[str, str, str]:
    """``(name, baseline, recent)`` to show for a feature: its medians, or the kind that moved most."""
    if feature.kind == "number":
        return (feature.label, *(format_value(q.median, feature.unit) if q else "-"
                                 for q in (feature.baseline, feature.recent)))
    if not feature.shares:
        return feature.label, "-", "-"
    name, old, new = kinds_moved(feature)[0]
    if feature.basis == "videos":
        text = f"videos with {_kind_phrase(name, feature.key)}"
    else:
        text = f"{feature.key}: {name if feature.kind == 'patterns' else kind_label(name)}"
    return text, f"{old:.0%}", f"{new:.0%}"


def summary_lines(report: DriftReport) -> list[str]:
    """The report in sentences: the overall drift, what moved, and the candidate."""
    o = report.overall
    counts = ", ".join(f"{len(keys)} {status}" for status, keys in (
        ("drifting", o.drifting), ("saturated", o.saturated), ("stable", o.stable), ("inconclusive", o.inconclusive)))
    lines = [f"overall: {o.status}" + (f", drift {o.drift:.2f}" if o.drift is not None else "") + f" ({counts})"]
    ranked = report.shifts()
    lines += [f"- {f.summary}" for f in ranked if f.status in ("drifting", "saturated")]
    unsure = [f.summary for f in ranked if f.status == "inconclusive" and _looks_shifted(f)]
    if unsure:
        lines += ["possible shifts, but too few videos to tell them from chance:", *(f"- {s}" for s in unsure)]
    a, b = report.baseline.similarity, report.recent.similarity
    if a is not None and b is not None:
        lines.append(f"similarity between videos: {a:.2f} in the baseline, {b:.2f} in the recent ones "
                     "(1 = same editing)")
    return lines + (candidate_lines(report.candidate, report.recent.n) if report.candidate else [])


def candidate_lines(c: Candidate, n_recent: int) -> list[str]:
    """The verdict on a candidate and what sets it apart from (or makes it blend into) the recent videos."""
    lines = [f"candidate {c.video}: {c.verdict}, novelty {c.novelty:.2f}, saturation {c.saturation:.2f}"]
    if c.verdict == "inconclusive":
        lines.append(f"- a verdict needs {MIN_PEERS} recent videos, or {SMALL_COHORT} for a look-alike "
                     f"(saturation {LOOKALIKE:.2f} or more)")
    elif c.saturation >= LOOKALIKE:
        lines.append(f"- a look-alike: saturation {LOOKALIKE:.2f} or more is always called saturated")
    if c.peer_novelty is not None:
        lines.append(f"- scored in the same way, the recent videos have novelty {c.peer_novelty.q1:.2f} to "
                     f"{c.peer_novelty.q3:.2f} (middle half)")
    lines.append("- closest: " + ", ".join(f"{near.video} ({near.similarity:.2f})" for near in c.nearest))
    if n_recent < SMALL_COHORT:
        return lines
    unusual = [f"{x.label} {format_value(x.value, x.unit)} (median {format_value(x.recent_median, x.unit)})"
               for x in c.numbers if x.unusual]
    rare = [f"{_use(k)} ({k.recent_videos:.0%})" for k in c.kinds if k.recent_videos <= 0.1]
    common = [f"{_use(k)} ({k.recent_videos:.0%})" for k in reversed(c.kinds)
              if k.recent_videos >= UNIVERSAL and k.name not in ("cut", *HABITS)]
    for text, items in (("unusual here", unusual), ("in few or no recent videos", rare),
                        ("already in most recent videos", common)):
        if items:
            lines.append(f"- {text}: {_some(items, 6)}")
    return lines


def _use(k: CandidateKind) -> str:
    return k.name if k.feature == "patterns" else f"{kind_label(k.name)} {k.feature}"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _some(names: Sequence[str], limit: int = 3) -> str:
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


# =========================================================================== similarity and candidate


def _pairwise(cohort: Sequence[NamedEdit]) -> np.ndarray:
    """Similarity of every pair of videos (NaN on the diagonal)."""
    signatures = [edit_signature(edit) for _, edit in cohort]
    out = np.full((len(cohort), len(cohort)), np.nan)
    for i, j in itertools.combinations(range(len(cohort)), 2):
        out[i, j] = out[j, i] = signature_similarity(signatures[i], signatures[j])
    return out


def _mean_pairwise(similar: np.ndarray) -> Optional[float]:
    return _round(np.nanmean(similar)) if len(similar) > 1 else None


def _nearest_mean(similarities: np.ndarray) -> float:
    return float(np.sort(similarities)[-NEIGHBOURS:].mean())


def _score_candidate(candidate: NamedEdit, recent: Sequence[NamedEdit], fb: Sequence[EditFeatures],
                     similar: np.ndarray) -> Candidate:
    name, edit = candidate
    if missing := _missing(edit):
        raise ValueError(f"the candidate {name} has no {missing}")
    n = len(recent)
    signature = edit_signature(edit)
    sims = np.array([signature_similarity(signature, edit_signature(e)) for _, e in recent])
    saturation = _nearest_mean(sims)
    # One pool: every recent video, like the candidate, finds its neighbours among all the others.
    pool = np.column_stack([similar, sims])
    peers = np.array([_nearest_mean(np.delete(row, i)) for i, row in enumerate(pool)]) if n > 1 else np.zeros(0)
    crowding = _percentile(saturation, peers) if peers.size else None
    verdict: Verdict = "inconclusive"
    if n >= SMALL_COHORT and saturation >= LOOKALIKE:
        verdict = "saturated"
    elif n >= MIN_PEERS and crowding is not None:
        above, tied = int(np.sum(peers > saturation + _EPS)), int(np.sum(np.abs(peers - saturation) <= _EPS))
        edge = EXTREME * (n + 1) + _EPS  # a copy of one recent video ties with it and shares its place
        verdict = "saturated" if above + max(tied, 1) <= edge else "novel" if n - above + 1 <= edge else "typical"

    own = edit_features(edit)
    numbers = []
    for metric in METRICS:
        value, known = own.metrics[metric.key], _known(metric, fb)
        if value is not None and known.size:
            q1, median, q3 = np.percentile(known, [25, 50, 75])
            numbers.append(CandidateNumber(
                key=metric.key, label=metric.label, unit=metric.unit, value=_round(value), recent_median=_round(median),
                percentile=_round(_percentile(value, known)),
                # Tukey's outlier rule, for a gap that is noticeable and a median that is not just a few videos.
                unusual=bool(known.size >= SMALL_COHORT and max(q1 - value, value - q3) > 1.5 * (q3 - q1) + _EPS
                             and not _small(_size(abs(value - median), known, np.array([value]), metric.unit),
                                            metric.unit)),
            ))
    kinds = [CandidateKind(feature=key, name=kind, recent_videos=_round(np.mean([kind in f.kinds(key) for f in fb])))
             for key in (*MIXES, "patterns") for kind in sorted(own.kinds(key))]
    return Candidate(
        video=name, verdict=verdict, saturation=_round(saturation), novelty=_round(1.0 - saturation),
        crowding=None if crowding is None else _round(crowding),
        peer_novelty=_quartiles(1.0 - peers) if peers.size else None,
        nearest=[Neighbour(video=recent[i][0], similarity=_round(sims[i]))
                 for i in np.argsort(-sims, kind="stable")[:NEIGHBOURS]],
        numbers=numbers, kinds=sorted(kinds, key=lambda k: k.recent_videos),
    )


def _percentile(value: float, others: np.ndarray) -> float:
    """Share of ``others`` below ``value``, counting ties as half."""
    return float(np.mean(others < value - _EPS) + 0.5 * np.mean(np.abs(others - value) <= _EPS))
