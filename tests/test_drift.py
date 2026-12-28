"""Tests for format drift and saturation (editast.drift and ``editast drift``) on synthetic cohorts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from editast import drift
from editast.ast import (
    Drop, Edit, MediaInfo, Music, Pan, Pattern, Section, Shot, Timeline, Transition, Zoom, assign_ids, shot_id,
)
from editast.cli import main
from editast.drift import DriftReport, compare_cohorts, edit_features
from editast.report.drift import drift_html, write_drift_report

EXAMPLES = Path(__file__).parent.parent / "examples" / "youtube-car-edits"


def make_edit(name: str, lengths: Sequence[float], kinds: Sequence[str] = ("cut",), *, drop: Optional[float] = None,
              effects: Sequence[type] = (Zoom,), rules: Sequence[str] = (), music: bool = True) -> Edit:
    """An edit with the given shot lengths; transition kinds and per-shot effects repeat over the shots."""
    bounds = np.concatenate([[0.0], np.cumsum(lengths)]).round(4).tolist()
    items: list = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        if i:
            items.append(Transition(kind=kinds[(i - 1) % len(kinds)], start=start, end=start,
                                    from_shot=shot_id(i - 1), to_shot=shot_id(i)))
        fx = [effects[i % len(effects)](start=start, end=end)] if effects else []
        items.append(Shot(index=i, start=start, end=end, effects=fx, on_beat=i % 4 != 0 if music else None))
    return assign_ids(Edit(
        media=MediaInfo(source=f"{name}.mp4", duration=bounds[-1]),
        music=Music(bpm=120.0, drops=[Drop(time=drop)] if drop is not None else []) if music else None,
        timeline=Timeline(sections=[Section(role="body", start=0.0, end=bounds[-1], items=items)]),
        patterns=[Pattern(rule=rule, support=1.0) for rule in rules],
    ))


def cohort(prefix: str, n: int, seed: int, opening: float = 4.0, shot: float = 1.0, spread: float = 0.35,
           kinds: Sequence[str] = ("cut",) * 9 + ("flash",), **kwargs) -> list[tuple[str, Edit]]:
    """``n`` varied edits: a held opening shot, then a cut about every ``shot`` seconds."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        lengths = [opening * np.exp(spread * rng.normal())] + list(shot * np.exp(spread * rng.normal(size=20)))
        out.append((f"{prefix}{i}", make_edit(f"{prefix}{i}", lengths, kinds, drop=0.5 * sum(lengths), **kwargs)))
    return out


def by_key(report: DriftReport) -> dict[str, drift.Feature]:
    return {f.key: f for f in report.features}


# --------------------------------------------------------------------------- features of one edit


def test_features_of_a_hand_built_edit():
    edit = make_edit("a", [4.0, 2.0, 1.0, 1.0, 1.0, 1.0], ("cut", "whip"), drop=6.05, effects=(Zoom, Pan),
                     rules=("hook_text",))
    edit.patterns.append(Pattern(rule="cut_every_n_beats", params={"n": 2.0}))
    f = edit_features(edit)
    assert f.metrics["opening_shot"] == 4.0 and f.metrics["median_shot"] == 1.0
    assert f.metrics["cut_rate"] == pytest.approx(30.0) and f.metrics["effect_rate"] == pytest.approx(36.0)
    assert f.metrics["cuts_on_beat"] == pytest.approx(4 / 5)
    # The cut at 6.0 s lands on the drop at 6.05 s, so it counts as after it: 1 cut before, 4 after.
    assert f.metrics["drop_position"] == pytest.approx(0.605)
    assert f.metrics["cut_rate_before_drop"] == pytest.approx(60 * 1 / 6.05)
    assert f.metrics["cut_rate_after_drop"] == pytest.approx(60 * 4 / 3.95)
    assert f.metrics["drop_acceleration"] == pytest.approx((4.5 / 3.95) / (1.5 / 6.05))
    assert f.mixes["transitions"] == pytest.approx({"cut": 0.6, "whip": 0.4})
    assert f.mixes["effects"] == pytest.approx({"zoom": 0.5, "pan": 0.5})
    assert f.patterns == {"hook_text", "cut_every_n_beats[n=2]"}


def test_drop_needs_video_on_both_sides_and_falls_back_to_the_drop_section():
    def position(edit: Edit) -> Optional[float]:
        return edit_features(edit).metrics["drop_position"]

    edit = make_edit("a", [2.0] * 5, drop=0.4)
    assert position(edit) is None  # nothing to compare in the 0.4 s before it
    edit.music.drops.append(Drop(time=5.0))
    assert position(edit) == 0.5
    edit.music = None
    assert position(edit) is None
    edit.timeline.sections[0].role = "drop"
    edit.timeline.sections[0].start = 4.0  # a drop found from the cutting alone
    assert position(edit) == 0.4


def test_an_edit_without_music_effects_or_cuts_has_unknown_numbers_not_zeros():
    f = edit_features(make_edit("a", [5.0], effects=(), music=False))
    assert f.metrics["opening_shot"] is None and f.metrics["cuts_on_beat"] is None
    assert f.metrics["drop_position"] is None and f.metrics["drop_acceleration"] is None
    assert f.metrics["cut_rate"] == 0.0 and f.metrics["effect_rate"] == 0.0
    assert f.mixes == {"transitions": {"none": 1.0}, "effects": {"none": 1.0}}
    assert f.kinds("effects") == set() and f.patterns == set()


# --------------------------------------------------------------------------- statistics


@pytest.mark.parametrize("n_a, n_b", [(4, 5), (6, 6)])
def test_number_test_matches_the_exact_ks_test(n_a, n_b):
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=n_a), rng.normal(0.8, size=n_b)
    expected = ks_2samp(a, b, method="exact")
    got = drift._test(drift._ks_distance(np.concatenate([a, b])), n_a, n_b)
    assert got.distance == pytest.approx(expected.statistic)
    assert got.p_value == pytest.approx(expected.pvalue)


def test_large_cohorts_use_a_fixed_sample_of_splits():
    splits = drift._splits(20, 30)
    assert splits.shape == (drift.MAX_SPLITS, 50) and (splits.sum(axis=1) == 20).all()
    assert splits[0].tolist() == [True] * 20 + [False] * 30
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=20), rng.normal(0.6, size=30)
    got = drift._test(drift._ks_distance(np.concatenate([a, b])), 20, 30)
    assert got.p_value == pytest.approx(ks_2samp(a, b, method="exact").pvalue, abs=0.02)


def test_ties_do_not_create_a_distance():
    values = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    assert drift._test(drift._ks_distance(values), 4, 4).distance == 0.0


def test_mix_distance_is_the_jensen_shannon_distance_and_needs_no_smoothing():
    rows = np.array([[0.9, 0.1, 0.0], [0.7, 0.3, 0.0], [0.8, 0.2, 0.0],
                     [0.2, 0.0, 0.8], [0.4, 0.0, 0.6], [0.3, 0.0, 0.7]])
    got = drift._test(drift._mix_distance(rows), 3, 3)
    assert got.distance == pytest.approx(jensenshannon([0.8, 0.2, 0.0], [0.3, 0.0, 0.7], base=2))
    assert 0.0 < got.distance < 1.0 and got.p_value == pytest.approx(2 / 20)  # the real split and its mirror image


def test_equally_varied_but_faster_is_rarely_called_converged():
    """Relative to its median the spread is the same, so this may only happen by chance (5% per number)."""
    rng = np.random.default_rng(5)
    pairs = [(np.exp(0.35 * rng.normal(size=6)), 0.35 * np.exp(0.35 * rng.normal(size=6))) for _ in range(300)]
    assert np.mean([drift._converged(a, b) for a, b in pairs]) < 0.09  # 19% when the spread is taken in seconds
    a = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    assert drift._converged(a, 2.0 + 0.01 * a) and not drift._converged(a, np.zeros(8))  # gone is not converged


# --------------------------------------------------------------------------- cohorts


def test_identical_cohorts_do_not_drift():
    videos = cohort("v", 8, seed=0, rules=("hook_text",))
    report = compare_cohorts(videos, videos)
    assert report.overall.drift == 0.0 and report.overall.status == "stable"
    assert {f.status for f in report.features} == {"stable"}
    assert all(f.distance == 0.0 and f.p_value == 1.0 for f in report.features)
    assert any("8 videos in both cohorts" in w for w in report.warnings)


def test_two_samples_of_the_same_style_are_not_flagged():
    report = compare_cohorts(cohort("a", 12, seed=1), cohort("b", 12, seed=2))
    assert report.overall.status == "stable" and report.overall.drift < 0.15
    assert not report.overall.drifting and not report.overall.saturated and not report.warnings


def test_faster_cutting_and_new_transitions_are_drift():
    faster = {"opening": 2.0, "shot": 0.5}
    new = cohort("whip", 7, seed=2, kinds=("cut", "whip"), **faster) + cohort("plain", 3, seed=3, **faster)
    report = compare_cohorts(cohort("old", 10, seed=1), new)
    f = by_key(report)
    assert report.overall.status == "drifting" and report.overall.drift > 0.4
    for key in ("median_shot", "cut_rate", "cut_rate_after_drop", "transitions"):
        assert f[key].status == "drifting", key
        assert f[key].drift > 0.3 and f[key].q_value <= drift.FALSE_DISCOVERY_RATE
    assert f["median_shot"].relative_change == pytest.approx(-0.5, abs=0.12)
    assert "median shot got shorter: " in f["median_shot"].summary and "cut rate rose: " in f["cut_rate"].summary
    # Everything twice as fast is a shift, not a convergence.
    assert report.overall.saturated == []
    # Neither the drop position nor the effects changed.
    assert f["drop_position"].status == f["effects"].status == f["patterns"].status == "stable"

    whip = next(s for s in f["transitions"].shares if s.name == "whip")
    assert (whip.baseline, whip.baseline_videos) == (0.0, 0.0)
    assert whip.recent == pytest.approx(0.35) and whip.change == whip.recent and whip.recent_videos == 0.7
    assert "whip +35 pts (0% -> 35%)" in f["transitions"].summary
    assert {x.status for x in report.shifts()[:4]} == {"drifting"}  # supported shifts come first
    assert drift.summary_lines(report)[0].startswith("overall: drifting, drift 0.")


def test_a_habit_everyone_adopts_is_saturated():
    old = cohort("old", 10, seed=1, opening=4.0, spread=0.8)
    new = cohort("new", 10, seed=2, opening=2.0, spread=0.03, rules=("hook_text",))
    for _, edit in old[:3]:
        edit.patterns = [Pattern(rule="hook_text")]
    report = compare_cohorts(old, new)
    f = by_key(report)
    assert f["patterns"].status == "saturated" and f["patterns"].saturated_kinds == ["hook_text"]
    assert f["patterns"].summary == \
        "100% of the recent videos open with on-screen hook text in the first second (30% before)"
    assert f["opening_shot"].status == "saturated"  # from anywhere between 1 and 15 s to 2 s sharp
    assert "half of the recent videos are at " in f["opening_shot"].summary
    assert {"patterns", "opening_shot"} <= set(report.overall.saturated) and report.overall.status == "drifting"
    assert report.recent.similarity > report.baseline.similarity


def test_a_kind_that_was_always_everywhere_is_not_saturating():
    report = compare_cohorts(cohort("old", 8, seed=1, kinds=("whip",)), cohort("new", 8, seed=2, kinds=("whip",)))
    f = by_key(report)["transitions"]
    assert f.status == "stable" and f.saturated_kinds == [] and f.summary == "transition mix: no change"


def test_a_change_too_small_to_notice_is_not_drift():
    """Six videos of 0.4333 s shots against six of 0.4334 s: fully separated, and only rounding."""
    report = compare_cohorts([(f"a{i}", make_edit(f"a{i}", [0.4333] * 30)) for i in range(6)],
                             [(f"b{i}", make_edit(f"b{i}", [0.4334] * 30)) for i in range(6)])
    f = by_key(report)["median_shot"]
    assert f.distance == 1.0 and f.q_value <= drift.FALSE_DISCOVERY_RATE and f.size < 0.001
    assert (f.status, f.drift) == ("stable", 0.0)
    assert report.overall.status == "stable" and report.overall.drift == 0.0


def test_a_large_change_is_not_called_stable():
    """The hook of 8 videos halved, but these 8 vary so much that chance could do that (p = 0.28)."""
    report = compare_cohorts(cohort("a", 8, seed=29), cohort("b", 8, seed=30, opening=2.6))
    f = by_key(report)["opening_shot"]
    assert f.relative_change < -0.45 < -drift.LARGE_CHANGE[0] and f.drift < drift.MATERIAL
    text = "\n".join(drift.summary_lines(report))
    assert f.status == "inconclusive" and "possible shifts" in text
    assert "(1 = same editing)" in text and "converg" not in text + drift_html(report)  # nobody tested that


def test_a_habit_that_most_videos_lost_is_not_called_stable():
    """Zooms on the drop in 3 of 5 real edits and then in none: among so many patterns, chance does that."""
    files = [(path.name, Edit.load(path)) for path in EXAMPLES.glob("*.edit.json")]
    files.sort(key=lambda file: file[0])  # paths sort differently on Windows
    f = by_key(compare_cohorts(files[:5], files[5:]))["patterns"]
    assert (f.shares[0].name, f.shares[0].change) == ("effect_on_drop:zoom", -0.6)
    assert f.drift < drift.MATERIAL and f.status == "inconclusive"
    f.shares = [s for s in f.shares if abs(s.change) < 0.5]
    assert f.shares and not drift._looks_shifted(f)


def test_a_change_of_the_spread_is_described():
    recent = [video for opening, n in ((0.5, 12), (2.0, 1), (8.0, 12))
              for video in cohort(f"b{opening}_", n, seed=n, opening=opening, spread=0.05 if n > 1 else 0.0)]
    report = compare_cohorts(cohort("a", 24, seed=3, opening=2.0, spread=0.05), recent)
    f = by_key(report)["opening_shot"]
    assert f.status == "drifting" and abs(f.relative_change) < 0.05 and f.size > 1.0
    assert "; half of the recent videos are at 0.50 s to 8.00 s (1.98 s to 2.10 s before)" in f.summary


def test_a_change_of_the_spread_around_zero_is_described():
    """Most videos do not cut before the drop; the others went from one cut in 5 s to four."""
    def videos(prefix, still, before):
        lengths = [([5.0] if i < still else before) + [0.5] * (9 + i) for i in range(12)]
        return [(f"{prefix}{i}", make_edit(f"{prefix}{i}", v, drop=5.0)) for i, v in enumerate(lengths)]

    f = by_key(compare_cohorts(videos("a", 8, [2.5, 2.5]), videos("b", 7, [1.0] * 5)))["cut_rate_before_drop"]
    assert (f.status, f.relative_change) == ("inconclusive", None)
    assert f.summary == ("cut rate before drop: same median (0/min); half of the recent videos are at 0/min to 48/min "
                         "(0/min to 12/min before)")


def test_a_habit_that_is_gone_is_drift_and_not_a_lack_of_videos():
    old, new = cohort("old", 10, seed=1), cohort("new", 10, seed=2)
    for _, edit in new:
        edit.music.drops = []
    report = compare_cohorts(old, new)
    f = by_key(report)
    assert f["patterns"].status == "drifting" and report.overall.status == "drifting"
    assert f["patterns"].summary == "0% of the recent videos have a drop (100% before)"
    assert f["drop_position"].status == "inconclusive"
    assert report.warnings == ["not compared, because only one side has them (10 of 10 baseline and 0 of 10 recent "
                               "videos): drop position, cut rate before drop, cut rate after drop, "
                               "speed-up at the drop"]
    assert "0% of the recent videos have a drop (100% before)" in drift_html(report)


def test_a_technique_used_once_per_video_is_seen():
    """One flash in 40 cuts, in 3 of 12 videos and then in all of them: 2% of the cuts, 75% of the videos."""
    def videos(prefix, flashing):
        return [(f"{prefix}{i}", make_edit(f"{prefix}{i}", [1.0 + 0.01 * i] * 41,
                                           (("flash",) if i < flashing else ("cut",)) + ("cut",) * 39))
                for i in range(12)]

    report = compare_cohorts(videos("a", 3), videos("b", 12))
    f = by_key(report)["transitions"]
    assert (f.status, f.basis, f.saturated_kinds) == ("saturated", "videos", ["flash"]) and f.distance == 0.75
    assert f.summary == "flash transitions in 25% -> 100% of the videos"
    assert drift.moved(f) == ("videos with flash transitions", "25%", "100%") and drift.format_change(f) == "+75 pts"
    assert "transition mix, share of videos" in drift_html(report)
    names = [s.name for s in f.shares]
    rows = np.array([[edit_features(e).mixes["transitions"].get(k, 0.0) for k in names]
                     for _, e in (*videos("a", 3), *videos("b", 12))])
    once = drift._test(drift._usage_distance((rows > 0).astype(float)), 12, 12).p_value
    assert f.p_value == pytest.approx(2 * once, abs=1e-4)  # it was looked at in two ways


# --------------------------------------------------------------------------- small, empty and patchy input


def test_small_cohorts_are_reported_but_never_judged():
    report = compare_cohorts(cohort("old", 3, seed=1), cohort("new", 4, seed=2, shot=0.2, kinds=("whip",)))
    assert report.overall.status == "inconclusive" and {f.status for f in report.features} == {"inconclusive"}
    assert by_key(report)["median_shot"].drift == 1.0  # complete separation, yet only 7 videos
    assert "only 3 baseline and 4 recent video(s)" in report.warnings[0]
    assert "too few videos to tell them from chance" in "\n".join(drift.summary_lines(report))


def test_single_videos_have_numbers_but_no_test():
    report = compare_cohorts(cohort("old", 1, seed=1), cohort("new", 1, seed=2))
    assert report.overall.drift is None and report.overall.status == "inconclusive"
    f = by_key(report)["median_shot"]
    assert f.drift is None and f.p_value is None and f.baseline.median > 0 and f.change is not None
    assert report.baseline.similarity is None and report.shifts() == []
    DriftReport.model_validate_json(report.model_dump_json())


def test_empty_cohorts_are_an_error():
    videos = cohort("v", 5, seed=0)
    with pytest.raises(ValueError, match="no baseline edits"):
        compare_cohorts([], videos)
    with pytest.raises(ValueError, match="no recent edits"):
        compare_cohorts(videos, [("blank", Edit())])


def test_missing_optional_fields_lower_the_count_of_a_feature():
    bare = [(f"b{i}", make_edit(f"b{i}", [1.0 + 0.1 * i, 2.0, 1.5], effects=(), music=False)) for i in range(4)]
    report = compare_cohorts(cohort("old", 8, seed=1), [*cohort("new", 3, seed=2), *bare])
    f = by_key(report)
    assert (f["drop_position"].n_baseline, f["drop_position"].n_recent) == (8, 3)
    assert f["drop_position"].status == "inconclusive"
    assert "drop position: only 8 of 8 baseline and 3 of 7 recent videos have it" in report.warnings
    assert (f["median_shot"].n_baseline, f["median_shot"].n_recent) == (8, 7)
    assert next(s for s in f["effects"].shares if s.name == "none").recent == pytest.approx(4 / 7, abs=1e-3)


def test_a_feature_no_video_has_is_left_open():
    report = compare_cohorts(cohort("old", 6, seed=1, music=False), cohort("new", 6, seed=2, music=False))
    f = by_key(report)["cuts_on_beat"]
    assert (f.n_baseline, f.n_recent, f.status, f.drift) == (0, 0, "inconclusive", None)
    assert f.baseline is None and f.summary == "cuts on the beat: unknown in the baseline videos"
    assert report.overall.status == "stable" and report.warnings == []


def test_repeats_count_once_and_empty_edits_are_skipped():
    videos = cohort("v", 6, seed=0)
    report = compare_cohorts([*videos, ("copy", videos[0][1]), ("blank", Edit())], cohort("w", 6, seed=5))
    assert report.baseline.n == 6 and "copy" not in report.baseline.videos
    assert "baseline: skipped blank, which has no shots" in report.warnings
    assert "baseline: 1 file repeated a video that was already counted" in report.warnings


def test_zero_length_videos_are_skipped():
    videos = cohort("v", 6, seed=0)
    flat = [(f"z{i}", make_edit(f"z{i}", [0.0, 0.0])) for i in range(2)]
    report = compare_cohorts([*videos, *flat], cohort("w", 6, seed=5))
    assert report.baseline.n == 6 and "baseline: skipped z0, which has no length" in report.warnings
    with pytest.raises(ValueError, match="no recent edits to compare; recent: skipped z0, which has no length"):
        compare_cohorts(videos, flat)


def test_numbers_that_are_not_finite_are_unknown():
    videos = cohort("new", 6, seed=2)
    videos[0][1].shots()[1].start = float("nan")
    videos[1][1].patterns = [Pattern(rule="cut_every_n_beats", params={"n": n}) for n in (None, "2", float("nan"))]
    report = compare_cohorts(cohort("old", 6, seed=1), videos)
    f = by_key(report)["opening_shot"]
    assert (f.n_recent, f.recent_values[0]) == (5, None) and "nan" not in report.model_dump_json().lower()
    assert "cut_every_n_beats" in [s.name for s in by_key(report)["patterns"].shares]
    json.dumps(report.model_dump(mode="json"), allow_nan=False)


def test_one_file_in_two_folders_is_one_video():
    videos = cohort("clip", 6, seed=1)
    twin = videos[2][1].model_copy(deep=True)
    for _, edit in videos:
        edit.media.source = "december/" + edit.media.source
    twin.media.source = "C:\\drafts\\clip2.mp4"
    report = compare_cohorts([("copy", twin), *cohort("b", 6, seed=2)], videos, ("mine", twin))
    assert report.recent.n == 5 and "clip2" not in [near.video for near in report.candidate.nearest]
    assert any("1 video in both cohorts" in w for w in compare_cohorts([("copy", twin)], videos).warnings)


def test_cohorts_analysed_differently_are_flagged():
    old, new = cohort("old", 5, seed=1), cohort("new", 5, seed=2)
    for edits, version, text, side in ((old, "0.1.0", "ok (ocr: rapidocr)", 320), (new, "0.2.0", "disabled", 480)):
        for _, edit in edits:
            edit.provenance = {"version": version, "analyzers": {"text": text, "audio": "ok"},
                               "config": {"analysis_long_side": side, "target_fps": None}}
    (warning,) = compare_cohorts(old, new).warnings
    assert "version 0.1.0 vs 0.2.0" in warning and "analysis_long_side 320 vs 480" in warning
    assert "text analysis ran on 100% vs 0% of the videos" in warning
    assert "audio" not in warning and "target_fps" not in warning
    for edits, seconds in ((old, 10.0), (new, 300.0)):  # the first 10 s of a video against whole ones
        for _, edit in edits:
            edit.provenance = {"config": {"max_duration": seconds}}
    (warning,) = compare_cohorts(old, new).warnings
    assert "analysed differently (max_duration 10.0 vs 300.0)" in warning


# --------------------------------------------------------------------------- candidate


def test_candidate_that_copies_the_format_is_saturated():
    recent = cohort("r", 8, seed=1)
    lengths = [s.duration for s in recent[0][1].shots()]
    twin = make_edit("twin", lengths, ("cut",) * 9 + ("flash",), drop=0.5 * sum(lengths))
    c = compare_cohorts(cohort("b", 8, seed=2), recent, ("twin", twin)).candidate
    assert c.verdict == "saturated" and c.saturation > drift.LOOKALIKE
    assert c.novelty == pytest.approx(1.0 - c.saturation) and c.novelty < 0.1
    assert c.nearest[0].video == "r0" and c.nearest[0].similarity == pytest.approx(1.0)
    assert len(c.nearest) == drift.NEIGHBOURS
    assert c.nearest == sorted(c.nearest, key=lambda near: -near.similarity)


def test_candidate_with_another_grammar_is_novel():
    odd = make_edit("odd", [0.3] * 40, ("spin",), drop=2.0, effects=(Pan,), rules=("speed_ramp_on_beat",))
    report = compare_cohorts(cohort("b", 8, seed=2), cohort("r", 9, seed=1), ("odd", odd))
    c = report.candidate
    assert c.verdict == "novel" and c.novelty > 0.5 and c.crowding == 0.0
    assert c.novelty > c.peer_novelty.q3
    opening = next(x for x in c.numbers if x.key == "opening_shot")
    assert opening.value == 0.3 and opening.percentile == 0.0 and opening.recent_median > 1.0
    assert next(x for x in c.numbers if x.key == "median_shot").unusual
    assert ("transitions", "spin", 0.0) in [(k.feature, k.name, k.recent_videos) for k in c.kinds]
    text = "\n".join(drift.summary_lines(report))
    assert "candidate odd: novel" in text and "- unusual here: hook (opening shot) 0.30 s (median " in text
    assert "- in few or no recent videos: spin transitions (0%), pan effects (0%), speed_ramp_on_beat (0%)" in text


def test_candidate_is_not_compared_with_itself():
    recent = cohort("r", 6, seed=1)
    report = compare_cohorts(cohort("b", 6, seed=2), recent, recent[2])
    assert report.recent.n == 5 and "r2" not in [near.video for near in report.candidate.nearest]
    assert "the candidate r2 is one of the recent videos, so it was left out of them" in report.warnings


def test_candidate_against_a_few_videos_gets_no_verdict():
    odd = make_edit("odd", [0.3] * 40, ("spin",), effects=(Pan,))
    for n in (1, 4):
        c = compare_cohorts(cohort("b", 5, seed=2), cohort("r", n, seed=1), ("odd", odd)).candidate
        assert c.verdict == "inconclusive" and c.novelty > 0.4 and len(c.nearest) == min(n, drift.NEIGHBOURS)
    with pytest.raises(ValueError, match="candidate blank has no shots"):
        compare_cohorts(cohort("b", 5, seed=2), cohort("r", 5, seed=1), ("blank", Edit()))


def test_candidate_and_recent_videos_are_ranked_in_one_pool():
    """Any of 10 like videos is at one end of the pool 1 time in 10, so an ordinary one is rarely called special."""
    files = [(path.name, Edit.load(path)) for path in sorted(EXAMPLES.glob("*.edit.json"))]
    verdicts = [compare_cohorts(files[:1], files[:i] + files[i + 1:], files[i]).candidate.verdict for i in range(10)]
    assert sorted(verdicts) == ["novel"] + ["saturated"] + ["typical"] * 8
    report = compare_cohorts(files[:1], files[1:9], files[9])  # 8 recent videos cannot be ranked
    assert report.candidate.verdict == "inconclusive" and report.candidate.saturation < drift.LOOKALIKE
    text = "\n".join(drift.summary_lines(report))
    assert "a verdict needs 9 recent videos, or 5 for a look-alike (saturation 0.80 or more)" in text


def test_a_renamed_copy_of_one_recent_video_is_saturated():
    files = [(path.name, Edit.load(path)) for path in sorted(EXAMPLES.glob("*.edit.json"))]
    copy = files[0][1].model_copy(deep=True)
    copy.media.source = "my_copy.mp4"
    c = compare_cohorts(files[:1], files, ("copy", copy)).candidate
    assert c.nearest[0].similarity == 1.0 and c.saturation < drift.LOOKALIKE  # the other two are far away
    assert c.verdict == "saturated"  # it ties with its original at the top of the pool


def test_a_pool_where_all_score_the_same_has_no_extreme(monkeypatch):
    monkeypatch.setattr(drift, "signature_similarity", lambda a, b: 0.5)
    videos = cohort("v", 10, seed=1)
    assert compare_cohorts(videos, videos, cohort("mine", 1, seed=2)[0]).candidate.verdict == "typical"


def test_a_look_alike_needs_five_recent_videos():
    twin = cohort("mine", 1, seed=9)[0]
    for n, verdict in ((1, "inconclusive"), (4, "inconclusive"), (5, "saturated")):
        report = compare_cohorts(cohort("b", 5, seed=2), cohort("r", n, seed=1), twin)
        assert report.candidate.verdict == verdict and report.candidate.saturation > drift.LOOKALIKE
    assert "saturation 0.80 or more is always called saturated" in "\n".join(drift.summary_lines(report))


def test_unusual_needs_enough_videos_and_a_noticeable_gap():
    recent = cohort("r", 8, seed=1)
    for _, edit in recent[1:]:
        edit.music.drops = []
    for _, edit in recent:  # all of them cut on every beat
        for shot in edit.shots():
            shot.on_beat = True
    mine = cohort("mine", 1, seed=9)[0]
    for i, shot in enumerate(mine[1].shots()):
        shot.on_beat = i != 3
    report = compare_cohorts(cohort("b", 8, seed=2), recent, mine)
    numbers = {x.key: x for x in report.candidate.numbers}
    before_drop = numbers["cut_rate_before_drop"]  # known for one recent video
    assert before_drop.value != before_drop.recent_median and not before_drop.unusual
    assert numbers["cuts_on_beat"].unusual  # 95% where all others have 100%: 5 points
    mine[1].shots()[3].on_beat = True
    for shot in recent[0][1].shots()[1:2]:
        shot.on_beat = False
    assert not {x.key: x for x in compare_cohorts(cohort("b", 8, seed=2), recent, mine).candidate.numbers}[
        "cuts_on_beat"].unusual


# --------------------------------------------------------------------------- HTML


def test_html_report_draws_every_video_and_loads_nothing(tmp_path):
    old, new = cohort("old", 6, seed=1), cohort("new", 9, seed=2, opening=2.0, shot=0.5, kinds=("cut", "whip"))
    odd = make_edit("odd", [0.3] * 40, ("spin",), effects=(Pan,))
    report = compare_cohorts([("<b>&one", old[0][1]), *old[1:]], new, ("odd", odd))
    page = write_drift_report(report, tmp_path / "sub" / "drift.report.html").read_text(encoding="utf-8")
    assert "<b>&one" not in page and "&lt;b&gt;&amp;one" in page
    assert not any(x in page.replace("http://www.w3.org/2000/svg", "") for x in ("http", "<link", "@import"))
    known = sum(f.n_baseline + f.n_recent for f in report.features if f.kind == "number")
    kinds = sum(len(f.shares) for f in report.features)
    assert page.count('<circle class="dot') == known + 2 * kinds
    assert page.count('class="mine"') == 1 + len(report.candidate.numbers)  # one of them in the legend
    assert page.count('class="chip saturated"') == len(report.overall.saturated) > 0
    assert "Candidate odd: novel" in page and "Read this first" not in page


def test_html_report_of_tiny_cohorts_says_so():
    page = drift_html(compare_cohorts(cohort("old", 1, seed=1, music=False), cohort("new", 1, seed=2, music=False)))
    assert "Read this first" in page and "too few to tell a trend from chance" in page
    assert "No video has it." in page and "Nothing moved by more than chance explains" in page


# --------------------------------------------------------------------------- CLI


def save(folder: Path, videos: Sequence[tuple[str, Edit]]) -> Path:
    for name, edit in videos:
        edit.save(folder / f"{name}.edit.json")
    return folder


def unwrapped(text: str) -> str:
    """Console output with the paths that were too long for one line put back together."""
    return text.replace("\n", "")


def test_cli_drift_writes_a_report(tmp_path, capsys):
    old = save(tmp_path / "old", cohort("old", 8, seed=1))
    save(tmp_path / "new", cohort("new", 9, seed=2, opening=2.0, shot=0.5, kinds=("cut", "cut", "whip")))
    (tmp_path / "new" / "broken.edit.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "new" / "notes.txt").write_text("not an edit", encoding="utf-8")
    candidate = make_edit("mine", [0.3] * 40, ("spin",), effects=(Pan,)).save(tmp_path / "mine.edit.json")
    out = tmp_path / "out"
    assert main(["drift", "--baseline", str(old), "--recent", str(tmp_path / "new" / "*"),
                 "--candidate", str(candidate), "-o", str(out)]) == 0
    captured = capsys.readouterr()
    assert "format drift: 8 baseline vs 9 recent video(s)" in captured.out
    assert "transitions: whip" in captured.out and "+30 pts" in captured.out and "overall: drifting" in captured.out
    assert "candidate mine: novel" in captured.out and "drift.json" in unwrapped(captured.out)
    assert "skipped" in captured.err and "broken.edit.json" in unwrapped(captured.err)

    text = (out / "drift.json").read_text(encoding="utf-8")
    report = DriftReport.model_validate_json(text)
    assert report.recent.n == 9 and report.candidate.video == "mine" and "whip" in text
    assert "broken.edit.json" in report.warnings[0]
    assert json.loads(text)["overall"]["status"] == "drifting"
    assert "candidate mine" in (out / "drift.report.html").read_text(encoding="utf-8")


def test_cli_drift_reads_editscript_and_names_equal_files_apart(tmp_path, capsys, monkeypatch):
    from editast.lang.printer import to_dsl

    monkeypatch.chdir(tmp_path)
    for i, (_, edit) in enumerate(cohort("v", 2, seed=3)):
        path = tmp_path / f"day{i}" / "clip.edit"
        path.parent.mkdir()
        path.write_text(to_dsl(edit), encoding="utf-8")
    save(tmp_path / "new", cohort("new", 1, seed=4))
    assert main(["drift", "--baseline", "day0/clip.edit", "day1/clip.edit", "--recent", "new"]) == 0
    report = DriftReport.model_validate_json((tmp_path / "out" / "drift" / "drift.json").read_text(encoding="utf-8"))
    assert report.baseline.videos == ["day0/clip", "day1/clip"]
    assert "only 2 baseline and 1 recent video(s)" in capsys.readouterr().err.replace("\n", " ")


def test_cli_drift_warns_before_the_numbers(tmp_path, monkeypatch):
    from rich.console import Console

    lines = []
    monkeypatch.setattr(Console, "print", lambda self, *args, **kwargs: lines.append(str(args[0])))
    main(["drift", "--baseline", str(save(tmp_path / "a", cohort("a", 3, seed=1))),
          "--recent", str(save(tmp_path / "b", cohort("b", 3, seed=2))), "-o", str(tmp_path / "out")])
    assert "read every number below as an anecdote" in lines[0] and "Table" in lines[1]


def test_cli_drift_takes_an_existing_folder_literally(tmp_path, capsys):
    folder = save(tmp_path / "[2026] sept", cohort("v", 5, seed=0))
    assert main(["drift", "--baseline", str(folder / "*.edit.json"), "--recent", str(folder / "v[0-3].edit.*"),
                 "-o", str(tmp_path / "out")]) == 0
    assert "format drift: 5 baseline vs 4 recent video(s)" in capsys.readouterr().out


def test_cli_drift_says_why_a_set_is_empty(tmp_path, capsys):
    old, new = save(tmp_path / "old", cohort("v", 5, seed=0)), save(tmp_path / "new", cohort("solo", 1, seed=1))
    assert main(["drift", "--baseline", str(old), "--recent", str(new),
                 "--candidate", str(new / "solo0.edit.json"), "-o", str(tmp_path / "out")]) == 1
    error = " ".join(capsys.readouterr().err.split())
    assert "no recent edits to compare" in error and "candidate solo0 is one of the recent videos" in error


def test_cli_drift_errors(tmp_path, capsys):
    good = str(save(tmp_path / "good", cohort("v", 1, seed=0)))
    (tmp_path / "empty").mkdir()
    for args, message in (
        (["--baseline", str(tmp_path / "empty"), "--recent", good], "no baseline edits"),
        (["--baseline", good, "--recent", str(tmp_path / "*.edit.json")], "no edit file matches"),
        (["--baseline", good, "--recent", str(tmp_path / "missing")], "no such file or folder"),
        (["--baseline", good, "--recent", good, "--candidate", str(tmp_path / "missing.json")], "no such file"),
    ):
        assert main(["drift", *args, "-o", str(tmp_path / "out")]) == 1
        assert message in capsys.readouterr().err.replace("\n", " ")
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit) as exc:
        main(["drift", "--recent", good])
    assert exc.value.code == 2


def test_cli_drift_on_the_real_car_edits(tmp_path, capsys):
    """Two halves of one set of viral edits: real ASTs, and nothing that should be called drift."""
    files = sorted(str(p) for p in EXAMPLES.glob("*.edit.json"))
    assert main(["drift", "--baseline", *files[::2], "--recent", *files[1::2], "-o", str(tmp_path)]) == 0
    report = DriftReport.model_validate_json((tmp_path / "drift.json").read_text(encoding="utf-8"))
    assert (report.baseline.n, report.recent.n) == (5, 5)
    assert not report.overall.drifting and not report.overall.saturated and report.overall.drift < 0.2
    assert all(f.n_baseline == f.n_recent == 5 for f in report.features)
    assert "drift" in capsys.readouterr().out
