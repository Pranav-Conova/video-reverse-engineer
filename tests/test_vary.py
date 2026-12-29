"""Tests for the A/B test variants of an edit (editast.vary)."""

import os
from pathlib import Path

import numpy as np
import pytest

from editast.ast import (
    AudioSection,
    Curve,
    Drop,
    Edit,
    Flash,
    Keyframe,
    MediaInfo,
    Music,
    Pan,
    Section,
    Shot,
    Speed,
    TextOverlay,
    Timeline,
    Transition,
    Word,
    Zoom,
    assign_ids,
    shot_id,
)
from editast import cli
from editast.build import rebeat
from editast.cli import main
from editast.fit import Song, fit_edit
from editast.lang.parser import parse_dsl
from editast.lang.printer import to_dsl
from editast.media import VideoWriter
from editast.render.compiler import render_frames, retime_edit
from editast.render.sources import VideoClipSource, base_footage
from editast.vary import VARIANTS, make_variants, original

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").rglob("*.edit.json"))
BOUNDS = [0.0, 4.1, 5.1, 6.6, 8.1, 8.6, 9.1, 10.1]  # 120 BPM, first beat at 0.1 s: every cut on a beat
GROUPS = "ABCDBEF"


def words(*spans: tuple[str, float, float]) -> list[Word]:
    return [Word(text=t, start=a, end=b) for t, a, b in spans]


def sample(music: bool = True, plain: bool = False) -> Edit:
    """Opening shot, a build of three shots and a drop; ``plain`` leaves out transitions, effects and text."""
    shots = [Shot(index=i, start=a, end=b, frame_start=round(a * 30), frame_end=round(b * 30), source_group=g)
             for i, (a, b, g) in enumerate(zip(BOUNDS[:-1], BOUNDS[1:], GROUPS))]
    styles = {1: ("whip", 0.1), 3: ("dissolve", 0.2), 4: ("flash", 0.1), 6: ("zoom", 0.1)}  # kind, half length
    cuts = {}
    for i, s in enumerate(shots[1:], 1):
        kind, half = ("cut", 0.0) if plain else styles.get(i, ("cut", 0.0))
        cuts[i] = Transition(kind=kind, start=s.start - half, end=s.start + half,
                             from_shot=shot_id(i - 1), to_shot=shot_id(i))
    sections = [Section(role=role, start=BOUNDS[i], end=BOUNDS[j],
                        cuts_per_second=round((j - max(i, 1)) / (BOUNDS[j] - BOUNDS[i]), 4),
                        mean_shot_duration=round((BOUNDS[j] - BOUNDS[i]) / (j - i), 4),
                        items=[x for s in shots[i:j] for x in ([cuts[s.index]] if s.index else []) + [s]])
                for role, i, j in (("hook", 0, 1), ("build", 1, 4), ("drop", 4, 7))]
    overlays = []
    if not plain:
        shots[0].effects = [
            Zoom(start=0.0, end=4.1, scale_to=1.3, keyframes=[Keyframe(t=t, v=1 + t / 10) for t in (0.0, 2.0, 4.1)]),
            Flash(start=4.0, end=4.1)]
        shots[2].effects = [Speed(start=5.1, end=6.6, kind="slowmo", rate_from=0.5, rate_to=0.5)]
        shots[4].effects = [Zoom(start=8.1, end=8.3, scale_to=1.2)]
        shots[5].effects = [Pan(start=8.6, end=9.1, dx=0.1, params={"source": "camera"})]
        sections[0].items.insert(0, Transition(kind="fade_black", start=0.0, end=0.5, to_shot="s1"))
        sections[-1].items.append(Transition(kind="fade_black", start=9.8, end=10.1, from_shot="s7"))
        overlays = [
            TextOverlay(start=0.2, end=1.2, text="WAIT FOR IT", animation="word_by_word", role="hook",
                        words=words(("WAIT", 0.2, 0.5), ("FOR", 0.5, 0.8), ("IT", 0.8, 1.2))),
            TextOverlay(start=3.6, end=5.0, text="ONE TWO", words=words(("ONE", 3.6, 4.3), ("TWO", 4.3, 5.0))),
            TextOverlay(start=5.3, end=6.0, text="GONE"),
            TextOverlay(start=8.2, end=9.0, text="DROP", words=words(("DROP", 8.2, 9.0)))]
    beats = [round(0.1 + 0.5 * k, 4) for k in range(21)]
    song = Music(bpm=120.0, beat_offset=0.1, beats=beats, downbeats=beats[::4], onsets=[4.1, 8.1],
                 drops=[Drop(time=8.1)], energy=Curve(t0=0.0, dt=0.1, values=[0.2] * 81 + [0.9] * 21),
                 sections=[AudioSection(start=0.0, end=8.1, label="build", energy=0.2),
                           AudioSection(start=8.1, end=10.1, label="drop", energy=0.9)])
    edit = Edit(media=MediaInfo(source="clip.mp4", duration=10.1, width=64, height=64, n_frames=303),
                music=song if music else None, timeline=Timeline(sections=sections), overlays=overlays,
                provenance={"tool": "test"})
    return rebeat(assign_ids(edit))


def variant(name: str, edit: Edit | None = None) -> Edit:
    made, = make_variants(edit or sample(), [name])
    assert made.edit is not None, made.skipped
    return made.edit


def skipped(name: str, edit: Edit) -> str:
    made, = make_variants(edit, [name])
    assert made.edit is None and not made.change
    return made.skipped


def since(node, t0: float) -> dict:
    """A node as data with its times counted from ``t0`` and without ids and numbering."""
    def walk(x):
        if isinstance(x, dict):
            return {k: round(v - t0, 3) if k in ("start", "end", "t") else walk(v) for k, v in x.items()
                    if k not in ("id", "index", "frame_start", "frame_end", "from_shot", "to_shot")}
        return [walk(v) for v in x] if isinstance(x, (list, tuple)) else x
    return walk(node.model_dump())


def after(edit: Edit, first: int) -> dict:
    """Everything from shot number ``first`` on, relative to where that shot starts."""
    t0 = edit.shots()[first].start
    ids = {s.id for s in edit.shots()[first:]}
    return {
        "shots": [since(s, t0) for s in edit.shots()[first:]],
        "frames": [s.frame_end - s.frame_start for s in edit.shots()[first:]],
        "transitions": [since(t, t0) for t in edit.transitions() if (t.to_shot or t.from_shot) in ids],
        "texts": [since(o, t0) for o in edit.overlays if o.start >= t0],
        "sections": [since(s, t0) for s in edit.timeline.sections if s.start >= t0 - 1e-6 and s.role == "drop"],
        "beats": [round(b - t0, 3) for b in edit.music.beats if b > t0 - 1e-3],
        "drops": [round(d.time - t0, 3) for d in edit.music.drops],
        "left": round(edit.media.duration - t0, 3),
    }


def check_valid(edit: Edit) -> None:
    shots, end = edit.shots(), edit.media.duration
    assert shots[0].start == 0.0 and shots[-1].end == pytest.approx(end)
    assert all(a.end == b.start for a, b in zip(shots, shots[1:]))
    assert all(s.end > s.start for s in shots)
    assert [s.index for s in shots] == list(range(len(shots)))
    ids = [n.id for n in edit.walk()]
    assert all(ids) and len(set(ids)) == len(ids)
    for a, b in zip(shots, shots[1:]):
        into = [t for t in edit.transitions() if t.to_shot == b.id and t.from_shot]
        assert [t.from_shot for t in into] == [a.id]
        assert into[0].start - 1e-3 <= b.start <= into[0].end + 1e-3
    assert {t.from_shot for t in edit.transitions()} | {t.to_shot for t in edit.transitions()} <= \
        {s.id for s in shots} | {None}
    sections = edit.timeline.sections
    assert all(sec.start == sec.shots()[0].start and sec.end == sec.shots()[-1].end for sec in sections)
    for shot, effect in edit.effects():
        assert shot.start - 1e-3 <= effect.start < effect.end <= shot.end + 1e-3
        assert all(shot.start - 0.05 <= k.t <= shot.end + 0.05 for k in effect.keyframes)
    for text in edit.overlays:
        assert 0.0 <= text.start < text.end <= end + 1e-3
        assert all(text.start - 1e-3 <= w.start <= w.end <= text.end + 1e-3 for w in text.words)
    if edit.music is not None:
        assert edit.music.beats == sorted(edit.music.beats)
        assert all(0.0 <= t <= end + 1e-3 for t in edit.music.beats + edit.music.downbeats)
    assert edit.media.n_frames == round(end * edit.media.analysis_fps)
    saved = Edit.from_json(edit.to_json())
    assert saved.to_json() == edit.to_json()
    assert parse_dsl(to_dsl(edit)) == saved  # the text form keeps as much as the JSON


# --------------------------------------------------------------------------- the opening


@pytest.mark.parametrize("name, seconds, words_say", [
    ("hook-short", -2.0, "opening shot 4.1 s -> 2.1 s, 4 beats shorter"),
    ("hook-long", 4.0, "opening shot 4.1 s -> 8.1 s, 8 beats longer")])
def test_hook_variants_change_the_length_of_the_opening_only(name, seconds, words_say):
    base = sample()
    made, = make_variants(base, [name], base="clip.edit.json")
    edit = made.edit
    check_valid(edit)
    assert made.change == words_say and not made.skipped
    assert edit.provenance["tool"] == "test"
    assert edit.provenance["vary"] == {"base": "clip.edit.json", "variant": name, "change": words_say}
    assert edit.shots()[0].end == pytest.approx(4.1 + seconds)
    assert edit.media.duration == pytest.approx(10.1 + seconds)
    assert after(edit, 1) == after(base, 1)  # every later shot, effect, transition, text, beat and the drop
    assert base == sample()  # the input is left alone


@pytest.mark.parametrize("name, k", [("hook-short", 2.1 / 4.1), ("hook-long", 8.1 / 4.1)])
def test_what_is_inside_the_opening_is_squeezed_or_stretched_with_it(name, k):
    base, edit = sample(), variant(name)
    opening = edit.shots()[0]
    zoom, flash = opening.effects
    assert (zoom.start, zoom.end) == (0.0, opening.end) and flash.end == opening.end
    assert flash.start == pytest.approx(4.0 * k)
    assert [f.t for f in zoom.keyframes] == pytest.approx([0.0, 2.0 * k, opening.end])
    hook, across = edit.overlays[:2]
    assert (hook.start, hook.end) == pytest.approx((0.2 * k, 1.2 * k))
    assert [w.text for w in hook.words] == ["WAIT", "FOR", "IT"] and hook.words[1].start == pytest.approx(0.5 * k)
    assert across.start == pytest.approx(3.6 * k)
    assert across.end == pytest.approx(opening.end + 0.9)  # after the cut the text keeps its timing
    fade, whip = edit.transitions()[:2]
    assert (fade.start, fade.end) == (0.0, 0.5)
    assert whip.end - whip.start == pytest.approx(0.2) and whip.time == pytest.approx(opening.end)
    assert len(edit.effects()) == len(base.effects()) and len(edit.overlays) == len(base.overlays)


def test_a_longer_opening_continues_the_beat_grid_to_the_front():
    music = variant("hook-long").music
    assert music.beats == pytest.approx([0.1 + 0.5 * k for k in range(29)])
    assert music.downbeats == pytest.approx([0.1 + 2.0 * k for k in range(8)])
    assert music.beat_offset == music.beats[0]
    assert (music.sections[0].start, music.sections[0].end) == pytest.approx((0.0, 12.1))


def test_shots_that_only_move_keep_their_frames_when_a_beat_is_no_whole_number_of_frames():
    base = sample()
    base.music.bpm = 130.0  # 13.85 frames a beat
    base.music.beats = [0.1 + k * 60 / 130 for k in range(22)]
    rebeat(base)
    for name in ("hook-short", "hook-long"):
        edit = variant(name, base)
        check_valid(edit)
        assert after(edit, 1)["frames"] == after(base, 1)["frames"]
        assert [abs(s.beat_offset) for s in edit.shots()[1:]] == pytest.approx(
            [abs(s.beat_offset) for s in base.shots()[1:]], abs=2e-4)
        start = 0.1 - edit.music.beats[0]  # still as far from the next beat, within half a frame
        assert abs(start) <= 0.5 / 30 + 1e-4


def test_without_music_the_opening_is_halved_and_doubled():
    base = sample(music=False)
    short, long = (make_variants(base, [n])[0] for n in ("hook-short", "hook-long"))
    assert short.edit.shots()[0].end == pytest.approx(2.05, abs=0.02)  # to the nearest frame
    assert long.change == "opening shot 4.1 s -> 8.2 s"
    for v in (short, long):
        check_valid(v.edit)
        assert v.edit.music is None
        assert v.edit.media.duration * 30 == pytest.approx(round(v.edit.media.duration * 30))


def test_a_drop_that_the_shorter_opening_cuts_off_is_named():
    base = sample()
    base.music.drops.insert(0, Drop(time=1.1))
    made = {v.name: v for v in make_variants(base, ["hook-short", "hook-long"])}
    assert made["hook-short"].change.endswith("4 beats shorter; a drop of the music before the new start is cut off")
    assert [d.time for d in made["hook-long"].edit.music.drops] == pytest.approx([5.1, 12.1])


def shorter_opening(edit: Edit, by: float) -> Edit:
    """The edit with its first ``by`` seconds taken off, to test short openings."""
    from editast.render.compiler import warp_edit

    return rebeat(warp_edit(edit, lambda t: t - by, 1.0))


def test_the_opening_never_gets_too_short():
    assert variant("hook-short", shorter_opening(sample(), 3.0)).shots()[0].end == pytest.approx(0.6)  # was 1.1
    assert "only 0.9 s long, one beat less would leave under 0.5 s" in \
        skipped("hook-short", shorter_opening(sample(), 3.2))
    silent = shorter_opening(sample(music=False), 3.3)  # 0.8 s
    assert variant("hook-short", silent).shots()[0].end == pytest.approx(0.5)
    assert "only 0.6 s long" in skipped("hook-short", shorter_opening(silent, 0.2))


# --------------------------------------------------------------------------- the drop


def test_drop_early_takes_whole_shots_out_of_the_build():
    base = sample()
    made, = make_variants(base, ["drop-early"])
    edit = made.edit
    check_valid(edit)
    assert made.change == "2 shots (s2-s3) out of the build, drop at 8.1 s -> 5.6 s, 5 beats sooner; " \
                          "1 text over them gone too"
    assert made.shots == [0, 3, 4, 5, 6]
    assert after(edit, 1) == {**after(base, 3), "sections": after(edit, 1)["sections"]}
    assert since(edit.timeline.sections[-1], edit.shots()[2].start) == \
        since(base.timeline.sections[-1], base.shots()[4].start)
    first, old = edit.shots()[0], base.shots()[0]
    assert (first.end, first.effects) == (old.end, old.effects)
    into = edit.transitions()[1]  # the transition into the first shot after the gap stays
    assert (into.kind, into.from_shot, into.to_shot) == ("dissolve", "s1", "s2")
    assert (into.start, into.end) == pytest.approx((3.9, 4.3))
    assert [s.source_group for s in edit.shots()] == ["A", "D", "B", "E", "F"]


def test_a_text_that_loses_shots_still_says_all_its_words():
    text = variant("drop-early").overlays[1]
    assert (text.start, text.end) == pytest.approx((3.6, 4.1))
    assert [(w.text, round(w.start, 3), round(w.end, 3)) for w in text.words] == [("ONE", 3.6, 3.85),
                                                                                 ("TWO", 3.85, 4.1)]


def test_drop_early_is_skipped_when_it_makes_no_sense():
    edit = sample()
    edit.timeline.sections[1].role = "body"
    assert skipped("drop-early", edit) == "there is no build before the drop"
    edit.timeline.sections[2].role = "body"
    assert skipped("drop-early", edit) == "the edit has no drop"
    edit = sample()
    hook, build = edit.timeline.sections[:2]
    hook.role, build.role = "build", "body"
    assert skipped("drop-early", edit) == "the build before the drop is the opening shot alone (see hook-short)"
    edit = sample()
    edit.music.beats = [0.1 + k / 1.7 for k in range(18)]  # 102 BPM: the shots no longer last whole beats
    edit.music.bpm = 102.0
    edit.timeline.sections[1].items = edit.timeline.sections[1].items[:2]
    assert "they must last whole beats" in skipped("drop-early", edit)


def test_drop_early_does_not_join_two_shots_of_one_source():
    edit = sample()
    edit.shots()[3].source_group = "A"  # like the opening: taking out s2-s3 would leave one long shot
    made, = make_variants(edit, ["drop-early"])
    assert made.change.startswith("1 shot (s3) out of the build, drop at 8.1 s -> 6.6 s, 3 beats sooner")
    assert made.shots == [0, 1, 3, 4, 5, 6]


# --------------------------------------------------------------------------- transitions, effects, text


def without(edit: Edit, *fields: str) -> dict:
    """The edit as data without what depends on the change (patterns, stats, provenance) and ``fields``."""
    data = edit.model_dump(exclude={"patterns", "stats", "provenance", *(f for f in fields if f == "overlays")})
    for sec in data["timeline"]["sections"]:
        if "transitions" in fields:
            sec["items"] = [i for i in sec["items"] if i["type"] == "shot"]
        if "effects" in fields:
            for item in sec["items"]:
                item.pop("effects", None)
    return data


def test_hard_cuts_replace_styled_transitions_only():
    base = sample()
    made, = make_variants(base, ["hard-cuts"])
    check_valid(made.edit)
    assert made.change == ("6 styled transitions (2 fade_black, 1 whip, 1 dissolve, 1 flash, 1 zoom) -> hard cuts, "
                           "no fade at the start or end")
    assert without(made.edit, "transitions") == without(base, "transitions")
    assert [(t.kind, t.start, t.end) for t in made.edit.transitions()] == [("cut", b, b) for b in BOUNDS[1:-1]]
    assert made.edit.stats.transition_counts == {"cut": 6}


def test_no_effects_removes_what_a_render_adds():
    base = sample()
    made, = make_variants(base, ["no-effects"])
    check_valid(made.edit)
    assert made.change == "4 effects (2 zoom, 1 flash, 1 speed) removed, clips play at normal speed"
    assert without(made.edit, "effects") == without(base, "effects")
    assert [(s.id, e.type) for s, e in made.edit.effects()] == [("s6", "pan")]  # a camera move in the footage


def test_no_text_removes_the_text_only():
    base = sample()
    made, = make_variants(base, ["no-text"])
    check_valid(made.edit)
    assert made.change == "4 texts removed" and made.edit.overlays == []
    assert without(made.edit, "overlays") == without(base, "overlays")


def test_variants_with_nothing_to_change_are_skipped_with_a_reason():
    plain = sample(plain=True)
    reasons = {v.name: v.skipped for v in make_variants(plain) if v.edit is None}
    assert reasons == {"hard-cuts": "there are no styled transitions to replace",
                       "no-effects": "there are no added effects to remove",
                       "no-text": "there is no text to remove"}
    plain.overlays = [TextOverlay(start=1.0, end=2.0, text=None)]
    assert "a render shows none anyway" in skipped("no-text", plain)
    assert all(v.skipped and v.edit is None for v in make_variants(Edit()))
    with pytest.raises(ValueError, match="unknown variant nope"):
        make_variants(plain, ["nope", "no-text"])


def test_custom_shot_ids_are_renumbered_consistently():
    edit = sample()
    names = {s.id: f"shot-{i}" for i, s in enumerate(edit.shots())}
    for shot in edit.shots():
        shot.id, shot.index = names[shot.id], shot.index + 10
    for tr in edit.transitions():
        tr.from_shot, tr.to_shot = names.get(tr.from_shot), names.get(tr.to_shot)
    for v in make_variants(edit):
        check_valid(v.edit)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_variant_of_the_example_edits_is_valid(path):
    base = Edit.load(path)
    made = make_variants(base)
    assert [v.name for v in made] == list(VARIANTS)
    for v in made:
        assert bool(v.edit) != bool(v.skipped)
        if v.edit is not None:
            check_valid(v.edit)
        if v.edit is not None and v.name.startswith("hook"):
            assert after(v.edit, 1)["frames"] == after(base, 1)["frames"]


# --------------------------------------------------------------------------- rendering


COLORS = [(230, 30, 30), (30, 200, 30), (30, 30, 230), (230, 230, 30), (200, 30, 200), (30, 220, 220)]


@pytest.fixture(scope="module")
def clips(tmp_path_factory) -> list[Path]:
    """Six 6 s clips in one colour each, with a dark bar that moves on in every frame."""
    folder = tmp_path_factory.mktemp("clips")
    for i, color in enumerate(COLORS):
        with VideoWriter(folder / f"{i}.mp4", 64, 64, 30.0, crf=12) as vw:
            for k in range(180):
                frame = np.full((64, 64, 3), color, np.uint8)
                frame[k // 3: k // 3 + 4, : 8 + 16 * (k % 3)] = 0
                vw.write(frame)
    return [folder / f"{i}.mp4" for i in range(len(COLORS))]


def pictures(edit: Edit, clips: list[Path]) -> np.ndarray:
    return np.stack(list(render_frames(edit, VideoClipSource(clips))))


def shown(frames: np.ndarray) -> list[tuple[int, int]]:
    """``(clip, frames)`` of every shot of a rendered edit, seen in its pictures."""
    runs: list[list[int]] = []
    for frame in frames:
        clip = int(np.argmin([np.abs(np.median(frame, (0, 1)) - c).sum() for c in COLORS]))
        if not runs or runs[-1][0] != clip:
            runs.append([clip, 0])
        runs[-1][1] += 1
    return [(c, n) for c, n in runs]


def test_rendered_variants_have_the_same_clips_and_the_new_cuts(clips):
    base = sample(plain=True)
    rest = [(3, 45), (1, 15), (4, 15), (5, 30)]
    for name, cuts in {"": [(0, 123), (1, 30), (2, 45)], "hook-short": [(0, 63), (1, 30), (2, 45)],
                       "hook-long": [(0, 243), (1, 30), (2, 45)], "drop-early": [(0, 123)]}.items():
        assert shown(pictures(variant(name, base) if name else base, clips)) == cuts + rest, name


@pytest.mark.parametrize("n_clips", [2, 6])  # fewer clips than source groups, and one for each
def test_everything_that_did_not_change_is_the_same_picture(clips, n_clips):
    base, clips = sample(), clips[:n_clips]
    frames = pictures(base, clips)
    short, long, early = (pictures(variant(n, base), clips) for n in ("hook-short", "hook-long", "drop-early"))
    # From the end of the transition into the first shot that only moved, every picture is the same.
    assert len(short) == 303 - 60 and np.array_equal(short[126 - 60:], frames[126:])
    assert len(long) == 303 + 120 and np.array_equal(long[126 + 120:], frames[126:])
    assert len(early) == 303 - 75 and np.array_equal(early[204 - 75:], frames[204:])
    assert np.array_equal(early[:108], frames[:108])  # up to the text that got shorter
    silent = pictures(variant("no-text", base), clips)
    texts = [k for o in base.overlays for k in range(round(o.start * 30), round(o.end * 30))]
    same = [k for k in range(303) if np.array_equal(silent[k], frames[k])]
    assert set(range(303)) - set(same) == set(texts)


def test_without_the_footage_plan_later_shots_would_show_other_footage(clips):
    base = sample(plain=True)
    short = variant("hook-short", base)
    assert short.provenance["footage"] == {
        "base": [["A", 4.1], ["B", 1.0], ["C", 1.5], ["D", 1.5], ["B", 0.5], ["E", 0.5], ["F", 1.0]],
        "shots": [[0, 2.1], [1, 1.0], [2, 1.5], [3, 1.5], [4, 0.5], [5, 0.5], [6, 1.0]], "bpm": 120.0, "fit": None}
    short.provenance.pop("footage")
    assert not np.array_equal(pictures(short, clips[:2])[63:], pictures(base, clips[:2])[123:])


def test_shots_without_a_group_and_variants_of_variants_keep_their_footage_too(clips):
    base = sample(plain=True)
    for shot in base.shots():
        shot.source_group = None
    early = variant("drop-early", base)  # s2 and s3 are gone
    both = variant("hook-short", early)
    frames = pictures(base, clips[:3])
    assert np.array_equal(pictures(early, clips[:3]), np.concatenate([frames[:123], frames[198:]]))
    assert np.array_equal(pictures(both, clips[:3])[63:], frames[198:])


class Recorder(VideoClipSource):
    """Notes which clip and in-point every shot gets, without decoding anything."""

    def _stream(self, clip, start, need, n, size):
        self.__dict__.setdefault("used", []).append((clip, start))
        return iter([np.zeros((size[1], size[0], 3), np.uint8)] * n)


def test_fitted_to_a_song_the_later_cuts_land_where_those_of_the_base_do(clips):
    beats = [0.3 + 0.55 * k for k in range(80)]
    song = Song(music=Music(bpm=60 / 0.55, beat_offset=0.3, beats=beats, drops=[Drop(time=beats[40])]), duration=45.0)
    fitted = {name: fit_edit(edit, song) for name, edit in
              {"base": original(sample()).edit, **{v.name: v.edit for v in make_variants(sample())}}.items()}
    footage = {}
    for name, f in fitted.items():
        source = Recorder(clips[:2])
        assert sum(1 for _ in render_frames(f.edit, source)) == round(f.edit.media.duration * 30)
        footage[name] = source.used[-4:]
    for name, used in footage.items():
        assert [c for c, _ in used] == [c for c, _ in footage["base"]], name
        assert [t for _, t in used] == [t for _, t in footage["base"]], name
    places = {name: [s.start + f.song_start for s in f.edit.shots()][-4:] for name, f in fitted.items()}
    for name, times in places.items():
        assert times == pytest.approx(places["base"], abs=1e-3), name
    assert places["base"][1] == pytest.approx(beats[40])


def handed_out(edit: Edit, clips: list[Path], fps: float = 30.0) -> dict[int, tuple[int, float]]:
    """Clip and in-point of every rendered shot, by the number of the base shot it is."""
    plan = base_footage(edit)
    assert plan is not None
    source = Recorder(clips)
    for _ in render_frames(edit, source, fps=fps):
        pass
    return dict(zip(plan[1], source.used))


@pytest.mark.parametrize("drop", [7, 8, 9, 12, 20, 40])
@pytest.mark.parametrize("n_clips", [2, 6])
def test_versions_share_their_footage_when_a_fit_cuts_off_opening_shots(clips, drop, n_clips):
    beats = [0.1 + 0.52 * k for k in range(80)]
    song = Song(music=Music(bpm=60 / 0.52, beat_offset=0.1, beats=beats, drops=[Drop(time=beats[drop])]), duration=42.0)
    base = variant("hook-short", variant("hook-short", sample(plain=True)))  # an opening of 1.1 s, the drop at beat 10
    base.provenance = {}
    first = fit_edit(original(base).edit, song).edit
    if drop == 7:
        assert len(first.shots()) < len(base.shots())
    expected = handed_out(first, clips[:n_clips])
    for name in ("hook-short", "hook-long", "drop-early"):
        used = handed_out(fit_edit(variant(name, base), song).edit, clips[:n_clips])
        common = sorted((set(used) & set(expected)) - {0})  # the opening may be longer than in the base
        assert common and [used[i] for i in common] == [expected[i] for i in common], name


def test_versions_share_their_footage_at_another_frame_rate_and_tempo(clips):
    base = sample()
    for change in (lambda e: e, lambda e: retime_edit(e, 97.0, 0.2)):
        for fps in (24.0, 25.0, 60.0):
            expected = handed_out(change(original(base).edit), clips[:2], fps)
            for name in ("hook-short", "no-text"):
                used = handed_out(change(variant(name, base)), clips[:2], fps)
                assert [used[i] for i in range(1, 7)] == [expected[i] for i in range(1, 7)], (name, fps)


def test_the_original_renders_like_the_edit_itself(clips):
    base = sample()
    assert np.array_equal(pictures(original(base).edit, clips[:2]), pictures(base, clips[:2]))


def test_a_variant_changed_by_hand_does_not_use_a_wrong_plan(clips):
    changed = variant("no-text")
    changed.timeline.sections[1].items = changed.timeline.sections[1].items[2:]  # a shot less
    more = variant("no-text")
    more.timeline.sections[-1].items.append(Shot(id="s8", index=7, start=10.1, end=11.0, source_group="Z"))
    relabelled = variant("no-text")
    relabelled.shots()[2].source_group = "Q"
    foreign = sample()
    foreign.provenance["footage"] = {"note": "not ours"}
    text = sample()
    text.provenance["footage"] = "x"
    for edit in (changed, more, relabelled, foreign, text):
        assert base_footage(edit) is None
        plain = edit.model_copy(deep=True)
        plain.provenance.pop("footage")
        a, b = Recorder(clips), Recorder(clips)
        assert sum(1 for _ in render_frames(edit, a)) == sum(1 for _ in render_frames(plain, b))
        assert a.used == b.used
        assert all(v.edit is None or base_footage(v.edit) for v in make_variants(edit))  # they get a plan of their own


def test_variants_of_a_fitted_edit_keep_its_footage(clips):
    beats = [0.1 + 0.52 * k for k in range(80)]
    song = Song(music=Music(bpm=60 / 0.52, beat_offset=0.1, beats=beats, drops=[Drop(time=beats[6])]), duration=42.0)
    for start in (sample(plain=True), original(sample(plain=True)).edit):
        fitted = fit_edit(start, song).edit
        a, b = Recorder(clips[:2]), Recorder(clips[:2])
        for edit, source in ((fitted, a), (original(fitted).edit, b)):
            for _ in render_frames(edit, source):
                pass
        assert [c for c, _ in a.used] == [c for c, _ in b.used]
        assert [t for _, t in a.used] == pytest.approx([t for _, t in b.used], abs=1e-3)


# --------------------------------------------------------------------------- CLI


def test_cli_render_warns_when_the_test_is_not_fair(clips, tmp_path, monkeypatch, capsys):
    beats = [0.1 + 0.52 * k for k in range(80)]
    song = Song(music=Music(bpm=60 / 0.52, beat_offset=0.1, beats=beats, drops=[Drop(time=beats[10])]), duration=42.0)
    monkeypatch.setattr(cli, "_song", lambda path: song)
    monkeypatch.setattr("editast.render.compiler.render_edit", lambda edit, clips, out, **kw: out)
    (tmp_path / "song.wav").write_bytes(b"")
    file = variant("hook-short").save(tmp_path / "v.edit.json")
    render = ["render", str(file), "--clips", str(clips[0]), "-o", str(tmp_path / "x.mp4")]
    assert main([*render, "--music", str(tmp_path / "song.wav"), "--fit"]) == 0
    assert "take a song whose drop comes later" in " ".join(capsys.readouterr().err.split())
    changed = variant("no-text")
    changed.shots()[2].source_group = "Q"
    changed.save(file)
    assert main(render) == 0
    assert "were changed since" in " ".join(capsys.readouterr().err.split())


def test_cli_vary_writes_the_variants_and_names_the_skipped_ones(tmp_path, capsys):
    source = sample(plain=True).save(tmp_path / "clip.edit.json")
    out = tmp_path / "ab"
    assert main(["vary", str(source), "-o", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "clip.drop-early.edit.json", "clip.hook-long.edit.json", "clip.hook-short.edit.json", "clip.original.edit.json"]
    edit = Edit.load(out / "clip.hook-short.edit.json")
    assert edit.shots()[0].end == pytest.approx(2.1) and edit.provenance["vary"]["base"] == "clip.edit.json"
    printed = capsys.readouterr()
    text = " ".join(printed.out.split())
    assert "4 beats shorter" in text and "8.1 s" in text
    assert "skipped: there are no styled transitions to replace" in text
    assert "--clips YOUR_CLIPS --music SONG --fit" in " ".join(printed.err.split())


def test_cli_vary_only_makes_the_named_variants(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sample(music=False).save("clip.edit.json")
    assert main(["vary", "clip.edit.json", "--only", "no-text", "hook-long"]) == 0
    assert sorted(p.name for p in Path("out/vary").iterdir()) == [
        "clip.hook-long.edit.json", "clip.no-text.edit.json", "clip.original.edit.json"]
    assert "--fit" not in capsys.readouterr().err  # nothing to fit without a tempo
    assert main(["vary", "clip.edit.json", "--only", "shorter"]) == 1
    assert "unknown variant shorter" in capsys.readouterr().err


def test_cli_vary_fails_when_there_is_nothing_to_write(tmp_path, capsys):
    source = sample(plain=True).save(tmp_path / "clip.edit.json")
    assert main(["vary", str(source), "--only", "no-text", "-o", str(tmp_path / "ab")]) == 1
    printed = capsys.readouterr()
    assert "there is no text to remove" in " ".join(printed.out.split()) and "no variant to write" in printed.err
    assert not (tmp_path / "ab").exists()


def test_cli_vary_refuses_to_overwrite_its_input(tmp_path, capsys):
    source = sample().save(tmp_path / "clip.edit.json")
    before = source.read_bytes()
    os.link(source, tmp_path / "clip.no-text.edit.json")  # an output path that is the input under another name
    assert main(["vary", str(source), "-o", str(tmp_path)]) == 1
    assert "choose another output path" in " ".join(capsys.readouterr().err.split())
    assert source.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.edit.json", "clip.no-text.edit.json"]
