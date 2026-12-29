"""Test variants of an edit: copies that each change exactly one editing decision.

Two versions of a video posted against each other say something about an
editing decision only when they differ in nothing else. :func:`make_variants`
returns one changed copy of an Edit AST per decision, ready for
``editast render``, or the reason why the edit has no such variant:

``hook-short``, ``hook-long``
    The opening shot lasts about half / twice as long. With a beat grid it
    changes by a whole number of beats, without one by plain halves / doubles;
    it stays at least ``MIN_OPENING`` seconds long. Everything after it moves
    along, and so does the music: the video starts that many beats later (or
    earlier) in the song, so every later cut and the drop keep their place in
    it. Effects, texts, keyframes and word timings inside the opening are
    squeezed or stretched with it: none is lost, but one that was on a beat may
    no longer be. A text that runs on past the opening keeps its timing there.
    The transition that ends the opening and a fade-in keep their length.
``drop-early``
    Whole shots are taken out of the build, so the drop comes sooner: the run
    of neighbouring shots closest to half of the build among those that last a
    whole number of beats (the earliest of equals, which leaves the run-up to
    the drop alone). The opening shot always stays, and the two shots that meet
    must not come from one source: the cut between them could vanish. The
    transition into the first shot after the gap is kept, the one into the gap
    goes. Texts shown only over the shots taken out go with them; a longer text
    gets shorter.
``hard-cuts``
    Every styled transition is a hard cut, and a fade at the start or end is
    gone. A flash next to a cut that was analysed as an effect stays.
``no-effects``
    No added effects. Speed changes and freezes go too: they decide which
    frames of a clip are shown, never where a cut falls. Effects that describe
    camera moves in the footage (``params["source"] == "camera"``) stay; the
    renderer does not add those.
``no-text``
    No text overlays.

Times move by whole frames of the analysis, so every untouched shot keeps its
exact number of frames. Beat alignment, patterns and stats are derived again
(:func:`~editast.build.rebeat`), and ``provenance["vary"]`` names the base and
the change.

**Same footage.** The renderer hands out clips to source groups in order of
appearance, and a clip that is used again continues where its last use
stopped. A shot that is gone, or uses more or less footage than in the base,
would therefore change what later shots show. So ``provenance["footage"]``
records the footage plan of the base, and
:class:`~editast.render.sources.VideoClipSource` gives every shot of a variant
the clip and the in-point it has in the base, given the same clips.
:func:`original` gives an unchanged copy of the base the same plan. Compare the
variants with that copy: it also keeps the footage equal after ``--fit``, which
can cut off opening shots, and at another frame rate. ``--fit`` moves every edit
separately, so shot lengths can differ by a frame. Two exceptions: a shot that
plays longer than in the base starts earlier when its clip is too short, and
without its dissolve or slide a shot starts on the footage that the overlap
began with. A variant whose shots were added, removed or relabelled by hand no
longer fits the plan: it is rendered like any other edit.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from editast.ast.nodes import Edit, Freeze, Music, Speed, Transition, assign_ids, shot_id
from editast.build import rebeat
from editast.context import AnalysisConfig
from editast.fit import BeatClock, song_window
from editast.render.compiler import footage_used, warp_edit
from editast.render.sources import base_footage

VARIANTS = ("hook-short", "hook-long", "drop-early", "hard-cuts", "no-effects", "no-text")

ORIGINAL = "original"

MIN_OPENING = 0.5  # s, the shortest opening shot a variant gets
MIN_CHANGE = 0.2  # share of the opening's length that must change without a beat grid
MIN_DROP_GAIN = 0.1  # share of the time to the drop that drop-early must save
_PLAIN = ("cut", "unknown")  # transition kinds the renderer shows as a hard cut
_EPS = 1e-6


@dataclass
class Variant:
    """One changed copy of an edit, or the reason why there is none."""

    name: str
    change: str = ""  # what is different, in words
    edit: Optional[Edit] = None  # None when skipped
    skipped: str = ""  # why the edit has no such variant
    shots: list[int] = field(default_factory=list)  # which shot of the base (from 0) each of its shots is


def make_variants(edit: Edit, only: Optional[Iterable[str]] = None, base: str = "") -> list[Variant]:
    """The variants of ``edit`` in the order of ``VARIANTS`` (see the module docstring).

    ``only`` picks some by name; ``base`` is the name recorded as the edit they
    were made from. ``edit`` itself is not changed.
    """
    names = set(VARIANTS if only is None else only)
    unknown = sorted(names - set(VARIANTS))
    if unknown:
        raise ValueError(f"unknown variant {', '.join(unknown)} (choose from {', '.join(VARIANTS)})")
    source = _numbered(edit)
    out = []
    for name in VARIANTS:
        if name not in names:
            continue
        variant = _MAKERS[name](source, name)
        if variant.edit is not None:
            rebeat(variant.edit)
            variant.shots = variant.shots or list(range(len(source.shots())))
            if source.music is not None and len(variant.edit.music.drops) < len(source.music.drops):
                variant.change += "; a drop of the music before the new start is cut off"
            variant.edit.provenance = {
                **variant.edit.provenance,
                "vary": {"base": base or edit.media.source, "variant": name, "change": variant.change},
                "footage": _footage_plan(source, variant)}
        out.append(variant)
    return out


def original(edit: Edit, base: str = "") -> Variant:
    """An unchanged copy of ``edit`` with the footage plan of its variants, to compare them with."""
    copy = _numbered(edit)
    variant = Variant(ORIGINAL, "nothing: compare the others with this one", copy, shots=list(range(len(copy.shots()))))
    copy.provenance = {**copy.provenance,
                       "vary": {"base": base or edit.media.source, "variant": ORIGINAL, "change": variant.change},
                       "footage": _footage_plan(copy, variant)}
    return variant


def _footage_plan(source: Edit, variant: Variant) -> dict[str, Any]:
    """The base's use of footage, for :func:`editast.render.sources.base_footage` to read."""
    assert variant.edit is not None
    known = base_footage(source)
    if known is not None:  # a variant of a variant: both show what the first edit shows
        base, numbers = known
    else:
        base = [(shot.source_group, used) for shot, used in zip(source.shots(), footage_used(source))]
        numbers = list(range(len(base)))
    return {"base": [[group, round(seconds, 4)] for group, seconds in base],
            "shots": [[numbers[i], round(shot.duration, 4)]
                      for i, shot in zip(variant.shots, variant.edit.shots())],
            "bpm": source.music.bpm if source.music is not None else None,
            "fit": source.provenance.get("fit")}  # these seconds are from after this fit


# --------------------------------------------------------------------------- variants that move time


def _opening(edit: Edit, name: str) -> Variant:
    """``hook-short`` / ``hook-long``: the opening shot about half / twice as long."""
    longer = name == "hook-long"
    shots = edit.shots()
    if len(shots) < 2 or shots[0].end <= 0.0:
        return Variant(name, skipped="the edit has no cut that ends an opening shot")
    old = shots[0].end
    clock = _clock(edit)
    if clock is None:
        delta = _whole_frames(edit, old if longer else max(0.5 * old, MIN_OPENING) - old)
        if not longer and -delta < MIN_CHANGE * old:
            return Variant(name, skipped=f"the opening shot is only {old:.1f} s long")
        beats = 0
    else:
        length = clock.pos(old) - clock.pos(0.0)
        beats = max(1, round(length)) if longer else -max(1, round(length / 2))
        while beats and old + _beat_shift(edit, clock, beats) < MIN_OPENING - _EPS:
            beats += 1  # shorten by fewer beats
        if not beats:
            return Variant(name, skipped=f"the opening shot is only {old:.1f} s long, "
                                         f"one beat less would leave under {MIN_OPENING:g} s")
        delta = _beat_shift(edit, clock, beats)
    ratio = (old + delta) / old
    out = _retimed(edit, lambda t: t * ratio if t < old else t + delta, song_start=-delta)
    change = f"opening shot {old:.1f} s -> {old + delta:.1f} s"
    if beats:
        change += f", {_count(abs(beats), 'beat')} {'longer' if longer else 'shorter'}"
    return Variant(name, change, out)


def _drop_early(edit: Edit, name: str) -> Variant:
    """Take a run of whole shots out of the build, so that the drop comes sooner."""
    sections = edit.timeline.sections
    drop = next((i for i, sec in enumerate(sections) if sec.role == "drop" and sec.shots()), None)
    if drop is None:
        return Variant(name, skipped="the edit has no drop")
    build = next((sec for sec in reversed(sections[:drop]) if sec.role == "build" and sec.shots()), None)
    if build is None:
        return Variant(name, skipped="there is no build before the drop")
    shots = edit.shots()
    members = [s.index for s in build.shots() if s.index > 0]  # the opening shot stays
    if not members:
        return Variant(name, skipped="the build before the drop is the opening shot alone (see hook-short)")
    clock, tolerance = _clock(edit), AnalysisConfig().beat_tolerance
    to_drop = sections[drop].start
    runs: list[tuple[float, int, int, int]] = []  # distance from half the build, first, end, beats
    for first in range(members[0], members[-1] + 1):
        for end in range(first + 1, members[-1] + 2):
            a, b = shots[first].start, shots[end].start
            source = shots[end].source_group
            if source and source == shots[first - 1].source_group:
                continue
            n = 0
            if clock is not None:
                length = clock.pos(b) - clock.pos(a)
                n = round(length)
                if n < 1 or abs(length - n) * clock.period > tolerance + _EPS:
                    continue
            runs.append((round(abs(b - a - 0.5 * build.duration), 3), first, end, n))
    if not runs:
        return Variant(name, skipped="no whole shots of the build can go: they must last whole beats, "
                                     "and not leave two shots of one source side by side")
    _, first, end, beats = min(runs)
    a, b = shots[first].start, shots[end].start
    if b - a < MIN_DROP_GAIN * to_drop:
        return Variant(name, skipped=f"the shots that can go are short: the drop would come only {b - a:.1f} s sooner")

    base = edit.model_copy(deep=True)
    gone = {s.id for s in shots[first:end]}
    for sec in base.timeline.sections:
        sec.items = [it for it in sec.items if not (isinstance(it, Transition) and it.to_shot in gone)]
    for tr in base.transitions():
        if tr.from_shot in gone:
            tr.from_shot = shots[first - 1].id
    out = _retimed(base, lambda t: t if t <= a else a if t < b else a + (t - b), song_start=b - a)

    which = shots[first].id if end - first == 1 else f"{shots[first].id}-{shots[end - 1].id}"
    change = f"{_count(end - first, 'shot')} ({which}) out of the build, drop at {to_drop:.1f} s -> " \
             f"{to_drop - (b - a):.1f} s"
    if beats:
        change += f", {_count(beats, 'beat')} sooner"
    lost = len(base.overlays) - len(out.overlays)
    if lost:
        change += f"; {_count(lost, 'text')} over {'it' if end - first == 1 else 'them'} gone too"
    return Variant(name, change, out, shots=[i for i in range(len(shots)) if not first <= i < end])


def _retimed(edit: Edit, warp: Callable[[float], float], song_start: float) -> Edit:
    """``edit`` with every time ``t`` at ``warp(t)`` and its music starting ``song_start`` seconds in.

    ``warp`` is the identity or a plain shift outside the part that changes, and
    flat over shots that are taken out. Transitions keep their length around
    their cut, and a text that loses words says all of them in the time it has left.
    """
    out = warp_edit(edit, warp, 1.0)
    shots = out.shots()
    cuts = {tr.to_shot: tr for tr in edit.transitions() if tr.from_shot is not None and tr.to_shot is not None}
    kept = [s for s in edit.shots() if warp(s.end) > warp(s.start)]
    moved = {new.id: (cuts.get(old.id), new.start - old.start) for old, new in zip(kept, shots)}
    fade_in = next((tr for tr in edit.transitions() if tr.from_shot is None), None)
    for tr in out.transitions():
        if tr.from_shot is None and fade_in is not None:
            tr.start, tr.end = fade_in.start, min(fade_in.end, shots[0].end)
        elif tr.from_shot is not None and tr.to_shot in moved:
            old_tr, shift = moved[tr.to_shot]
            if old_tr is not None:
                tr.start, tr.end = max(0.0, old_tr.start + shift), old_tr.end + shift
    for old_text, text in zip([o for o in edit.overlays if warp(o.end) > warp(o.start)], out.overlays):
        if len(text.words) < len(old_text.words):
            k = text.duration / old_text.duration
            text.words = [w.model_copy(update={"start": text.start + (w.start - old_text.start) * k,
                                               "end": text.start + (w.end - old_text.start) * k})
                          for w in old_text.words]
    for sec in out.timeline.sections:
        members = sec.shots()
        if members:
            sec.cuts_per_second = round(sum(s.index > 0 for s in members) / max(sec.duration, _EPS), 4)
            sec.mean_shot_duration = round(sum(s.duration for s in members) / len(members), 4)
    if edit.music is not None:
        out.music = _music_from(edit.music, _clock(edit), song_start, out.media.duration)
    return out


def _music_from(music: Music, clock: Optional[BeatClock], start: float, duration: float) -> Music:
    """``music`` for a video that starts ``start`` seconds later (or earlier, if negative) in the song.

    The analysis knows nothing of the song before the original video. For an
    earlier start the beat grid and the first audio section are continued to
    the front; energy and onsets are left unknown there.
    """
    out = song_window(music, start, duration)
    if start >= 0.0:
        return out
    if clock is not None:
        def before(first: float, step: int) -> list[float]:
            """Beats every ``step`` beats before the beat at ``first``, from the new start on."""
            x, times = clock.pos(first) - step, []
            while clock.time(x) >= start - _EPS:
                times.append(round(max(0.0, clock.time(x) - start), 4))
                x -= step
            return times[::-1]

        out.beats = before(float(clock.times[0]), 1) + out.beats
        out.downbeats = (before(music.downbeats[0], max(1, music.meter)) if music.downbeats else []) + out.downbeats
        out.beat_offset = out.beats[0]
    if out.sections and music.sections[0].start <= _EPS:
        out.sections[0].start = 0.0
    return out


# --------------------------------------------------------------------------- variants that leave time alone


def _hard_cuts(edit: Edit, name: str) -> Variant:
    """Every styled transition becomes a hard cut."""
    out = edit.model_copy(deep=True)
    starts = {s.id: s.start for s in out.shots()}
    styled = [tr for tr in out.transitions() if tr.kind not in _PLAIN]
    if not styled:
        return Variant(name, skipped="there are no styled transitions to replace")
    change = f"{_count(len(styled), 'styled transition')} ({_kinds(tr.kind for tr in styled)}) -> hard cuts"
    fades = [tr for tr in styled if tr.from_shot is None or tr.to_shot is None]
    if fades:
        change += f", no fade at the {' or '.join('start' if tr.from_shot is None else 'end' for tr in fades)}"
    for sec in out.timeline.sections:
        sec.items = [it for it in sec.items if not any(it is tr for tr in fades)]
    for tr in styled:
        t = starts.get(tr.to_shot or "", tr.time)
        tr.kind, tr.start, tr.end, tr.color, tr.params = "cut", t, t, None, {}
    return Variant(name, change, out)


def _no_effects(edit: Edit, name: str) -> Variant:
    """The same cuts without the effects a render adds."""
    out = edit.model_copy(deep=True)
    removed = []
    for shot in out.shots():
        footage = [e for e in shot.effects if e.params.get("source") == "camera"]
        removed += [e for e in shot.effects if e.params.get("source") != "camera"]
        shot.effects = footage
    if not removed:
        return Variant(name, skipped="there are no added effects to remove")
    change = f"{_count(len(removed), 'effect')} ({_kinds(e.type for e in removed)}) removed"
    if any(isinstance(e, (Speed, Freeze)) for e in removed):
        change += ", clips play at normal speed"
    return Variant(name, change, out)


def _no_text(edit: Edit, name: str) -> Variant:
    """No text overlays."""
    if not edit.overlays:
        return Variant(name, skipped="there is no text to remove")
    if not any((o.text or "").strip() or any(w.text.strip() for w in o.words) for o in edit.overlays):
        return Variant(name, skipped="the words of its texts are not known, so a render shows none anyway")
    out = edit.model_copy(deep=True)
    out.overlays = []
    return Variant(name, f"{_count(len(edit.overlays), 'text')} removed", out)


_MAKERS: dict[str, Callable[[Edit, str], Variant]] = {
    "hook-short": _opening, "hook-long": _opening, "drop-early": _drop_early,
    "hard-cuts": _hard_cuts, "no-effects": _no_effects, "no-text": _no_text,
}


# --------------------------------------------------------------------------- helpers


def _numbered(edit: Edit) -> Edit:
    """Copy of ``edit`` with canonical shot ids in playback order (hand-written edits may use others)."""
    out = edit.model_copy(deep=True)
    shots = out.shots()
    ids = {s.id: shot_id(i) for i, s in enumerate(shots) if s.id}
    for i, shot in enumerate(shots):
        shot.index = i
    for tr in out.transitions():
        tr.from_shot = ids.get(tr.from_shot, tr.from_shot) if tr.from_shot else None
        tr.to_shot = ids.get(tr.to_shot, tr.to_shot) if tr.to_shot else None
    return assign_ids(out)


def _clock(edit: Edit) -> Optional[BeatClock]:
    """Beat positions of the edit's music, or ``None`` without a beat grid."""
    music = edit.music
    return BeatClock(music) if music is not None and music.bpm and music.beats else None


def _whole_frames(edit: Edit, seconds: float) -> float:
    """``seconds`` rounded to whole analysis frames, so that shots that only move keep their frame count."""
    fps = edit.media.analysis_fps or 30.0
    return round(seconds * fps) / fps


def _beat_shift(edit: Edit, clock: BeatClock, beats: int) -> float:
    """Seconds by which an opening that is ``beats`` longer (negative: shorter) moves what follows.

    The video then starts ``beats`` earlier in the song, along its detected
    beats, so its first frame keeps its place between two beats.
    """
    return _whole_frames(edit, -clock.time(clock.pos(0.0) - beats))


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _kinds(names: Iterable[str]) -> str:
    """``15 zoom, 4 whip``: how often each name occurs, most frequent first."""
    return ", ".join(f"{n} {name}" for name, n in Counter(names).most_common())
