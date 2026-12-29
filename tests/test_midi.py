"""MIDI export: every decision and beat keeps its time, and the bars start on the downbeats."""

from __future__ import annotations

import re
import struct
from pathlib import Path

import pytest

from editast import midi
from editast.ast.nodes import (
    Drop, Edit, MediaInfo, Music, Pan, Section, Shot, TextOverlay, Timeline, Transition, Word, Zoom,
)
from editast.cli import main

EXAMPLES = sorted((Path(__file__).parent.parent / "examples" / "youtube-car-edits").glob("*.edit.json"))


class Reader:
    """A small MIDI reader, written from the file format and not from the module under test."""

    def __init__(self, data: bytes) -> None:
        kind, size, form, n_tracks, self.division = struct.unpack(">4sIHHH", data[:14])
        assert (kind, size, form) == (b"MThd", 6, 1)
        self.tempi: list[tuple[int, int]] = []
        self.signatures: list[tuple[int, int, int]] = []
        self.markers: list[tuple[int, str]] = []
        self.tracks: dict[str, list[tuple[int, int, int]]] = {}  # name -> (start tick, end tick, pitch)
        at = 14
        for i in range(n_tracks):
            kind, size = struct.unpack(">4sI", data[at:at + 8])
            assert kind == b"MTrk"
            self._track(data[at + 8:at + 8 + size], first=i == 0)
            at += 8 + size
        assert at == len(data)

    def _track(self, data: bytes, first: bool) -> None:
        at = now = 0
        name, notes, sounding, ended = "", [], {}, False

        def number() -> int:
            nonlocal at
            value = 0
            while True:
                byte = data[at]
                at += 1
                value = value << 7 | byte & 0x7F
                if byte < 0x80:
                    return value

        while at < len(data):
            assert not ended
            now += number()
            status = data[at]
            at += 1
            if status == 0xFF:
                kind = data[at]
                at += 1
                size = number()
                body = data[at:at + size]
                at += size
                if kind == 0x03:
                    name = body.decode("latin-1")
                elif kind == 0x51:
                    self.tempi.append((now, int.from_bytes(body, "big")))
                elif kind == 0x58:
                    self.signatures.append((now, body[0], 2 ** body[1]))
                elif kind == 0x06:
                    self.markers.append((now, body.decode("latin-1")))
                ended = kind == 0x2F
                continue
            pitch = data[at]
            at += 2
            if status == 0x99:
                assert pitch not in sounding, "the sound was still on"
                sounding[pitch] = now
            else:
                assert status == 0x89
                notes.append((sounding.pop(pitch), now, pitch))
        assert ended and not sounding
        self.name = name if first else getattr(self, "name", "")
        if not first:
            self.tracks[name] = sorted(notes)

    def seconds(self, tick: int) -> float:
        total = 0.0
        for (a, tempo), (b, _) in zip(self.tempi, [*self.tempi[1:], (10 ** 12, 0)]):
            if tick > a:
                total += (min(tick, b) - a) / self.division * tempo / 1e6
        return total

    def times(self, track: str) -> list[float]:
        return [self.seconds(start) for start, _, _ in self.tracks[track]]


def make_edit(beats=(), downbeats=(), bpm=None, starts=(0.0, 0.77, 1.31, 2.6), end=4.0, kinds=()) -> Edit:
    items: list = []
    for i, (a, b) in enumerate(zip(starts, [*starts[1:], end])):
        if i and i - 1 < len(kinds):
            items.append(Transition(start=a - 0.05, end=a + 0.05, kind=kinds[i - 1], from_shot=f"s{i}", to_shot=f"s{i + 1}"))
        items.append(Shot(id=f"s{i + 1}", index=i, start=a, end=b))
    music = Music(bpm=bpm, beats=list(beats), downbeats=list(downbeats), drops=[Drop(time=1.31)]) if beats or bpm else None
    return Edit(media=MediaInfo(duration=end), music=music,
                timeline=Timeline(sections=[Section(role="hook", start=0.0, end=end, items=items)]))


UNEVEN = [0.5, 1.02, 1.49, 2.05, 2.5, 3.04, 3.52]


def test_notes_keep_their_times_when_the_beats_are_uneven():
    edit = make_edit(UNEVEN, kinds=("cut", "flash", "whip"))
    edit.shots()[0].effects = [Zoom(start=0.13, end=0.61)]
    edit.overlays = [TextOverlay(start=0.3, end=1.0, text="hi"),
                     TextOverlay(start=1.0, end=2.0, text="a b", words=[Word(text="a", start=1.11, end=1.3),
                                                                       Word(text="b", start=1.57, end=2.0)])]
    file = Reader(midi.to_midi(edit, "my edit"))
    assert file.name == "my edit" and list(file.tracks) == ["cuts", "transitions", "effects", "text", "drops"]
    assert file.times("cuts") == pytest.approx([0.77], abs=1e-3)
    assert file.times("transitions") == pytest.approx([1.31, 2.6], abs=1e-3)
    assert [pitch for _, _, pitch in file.tracks["transitions"]] == [midi.TRANSITIONS["flash"], midi.TRANSITION]
    ((start, stop, _),) = file.tracks["effects"]
    assert (file.seconds(start), file.seconds(stop)) == pytest.approx((0.13, 0.61), abs=1e-3)
    assert file.times("text") == pytest.approx([0.3, 1.11, 1.57], abs=1e-3)
    assert file.times("drops") == pytest.approx([1.31], abs=1e-3)


def test_every_beat_is_a_quarter_note():
    file = Reader(midi.to_midi(make_edit(UNEVEN)))
    assert [file.seconds((i + 1) * file.division) for i in range(len(UNEVEN))] == pytest.approx(UNEVEN, abs=1e-5)


@pytest.mark.parametrize("first_downbeat, signatures", [
    (0, [(0, 1, 4), (1, 4, 4)]), (1, [(0, 2, 4), (2, 4, 4)]), (3, [(0, 4, 4)]),
])
def test_bars_start_on_the_downbeats(first_downbeat, signatures):
    """The video starts one beat before the first beat that was found."""
    file = Reader(midi.to_midi(make_edit(UNEVEN, downbeats=UNEVEN[first_downbeat::4])))
    assert [(tick / file.division, a, b) for tick, a, b in file.signatures] == signatures


def test_a_first_beat_soon_after_the_start_becomes_the_start():
    """Otherwise the first beat would last 0.05 s, a tempo of 1200."""
    beats = [0.05, 0.55, 1.05, 1.55]
    file = Reader(midi.to_midi(make_edit(beats, downbeats=[0.55])))
    assert file.seconds(file.division) == pytest.approx(0.55, abs=1e-5) and file.signatures[0][1] == 1
    assert file.times("cuts")[0] == pytest.approx(0.77, abs=1e-3)


def test_a_gap_in_the_beats_is_filled():
    file = Reader(midi.to_midi(make_edit([0.5, 1.0, 1.5, 9.5, 10.0], end=12.0)))
    assert {tempo for _, tempo in file.tempi} == {500_000}  # 16 beats of 0.5 s, not one of 8 s


def test_tempo_stays_within_what_music_programs_accept():
    file = Reader(midi.to_midi(make_edit([0.0, 0.001, 0.5, 0.502, 1.0, 1.5])))
    assert all(midi.TEMPO_LIMITS[0] <= 6e7 / tempo <= midi.TEMPO_LIMITS[1] for _, tempo in file.tempi)
    assert file.times("cuts") == pytest.approx([0.77, 1.31, 2.6], abs=1e-3)


@pytest.mark.parametrize("offset", [0.0, 0.05, 0.3, 0.46, 0.8])
def test_steady_gives_one_tempo_and_keeps_the_times(offset):
    """Beats of 0.5 s with up to 0.04 s of error, one of them not found and one downbeat wrong."""
    error = [0.04, -0.02, 0.01, -0.03, 0.0, 0.02, -0.02, 0.02, -0.01, 0.01, -0.02]
    beats = [offset + 0.5 * i + e for i, e in enumerate(error) if i != 4]
    edit = make_edit(beats, downbeats=[beats[1], beats[4], beats[6], beats[8]], end=7.0)  # beats 1, 5, (7) and 9
    file = Reader(midi.to_midi(edit, steady=True))
    *first, (tick, tempo) = file.tempi
    assert tempo == pytest.approx(500_000, rel=0.01) and len(first) <= 1 and tick <= 2 * file.division
    assert file.times("cuts") == pytest.approx([0.77, 1.31, 2.6], abs=1e-3)
    bar = file.signatures[-1][0]
    assert (file.seconds(bar) - offset - 0.5 + 1.0) % 2.0 - 1.0 == pytest.approx(0.0, abs=0.015)
    assert len(Reader(midi.to_midi(edit)).tempi) > 5


@pytest.mark.parametrize("bpms, each", [((140, 120), 30), ((128, 100), 30), ((140, 80), 10), ((100, 140), 30)])
def test_steady_works_when_the_song_changes_pace(bpms, each):
    """When a song slows down, the steady grid that fits it best starts before the video."""
    beats = [0.05]
    for bpm in bpms:
        beats += [beats[-1] + 60.0 / bpm * k for k in range(1, each + 1)]
    edit = make_edit(beats, downbeats=beats[::4], end=beats[-1])
    file = Reader(midi.to_midi(edit, steady=True))
    assert len(file.tempi) <= 2 and 60e6 / file.tempi[-1][1] == pytest.approx(midi.steady_bpm(edit), abs=0.01)
    assert min(bpms) < midi.steady_bpm(edit) < max(bpms)
    assert file.times("cuts") == pytest.approx([0.77, 1.31, 2.6], abs=1e-3)


def test_the_same_sound_at_the_same_moment_is_one_note():
    edit = make_edit()
    edit.overlays = [TextOverlay(start=0.5, end=1.0, text="a"), TextOverlay(start=0.5, end=2.0, text="b")]
    edit.shots()[0].effects = [Zoom(start=0.1, end=0.7), Zoom(start=0.1, end=0.3)]
    assert len(midi.midi_notes(edit)["text"]) == 1
    assert [note.end for note in midi.midi_notes(edit)["effects"]] == [0.7]


def test_bars_have_the_meter_of_the_music():
    edit = make_edit(UNEVEN, downbeats=UNEVEN[1::3])
    edit.music.meter = 3
    assert [(tick / 960, a, b) for tick, a, b in Reader(midi.to_midi(edit)).signatures] == [(0, 2, 4), (2, 3, 4)]


@pytest.mark.parametrize("bpm, tempo", [(None, 500_000), (100.0, 600_000), (5000.0, 62_500), (5.0, 3_000_000)])
def test_without_beats_the_tempo_is_steady(bpm, tempo):
    file = Reader(midi.to_midi(make_edit(bpm=bpm)))
    assert file.tempi == [(0, tempo)] and file.signatures == [(0, 4, 4)]
    assert file.times("cuts") == pytest.approx([0.77, 1.31, 2.6], abs=tempo / 1e6 / file.division)  # one tick


def test_camera_moves_are_not_decisions_of_the_edit():
    edit = make_edit()
    edit.shots()[0].effects = [Pan(start=0.1, end=0.5, params={"source": "camera"})]
    assert "effects" not in midi.midi_notes(edit)


def test_a_sound_stops_before_it_starts_again():
    edit = make_edit()
    edit.shots()[0].effects = [Zoom(start=0.0, end=0.7), Zoom(start=0.3, end=0.5), Zoom(start=0.3, end=0.6)]
    file = Reader(midi.to_midi(edit))  # the reader refuses a sound that is still on
    assert [(round(file.seconds(a), 2), round(file.seconds(b), 2)) for a, b, _ in file.tracks["effects"]] == \
        [(0.0, 0.3), (0.3, 0.6)]


def test_markers_name_sections_and_drops():
    edit = make_edit(UNEVEN)
    edit.timeline.sections.append(Section(role="drop", start=1.31, end=4.0))
    file = Reader(midi.to_midi(edit))
    assert [(round(file.seconds(tick), 2), name) for tick, name in file.markers] == \
        [(0.0, "hook"), (1.31, "drop"), (1.31, "the drop")]


@pytest.mark.parametrize("value, data", [
    (0, b"\x00"), (0x7F, b"\x7f"), (0x80, b"\x81\x00"), (0x3FFF, b"\xff\x7f"), (0x4000, b"\x81\x80\x00"),
    (0x0FFFFFFF, b"\xff\xff\xff\x7f"),
])
def test_variable_length_numbers(value, data):
    """The examples of the MIDI file specification."""
    assert midi._variable(value) == data


def test_every_kind_of_effect_and_transition_has_a_sound():
    from typing import get_args

    from editast.ast.nodes import EFFECT_TYPES, TransitionKind

    assert set(midi.EFFECTS) == set(EFFECT_TYPES) and set(midi.TRANSITIONS) <= set(get_args(TransitionKind))
    assert len(set(midi.EFFECTS.values())) == len(EFFECT_TYPES)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name[:19])
def test_real_edits(path):
    edit = Edit.load(path)
    for file in (Reader(midi.to_midi(edit, steady=True)), Reader(midi.to_midi(edit))):
        for name, notes in midi.midi_notes(edit).items():
            times = file.times(name)
            assert len(times) == len(notes), name
            assert all(min(abs(note.start - t) for t in times) < 1e-3 for note in notes), name
    first = file.signatures[-1][0]  # tick of the first full bar
    bars = [file.seconds(first + 4 * k * file.division) for k in range(80)]
    half_a_beat = 30.0 / edit.music.bpm  # a first beat before this is moved to the start
    assert all(min(abs(time - bar) for bar in bars) < 0.06 for time in edit.music.downbeats if time > half_a_beat)
    assert sum(time > half_a_beat for time in edit.music.downbeats) >= 5


def unwrapped(text: str) -> str:
    """Console output without the line breaks that a narrow terminal adds."""
    return re.sub(r"\s+", "", text)


def test_cli(tmp_path, capsys):
    file = make_edit(UNEVEN).save(tmp_path / "клип.edit.json")
    assert main(["midi", str(file)]) == 0
    captured = capsys.readouterr()
    assert "клип.mid" in unwrapped(captured.out) and "cuts(3),drops(1)" in unwrapped(captured.err)
    assert Reader((tmp_path / "клип.mid").read_bytes()).name == "????"
    assert main(["midi", str(make_edit().save(tmp_path / "b.edit.json")), "-o", str(tmp_path / "new" / "b.mid")]) == 0
    assert "hasnobeats" in unwrapped(capsys.readouterr().err) and (tmp_path / "new" / "b.mid").is_file()
    assert main(["midi", str(file), "--steady", "-o", str(tmp_path / "steady.mid")]) == 0
    assert len(Reader((tmp_path / "steady.mid").read_bytes()).tempi) <= 2
    assert "steadytempo:" in unwrapped(capsys.readouterr().err)


def test_cli_errors(tmp_path, capsys):
    file = make_edit().save(tmp_path / "a.edit.json")
    empty = Edit(media=MediaInfo(duration=2.0)).save(tmp_path / "empty.edit.json")
    before = file.read_bytes()
    for args, message in (([str(file), "-o", str(file)], "choose another output path"), ([str(empty)], "no shots"),
                          ([str(tmp_path / "missing.json")], "missing.json")):
        assert main(["midi", *args]) == 1
        assert unwrapped(message) in unwrapped(capsys.readouterr().err)
    assert file.read_bytes() == before
