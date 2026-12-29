"""Export an Edit AST as a MIDI file, to write music that fits the edit.

Composers who score to picture first build a tempo map and put markers on the cuts. The AST already
holds both, so every music program that opens MIDI files can start from it:

* the tempo follows the beats of the edit one by one, or is from the first beat on the steady tempo
  that fits them best (``steady=True``), and the bars start on its downbeats;
* markers name the sections and the drops;
* every decision is a note on the General MIDI drum channel, on one track per kind of decision:
  ``cuts``, ``transitions``, ``effects`` (as long as the effect lasts), ``text`` and ``drops``.

Press play to hear the rhythm of the edit, then write your own track on top. The notes are where the
decisions are, to within a millisecond, whatever the tempo does.

A MIDI file starts on a beat, but a video rarely does. When the first beat comes less than half a beat
after the start, the grid begins at the start instead and that beat is a little longer. Otherwise the
time before it is divided into beats, as is a longer gap between beats. This bends the tempo there and
never moves a note. An edit without beats gets 120 BPM (or its own tempo, if it has one).

Moves of the filming camera are left out: they are not decisions of the edit.
"""

from __future__ import annotations

import bisect
import struct
from collections import Counter
from itertools import accumulate
from statistics import linear_regression, median
from typing import NamedTuple, Optional

from editast.ast.nodes import Edit

__all__ = ["to_midi", "midi_notes", "steady_bpm", "Note", "TEMPO_LIMITS"]

TICKS = 960  # per quarter note: half a millisecond at 120 BPM
TEMPO_LIMITS = (20.0, 960.0)  # BPM; about what music programs accept
HIT = 0.06  # s, length of a note for something that happens at one moment
DRUMS = 9  # channel 10, counted from 0

# General MIDI drum sounds.
CUT, DROP, WORD, TEXT = 36, 57, 42, 46  # bass drum, crash 2, closed and open hi-hat
TRANSITIONS = {"flash": 49, "fade_black": 59, "fade_white": 59, "dissolve": 59}  # crash, ride
TRANSITION = 38  # snare, for all the others: whip, zoom, spin ...
EFFECTS = {"zoom": 45, "pan": 47, "rotate": 48, "shake": 54, "speed": 50, "freeze": 37, "flash": 55, "blur": 51,
           "invert": 56, "rgb_split": 39}


class Note(NamedTuple):
    start: float  # s
    end: float
    pitch: int  # General MIDI drum sound


def midi_notes(edit: Edit) -> dict[str, list[Note]]:
    """The decisions of ``edit`` as notes, by track. Tracks without notes are left out.

    Decisions that make the same sound at the same moment are one note, as long as the longest.
    """
    tracks: dict[str, list[Note]] = {name: [] for name in ("cuts", "transitions", "effects", "text", "drops")}
    between = {t.to_shot: t for t in edit.transitions() if t.from_shot and t.to_shot}
    for shot in edit.shots()[1:]:
        transition = between.get(shot.id)
        if transition is None or transition.kind == "cut":
            tracks["cuts"].append(Note(shot.start, shot.start + HIT, CUT))
        else:  # it hits in the middle, where the shots change
            pitch = TRANSITIONS.get(transition.kind, TRANSITION)
            tracks["transitions"].append(Note(transition.time, max(transition.end, transition.time + HIT), pitch))
    for _, effect in edit.effects():
        if effect.params.get("source") != "camera":
            tracks["effects"].append(Note(effect.start, max(effect.end, effect.start + HIT), EFFECTS[effect.type]))
    for overlay in edit.overlays:
        if overlay.words:
            tracks["text"] += [Note(word.start, word.start + HIT, WORD) for word in overlay.words]
        else:
            tracks["text"].append(Note(overlay.start, overlay.start + HIT, TEXT))
    if edit.music is not None:
        tracks["drops"] = [Note(drop.time, drop.time + HIT, DROP) for drop in edit.music.drops]
    return {name: sorted({(note.start, note.pitch): note for note in sorted(notes)}.values())
            for name, notes in tracks.items() if notes}


def steady_bpm(edit: Edit) -> float:
    """The tempo of ``to_midi(edit, steady=True)`` from the first beat on."""
    return 60.0 / _Grid(edit, steady=True).period


# --------------------------------------------------------------------------- time


class _Grid:
    """Converts seconds to ticks: every beat of the edit (``steady``: the even beats closest to them) is a quarter note."""

    def __init__(self, edit: Edit, steady: bool = False) -> None:
        music = edit.music
        beats = _usable_beats(music.beats) if music is not None else []
        self.period = median(b - a for a, b in zip(beats, beats[1:])) if len(beats) > 1 else \
            60.0 / (music.bpm if music is not None and music.bpm else 120.0)
        low, high = TEMPO_LIMITS
        self.period = min(max(self.period, 60.0 / high), 60.0 / low)
        if steady and len(beats) > 2:
            beats, self.period = _even_beats(beats, self.period)
        self.times, self.ticks = [0.0], [0]
        for i, time in enumerate(beats):
            quarters = round((time - self.times[-1]) / self.period)  # more than one: beats were not found here
            if i or quarters:
                self.times.append(time)
                self.ticks.append(self.ticks[-1] + max(quarters, 1) * TICKS)
        self.times.append(self.times[-1] + self.period)  # from here on, the usual tempo
        self.ticks.append(self.ticks[-1] + TICKS)
        self.meter = min(max(1, music.meter), 32) if music is not None else 4  # quarter notes per bar
        downbeats = music.downbeats if music is not None and beats else []
        first_bar = Counter(round(self.tick(time) / TICKS) % self.meter for time in downbeats).most_common(1)
        self.pickup = first_bar[0][0] if first_bar else 0  # quarter notes before the first full bar

    def tick(self, time: float) -> int:
        i = min(max(bisect.bisect_right(self.times, time) - 1, 0), len(self.times) - 2)
        t0, t1, k0, k1 = self.times[i], self.times[i + 1], self.ticks[i], self.ticks[i + 1]
        return max(0, round(k0 + (time - t0) / (t1 - t0) * (k1 - k0)))

    def tempos(self) -> list[tuple[int, int]]:
        """``(tick, microseconds per quarter note)`` wherever the tempo changes."""
        out: list[tuple[int, int]] = []
        for t0, t1, k0, k1 in zip(self.times, self.times[1:], self.ticks, self.ticks[1:]):
            tempo = round(1e6 * (t1 - t0) * TICKS / (k1 - k0))
            if not out or out[-1][1] != tempo:
                out.append((k0, tempo))
        return out


def _usable_beats(beats: list[float]) -> list[float]:
    """The beats in order, without any that would make the tempo jump beyond :data:`TEMPO_LIMITS`."""
    out: list[float] = []
    for time in sorted(b for b in beats if b >= 0):
        if not out or time - out[-1] >= 60.0 / TEMPO_LIMITS[1]:
            out.append(time)
    return out


def _even_beats(beats: list[float], period: float) -> tuple[list[float], float]:
    """The evenly spaced beats that fit ``beats``, about ``period`` seconds apart, best, and their exact distance.

    When a song slows down, the first of them would come before the start of the video: they are left out.
    """
    numbers = list(accumulate((max(1, round((b - a) / period)) for a, b in zip(beats, beats[1:])), initial=0))
    slope, start = linear_regression(numbers, beats)
    return [time for n in range(numbers[-1] + 1) if (time := start + slope * n) >= 0], slope


# --------------------------------------------------------------------------- file


def to_midi(edit: Edit, title: str = "", steady: bool = False) -> bytes:
    """``edit`` as a standard MIDI file (format 1). Raises ``ValueError`` for an edit without shots.

    ``steady`` gives it one tempo from the first beat on instead of one that follows every beat:
    easier to play and to loop to, but the grid is only near the beats of the edit. The time before
    the first beat still has a tempo of its own, at the start of the file. The notes keep their times.
    """
    if not edit.shots():
        raise ValueError("the edit has no shots to export")
    grid = _Grid(edit, steady)
    head = [(0, _meta(0x03, _latin(title or "edit")))]
    if grid.pickup:
        head += [(0, _signature(grid.pickup)), (grid.pickup * TICKS, _signature(grid.meter))]
    else:
        head.append((0, _signature(grid.meter)))
    head += [(tick, _meta(0x51, tempo.to_bytes(3, "big"))) for tick, tempo in grid.tempos()]
    head += [(grid.tick(section.start), _meta(0x06, _latin(section.role))) for section in edit.timeline.sections]
    if edit.music is not None:
        head += [(grid.tick(drop.time), _meta(0x06, b"the drop")) for drop in edit.music.drops]
    tracks = [_track(head)]
    for name, notes in midi_notes(edit).items():
        tracks.append(_track([(0, _meta(0x03, _latin(name))), *_note_events(notes, grid)]))
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), TICKS) + b"".join(tracks)


def _note_events(notes: list[Note], grid: _Grid) -> list[tuple[int, bytes]]:
    events: list[tuple[int, bytes]] = []
    spans: dict[int, list[list[int]]] = {}
    for note in notes:
        start, end = grid.tick(note.start), grid.tick(note.end)
        same = spans.setdefault(note.pitch, [])
        if same and same[-1][1] > start:  # a sound that is still on has to stop before it can start again
            same[-1][1] = start
        same.append([start, max(end, start + 1)])
    for pitch, played in spans.items():
        for start, end in played:
            if end > start:
                events += [(start, bytes((0x90 | DRUMS, pitch, 100))), (end, bytes((0x80 | DRUMS, pitch, 0)))]
    return events


def _track(events: list[tuple[int, bytes]]) -> bytes:
    data, now = b"", 0
    # Notes that end go before notes that start at the same tick.
    for tick, event in sorted(events, key=lambda e: (e[0], e[1][0] >> 4 == 9)):
        data += _variable(tick - now) + event
        now = tick
    data += b"\x00" + _meta(0x2F, b"")
    return b"MTrk" + struct.pack(">I", len(data)) + data


def _variable(value: int) -> bytes:
    """MIDI's variable-length number: 7 bits per byte, all but the last byte have the top bit set."""
    out = [value & 0x7F]
    while value := value >> 7:
        out.append(0x80 | value & 0x7F)
    return bytes(reversed(out))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes((0xFF, kind)) + _variable(len(data)) + data


def _signature(quarters: int) -> bytes:
    """Time signature ``quarters``/4 (the last two bytes are the usual metronome settings)."""
    return _meta(0x58, bytes((quarters, 2, 24, 8)))


def _latin(text: Optional[str]) -> bytes:
    """MIDI has no rule for other letters, so they become ``?``."""
    return (text or "").encode("latin-1", "replace")
