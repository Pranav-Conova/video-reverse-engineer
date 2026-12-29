"""X-ray videos: the panel follows the video, names what happens, and copes with bare edits."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from editast import xray
from editast.ast.nodes import (
    Drop, Edit, Flash, Freeze, MediaInfo, Music, Pan, Pattern, Section, Shake, Shot, Speed, TextOverlay, Timeline,
    Transition, Zoom,
)
from editast.cli import CliError, _video_of, main
from editast.media import VideoWriter, probe, read_video, write_wav

FPS = 20
COLORS = {"A": (200, 40, 40), "B": (40, 180, 40), "C": (50, 60, 220)}
CLIPS = "ABCA"  # one shot of 0.5 s each
SIZE = (270, 480)


def make_edit(source: str = "", duration: float = 2.0) -> Edit:
    kinds = {1: "cut", 2: "flash", 3: "whip"}
    items: list = []
    for i, group in enumerate(CLIPS):
        start = 0.5 * i
        if i:
            items.append(Transition(id=f"t{i}", start=start, end=start, kind=kinds[i], on_beat=i != 3))
        items.append(Shot(id=f"s{i + 1}", index=i, start=start, end=start + 0.5, source_group=group))
    items[2].effects = [Zoom(start=0.6, end=0.9, scale_from=1.0, scale_to=1.3)]
    sections = [Section(role="hook", start=0.0, end=1.0, items=items[:3]),
                Section(role="drop", start=1.0, end=2.0, items=items[3:])]
    return Edit(
        media=MediaInfo(source=source, duration=duration, fps=FPS, analysis_fps=FPS, width=90, height=160),
        music=Music(bpm=120.0, beats=[0.0, 0.5, 1.0, 1.5], downbeats=[0.0], drops=[Drop(time=1.0)]),
        timeline=Timeline(sections=sections),
        overlays=[TextOverlay(start=0.2, end=0.8, text="POV: 区 you")],
        patterns=[Pattern(rule="cut_every_n_beats", description="Cuts every beat.", start=1.0, end=2.0),
                  Pattern(rule="pacing_accelerates_at_drop", description="Faster at the drop.")],
    )


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> Path:
    """Two seconds: one flat colour per shot, with sound."""
    folder = tmp_path_factory.mktemp("xray")
    sound = write_wav(folder / "tone.wav", 0.2 * np.sin(np.arange(2 * 22050) / 10.0), 22050)
    with VideoWriter(folder / "clip.mp4", 90, 160, FPS, audio_path=sound) as writer:
        for group in CLIPS:
            for _ in range(FPS // 2):
                writer.write(np.full((160, 90, 3), COLORS[group], np.uint8))
    return folder / "clip.mp4"


def near(color, expected, tolerance: int = 25) -> bool:
    return bool(np.abs(np.asarray(color, int) - np.asarray(expected, int)).max() <= tolerance)


def panel_of(edit: Edit, size=SIZE) -> xray._Panel:
    panel = xray._Panel(edit, size, 90 / 160)
    for _, shot in panel.tile_times():
        color = COLORS.get(edit.shots()[shot].source_group or "", (90, 90, 90))
        panel.add_tile(shot, np.full((panel.tile[1], panel.tile[0], 3), color, np.uint8))
    return panel


# --------------------------------------------------------------------------- the video


def test_picture_and_panel_change_on_the_same_frame(video):
    """The strip at the playhead shows the clip on screen, bright; its neighbours are dimmed."""
    edit = make_edit()
    panel = xray._Panel(edit, SIZE, 90 / 160)
    top = SIZE[1] - panel.height
    y0, y1 = panel.rows["clips"]
    frames = [f.copy() for f in xray.xray_frames(edit, video, SIZE)]
    assert len(frames) == 2 * FPS and frames[0].shape == (SIZE[1], SIZE[0], 3)
    for n, frame in enumerate(frames):
        i, k = divmod(n, FPS // 2)
        assert near(frame[top // 2, SIZE[0] // 2], COLORS[CLIPS[i]]), n
        left, right = (frame[top + (y0 + y1) // 2, panel.head + dx] for dx in (-6, 6))
        if k == 0:  # the first frame of a shot: the shot before it has just passed the playhead
            assert near(right, COLORS[CLIPS[i]]), n
            assert i == 0 or near(left, 0.45 * np.array(COLORS[CLIPS[i - 1]])), n
        elif k == FPS // 2 - 1:  # its last frame: the next shot is about to reach the playhead
            assert near(left, COLORS[CLIPS[i]]), n
            assert i == len(CLIPS) - 1 or near(right, 0.45 * np.array(COLORS[CLIPS[i + 1]])), n


def test_only_the_analysed_part_is_shown(video):
    edit = make_edit(duration=1.0)
    edit.timeline.sections.pop()
    assert sum(1 for _ in xray.xray_frames(edit, video, SIZE)) == FPS


def test_a_video_that_ends_before_the_edit(video):
    edit = make_edit(duration=3.0)
    edit.shots()[-1].end = 3.0
    assert sum(1 for _ in xray.xray_frames(edit, video, SIZE)) == 2 * FPS


@pytest.mark.parametrize("given, video_size, expected", [
    (None, (720, 1280), (1080, 1920)), (None, (1280, 720), (1920, 1080)), (None, (800, 800), (1080, 1920)),
    ((541, 961), (720, 1280), (540, 960)),
])
def test_canvas_size(given, video_size, expected):
    assert xray.canvas_size(*video_size, given) == expected


# --------------------------------------------------------------------------- the panel


def test_names_what_happens_and_holds_it_long_enough_to_read():
    panel = panel_of(make_edit())
    assert panel.happening(0.3) == ("", "")
    assert panel.happening(0.5) == ("cut", "")
    assert panel.happening(0.7) == ("cut", "zoom in")
    assert panel.happening(1.0) == ("flash transition", "zoom in")  # the zoom started 0.4 s ago
    assert panel.happening(1.44)[0] == "flash transition" and panel.happening(1.5)[0] == "whip transition"


def test_effect_and_transition_names():
    span = {"start": 0.0, "end": 1.0}
    assert [xray._effect_name(e) for e in (
        Zoom(**span, scale_from=1.2, scale_to=1.0), Speed(**span, rate_from=0.5, rate_to=0.5),
        Speed(**span, rate_from=2.0, rate_to=2.0), Speed(**span, rate_from=0.5, rate_to=2.0), Freeze(**span),
        Pan(**span, dx=0.2, params={"source": "camera"}), Shake(**span),
    )] == ["zoom out", "slow motion 0.5x", "speed up 2x", "speed ramp", "freeze", "camera pan", "shake"]
    assert xray._cut_name("fade_black") == "fade through black" and xray._cut_name("unknown") == "transition"


def test_rules_are_shown_while_they_apply():
    edit = make_edit()
    edit.timeline.sections[-1].end = edit.shots()[-1].end = edit.media.duration = 20.0
    edit.patterns[0].end = 20.0
    panel = panel_of(edit)
    assert panel.rule_at(0.5) == ""  # both rules are about the drop
    assert {panel.rule_at(t) for t in (2.0, 6.0, 10.0, 14.0)} == {"Cuts every beat.", "Faster at the drop."}


def test_a_shot_change_without_a_transition_is_a_hard_cut():
    edit = make_edit()
    for section in edit.timeline.sections:
        section.items = edit_shots = [i for i in section.items if isinstance(i, Shot)]
        assert edit_shots
    assert [(c.kind, c.time) for c in panel_of(edit).cuts] == [("cut", 0.5), ("cut", 1.0), ("cut", 1.5)]


def test_fades_at_the_ends_are_not_shot_changes():
    edit = make_edit()
    edit.timeline.sections[0].items.insert(0, Transition(start=0.0, end=0.2, kind="fade_black"))
    edit.timeline.sections[-1].items.append(Transition(start=1.8, end=2.0, kind="fade_black"))
    assert [c.kind for c in panel_of(edit).cuts] == ["cut", "flash", "whip"]


def test_letters_of_the_clip_on_screen_light_up():
    """Clip A is on screen at the start and returns in shot 4: its letter lights up there, B's does not."""
    panel = panel_of(make_edit())
    image, t = panel.draw(0.25), 0.25
    y = panel.rows["clips"][0] + 3
    for i, group in enumerate(CLIPS):
        x = panel.left + round(panel._x(0.5 * i, t)) + 4
        if i:  # shot 1 is on screen: its frame is drawn over this corner
            assert near(image[y, x], xray.PLAYHEAD, 10) == (group == "A"), group


def test_bare_edit_leaves_out_empty_lanes():
    full = panel_of(make_edit())
    bare = Edit(media=MediaInfo(duration=1.0), timeline=Timeline(sections=[Section(items=[Shot(start=0.0, end=1.0)])]))
    panel = panel_of(bare)
    assert set(panel.rows) == {"head", "now", "clips", "whole"} and panel.height < full.height
    assert panel.draw(0.5).shape == (panel.height, SIZE[0], 3)


@pytest.mark.parametrize("size", [(270, 480), (480, 270), (240, 240)])
def test_every_moment_can_be_drawn(size):
    edit = make_edit()
    edit.overlays.append(TextOverlay(start=0.1, end=1.9, text=None))
    panel = panel_of(edit, size)
    for t in np.linspace(0.0, 2.2, 45):
        assert panel.draw(float(t)).shape == (panel.height, size[0], 3)
    assert panel.height <= size[1] // 2


def test_text_helpers():
    assert xray._ascii("区 POV:\n 'x' ") == "POV: 'x'" and xray._ascii(None) == ""
    wide = xray._measure("zoom in", 12)[2]
    assert xray._first_words("zoom in", 12, wide) == "zoom in" and xray._first_words("zoom in", 12, wide - 1) == "zoom"
    assert xray._fit("THEY QUIT ON ME", 12, xray._measure("THEY QUIT..", 12)[2]) == "THEY QUIT.."
    assert xray._fit("THEY", 12, 5) == ""
    lines = xray._wrap("one two three four", 12, xray._measure("one two", 12)[2] + 1, 2)
    assert lines[0] == "one two" and len(lines) == 2


def test_spans_are_stacked_and_limited():
    rows, more = xray._stack([(0.0, 1.0, "a"), (0.5, 1.5, "b"), (1.0, 2.0, "c"), (0.6, 0.7, "d")], limit=2)
    assert more == [(0.6, 0.7, "d")] and [[name for _, _, name in row] for row in rows] == [["a", "c"], ["b"]]


def test_what_does_not_fit_is_counted_not_hidden():
    edit = make_edit()
    edit.shots()[0].effects = [Zoom(start=0.1 * k, end=0.5, scale_to=1.0 + (-0.1) ** k) for k in range(5)]
    edit.shots()[0].effects[4] = Flash(start=0.4, end=0.5)
    panel = panel_of(edit)
    assert sum(map(len, panel.effects)) + len(panel.more_effects) == len(edit.effects())
    assert len(panel.more_effects) == 2 and panel.not_drawn(panel.more_effects, 0.45) == 2
    assert panel.not_drawn(panel.more_effects, 60.0) == 0
    assert "flash" in panel.happening(0.45)[1]  # it has no bar, but the headline names it
    y0, y1 = panel.rows["effects"]
    label = np.s_[y0:y1, :panel.left - panel.margin]
    assert not np.array_equal(panel.draw(0.45)[label], panel.draw(60.0)[label])


def test_names_that_do_not_fit_are_counted():
    names = "zoom in, pan, rotate"
    assert xray._names(names, 10, 10_000) == names and xray._names("", 10, 100) == ""
    room = xray._measure("zoom in, pan, +1", 10)[2]
    assert xray._names(names, 10, room) == "zoom in, pan, +1" and xray._names(names, 10, 1) == ""


@pytest.mark.parametrize("source", ["//server/share/x.mp4", "\\\\server\\share\\x.mp4", "\\??\\UNC\\server\\x.mp4",
                                    "/??/UNC/server/x.mp4"])
def test_network_paths_in_an_edit_are_not_opened(source, monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda self: pytest.fail(f"asked the network for {self}"))
    with pytest.raises(CliError, match="--video"):
        _video_of(make_edit(source=source), None)


# --------------------------------------------------------------------------- command line


def unwrapped(text: str) -> str:
    """Console output without the line breaks that a narrow terminal adds."""
    return re.sub(r"\s+", "", text)


def test_cli_writes_a_video_with_sound(video, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    file = make_edit(source=str(video)).save(tmp_path / "clip.edit.json")  # finds the video by itself
    assert main(["xray", str(file), "--size", "271x480"]) == 0
    out = tmp_path / "out" / "clip.xray.mp4"
    info = probe(out)
    assert (info.width, info.height, info.has_audio) == (270, 480, True) and abs(info.duration - 2.0) < 0.15
    assert len(read_video(out)) == 2 * FPS
    captured = capsys.readouterr()
    assert "clip.xray.mp4" in unwrapped(captured.out) and "100%" in captured.err


def test_cli_errors(video, tmp_path, capsys):
    file = make_edit(source="https://example.com/v").save(tmp_path / "a.edit.json")
    empty = Edit(media=MediaInfo(duration=2.0)).save(tmp_path / "empty.edit.json")
    text = tmp_path / "notes.mp4"
    text.write_text("not a video", encoding="utf-8")
    before = video.read_bytes()
    for args, message in (
        ([str(file)], "--video"),
        ([str(file), "--video", str(tmp_path / "missing.mp4")], "no such video file"),
        ([str(file), "--video", str(video), "-o", str(video)], "choose another output path"),
        ([str(file), "--video", str(video), "-o", str(tmp_path / "x.gif")], "must end in .mp4"),
        ([str(file), "--video", str(video), "--size", "100x100"], "at least 240 px"),
        ([str(file), "--video", str(text), "-o", str(tmp_path / "x.mp4")], "notes.mp4"),
        ([str(empty), "--video", str(video), "-o", str(tmp_path / "x.mp4")], "no shots"),
    ):
        assert main(["xray", *args]) == 1
        captured = capsys.readouterr()
        assert unwrapped(message) in unwrapped(captured.err), captured.err
        assert "Traceback" not in captured.err
    assert video.read_bytes() == before and not (tmp_path / "x.mp4").exists()


def test_cli_warns_when_the_lengths_differ(video, tmp_path, capsys):
    edit = make_edit(source=str(video), duration=1.0)
    edit.timeline.sections.pop()
    assert main(["xray", str(edit.save(tmp_path / "a.edit.json")), "-o", str(tmp_path / "x.mp4"), "--size", "270x480"]) == 0
    assert "onlyapartwasanalysed" in unwrapped(capsys.readouterr().err)
