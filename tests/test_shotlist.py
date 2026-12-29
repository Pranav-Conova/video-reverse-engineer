"""Tests for the shot list (editast.shotlist, its page and ``editast shotlist``)."""

import base64
import csv
import io
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from editast.analyzers.motion import analyze_motion
from editast.analyzers.types import ShotSegmentation, ShotSpan
from editast.ast.nodes import (
    Blur, Edit, Flash, Freeze, Invert, Look, MediaInfo, MotionSummary, Pan, RGBSplit, Rotate, Section, Shake, Shot,
    Speed, TextOverlay, Timeline, Transition, Zoom, assign_ids, shot_id,
)
from editast.cli import main
from editast.context import context_from_arrays
from editast.media import VideoWriter
from editast.render import sources
from editast.render.compiler import render_frames, shot_geometry
from editast.render.sources import SyntheticSource, VideoClipSource
from editast.report.shotlist import clip_frames, local_video, shotlist_html
from editast.shotlist import (
    ShotList, _cell, clock, facts, headline, need, notes, seconds, shot_list, summary_lines, to_csv,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FPS = 30.0
STILL = MotionSummary(camera="static")


def _edit(*shots, kinds=(), overlays=(), fps=FPS, **media):
    """An edit of ``shots`` placed one after the other; each shot is a dict of Shot fields plus ``seconds``.

    Effects and overlays are given in seconds from the start of their shot / of the edit.
    """
    items, t = [], 0.0
    for i, fields in enumerate(shots):
        fields = {"seconds": 1.0, "group": None, "effects": [], **fields}
        length, group, effects = fields.pop("seconds"), fields.pop("group"), fields.pop("effects")
        if i:
            kind = kinds[i - 1] if i <= len(kinds) else "cut"
            half = 0.0 if kind == "cut" else 0.2
            items.append(Transition(kind=kind, start=t - half, end=t + half, from_shot=shot_id(i - 1),
                                    to_shot=shot_id(i)))
        moved = [e.model_copy(update={"start": t + e.start, "end": t + e.end}) for e in effects]
        items.append(Shot(index=i, start=t, end=t + length, source_group=group, effects=moved, **fields))
        t += length
    edit = Edit(media=MediaInfo(**{"duration": t, "fps": fps, "analysis_fps": fps, "width": 1080, "height": 1920,
                                   "aspect": "9:16", **media}),
                timeline=Timeline(sections=[Section(start=0.0, end=t, items=items)]), overlays=list(overlays))
    return assign_ids(edit)


def _busy():
    """Three clips with slow motion, a ramp, a speed-up, a freeze, a dissolve, a slide and a flash."""
    return _edit(
        dict(group="A", seconds=1.5, effects=[Speed(start=0.0, end=1.5, kind="slowmo", rate_from=0.4, rate_to=0.4)]),
        dict(group="B", seconds=1.0, effects=[Speed(start=0.2, end=0.7, kind="fast", rate_from=2.5, rate_to=2.5)]),
        dict(group="A", seconds=2.0, effects=[Freeze(start=0.5, end=1.1)]),
        dict(seconds=0.7, effects=[Speed(end=0.7, kind="ramp_down", rate_from=1.0, rate_to=0.3, easing="ease_out")]),
        dict(group="B", seconds=1.3),
        kinds=("dissolve", "flash", "slide", "dissolve"))


class AskedSource:
    """A clip source that notes how many frames the renderer asks for."""

    def prepare(self, edit, size, fps):
        self.asked = {}

    def frames_for_shot(self, shot, n_source_frames, size):
        self.asked[shot.index] = n_source_frames
        return np.zeros((n_source_frames, size[1], size[0], 3), np.uint8)


def _asked(edit):
    source = AskedSource()
    for _ in render_frames(edit, source, size=(32, 32)):
        pass
    return source.asked


def _shots(edit):
    return shot_list(edit).shots


def _facts(edit, clip=0):
    return dict(facts(shot_list(edit).clips[clip]))


# --------------------------------------------------------------------------- clips and footage


def test_shots_of_a_group_share_a_clip_in_order_of_first_use():
    shots = shot_list(_edit(dict(group="B"), dict(), dict(group="A"), dict(group="B"), dict()))
    assert [[s.number for s in c.shots] for c in shots.clips] == [[1, 4], [2], [3], [5]]
    assert [c.number for c in shots.clips] == [1, 2, 3, 4]
    assert [s.number for s in shots.shots] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("edit", [_busy, lambda: _edit(dict(), dict(group="A"), dict(group="A"))])
def test_footage_is_what_render_asks_for(edit):
    edit = edit()
    assert {s.number - 1: round(s.footage * FPS, 6) for s in _shots(edit)} == _asked(edit)


def test_footage_by_hand():
    a, b, c = _shots(_edit(dict(seconds=2.0, effects=[Speed(start=0.0, end=2.0, rate_from=0.5, rate_to=0.5)]),
                           dict(seconds=1.0, effects=[Freeze(start=0.25, end=0.75)]),
                           dict(seconds=1.0), kinds=("cut", "dissolve")))
    assert a.footage == pytest.approx(1.0, abs=1.5 / FPS)  # 2 s on screen at half speed
    assert b.footage == pytest.approx(0.5 + 0.2, abs=2.5 / FPS)  # half a second is frozen, 0.2 s more for the dissolve
    assert c.footage == pytest.approx(1.0 + 0.2, abs=1.5 / FPS)


def test_real_edit_asks_for_the_listed_footage():
    edit = Edit.load(EXAMPLES / "demo-car-edit" / "youtube_N-va3tJzyT0.edit.json")
    assert {s.number - 1: round(s.footage * edit.media.analysis_fps, 6) for s in _shots(edit)} == _asked(edit)


def test_files_in_list_order_and_of_the_listed_length_are_enough_for_render(monkeypatch):
    edit = _busy()
    shots = shot_list(edit)
    lengths = {f"{c.number:02d}.mp4": float(seconds(c.footage)[:-2]) for c in shots.clips}
    monkeypatch.setattr(sources, "probe", lambda p: SimpleNamespace(duration=lengths[p.name], has_video=True, width=32,
                                                                    height=32))
    used = []

    def stream(self, clip, start, need, n, size):
        used.append((clip + 1, start))
        return iter([np.zeros((size[1], size[0], 3), np.uint8)] * n)

    monkeypatch.setattr(VideoClipSource, "_stream", stream)
    source = VideoClipSource(list(lengths))
    for _ in render_frames(edit, source, size=(32, 32)):
        pass
    clip_of = {s.number: c.number for c in shots.clips for s in c.shots}
    assert [clip for clip, _ in used] == [clip_of[k] for k in range(1, 6)]
    assert source._inpoints == pytest.approx([c.footage for c in shots.clips])  # no clip had to start again


def test_sum_and_longest_piece():
    clip = shot_list(_edit(dict(group="A", seconds=1.0), dict(group="A", seconds=2.02))).clips[0]
    assert clip.footage == pytest.approx(1.0 + 61 / 30)
    assert need(clip) == "at least 3.1 s in 2 pieces, the longest 2.1 s"  # rounded up, never too short
    assert seconds(2.0) == "2.0 s" and seconds(0.1 + 0.2) == "0.3 s" and seconds(2.0001) == "2.1 s"


# --------------------------------------------------------------------------- slow motion


@pytest.mark.parametrize("fps, rate, camera", [
    (30, 0.4, 120), (30, 0.5, 60), (30, 0.4999, 60), (30, 0.6, 50), (25, 0.5, 50), (24, 0.9, 30), (60, 0.5, 120),
    (29.97, 0.5, 60), (30, 0.125, 240)])
def test_camera_rate_covers_the_slow_motion(fps, rate, camera):
    slow = _shots(_edit(dict(effects=[Speed(start=0.2, end=0.8, rate_from=rate, rate_to=rate)]), fps=fps))[0].slow
    assert (slow.camera_fps, slow.enough) == (camera, True)
    assert slow.rate == pytest.approx(rate)


def test_slow_motion_words():
    def words(rate, fps=30.0, **params):
        return _facts(_edit(dict(effects=[Speed(start=0.0, end=1.0, rate_from=rate, rate_to=rate, params=params)]),
                            fps=fps)).get("Slow motion")

    assert words(0.4) == "about 0.4x. Film at 120 fps to keep it smooth"
    assert words(0.05) == "about 0.05x. Film at 240 fps or more to keep it smooth"
    # 24 pictures a second in a 60 fps video: slow motion, or footage that was filmed at 24 fps
    repeats = {"method": "frame_repeat"}
    assert words(0.4, 60.0, **repeats) == "about 0.4x. Film at 240 fps, unless this is normal 24 to 30 fps footage"
    assert "unless" not in words(0.4, 30.0, **repeats) and "unless" not in words(0.4, 60.0, method="motion")
    assert words(1.0) is None and words(2.0) is None


def test_ramp_and_overlapping_speeds_use_the_slowest_frame():
    ramp = [Speed(start=0.0, end=1.0, kind="ramp_down", rate_from=1.0, rate_to=0.25)]
    assert _shots(_edit(dict(effects=ramp)))[0].slow.camera_fps == 120
    twice = [Speed(start=0.0, end=1.0, rate_from=0.5, rate_to=0.5)] * 2
    assert _shots(_edit(dict(effects=twice)))[0].slow.rate == pytest.approx(0.25)


# --------------------------------------------------------------------------- camera and edit


def test_camera_moves_and_post_effects_are_kept_apart():
    camera = {"source": "camera"}
    effects = [Zoom(scale_to=1.3, digital=False), Zoom(scale_to=1.2), Zoom(scale_to=0.8, digital=True),
               Pan(dx=-0.3, params=camera), Shake(amplitude=0.01), Flash(), Flash(color=(0, 0, 0)), RGBSplit(), Blur(),
               Invert(), Freeze(), Speed(rate_from=2.0, rate_to=2.0)]
    for k, e in enumerate(effects):
        e.start, e.end = 0.01 * k, 1.0
    effects[-2].end = effects[-2].start + 0.5
    shot = _shots(_edit(dict(effects=effects[::-1], motion=MotionSummary(camera="complex"))))[0]  # sorted by start
    assert shot.film == ("zoom in", "pan right")
    assert shot.either == ()  # the second zoom in is said once
    assert shot.edit == ("zoom out", "camera shake", "white flash", "black flash", "RGB split", "blur",
                         "inverted colours", "0.5 s freeze frame", "speed-up to 2x")


def test_moves_of_an_analysed_shot_may_be_filmed_or_added():
    effects = [Pan(end=1.0, dx=0.3), Rotate(end=1.0, angle_to=5.0), Zoom(end=1.0, scale_to=0.8)]
    analysed = _shots(_edit(dict(effects=effects, motion=MotionSummary(camera="complex"))))[0]
    assert (analysed.film, analysed.edit) == ((), ())
    assert analysed.either == ("pan left", "turn clockwise", "zoom out")
    written = _shots(_edit(dict(effects=effects)))[0]  # nothing was measured: render adds these moves
    assert (written.film, written.either) == ((), ())
    assert written.edit == ("picture moves right", "picture turns counter-clockwise", "zoom out")


@pytest.mark.parametrize("velocity, words", [((4.0, 0.0), "pan right"), ((-4.0, 0.0), "pan left"),
                                             ((0.0, 5.0), "tilt down"), ((0.0, -5.0), "tilt up")])
def test_pan_direction_is_the_cameras(velocity, words):
    """A virtual camera moves over a scene; the analyzer measures the picture, the list names the camera's move."""
    edit = _edit(dict(seconds=1.0))
    frames = np.stack(list(render_frames(edit, SyntheticSource(motion={0: velocity}), size=(180, 320))))
    seg = ShotSegmentation(shots=[ShotSpan(0, 0, len(frames))], transitions=[], boundary_score=np.zeros(len(frames)))
    motion = analyze_motion(context_from_arrays(frames, FPS), seg)
    pans = [e for e in motion.effects.by_shot.get(0, []) if e.type == "pan"]
    assert pans and all(e.dx * velocity[0] < 0 or e.dy * velocity[1] < 0 for e in pans)
    assert _shots(_edit(dict(effects=pans, motion=motion.summaries[0])))[0].either == (words,)
    assert _shots(_edit(dict(motion=motion.summaries[0])))[0].either == (words,)  # from the summary alone


def test_diagonal_pans_are_compared_in_the_picture():
    """``dx`` counts in frame widths and ``dy`` in frame heights: 0.1 is a longer way down a vertical video."""
    def words(width, height):
        pan = Pan(end=1.0, dx=-0.3, dy=0.1)
        return _shots(_edit(dict(effects=[pan], motion=STILL), width=width, height=height))[0].either

    assert words(1080, 1920) == ("pan right and tilt up",)
    assert words(1920, 1080) == ("pan right",)


@pytest.mark.parametrize("effect, words", [
    (Zoom(end=1.0, scale_to=1.4), "zoom in"), (Zoom(end=1.0, scale_to=0.7), "zoom out"),
    (Rotate(end=1.0, angle_to=15.0), "turn clockwise"), (Rotate(end=1.0, angle_to=-15.0), "turn counter-clockwise")])
def test_zoom_and_turn_direction(effect, words):
    frames = np.stack(list(render_frames(_edit(dict(effects=[effect])), SyntheticSource(), size=(180, 320))))
    seg = ShotSegmentation(shots=[ShotSpan(0, 0, len(frames))], transitions=[], boundary_score=np.zeros(len(frames)))
    motion = analyze_motion(context_from_arrays(frames, FPS), seg)
    found = [e.model_copy(update={"digital": None} if e.type == "zoom" else {}) for e in motion.effects.by_shot[0]]
    assert _shots(_edit(dict(effects=found, motion=motion.summaries[0])))[0].either == (words,)


def test_note_that_render_adds_the_moves_itself():
    """``render`` also repeats zooms that look filmed: filming them too would double them."""
    claim = "film with a still camera"
    edit = _edit(dict(effects=[Zoom(end=1.0, scale_to=1.3, digital=False)]))
    scale = shot_geometry(edit.shots()[0], FPS, np.arange(30), (180, 320)).scale
    assert scale[-1] / scale[0] == pytest.approx(1.3) and claim in notes(shot_list(edit))[-1]
    edit = _edit(dict(effects=[Pan(end=1.0, dx=0.3, params={"source": "camera"})]))
    assert np.ptp(shot_geometry(edit.shots()[0], FPS, np.arange(30), (180, 320)).tx) == 0
    assert claim not in notes(shot_list(edit))[-1]


def test_moves_without_an_effect_have_to_be_filmed():
    """``render`` only knows effects: a move that is just in the motion summary is not added by it."""
    zooms = dict(motion=MotionSummary(camera="zoom", zoom_ratio=1.2))
    added = dict(motion=MotionSummary(camera="zoom", zoom_ratio=1.2), effects=[Zoom(end=1.0, scale_to=1.2)])
    handheld = dict(motion=MotionSummary(camera="handheld"))
    note = notes(shot_list(_edit(zooms, added, dict(motion=STILL), handheld, dict())))[-1]
    assert "still camera for it, except shots 1, 4: film the moves listed there." in note
    assert "still camera" not in notes(shot_list(_edit(zooms, handheld)))[-1]
    assert notes(shot_list(_edit(added)))[-1].endswith("film with a still camera for it.")


def test_camera_from_the_summary_when_no_move_is_listed():
    def film(camera, effects=(), **summary):
        shot = _shots(_edit(dict(effects=list(effects), motion=MotionSummary(camera=camera, **summary))))[0]
        return shot.film + shot.either

    assert film("static") == ("still camera",)
    assert film("handheld") == ("handheld camera",)
    assert film("handheld", [Shake(end=1.0, amplitude=0.01)]) == ("still camera",)
    assert film("zoom", [Zoom(end=1.0, scale_to=1.2, digital=True)], zoom_ratio=1.2) == ("still camera",)
    assert film("zoom", zoom_ratio=1.2) == ("zoom in",)
    assert film("pan", pan=(-0.06, 0.01)) == ("still camera",)  # too small to ask for
    assert film("complex", pan=(0.3, 0.01)) == ("pan left",)
    assert film("complex") == ("moving camera",)
    assert _shots(_edit(dict()))[0].film == ()  # not measured, so nothing is claimed


# --------------------------------------------------------------------------- text and look


def test_text_places_and_weak_readings():
    def text(words, position, confidence=0.9, bbox=(0.2, 0.4, 0.6, 0.1), end=1.0, role="caption"):
        return TextOverlay(text=words, position=position, confidence=confidence, bbox=bbox, end=end, role=role)

    edit = _edit(dict(), dict(), overlays=[
        text("WAIT FOR IT", "center"), text("sale", "upper", bbox=(0.05, 0.3, 0.3, 0.05)), text(None, "lower"),
        text("AEAEAEAEAE", "bottom"), text("ghost", "top", confidence=0.4), text("@me", "top", role="watermark"),
        text("8YYT503", "center", confidence=0.7, role="label"), text("late", "bottom", end=1.05)])
    first, second = _shots(edit)
    assert first.text == (("middle", "WAIT FOR IT"), ("upper left", "sale"), ("lower third", ""), ("bottom", ""),
                          ("bottom", "late"))
    assert second.text == ()  # 0.05 s of a caption that ends late is not a caption
    assert _facts(edit)["Keep free for text"] == 'middle ("WAIT FOR IT"?); upper left ("sale"?); lower third; bottom'


def test_text_cannot_control_the_terminal():
    edit = _edit(dict(), overlays=[TextOverlay(text="\x1b[31mRED\nALERT\x07", end=1.0)])
    assert _shots(edit)[0].text == (("middle", "[31mRED ALERT"),)


def test_look_only_when_pronounced():
    def look(seconds=1.0, **values):
        return _shots(_edit(dict(seconds=seconds, look=Look(**values))))[0].look

    assert look() == () and look(brightness=0.3, temperature=0.2) == ()
    assert look(brightness=0.1) == ("dark",)
    assert look(temperature=0.3) == ("warm colours",) and look(temperature=-0.3) == ("cold colours",)
    assert look(bw=True, temperature=0.5) == ("black and white or almost no colour",)
    assert look(brightness=0.01, contrast=0.05) == ("almost black, maybe a title card with nothing to film",)
    assert look(seconds=0.1) == ("under 0.15 s, probably a flash or a glitch",)


# --------------------------------------------------------------------------- words


def test_summary_is_readable_at_80_columns():
    for path in sorted(EXAMPLES.rglob("*.edit.json")):
        lines = summary_lines(shot_list(Edit.load(path)))
        assert max(map(len, lines)) <= 80
        text = "\n".join(lines)
        assert "None" not in text and "s1." not in text and ".zoom" not in text


def test_summary_names_the_shots_that_differ():
    edit = _edit(dict(group="A", motion=STILL), dict(group="B", motion=STILL),
                 dict(group="A", motion=MotionSummary(camera="handheld")))
    lines = summary_lines(shot_list(edit))
    assert lines[0] == "3.0 s, 3 shots from 2 clips, at least 3.0 s to film, vertical 9:16"
    assert lines[2:7] == ["Clip 1: at least 2.0 s in 2 pieces, the longest 1.0 s",
                          "  Shots 1, 3, the first at 0:00.0",
                          "  Film it: still camera (shot 1); handheld camera (shot 3)",
                          "Clip 2: at least 1.0 s. Shot 2 at 0:01.0",
                          "  Film it: still camera"]
    assert "does not know who or what is in the picture" in " ".join(lines)


def test_flash_frames_are_not_listed_as_clips():
    edit = _edit(dict(), dict(seconds=0.1), dict())
    lines = summary_lines(shot_list(edit))
    assert not any(line.startswith("Clip 2:") for line in lines)
    assert any(line.startswith("Clip 2 lasts under 0.15 s") for line in lines)
    assert "Clip 2</label>" not in shotlist_html(shot_list(edit), "x")


def test_clock():
    assert [clock(t) for t in (0.0, 9.96, 59.99, 61.3, 600.0)] == ["0:00.0", "0:09.9", "0:59.9", "1:01.3", "10:00.0"]


def test_frame_format():
    def frame(**media):
        return shot_list(_edit(dict(), **media)).frame

    assert frame() == "vertical 9:16"
    assert frame(width=2560, height=1048, aspect="320:131") == "horizontal 2560x1048"
    assert frame(width=1000, height=1000, aspect="1:1") == "square 1:1"
    assert frame(width=0, height=0, aspect="") == ""


# --------------------------------------------------------------------------- CSV


def _rows(edit):
    return list(csv.DictReader(io.StringIO(to_csv(shot_list(edit)))))


def test_csv_has_a_row_per_shot():
    edit = _busy()
    rows = _rows(edit)
    assert [(r["shot"], r["clip"]) for r in rows] == [("1", "1"), ("2", "2"), ("3", "1"), ("4", "3"), ("5", "2")]
    assert [r["starts with"] for r in rows] == ["", "dissolve", "flash", "slide", "dissolve"]
    for row, shot in zip(rows, _shots(edit)):
        assert 0 <= float(row["seconds to film"]) - shot.footage < 0.01
    assert rows[0]["fps for slow motion"] == "120" and rows[1]["fps for slow motion"] == ""


@pytest.mark.parametrize("words", ['=HYPERLINK("http://x")', "+1", "-1", "@SUM(A1)"])
def test_csv_text_cannot_be_a_formula(words):
    edit = _edit(dict(), overlays=[TextOverlay(text=words, start=0.0, end=1.0)])
    assert _rows(edit)[0]["text on screen?"] == "'" + words


def test_csv_keeps_plain_text():
    assert [_cell(v) for v in ("a=b", 3, "", "\tx", "\rx")] == ["a=b", "3", "", "'\tx", "'\rx"]


# --------------------------------------------------------------------------- page


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Two seconds: red, then green, with white frames around the cut."""
    path = tmp_path_factory.mktemp("video") / "original.mp4"
    with VideoWriter(path, 90, 160, FPS) as writer:
        for f in range(60):
            color = (255, 255, 255) if 24 <= f < 36 else (200, 20, 20) if f < 30 else (20, 200, 20)
            writer.write(np.full((160, 90, 3), color, np.uint8))
    return path


def _pixel(jpeg):
    image = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg), np.uint8), cv2.IMREAD_COLOR)
    return image[image.shape[0] // 2, image.shape[1] // 2, ::-1].astype(int)


def test_frames_come_from_inside_the_shots(video):
    # Both shots are half covered by the flash between them; the first also flashes in its middle.
    edit = _edit(dict(effects=[Flash(start=0.35, end=0.45)]), dict(), kinds=("flash",))
    first, second = _shots(edit)
    assert 0.0 < first.frame_at < 0.8 and not 0.35 <= first.frame_at < 0.45
    assert second.frame_at == pytest.approx(1.6)
    frames = clip_frames(shot_list(edit), video)
    assert list(frames) == [1, 2]
    red, green = _pixel(frames[1]), _pixel(frames[2])
    assert red[0] > 150 > red[1] and green[1] > 150 > green[0]


def test_page_with_and_without_frames(video):
    shots = shot_list(_edit(dict(motion=STILL), dict()))
    plain = shotlist_html(shots, "my edit")
    assert "<img" not in plain and "--video FILE" in plain
    assert plain.count('type="checkbox"') == 2 and "still camera" in plain
    framed = shotlist_html(shots, "my edit", clip_frames(shots, video))
    assert framed.count('src="data:image/jpeg;base64,') == 2 and "--video FILE" not in framed
    for page in (plain, framed):  # self-contained
        assert "http" not in page and "<script" not in page and "<link" not in page


def test_page_escapes_the_edit():
    bad = '<img src=x onerror="alert(1)">'
    edit = _edit(dict(), overlays=[TextOverlay(text=bad, start=0.0, end=1.0)], aspect="9:16")
    page = shotlist_html(shot_list(edit), bad)
    assert "<img" not in page and "onerror=&quot;" in page


def test_local_video_only_takes_files_on_this_computer(video, tmp_path, monkeypatch):
    assert local_video(str(video)) == video
    for source in ("", str(tmp_path), str(tmp_path / "gone.mp4"), "a\0b"):
        assert local_video(source) is None
    monkeypatch.setattr(Path, "is_file", lambda self: pytest.fail(f"asked the network for {self}"))
    for source in ("https://www.youtube.com/shorts/x", "//server/share/x.mp4", "\\\\server\\share\\x.mp4",
                   "/\\server/share/x.mp4", "\\??\\UNC\\server\\share\\x.mp4", "/??/UNC/server/share/x.mp4"):
        assert local_video(source) is None


# --------------------------------------------------------------------------- empty and command line


def test_empty_edits_have_nothing_to_film():
    assert shot_list(Edit()).clips == ()
    assert shot_list(Edit(media=MediaInfo(duration=2.0))).clips == ()
    empty = ShotList(0.0, "", ())
    assert headline(empty) == "0.0 s, 0 shots from 0 clips, at least 0.0 s to film" and to_csv(empty).count("\n") == 1
    assert notes(empty)


def _out(capsys):
    captured = capsys.readouterr()
    return captured.out, captured.err.replace("\n", " ")


def test_cli_prints_the_list(tmp_path, capsys):
    src = _edit(dict(motion=STILL)).save(tmp_path / "mine.edit.json")
    assert main(["shotlist", str(src)]) == 0
    out, err = _out(capsys)
    assert out.startswith("1.0 s, 1 shot from 1 clip, at least 1.0 s to film, vertical 9:16\n")
    assert "Film it: still camera" in out and not err
    assert [p.name for p in tmp_path.iterdir()] == ["mine.edit.json"]


def test_cli_writes_table_and_page(tmp_path, video, capsys):
    src = _edit(dict(), dict()).save(tmp_path / "mine.edit.json")
    out_dir = tmp_path / "new" / "out"
    assert main(["shotlist", str(src), "--video", str(video), "-o", str(out_dir)]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["mine.shotlist.csv", "mine.shotlist.html"]
    assert (out_dir / "mine.shotlist.html").read_text(encoding="utf-8").count("<img") == 2
    data = (out_dir / "mine.shotlist.csv").read_bytes()
    assert data.count(b"\r\n") == 3 and b"\r\r" not in data
    assert not _out(capsys)[1]


def test_cli_uses_the_analysed_file_when_it_is_there(tmp_path, video):
    src = _edit(dict(), source=str(video)).save(tmp_path / "mine.edit.json")
    assert main(["shotlist", str(src), "-o", str(tmp_path)]) == 0
    assert "<img" in (tmp_path / "mine.shotlist.html").read_text(encoding="utf-8")


def test_cli_says_when_frames_are_missing(tmp_path, video, capsys):
    src = _edit(dict(), dict(), dict()).save(tmp_path / "mine.edit.json")  # 3 s, the video has 2 s
    assert main(["shotlist", str(src), "--video", str(video), "-o", str(tmp_path)]) == 0
    assert "1 clip(s) have no frame" in _out(capsys)[1]
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    assert main(["shotlist", str(src), "--video", str(broken), "-o", str(tmp_path)]) == 0
    assert "no frames on the page" in _out(capsys)[1]
    assert "<img" not in (tmp_path / "mine.shotlist.html").read_text(encoding="utf-8")
    assert main(["shotlist", str(src), "--video", str(video)]) == 0
    assert "use it with -o" in _out(capsys)[1]


def test_cli_errors(tmp_path, capsys):
    src = _edit(dict()).save(tmp_path / "mine.edit.json")
    empty = Edit().save(tmp_path / "empty.edit.json")
    assert main(["shotlist", str(tmp_path / "gone.edit.json")]) == 1
    assert "no such file" in _out(capsys)[1]
    assert main(["shotlist", str(src), "--video", str(tmp_path / "gone.mp4")]) == 1
    assert "no such video" in _out(capsys)[1]
    assert main(["shotlist", str(empty)]) == 1
    assert "nothing to film" in _out(capsys)[1]
