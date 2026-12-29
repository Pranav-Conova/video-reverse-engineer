"""Tests for the OpenTimelineIO export (editast.otio)."""

import json
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import pytest
from test_export import EXAMPLE, _edit, _seconds

import editast
from editast.ast import Edit, Keyframe, Speed, Zoom
from editast.cli import main
from editast.export import ExportError, export, frame_duration, to_fcpxml
from editast.otio import to_otio


def _frames(time):
    assert time["OTIO_SCHEMA"] == "RationalTime.1" and time["value"] == int(time["value"])
    return int(time["value"])


def _span(time_range):
    return _frames(time_range["start_time"]), _frames(time_range["duration"])


def _track(text):
    (track,) = json.loads(text)["tracks"]["children"]
    assert track["OTIO_SCHEMA"] == "Track.1" and track["kind"] == "Video"
    return track["children"]


def _otio_timeline(text):
    """Clips and dissolves as (..., first frame, frames) and markers as (frame, label, chapter)."""
    clips, dissolves, at = [], [], 0
    for item in _track(text):
        if item["OTIO_SCHEMA"] == "Transition.1":
            before, after = _frames(item["in_offset"]), _frames(item["out_offset"])
            dissolves.append((at - before, before + after))
            continue
        start, length = _span(item["source_range"])
        if item["OTIO_SCHEMA"] == "Clip.2":
            (media,) = item["media_references"].values()
            clips.append((item["name"], Path(media["target_url"]).as_posix(), at, start, length))
        at += length
    markers = [(_frames(m["marked_range"]["start_time"]), m["name"], m["color"] == "RED")
               for m in json.loads(text)["tracks"]["markers"]]
    return clips, dissolves, markers, at


def _fcpxml_timeline(text, fps):
    root = ET.fromstring(text)
    fd = frame_duration(fps)

    def frames(value):
        assert (_seconds(value) / fd).denominator == 1
        return int(_seconds(value) / fd)

    media = {a.get("id"): Path(unquote(a.find("media-rep").get("src")).removeprefix("file://"))
             for a in root.iter("asset")}
    clips, dissolves, markers = [], [], []
    for el in root.find(".//spine"):
        at = frames(el.get("offset"))
        if el.tag == "transition":
            dissolves.append((at, frames(el.get("duration"))))
        elif el.tag == "asset-clip":
            path = media[el.get("ref")].as_posix()
            path = path[1:] if path[2:3] == ":" else path  # /C:/... on Windows
            clips.append((el.get("name"), path, at, frames(el.get("start")), frames(el.get("duration"))))
            markers += [(at + frames(m.get("start")) - frames(el.get("start")), m.get("value"),
                         m.tag == "chapter-marker") for m in el]
    return clips, dissolves, markers, frames(root.find(".//sequence").get("duration"))


def test_document():
    text = to_otio(_edit())
    doc = json.loads(text)
    assert doc["OTIO_SCHEMA"] == "Timeline.1" and doc["name"] == "my edit"
    assert doc["global_start_time"] == {"OTIO_SCHEMA": "RationalTime.1", "rate": 30.0, "value": 0.0}
    assert doc["metadata"]["editast"] == {"version": editast.__version__, "width": 1080, "height": 1920, "bpm": 120.0}
    assert [item["OTIO_SCHEMA"] for item in _track(text)] == ["Clip.2", "Clip.2", "Transition.1", "Clip.2"]
    clip = _track(text)[1]
    assert clip["name"] == "s2 (B)" and _span(clip["source_range"]) == (30, 30)
    media = clip["media_references"][clip["active_media_reference_key"]]
    assert media["name"] == "B.mov" and _span(media["available_range"]) == (0, 90)


# 25 fps makes the dissolve 5 frames long, so its two halves differ.
@pytest.mark.parametrize("fps", [30.0, 25.0, 29.97, 60000 / 1001])
@pytest.mark.parametrize("edit", [Edit.load(EXAMPLE), _edit(kinds=("whip", "dissolve"))], ids=["example", "dissolve"])
def test_same_timeline_as_fcpxml(edit, fps, tmp_path):
    options = {"fps": fps, "media_dir": tmp_path, "clips": {"B": tmp_path / "my clips" / "é #1.mp4"}}
    assert _otio_timeline(to_otio(edit, **options)) == _fcpxml_timeline(to_fcpxml(edit, **options), fps)


def test_ntsc_rate_is_exact():
    rates = {t["rate"] for item in _track(to_otio(_edit(fps=29.97))) if "source_range" in item
             for t in item["source_range"].values() if isinstance(t, dict)}
    assert rates == {30000 / 1001}


def test_markers():
    text = to_otio(_edit(kinds=("whip", "cut")))
    markers = json.loads(text)["tracks"]["markers"]
    assert {m["OTIO_SCHEMA"] for m in markers} == {"Marker.2"} and all(m["comment"] == m["name"] for m in markers)
    assert [(m["name"], m["color"]) for m in markers][:4] == [
        ("Hook / Downbeat", "RED"), ("Beat", "BLUE"), ("whip transition", "YELLOW"), ("Beat", "BLUE")]
    markers = json.loads(to_otio(_edit(), beat_markers=False))["tracks"]["markers"]
    assert [m["name"] for m in markers] == ["Hook", "Drop"]


def test_holes_become_gaps_and_overlaps_are_trimmed():
    edit = _edit()
    first, second, third = edit.shots()
    first.end, second.start = 0.5, 0.8  # nothing between 0.5 s and 0.8 s
    second.end = 2.2  # 0.2 s into the third shot
    clips, dissolves, markers, total = _otio_timeline(to_otio(edit))
    assert [c[2:] for c in clips] == [(0, 0, 15), (24, 24, 42), (66, 66, 24)]  # in sync with the video throughout
    assert dissolves == [] and total == 90
    assert _span(_track(to_otio(edit))[1]["source_range"]) == (0, 9)
    assert (15, "Beat", False) in markers  # also where no clip is
    third.start, third.end = 1.0, 2.0  # entirely covered by the second
    assert len(_otio_timeline(to_otio(edit))[0]) == 2


def test_media_is_a_path_not_a_url(tmp_path):
    text = to_otio(_edit(kinds=("cut", "cut")), media_dir=tmp_path, clips={"B": tmp_path / "x y" / ".." / "b.mp4"})
    a, b, _ = [clip["media_references"]["DEFAULT_MEDIA"] for clip in _track(text)]
    assert (a["name"], a["target_url"]) == ("A.mov", str(tmp_path.resolve() / "A.mov"))
    assert (b["name"], b["target_url"]) == ("b.mp4", str(tmp_path.resolve() / "b.mp4"))


def test_effects_and_speed_are_metadata_only():
    edit = _edit(kinds=("fade_black", "cut"))
    edit.shots()[0].effects = [
        Speed(start=0.0, end=1.0, rate_from=2.0, rate_to=2.0),
        Zoom(start=0.2, end=0.6, scale_to=1.4, keyframes=[Keyframe(t=0.2, v=1.0)], params={"fit_r2": 0.9}),
    ]
    clip, transition = _track(to_otio(edit))[:2]
    assert clip["effects"] == [] and clip["metadata"]["editast"] == {"shot": "s1", "effects": [
        {"type": "speed", "start": 0.0, "end": 1.0, "rate_from": 2.0, "rate_to": 2.0},
        {"type": "zoom", "start": 0.2, "end": 0.6, "scale_to": 1.4}]}
    assert transition["transition_type"] == "SMPTE_Dissolve"
    assert transition["metadata"] == {"editast": {"kind": "fade_black"}}


def test_errors():
    with pytest.raises(ExportError, match="no shots"):
        export(Edit(), "otio")
    with pytest.raises(ExportError, match="unknown source group Z"):
        export(_edit(), "otio", clips={"Z": Path("z.mp4")})
    with pytest.raises(ExportError, match="only available for EDL"):
        export(_edit(fps=29.97), "otio", drop_frame=True)


def test_cli(tmp_path, capsys):
    edit = _edit().save(tmp_path / "clip.edit.json")
    (tmp_path / "a.mp4").touch()
    options = ["--no-beats", "--title", "Käfer", "--clip", f"A={tmp_path / 'a.mp4'}"]
    assert main(["export", str(edit), "-f", "otio", *options]) == 0
    text = (tmp_path / "clip.otio").read_text(encoding="utf-8")
    assert json.loads(text)["name"] == "Käfer" and "Beat" not in text
    assert [Path(c[1]).name for c in _otio_timeline(text)[0]] == ["a.mp4", "B.mov", "a.mp4"]
    assert "B.mov" in capsys.readouterr().err


@pytest.mark.parametrize("fps", [None, 24000 / 1001])
def test_reference_library_agrees(fps, tmp_path):
    otio = pytest.importorskip("opentimelineio")
    for edit in (Edit.load(EXAMPLE), _edit(kinds=("fade_white", "dissolve"))):
        text = to_otio(edit, fps=fps, media_dir=tmp_path)
        path = tmp_path / "edit.otio"
        path.write_text(text, encoding="utf-8")
        timeline = otio.adapters.read_from_file(str(path))
        clips, dissolves, markers, total = _otio_timeline(text)
        (track,) = timeline.video_tracks()
        assert timeline.duration().value == total and len(timeline.tracks.markers) == len(markers)
        assert [(c.name, c.trimmed_range_in_parent().start_time.value) for c in timeline.find_clips()] == \
            [(name, at) for name, _, at, _, _ in clips]
        spans = [track.range_of_child(item) for item in track if isinstance(item, otio.schema.Transition)]
        assert [(s.start_time.value, s.duration.value) for s in spans] == dissolves

        def known(value):  # newer versions add empty fields
            if isinstance(value, dict):
                return {k: known(v) for k, v in value.items() if v is not None}
            return [known(v) for v in value] if isinstance(value, list) else value

        assert known(json.loads(timeline.to_json_string())) == known(json.loads(text))
