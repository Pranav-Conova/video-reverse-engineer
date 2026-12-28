from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from editast.ast.nodes import (
    Drop, Edit, MediaInfo, Music, Section, Shot, Timeline, Transition, assign_ids, shot_id,
)
from editast.cli import main
from editast.export import ExportError, export, frame_duration, to_edl, to_fcpxml

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "demo-car-edit" / "youtube_N-va3tJzyT0.edit.json"


def _edit(fps=30.0, kinds=("cut", "dissolve"), bounds=(0.0, 1.0, 2.0, 3.0), groups=("A", "B", "A")):
    shots = [
        Shot(index=i, start=bounds[i], end=bounds[i + 1], frame_start=round(bounds[i] * fps),
             frame_end=round(bounds[i + 1] * fps), source_group=groups[i])
        for i in range(len(bounds) - 1)
    ]
    items = [shots[0]]
    for i, kind in enumerate(kinds, 1):
        t = shots[i].start
        items += [Transition(kind=kind, start=t - 0.1, end=t + 0.1, from_shot=shot_id(i - 1), to_shot=shot_id(i)),
                  shots[i]]
    music = Music(bpm=120, beats=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5], downbeats=[0.0, 2.0], drops=[Drop(time=2.0)])
    edit = Edit(
        media=MediaInfo(source="clips/my edit.mp4", duration=bounds[-1], fps=fps, width=1080, height=1920),
        music=music,
        timeline=Timeline(sections=[Section(role="hook", start=0.0, end=bounds[-1], items=items)]),
    )
    return assign_ids(edit)


def _seconds(value):
    assert value.endswith("s")
    return Fraction(value[:-1])


def test_frame_duration_snaps_ntsc_rates():
    assert frame_duration(30) == Fraction(1, 30)
    assert frame_duration(25.0) == Fraction(1, 25)
    assert frame_duration(29.97) == Fraction(1001, 30000)
    assert frame_duration(30000 / 1001) == Fraction(1001, 30000)
    assert frame_duration(23.976) == Fraction(1001, 24000)
    assert frame_duration(59.94) == Fraction(1001, 60000)
    with pytest.raises(ExportError):
        frame_duration(0)


def test_edl_events_are_contiguous_cuts():
    text = to_edl(_edit())
    lines = text.splitlines()
    assert lines[0] == "TITLE: my edit"
    assert lines[1] == "FCM: NON-DROP FRAME"
    events = [line.split() for line in lines if line[:3].isdigit()]
    assert [e[0] for e in events] == ["001", "002", "003"]
    assert [e[1] for e in events] == ["A", "B", "A"]
    assert all(e[2:4] == ["V", "C"] for e in events)
    # source = position in the analysed video; record starts at 01:00:00:00
    assert events[1][4:8] == ["00:00:01:00", "00:00:02:00", "01:00:01:00", "01:00:02:00"]
    for a, b in zip(events, events[1:]):
        assert a[7] == b[6]  # record out == next record in
    assert "* FROM CLIP NAME: B.mov" in lines


def test_edl_ntsc_uses_rounded_timebase():
    text = to_edl(_edit(fps=29.97, kinds=("cut",), bounds=(0.0, 10.01, 20.02)))
    events = [line.split() for line in text.splitlines() if line[:3].isdigit()]
    assert events[0][5] == "00:00:10:00"  # 300 frames at 1001/30000 s


@pytest.mark.parametrize("fps, first", [(29.97, "02"), (60000 / 1001, "04")])
def test_edl_drop_frame(fps, first):
    # At 29.97 these cuts are frames 1800 and 17982 (twice that at 59.94).
    edit = _edit(fps=fps, bounds=(0.0, 60.06, 600.0, 601.0))
    lines = to_edl(edit, drop_frame=True).splitlines()
    assert lines[1] == "FCM: DROP FRAME"
    events = [line.split() for line in lines if line[:3].isdigit()]
    assert events[0][4:8] == ["00:00:00;00", f"00:01:00;{first}", "01:00:00;00", f"01:01:00;{first}"]
    assert events[1][4:8] == [f"00:01:00;{first}", "00:10:00;00", f"01:01:00;{first}", "01:10:00;00"]


@pytest.mark.parametrize("fps, last, first", [(29.97, "29", "02"), (59.94, "59", "04")])
def test_edl_drop_frame_last_frame_of_minute(fps, last, first):
    edit = _edit(fps=fps, kinds=(), bounds=(60.06 - 1 / fps, 60.06))
    event = to_edl(edit, drop_frame=True).splitlines()[3].split()
    assert event[4:6] == [f"00:00:59;{last}", f"00:01:00;{first}"]


def test_edl_drop_frame_record_start():
    edit = _edit(fps=29.97)
    text = to_edl(edit, record_start="00:01:59;29", drop_frame=True)
    assert text.splitlines()[3].split()[6:] == ["00:01:59;29", "00:02:01;01"]
    with pytest.raises(ExportError):
        to_edl(edit, record_start="00:01:00;01", drop_frame=True)


@pytest.mark.parametrize("fps", [0, 23.976, 25, 30, 60, float("inf")])
def test_edl_drop_frame_rejects_other_rates(fps):
    with pytest.raises(ExportError):
        to_edl(_edit(fps=29.97), fps=fps, drop_frame=True)


def test_cli_drop_frame(tmp_path):
    src = tmp_path / "clip.edit.json"
    _edit().save(src)
    assert main(["export", str(src), "--drop-frame"]) == 1  # FCPXML
    assert not (tmp_path / "clip.fcpxml").exists()
    args = ["export", str(src), "-f", "edl", "--drop-frame"]
    assert main(args) == 1  # source is 30 fps
    out = tmp_path / "clip.edl"
    assert not out.exists()
    assert main(args + ["--fps", "59.94"]) == 0
    assert "FCM: DROP FRAME" in out.read_text(encoding="utf-8")


def test_fcpxml_structure_and_timing():
    root = ET.fromstring(to_fcpxml(_edit(), media_dir=Path("media")))
    assert root.tag == "fcpxml" and root.get("version") == "1.10"
    fmt = root.find("resources/format")
    assert fmt.get("frameDuration") == "1/30s" and fmt.get("width") == "1080"
    assets = root.findall("resources/asset")
    assert [a.get("name") for a in assets] == ["A", "B"]  # one placeholder per source group
    assert all(a.find("media-rep").get("src").startswith("file:///") for a in assets)
    assert assets[0].find("media-rep").get("src").endswith("/media/A.mov")

    seq = root.find("library/event/project/sequence")
    assert _seconds(seq.get("duration")) == 3
    spine = seq.find("spine")
    clips = spine.findall("asset-clip")
    assert [_seconds(c.get("offset")) for c in clips] == [0, 1, 2]
    assert [_seconds(c.get("start")) for c in clips] == [0, 1, 2]  # source in-point = original time
    assert all(_seconds(c.get("duration")) == 1 for c in clips)
    assert [c.get("ref") for c in clips] == [assets[0].get("id"), assets[1].get("id"), assets[0].get("id")]


def test_fcpxml_dissolve_becomes_transition_and_cut_does_not():
    spine = ET.fromstring(to_fcpxml(_edit(kinds=("cut", "dissolve")))).find("library/event/project/sequence/spine")
    tags = [el.tag for el in spine]
    assert tags == ["asset-clip", "asset-clip", "transition", "asset-clip"]
    tr = spine.find("transition")
    assert _seconds(tr.get("duration")) == Fraction(6, 30)  # detected 0.2 s span
    assert _seconds(tr.get("offset")) == 2 - Fraction(3, 30)  # centred on the cut
    assert tr.find("filter-video").get("name") == "Cross Dissolve"


def test_fcpxml_markers():
    root = ET.fromstring(to_fcpxml(_edit(kinds=("whip", "cut"))))
    clips = root.findall("library/event/project/sequence/spine/asset-clip")
    markers = {(_seconds(m.get("start")), m.tag, m.get("value")) for c in clips for m in c}
    assert (0, "chapter-marker", "Hook / Downbeat") in markers
    assert (Fraction(1, 2), "marker", "Beat") in markers
    assert (2, "chapter-marker", "Drop / Downbeat") in markers
    assert any(v == "whip transition" for _, _, v in markers)
    for clip in clips:  # each marker sits inside its clip's source range
        start, dur = _seconds(clip.get("start")), _seconds(clip.get("duration"))
        assert all(start <= _seconds(m.get("start")) < start + dur for m in clip)

    plain = ET.fromstring(to_fcpxml(_edit(), beat_markers=False))
    values = [m.get("value") for m in plain.iter() if m.tag in ("marker", "chapter-marker")]
    assert "Beat" not in values and "Drop" in values


def test_fcpxml_fills_holes_with_gaps():
    edit = _edit(kinds=("cut",), bounds=(0.0, 1.0, 2.0), groups=("A", None))
    edit.timeline.sections[0].items[-1].start = 1.5  # second shot starts late
    spine = ET.fromstring(to_fcpxml(edit)).find("library/event/project/sequence/spine")
    assert [el.tag for el in spine] == ["asset-clip", "gap", "asset-clip"]
    assert _seconds(spine.find("gap").get("duration")) == Fraction(1, 2)
    assert spine.findall("asset-clip")[1].get("name") == "s2 (SRC)"


def test_ntsc_times_are_whole_frames():
    root = ET.fromstring(to_fcpxml(_edit(fps=29.97, bounds=(0.0, 1.2, 2.5, 3.7))))
    fd = Fraction(1001, 30000)
    for el in root.iter():
        for key in ("offset", "start", "duration"):
            if el.get(key):
                assert (_seconds(el.get(key)) / fd).denominator == 1, (el.tag, key, el.get(key))


def test_export_rejects_empty_edit_and_unknown_format():
    with pytest.raises(ExportError):
        to_edl(Edit())
    with pytest.raises(ExportError):
        export(_edit(), "aaf")


def test_example_edit_exports(tmp_path):
    edit = Edit.load(EXAMPLE)
    root = ET.fromstring(to_fcpxml(edit))
    clips = root.findall("library/event/project/sequence/spine/asset-clip")
    assert len(clips) == len(edit.shots())
    assert sum(_seconds(c.get("duration")) for c in clips) == _seconds(
        root.find("library/event/project/sequence").get("duration"))
    events = [line for line in to_edl(edit).splitlines() if line[:3].isdigit()]
    assert len(events) == len(edit.shots())


def test_cli_export(tmp_path, capsys):
    src = tmp_path / "clip.edit.json"
    _edit().save(src)
    assert main(["export", str(src)]) == 0
    assert (tmp_path / "clip.fcpxml").is_file()
    out = tmp_path / "x" / "t.edl"
    assert main(["export", str(src), "-f", "edl", "-o", str(out), "--title", "My cut"]) == 0
    assert out.read_text(encoding="utf-8").startswith("TITLE: My cut\n")
    assert "A.mov, B.mov" in capsys.readouterr().err
    empty = tmp_path / "empty.edit.json"
    Edit().save(empty)
    assert main(["export", str(empty)]) == 1


def _media_srcs(xml):
    root = ET.fromstring(xml)
    return {
        asset.get("name"): asset.find("media-rep").get("src")
        for asset in root.findall("resources/asset")
    }


def test_clip_mapping_replaces_placeholder_and_keeps_unmapped_groups(tmp_path):
    edit = _edit()
    mapped = tmp_path / "footage" / "drift.mp4"
    xml = to_fcpxml(edit, media_dir=tmp_path, clips={"A": mapped})
    srcs = _media_srcs(xml)
    assert srcs["A"].endswith("/footage/drift.mp4")
    assert srcs["B"].endswith("/B.mov")
    assert "drift.mp4" in srcs["A"]

    edl = to_edl(edit, clips={"A": mapped})
    names = [line for line in edl.splitlines() if line.startswith("* FROM CLIP NAME:")]
    assert names.count("* FROM CLIP NAME: drift.mp4") == 2
    assert "* FROM CLIP NAME: B.mov" in names
    assert "* FROM CLIP NAME: A.mov" not in names


def test_unknown_clip_group_is_an_error():
    edit = _edit()
    with pytest.raises(ExportError, match="unknown source group Z"):
        to_fcpxml(edit, clips={"Z": Path("x.mp4")})
    with pytest.raises(ExportError, match="unknown source group Z"):
        to_edl(edit, clips={"Z": Path("x.mp4")})


def test_cli_export_clip_option(tmp_path, capsys):
    src = tmp_path / "clip.edit.json"
    _edit().save(src)
    mapped = tmp_path / "footage" / "drift.mp4"
    out = tmp_path / "clip.fcpxml"
    assert main(["export", str(src), "--clip", f"A={mapped}"]) == 0
    srcs = _media_srcs(out.read_text(encoding="utf-8"))
    assert srcs["A"].endswith("/footage/drift.mp4")
    assert srcs["B"].endswith("/B.mov")

    edl = tmp_path / "clip.edl"
    assert main(["export", str(src), "-f", "edl", "-o", str(edl),
                 "--clip", f"A={mapped}", "--clip", "B=footage/onboard.mov"]) == 0
    text = edl.read_text(encoding="utf-8")
    assert "* FROM CLIP NAME: drift.mp4" in text
    assert "* FROM CLIP NAME: onboard.mov" in text
    assert "* FROM CLIP NAME: A.mov" not in text

    assert main(["export", str(src), "--clip", "Z=x.mp4"]) == 1
    assert "unknown source group Z" in capsys.readouterr().err
    assert main(["export", str(src), "--clip", "A"]) == 1
    assert "GROUP=PATH" in capsys.readouterr().err


def test_cli_export_clip_messages(tmp_path, capsys):
    src = tmp_path / "clip.edit.json"
    _edit().save(src)
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.touch()
    b.touch()

    assert main(["export", str(src), "--clip", f"A={a}"]) == 0
    err = capsys.readouterr().err
    assert "B.mov" in err and "A.mov" not in err
    assert "warning" not in err

    assert main(["export", str(src), "--clip", f"A={a}", "--clip", f"B={b}"]) == 0
    assert "relink" not in capsys.readouterr().err

    assert main(["export", str(src), "--clip", "A=missing.mp4"]) == 0
    assert "missing.mp4 does not exist" in " ".join(capsys.readouterr().err.split())

    assert main(["export", str(src), "--clip", f"A={a}", "--clip", f"A={b}"]) == 1
    assert "more than once" in capsys.readouterr().err
