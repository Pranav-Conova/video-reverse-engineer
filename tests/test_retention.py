"""Tests for joining an audience-retention curve to an edit (editast.retention), on synthetic curves."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from editast.ast import (
    Drop, Edit, Flash, Freeze, MediaInfo, Music, Section, Shot, TextOverlay, Timeline, Transition, Word, Zoom,
    assign_ids, shot_id,
)
from editast.cli import main
from editast.retention import (
    Curve, RetentionError, RetentionReport, edit_decisions, full_duration, join_retention, read_retention,
    report_signals, summary_lines,
)

STUDIO = "Video position (%),Absolute audience retention (%),Compared to other videos (%)"


def make_edit(duration: float = 40.0) -> Edit:
    """Shots of 0-10 (hook), 10-20, 20-20.2 (too short for the curve) and 20.2-40 s."""
    bounds = [0.0, 10.0, 20.0, 20.2, duration]
    shots = [Shot(index=i, start=a, end=b) for i, (a, b) in enumerate(zip(bounds, bounds[1:]))]
    shots[1].effects = [Flash(start=12.0, end=12.2)]
    whip = Transition(kind="whip", start=9.9, end=10.1, from_shot=shot_id(0), to_shot=shot_id(1))
    return assign_ids(Edit(
        media=MediaInfo(source="clip.mp4", duration=duration),
        music=Music(bpm=120.0, drops=[Drop(time=20.2)]),
        timeline=Timeline(sections=[
            Section(role="hook", start=0.0, end=10.0, items=[shots[0], whip]),
            Section(role="body", start=10.0, end=duration, items=shots[1:]),
        ]),
        overlays=[TextOverlay(text="WAIT for   it, it is worth it", start=30.0, end=32.0)],
    ))


def decay(events: Optional[dict[int, float]] = None, noise: float = 0.001, seed: int = 0) -> np.ndarray:
    """Retention in % at 0..99 % of the video: a steep start, a steady loss, and extra loss at some steps."""
    rate = 0.005 + 0.05 * np.exp(-np.arange(100) / 6.0) + noise * np.random.default_rng(seed).normal(size=100)
    for step, extra in (events or {}).items():
        rate[step] += extra
    return 100.0 * np.exp(-np.cumsum(rate) + rate[0])


def studio(values: np.ndarray, header: str = STUDIO, decimals: int = 2) -> str:
    return header + "\n" + "".join(f"{i},{v:.{decimals}f},1.5\n" for i, v in enumerate(values))


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_text(text, encoding=encoding)
    return path


def write_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def table(xs, values, header: str = "time,retention", decimals: int = 2) -> str:
    return header + "\n" + "".join(f"{x:.6g},{v:.{decimals}f}\n" for x, v in zip(xs, values))


def one_shot(duration: float = 40.0, hook: float = 10.0) -> Edit:
    """A hook and a body of one shot each, and nothing else."""
    shots = [Shot(index=0, start=0.0, end=hook), Shot(index=1, start=hook, end=duration)]
    return assign_ids(Edit(media=MediaInfo(source="a.mp4", duration=duration), timeline=Timeline(sections=[
        Section(role="hook", start=0.0, end=hook, items=shots[:1]),
        Section(role="body", start=hook, end=duration, items=shots[1:])])))


# --------------------------------------------------------------------------- reading


def test_studio_export_has_one_value_per_percent_of_the_video(tmp_path):
    values = decay()
    for encoding in ("utf-8", "utf-8-sig", "utf-16"):
        curve = read_retention(write(tmp_path / "Organic.csv", studio(values), encoding), 40.0)
        assert curve.source == "Organic.csv" and curve.warnings == ()
        assert curve.values == pytest.approx(values / 100, abs=1e-4)
        assert curve.times[:2] == pytest.approx([0.2, 0.6]) and curve.times[-1] == pytest.approx(39.8)
    assert curve.step == pytest.approx(0.4)


def test_zip_export_prefers_all_viewers_and_skips_the_activity_counts(tmp_path):
    activity = "Video position (%),Started watching,Stopped watching,Number of times each moment was seen\n" \
        + "".join(f"{i},{'' if i > 97 else 900 - i},{i},{1000 - i}\n" for i in range(100))
    path = tmp_path / "Audience retention.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Detailed activity.csv", activity)
        archive.writestr("Organic.csv", studio(decay(seed=1)))
        archive.writestr("All.csv", studio(decay(seed=2)))
    curve = read_retention(path, 40.0)
    assert curve.source == "Audience retention.zip/All.csv"
    assert curve.values == pytest.approx(decay(seed=2) / 100, abs=1e-4)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Detailed activity.csv", activity)
    with pytest.raises(RetentionError, match="no .csv file with an audience retention column"):
        read_retention(path, 40.0)
    with pytest.raises(RetentionError, match="expected the columns .* found Video position .*, Started watching"):
        read_retention(write(tmp_path / "Detailed activity.csv", activity), 40.0)


def test_analytics_api_ratios_are_the_ends_of_their_steps(tmp_path):
    ratios, values = np.arange(1, 101) / 100, decay() / 100
    rows = [[r, float(v)] for r, v in zip(ratios, values)]
    names = ["elapsedVideoTimeRatio", "audienceWatchRatio"]
    api = {"kind": "youtubeAnalytics#resultTable", "columnHeaders": [{"name": n} for n in names], "rows": rows}
    text = ",".join(names) + "\n" + "".join(f"{r},{v}\n" for r, v in rows)
    for path in (write(tmp_path / "a.json", json.dumps(api)), write(tmp_path / "a.csv", text)):
        curve = read_retention(path, 40.0)
        assert curve.times[[0, -1]] == pytest.approx([0.2, 39.8]) and curve.values == pytest.approx(values)
    with pytest.raises(RetentionError, match="not a YouTube Analytics API response"):
        read_retention(write(tmp_path / "b.json", '{"rows": 3}'), 40.0)


def test_own_csv_in_seconds_with_gaps(tmp_path):
    keep = [t for t in range(41) if t not in (7, 8, 9)]
    path = write(tmp_path / "mine.csv", "time;retention\n" + "".join(f"{t};{100 - 2 * t},0 %\n" for t in keep))
    curve = read_retention(path, 40.0)
    assert len(curve.times) == len(keep) and curve.times[[0, -1]] == pytest.approx([0.0, 40.0])
    assert curve.at(8.0) == pytest.approx(0.84) and curve.at(40.0) == pytest.approx(0.2)
    assert "the curve runs to 40.0 s but the video is 20.0 s long" in read_retention(path, 20.0).warnings


def test_header_in_another_language_is_read_by_position(tmp_path):
    header = "Videoposition (%),Absolute Zuschauerbindung (%),Im Vergleich (%)"
    curve = read_retention(write(tmp_path / "Alle.csv", studio(decay(), header)), 40.0)
    assert curve.values == pytest.approx(decay() / 100, abs=1e-4)
    assert "unknown column names" in curve.warnings[0] and "Absolute Zuschauerbindung" in curve.warnings[0]


@pytest.mark.parametrize("text, message", [
    ("", "the file is empty"),
    ("a,b\n1,2\n", "expected the columns"),
    ("time,retention\n" + "0,100\n" * 30, "only 1 points"),
    ("time,retention\n" + "".join(f"{i},n/a\n" for i in range(30)), "only 0 points"),
    ("time,retention\n" + "".join(f"{i},{-i}\n" for i in range(30)), "not percentages"),
])
def test_files_without_a_curve_are_errors(tmp_path, text, message):
    with pytest.raises(RetentionError, match=message):
        read_retention(write(tmp_path / "bad.csv", text), 40.0)


@pytest.mark.parametrize("views, decimals, expected", [(38, 2, 38), (412, 2, 412), (1999, 2, 1999), (31, 1, 31),
                                                       (20000, 2, None), (412, 7, 412), (412, 13, 412), (100, 2, None)])
def test_number_of_views_follows_from_the_rounding(tmp_path, views, decimals, expected):
    viewers = np.sort(np.random.default_rng(views).integers(views // 10, views + 1, 100))[::-1]
    path = write(tmp_path / "All.csv", studio(100.0 * viewers / views, decimals=decimals))
    assert read_retention(path, 40.0).views == expected


@pytest.mark.parametrize("decimals", [0, 1])
def test_rounded_values_do_not_make_up_an_audience(tmp_path, decimals):
    """Every whole percentage is close to some k / 80, and every one with one decimal to some k / 800."""
    smooth = 40.0 + 60.0 * np.exp(-np.arange(100) / 30.0)
    for values in (np.full(100, 100.0), np.repeat([96.0, 91.0, 88.0, 80.0], 25), smooth):
        curve = read_retention(write(tmp_path / "a.csv", studio(values, decimals=decimals)), 40.0)
        assert curve.views is None
    assert ("whole percentages" in " ".join(curve.warnings)) == (decimals == 0)


def test_a_missing_column_name_is_read_by_position(tmp_path):
    for header in ("Position dans la vidéo (%),Rétention absolue (%),Comparaison (%)",
                   "Video position (%),Audience retention (%),x"):
        curve = read_retention(write(tmp_path / "a.csv", studio(decay(), header)), 40.0)
        assert curve.at(20.2) == pytest.approx(decay()[50] / 100, abs=1e-4) and "unknown column" in curve.warnings[0]


def test_positions_from_0_to_1_and_a_line_for_excel(tmp_path):
    shares = table(np.arange(100) / 100, decay() / 100, "position,retention", 4)
    percent = "sep=;\n" + studio(decay()).replace(",", ";").replace(".", ",")
    for text in (shares, percent):
        curve = read_retention(write(tmp_path / "a.csv", text), 40.0)
        assert curve.times[[0, -1]] == pytest.approx([0.2, 39.8])
        assert curve.values == pytest.approx(decay() / 100, abs=1e-4)


@pytest.mark.parametrize("header, scale, message", [
    ("position (s),retention", 1.0, "'position .s.' is not a position in %"),
    ("position,retention", 4.0, "is not a position in %"),  # runs to 160
    ("time,retention", 12.0, "it has to be a share of the viewers"),
    ("time,viewers", 1.0, "expected the columns"),
])
def test_what_is_no_share_of_the_viewers_per_position_is_refused(tmp_path, header, scale, message):
    text = table(np.arange(41) * (scale if "position" in header else 1.0), decay()[:41] * scale, header)
    with pytest.raises(RetentionError, match=message):
        read_retention(write(tmp_path / "a.csv", text), 40.0)
    with pytest.raises(RetentionError, match="more cells than the header"):
        read_retention(write(tmp_path / "a.csv", table(range(41), decay()[:41]).replace(".", ",")), 40.0)


def test_zip_skips_files_without_a_curve_and_says_what_it_read(tmp_path):
    foreign = studio(decay(seed=1), "Videoposition (%),Zuschauerbindung (%)", 2).replace(",1.5", "")
    path = write_zip(tmp_path / "a.zip", {"All.csv": STUDIO + "\n", "Leer.csv": "", "Organisch.csv": foreign})
    curve = read_retention(path, 40.0)
    assert curve.source == "a.zip/Organisch.csv" and len(curve.warnings) == 1
    path = write_zip(tmp_path / "a.zip", {"New.csv": studio(decay()), "Old.csv": studio(decay())})
    assert "2 curves: I read New.csv, not Old.csv" in read_retention(path, 40.0).warnings[0]
    data = bytearray(write_zip(tmp_path / "a.zip", {"All.csv": studio(decay())}).read_bytes())
    data[6] |= 1  # the flag for a password, in the header of the file and in the list of files
    data[data.find(b"PK\x01\x02") + 8] |= 1
    (tmp_path / "a.zip").write_bytes(bytes(data))
    with pytest.raises(RetentionError, match="no .csv file with an audience retention column .*encrypted"):
        read_retention(tmp_path / "a.zip", 40.0)


# --------------------------------------------------------------------------- joining


def curve_of(values: np.ndarray, duration: float = 40.0, views: Optional[int] = None) -> Curve:
    return Curve((np.arange(100) + 0.5) / 100 * duration, values / 100, "All.csv", views)


def test_a_steady_loss_has_no_moments_even_with_a_steep_start():
    for seed in range(5):
        report = join_retention(make_edit(), curve_of(decay(seed=seed)))
        assert report.moments == []
    assert report.opening_viewers == pytest.approx(0.79, abs=0.02) and report.opening == 3.0
    assert "no moment stands out" in summary_lines(report)[-1]


def test_drop_off_names_the_shot_and_what_the_edit_just_did():
    # Steps run between the middles of the percentages: step 25 -> 26 is 10.2 -> 10.6 s, 75 -> 76 is 30.2 -> 30.6 s.
    report = join_retention(make_edit(), curve_of(decay({26: 0.08, 48: 0.05, 76: -0.06})), "clip")
    first, peak, still = report.moments  # strongest first
    assert (first.kind, first.start, first.end) == ("drop-off", 10.2, 10.6)
    assert first.change == pytest.approx(-0.081, abs=0.005) and first.expected == pytest.approx(-0.005, abs=0.002)
    assert (first.section, first.shot, first.shot_age) == ("body", "s2", pytest.approx(0.2))
    assert [d.what for d in first.decisions] == ["whip transition", "body section starts"]
    assert (peak.kind, peak.start) == ("peak", 30.2) and peak.change > 0
    assert [(d.what, d.time) for d in peak.decisions] == [('text "WAIT for it, it is wo..."', 30.0)]
    assert (still.kind, still.start, still.decisions) == ("drop-off", 19.0, [])
    assert still.still_for == pytest.approx(6.8)  # nothing since the flash ended at 12.2 s
    text = "\n".join(summary_lines(report))
    assert "10.20-10.60 s, body: viewers leave, -8." in text
    assert "10.00 s: whip transition + body section starts" in text
    assert "nothing had changed for 6.8 s" in text and "viewers stay or come back, +" in text


def test_neighbouring_steps_are_one_moment():
    (moment,) = join_retention(make_edit(), curve_of(decay({40: 0.05, 41: 0.06, 42: 0.04}))).moments
    assert (moment.start, moment.end) == (15.8, 17.0) and moment.change == pytest.approx(-0.15, abs=0.01)


def test_few_views_need_a_larger_drop():
    values = decay({50: 0.06})
    assert len(join_retention(make_edit(), curve_of(values)).moments) == 1
    report = join_retention(make_edit(), curve_of(values, views=60))
    assert report.moments == [] and report.views == 60
    assert "made of only 60 views, so one person leaving moves it by 1.7%" in report.warnings[0]


def test_sections_and_shots_say_how_many_viewers_they_kept():
    report = join_retention(make_edit(), curve_of(decay(noise=0.0)))
    hook, body = report.sections
    assert (hook.role, hook.start, hook.end) == ("hook", 0.0, 10.0) and hook.viewers_start == 1.0
    assert hook.viewers_end == body.viewers_start and hook.change == pytest.approx(hook.viewers_end - 1.0, abs=1e-4)
    assert [s.id for s in report.shots] == ["s1", "s2", "s4"]  # s3 is shorter than a step of the curve
    assert RetentionReport.model_validate_json(report.model_dump_json()) == report


def test_rounding_alone_makes_no_moments(tmp_path):
    seconds = np.arange(41)
    smooth = 40.0 + 60.0 * np.exp(-seconds / 12.0)
    drop = np.where(seconds >= 20, 0.88, 1.0) * smooth
    for values, starts in ((smooth, []), (drop, [19.0])):
        curve = read_retention(write(tmp_path / "own.csv", table(seconds, values, decimals=0)), 40.0)
        assert [m.start for m in join_retention(one_shot(), curve).moments] == starts


def test_few_views_are_seen_in_unrounded_api_values(tmp_path):
    viewers = np.round(38 * np.exp(-np.arange(100) / 45.0))
    api = {"columnHeaders": [{"name": "elapsedVideoTimeRatio"}, {"name": "audienceWatchRatio"}],
           "rows": [[(i + 1) / 100, v / 38] for i, v in enumerate(viewers)]}
    report = join_retention(one_shot(), read_retention(write(tmp_path / "a.json", json.dumps(api)), 40.0))
    assert report.views == 38 and report.moments == [] and "made of only 38 views" in report.warnings[0]


def test_noise_grows_when_few_viewers_are_left():
    """5000 people who leave by chance, at a steady rate, until 3% are left."""
    found = 0
    for seed in range(20):
        rng, viewers = np.random.default_rng(seed), [5000]
        for _ in range(99):
            viewers.append(rng.binomial(viewers[-1], 0.03 ** (1 / 99)))
        found += bool(join_retention(one_shot(), curve_of(100.0 * np.array(viewers) / 5000)).moments)
    assert found <= 3


def test_nobody_watching_is_not_a_base_for_a_change():
    viewers = np.maximum(np.round(38 * np.exp(-np.arange(100) / 25.0)), 1)
    for views, nobody in ((38, 0.0), (None, 0.0), (None, 1e-12)):  # also after interpolation
        viewers[90] = nobody
        report = join_retention(one_shot(), curve_of(100.0 * viewers / 38, views=views))
        assert all(-1.0 <= m.change < 10.0 for m in report.moments)


def test_the_end_of_a_replayed_part_is_no_drop_off():
    values = decay()
    values[50:53] *= 1.25
    peak, end = join_retention(one_shot(), curve_of(values)).moments
    assert (peak.kind, end.kind) == ("peak", "replay end") and end.change == pytest.approx(-0.2, abs=0.02)
    assert "a replayed part ends, -20" in "\n".join(summary_lines(join_retention(one_shot(), curve_of(values))))
    values[53:] *= 0.9  # now it ends lower than it began
    assert {m.kind for m in join_retention(one_shot(), curve_of(values)).moments} == {"peak", "drop-off"}


def test_fewer_newcomers_are_not_called_leaving():
    values = 50.0 * 1.02 ** np.arange(100)
    values[50:] *= 0.985
    (moment,) = join_retention(one_shot(), curve_of(values)).moments
    assert moment.kind == "drop-off" and moment.change > 0
    assert "fewer viewers come back, +0.5% (normal here: +2.0%)" in "\n".join(summary_lines(
        join_retention(one_shot(), curve_of(values))))


def test_running_effects_and_new_words_are_changes():
    curve, edit = curve_of(decay({70: 0.09})), one_shot()
    still = [join_retention(edit, curve).moments[0].still_for]
    for effect in (Zoom(start=12.0, end=39.0), Freeze(start=12.0, end=39.0), Zoom(start=12.0, end=20.0)):
        edit.shots()[1].effects = [effect]
        still.append(join_retention(edit, curve).moments[0].still_for)
    edit.overlays = [TextOverlay(start=11.0, end=39.0, words=[Word(text="a", start=25.0, end=39.0)])]
    still.append(join_retention(edit, curve).moments[0].still_for)
    assert still == pytest.approx([17.8, 0.0, 15.8, 7.8, 2.8])


def test_what_is_shorter_than_a_step_gets_no_number(tmp_path, capsys):
    """10 minutes, so a point of the curve every 6 s: nothing is known about a hook of 2.5 s."""
    values = np.concatenate([[97.0, 76.0, 60.0], 59.0 * 0.99 ** np.arange(97)])
    edit = one_shot(600.0, hook=2.5)
    report = join_retention(edit, curve_of(values, 600.0))
    hook, body = report.sections
    assert (hook.viewers_start, hook.viewers_end, hook.change) == (None, None, None) and body.change < -0.6
    assert (report.opening, report.opening_viewers) == (9.0, 0.76) and [s.id for s in report.shots] == ["s2"]
    assert "still watching after 9 s: 76%" in summary_lines(report)[0]
    values[1:3] = 96.0, 60.0  # the loss comes right after the opening
    assert [m.start for m in join_retention(edit, curve_of(values, 600.0)).moments] == [9.0]
    file, curve = edit.save(tmp_path / "long.edit.json"), write(tmp_path / "All.csv", studio(values))
    assert main(["retention", str(file), str(curve), "-o", str(tmp_path)]) == 0
    assert "the curve cannot tell" in capsys.readouterr().out


def test_the_opening_of_a_short_video_is_not_a_moment():
    report = join_retention(one_shot(15.0, 2.0), curve_of(decay({14: 0.08}), 15.0))  # 2.0-2.2 s
    assert report.opening == 3.0 and report.moments == []
    assert join_retention(one_shot(5.0, 2.0), curve_of(decay({30: 0.08}), 5.0)).opening == 1.0


def test_a_finer_curve_shows_the_same_drop(tmp_path):
    for n in (101, 601, 1201):  # viewers need a second to leave
        t = np.linspace(0.0, 60.0, n)
        values = (45.0 + 55.0 * np.exp(-t / 15.0)) * (1.0 - 0.12 * np.clip(t - 30.0, 0.0, 1.0))
        curve = read_retention(write(tmp_path / "a.csv", table(t, values)), 60.0)
        (moment,) = join_retention(one_shot(60.0), curve).moments
        assert 100 <= len(curve.times) < 200 and moment.start == pytest.approx(30.0, abs=0.6)


def test_a_curve_of_only_a_part_of_the_edit_is_said(tmp_path):
    path = write(tmp_path / "a.csv", table(np.arange(21), 100.0 - 2.0 * np.arange(21)))
    report = join_retention(one_shot(), read_retention(path, 40.0))
    assert "the curve covers 0.0-20.0 s but the edit is 40.0 s long" in report.warnings[0]
    assert report.sections[0].change == pytest.approx(-0.2) and report.sections[1].change is None
    report = join_retention(one_shot(), read_retention(write(tmp_path / "All.csv", studio(decay())), 20.0))
    assert "the curve covers 0.1-19.9 s" in report.warnings[0]


def test_curve_beyond_the_edit_is_not_blamed_on_it():
    """An edit of the first 40 s of an 80 s video: the dip at 60 s is out of its sight."""
    edit = make_edit()
    report = join_retention(edit, curve_of(decay({75: 0.08, 26: 0.08}), duration=80.0))
    assert [m.start for m in report.moments] == [pytest.approx(20.4)]
    values, step = report_signals(curve_of(decay(), 80.0), report.duration)["viewers"]
    assert (len(values) - 1) * step == pytest.approx(40.0, abs=step)


def test_length_of_a_partly_analysed_video_is_unknown():
    edit = make_edit()
    edit.provenance = {"config": {"max_duration": 300.0}}
    assert full_duration(edit) == 40.0
    edit.provenance = {"config": {"max_duration": 40.0}}
    with pytest.raises(RetentionError, match="stopped after 40 s"):
        full_duration(edit)
    edit.media.duration, edit.media.analysis_fps = 40.1, 5.0  # stopped half a frame late
    with pytest.raises(RetentionError, match="stopped after 40 s"):
        full_duration(edit)
    with pytest.raises(RetentionError, match="no shots"):
        join_retention(Edit(), curve_of(decay()))


def test_decisions_are_everything_the_edit_does_in_order():
    assert [(d.time, d.what) for d in edit_decisions(make_edit())] == [
        (10.0, "whip transition"), (10.0, "body section starts"), (12.0, "flash"), (20.0, "cut"), (20.2, "cut"),
        (20.2, "music drop"), (30.0, 'text "WAIT for it, it is wo..."')]
    ids = {d.what: d.id for d in edit_decisions(make_edit())}
    edit = make_edit()
    assert edit.find(ids["whip transition"]).kind == "whip" and edit.find(ids["flash"]).type == "flash"


# --------------------------------------------------------------------------- CLI


def test_cli_retention(tmp_path, capsys):
    edit = make_edit().save(tmp_path / "clip.edit.json")
    curve = write(tmp_path / "Organic.csv", studio(decay({26: 0.08})))
    out = tmp_path / "out"
    assert main(["retention", str(edit), str(curve), "-o", str(out)]) == 0
    captured = capsys.readouterr()
    assert "10.20-10.60 s, body: viewers leave" in captured.out and "hook" in captured.out and not captured.err
    report = RetentionReport.model_validate_json((out / "clip.retention.json").read_text(encoding="utf-8"))
    assert report.video == "clip" and report.curve == "Organic.csv" and len(report.moments) == 1
    page = (out / "clip.retention.html").read_text(encoding="utf-8")
    assert ">viewers<" in page and ">leaving<" in page

    assert main(["retention", str(edit), str(curve), "--duration", "80", "-o", str(out)]) == 0
    assert "20.40-21.20 s, body: viewers leave" in capsys.readouterr().out


def test_cli_keeps_brackets_in_the_name(tmp_path, capsys):
    edit = make_edit().save(tmp_path / "clip [red].edit.json")
    assert main(["retention", str(edit), str(write(tmp_path / "a.csv", studio(decay()))), "-o", str(tmp_path)]) == 0
    assert "clip [red]: 40.0 s" in capsys.readouterr().out


def test_cli_retention_errors(tmp_path, capsys):
    edit = make_edit()
    edit.provenance = {"config": {"max_duration": 40.0}}
    path = edit.save(tmp_path / "clip.edit.json")
    curve = write(tmp_path / "All.csv", studio(decay()))
    for args, message in (([str(path), str(curve)], "give it with --duration"),
                          ([str(path), str(tmp_path / "no.csv"), "--duration", "40"], "cannot read"),
                          ([str(tmp_path / "no.edit.json"), str(curve)], "no such file")):
        assert main(["retention", *args, "-o", str(tmp_path / "out")]) == 1
        assert message in capsys.readouterr().err.replace("\n", " ")
    assert not (tmp_path / "out").exists()
