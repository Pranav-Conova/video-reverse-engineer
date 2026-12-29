"""Tests for the flash check (editast.flashes and ``editast flashcheck``) on synthetic flicker."""

from __future__ import annotations

import subprocess
import weakref
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import pytest

from editast.ast import (
    Edit, Flash, Invert, MediaInfo, Section, Shot, Timeline, Transition, assign_ids, shot_id,
)
from editast.cli import main
from editast.flashes import FlashReport, check_flashes, check_frames, summary_lines
from editast.media import MediaError, VideoWriter, ffmpeg_exe, probe

HEIGHT, WIDTH = 64, 36


def strobe(hz: float, fps: float = 30, seconds: float = 3, low=0, high=255, area: float = 1.0) -> np.ndarray:
    """Frames whose top ``area`` switches between two colours: ``hz`` flashes a second."""
    n = int(seconds * fps)
    frames = np.empty((n, HEIGHT, WIDTH, 3), np.uint8)
    frames[:] = low
    on = np.floor(np.arange(n) * 2 * hz / fps + 1e-9) % 2 == 1
    frames[on, :round(HEIGHT * area)] = high
    return frames


def check(frames: np.ndarray, fps: float = 30, edit: Optional[Edit] = None) -> FlashReport:
    return check_frames(iter(frames), fps, edit)


def blobs(seed: int) -> np.ndarray:
    """A smooth random grey picture that uses the full brightness range."""
    x = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=(HEIGHT, WIDTH)), (0, 0), 5)
    grey = (255 * (x - x.min()) / (x.max() - x.min())).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


def make_edit(bounds: Sequence[float], kinds: Sequence[str]) -> Edit:
    items: list = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        if i:
            items.append(Transition(kind=kinds[i - 1], start=start, end=start + 0.05,
                                    from_shot=shot_id(i - 1), to_shot=shot_id(i)))
        items.append(Shot(index=i, start=start, end=end))
    section = Section(role="body", start=bounds[0], end=bounds[-1], items=items)
    return assign_ids(Edit(media=MediaInfo(source="x.mp4", duration=bounds[-1]), timeline=Timeline(sections=[section])))


# --------------------------------------------------------------------------- the limits


@pytest.mark.parametrize("fps", [24, 25, 29.97, 30, 60])
def test_three_flashes_a_second_pass_and_four_do_not(fps):
    allowed, too_many = check(strobe(3, fps), fps), check(strobe(4, fps), fps)
    assert allowed.verdict == "within_limits" and allowed.peak_flashes == 3.0 and allowed.intervals == []
    assert too_many.verdict == "over_limit" and too_many.peak_flashes in (4.0, 4.5)
    (interval,) = too_many.intervals
    assert (interval.level, interval.kind, interval.area, interval.decisions) == ("over_limit", "general", 1.0, None)
    assert interval.start == pytest.approx(1 / 8, abs=0.05) and interval.end == pytest.approx(2.875, abs=0.05)
    assert interval.flashes == len(too_many.changes) / 2 == pytest.approx(11.5)
    assert [c.direction for c in too_many.changes[:3]] == ["up", "down", "up"]


def test_four_quick_flashes_in_a_calm_video_are_found():
    frames = np.concatenate([strobe(0, seconds=2), strobe(5, seconds=0.8), strobe(0, seconds=2)])
    report = check(frames)
    (interval,) = report.intervals
    assert interval.flashes == 4.0 and report.peak_flashes == 4.0
    assert 2.0 <= interval.start < interval.end <= 2.8 and report.peak_time == interval.start
    three = np.concatenate([strobe(0, seconds=2), strobe(5, seconds=0.6), strobe(0, seconds=2)])
    assert check(three).verdict == "within_limits"  # "isolated single, double, or triple flashes are acceptable"


def test_seven_changes_in_a_second_are_too_many():
    report = check(strobe(3.5))
    assert report.verdict == "over_limit" and report.peak_flashes == 3.5


def test_single_frame_flicker_at_60_fps():
    report = check(strobe(30, fps=60), 60)
    assert report.verdict == "over_limit" and report.peak_flashes == 30.0


def test_part_of_the_frame_counts_from_a_quarter():
    report = check(strobe(8, area=0.3))
    assert report.verdict == "over_limit" and report.intervals[0].area == pytest.approx(0.3, abs=0.01)


@pytest.mark.parametrize("name, frames", [
    ("small area", strobe(8, area=0.24)),
    ("low contrast", strobe(8, low=100, high=125)),
    ("both states bright", strobe(8, low=232, high=255)),
    ("one second fades", np.concatenate([np.full((1, HEIGHT, WIDTH, 3), int(255 * abs(i % 60 - 30) / 30), np.uint8)
                                         for i in range(240)])),
    ("nothing moves", np.full((60, HEIGHT, WIDTH, 3), 128, np.uint8)),
    ("one frame", np.zeros((1, HEIGHT, WIDTH, 3), np.uint8)),
])
def test_harmless_video_is_not_flagged(name, frames):
    report = check(frames)
    assert report.verdict == "within_limits" and report.intervals == [], name
    assert report.peak_flashes <= 1.0


def test_limits_are_relative_luminance_not_pixel_values():
    # 0.10 of the maximum relative luminance above black is sRGB 89 (0.0998) to 90 (0.1022).
    assert check(strobe(5, high=89)).changes == [] and check(strobe(5, high=90)).verdict == "over_limit"
    # The darker image has to be below 0.80: sRGB 230 is 0.791 and 231 is 0.799, 232 is 0.807.
    assert check(strobe(5, low=230, high=255)).verdict == "over_limit"
    assert check(strobe(5, low=232, high=255)).changes == []


def test_flash_that_fades_out_unevenly_is_one_flash():
    picture = blobs(3).astype(float) * 0.7
    frames = []
    for i in range(90):  # a white flash every 10 frames (3 a second) that takes 8 of them to fade
        white = max(0.0, 1.0 - (i % 10) / 8)
        frames.append((picture + (255 - picture) * white).astype(np.uint8))
    report = check(np.stack(frames))
    assert report.peak_flashes == 3.0 and report.verdict == "within_limits"
    assert np.median([c.area for c in report.changes]) > 0.8


def test_changes_that_creep_over_the_frame_are_not_a_flash():
    frames = np.zeros((240, HEIGHT, WIDTH, 3), np.uint8)
    for i, frame in enumerate(frames):  # a white bar wipes in over 1.3 s and out again
        frame[:round(HEIGHT * (1 - abs(i % 80 - 40) / 40))] = 255
    assert check(frames).changes == []


def test_halves_that_flash_in_turn_are_not_counted_twice():
    frames = strobe(3)
    frames[:, HEIGHT // 2:] = 255 - frames[:, :HEIGHT // 2]
    assert check(frames).peak_flashes == 3.0
    faster = strobe(4)
    faster[:, HEIGHT // 2:] = 255 - faster[:, :HEIGHT // 2]
    assert check(faster).verdict == "over_limit"
    late = strobe(1.5)
    late[:, :, WIDTH // 2:] = 255 - late[:, :, WIDTH // 2:]
    late[1:, -6:] = late[:-1, -6:].copy()  # the bottom rows follow one frame later
    assert check(late).peak_flashes == 1.5


def bars(hz: float, phases: Sequence[float], width: float, fps: float = 30, seconds: float = 3) -> np.ndarray:
    """Bars side by side, each ``width`` of the frame, that flash one ``phase`` (in periods) after the other."""
    n, across = int(seconds * fps), 100
    frames = np.zeros((n, 20, across, 3), np.uint8)
    for k, phase in enumerate(phases):
        on = np.floor(2 * (np.arange(n) * hz / fps + phase) + 1e-9) % 2 == 1
        frames[on, :, round(k * width * across):round((k + 1) * width * across)] = 255
    return frames


@pytest.mark.parametrize("hz, phases, width", [
    (5, (0, 0.5), 0.24), (5, (0, 0.5), 0.20), (5, (0, 0.5, 0, 0.5), 0.12), (5, (0, 1 / 3, 2 / 3), 0.20),
    (6, (0, 0.2, 0.4, 0.6, 0.8), 0.20)])
def test_areas_that_flash_in_turn_are_added_up(hz, phases, width):
    report = check(bars(hz, phases, width))
    assert report.verdict == "over_limit" and report.peak_flashes >= 3.5
    interval = report.intervals[0]
    assert interval.kind == "general" and 0.75 * len(phases) * width < interval.area <= len(phases) * width + 0.1
    assert interval.start < 0.3 and interval.end > 2.7 and interval.flashes > 3 * hz - 1.5
    if len(phases) % 2 == 0:  # with an odd number, more than a quarter can change at once
        assert interval.in_turn and any("in turn or a fast movement" in line for line in summary_lines(report))


def test_areas_in_turn_within_the_limits_pass():
    assert check(bars(3, (0, 0.5), 0.24)).verdict == "within_limits"
    assert check(bars(8, (0,), 0.24)).verdict == "within_limits"  # one small area
    apart = np.concatenate([bars(5, (0,), 0.24, seconds=1.2), np.roll(bars(5, (0,), 0.24, seconds=1.2), 50, axis=2)])
    assert check(apart).verdict == "within_limits"  # never both within a second


def test_moving_detail_is_not_flashing():
    """Specks that move over 47% of the frame make more than a quarter of its pixels flicker, but no area flashes."""
    specks = np.kron(np.random.default_rng(1).random((15, 100)) < 0.15, np.ones((2, 2))) * 200
    frames = np.zeros((90, 64, 100, 3), np.uint8)
    for k, frame in enumerate(frames):
        frame[:30] = np.roll(specks, 2 * k, axis=1)[:, :100, None]
    changes = np.count_nonzero(np.diff(frames[:31, ..., 0].astype(int), axis=0), axis=0)
    assert (changes > 6).mean() > 0.25 and check(frames).verdict == "within_limits"


def test_in_turn_is_not_listed_beside_the_same_flashing_of_the_whole_frame():
    assert [i.in_turn for i in check(strobe(5)).intervals] == [False]


@pytest.mark.parametrize("fps", [12.5, 14.4, 23.976, 24.4, 29.4, 29.97, 30, 59.94])
def test_one_second_is_never_too_short(fps):
    """Seven changes in just under a second, at frame rates that round down and up."""
    last = int(np.ceil(fps - 1e-6)) - 1  # frames that still are less than a second apart
    at = np.round(np.linspace(0, last, 7)).astype(int) + 2
    frames = np.zeros((int(4 * fps), 8, 8, 3), np.uint8)
    for k, frame in enumerate(at):
        frames[frame:] = 255 * (k % 2 == 0)
    assert check(frames, fps).verdict == "over_limit"
    assert (at[-1] - at[0]) / fps < 1.0


def test_flashing_within_the_limits_for_long_is_a_warning():
    report = check(strobe(2.5, seconds=6))
    assert report.verdict == "extended"
    (interval,) = report.intervals
    assert interval.level == "extended" and interval.end - interval.start > 5.0
    assert any("more than 5 s" in line for line in summary_lines(report))
    assert [i.level for i in check(strobe(5, seconds=8)).intervals] == ["over_limit"]  # not listed a second time
    assert check(strobe(2.5, seconds=5)).verdict == "within_limits"
    assert check(strobe(1.5, seconds=12)).verdict == "within_limits"


# --------------------------------------------------------------------------- red


def test_red_strobe_is_flagged_as_red():
    both = check(strobe(5, high=(255, 0, 0)))  # pure red on black is also a luminance change of 0.21
    assert {i.kind for i in both.intervals} == {"red", "general"}
    dark = check(strobe(5, high=(150, 0, 0)))  # luminance change of only 0.06
    assert {i.kind for i in dark.intervals} == {"red"} and dark.verdict == "over_limit"
    assert {c.kind for c in dark.changes} == {"red"}


def test_red_needs_a_saturated_red_and_a_large_change_of_colour():
    assert check(strobe(5, low=(0, 145, 0), high=(255, 0, 0))).intervals[0].kind == "red"  # equal luminance
    pink = check(strobe(5, low=(0, 0, 200), high=(218, 89, 124)))  # R is only 70% of this one
    assert {i.kind for i in pink.intervals} == {"general"}
    assert check(strobe(5, low=(255, 100, 0), high=(255, 0, 0))).changes == []  # orange and red: only 0.09 apart
    assert check(strobe(5, low=(110, 0, 0), high=(140, 0, 0))).changes == []  # red on red
    assert check(strobe(5, low=(0, 0, 90), high=(90, 0, 90))).changes == []  # blue and purple
    assert check(strobe(5, high=(20, 0, 0))).changes == []  # noise in black


# --------------------------------------------------------------------------- edits


def test_fast_cuts_between_dark_and_bright_shots_flash():
    dark, bright = np.full((HEIGHT, WIDTH, 3), 20, np.uint8), np.full((HEIGHT, WIDTH, 3), 200, np.uint8)
    stutter = np.stack([(dark, bright)[(i // 3) % 2] for i in range(60)])  # 10 cuts a second
    on_the_beat = np.stack([(dark, bright)[(i // 8) % 2] for i in range(120)])  # 3.75 cuts a second
    assert check(stutter).verdict == "over_limit" and check(stutter).peak_flashes == 5.0
    assert check(on_the_beat).verdict == "within_limits"


def test_cuts_between_mixed_pictures_count_once_each():
    """Half the frame gets brighter and half darker at such a cut: that is one change, not two."""
    report = check(np.stack([blobs(i // 5) for i in range(150)]))  # 6 cuts a second
    cuts = {round(i / 30, 4) for i in range(5, 150, 5)}
    assert {c.time for c in report.changes} <= cuts and len(report.changes) == len({c.time for c in report.changes})
    assert report.verdict == "within_limits"


def test_decisions_of_the_edit_are_named():
    edit = make_edit([0.0, 1.0, 1.1, 1.3, 1.5, 1.7, 3.0], ["cut", "flash", "flash", "flash", "cut"])
    edit.shots()[2].effects.append(Flash(start=1.2, end=1.25))
    edit.shots()[5].effects += [Invert(start=1.75, end=1.8), Flash(start=2.6, end=2.7)]
    assign_ids(edit)
    calm = strobe(0, seconds=1)
    report = check(np.concatenate([calm, strobe(5, seconds=0.8), calm, strobe(0, seconds=0.2)]), edit=edit)
    (interval,) = report.intervals
    found = [(d.kind, d.role) for d in interval.decisions]
    assert found.count(("flash", "transition")) == 3 and ("flash", "effect") in found and ("invert", "effect") in found
    assert not any(d.start > 2.0 for d in interval.decisions) and report.warnings == []
    text = "\n".join(summary_lines(report))
    assert "in the edit: 1 flash effect (s3.flash1), 3 flash transitions (t2, t3, t4), 1 invert effect" in text

    empty = check(strobe(5), edit=make_edit([0.0, 9.0], []))
    assert empty.intervals[0].decisions == [] and "the footage itself flashes" in "\n".join(summary_lines(empty))
    assert "is it the edit of this video?" in empty.warnings[0]


def test_wording_never_promises_safety():
    for frames in (strobe(1), strobe(5), strobe(2.5, seconds=6)):
        text = "\n".join(summary_lines(check(frames)))
        assert "not a certified test" in text
        assert "safe" not in text.lower().replace("safety", "")
    assert summary_lines(check(strobe(1)))[0].startswith("no flashing above the limits found")


# --------------------------------------------------------------------------- files and CLI


def encode(path: Path, frames: np.ndarray, fps: float = 30) -> Path:
    big = np.repeat(np.repeat(frames, 3, axis=1), 3, axis=2)
    with VideoWriter(path, big.shape[2], big.shape[1], fps) as writer:
        for frame in big:
            writer.write(frame)
    return path


def test_a_variable_frame_rate_does_not_hide_flashes(tmp_path):
    calm = strobe(0, seconds=4.5, low=40)
    frames = np.concatenate([calm, strobe(7.5, seconds=1, low=40), calm])
    steady, varying = encode(tmp_path / "steady.mp4", frames), tmp_path / "varying.mp4"
    subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(steady), "-vf", "mpdecimate=max=30", str(varying)],
                   check=True)
    info = probe(varying)
    assert info.fps < 10 and info.base_fps == pytest.approx(30)
    for path in (steady, varying):
        report = check_flashes(path)
        assert report.verdict == "over_limit" and report.intervals[0].start == pytest.approx(4.5, abs=0.2)


def test_fine_checkerboard_is_exempt(tmp_path):
    """WCAG exempts "an alternating checkerboard pattern" of tiny squares: its brightness stays the same overall."""
    board = np.kron(np.indices((512, 288)).sum(axis=0) % 2, np.ones((2, 2), int)) * 255
    pair = [np.repeat(b.astype(np.uint8)[..., None], 3, axis=2) for b in (board, 255 - board)]
    with VideoWriter(tmp_path / "board.mp4", 576, 1024, 30) as writer:
        for i in range(30):
            writer.write(pair[i // 3 % 2])
    assert check_flashes(tmp_path / "board.mp4").changes == []


def test_cli_flags_a_strobe(tmp_path, capsys):
    calm = strobe(0, seconds=1)
    video = encode(tmp_path / "party.mp4", np.concatenate([calm, strobe(6, seconds=1), calm]))
    edit = make_edit([0.0, 1.1, 1.3, 1.5, 3.0], ["flash", "cut", "flash"]).save(tmp_path / "party.edit.json")
    assert main(["flashcheck", str(video), "--edit", str(edit), "-o", str(tmp_path / "out")]) == 1
    out = capsys.readouterr().out
    assert "party.mp4: 3.0 s, 90 frames at 30 fps" in out and "over the limit: " in out
    assert "2 flash transitions (t1, t3), 1 cut (t2)" in out and "not a certified test" in out
    report = FlashReport.model_validate_json((tmp_path / "out" / "party.flashes.json").read_text(encoding="utf-8"))
    assert report.verdict == "over_limit" and report.source == "party.mp4" and report.frame_size == (54, 96)
    assert report.peak_flashes == check_flashes(video).peak_flashes >= 5.0
    assert 0.9 < report.intervals[0].start < report.intervals[0].end < 2.1


def test_cli_passes_a_calm_video_and_writes_nothing_without_o(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    encode(tmp_path / "calm.mp4", strobe(1, seconds=2))
    assert main(["flashcheck", "calm.mp4"]) == 0
    assert "no flashing above the limits found (fastest: 1 flashes in the second from " in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["calm.mp4"]


def test_cli_errors(tmp_path, capsys):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    video = encode(tmp_path / "ok.mp4", strobe(1, seconds=1))
    for args, message in (([str(tmp_path / "missing.mp4")], "no such video file"), ([str(broken)], "could not read"),
                          ([str(video), "--edit", str(tmp_path / "missing.json")], "no such file")):
        assert main(["flashcheck", *args]) == 1
        err = capsys.readouterr().err
        assert message in err.replace("\n", " ") and "Traceback" not in err and "MediaError" not in err


def test_video_without_frames_or_picture_is_an_error(tmp_path):
    from editast.media import write_wav

    with pytest.raises(MediaError, match="no frames"):
        check_frames(iter(()), 30.0)
    with pytest.raises(MediaError, match="no video stream"):
        check_flashes(write_wav(tmp_path / "song.wav", np.zeros(4000), 8000))


def test_frames_are_streamed():
    """Memory must not grow with the length of the video: no frame is kept once the next ones arrive."""
    seen: list = []

    def stream():
        for frame in strobe(5, seconds=4):
            assert sum(ref() is not None for ref in seen) <= 2
            frame = frame.copy()
            seen.append(weakref.ref(frame))
            yield frame

    assert check_frames(stream(), 30.0).frames == len(seen) == 120
