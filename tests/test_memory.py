"""Decoding and frame features stay lean, and give the same numbers as the whole-array formulas."""

import tracemalloc

import numpy as np
import pytest

from editast import media
from editast.context import compute_features, to_gray


def _frames(n, h=48, w=32):
    return np.random.default_rng(0).integers(0, 256, (n, h, w, 3), dtype=np.uint8)


def test_features_match_the_whole_array_formulas():
    frames = _frames(9)
    gray = to_gray(frames)
    f = compute_features(frames, gray)
    flat = gray.reshape(9, -1)
    np.testing.assert_allclose(f.luma_mean, flat.mean(axis=1) / 255.0, rtol=1e-12)
    np.testing.assert_allclose(f.luma_std, flat.std(axis=1) / 255.0, rtol=1e-12)
    np.testing.assert_allclose(f.rgb_mean, frames.reshape(9, -1, 3).mean(axis=1) / 255.0, rtol=1e-12)
    step = np.abs(np.diff(flat.astype(np.int16), axis=0)).mean(axis=1) / 255.0
    np.testing.assert_allclose(f.diff, np.r_[0.0, step], rtol=1e-12)


def test_features_do_not_copy_the_video():
    frames = _frames(200, 160, 90)
    gray = to_gray(frames)
    compute_features(frames[:2], gray[:2])  # warm up
    tracemalloc.start()
    try:
        compute_features(frames, gray)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < gray.nbytes


@pytest.mark.parametrize("n", [1, 64, 65, 130])  # around the growth step of read_video
def test_read_video_returns_every_frame(tmp_path, n):
    path = tmp_path / "clip.mp4"
    with media.VideoWriter(path, 32, 48, 30) as vw:
        for i in range(n):
            vw.write(np.full((48, 32, 3), i, np.uint8))
    out = media.read_video(path, size=(32, 48))
    assert out.shape == (n, 48, 32, 3)
    np.testing.assert_allclose(out.mean(axis=(1, 2, 3)), np.arange(n), atol=4)


@pytest.mark.parametrize("value, expected", [("", None), ("x", None), ("0", 1), ("1", 1), ("3", 3)])
def test_ffmpeg_threads_setting(monkeypatch, value, expected):
    monkeypatch.setenv("EDITAST_FFMPEG_THREADS", value)
    assert media.ffmpeg_threads() == expected


def test_one_thread_writes_and_reads_the_same_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("EDITAST_FFMPEG_THREADS", "1")
    path = tmp_path / "clip.mp4"
    with media.VideoWriter(path, 32, 48, 30) as vw:
        for i in range(20):
            vw.write(np.full((48, 32, 3), i * 10, np.uint8))
    out = media.read_video(path, size=(32, 48))
    np.testing.assert_allclose(out.mean(axis=(1, 2, 3)), np.arange(20) * 10, atol=4)
