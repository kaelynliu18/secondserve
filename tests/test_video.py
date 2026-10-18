"""Video reader: a synthetic 240 fps clip with sound, frames and clicks at known times."""

from fractions import Fraction

import av
import numpy as np

from secondserve.capture.sync import audio_offset
from secondserve.capture.video import iter_frames, read_audio, upright, video_info

FPS, RATE, N = 240, 48000, 120  # half a second of video
FLASH = 50  # frame index of a white flash, with a click at the same moment


def _write_clip(path, flash=FLASH, delay_s=0.0):
    """Frame k: grey level 2k (k != flash), white at `flash`; one click at flash / FPS
    + delay_s seconds of sound."""
    with av.open(str(path), "w") as c:
        vs = c.add_stream("libx264", rate=FPS)
        vs.width, vs.height, vs.pix_fmt = 64, 48, "yuv420p"
        vs.time_base = Fraction(1, FPS)
        vs.options = {"crf": "0"}
        aus = c.add_stream("aac", rate=RATE)
        aus.layout = "mono"
        for k in range(N):
            img = np.full((48, 64, 3), 255 if k == flash else 2 * k, np.uint8)
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            fr.pts = k
            c.mux(vs.encode(fr))
        c.mux(vs.encode())
        sound = np.random.default_rng(0).normal(0, 1e-3, int(N / FPS * RATE)).astype(np.float32)
        i = int(round((flash / FPS + delay_s) * RATE))
        sound[i : i + 24] += 0.8 * np.hanning(24).astype(np.float32)
        for s in range(0, len(sound), 1024):
            fr = av.AudioFrame.from_ndarray(sound[None, s : s + 1024], format="flt", layout="mono")
            fr.rate, fr.pts = RATE, s
            c.mux(aus.encode(fr))
        c.mux(aus.encode())


def test_frames_timestamps_and_info(tmp_path):
    p = tmp_path / "clip.mov"
    _write_clip(p)
    info = video_info(p)
    assert abs(info.fps - FPS) < 0.5 and info.slow_motion
    assert (info.width, info.height, info.n_frames, info.rotation) == (64, 48, N, 0)
    ts, levels = zip(*[(t, f.mean()) for t, f in iter_frames(p)], strict=True)
    assert len(ts) == N
    np.testing.assert_allclose(ts, np.arange(N) / FPS, atol=1e-6)
    assert int(np.argmax(levels)) == FLASH
    sub = [t for t, _ in iter_frames(p, 0.1, 0.2)]
    assert len(sub) == 24 and abs(sub[0] - 0.1) < 1e-6


def test_audio_on_video_clock(tmp_path):
    """The click is heard at the flash frame's time, within 1 ms (AAC adds priming
    samples, which the reader must account for)."""
    p = tmp_path / "clip.mov"
    _write_clip(p)
    audio, rate, t0 = read_audio(p)
    assert rate == RATE
    t_click = t0 + int(np.argmax(np.abs(audio))) / rate
    assert abs(t_click - FLASH / FPS) < 1e-3


def test_two_phones_offset(tmp_path):
    """Phone b started 10 frames later: the audio offset matches the frame offset."""
    a, b = tmp_path / "a.mov", tmp_path / "b.mov"
    _write_clip(a, flash=60)
    _write_clip(b, flash=50)
    (sa, rate, ta), (sb, _, tb) = read_audio(a), read_audio(b)
    off = audio_offset(sa, sb, rate, max_lag_s=0.4) + (ta - tb)
    assert abs(off - 10 / FPS) < 1e-3


def test_upright_portrait():
    """An upright iPhone stores landscape pixels with rotation -90: turned clockwise."""
    stored = np.arange(6).reshape(2, 3, 1)  # landscape, top row 0 1 2
    up = upright(stored, -90)
    assert up.shape[:2] == (3, 2)
    assert up[0, :, 0].tolist() == [3, 0]  # clockwise: the left column becomes the top row
    assert upright(stored, 0) is stored
