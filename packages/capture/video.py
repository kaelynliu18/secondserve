"""Read a phone recording: frames, their timestamps and the sound, on one clock.

A 240 fps 1080p clip is about 6 MB a frame decoded, so frames are streamed, never all held
in memory. Times come from each frame's own timestamp, not index / fps, because phones can
record at a slightly variable rate. All times are seconds on the video's clock, with the
first video frame at 0; the audio is placed on the same clock, so `sync.audio_offset`
between two phones' audio is also the offset between their frames.

Phones held upright store landscape pixels plus a rotation tag; frames are turned upright
here so keypoints are in the pixels the player sees on screen.

Frames: (H, W, 3) uint8, BGR (what the keypoint detector takes). Audio: (N,) float32 mono,
in [-1, 1].
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

MIN_FPS = 100.0  # below this the clip is not a slow-motion original (see capture guide)


@dataclass
class VideoInfo:
    """fps: median frame rate from timestamps; width, height: upright pixels; rotation:
    degrees the stored frames are turned to stand upright; duration: seconds."""

    path: Path
    fps: float
    width: int
    height: int
    rotation: int
    n_frames: int
    duration: float

    @property
    def slow_motion(self) -> bool:
        return self.fps >= MIN_FPS


def upright(img: np.ndarray, rotation: int) -> np.ndarray:
    """Turn a stored (H, W, C) frame upright. rotation: the stream's display-matrix angle in
    degrees, counter-clockwise (FFmpeg convention; an upright iPhone records -90)."""
    k = int(round(rotation / 90.0)) % 4
    return np.ascontiguousarray(np.rot90(img, k)) if k else img


def _start(stream: av.stream.Stream) -> float:
    return float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0


def iter_frames(path: str | Path, start_s: float = 0.0, stop_s: float = np.inf
                ) -> Iterator[tuple[float, np.ndarray]]:  # fmt: skip
    """Yield (t, frame) for frames with start_s <= t < stop_s. t: seconds from the first
    video frame; frame: (H, W, 3) uint8 BGR, upright."""
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        t0 = _start(vs)
        for fr in c.decode(vs):
            if fr.time is None:
                continue
            t = fr.time - t0
            if t < start_s:
                continue
            if t >= stop_s:
                break
            yield t, upright(fr.to_ndarray(format="bgr24"), int(fr.rotation or 0))


def video_info(path: str | Path) -> VideoInfo:
    """Frame rate, upright size, rotation and frame count (from the packet timestamps, no
    decoding)."""
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        pts = sorted(p.pts for p in c.demux(vs) if p.pts is not None and p.size > 0)
        ts = np.asarray(pts, float) * float(vs.time_base)
        c.seek(0)
        fr = next(c.decode(vs))
        rot = int(fr.rotation or 0)
        h, w = upright(np.zeros((vs.height, vs.width, 1), np.uint8), rot).shape[:2]
    fps = 1.0 / float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
    dur = float(ts[-1] - ts[0] + 1.0 / fps) if fps else 0.0
    return VideoInfo(Path(path), fps, w, h, rot, len(ts), dur)


def read_audio(path: str | Path) -> tuple[np.ndarray, float, float]:
    """(audio, rate, t0): mono float32 samples, sample rate in Hz, and the time of the first
    sample in seconds on the video clock (first video frame at 0)."""
    with av.open(str(path)) as c:
        if not c.streams.audio:
            raise ValueError(f"{path} has no audio track; the phones are synced by sound")
        a = c.streams.audio[0]
        v0 = _start(c.streams.video[0]) if c.streams.video else 0.0
        rs = av.AudioResampler(format="flt", layout="mono")
        chunks, first = [], None
        for fr in c.decode(a):
            if first is None and fr.time is not None:
                first = fr.time
            for out in rs.resample(fr):
                chunks.append(out.to_ndarray().ravel())
        for out in rs.resample(None):
            chunks.append(out.to_ndarray().ravel())
        rate = float(a.rate)
    audio = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    t0 = (first if first is not None else _start(a)) - v0
    return audio, rate, float(t0)
