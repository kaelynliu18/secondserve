"""Line up two phone recordings in time from their sound.

The clap at the start and each ball impact are sharp sounds both phones hear. Each audio
track becomes an onset envelope (energy of the high-passed signal, smoothed over about 1 ms,
so steady noise such as wind or traffic flattens out and sharp onsets stand out), and the
offset is the lag that best lines the two envelopes up (cross-correlation, refined to a
fraction of a sample by a parabola through the peak). Sound travel time differs between the
phones (2.9 ms per metre of extra distance), so the offset can be corrected for each phone's
distance from the player.

Times: seconds. Audio: 1D float arrays at a known sample rate.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

SPEED_OF_SOUND = 343.0  # m/s, at 20 degrees C


def onset_envelope(audio: np.ndarray, rate: float, smooth_s: float = 0.001) -> np.ndarray:
    """(N,) envelope: energy above 1 kHz, smoothed over `smooth_s`, scaled to unit max."""
    sos = butter(4, 1000.0 / (rate / 2), btype="high", output="sos")
    e = sosfiltfilt(sos, audio) ** 2
    n = max(1, int(smooth_s * rate))
    e = np.convolve(e, np.ones(n) / n, mode="same")
    e = np.maximum(np.diff(e, prepend=e[0]), 0.0)  # rises only: onsets, not decays
    return e / (e.max() + 1e-12)


def audio_offset(a: np.ndarray, b: np.ndarray, rate: float, max_lag_s: float = 5.0) -> float:
    """Seconds by which recording b starts AFTER recording a (positive: b started later, so
    an event at time t in a appears at t - offset in b)."""
    ea, eb = onset_envelope(a, rate), onset_envelope(b, rate)
    c = fftconvolve(ea, eb[::-1], mode="full")  # c[k] at lag k - (len(eb) - 1)
    lags = np.arange(len(c)) - (len(eb) - 1)
    keep = np.abs(lags) <= max_lag_s * rate
    i = int(np.argmax(np.where(keep, c, -np.inf)))
    frac = 0.0
    if 0 < i < len(c) - 1:  # parabola through the peak and its neighbours
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return float((lags[i] + frac) / rate)


def travel_correction(dist_a_m: float, dist_b_m: float) -> float:
    """Seconds to add to `audio_offset` so it compares the moments the sound was MADE: a
    phone farther from the player hears each event later."""
    return (dist_b_m - dist_a_m) / SPEED_OF_SOUND
