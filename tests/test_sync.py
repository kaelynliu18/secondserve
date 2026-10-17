from __future__ import annotations

import numpy as np

from secondserve.capture.sync import audio_offset, travel_correction

RATE = 48000.0


def _court_audio(events_s, n_s, rng, gain):
    """Background rumble plus a short sharp burst (clap or ball impact) at each event time."""
    n = int(n_s * RATE)
    noise = np.cumsum(rng.normal(0, 1, n))  # low-frequency rumble
    noise = 0.02 * (noise - np.convolve(noise, np.ones(4801) / 4801, "same"))
    x = noise + 0.01 * rng.normal(0, 1, n)
    for t in events_s:
        i = int(round(t * RATE))
        m = int(0.004 * RATE)
        x[i : i + m] += gain * rng.normal(0, 1, m) * np.exp(-np.arange(m) / (0.0008 * RATE))
    return x


def test_offset_between_two_phones_is_recovered_to_a_fraction_of_a_frame() -> None:
    """Known answer: phone b starts 0.37352 s after phone a; a clap and five ball impacts,
    different loudness per phone, wind-like noise and a sound only phone a hears. The offset
    is recovered within 0.2 ms (a frame at 240 fps is 4.2 ms)."""
    rng = np.random.default_rng(0)
    events = [1.0, 3.21, 6.07, 8.94, 11.6, 14.33]
    offset = 0.37352
    a = _court_audio(events + [5.0], 18.0, rng, gain=1.0)  # 5.0 s: a ball from the next court
    b = _court_audio([t - offset for t in events], 18.0, rng, gain=0.4)
    assert abs(audio_offset(a, b, RATE) - offset) < 2e-4
    assert abs(audio_offset(b, a, RATE) + offset) < 2e-4


def test_travel_correction_sign() -> None:
    """A phone 3.43 m farther from the player hears everything 10 ms later."""
    assert np.isclose(travel_correction(5.0, 8.43), 0.01)
