"""Simulate what happens between a speaker and a phone in a noisy room.

Each function takes and returns float32 samples at SAMPLE_RATE. `realistic`
chains them: room reverb, a phone microphone's band-pass, background noise
made of people talking (other songs, low-passed) plus pink noise, automatic
gain, and clipping.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from .fingerprint import SAMPLE_RATE


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def pink_noise(rng, n: int) -> np.ndarray:
    white = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(white))
    white[1:] /= np.sqrt(f[1:])
    return np.fft.irfft(white, n).astype(np.float32)


def add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    noise = noise[: len(x)]
    gain = rms(x) / (rms(noise) * 10 ** (snr_db / 20))
    return (x + gain * noise).astype(np.float32)


def reverb(rng, x: np.ndarray, rt60: float = 0.5, wet: float = 0.4, sr: int = SAMPLE_RATE) -> np.ndarray:
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    y = fftconvolve(x, ir)[: len(x)]
    y = (1 - wet) * x + wet * y / (rms(y) / rms(x) + 1e-9)
    return y.astype(np.float32)


def phone_mic(x: np.ndarray, lo: float = 300, hi: float = 3400, sr: int = SAMPLE_RATE) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def clip(x: np.ndarray, drive: float = 3.0) -> np.ndarray:
    x = x / (np.abs(x).max() + 1e-9) * drive
    return np.clip(x, -1, 1).astype(np.float32)


def babble(rng, others: list[np.ndarray], n: int) -> np.ndarray:
    """Crowd-like background: several other tracks, muffled, plus pink noise."""
    sos = butter(2, 1500, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    mix = pink_noise(rng, n) * 0.5
    for o in others:
        start = int(rng.integers(0, max(1, len(o) - n)))
        seg = o[start:start + n]
        mix[: len(seg)] += sosfilt(sos, seg).astype(np.float32) / (rms(seg) + 1e-9) * 0.3
    return mix


def realistic(rng, x: np.ndarray, snr_db: float, others: list[np.ndarray]) -> np.ndarray:
    y = reverb(rng, x, rt60=rng.uniform(0.3, 0.8))
    y = add_noise(y, babble(rng, others, len(y)), snr_db)
    y = phone_mic(y)
    y = clip(y, drive=rng.uniform(1.0, 2.5))
    return y
