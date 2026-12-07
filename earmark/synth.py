"""Procedural music generator used to build large, reproducible test libraries.

Real music can't be redistributed in a repo, so the benchmark uses 10,000
generated tracks. They are deliberately *hard* to tell apart: every song
draws from the same six chord progressions, the same handful of scales,
similar tempos and similar instruments, the way pop songs share structure.
A fingerprint that only captured "key + tempo + chords" would fail here.
"""
from __future__ import annotations

import numpy as np

from .fingerprint import SAMPLE_RATE

PROGRESSIONS = [  # scale degrees, 0-based
    [0, 4, 5, 3],   # I V vi IV
    [5, 3, 0, 4],   # vi IV I V
    [0, 5, 3, 4],   # I vi IV V
    [1, 4, 0, 0],   # ii V I I
    [0, 3, 4, 3],   # I IV V IV
    [5, 4, 3, 4],   # vi V IV V
]
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10], "dorian": [0, 2, 3, 5, 7, 9, 10]}


def midi_hz(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def _tone(rng, freq, dur, sr, harmonics, attack=0.01, release=0.15, vibrato=0.0):
    n = int(dur * sr)
    t = np.arange(n) / sr
    phase = 2 * np.pi * freq * t
    if vibrato:
        phase += vibrato * np.sin(2 * np.pi * 5.5 * t)
    sig = np.zeros(n, np.float32)
    for k, a in enumerate(harmonics, start=1):
        if freq * k < sr / 2:
            sig += a * np.sin(k * phase).astype(np.float32)
    env = np.ones(n, np.float32)
    na, nr = max(1, int(attack * sr)), max(1, int(min(release, dur / 2) * sr))
    env[:na] = np.linspace(0, 1, na)
    env[-nr:] *= np.linspace(1, 0, nr)
    env *= np.exp(-t * rng.uniform(0.5, 3.0)).astype(np.float32)
    return sig * env


def _drum_kit(rng, sr):
    """Each song gets its own drum sounds (tuning, decay, tone), like real records."""
    k_base, k_sweep, k_decay = rng.uniform(40, 70), rng.uniform(60, 160), rng.uniform(8, 16)
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    f = k_sweep * np.exp(-t * rng.uniform(12, 30)) + k_base
    kick = (np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * k_decay)).astype(np.float32)
    s_tone, s_decay = rng.uniform(150, 260), rng.uniform(18, 35)
    h_decay, h_tilt = rng.uniform(50, 120), rng.uniform(0.5, 1.0)

    def snare(rng):
        n = int(0.18 * sr)
        t = np.arange(n) / sr
        body = 0.4 * np.sin(2 * np.pi * s_tone * t)
        return ((rng.standard_normal(n) * 0.6 + body) * np.exp(-t * s_decay)).astype(np.float32) * 0.5

    def hat(rng):
        n = int(0.05 * sr)
        t = np.arange(n) / sr
        x = rng.standard_normal(n)
        x = x - h_tilt * np.concatenate([[0], x[:-1]])  # high-pass with per-song brightness
        return (x * np.exp(-t * h_decay)).astype(np.float32) * 0.5

    return {"kick": lambda rng: kick, "snare": snare, "hat": hat}


def song(seed: int, seconds: float = 30.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    out = np.zeros(n + sr, np.float32)
    bpm = rng.uniform(72, 150)
    beat = 60 / bpm
    root = int(rng.integers(40, 52))
    scale = SCALES[rng.choice(list(SCALES))]
    prog = PROGRESSIONS[rng.integers(len(PROGRESSIONS))]
    timbre = lambda: rng.dirichlet(np.ones(6) * rng.uniform(0.3, 2)) * 1.5  # noqa: E731

    def degree(d, octave=0):
        return root + 12 * (octave + d // 7) + scale[d % 7]

    def put(sig, start):
        i = int(start * sr)
        if i < n:
            m = min(len(sig), len(out) - i)
            out[i:i + m] += sig[:m]

    bass_t, pad_t, lead_t = timbre(), timbre(), timbre()
    kit = _drum_kit(rng, sr)
    bar = 4 * beat
    swing = rng.uniform(0, 0.15)
    t0, ci = 0.0, 0
    while t0 < seconds:
        chord = prog[ci % len(prog)]
        # pad chord: triad held for the bar
        for k in (0, 2, 4):
            put(0.12 * _tone(rng, midi_hz(degree(chord + k, 1)), bar, sr, pad_t, attack=0.08, release=0.3), t0)
        # bass: root on beats, occasional fifth
        for b in range(4):
            d = chord + (4 if rng.random() < 0.25 else 0)
            put(0.3 * _tone(rng, midi_hz(degree(d, 0)), beat * 0.9, sr, bass_t), t0 + b * beat)
        # lead melody: random walk over the scale, eighth/quarter notes
        tt, d = t0, chord + 7
        while tt < t0 + bar:
            step = beat * (0.5 if rng.random() < 0.6 else 1.0)
            d = int(np.clip(d + rng.integers(-2, 3), 5, 20))
            if rng.random() < 0.85:
                put(0.2 * _tone(rng, midi_hz(degree(d, 1)), step * 0.95, sr, lead_t, vibrato=0.3), tt)
            tt += step
        # drums
        for b in range(8):
            when = t0 + b * beat / 2 + (swing * beat / 2 if b % 2 else 0)
            put(0.5 * kit["hat"](rng), when)
            if b % 4 == 0:
                put(0.8 * kit["kick"](rng), when)
            if b % 4 == 2:
                put(0.5 * kit["snare"](rng), when)
        t0 += bar
        ci += 1
    out = out[:n]
    return (out / (np.abs(out).max() + 1e-9) * 0.9).astype(np.float32)
