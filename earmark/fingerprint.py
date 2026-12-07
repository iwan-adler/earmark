"""Audio fingerprinting with spectrogram peak constellations.

The idea, from Avery Wang's 2003 Shazam paper: the loudest time-frequency
points of a recording survive noise, reverb, cheap microphones and lossy
compression much better than anything else about the signal. So:

1. compute a spectrogram,
2. keep only local maxima ("constellation"), a few dozen per second,
3. pair each peak (the anchor) with a few peaks shortly after it, and hash
   (anchor freq, target freq, time gap) into 24 bits.

A pair hash is far more specific than a single peak, and because it encodes a
time *difference* it does not depend on where in the song the clip starts.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

SAMPLE_RATE = 11025          # plenty for fingerprinting; 4x less work than 44.1k
N_FFT = 1024                 # 93 ms window, 10.8 Hz bins
HOP = 256                    # 23 ms between frames
MIN_BIN, MAX_BIN = 10, 372   # ~110 Hz .. ~4 kHz: the band phone mics capture
PEAK_NEIGHBORHOOD = (25, 11) # (freq bins, frames) a peak must dominate
PEAKS_PER_SECOND = 32
FAN_OUT = 6                  # target peaks paired with each anchor
MIN_DT, MAX_DT = 1, 63       # target zone, in frames (fits in 6 bits)
MAX_DF = 128                 # target must be within this many bins of the anchor

FRAMES_PER_SECOND = SAMPLE_RATE / HOP


def spectrogram(x: np.ndarray) -> np.ndarray:
    """Log-magnitude STFT, shape (bins, frames)."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(N_FFT).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames, axis=1)).T
    return 20 * np.log10(mag + 1e-6)


def find_peaks(spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Constellation map: (frame indices, bin indices) of the strongest local maxima."""
    band = spec[MIN_BIN:MAX_BIN]
    local_max = maximum_filter(band, size=PEAK_NEIGHBORHOOD, mode="constant", cval=-np.inf) == band
    # ignore near-silence and flat regions
    floor = np.median(band) + 6
    cand = local_max & (band > floor)
    f, t = np.nonzero(cand)
    if len(t) == 0:
        return t, f
    amp = band[f, t]
    # cap density: keep the strongest PEAKS_PER_SECOND in every one-second slice
    sec = (t / FRAMES_PER_SECOND).astype(np.int64)
    order = np.lexsort((-amp, sec))
    sec_sorted = sec[order]
    starts = np.searchsorted(sec_sorted, sec_sorted, side="left")
    rank = np.arange(len(order)) - starts
    keep = order[rank < PEAKS_PER_SECOND]
    t, f = t[keep], f[keep] + MIN_BIN
    o = np.lexsort((f, t))
    return t[o], f[o]


def pair_hashes(t: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combinatorial hashes: (24-bit hash, anchor frame) for each anchor/target pair."""
    hashes, times = [], []
    n = len(t)
    # vectorised over anchors: compare each peak with the next k peaks in time order
    for k in range(1, 4 * FAN_OUT):
        if k >= n:
            break
        a, b = np.arange(n - k), np.arange(k, n)
        dt = t[b] - t[a]
        df = f[b].astype(np.int64) - f[a]
        ok = (dt >= MIN_DT) & (dt <= MAX_DT) & (np.abs(df) < MAX_DF)
        hashes.append(np.stack([a[ok], b[ok]], 1))
    if not hashes:
        return np.zeros(0, np.uint32), np.zeros(0, np.uint32)
    pairs = np.concatenate(hashes)
    # limit fan-out: keep the FAN_OUT nearest targets of each anchor
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    first = np.searchsorted(pairs[:, 0], pairs[:, 0], side="left")
    pairs = pairs[(np.arange(len(pairs)) - first) < FAN_OUT]
    a, b = pairs[:, 0], pairs[:, 1]
    h = (f[a].astype(np.uint32) << 15) | (f[b].astype(np.uint32) << 6) | (t[b] - t[a]).astype(np.uint32)
    return h.astype(np.uint32), t[a].astype(np.uint32)


def fingerprint(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Audio samples at SAMPLE_RATE -> (hashes, anchor times in frames)."""
    t, f = find_peaks(spectrogram(x))
    return pair_hashes(t, f)
