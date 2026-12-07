"""Load any audio file as mono float32 at SAMPLE_RATE.

WAV files are read directly; everything else (mp3, m4a, flac, ogg, webm from a
browser recording, ...) goes through ffmpeg if it is installed.
"""
from __future__ import annotations

import io
import shutil
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .fingerprint import SAMPLE_RATE

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".webm", ".wma"}


def to_mono_float(data: np.ndarray) -> np.ndarray:
    if data.dtype.kind == "i":
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    elif data.dtype.kind == "u":
        data = (data.astype(np.float32) - 128) / 128
    data = data.astype(np.float32)
    return data.mean(axis=1) if data.ndim == 2 else data


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return x.astype(np.float32)
    g = np.gcd(sr, SAMPLE_RATE)
    return resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)


def decode_bytes(blob: bytes) -> np.ndarray:
    if blob[:4] == b"RIFF":
        sr, data = wavfile.read(io.BytesIO(blob))
        return resample(to_mono_float(data), sr)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("non-WAV audio needs ffmpeg installed")
    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
        input=blob, capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        return decode_bytes(f.read())


def write_wav(path: str, x: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    wavfile.write(path, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
