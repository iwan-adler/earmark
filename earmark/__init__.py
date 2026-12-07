"""earmark: identify a song from a few seconds of noisy audio."""
from .fingerprint import SAMPLE_RATE, fingerprint, spectrogram, find_peaks
from .index import Index, Match

__all__ = ["SAMPLE_RATE", "fingerprint", "spectrogram", "find_peaks", "Index", "Match"]
