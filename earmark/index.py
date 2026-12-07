"""The song database: an inverted index from hash to (song, time), stored as
three flat numpy arrays sorted by hash. A lookup is a binary search, so a
query against 10,000 songs (tens of millions of hashes) takes milliseconds
and the whole index can be memory-mapped from disk.

Matching uses the time-offset trick: if a clip really comes from song S, then
for every shared hash, (time in song) - (time in clip) is the same number,
the clip's start position. Random hash collisions scatter over all offsets;
a true match piles up in one histogram bin.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from .fingerprint import FRAMES_PER_SECOND, fingerprint

OFFSET_BITS = 24  # offsets are biased into [0, 2^24) so (song, offset) packs into one int64


@dataclass
class Match:
    song_id: int
    title: str
    score: int           # hashes agreeing on the best offset
    offset_s: float      # where in the song the clip starts
    confidence: float    # score relative to the runner-up song, 0..1
    candidates: int      # total hash hits considered

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class Index:
    def __init__(self) -> None:
        self.titles: list[str] = []
        self._pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.hashes = np.zeros(0, np.uint32)
        self.songs = np.zeros(0, np.uint32)
        self.times = np.zeros(0, np.uint32)

    # ------------------------------------------------------------------ build
    def add(self, title: str, samples: np.ndarray) -> int:
        h, t = fingerprint(samples)
        return self.add_fingerprint(title, h, t)

    def add_fingerprint(self, title: str, h: np.ndarray, t: np.ndarray) -> int:
        sid = len(self.titles)
        self.titles.append(title)
        self._pending.append((h, np.full(len(h), sid, np.uint32), t))
        return sid

    def build(self) -> "Index":
        if not self._pending:
            return self
        parts = [(self.hashes, self.songs, self.times)] + self._pending
        h = np.concatenate([p[0] for p in parts])
        s = np.concatenate([p[1] for p in parts])
        t = np.concatenate([p[2] for p in parts])
        order = np.argsort(h, kind="stable")
        self.hashes, self.songs, self.times = h[order], s[order], t[order]
        self._pending = []
        return self

    def __len__(self) -> int:
        return len(self.titles)

    @property
    def nbytes(self) -> int:
        return self.hashes.nbytes + self.songs.nbytes + self.times.nbytes

    # ------------------------------------------------------------------ query
    def votes(self, qh: np.ndarray, qt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All (song, offset) pairs implied by the query's hashes."""
        lo = np.searchsorted(self.hashes, qh, side="left")
        hi = np.searchsorted(self.hashes, qh, side="right")
        counts = hi - lo
        total = int(counts.sum())
        if total == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        # expand each [lo, hi) range without a Python loop
        q_of = np.repeat(np.arange(len(qh)), counts)
        within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        rows = lo[q_of] + within
        offsets = self.times[rows].astype(np.int64) - qt[q_of].astype(np.int64)
        return self.songs[rows].astype(np.int64), offsets

    def query(self, samples: np.ndarray, top: int = 1) -> list[Match]:
        qh, qt = fingerprint(samples)
        return self.query_fingerprint(qh, qt, top)

    def query_fingerprint(self, qh: np.ndarray, qt: np.ndarray, top: int = 1) -> list[Match]:
        songs, offsets = self.votes(qh, qt)
        if len(songs) == 0:
            return []
        # histogram over (song, offset); bins 2 frames wide tolerate timing jitter
        bias = 1 << (OFFSET_BITS - 1)
        keys = (songs << OFFSET_BITS) | ((offsets // 2) + bias)
        uniq, cnt = np.unique(keys, return_counts=True)
        # merge each bin with its right neighbour so a peak split across a bin edge still counts once
        nxt = np.searchsorted(uniq, uniq + 1)
        has_next = (nxt < len(uniq)) & (uniq[np.minimum(nxt, len(uniq) - 1)] == uniq + 1)
        cnt2 = cnt + np.where(has_next, cnt[np.minimum(nxt, len(uniq) - 1)], 0)
        song_of = uniq >> OFFSET_BITS
        # best bin per song
        order = np.lexsort((-cnt2, song_of))
        first = order[np.r_[True, song_of[order][1:] != song_of[order][:-1]]]
        best = first[np.argsort(-cnt2[first])]
        scores = cnt2[best]
        runner_up = scores[1] if len(scores) > 1 else 0
        out = []
        for i, b in enumerate(best[:top]):
            sid = int(song_of[b])
            off = (int(uniq[b] & ((1 << OFFSET_BITS) - 1)) - bias) * 2
            other = runner_up if i == 0 else scores[0]
            score = int(scores[i])
            out.append(Match(
                song_id=sid,
                title=self.titles[sid],
                score=score,
                offset_s=round(off / FRAMES_PER_SECOND, 2),
                confidence=round(float(1 - (other + 1) / (score + 1)) if score > other else 0.0, 3),
                candidates=len(songs),
            ))
        return out

    # ------------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        self.build()
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "hashes.npy"), self.hashes)
        np.save(os.path.join(path, "songs.npy"), self.songs)
        np.save(os.path.join(path, "times.npy"), self.times)
        with open(os.path.join(path, "titles.json"), "w") as f:
            json.dump(self.titles, f)

    @classmethod
    def load(cls, path: str, mmap: bool = True) -> "Index":
        ix = cls()
        mode = "r" if mmap else None
        ix.hashes = np.load(os.path.join(path, "hashes.npy"), mmap_mode=mode)
        ix.songs = np.load(os.path.join(path, "songs.npy"), mmap_mode=mode)
        ix.times = np.load(os.path.join(path, "times.npy"), mmap_mode=mode)
        with open(os.path.join(path, "titles.json")) as f:
            ix.titles = json.load(f)
        return ix
