"""Accuracy benchmark.

For every condition (clip length x noise level), take random clips from songs
in the library, push them through a simulated room + phone microphone
(degrade.realistic), and check that earmark names the right song *and* the
right position in it. Then do the same with songs that are NOT in the library
to measure false matches, and calibrate the accept threshold.

  python bench/evaluate.py --songs 10000 --queries 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from earmark import Index, SAMPLE_RATE, degrade, synth  # noqa: E402
from earmark.fingerprint import fingerprint  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LENGTHS = [3, 5, 10]
SNRS = [None, 10, 5, 0, -5]   # None = clean digital copy


def make_query(args):
    """Runs in a worker: synthesise the source song, cut and degrade a clip, fingerprint it."""
    seed, length, snr, qseed, n_songs = args
    rng = np.random.default_rng(qseed)
    s = synth.song(seed)
    L = int(length * SAMPLE_RATE)
    start = int(rng.integers(0, len(s) - L))
    clip = s[start:start + L]
    if snr is not None:
        others = [synth.song(int(rng.integers(0, n_songs))) for _ in range(2)]
        clip = degrade.realistic(rng, clip, snr, others)
    h, t = fingerprint(clip)
    return seed, start / SAMPLE_RATE, h, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=10000)
    ap.add_argument("--queries", type=int, default=300)
    a = ap.parse_args()
    ix = Index.load(os.path.join(ROOT, "data", f"lib-{a.songs}"), mmap=False)
    print(f"library: {len(ix)} songs, {len(ix.hashes):,} hashes, {ix.nbytes / 1e6:.0f} MB")
    rng = np.random.default_rng(2026)
    results, latencies, seen = [], [], []

    def run(jobs):
        with ProcessPoolExecutor() as ex:
            for seed, start, h, t in ex.map(make_query, jobs, chunksize=4):
                t0 = time.perf_counter()
                m = ix.query_fingerprint(h, t, top=2)
                latencies.append((time.perf_counter() - t0) * 1000)
                yield seed, start, m

    for length in LENGTHS:
        for snr in SNRS:
            jobs = [(int(rng.integers(0, a.songs)), length, snr, int(rng.integers(1 << 31)), a.songs) for _ in range(a.queries)]
            for seed, start, m in run(jobs):
                ok = bool(m) and m[0].title == f"synth:{seed}" and abs(m[0].offset_s - start) < 0.25
                seen.append((length, snr, m[0].score if m else 0, m[0].confidence if m else 0.0, ok))
            print(f"done {length}s / {snr} dB", flush=True)

    # songs that are not in the library: how often do we claim a match anyway?
    fp_jobs = [(10_000_000 + i, 5, [None, 10, 5, 0][i % 4], int(rng.integers(1 << 31)), a.songs) for i in range(1000)]
    unseen = [(m[0].score, m[0].confidence) if m else (0, 0.0) for _, _, m in run(fp_jobs)]
    # calibrate the accept rule: the most permissive (score, confidence) thresholds
    # that keep false matches on unseen songs at or below 1%
    best = None
    for min_score in range(4, 41):
        for min_conf in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            fp = np.mean([s >= min_score and c >= min_conf for s, c in unseen])
            if fp > 0.01:
                continue
            tp = np.mean([ok and s >= min_score and c >= min_conf for _, _, s, c, ok in seen])
            if best is None or tp > best[0]:
                best = (tp, min_score, min_conf, fp)
    _, min_score, min_conf, false_pos = best
    print(f"calibrated rule: score >= {min_score} and confidence >= {min_conf}; false matches {false_pos:.2%}")
    print("unseen best-score percentiles 50/90/99/max:", np.percentile([s for s, _ in unseen], [50, 90, 99, 100]))
    for length in LENGTHS:
        for snr in SNRS:
            rows = [r for r in seen if r[0] == length and r[1] == snr]
            r = {"length_s": length, "snr_db": snr, "top1": float(np.mean([x[4] for x in rows])),
                 "accepted_correct": float(np.mean([x[4] and x[2] >= min_score and x[3] >= min_conf for x in rows]))}
            results.append(r)
            print(r)

    out = {"songs": len(ix), "hashes": int(len(ix.hashes)), "index_mb": round(ix.nbytes / 1e6),
           "rule": {"min_score": min_score, "min_confidence": min_conf},
           "queries_per_condition": a.queries, "results": results, "false_positive_rate": false_pos,
           "unseen_scores": unseen, "latency_ms_p50": float(np.percentile(latencies, 50)),
           "latency_ms_p99": float(np.percentile(latencies, 99))}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "results.json"), "w"), indent=1)
    print(f"query latency p50 {out['latency_ms_p50']:.1f} ms, p99 {out['latency_ms_p99']:.1f} ms")
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    labels = ["clean", "10 dB", "5 dB", "0 dB", "-5 dB"]
    for length, color in zip(LENGTHS, ["#9db8ff", "#4f8cff", "#1d4fbf"]):
        ys = [r["accepted_correct"] * 100 for r in out["results"] if r["length_s"] == length]
        ax.plot(labels, ys, marker="o", color=color, label=f"{length} s clip")
    ax.set_ylim(0, 102)
    ax.set_ylabel("correct song + position (%)")
    ax.set_xlabel("signal-to-noise ratio (room reverb + crowd noise + phone mic)")
    ax.set_title(f"earmark on {out['songs']:,} songs · false matches {out['false_positive_rate']:.1%}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "accuracy.png"))


if __name__ == "__main__":
    main()
