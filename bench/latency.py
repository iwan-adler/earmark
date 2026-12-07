"""Single-threaded latency on an otherwise idle machine: fingerprinting a 5 s
clip, and looking it up in the 10,000-song index."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from earmark import degrade, synth  # noqa: E402
from earmark.audio import SAMPLE_RATE  # noqa: E402
from earmark.fingerprint import fingerprint  # noqa: E402
from earmark.index import Index  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ix = Index.load(os.path.join(ROOT, "data", "lib-10000"), mmap=False)
rng = np.random.default_rng(7)
clips = []
for _ in range(100):
    s = synth.song(int(rng.integers(0, 10000)))
    st = int(rng.integers(0, len(s) - 5 * SAMPLE_RATE))
    clips.append(degrade.realistic(rng, s[st:st + 5 * SAMPLE_RATE], 5, [synth.song(int(rng.integers(0, 10000)))]))
fp, lk = [], []
for c in clips:
    t0 = time.perf_counter()
    h, t = fingerprint(c)
    t1 = time.perf_counter()
    ix.query_fingerprint(h, t, top=2)
    t2 = time.perf_counter()
    fp.append((t1 - t0) * 1000)
    lk.append((t2 - t1) * 1000)
for name, v in (("fingerprint 5 s clip", fp), ("index lookup", lk)):
    print(f"{name:22s} p50 {np.percentile(v, 50):6.1f} ms   p99 {np.percentile(v, 99):6.1f} ms")
