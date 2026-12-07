"""Build (or reuse) the 10,000-song generated library used by the benchmark."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from earmark.cli import build_synth_index

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
path = os.path.join(os.path.dirname(__file__), "..", "data", f"lib-{n}")
t0 = time.time()
ix = build_synth_index(n)
ix.save(path)
print(f"{n} songs, {len(ix.hashes):,} hashes, {ix.nbytes/1e6:.0f} MB, built in {time.time()-t0:.0f}s")
