"""Command line interface.

  earmark index <music-folder> <index-dir>         fingerprint every audio file
  earmark synth-library <n> <index-dir>            build an index of n generated songs
  earmark match <index-dir> <clip> [--top 3]       identify a clip
  earmark serve <index-dir> [--port 8000]          web app: identify from your microphone
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import audio, synth
from .fingerprint import fingerprint
from .index import Index


def _fp_file(path: str):
    try:
        return path, fingerprint(audio.load(path))
    except Exception as e:  # unreadable file: report and skip
        return path, e


def _fp_synth(seed: int):
    return seed, fingerprint(synth.song(seed))


def build_synth_index(n: int, workers: int | None = None, first_seed: int = 0) -> Index:
    ix = Index()
    with ProcessPoolExecutor(workers) as ex:
        for seed, (h, t) in ex.map(_fp_synth, range(first_seed, first_seed + n), chunksize=16):
            ix.add_fingerprint(f"synth:{seed}", h, t)
    return ix.build()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="earmark", description="identify songs from short noisy recordings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="fingerprint a folder of audio files")
    p.add_argument("folder")
    p.add_argument("index_dir")
    p = sub.add_parser("synth-library", help="index n procedurally generated songs")
    p.add_argument("n", type=int)
    p.add_argument("index_dir")
    p = sub.add_parser("match", help="identify an audio clip")
    p.add_argument("index_dir")
    p.add_argument("clip")
    p.add_argument("--top", type=int, default=3)
    p = sub.add_parser("serve", help="run the web app")
    p.add_argument("index_dir")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "index":
        files = sorted(
            os.path.join(r, f) for r, _, fs in os.walk(a.folder) for f in fs
            if os.path.splitext(f)[1].lower() in audio.AUDIO_EXTS
        )
        ix = Index.load(a.index_dir, mmap=False) if os.path.exists(os.path.join(a.index_dir, "titles.json")) else Index()
        t0 = time.time()
        with ProcessPoolExecutor() as ex:
            for i, (path, res) in enumerate(ex.map(_fp_file, files)):
                if isinstance(res, Exception):
                    print(f"skip {path}: {res}", file=sys.stderr)
                    continue
                ix.add_fingerprint(os.path.splitext(os.path.basename(path))[0], *res)
                print(f"\r[{i + 1}/{len(files)}] {os.path.basename(path)[:60]:60s}", end="", file=sys.stderr)
        ix.save(a.index_dir)
        print(f"\nindexed {len(files)} files in {time.time() - t0:.1f}s; {len(ix)} songs, "
              f"{len(ix.hashes):,} hashes, {ix.nbytes / 1e6:.1f} MB", file=sys.stderr)
    elif a.cmd == "synth-library":
        t0 = time.time()
        ix = build_synth_index(a.n)
        ix.save(a.index_dir)
        print(f"{a.n} songs, {len(ix.hashes):,} hashes, {ix.nbytes / 1e6:.1f} MB in {time.time() - t0:.1f}s")
    elif a.cmd == "match":
        ix = Index.load(a.index_dir)
        clip = audio.load(a.clip)
        t0 = time.time()
        res = ix.query(clip, top=a.top)
        ms = (time.time() - t0) * 1000
        if not res:
            print("no match")
            return 1
        for m in res:
            print(f"{m.title:40s} score={m.score:5d} at {m.offset_s:7.2f}s  confidence={m.confidence:.2f}")
        print(f"({ms:.1f} ms, {len(ix)} songs)")
    elif a.cmd == "serve":
        import uvicorn

        from .server import create_app
        uvicorn.run(create_app(a.index_dir), host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
