"""Web app: record from the microphone in the browser, identify the song, and
show *why* it matched: the scatter plot of matching hashes, where a true
match shows up as a straight diagonal line."""
from __future__ import annotations

import io
import os
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from . import audio, synth
from .fingerprint import FRAMES_PER_SECOND, find_peaks, fingerprint, spectrogram
from .index import Index

# Decision rule calibrated in bench/evaluate.py: at these settings fewer than
# 1% of clips from songs *not* in the library produce a (false) match.
MIN_SCORE = 20
MIN_CONFIDENCE = 0.4

STATIC = os.path.join(os.path.dirname(__file__), "static")


def accept(score: int, confidence: float) -> bool:
    return score >= MIN_SCORE and confidence >= MIN_CONFIDENCE


def create_app(index_dir: str) -> FastAPI:
    ix = Index.load(index_dir)
    app = FastAPI(title="earmark")

    @app.get("/")
    def home():
        return FileResponse(os.path.join(STATIC, "index.html"))

    @app.get("/api/stats")
    def stats():
        return {"songs": len(ix), "hashes": int(len(ix.hashes)), "megabytes": round(ix.nbytes / 1e6, 1)}

    @app.post("/api/identify")
    async def identify(req: Request):
        blob = await req.body()
        if not blob:
            raise HTTPException(400, "empty body")
        try:
            clip = audio.decode_bytes(blob)
        except Exception as e:
            raise HTTPException(400, f"could not decode audio: {e}")
        t0 = time.time()
        qh, qt = fingerprint(clip)
        matches = ix.query_fingerprint(qh, qt, top=3)
        ms = (time.time() - t0) * 1000
        out = {"ms": round(ms, 1), "seconds": round(len(clip) / audio.SAMPLE_RATE, 2), "query_hashes": int(len(qh)),
               "matches": [m.as_dict() for m in matches], "match": None, "plot": None}
        if matches and accept(matches[0].score, matches[0].confidence):
            best = matches[0]
            out["match"] = best.as_dict()
            # points for the scatter plot: (clip time, song time) of every hash that hit the best song
            lo = np.searchsorted(ix.hashes, qh, "left")
            hi = np.searchsorted(ix.hashes, qh, "right")
            pts = []
            for i in range(len(qh)):
                for r in range(lo[i], hi[i]):
                    if ix.songs[r] == best.song_id:
                        pts.append((round(qt[i] / FRAMES_PER_SECOND, 2), round(int(ix.times[r]) / FRAMES_PER_SECOND, 2)))
                if len(pts) > 4000:
                    break
            out["plot"] = pts
        t, f = find_peaks(spectrogram(clip))
        out["constellation"] = [[round(a / FRAMES_PER_SECOND, 2), int(b)] for a, b in zip(t[:3000], f[:3000])]
        return JSONResponse(out)

    @app.get("/api/song/{song_id}.wav")
    def song_audio(song_id: int):
        """Playback for generated libraries, so a second device can play a song for the demo."""
        if not 0 <= song_id < len(ix):
            raise HTTPException(404)
        title = ix.titles[song_id]
        if not title.startswith("synth:"):
            raise HTTPException(404, "only generated songs can be streamed")
        buf = io.BytesIO()
        from scipy.io import wavfile
        wavfile.write(buf, audio.SAMPLE_RATE, (synth.song(int(title[6:])) * 32767).astype(np.int16))
        return Response(buf.getvalue(), media_type="audio/wav")

    return app
