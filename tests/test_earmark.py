import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from earmark import Index, SAMPLE_RATE, degrade, fingerprint, synth  # noqa: E402
from earmark.fingerprint import FRAMES_PER_SECOND, find_peaks, spectrogram  # noqa: E402

N = 40


@pytest.fixture(scope="module")
def library():
    songs = [synth.song(i, seconds=20) for i in range(N)]
    ix = Index()
    for i, s in enumerate(songs):
        ix.add(f"synth:{i}", s)
    return songs, ix.build()


def clip(songs, sid, start_s, length_s):
    s = songs[sid]
    a = int(start_s * SAMPLE_RATE)
    return s[a:a + int(length_s * SAMPLE_RATE)]


def test_spectrogram_finds_a_pure_tone():
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    spec = spectrogram(np.sin(2 * np.pi * 1000 * t))
    assert abs(spec.mean(axis=1).argmax() * SAMPLE_RATE / 1024 - 1000) < 11


def test_peaks_are_capped_per_second():
    x = np.random.default_rng(0).standard_normal(5 * SAMPLE_RATE).astype(np.float32)
    t, f = find_peaks(spectrogram(x))
    per_sec = np.bincount((t / FRAMES_PER_SECOND).astype(int))
    assert per_sec.max() <= 32 and len(t) > 50


def test_hashes_do_not_depend_on_clip_position(library):
    songs, _ = library
    h1, t1 = fingerprint(clip(songs, 3, 2.0, 6))
    h2, t2 = fingerprint(clip(songs, 3, 2.0 + 512 / SAMPLE_RATE, 6))  # shift by exactly 2 frames
    shared = len(np.intersect1d(h1, h2)) / len(np.unique(h1))
    assert shared > 0.8


@pytest.mark.parametrize("start", [0.0, 4.3, 11.7])
def test_identifies_clean_clip_and_position(library, start):
    songs, ix = library
    m = ix.query(clip(songs, 7, start, 5))[0]
    assert m.title == "synth:7"
    assert abs(m.offset_s - start) < 0.1
    assert m.confidence > 0.8


def test_survives_room_noise_and_phone_mic(library):
    songs, ix = library
    rng = np.random.default_rng(5)
    hits = 0
    for sid in range(0, N, 4):
        q = degrade.realistic(rng, clip(songs, sid, 5, 5), snr_db=5, others=[songs[(sid + 1) % N], songs[(sid + 2) % N]])
        hits += ix.query(q)[0].title == f"synth:{sid}"
    assert hits >= 9  # of 10


def test_unknown_songs_are_rejected(library):
    # songs that are not in the library should almost never pass the calibrated
    # decision rule (the 10k-song benchmark measures 1.0%; allow 1 in 40 here,
    # since the procedural generator sometimes reuses a riff between songs)
    from earmark.server import accept
    _, ix = library
    accepted = 0
    for seed in range(999_000, 999_040):
        m = ix.query(synth.song(seed, seconds=6))
        accepted += bool(m and accept(m[0].score, m[0].confidence))
    assert accepted <= 1


def test_save_load_roundtrip(tmp_path, library):
    songs, ix = library
    ix.save(str(tmp_path))
    ix2 = Index.load(str(tmp_path))
    q = clip(songs, 11, 3, 4)
    assert ix2.query(q)[0].as_dict() == ix.query(q)[0].as_dict()


def test_incremental_add(library):
    songs, _ = library
    ix = Index()
    ix.add("a", songs[0])
    ix.build()
    ix.add("b", songs[1])
    ix.build()
    assert ix.query(clip(songs, 1, 2, 4))[0].title == "b"
    assert ix.query(clip(songs, 0, 2, 4))[0].title == "a"


def test_web_api(tmp_path, library):
    from fastapi.testclient import TestClient
    from scipy.io import wavfile

    from earmark.server import create_app

    songs, ix = library
    ix.save(str(tmp_path))
    client = TestClient(create_app(str(tmp_path)))
    assert client.get("/api/stats").json()["songs"] == N
    # browser-style upload: 44.1 kHz WAV, resampled server-side
    from scipy.signal import resample_poly
    q = resample_poly(clip(songs, 21, 6, 6), 4, 1)
    buf = io.BytesIO()
    wavfile.write(buf, 44100, (q * 32767).astype(np.int16))
    r = client.post("/api/identify", content=buf.getvalue()).json()
    assert r["match"]["title"] == "synth:21"
    assert abs(r["match"]["offset_s"] - 6) < 0.15
    assert len(r["plot"]) >= 12 and r["constellation"]
    assert client.get("/api/song/3.wav").status_code == 200
