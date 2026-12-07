# earmark

Name a song from a few seconds of noisy phone audio, the way Shazam does:
spectrogram peaks → constellation hashes → an inverted index → time-offset voting.
Written from the signal processing up in NumPy, with a web app that listens
through your microphone.

```
pip install -e ".[dev]"
earmark index ~/Music lib/                 # fingerprint a folder of audio files
earmark match lib/ recording.wav           # identify a clip
earmark serve lib/                         # web app: hold your phone up to a speaker
```

![accuracy](results/accuracy.png)

## Results on 10,000 songs

The benchmark needs a large library with ground truth, so `earmark/synth.py`
composes songs procedurally (chord progressions, melodies, bass, a per-song drum
kit). Every query is a random clip of a library song, pushed through a
degradation chain modelled on someone recording a speaker across a room:

* **reverb** with a random RT60 of 0.3 to 0.8 s,
* **crowd noise** made of two *other* songs from the library mixed together
  (the hardest kind of noise, because it has the same peaks a song has), at the
  given signal-to-noise ratio,
* a **phone microphone** band-pass (300 to 3400 Hz),
* **clipping** from an overdriven input.

300 queries per cell, library of 10,000 songs (55 M hashes, 663 MB index).
"Correct" means the right song *and* the right position in it (within 0.25 s),
and the match passes the decision rule below.

| clip length | clean | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---:|---:|---:|---:|---:|
| 3 s | 100% | 59% | 41% | 17% | 4% |
| 5 s | 100% | 94% | 81% | 50% | 12% |
| 10 s | 100% | **100%** | 97% | 75% | 18% |

The right song is the *top* candidate even more often (5 s at 5 dB: 98.7%;
10 s at 0 dB: 92%); the gap is matches the decision rule rejects as too weak to
announce.

**Knowing when to say "I don't know".** Every query of a song that *isn't* in
the library still returns a best guess. 1,000 clips of unseen songs calibrate
the decision rule `score ≥ 20 and confidence ≥ 0.4` (confidence = how far the
best song's vote count is ahead of the runner-up's): **1.0% false matches**.
The rule is picked automatically by `bench/evaluate.py` as the most permissive
one that keeps false matches at or under 1%.

**Speed** (single thread, idle 4-vCPU VM, `bench/latency.py`):

| | p50 | p99 |
|---|---:|---:|
| fingerprint a 5 s clip | 6.9 ms | 11.2 ms |
| look it up among 10,000 songs | 43.7 ms | 84.3 ms |

Building the 10,000-song index takes about 10 minutes on 4 cores.

## How it works

**1. Spectrogram** (`fingerprint.py`). Audio is resampled to 11,025 Hz (plenty for
peaks, 4x less work than 44.1 kHz), cut into 93 ms Hann windows every 23 ms, and
turned into a log-magnitude spectrogram.

**2. Constellation.** A point is a peak if it is the maximum of its 25-bin × 11-frame
neighbourhood and stands out from the local level. Only the strongest 32 peaks per
second are kept. Peaks survive noise, EQ and compression far better than the
rest of the spectrum: they are the parts of the song loud enough to still be
loudest after a phone mic and a noisy room.

**3. Hashes.** Each peak (the anchor) is paired with the next 6 peaks in a target
zone ahead of it. A pair becomes a 24-bit hash of (anchor frequency, target
frequency, time gap), stored with the anchor's time. One peak alone is not
distinctive; a pair of peaks at a precise distance is.

**4. Index** (`index.py`). All hashes of all songs sit in one sorted NumPy array
with parallel arrays of song id and time. Looking up a query's hashes is a
vectorised binary search (`np.searchsorted`), no per-hash Python loop. The index
is three `.npy` files that load with `mmap`, so a server starts instantly.

**5. Voting.** For every hash that matches, `(song, song_time − query_time)` gets a
vote. A real match makes many votes land in the same bin, because the clip lines
up with the song at one offset; chance matches scatter. Bins are two frames wide
and merged with their neighbour so a peak on a bin edge counts once. The best bin
gives the song, its score, and *where in the song* the clip came from.

## Web app

`earmark serve lib/` starts a FastAPI app. The page records 7 s from the
microphone (Web Audio), posts it as a WAV file, and shows the match with the
position in the song, or "No match" with the best rejected candidate when the
decision rule says the evidence is too weak. With a generated library it can also play any library song, so
you can test it with two devices: one plays, the other listens.

## Reproduce

```
python bench/build_library.py 10000           # ~10 min on 4 cores, 663 MB in data/
python bench/evaluate.py --songs 10000        # accuracy grid, false matches, plot
python bench/latency.py
pytest -q                                      # 11 tests
```

## Layout

```
earmark/fingerprint.py   spectrogram, peak picking, pair hashing
earmark/index.py         sorted-array inverted index, offset voting, save/load
earmark/synth.py         procedural songs for the benchmark library
earmark/degrade.py       reverb, crowd noise, phone mic, clipping
earmark/audio.py         decoding and resampling
earmark/server.py        web app + calibrated decision rule
earmark/cli.py           index / match / serve
bench/                   library build, accuracy grid, latency
```

## Limits

* The benchmark songs are generated, not real recordings. The generator makes
  varied songs, but sometimes reuses a riff between two of them, which is part
  of where the 1% false matches come from. On a real music collection the
  numbers will differ; `earmark index` works on any folder of audio files.
* Pitch-shifted or time-stretched audio (a sped-up TikTok edit) is not
  recognised: the hashes encode exact frequencies and time gaps.

MIT licensed.
