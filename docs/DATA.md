# Data: acquisition, licences, and the order to do it in

One thing here is time-critical and should be started on day 1: the **MSVC C++ workload**
(PESQ will not install without it).

**Cadre/NIJ is unavailable to this project** — its registration is not open to us. That
removed the largest real gunshot corpus (~10,000 recordings, 20 firearms). Section 6
covers the replacement strategy; the short version is FSD50K plus physically-grounded
synthetic blast augmentation.

---

## 0. Day-1 blocker: PESQ

`PESQ > 2.5` is a stated acceptance criterion. There is **no `pesq` wheel for
CPython 3.12 on Windows**, and the sdist needs a C compiler:

```
error: Microsoft Visual C++ 14.0 or greater is required
```

Fix, in order:

1. Install **Microsoft C++ Build Tools** → <https://visualstudio.microsoft.com/visual-cpp-build-tools/>
   (select "Desktop development with C++"; ~2 GB, one-time).
2. `pip install pesq`
3. Verify: `python -c "from anc.metrics import metrics_available; print(metrics_available())"`
   → `pesq` should read `True`.

Everything else runs without it — STOI, SI-SDR and the transient metrics are live now,
and the evaluation table prints `n/a` in the PESQ column with a warning rather than
failing. But the final report needs the real number.

---

## 1. Licence policy

The distinction that matters for a DRDO/IDEX submission with a transition path:

> **CC BY-NC data may be used for evaluation. It must not enter the training set.**

`scripts/build_manifests.py` prints a provenance table on every run, and every clip
carries its `source`. That is what makes the claim *"the trained model saw only
permissively-licensed audio"* checkable rather than asserted.

| Source | Licence | Use | Status |
|---|---|---|---|
| LibriSpeech | CC BY 4.0 | train | direct download |
| VCTK | CC BY 4.0 / ODC-By — **verify the tarball** | train | direct download |
| DNS5 noise + IRs | mixed CC BY / CC0 / CC BY-SA | train | direct download |
| MUSAN | CC BY 4.0 (verify) | train | direct download |
| DEMAND | CC BY-SA 3.0 (share-alike) | train | direct download |
| OpenSLR 26/28 RIRs | Apache 2.0 | train | direct download |
| **MAD** (Military Audio Dataset) | CC BY 4.0 | train | Kaggle — **drop `communication` class** |
| **Zenodo multi-firearm** | see record | train | DOI `10.5281/zenodo.7004819` |
| ~~Cadre / NIJ gunshots~~ | free for research | — | **UNAVAILABLE — registration not open to us** |
| **FSD50K** | **per-clip** CC (some BY-NC) | train, filtered | primary Cadre replacement; filter by clip licence |
| **Freesound** (direct API) | per-clip CC0 / CC-BY | train, filtered | free account, open to anyone |
| **Synthetic blast** (`anc/data/blast.py`) | generated locally | **train only** | `scripts/make_blast_corpus.py` |
| ESC-50 | CC BY-NC 3.0 | **eval only** | direct download |
| UrbanSound8K | CC BY-NC 3.0 | **eval only** | form required |

Two traps worth restating:

- **FSD50K licences are per clip**, not per dataset. It ships a metadata file with each
  clip's licence; filter out CC BY-NC before adding any of it to a training pool.
- **VCTK's licence differs by release** (older = ODC-By, 0.92 = CC BY 4.0). Check the
  licence file in the exact tarball you download and record its checksum.

---

## 2. MAD needs screening before use

MAD is segmented from **YouTube** military footage. Consequences:

- One of its seven classes is `communication` — **that is speech**. Dropping it into a
  noise pool trains a speech enhancer to suppress talkers. Filter it out. (The taxonomy
  will route it to `bed`, which is worse than useless.)
- Many clips carry broadcast limiting, so the transients are *already* compressed. That
  makes them poor peak-ratio references.
- Narration and background music bleed into some clips.

Screen for clipping before use. Its published baselines (AST-Patch-Mix 91.07 %) are
*classification* results and say nothing about suitability as denoising material.

The Zenodo firearm set is the better impulsive source despite being ~4× smaller:
uncompressed 44.1 kHz, free field, known distances and orientations, real microphone
arrays, no broadcast processing. It is also multi-channel, so a genuine primary/reference
pair can be derived from the array geometry rather than synthesised.

---

## 3. Recommended acquisition order

Ordered by *calendar risk*, not by size.

```
day 1   MSVC "Desktop development with C++" workload  →  pip install pesq
day 1   synthetic blast corpus (free, instant)   scripts/make_blast_corpus.py --n 3000
day 1   MAD (1.4 GB)                    kaggle: junewookim/mad-dataset-military-audio-dataset
day 1   Zenodo firearms (~2 GB)         doi 10.5281/zenodo.7004819
day 2   OpenSLR RIRs (5.9 GB)           openslr.org/28
day 2   DEMAND (~2 GB)                  zenodo
day 2   MUSAN (~11 GB)                  openslr.org/17
day 3   LibriSpeech train-clean-100 (6 GB)   openslr.org/12
day 3   VCTK (~11 GB)                   Edinburgh DataShare
day 4   FSD50K (~30 GB, Zenodo 4060432) — Gunshot_and_gunfire + Explosion, filter by clip licence
later   DNS5 noise subset (58 GB)       github.com/microsoft/DNS-Challenge
eval    ESC-50 (600 MB), UrbanSound8K   — EVAL ONLY
```

**Do not pull the full DNS5 clean pool (827 GB).** LibriSpeech + VCTK cover clean speech;
take only DNS5's noise (58 GB) and IRs (5.9 GB), and only if disk allows.

---

## 4. Wiring it up

Create `configs/data.yaml`:

```yaml
sources:
  - {path: data/raw/LibriSpeech/train-clean-100, source: librispeech,     role: clean}
  - {path: data/raw/VCTK/wav48,                  source: vctk,            role: clean}
  - {path: data/raw/musan/noise,                 source: musan,           role: auto}
  - {path: data/raw/DEMAND,                      source: demand,          role: bed}
  - {path: data/raw/MAD/training,                source: mad,             role: auto}
  - {path: data/raw/zenodo_firearms,             source: zenodo_firearms, role: events}
  - {path: data/raw/fsd50k_impulsive,            source: fsd50k,          role: events}
  - {path: data/synth_blast,                     source: synthetic_blast, role: events}
  - {path: data/raw/RIRS_NOISES/simulated_rirs,  source: openslr_rir,     role: rir}
```

```bash
python scripts/build_manifests.py --config configs/data.yaml
```

`role: auto` routes each clip by taxonomy — impulsive → `events`, everything else → `bed`.
Check the printed summary: if the `events` pool is empty, impulsive training is silently
disabled and the whole premise of the submission goes with it.

---

## 5. Freeze the evaluation sets once

```bash
python scripts/make_evalset.py --catalog data/manifests/catalog.json \
    --out data/manifests/eval_dev.jsonl  --n 500 --seed 20260920
python scripts/make_evalset.py --catalog data/manifests/catalog.json \
    --out data/manifests/eval_test.jsonl --n 500 --seed 19470815
```

- `eval_dev` — used throughout development.
- `eval_test` — **opened once, in week 4.** That number is the reported result.

Specs are stored, not audio: a 500-clip set is ~300 KB and regenerates bit-identically
from its seed on any machine. **Never regenerate `eval_dev` after day 4** — if the ruler
changes, day-5 and day-20 numbers stop being comparable and the month's iteration
becomes unmeasurable.

Stratification is enforced across {stationary, non-stationary, impulsive} × {low, high}
SNR, so the impulsive cases are guaranteed present in known quantity rather than left to
a random draw.

---

## 6. The impulsive corpus is thin — mitigations

Cadre/NIJ (~10,000 recordings, 20 firearms) is unavailable. What remains that is real
and permissive: ~2,148 Zenodo clips across **four** firearms, plus MAD's gunshot class
(YouTube-sourced, broadcast-limited, so the transients are already compressed), plus
whatever FSD50K's `Gunshot_and_gunfire` / `Explosion` classes yield after licence
filtering.

Four real weapons is not enough to learn *what a transient is* rather than what four
specific weapons sound like. Three mitigations, in order of importance:

**a) Synthetic blast augmentation — `scripts/make_blast_corpus.py`.**
Samples the physical parameters that actually govern a blast signature rather than
collecting more recordings: positive-phase duration T+ (sets where the energy sits in
frequency), decay shape, ballistic crack (the supersonic N-wave, which arrives *before*
the muzzle blast downrange), ground-reflection geometry, and range (spherical spreading
plus f²-ish air absorption). The pulse itself is the modified Friedlander waveform, the
standard analytical model for a free-field blast.

Validated: spectral centroid falls monotonically 2055 Hz (pistol) → 467 Hz (artillery)
as T+ and range grow; sub-millisecond rise for small arms; >80 % of energy inside 100 ms.

```bash
python scripts/make_blast_corpus.py --out data/synth_blast --n 3000
```

**Train only.** Scoring a model on the output of your own generator measures the
generator. Frozen eval sets stay real.

**b) Hold out by firearm, not at random.** With four weapons a random split leaks the
same weapon into train and test. Train on three real weapons + synthetic, test on the
held-out fourth. Harder number, far more defensible — and now that synthetic covers the
diversity, losing one real weapon from training costs much less.

**c) Report the split honestly.** State how much of the impulsive training signal was
synthetic. It is a strength (unlimited parameter coverage, no licence encumbrance), not
something to bury — but only if the evaluation is unambiguously on real recordings.

---

## 7. Record your own data — week 1

No public corpus contains **Indian-accented English or Hindi, under vocal stress,
through a comms headset**. That is what SIH26052 is actually about.

Two to three hours of your own recordings — operational phraseology, raised vocal effort,
the real headset — gives a domain-matched fine-tuning *and* evaluation set no other team
will have. It is also the only honest check on the synthetic-to-real gap, which the
Interspeech 2024 real-world study showed degrades models like these substantially.

Record clean (quiet room), then let the mixer add noise. Do not record in noise.
