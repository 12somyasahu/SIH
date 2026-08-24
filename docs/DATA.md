# Data: acquisition, licences, and the order to do it in

PESQ is resolved (see section 0 -- the fix is unusual and worth reading before any
venv rebuild). Nothing else here is a hard day-1 blocker.

**Cadre/NIJ is unavailable to this project** — its registration is not open to us. That
removed the largest real gunshot corpus (~10,000 recordings, 20 firearms). Section 6
covers the replacement strategy; the short version is FSD50K plus physically-grounded
synthetic blast augmentation.

---

## 0. PESQ — resolved 25 Aug 2026, but read this before rebuilding the venv

`PESQ > 2.5` is a stated acceptance criterion. `pesq` ships **no wheels on PyPI at
all** (confirmed via the PyPI JSON API — source-only for every platform and Python
version), so `pip install pesq` always compiles from source and needs a C compiler:

```
error: Microsoft Visual C++ 14.0 or greater is required
```

**Two attempts to install the MSVC "Desktop development with C++" workload did not
take** — the `vs_installer.exe modify` CLI command silently no-ops without
elevation, and a Developer Command Prompt shortcut existing is not evidence the
workload installed (it ships with the base installer regardless). Confirmed absent
both times: no `VC\Tools\MSVC` directory, no `cl.exe` anywhere on the machine.

**What actually worked:** conda-forge ships a prebuilt `pesq` binary for
cp312/win-64. Pulled it via micromamba into a throwaway env and copied the compiled
package directly into the project venv — no compiler involved:

```bash
winget install -e --id Mamba.Micromamba --accept-source-agreements --accept-package-agreements
# reopen the terminal / restart the IDE so PATH picks up micromamba
micromamba create -y -p D:\SIH\.mamba-pesq -c conda-forge python=3.12 pesq
xcopy /E /I "D:\SIH\.mamba-pesq\Lib\site-packages\pesq" "D:\SIH\.venv\Lib\site-packages\pesq"
# verify it WORKS, not just imports -- PESQ on an identical signal should read ~4.5:
python -c "import numpy as np; from pesq import pesq; x=np.random.randn(16000).astype(np.float32)*0.1; print(pesq(16000,x,x,'wb'))"
# -> 4.643888... confirmed working
Remove-Item -Recurse -Force D:\SIH\.mamba-pesq
```

**This is not a normal install and will not survive a clean venv rebuild.** The
`pesq` package now sitting in `.venv\Lib\site-packages\pesq` was hand-copied, not
`pip install`ed — it does **not** appear in `pip list` / `pip freeze`, and is not
declared anywhere `pyproject.toml` can restore it from. If the venv is ever deleted
and recreated from `pip install -e .`, PESQ silently vanishes again: `check_env.py`
will flip back to WARN and the eval table will quietly print `n/a`, with no error to
flag that anything changed. **Re-run the micromamba sequence above after any venv
rebuild**, and check `check_env.py` afterward rather than assuming it carried over.

If a proper MSVC install is ever wanted instead (GUI, not the CLI installer): open
**Visual Studio Installer** from the Start menu, **Modify** on Build Tools 2022, and
confirm the right-hand panel actually shows *MSVC v143* and *Windows 11 SDK* checked
*before* clicking Modify — then `pip install pesq` directly and drop the conda copy.

Everything else runs without PESQ regardless — STOI, SI-SDR and the transient
metrics never depended on it, and the evaluation table degrades to `n/a` with a
warning rather than failing.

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
python scripts/make_evalset.py --catalog data/manifests/catalog.json --out data/manifests/eval_dev.jsonl --n 500 --seed 20260920
python scripts/make_evalset.py --catalog data/manifests/catalog.json --out data/manifests/eval_test.jsonl --n 500 --seed 19470815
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
