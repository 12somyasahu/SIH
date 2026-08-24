# SIH26052 — AI/ML adaptive noise cancellation for defence speech comms

Real-time speech enhancement for gunshots, artillery, rotor wash, vehicle noise and
sirens, targeting **SNR > 15 dB, STOI > 0.85, PESQ > 2.5** with streaming inference on
edge hardware.

> **Terminology, settled up front.** *Adaptive* noise cancellation (reference mic,
> filter, subtraction in the signal domain) and *active* noise control (emitting
> anti-noise through a speaker) are different problems sharing an acronym. This is the
> adaptive/enhancement problem. Nearly all the useful modern literature is filed under
> "speech enhancement" or "deep noise suppression", not "ANC" — worth saying in the
> submission, because it will be asked.

---

## Quickstart — about two minutes, no dataset needed

Every command is a **single line**: the dev box runs PowerShell, which rejects
bash-style `\` continuations.

```bash
pip install -e ".[deploy,demo,dev]"
pip install --index-url https://download.pytorch.org/whl/cu128 --force-reinstall torch
python scripts/check_env.py
python scripts/make_synthetic_data.py
python scripts/build_manifests.py --synthetic
python scripts/make_evalset.py --catalog data/manifests/catalog_synthetic.json --out data/manifests/eval_smoke.jsonl --n 36 --duration 2.0
python scripts/train.py --config configs/smoke.yaml
python scripts/evaluate.py --config configs/smoke.yaml --ckpt artifacts/runs/smoke/last.pt --specs data/manifests/eval_smoke.jsonl
python -m pytest tests/ -q
```

**The torch line is not optional on Windows.** `pip install -e .` resolves `torch` from
PyPI, whose default Windows wheel is **CPU-only** — training then runs ~20× slower and
the only symptom is one line reading `device: cpu`. `check_env.py` catches that and the
other quiet degradations; `train.py` refuses to start on CPU without `--allow-cpu`.

The synthetic corpus exists so the whole pipeline is testable before any real dataset
lands. Real data is a catalog swap, not an integration.

**Full testing / training / evaluation guide: [`docs/WORKFLOW.md`](docs/WORKFLOW.md).**

---

## Command reference

### Environment & hardware

| Command | What it does |
|---|---|
| `python scripts/check_env.py` | Diagnoses torch/CUDA, VRAM, PESQ, ONNX, audio devices. Exits non-zero with the exact fix for anything degraded. **Run first, and after every `pip install`.** |
| `python scripts/survey_inputs.py` | Records from each distinct input device; reports which channels are actually live. Windows lists one mic once per audio API, so the device list alone is misleading. |
| `python scripts/survey_inputs.py --dual 9 10 --seconds 20` | Captures two devices simultaneously and measures **clock drift** — the property that decides whether two-mic ANC is possible at all. |
| `python scripts/check_mic_array.py` | Is a "2-channel" device two real capsules, or one plus a dead channel? Uses level balance, crest factor and **banded correlation** (two capsules cm apart *must* correlate below 500 Hz). |

### Data pipeline

| Command | What it does |
|---|---|
| `python scripts/make_synthetic_data.py` | Generates a toy corpus (speech-like tones, noise beds, transients) so the whole pipeline runs before any real dataset arrives. |
| `python scripts/make_blast_corpus.py --out data/synth_blast --n 3000` | Physically-grounded muzzle-blast synthesis — Friedlander waveform, ballistic crack, ground reflections, range-dependent air absorption. **Train only, never evaluate on it.** |
| `python scripts/segment_events.py --in raw.wav --label gunshot --dry-run` | Cuts long footage into short impulsive-event clips. Finds transients, suppresses duplicate detections from a single shot's reflections. `--dry-run` lists what it *would* cut. |
| `python scripts/build_manifests.py --config configs/data.yaml` | Scans dataset folders into a catalog, routing each clip by taxonomy. Prints a **licence provenance report** every time. |
| `python scripts/make_evalset.py --catalog ... --out ... --n 500 --seed 20260920` | Freezes a stratified eval set as JSONL specs (~300 KB, regenerates bit-identically). **Freeze once, never regenerate dev.** |

### Training & evaluation

| Command | What it does |
|---|---|
| `python scripts/train.py --config configs/smoke.yaml` | 60-step smoke run (~10 s). Run after any pipeline change. |
| `python scripts/train.py --config configs/base.yaml --max-minutes 480` | Real overnight run. AMP fp16, gradient accumulation, wall-clock budget, append-only ledger. |
| `python scripts/train.py --config configs/base.yaml --no-transient-loss` | **The headline ablation** — same config without the onset-weighted loss term. This is the core technical claim. |
| `python scripts/train.py --resume artifacts/runs/base/last.pt` | Resume from checkpoint (written every 2000 steps). |
| `python scripts/evaluate.py --config configs/base.yaml` | Scores classical baselines only — what you run before any model exists. |
| `python scripts/evaluate.py --config ... --ckpt ... --csv out.csv` | Full stratified table: model vs spectral-subtraction vs Wiener vs NLMS, split by noise class, with TRS/GATE. |

### Listening, deployment & demo

| Command | What it does |
|---|---|
| `python scripts/render_demo.py --config ... --ckpt ... --n 3` | **The listening test.** Writes clean/noisy/baselines/model as WAVs plus stacked spectrograms with every gunshot onset marked. Metrics cannot hear musical noise or a hole punched through a word. |
| `python scripts/export_onnx.py --ckpt ... --out model.onnx` | Exports the streaming graph and **verifies numerical parity** against PyTorch. Fails loudly on divergence — a graph that exports cleanly but is wrong produces plausible audio nobody notices. |
| `python scripts/bench_stream.py --ckpt ... --onnx ...` | Per-frame latency and RTF for both backends, plus a defensible latency budget. Run this unchanged on the Jetson when it arrives. |
| `python scripts/live_demo.py --list-devices` | Lists audio devices with indices. |
| `python scripts/live_demo.py --ckpt ... --onnx ...` | **Live mic → model → headphones**, real time. `b` toggles bypass for live A/B, `q` quits. |
| `python scripts/live_demo.py --ckpt ... --record mysession` | Live, **and saves both sides**: `mysession_input.wav` (raw mic) and `mysession_enhanced.wav`. Play back to back to hear exactly what the model did to your voice. |
| `python scripts/live_demo.py --ckpt ... --file in.wav --out enhanced.wav` | Same streaming path, no audio hardware. Reproducible, scriptable. |

**Live demo flags:** `--limit 0.7` output soft-limiter (0 disables), `--no-guard`
disables the acoustic-feedback auto-mute, `--in-device` / `--out-device` pick hardware.

> **Use headphones for the live demo.** Mic + speakers in one room will howl — that is
> acoustic feedback, not a model fault. On a laptop, unplugging a headset silently
> re-routes input to the internal mic sitting inches from the speakers, which is exactly
> when it happens. A soft limiter and a sustained-energy auto-mute guard against it;
> press `r` to resume after a trip.

---

## What's here

```
anc/
  audio.py              STFT/iSTFT (causal, streamable), ERB bank, deep filtering
  losses.py             compressed-complex + multi-res STFT + onset-weighted
  metrics.py            PESQ/STOI/SI-SDR + TRS/GATE transient metrics
  classical.py          spectral subtraction, Wiener, two-mic NLMS
  config.py             YAML -> dataclasses, fails loudly on unknown keys
  data/
    taxonomy.py         stationary / non-stationary / impulsive
    mixer.py            SNR bed + separate impulsive event injector   <- core IP
    blast.py            physically-grounded muzzle-blast synthesis
    dataset.py          on-the-fly train set, frozen eval set
    manifest.py         catalog build + licence provenance
  models/
    subband_df.py       SubBandDF: ERB gain stage + deep-filter stage
    layers.py           causal conv w/ cache, dual-path GRU
  engine/               training loop, stratified evaluation
  stream/
    runtime.py          frame-synchronous session (torch | onnx backends)
    export.py           ONNX export + benchmarking

configs/    base.yaml (real), smoke.yaml (fast)
docs/       PLAN.md, DECISIONS.md, DATA.md, WORKFLOW.md, research-brief.html
```

---

## Measured on the dev machine (RTX 3050 6 GB laptop)

| | |
|---|---|
| Model | 141,851 params, strictly causal, 1 or 2 mics |
| Algorithmic latency | **32.0 ms** (STFT window; no lookahead) |
| Streaming RTF, ONNX Runtime, 1 thread | **0.088** (1.41 ms / 16 ms frame) |
| Streaming RTF, PyTorch eager | 0.80 — **~9× slower**, dispatch-bound |
| ONNX vs PyTorch agreement | 6.9e-8 |
| Streaming vs offline parity | 1.3e-5 max abs |
| STFT round-trip | exact to 1.4e-6 |
| Mixer SNR / peak-ratio accuracy | 0.000 dB / 0.00 dB |
| **Live mic demo** | **3,314 blocks, 0 xruns** (torch backend) |
| Capacity headroom | 707 K params still RTF 0.195 |

Findings worth carrying into the write-up:

1. **Per-frame streaming inference is dispatch-bound, not compute-bound.** The 141 K
   model benchmarks *faster* than a 68 K one in PyTorch eager. PyTorch RTF is not a
   valid signal for sizing a model — only the ONNX number is.
2. **Training wall-clock on a 6 GB laptop GPU is the binding constraint**, not
   inference. There is ~10× inference headroom to grow into.

---

## The technical claim

The acceptance targets are already met by published lightweight models on standard
benchmarks (GTCRN: SI-SNR 18.8 / STOI 0.940 / PESQ 2.87 at 48 K params). **The
differentiator is impulsive noise**, and three things target it specifically:

- **The mixer treats transients as events, not as SNR.** A gunshot is near-silent for
  950 ms then 100+ dB above the speech for 3 ms; mixing it at an utterance SNR models
  something that does not occur. Bed noise gets an SNR, events get a rate and a
  peak-to-speech-peak ratio, with recorded onsets. ([D5](docs/DECISIONS.md))
- **SI-SNR is reported, not optimised.** It is one energy-dominated scalar over the
  utterance, and its cheapest minimiser for a 3 ms burst is to zero those frames —
  taking the speech with them. Composite loss instead, with an onset-weighted term over
  the 200 ms after each transient. ([D4](docs/DECISIONS.md))
- **TRS and GATE measure what averaged PESQ cannot** — whether the talker survived the
  event, or whether the model punched a hole and scored well for it. Reported as a pair,
  with event-free controls. ([D6](docs/DECISIONS.md))

---

## Status — day 2 of 27 (submission 20 Sep 2026)

**Infrastructure complete and de-risked by measurement.** 45 tests passing; live demo,
ONNX export, streaming parity and mixer accuracy all verified on real hardware.

**Not started:** real datasets, any trained model, the write-up. See
[`docs/PLAN.md`](docs/PLAN.md).

> **The only checkpoint that exists is 60 steps on synthetic toy data.** It proves the
> training loop runs; it has not learned to denoise anything. Enhanced audio will sound
> *worse* than the input right now — that is expected, not a fault. Audio quality
> becomes meaningful after week-2 training on real data.

Open items:

- **PESQ resolved (25 Aug)** via a conda-forge binary, not a normal pip install —
  it will NOT survive a venv rebuild without re-running the fix. See
  [`docs/DATA.md`](docs/DATA.md) §0 before recreating `.venv`.
- **Datasets not acquired.** Ordered plan in `docs/DATA.md`. Cadre/NIJ is unavailable;
  replaced by FSD50K plus synthetic blast augmentation.
- **Two-mic track cut** — no simultaneous two-channel capture on this hardware
  ([D11](docs/DECISIONS.md)). Simulated two-mic result retained; the event-detection
  tap takes its place in week 3.

Plan and gates: [`docs/PLAN.md`](docs/PLAN.md) · Design rationale:
[`docs/DECISIONS.md`](docs/DECISIONS.md) · Testing & training:
[`docs/WORKFLOW.md`](docs/WORKFLOW.md)
