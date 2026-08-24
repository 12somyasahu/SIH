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

## Quickstart — runs in about two minutes, no dataset needed

Every command is a **single line**: the dev box runs PowerShell, which rejects bash-style
`\` continuations with `Missing expression after unary operator '--'`.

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

**The second line is not optional on Windows.** `pip install -e .` resolves `torch` from
PyPI, whose default Windows wheel is **CPU-only** — training then runs ~20x slower and
the only symptom is one line reading `device: cpu`. `scripts/check_env.py` catches this
and the other quiet degradations (missing PESQ, no ONNX Runtime, no 2-channel input
device); `scripts/train.py` now refuses to start a CPU run unless you pass `--allow-cpu`.

The synthetic corpus exists so the entire pipeline is testable before any real dataset
lands. Real data is a catalog swap, not an integration.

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
    dataset.py          on-the-fly train set, frozen eval set
    manifest.py         catalog build + licence provenance
  models/
    subband_df.py       SubBandDF: ERB gain stage + deep-filter stage
    layers.py           causal conv w/ cache, dual-path GRU
  engine/               training loop, stratified evaluation
  stream/
    runtime.py          frame-synchronous session (torch | onnx backends)
    export.py           ONNX export + benchmarking
scripts/                entry points
configs/                base.yaml (real), smoke.yaml (fast)
docs/                   PLAN.md, DECISIONS.md, DATA.md
```

---

## Measured on this machine (RTX 3050 6 GB laptop, i-series CPU)

| | |
|---|---|
| Model | 141,851 params, strictly causal, 1 or 2 mics |
| Algorithmic latency | **32.0 ms** (STFT window; no lookahead) |
| Streaming RTF, ONNX Runtime, 1 thread | **0.088** (1.41 ms / 16 ms frame) |
| Streaming RTF, PyTorch eager | 0.80 — **~9× slower**, dispatch-bound |
| ONNX vs PyTorch numerical agreement | 6.9e-8 |
| Streaming vs offline parity | 1.3e-5 max abs |
| STFT round-trip | exact to 1.4e-6 |
| Mixer SNR / peak-ratio accuracy | 0.000 dB / 0.00 dB |
| Capacity headroom | 707 K params still RTF 0.195 |

Two findings worth carrying into the write-up:

1. **Per-frame streaming inference is dispatch-bound, not compute-bound.** The 141 K
   model benchmarks *faster* than a 68 K one in PyTorch eager. PyTorch RTF is therefore
   not a valid signal for sizing a model — only the ONNX number is.
2. **Training wall-clock on a 6 GB laptop GPU is the binding constraint**, not inference.
   There is ~10× inference headroom to grow into.

---

## The technical claim

The acceptance targets are already met by published lightweight models on standard
benchmarks. **The differentiator is impulsive noise**, and three things here target it
specifically:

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

## Status

Skeleton complete and verified end to end on synthetic data; 33 tests passing.
Real datasets not yet acquired — see [`docs/DATA.md`](docs/DATA.md) for the ordered
acquisition plan and the two day-1 blockers (MSVC toolchain for PESQ, Cadre/NIJ
registration).

Plan and gates: [`docs/PLAN.md`](docs/PLAN.md) · Design rationale:
[`docs/DECISIONS.md`](docs/DECISIONS.md)
