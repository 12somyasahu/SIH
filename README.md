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

scripts/
  check_env.py          environment diagnosis -- run first, and after any pip install
  make_synthetic_data.py / build_manifests.py / make_evalset.py     data pipeline
  make_blast_corpus.py  synthetic impulsive augmentation
  train.py / evaluate.py                                            model
  export_onnx.py / bench_stream.py / live_demo.py                   deployment
  render_demo.py        A/B WAVs + spectrograms -- the listening test
  survey_inputs.py / check_mic_array.py                             audio hardware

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

Open items:

- **PESQ not installed.** Needs the MSVC *"Desktop development with C++"* workload
  (the Build Tools shell alone is not enough), then `pip install pesq`.
  PESQ > 2.5 is a graded criterion. See [`docs/DATA.md`](docs/DATA.md).
- **Datasets not acquired.** Ordered plan in `docs/DATA.md`. Cadre/NIJ is unavailable;
  replaced by FSD50K plus synthetic blast augmentation.
- **Two-mic track cut** — no simultaneous two-channel capture on this hardware
  ([D11](docs/DECISIONS.md)). Simulated two-mic result retained; the event-detection
  tap takes its place in week 3.

Plan and gates: [`docs/PLAN.md`](docs/PLAN.md) · Design rationale:
[`docs/DECISIONS.md`](docs/DECISIONS.md) · Testing & training:
[`docs/WORKFLOW.md`](docs/WORKFLOW.md)
