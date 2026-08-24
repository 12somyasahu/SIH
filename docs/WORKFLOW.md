# Workflow: how to test, train, and evaluate

Every command is a **single line** — PowerShell rejects bash `\` continuations.

---

## 0. Before anything

```bash
python scripts/check_env.py
```

Exits non-zero and prints the exact fix for anything degraded. Run it after every
`pip install` and on every new machine. It exists because a fresh venv silently
installed CPU-only torch and the only symptom was one line reading `device: cpu`.

---

# Part 1 — Testing

Four layers, cheapest first. Run layer 1 and 2 constantly; 3 and 4 at milestones.

## Layer 1 — Unit tests (~7 s)

```bash
python -m pytest tests/ -q
```

45 tests. Not coverage padding — each one pins something that fails *silently*:

| File | What it protects |
|---|---|
| `test_streaming_parity.py` | Offline and frame-by-frame must produce identical audio. A streaming bug produces plausible-sounding output that no one catches by ear, and it surfaces on the demo machine in week 4. Asserts at every layer: STFT round-trip, causality, per-layer state, whole model, chunk-size independence, and the exported ONNX graph. |
| `test_mixer.py` | SNR and event peak-ratio must be exactly what was requested. If the mixer lies, every number for the next month is wrong and nothing downstream can detect it. Also pins onset placement (transient metrics measure windows from it) and JSONL round-tripping (frozen eval sets must reload bit-identically). |
| `test_blast.py` | The synthetic blast generator must produce something transient-like: sub-ms rise, >80 % of energy in 100 ms, centroid falling with T+ and range. Asserts the physics, not the tensor shapes. |

Two are regression tests for bugs that actually happened:

- `test_no_nan_under_amp_on_degenerate_input` — `clamp_min(1e-10)` is a no-op in
  fp16 (subnormals bottom out near 6e-8), so `log10(0)` and `0 ** -0.7` went
  infinite. It looked like "NaN on ~25 % of GPU batches, never on CPU".
- `test_stft_is_causal` — guards against anyone "simplifying" the hand-rolled
  STFT back to `torch.stft(center=True)`, whose reflection padding is non-causal.

**Rule: never commit with these red.**

## Layer 2 — Smoke pipeline (~2 min, no dataset)

Run the whole system end to end on a generated toy corpus. This catches shape,
config and plumbing bugs that unit tests miss.

```bash
python scripts/make_synthetic_data.py
python scripts/build_manifests.py --synthetic
python scripts/make_evalset.py --catalog data/manifests/catalog_synthetic.json --out data/manifests/eval_smoke.jsonl --n 36 --duration 2.0
python scripts/train.py --config configs/smoke.yaml
python scripts/evaluate.py --config configs/smoke.yaml --ckpt artifacts/runs/smoke/last.pt --specs data/manifests/eval_smoke.jsonl
```

Healthy output: loss falls (≈3.7 → ≈3.2 in 60 steps), validation SI-SNR improves,
the evaluation table prints with all four systems. The absolute numbers are
meaningless — 60 steps on toy data. **You are testing that it runs, not that it works.**

Run this after any change to the model, mixer, losses or config schema.

## Layer 3 — Environment and hardware

```bash
python scripts/check_env.py
python scripts/survey_inputs.py
python scripts/check_mic_array.py
```

`survey_inputs.py` records from each distinct input device and reports which
channels are actually live; `--dual A B` tests whether two devices can be captured
simultaneously and measures clock drift. `check_mic_array.py` decides whether a
"2-channel" device is two real capsules or one plus a dead channel.

Both exist because a device list is misleading: Windows enumerates one microphone
once per audio API, and a mono mic on a jack presents as 2 channels with the second
dead. See D11 — this is what cut the two-mic track.

## Layer 4 — Listen and look (the one metrics cannot replace)

```bash
python scripts/render_demo.py --config configs/base.yaml --ckpt artifacts/runs/base/last.pt --n 3
```

Writes, for the same clip: clean / noisy / spectral-subtraction / Wiener / model
as WAVs, plus a stacked spectrogram with every impulsive event onset marked, plus
`metrics.csv`.

**Do this every time you finish a training run.** PESQ and STOI cannot hear musical
noise, warbling, or a hole punched through a word. Around each marked onset, ask:

- is the burst attenuated, or does it punch straight through?
- **does the speech survive the 200 ms after it**, or is there a hole?
- musical noise / warbling in the gaps (the classic spectral-subtraction artefact)?

This is also the week-4 demo artefact, so it is worth building the habit early.

## What is NOT tested automatically

Know these so you check them by hand:

- **Audio quality.** No test can hear artefacts. Layer 4 is the only defence.
- **Real-world generalisation.** Everything is synthetic mixtures. The Interspeech
  2024 real-world study showed models like these degrade substantially on genuine
  recordings — your own headset recordings are the only honest check.
- **The live demo path.** `live_demo.py` is exercised by hand, not by pytest.
  Re-run it after any change to `stream/runtime.py`.
- **Training convergence.** Tests prove the loop runs, not that it learns.

---

# Part 2 — Training

## Always smoke first

```bash
python scripts/train.py --config configs/smoke.yaml
```

60 steps, ~10 s. If this is broken, a 6-hour run will be broken the same way.

## Real runs

```bash
python scripts/train.py --config configs/base.yaml --max-minutes 480
```

Sized for a 6 GB laptop GPU. Notes that matter on this hardware:

- **`amp: true`** — fp16 body, fp32 STFT and loss. This is the difference between
  a batch that fits and one that does not.
- **`batch_size: 8`, `accum: 2`** — effective batch 16. If you hit OOM, halve
  `batch_size` and double `accum` rather than shrinking the model.
- **`--max-minutes`** — a laptop 3050 throttles thermally; budget in wall-clock,
  not epochs, so an overnight run has a predictable end.
- **`num_workers: 4`** — on Windows workers are *spawned*, so each pays the full
  import cost. Use 0 for smoke runs, 4+ for real ones.
- Training refuses to start on CPU unless you pass `--allow-cpu`.

## Resuming

```bash
python scripts/train.py --config configs/base.yaml --resume artifacts/runs/base/last.pt --max-minutes 480
```

Checkpoints every 2000 steps. A thermal shutdown costs at most that.

## Watching a run

Console every 50 steps; validation every 2000 appends one line to
`artifacts/runs/<name>/ledger.jsonl`. The ledger is append-only and is the only
reliable answer to *"was that change actually an improvement?"* four weeks in.

```bash
python -c "import json;[print(json.loads(l)['step'], round(json.loads(l)['val_si_snr'],2)) for l in open('artifacts/runs/base/ledger.jsonl')]"
```

**Healthy:** training loss falls, `val_si_snr` rises and keeps rising for a while.

**Warning signs:**

| Symptom | Likely cause |
|---|---|
| Loss = `nan` immediately | AMP precision. Check `check_env.py`, then run the AMP regression test. |
| Loss falls, `val_si_snr` flat/falling | Overfitting, or the eval set is too easy/hard. Check the stratified split. |
| Loss plateaus early at a high value | Capacity or LR. Try `conv_ch: 64, gru_hidden: 96` (267 K, still RTF 0.141). |
| Val much worse than train | Expected some; large gap means the mixture distribution is too narrow. |
| CUDA OOM | Halve `batch_size`, double `accum`. |

## The ablation that matters

The core technical claim is that the onset-weighted loss beats plain objectives on
transients. That needs **two full runs**, so start them early in week 2:

```bash
python scripts/train.py --config configs/base.yaml --max-minutes 480
python scripts/train.py --config configs/base.yaml --no-transient-loss --max-minutes 480
```

The second writes to `artifacts/runs/base_notransient/`. Then evaluate both on the
**same frozen set** and compare the impulsive row — specifically TRS and GATE.

If the gap is real, that is your headline result. If there is no gap, that is worth
reporting too, and it is better to know in week 2 than week 4.

---

# Part 3 — Evaluation

## Freeze the sets once, then never touch dev

```bash
python scripts/make_evalset.py --catalog data/manifests/catalog.json --out data/manifests/eval_dev.jsonl --n 500 --seed 20260920
python scripts/make_evalset.py --catalog data/manifests/catalog.json --out data/manifests/eval_test.jsonl --n 500 --seed 19470815
```

- `eval_dev` — every run, all month. **Never regenerate it.** If the ruler changes,
  day-5 and day-20 numbers stop being comparable.
- `eval_test` — opened **once**, in week 4. That number is the reported result.

Specs are stored, not audio: 500 clips is ~300 KB and regenerates bit-identically
from its seed.

## Scoring

```bash
python scripts/evaluate.py --config configs/base.yaml --ckpt artifacts/runs/base/last.pt --csv artifacts/eval_base.csv
```

Omit `--ckpt` to score baselines only — which is exactly what you want on day 5,
before any model exists.

## Reading the table

Results are split by noise class on purpose. A single averaged PESQ hides the whole
point of the project: classical methods hold up on stationary noise and fall over on
impulsive noise. **Always read the `impulsive` row first.**

Two transient columns, and they are only meaningful **together**:

- **TRS** (dB, higher better) — segmental-SNR gained in the 200 ms after each event.
  How much talker was recovered where it counts.
- **GATE** (dB, ~0 is ideal) — output/clean energy in that window.
  Strongly negative = the model gated the frame and punched a hole.
  Positive = residual noise left behind.

TRS alone cannot distinguish "cleaned it up" from "deleted everything" — which is
precisely the failure a plain SI-SNR objective rewards. A model with high TRS and
GATE near −10 dB is destroying speech, not enhancing it. Event-free control windows
are measured alongside so global over-suppression is visible rather than flattered.

Also report **absolute SI-SDR alongside the delta**: SI-SDR *improvement* rises as
input SNR falls even as absolute quality falls, so deltas alone flatter a system the
worse the conditions get.

## Deployment check

```bash
python scripts/export_onnx.py --ckpt artifacts/runs/base/last.pt --out artifacts/subbanddf_stream.onnx
python scripts/bench_stream.py --ckpt artifacts/runs/base/last.pt --onnx artifacts/subbanddf_stream.onnx
```

`export_onnx.py` fails loudly if ONNX and PyTorch diverge — a graph that exports
without error but is numerically wrong produces plausible audio nobody notices.

Then the live demo (use `--onnx`, it is ~8× faster than eager):

```bash
python scripts/live_demo.py --ckpt artifacts/runs/base/last.pt --onnx artifacts/subbanddf_stream.onnx --record session
```

`b` toggles bypass, `r` resumes after a feedback mute, `q` quits. `--record` writes
`session_input.wav` and `session_enhanced.wav` -- a real A/B pair from an actual voice,
which is the artefact worth keeping from a demo run.

**Headphones.** Mic + speakers in one room howls; a soft limiter and a sustained-energy
auto-mute guard against it, but they are a safety net, not a fix.

---

## Daily rhythm

```bash
python -m pytest tests/ -q
python scripts/train.py --config configs/smoke.yaml
```

Before every commit. Together they take under three minutes and catch almost
everything structural.
