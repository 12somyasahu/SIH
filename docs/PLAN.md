# SIH26052 — 27-day plan

**Updated:** 25 Aug 2026 (day 2 of 27) · **Started:** 24 Aug 2026 · **Submission:** 20 Sep 2026 · **Solo** · RTX 3050 6 GB laptop · no Jetson yet

---

## The strategic read

The stated acceptance targets are **SNR > 15 dB, STOI > 0.85, PESQ > 2.5**. Published
lightweight models already clear all three on standard benchmarks — GTCRN reports
SI-SNR 18.8 / STOI 0.940 / PESQ 2.87 on VCTK-DEMAND at 48 K parameters.

So the benchmark bar is *not* the hard part. The hard part is the sentence in the
problem statement that says classical methods fail on "highly dynamic and non-linear"
noise. **The differentiator is the impulsive-noise pipeline and the evidence that it
works — not the architecture.** Every scheduling decision below follows from that.

Three things follow:

1. **Build the measuring instrument before the model.** A frozen, stratified eval set
   and the transient metrics come first. Without them there is no way to tell whether
   any change in weeks 2–3 helped.
2. **Beat the classical baselines on *impulsive* noise specifically**, and show the
   split. An averaged PESQ hides exactly the result worth showing.
3. **Protect the live demo.** It is the single most persuasive artefact and it does
   not need the Jetson.

---

## Status — end of day 2 (25 Aug)

Infrastructure complete and **de-risked by measurement, not assumption**. Front-loaded
deliberately so the rest of the month is data and training, not plumbing.

| Component | State | Evidence |
|---|---|---|
| STFT/iSTFT, causal, streamable | done | round-trip exact to 1.4e-6; causality test |
| `SubBandDF` model, 141 K params | done | 1-mic and 2-mic variants |
| Streaming parity (offline == frame-by-frame) | done | 1.3e-5 max abs diff |
| ONNX export + ORT runtime | done | 6.9e-8 vs torch; **RTF 0.088** |
| **Live mic demo** | **done** | **3,314 blocks, 0 xruns** |
| Mixer with impulsive event injector | done | SNR exact to 0.000 dB, peak-ratio to 0.00 dB |
| Synthetic blast augmentation | done | centroid 2055 Hz (pistol) -> 467 Hz (artillery) |
| Frozen stratified eval sets | done | 12/12/12 class balance |
| Transient metrics (TRS / GATE) | done | discriminates model vs baselines on smoke run |
| Classical baselines (specsub/Wiener/NLMS) | done | scored in the same table |
| Training loop (AMP, accum, ledger, CPU guard) | done | loss 3.74 -> 3.25 in 60 steps |
| Demo renderer (A/B WAVs + spectrograms) | done | `scripts/render_demo.py` |
| Environment + audio-hardware diagnostics | done | `check_env.py`, `survey_inputs.py`, `check_mic_array.py` |
| Test suite | done | **45 passing** |

**Findings banked** (all worth a slide):
- ONNX Runtime is **~9x faster** than PyTorch eager for per-frame streaming
  (RTF 0.80 -> 0.088). Per-frame inference is dispatch-bound, not compute-bound, so
  PyTorch RTF is not a valid sizing signal.
- Inference has ~10x headroom (707 K params still RTF 0.195), so **training wall-clock
  on the 3050, not inference, is the binding constraint**.
- fp16 makes any epsilon below ~1e-7 a lie: `clamp_min(1e-10)` flushes to zero under
  AMP, producing `log10(0)` and `0 ** -0.7`. Cost a debugging session (D9).
- No simultaneous two-channel capture on this laptop -> two-mic track cut (D11).

**Not started:** real datasets, any trained model, the write-up.

---

## Week 1 · 24–30 Aug — data and the bar

Everything here is calendar-blocked by downloads and registrations, so it starts now.

- [x] **PESQ — resolved 25 Aug**, via a conda-forge binary (compiler route failed twice,
      no cl.exe on the machine). Fragile: does NOT survive a venv rebuild. Recovery steps
      in `DATA.md` §0 -- re-run them if `check_env.py` ever shows pesq back to WARN.
- [x] ~~Cadre/NIJ~~ **unavailable**; replaced by FSD50K + synthetic blast augmentation
      (`anc/data/blast.py`, built and tested). Generate any time:
      `python scripts/make_blast_corpus.py --out data/synth_blast --n 3000`
- [ ] **Days 1–3:** pull LibriSpeech train-clean-100, DEMAND, MUSAN, OpenSLR RIRs,
      MAD (Kaggle), Zenodo multi-firearm. ~60–80 GB. Script order in `DATA.md`.
- [ ] **Day 2:** screen MAD for clipping; **drop its `communication` class** — it is
      speech, and it would train the model to suppress talkers.
- [ ] **Days 3–4:** build the real catalog; check the licence report prints clean
      (no CC BY-NC in training pools).
- [ ] **Day 4:** freeze `eval_dev.jsonl` (500 clips) and `eval_test.jsonl` (500, different
      seed, opened only in week 4). **Never regenerate `eval_dev` after this point.**
- [ ] **Day 5:** score classical baselines on the frozen set. This is the number to beat.
- [ ] **Days 5–7:** ⭐ **record 2–3 h of your own audio.** Yourself, the actual headset,
      operational phraseology, raised vocal effort, Indian-accented English/Hindi.
      No public corpus contains this. It is the highest-leverage day of the month and it
      is the only honest check on the synthetic-to-real gap that Interspeech 2024 showed
      wrecks models like these.

**Gate (30 Aug):** baseline numbers in a table, split by noise class. If not, cut the
two-mic track immediately.

---

## Week 2 · 31 Aug – 6 Sep — first real model

- [ ] Train v1 single-mic on the real catalog (`configs/base.yaml`).
      Budget overnight runs: `--max-minutes 480`.
- [ ] **The headline ablation:** train the same config with `--no-transient-loss`.
      This is the experiment that justifies the loss design and it is the core
      technical claim of the submission. Run it early — it needs two full runs.
- [ ] Sweep capacity once (141 K → 267 K → 707 K) if wall-clock allows. Inference
      headroom exists; the question is only whether the data supports the capacity.
- [ ] Check the synthetic-to-real gap on your own recordings.

**Gate (6 Sep):** v1 beats both classical baselines on the impulsive stratum, and the
transient-loss ablation shows a measurable gap in TRS/GATE.

---

## Week 3 · 7–13 Sep — two-mic and hardening

- [ ] ⭐ **Event-detection tap** (promoted from optional — see D11). Classify and
      timestamp suppressed transients off the encoder, surfaced out-of-band. Needs no
      extra hardware, uses labelled data already in the catalog. In a defence context an
      impulsive event is *information*; a system that silently deletes it has degraded
      situational awareness while appearing to improve the audio.
- [ ] Fine-tune on your own recordings.
- [ ] ~~Two-mic variant~~ **CUT** — no simultaneous two-channel capture on the dev
      laptop (D11, measured). Keep the simulated result: train `n_mics: 2` on the
      mixer's synthesised reference channels and **demonstrate the speech-leakage
      failure** — NLMS cancels the talker as leakage rises, the learned model does not.
      Cleanest "why AI" evidence available, already instrumented. Report it explicitly
      as simulation-only.

**Gate (13 Sep): hard model freeze.** Anything not converged is cut, not carried.

---

## Week 4 · 14–20 Sep — ship

- [ ] Export final ONNX; verify parity (`scripts/export_onnx.py` fails loudly if it drifts).
- [ ] Benchmark streaming RTF; publish the torch-vs-ONNX finding.
- [ ] **Live demo working by 17 Sep.** Three days of buffer, non-negotiable.
- [ ] Score `eval_test.jsonl` — the held-out set — **once**. That number is the result.
- [ ] Failure-mode pass: clipped input, silence, pure noise, mic disconnect, extreme SNR.
- [ ] Fixed A/B demo clip: 30 s with a gunshot, three ways, spectrograms side by side.
- [ ] Write-up: latency budget, licence provenance, the ablation, torch-vs-ONNX,
      and the comparison against DRDO's own published 14.05 dB CRN result
      (*Defence Science Journal* 76(3), 2026 — DRDO-DEAL Dehradun; likely the sponsoring lab).

**Gate (20 Sep):** rehearsed 5-minute demo that survives one thing going wrong.

---

## Explicitly deferred, and why

| Cut | Reason |
|---|---|
| Knowledge distillation from a large teacher | Teachers need 16–24 GB. The 3050 has 6. |
| Generative / diffusion enhancement | Wrong failure mode for comms (hallucinates speech); needs VRAM we lack. URGENT 2025's winner was discriminative. |
| Deep-filter lookahead (`df_lookahead > 0`) | Needs an output delay line through the whole streaming path. Worth ~1 PESQ tenth; costs 2 days. Revisit only if week 3 is clear. |
| TensorRT / INT8 | No board. And TRT-SE measured TensorRT *slower* than ORT-CPU for per-frame streaming (2.2 ms vs 1.0 ms) — host↔device transfer dominates. Scripts are staged in `deploy/jetson/`, unrun. |
| 48 kHz fullband | Doubles compute for bandwidth a comms channel discards anyway. |

---

## Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| ~~PESQ never installs~~ | resolved | **Fixed 25 Aug** via conda-forge binary (D-note in `DATA.md` §0). Fragile across venv rebuilds -- re-check `check_env.py` after any. |
| Dataset downloads slip | med | Synthetic corpus already unblocks all pipeline work; real data is a catalog swap. |
| ~~Two-mic scope creep~~ | resolved | **Cut 25 Aug** — hardware cannot capture two channels at once (D11). Simulation-only result retained. |
| Overfit to 4 firearms | high | Cadre/NIJ lost. Synthetic blast augmentation (`anc/data/blast.py`) covers the physical parameter space; hold out by firearm type; eval stays on real clips only. |
| Synthetic-to-real gap | high | Own recordings (week 1) are the only honest check. |
| Laptop thermal throttling | med | `--max-minutes`; budget runs overnight; ledger survives interruption. |
| Solo — illness/blockage | med | Every gate has a documented cut. Demo path is the protected one. |

---

## Daily rhythm

```bash
python -m pytest tests/ -q                       # before any commit
python scripts/train.py --config configs/smoke.yaml   # after any pipeline change (~10 s)
```

The ledger at `artifacts/runs/*/ledger.jsonl` is append-only. Over four weeks it is the
only reliable answer to "was that change actually an improvement?"
