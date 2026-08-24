# Decision log

Each entry: what was decided, what it was decided against, and what would reverse it.
Written so the submission can defend its choices, and so a decision is not silently
re-litigated in week 3.

---

## D1 — Model family: two-stage ERB gain + deep filter, ~141 K params

**Decided against:** DCCRN / FullSubNet+ / Conv-TasNet (3.7–8.7 M), MP-SENet /
TF-Locoformer / SEMamba (~2 M but 60+ GFLOPs), DEMUCS (33.5 M).

The problem statement asks for full-band *and* sub-band features, complex-domain
processing, and edge deployment. A two-stage design maps onto that directly:

- **Stage 1** — one real gain per ERB band, applied across the whole spectrum.
  Cheap, and it does most of the work on stationary and slowly-varying noise.
- **Stage 2** — a complex multi-frame FIR ("deep filter", order 5) over the low
  96 bins (~3 kHz), applied on top.

Stage 2 is the transient mechanism, and it is the reason not to use a plain mask.
A per-bin scalar mask can only rescale what is present in that bin; it cannot rebuild
a harmonic that a gunshot partially masked. An FIR across neighbouring frames can pull
the fine structure back out of adjacent frames. This is also what DeepFilterNet's
authors give as the justification for deep filtering on *transient* noise specifically.

The 2 M-parameter TF-attention models are strictly better on VoiceBank-DEMAND, but they
need 16–24 GB to train. On 6 GB they are not reachable, and they are not deployable
either. Not a real option here.

**Reversed if:** the 141 K model plateaus well short of the targets and a capacity sweep
(267 K / 707 K — both measured deployable) closes the gap.

---

## D2 — Real-valued tensors internally, never `torch.complex`

**Decided against:** the more readable complex-dtype implementation (which was written
first, then replaced).

Complex dtypes do not survive ONNX export. `torch.complex`, `view_as_complex` and
complex multiply are among the most common conversion failures in this domain, and
ONNX/TensorRT conversion is a *stated requirement* of the problem, not a nice-to-have.

Discovering this in week 4 would mean rewriting the model with no time to retrain.
Cost of doing it now: about thirty minutes. Complex convenience wrappers
(`enhance_spec`, `enhance_waveform`) remain for training and evaluation code, which
never gets exported.

**Reversed if:** never, while ONNX is a deliverable.

---

## D3 — Flat tuple state, hand-rolled STFT, `center=False`

**Decided against:** `torch.stft(center=True)` and a dict-shaped state.

`center=True` reflection-pads, which is non-causal: frame *t* would depend on samples
after *t*. Offline and streaming would then disagree, and the symptom is plausible
audio with a subtly wrong result that nobody catches by ear.

The framing is therefore explicit — front pad `n_fft - hop`, tail pad the same, no
reflection — and every stateful layer takes and returns its cache so the streaming path
is a literal special case of the offline path with `T=1`. Parity is then true *by
construction*, and `tests/test_streaming_parity.py` asserts it at every layer.

Tail padding is not cosmetic: without it the last frame gets single-window overlap-add
coverage and COLA fails over the final hop. Caught during bring-up
(2.87 max abs error → 1.4e-6 after the fix).

State is a flat tuple in a documented fixed order because it maps one-to-one onto ONNX
graph inputs/outputs. ONNX has no stateful RNN (`onnx/onnx#3315` is still open), so
state has to cross the graph boundary explicitly regardless.

---

## D4 — SI-SNR is reported, not optimised

**Decided against:** SI-SNR as the primary loss, which the problem statement lists first.

Composite instead: power-law-compressed complex spectral loss + multi-resolution STFT
over **short** windows {128, 256, 512} + an onset-weighted term on the 200 ms following
each transient.

Three reasons:

1. The Aug-2024 controlled comparison of six architectures across SNR bands down to
   −20 dB found multi-scale / multi-target objectives clearly beat SI-SDR, and the gap
   widens as SNR falls (arXiv 2408.14582).
2. Loss surveys put SI-SNR/PESQ correlation below 0.9, and note its guiding effect
   *degrades* as the model improves.
3. **Mechanism specific to this problem.** SI-SNR is one energy-dominated scalar over
   the utterance. A 3 ms gunshot is ~0.03 % of a 10 s clip's duration but a large share
   of its energy, so the gradient concentrates on a few frames and the cheapest way to
   satisfy it is to zero them — taking the speech with it. That scores well and punches
   an audible hole through the talker exactly when it matters.

The window set is shifted short deliberately: a 2048-sample window at 16 kHz is 128 ms
and a 3 ms transient is simply invisible to it.

`min_gain = 0.05` on stage 1 is the architectural counterpart — it stops the gain path
hard-gating a frame at all.

**Reversed if:** the week-2 ablation (`--no-transient-loss`) shows no TRS/GATE gap.
That result would be worth reporting either way.

---

## D5 — Impulsive events get their own mixing channel

**Decided against:** the standard DNS synthesizer's single utterance-level SNR.

A gunshot is a *sparse event* — near-silent for 950 ms of every second, then 100+ dB
above the speech for 3 ms. "0 dB SNR over a 10 s utterance" produces a mixture where
either the shot is inaudibly quiet or the speech is; never the condition being modelled.
The two quantities are not commensurable.

So: **bed** noise at a target SNR (stationary + non-stationary), and **events** placed
by drawn event-rate and drawn *peak-to-speech-peak ratio*, with explicit recorded onsets.
Verified exact on both axes (SNR 0.000 dB, peak-ratio 0.00 dB).

Recording the onsets is what makes TRS/GATE computable at all. No public benchmark
reports them, which is why this is worth building rather than borrowing — and it is
the most defensible novelty claim available in the time.

---

## D6 — Transient metrics: TRS and GATE, always as a pair

Utterance-averaged PESQ is blind to a 200 ms hole. Two measures over the post-event
window:

- **TRS** — segmental-SNR improvement. How much talker was recovered where it counts.
- **GATE** — output/clean energy ratio, dB. ~0 = speech survived; strongly negative =
  the model gated the frame and punched a hole; positive = residual noise left.

**They are only meaningful together.** TRS alone cannot distinguish "cleaned it up" from
"deleted everything" — which is precisely the failure a plain SI-SNR objective rewards.
Event-free control windows are measured alongside so a model that over-suppresses
*everywhere* is visible rather than flattered.

---

## D7 — CPU-first deployment; TensorRT is a comparison, not the target

Measured here: PyTorch eager RTF **0.80** vs ONNX Runtime RTF **0.088** for the same
graph, single-threaded — ~9× on dispatch overhead alone. Confirmed by the 141 K model
benchmarking *faster* than the 68 K one in eager mode, which can only happen when
per-op overhead dominates.

The published TRT-SE numbers point the same way: for a streaming SE model, TensorRT on
an RTX 4080 measured **slower** than ONNX Runtime on CPU (2.2 ms vs 1.0 ms per frame),
because host↔device transfer dominates when the engine is invoked once per 16 ms frame.
The "INT8 TensorRT is 4× faster" figures come from vision benchmarks with orders of
magnitude more arithmetic intensity.

So the Orin is chosen for headroom, I/O and concurrency — not because the denoiser needs
275 TOPS. Saying that plainly is stronger than quoting a number that invites the obvious
question about a 1.7 ms frame.

**Reversed if:** on-device measurement contradicts it. `deploy/jetson/` is staged for
exactly that.

---

## D8 — FP16 for any GPU path; never uniform INT8

Published PTQ on an RNN-based SE model: uniform INT8 costs **0.30 PESQ**; mixed
FP16/INT8 (INT8 recurrent layers only) costs **0.06**. A 0.30 PESQ loss is larger than
the entire spread between the best and worst model in the lightweight class — it would
throw away more than the architecture earns.

At 64 GB on an Orin there is no memory pressure to justify it either.

---

## D9 — Feature extraction pinned to fp32 under AMP

**Found during bring-up**, and worth recording because the symptom was misleading.

`clamp_min(1e-10)` is a no-op in fp16: half precision bottoms out near 6e-8 subnormal,
so the epsilon itself flushes to zero, making `log10(0) = -inf` and
`mag ** (c-1) = 0 ** -0.7 = inf`. It only fires on clips containing near-silent bins,
so it presented as *"NaN on GPU for ~25 % of batches, never on CPU, and step 9 recovers"*
— which reads like data corruption or a bad optimiser step, not a precision bug.

Feature extraction now runs under `autocast(enabled=False)` and `_FEAT_EPS = 1e-6` is
fp16-representable as defence in depth. `test_no_nan_under_amp_on_degenerate_input`
pins it.

General lesson worth carrying: **any epsilon smaller than ~1e-7 is a lie under AMP.**

---

## D10 — Denoise only, target = reverberant speech

`mix.target: reverberant` — RIRs are applied to the speech and the *reverberant* signal
is the training target, so the model learns denoising without also being asked to
dereverberate.

The problem statement is about noise. Dereverberation is a harder, separate task that
would consume capacity and training time for something nobody asked for. `target:
anechoic` switches it on if that ever changes.


---

## D11 — Two-mic track cut: no simultaneous capture on the dev hardware

**Measured, 25 Aug 2026.** Not an assumption.

The dev laptop exposes two input endpoints that both look promising in a device
list: `Microphone (Realtek(R) Audio)` (WASAPI/DirectSound/MME) and
`Microphone (Realtek HD Audio Mic input)` (WDM-KS), with an external mic in the
3.5 mm jack. Individually both are live. Together they are not:

* every API pairing (9+10, 5+10, 1+10) fails with `paInvalidDevice`;
* the built-in array alone was already ruled out -- `check_mic_array.py` found a
  24.2 dB level gap, crest factor 3.7 on the right channel (steady noise, not
  speech), and ~0 correlation in the 80-500 Hz band where two capsules
  centimetres apart *must* correlate. Channel R is a dead channel, not a
  second capsule.

Whether the two endpoints are one shared codec pin or two real mics is moot:
neither can be captured concurrently, and reference-channel cancellation needs
both streams at once on a shared clock.

**Consequence.** The two-mic track is cut. It was already first on the cut list
(PLAN.md), so nothing downstream moves. The model keeps `n_mics=2` support and
the mixer keeps generating reference channels with realistic speech leakage --
both are exercised by tests -- so the capability is demonstrable in simulation
and reinstating it is a config change if a 2-channel interface appears.

**What replaces it in week 3:** the event-detection tap. It needs no extra
hardware, uses labelled data already in the catalog, and is the stronger
differentiator anyway -- in a defence context an impulsive event is
*information*, and a system that silently deletes it has degraded the operator's
situational awareness while appearing to improve the audio.

**Reported honestly as:** single-microphone system, with two-microphone
operation validated in simulation only. Do not imply a live two-mic demo.

**Reversed if:** a single 2-channel interface (USB codec, ReSpeaker, miniDSP
UMA-8) arrives with enough time to rehearse a demo -- not merely to train.
