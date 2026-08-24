"""Generate a tiny synthetic corpus so the whole pipeline runs before real data.

This is not a toy for its own sake. Dataset approvals (Cadre/NIJ registration,
Kaggle/Zenodo downloads, ~60 GB of transfers) are days of calendar time, and
none of the pipeline work needs to wait on them. Everything downstream --
mixer, training loop, metrics, ONNX export, the live demo -- can be built and
smoke-tested against this in minutes, so real data arrival becomes a swap of
one catalog file rather than the start of integration.

The signals are crude but structurally right: harmonic speech-like sources with
real pauses, coloured stationary beds, rotor-style amplitude modulation, and
sharp exponentially-decaying transients with leading silence (which is what
makes the mixer's onset-alignment path actually get exercised).

    python scripts/make_synthetic_data.py --out data/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def speech_like(rng, n, sr):
    """Harmonic stack, vibrato, formant-ish shaping, with pauses."""
    t = np.arange(n) / sr
    f0 = rng.uniform(90, 220)
    vib = 1 + 0.02 * np.sin(2 * np.pi * rng.uniform(3, 7) * t)
    x = np.zeros(n)
    for k in range(1, 9):
        x += np.sin(2 * np.pi * f0 * k * vib * t + rng.uniform(0, 6.28)) / (k**1.3)
    syll = (np.sin(2 * np.pi * rng.uniform(2.0, 4.0) * t + rng.uniform(0, 6.28)) > -0.15)
    env = np.convolve(syll.astype(float), np.hanning(int(0.03 * sr)), mode="same")
    env /= env.max() + 1e-9
    return (x * env * 0.3).astype(np.float32)


def stationary(rng, n, sr, kind):
    x = rng.standard_normal(n)
    if kind == "engine_idling":
        b = np.exp(-np.arange(256) / 30.0)
        x = np.convolve(x, b, mode="same")
        x += 0.5 * np.sin(2 * np.pi * rng.uniform(40, 90) * np.arange(n) / sr)
    elif kind == "hvac_hum":
        b = np.exp(-np.arange(512) / 80.0)
        x = np.convolve(x, b, mode="same")
    return (x / (np.abs(x).max() + 1e-9) * 0.3).astype(np.float32)


def nonstationary(rng, n, sr, kind):
    t = np.arange(n) / sr
    x = rng.standard_normal(n)
    if kind == "helicopter_rotor":
        x = np.convolve(x, np.exp(-np.arange(256) / 40.0), mode="same")
        x *= 1 + 0.9 * np.sin(2 * np.pi * rng.uniform(10, 22) * t)
    elif kind == "siren":
        # Phase must be the INTEGRAL of instantaneous frequency. Writing this as
        # sin(2*pi*f(t)*t) gives instantaneous frequency f(t) + t*f'(t), which
        # runs away with t, folds at Nyquist, and injects broadband clicks that
        # look exactly like impulsive events in a spectrogram -- misleading in a
        # corpus whose whole purpose is to exercise impulsive-noise handling.
        f_inst = 700 + 400 * np.sin(2 * np.pi * 0.5 * t)
        x = np.sin(2 * np.pi * np.cumsum(f_inst) / sr)
    return (x / (np.abs(x).max() + 1e-9) * 0.3).astype(np.float32)


def transient(rng, sr, kind):
    """Leading silence + sharp attack + exponential decay (+ reflections)."""
    lead = int(rng.uniform(0.1, 0.7) * sr)
    tau = {"gunshot": 0.004, "artillery_shelling": 0.03, "door_slam": 0.008}[kind]
    L = int(min(1.2, tau * 40) * sr)
    d = rng.standard_normal(L) * np.exp(-np.arange(L) / (tau * sr))
    if kind == "artillery_shelling":
        d = np.convolve(d, np.exp(-np.arange(400) / 120.0), mode="same")
    x = np.concatenate([np.zeros(lead), d])
    for _ in range(rng.integers(0, 3)):  # ground / wall reflections
        dly = int(rng.uniform(0.01, 0.09) * sr)
        g = rng.uniform(0.15, 0.5)
        x[lead + dly : lead + dly + L] += d[: len(x) - lead - dly] * g
    return (x / (np.abs(x).max() + 1e-9) * 0.9).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--sr", type=int, default=16_000)
    ap.add_argument("--n-clean", type=int, default=40)
    ap.add_argument("--n-noise", type=int, default=12)
    ap.add_argument("--n-events", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)

    for i in range(a.n_clean):
        d = out / "clean" / "speech"
        d.mkdir(parents=True, exist_ok=True)
        n = int(rng.uniform(4, 9) * a.sr)
        sf.write(d / f"utt{i:04d}.wav", speech_like(rng, n, a.sr), a.sr)

    for kind, fn in [
        ("engine_idling", stationary), ("hvac_hum", stationary),
        ("helicopter_rotor", nonstationary), ("siren", nonstationary),
    ]:
        d = out / "noise" / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.n_noise):
            n = int(rng.uniform(5, 12) * a.sr)
            sf.write(d / f"{kind}{i:03d}.wav", fn(rng, n, a.sr, kind), a.sr)

    for kind in ("gunshot", "artillery_shelling", "door_slam"):
        d = out / "noise" / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.n_events):
            sf.write(d / f"{kind}{i:03d}.wav", transient(rng, a.sr, kind), a.sr)

    d = out / "rir"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        L = int(rng.uniform(0.1, 0.4) * a.sr)
        h = rng.standard_normal(L) * np.exp(-np.arange(L) / (rng.uniform(0.02, 0.1) * a.sr))
        h[0] = 1.0
        sf.write(d / f"rir{i:02d}.wav", (h / np.abs(h).max()).astype(np.float32), a.sr)

    print(f"synthetic corpus written to {out.resolve()}")
    print("next:  python scripts/build_manifests.py --synthetic")


if __name__ == "__main__":
    main()
