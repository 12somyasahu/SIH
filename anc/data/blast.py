"""Physically-grounded muzzle-blast and explosion synthesis.

Why this exists
---------------
The permissively-licensed *real* impulsive corpus available to this project is
small: ~2,148 Zenodo clips across **four** firearms, plus MAD's YouTube-sourced
gunshots (broadcast-limited, so their transients are already compressed). The
Cadre/NIJ set (~10,000 recordings, 20 firearms) is behind a registration wall
that is not open to everyone.

Four weapons is not enough to hold out by firearm type, and it is not enough to
stop the model memorising four specific spectral signatures instead of learning
what a transient *is*.

So the physical parameters that actually govern a blast signature are sampled
directly, giving unlimited diversity along the axes that matter:

* **positive-phase duration** (T+), which scales with charge mass and calibre and
  sets where the energy sits in frequency;
* **decay shape** (alpha), the difference between a sharp crack and a rolling boom;
* **ballistic crack**, the N-wave from a supersonic projectile, which arrives
  *before* the muzzle blast at downrange positions;
* **ground/surface reflection** geometry, which is what makes two recordings of
  the same weapon sound different;
* **range**, through spherical spreading and frequency-dependent air absorption.

Model
-----
The blast wave itself is the modified Friedlander waveform, the standard
analytical model for a free-field pressure pulse:

    p(t) = Ps * (1 - t/T) * exp(-alpha * t / T),   t >= 0

It rises instantaneously, crosses zero at t = T, and recovers through a negative
phase. That discontinuous rise is exactly the property that defeats an LMS
filter whose convergence time is hundreds of milliseconds.

Honest limitation
-----------------
**Train on these; do not evaluate on them.** Grading a model on the output of
your own generator measures the generator, not the model. The frozen evaluation
sets must be built from real recordings (Zenodo / MAD / FSD50K). This is a
training-set augmentation and should be described as one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, lfilter

__all__ = ["BlastParams", "WEAPON_CLASSES", "synthesize_blast", "sample_params"]


@dataclass
class BlastParams:
    """One blast signature. All times in ms unless noted."""

    positive_phase_ms: float = 1.0     # T+ : ~0.2-1 ms small arms, 10-40 ms artillery
    alpha: float = 1.0                 # decay shape; <1 rolling, >1 sharp
    crack: bool = False                # supersonic projectile N-wave
    crack_duration_us: float = 250.0
    crack_lead_ms: float = 3.0         # crack arrives before the muzzle blast
    crack_gain: float = 0.7
    reflections: list[tuple[float, float, float]] = field(default_factory=list)
    #                    (delay_ms, gain, lowpass_hz)
    distance_m: float = 25.0
    off_axis: float = 0.0              # 0 = on-axis, 1 = fully off-axis (softer, longer)


# Ranges per weapon class. Kept coarse on purpose -- the point is coverage of the
# parameter space, not a claim to model any specific weapon.
WEAPON_CLASSES: dict[str, dict] = {
    "pistol":    dict(T=(0.20, 0.60), alpha=(0.8, 1.4), crack_p=0.15, dist=(5, 60)),
    "rifle":     dict(T=(0.30, 1.00), alpha=(0.9, 1.6), crack_p=0.85, dist=(10, 200)),
    "heavy_mg":  dict(T=(0.60, 2.00), alpha=(0.7, 1.3), crack_p=0.80, dist=(20, 300)),
    "cannon":    dict(T=(3.00, 12.0), alpha=(0.6, 1.1), crack_p=0.30, dist=(50, 500)),
    "artillery": dict(T=(10.0, 40.0), alpha=(0.5, 1.0), crack_p=0.00, dist=(100, 1500)),
    "explosion": dict(T=(5.00, 60.0), alpha=(0.4, 1.0), crack_p=0.00, dist=(30, 800)),
}


def sample_params(rng: np.random.Generator, weapon: str | None = None) -> tuple[BlastParams, str]:
    weapon = weapon or str(rng.choice(list(WEAPON_CLASSES)))
    c = WEAPON_CLASSES[weapon]

    n_refl = int(rng.integers(0, 4))
    reflections = []
    for _ in range(n_refl):
        # Ground bounce and nearby surfaces: a few ms to a few tens of ms, always
        # attenuated, always duller than the direct path.
        reflections.append(
            (
                float(rng.uniform(1.0, 45.0)),
                float(rng.uniform(0.15, 0.65)),
                float(rng.uniform(900.0, 6000.0)),
            )
        )

    p = BlastParams(
        positive_phase_ms=float(rng.uniform(*c["T"])),
        alpha=float(rng.uniform(*c["alpha"])),
        crack=bool(rng.random() < c["crack_p"]),
        crack_duration_us=float(rng.uniform(120.0, 450.0)),
        crack_lead_ms=float(rng.uniform(0.5, 12.0)),
        crack_gain=float(rng.uniform(0.35, 1.0)),
        reflections=reflections,
        distance_m=float(rng.uniform(*c["dist"])),
        off_axis=float(rng.random()),
    )
    return p, weapon


# --------------------------------------------------------------------------- #
def _friedlander(n: int, sr: int, T_ms: float, alpha: float) -> np.ndarray:
    """Modified Friedlander pressure pulse, normalised to unit peak."""
    T = max(T_ms / 1000.0, 1.0 / sr)
    t = np.arange(n) / sr
    p = (1.0 - t / T) * np.exp(-alpha * t / T)
    p[t > 12.0 * T] = 0.0
    m = np.abs(p).max()
    return p / m if m > 0 else p


def _n_wave(n: int, sr: int, dur_us: float) -> np.ndarray:
    """Ballistic crack: idealised N-wave from a supersonic projectile.

    Sharp rise to +1, linear ramp through zero to -1, sharp return. Very short
    (100-450 us), so most of its energy is high-frequency -- it is the 'crack'
    that precedes the 'thump' of the muzzle blast at downrange microphones.
    """
    L = max(2, int(sr * dur_us / 1e6))
    x = np.zeros(n)
    x[:L] = np.linspace(1.0, -1.0, L)
    return x


def _air_absorption(x: np.ndarray, sr: int, distance_m: float) -> np.ndarray:
    """Frequency-dependent atmospheric absorption, approximated by a lowpass
    whose cutoff falls with range. Real absorption goes roughly as f^2, so
    distant blasts lose their crack and keep their boom."""
    fc = float(np.clip(16000.0 * (12.0 / max(distance_m, 1.0)) ** 0.45, 500.0, 0.45 * sr))
    if fc >= 0.45 * sr:
        return x
    b, a = butter(2, fc / (sr / 2.0), btype="low")
    return lfilter(b, a, x)


def _lowpass(x: np.ndarray, sr: int, fc: float) -> np.ndarray:
    fc = float(np.clip(fc, 100.0, 0.45 * sr))
    b, a = butter(2, fc / (sr / 2.0), btype="low")
    return lfilter(b, a, x)


# --------------------------------------------------------------------------- #
def synthesize_blast(
    params: BlastParams,
    sr: int = 16_000,
    duration_s: float = 1.0,
    lead_silence_s: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render one blast to a peak-normalised float32 waveform.

    The transient onset sits at sample ``int(lead_silence_s * sr)``. The mixer's
    onset-alignment path will find it regardless, but keeping the lead at 0 by
    default makes the alignment exact.
    """
    rng = rng or np.random.default_rng()
    n = int(duration_s * sr)
    lead = int(lead_silence_s * sr)

    # off-axis blasts are longer and softer -- the muzzle is directional
    T = params.positive_phase_ms * (1.0 + 1.2 * params.off_axis)
    direct = _friedlander(n, sr, T, params.alpha)

    x = direct.copy()

    if params.crack:
        crack = _n_wave(n, sr, params.crack_duration_us) * params.crack_gain
        lead_samples = int(params.crack_lead_ms / 1000.0 * sr)
        # the crack ARRIVES FIRST, so the muzzle blast is delayed behind it
        y = np.zeros(n)
        y[:] = crack
        tail = n - lead_samples
        if tail > 0:
            y[lead_samples:] += direct[:tail]
        x = y

    for delay_ms, gain, fc in params.reflections:
        d = int(delay_ms / 1000.0 * sr)
        if d >= n:
            continue
        refl = _lowpass(x, sr, fc) * gain
        x[d:] += refl[: n - d]

    x = _air_absorption(x, sr, params.distance_m)

    # AC-couple. Real microphones do not pass DC, and a residual offset is an
    # artefact the model could learn to key on instead of the transient itself.
    # 2nd order at 30 Hz: a 1st-order 25 Hz section leaves ~-59 dBFS of offset on
    # the long-T+ classes (explosion/artillery reach T+ = 50 ms, and their
    # negative phase runs past 600 ms). Everything below 30 Hz falls in STFT bins
    # 0-1 at this resolution and is unusable regardless.
    b, a = butter(2, 30.0 / (sr / 2.0), btype="high")
    x = lfilter(b, a, x)

    if lead:
        x = np.concatenate([np.zeros(lead), x])[:n] if lead < n else np.zeros(n)

    m = np.abs(x).max()
    if m > 0:
        x = x / m
    return x.astype(np.float32)
