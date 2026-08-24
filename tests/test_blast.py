"""Synthetic blast generator: assert the physics, not just the shapes.

These are augmentation data. If the generator produces something that is not
transient-like, it silently weakens the training signal for the one noise class
the whole project is about -- and nothing downstream would catch it.
"""

from __future__ import annotations

import numpy as np
import pytest

from anc.data.blast import WEAPON_CLASSES, sample_params, synthesize_blast
from anc.data.taxonomy import NoiseClass, classify

SR = 16_000


def _centroid(x, sr=SR):
    S = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((S * f).sum() / max(S.sum(), 1e-12))


@pytest.mark.parametrize("weapon", list(WEAPON_CLASSES))
def test_output_is_wellformed(weapon):
    rng = np.random.default_rng(0)
    p, _ = sample_params(rng, weapon)
    x = synthesize_blast(p, SR, 1.0, rng=rng)
    assert x.dtype == np.float32
    assert len(x) == SR
    assert np.isfinite(x).all()
    assert abs(np.abs(x).max() - 1.0) < 1e-5, "should be peak-normalised"
    # -66 dBFS. Most classes land near 1e-10; the long-T+ ones (explosion,
    # artillery: T+ up to 60 ms, alpha down to 0.4) sit around 1e-4 because
    # their negative phase runs past 600 ms and a 30 Hz high-pass cannot fully
    # clear it. Filtering harder would start eating the audio band for no gain.
    assert abs(float(x.mean())) < 5e-4, "AC-coupled: no meaningful DC offset"


def test_longer_positive_phase_is_lower_frequency():
    """T+ scales with charge mass and sets where the energy sits. A cannon must
    not sound like a pistol -- if this inverts, the generator is wrong."""
    rng = np.random.default_rng(1)
    cents = {}
    for w in ("pistol", "cannon", "artillery"):
        vals = []
        for s in range(8):
            p, _ = sample_params(np.random.default_rng(s), w)
            p.crack = False           # isolate the blast term
            p.reflections = []
            p.distance_m = 50.0       # hold range fixed
            vals.append(_centroid(synthesize_blast(p, SR, 1.0, rng=rng)))
        cents[w] = float(np.mean(vals))
    assert cents["pistol"] > cents["cannon"] > cents["artillery"], cents


def test_distance_removes_high_frequencies():
    """Air absorption goes as ~f^2: distant blasts lose the crack, keep the boom."""
    rng = np.random.default_rng(2)
    p, _ = sample_params(rng, "rifle")
    p.crack, p.reflections = False, []
    near = _centroid(synthesize_blast(_at(p, 10.0), SR, 1.0, rng=rng))
    far = _centroid(synthesize_blast(_at(p, 800.0), SR, 1.0, rng=rng))
    assert near > far * 1.5, f"near={near:.0f} far={far:.0f}"


def _at(p, d):
    import copy

    q = copy.deepcopy(p)
    q.distance_m = d
    return q


def test_onset_is_abrupt():
    """The defining property: a rise far faster than any adaptive filter can
    track. Asserts the transient reaches 90% of peak within ~5 ms."""
    rng = np.random.default_rng(3)
    for w in ("pistol", "rifle", "heavy_mg"):
        p, _ = sample_params(rng, w)
        p.crack, p.reflections = False, []
        x = synthesize_blast(p, SR, 1.0, rng=rng)
        pk = np.abs(x).max()
        first = int(np.flatnonzero(np.abs(x) >= 0.9 * pk)[0])
        assert first / SR < 0.005, f"{w}: reached peak at {first/SR*1000:.1f} ms"


def test_energy_is_concentrated_in_time():
    """Impulsive, not stationary: most energy inside a short window."""
    rng = np.random.default_rng(4)
    p, _ = sample_params(rng, "rifle")
    x = synthesize_blast(p, SR, 1.0, rng=rng)
    e = x.astype(np.float64) ** 2
    frac = e[: int(0.1 * SR)].sum() / max(e.sum(), 1e-12)
    assert frac > 0.8, f"only {frac:.2%} of energy in the first 100 ms"


def test_parameters_actually_vary():
    """The whole point is diversity beyond four real firearms."""
    rng = np.random.default_rng(5)
    ps = [sample_params(rng)[0] for _ in range(60)]
    assert len({round(p.positive_phase_ms, 2) for p in ps}) > 40
    assert len({len(p.reflections) for p in ps}) > 1
    assert any(p.crack for p in ps) and not all(p.crack for p in ps)


def test_folder_labels_route_to_events_pool():
    """Baked clips must land in the impulsive pool via the normal taxonomy."""
    assert classify("gunshot_synth") is NoiseClass.IMPULSIVE
    assert classify("explosion_synth") is NoiseClass.IMPULSIVE
