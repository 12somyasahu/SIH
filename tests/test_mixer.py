"""Mixer correctness.

If the mixer lies about SNR or misplaces event onsets, every number the project
produces for the next month is wrong in a way no downstream test can catch --
the training signal is subtly off and the transient metrics measure the wrong
window. These assertions are cheap and they pin the two quantities the whole
evaluation is stratified by.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from anc.data.audio_io import active_rms, rms
from anc.data.mixer import (
    BedSpec, Catalog, ClipRef, EventSpec, MixConfig, NoiseMixer, read_specs, write_specs,
)
from anc.data.taxonomy import NoiseClass, classify

SR = 16_000


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")
    rng = np.random.default_rng(0)
    t = np.arange(6 * SR) / SR

    speech = sum(np.sin(2 * np.pi * f * t) for f in (140, 280, 420)) / 3
    speech *= (np.sin(2 * np.pi * 0.7 * t) > 0)          # real pauses
    sf.write(d / "clean.wav", (speech * 0.3).astype(np.float32), SR)
    sf.write(d / "bed.wav", (rng.standard_normal(6 * SR) * 0.05).astype(np.float32), SR)

    lead, L = int(0.5 * SR), int(0.05 * SR)
    ev = np.zeros(SR, dtype=np.float32)
    ev[lead : lead + L] = rng.standard_normal(L) * np.exp(-np.arange(L) / (0.003 * SR))
    sf.write(d / "shot.wav", ev, SR)

    return Catalog(
        clean=[ClipRef(str(d / "clean.wav"), 6.0, "speech")],
        bed=[ClipRef(str(d / "bed.wav"), 6.0, "engine_idling", "stationary")],
        events=[ClipRef(str(d / "shot.wav"), 1.0, "gunshot", "impulsive")],
    )


@pytest.fixture
def mixer(catalog):
    return NoiseMixer(catalog, MixConfig(duration=4.0, event_prob=0.0, rir_prob=0.0,
                                         clip_prob=0.0, ref_prob=0.0))


# --------------------------------------------------------------------------- #
def test_bed_snr_is_accurate(mixer):
    """Requested SNR must match measured SNR against the speech-ACTIVE level.
    Measuring against plain RMS would silently overstate SNR during speech."""
    errs = []
    for seed in range(40):
        spec = mixer.sample(seed)
        r = mixer.render(spec)
        meas = 20 * np.log10(active_rms(r.clean, SR) / (rms(r.noise) + 1e-12))
        errs.append(meas - spec.snr_db)
    assert np.abs(errs).max() < 0.5, f"max SNR error {np.abs(errs).max():.3f} dB"


@pytest.mark.parametrize("ratio", [-6.0, 0.0, 10.0, 20.0, 30.0])
def test_event_peak_ratio_is_accurate(mixer, catalog, ratio):
    """Impulsive events are placed by peak-to-speech-peak ratio, NOT by SNR --
    utterance SNR is meaningless for a 3 ms transient."""
    spec = mixer.sample(1)
    spec.bed = []
    spec.events = [EventSpec(catalog.events[0].path, 32_000, ratio, "gunshot")]
    r = mixer.render(spec)
    meas = 20 * np.log10(np.abs(r.noise).max() / np.abs(r.clean).max())
    assert abs(meas - ratio) < 0.1, f"requested {ratio}, measured {meas:.2f}"


def test_event_onset_lands_where_requested(mixer, catalog):
    """The source clip has 0.5 s of leading silence. Without onset alignment the
    transient would land half a second late and every TRS window would be wrong."""
    spec = mixer.sample(2)
    spec.events = [EventSpec(catalog.events[0].path, 24_000, 20.0, "gunshot")]
    r = mixer.render(spec)
    assert r.meta["event_onsets"] == [24_000]
    onset = 24_000
    after = np.abs(r.noise[onset : onset + 400]).max()
    before = np.abs(r.noise[onset - 2000 : onset - 100]).max()
    assert after > 10 * before, "no energy jump at the recorded onset"


def test_render_is_deterministic(mixer):
    a = mixer.render(mixer.sample(7))
    b = mixer.render(mixer.sample(7))
    assert np.array_equal(a.noisy, b.noisy)
    assert np.array_equal(a.clean, b.clean)


def test_specs_roundtrip_through_jsonl(mixer, tmp_path):
    """A frozen eval set is stored as specs, not audio. It must reload exactly
    or day-5 and day-20 numbers are not comparable."""
    specs = [mixer.sample(s) for s in range(5)]
    p = write_specs(specs, tmp_path / "e.jsonl")
    back = read_specs(p)
    assert len(back) == len(specs)
    for a, b in zip(specs, back):
        assert np.array_equal(mixer.render(a).noisy, mixer.render(b).noisy)


def test_output_never_clips(mixer, catalog):
    for seed in range(30):
        spec = mixer.sample(seed)
        spec.events = [EventSpec(catalog.events[0].path, 20_000, 30.0, "g")]
        r = mixer.render(spec)
        assert np.abs(r.noisy).max() <= 1.0 + 1e-5


def test_reference_channel_carries_speech_leakage(catalog):
    """Leakage is modelled on purpose: it is the classical NLMS failure mode,
    and a reference channel without it would make the baseline look far better
    than it is in a real headset."""
    mx = NoiseMixer(catalog, MixConfig(duration=4.0, event_prob=0.0, rir_prob=0.0,
                                       clip_prob=0.0, ref_prob=1.0))
    spec = mx.sample(3)
    assert spec.ref
    r = mx.render(spec)
    assert r.ref is not None and r.ref.shape == r.noisy.shape
    assert not np.allclose(r.ref, r.noisy)


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "label,expected",
    [
        ("gunshot", NoiseClass.IMPULSIVE),
        ("gun_shot", NoiseClass.IMPULSIVE),
        ("artillery_shelling", NoiseClass.IMPULSIVE),
        ("explosion", NoiseClass.IMPULSIVE),
        ("helicopter_rotor", NoiseClass.NONSTATIONARY),
        ("siren", NoiseClass.NONSTATIONARY),
        ("engine_idling", NoiseClass.STATIONARY),
        ("hvac_hum", NoiseClass.STATIONARY),
        ("wind", NoiseClass.STATIONARY),
        ("wind_gust", NoiseClass.NONSTATIONARY),   # ordered matching resolves this
    ],
)
def test_taxonomy(label, expected):
    assert classify(label) is expected
