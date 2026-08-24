"""Noisy/clean mixture synthesis with a separate impulsive-event channel.

Why this is not just the DNS synthesizer
----------------------------------------
The standard DNS pipeline mixes a noise clip against a clean utterance at a
single **utterance-level SNR**. That is the right model for engine hum, rotor
wash or cabin ambience, and it is completely wrong for gunfire.

A gunshot is a *sparse event*: near-silent for 950 ms of every second, then
100+ dB above the speech for about 3 ms. Ask for "0 dB SNR" over a 10 s
utterance containing one shot and the optimiser gets a mixture where either the
shot is inaudibly quiet or the speech is -- never the condition being modelled.
The two quantities are not commensurable, so they get separate controls:

* **bed**    -- continuous noise, mixed at a target SNR against the speech-active
                level (stationary + non-stationary classes).
* **events** -- impulsive transients, placed at a drawn *event rate* with a drawn
                *peak-to-speech-peak ratio* and an explicit onset time.

Recording the onset times is what makes the transient metrics in metrics.py
computable at all; no public benchmark reports them, which is why this is worth
building rather than borrowing.

Spec / render split
-------------------
``sample()`` produces a ``MixSpec``: pure JSON-serialisable metadata, no audio.
``render()`` turns a spec into waveforms. Splitting them means a frozen
evaluation set is a few hundred KB of JSONL rather than gigabytes of WAV, and it
regenerates bit-identically from the seed on any machine -- which matters on a
laptop with limited disk and matters more when results have to be reproducible
across a month of iteration.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from .audio_io import EPS, active_rms, load_audio, rms
from .taxonomy import NoiseClass

__all__ = [
    "ClipRef",
    "Catalog",
    "MixConfig",
    "MixSpec",
    "MixResult",
    "NoiseMixer",
    "EventSpec",
    "BedSpec",
    "write_specs",
    "read_specs",
]


# --------------------------------------------------------------------------- #
# catalog
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ClipRef:
    path: str
    duration: float
    label: str = ""
    noise_class: str = ""
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Catalog:
    """Pools the mixer draws from. Built by scripts/build_manifests.py."""

    clean: list[ClipRef] = field(default_factory=list)
    bed: list[ClipRef] = field(default_factory=list)
    events: list[ClipRef] = field(default_factory=list)
    rirs: list[ClipRef] = field(default_factory=list)

    def summary(self) -> str:
        def h(pool):
            return sum(c.duration for c in pool) / 3600.0
        return (
            f"clean {len(self.clean):6d} clips ({h(self.clean):6.2f} h) | "
            f"bed {len(self.bed):6d} ({h(self.bed):6.2f} h) | "
            f"events {len(self.events):6d} ({h(self.events):6.2f} h) | "
            f"rirs {len(self.rirs):6d}"
        )

    def check(self) -> list[str]:
        problems = []
        if not self.clean:
            problems.append("clean pool is empty -- nothing to enhance")
        if not self.bed:
            problems.append("bed pool is empty -- no stationary/non-stationary noise")
        if not self.events:
            problems.append(
                "event pool is empty -- impulsive training disabled, which is the "
                "entire point of the problem statement"
            )
        return problems


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class MixConfig:
    sample_rate: int = 16_000
    duration: float = 4.0

    # continuous noise bed
    snr_db: tuple[float, float] = (-5.0, 20.0)
    n_bed: tuple[int, int] = (1, 2)          # clips summed into the bed

    # impulsive events -- independent of bed SNR, by design
    event_prob: float = 0.5                  # P(clip contains any events)
    event_rate_hz: tuple[float, float] = (0.3, 2.5)
    peak_ratio_db: tuple[float, float] = (-6.0, 30.0)   # event peak vs speech peak
    max_events: int = 12
    event_guard_s: float = 0.05              # keep events off the very edges

    # room
    rir_prob: float = 0.4
    target: str = "reverberant"              # {"reverberant","anechoic"}

    # reference microphone
    ref_prob: float = 0.0                    # set >0 only for the 2-mic model
    ref_leak_db: tuple[float, float] = (-30.0, -12.0)
    ref_taps: int = 16
    ref_delay: tuple[int, int] = (0, 8)

    # front-end saturation. A muzzle blast at the ear exceeds 140 dB SPL and
    # clips the preamp before the model ever sees it; training on exclusively
    # unclipped transients would model a microphone nobody owns.
    clip_prob: float = 0.15
    clip_percentile: tuple[float, float] = (95.0, 99.9)

    level_db: tuple[float, float] = (-32.0, -14.0)   # output RMS, dBFS


# --------------------------------------------------------------------------- #
# spec
# --------------------------------------------------------------------------- #
@dataclass
class EventSpec:
    path: str
    onset: int              # sample index in the mixture where the transient hits
    peak_ratio_db: float
    label: str = ""


@dataclass
class BedSpec:
    path: str
    offset: float
    label: str = ""
    noise_class: str = ""


@dataclass
class MixSpec:
    seed: int
    n_samples: int
    sample_rate: int
    clean_path: str
    clean_offset: float
    bed: list[BedSpec]
    snr_db: float
    events: list[EventSpec]
    rir_path: str | None
    target: str
    ref: bool
    ref_leak_db: float
    ref_delay: int
    ref_taps: list[float]
    clip_percentile: float | None
    level_db: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @staticmethod
    def from_dict(d: dict) -> "MixSpec":
        d = dict(d)
        d["bed"] = [BedSpec(**b) for b in d["bed"]]
        d["events"] = [EventSpec(**e) for e in d["events"]]
        return MixSpec(**d)

    @property
    def dominant_class(self) -> str:
        """Primary axis for stratified evaluation."""
        if self.events:
            return NoiseClass.IMPULSIVE.value
        if any(b.noise_class == NoiseClass.NONSTATIONARY.value for b in self.bed):
            return NoiseClass.NONSTATIONARY.value
        return NoiseClass.STATIONARY.value


@dataclass
class MixResult:
    noisy: np.ndarray
    clean: np.ndarray
    noise: np.ndarray
    ref: np.ndarray | None
    meta: dict


# --------------------------------------------------------------------------- #
# mixer
# --------------------------------------------------------------------------- #
class NoiseMixer:
    def __init__(self, catalog: Catalog, cfg: MixConfig | None = None):
        self.cat = catalog
        self.cfg = cfg or MixConfig()

    # -- sampling ---------------------------------------------------------- #
    def sample(self, seed: int) -> MixSpec:
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        n = int(round(cfg.duration * cfg.sample_rate))

        clean = self.cat.clean[rng.integers(len(self.cat.clean))]
        max_off = max(0.0, clean.duration - cfg.duration)
        clean_off = float(rng.uniform(0.0, max_off))

        n_bed = int(rng.integers(cfg.n_bed[0], cfg.n_bed[1] + 1)) if self.cat.bed else 0
        bed = []
        for _ in range(n_bed):
            c = self.cat.bed[rng.integers(len(self.cat.bed))]
            off = float(rng.uniform(0.0, max(0.0, c.duration - cfg.duration)))
            bed.append(BedSpec(c.path, off, c.label, c.noise_class))

        events: list[EventSpec] = []
        if self.cat.events and rng.random() < cfg.event_prob:
            rate = float(rng.uniform(*cfg.event_rate_hz))
            k = min(int(rng.poisson(rate * cfg.duration)), cfg.max_events)
            guard = int(cfg.event_guard_s * cfg.sample_rate)
            for _ in range(max(k, 1)):  # if we rolled into events, place >=1
                c = self.cat.events[rng.integers(len(self.cat.events))]
                onset = int(rng.integers(guard, max(guard + 1, n - guard)))
                events.append(
                    EventSpec(c.path, onset, float(rng.uniform(*cfg.peak_ratio_db)), c.label)
                )
            events.sort(key=lambda e: e.onset)

        rir = None
        if self.cat.rirs and rng.random() < cfg.rir_prob:
            rir = self.cat.rirs[rng.integers(len(self.cat.rirs))].path

        use_ref = rng.random() < cfg.ref_prob
        taps = self._random_transfer(rng, cfg.ref_taps) if use_ref else []

        return MixSpec(
            seed=int(seed),
            n_samples=n,
            sample_rate=cfg.sample_rate,
            clean_path=clean.path,
            clean_offset=clean_off,
            bed=bed,
            snr_db=float(rng.uniform(*cfg.snr_db)),
            events=events,
            rir_path=rir,
            target=cfg.target,
            ref=use_ref,
            ref_leak_db=float(rng.uniform(*cfg.ref_leak_db)) if use_ref else 0.0,
            ref_delay=int(rng.integers(*cfg.ref_delay)) if use_ref else 0,
            ref_taps=taps,
            clip_percentile=(
                float(rng.uniform(*cfg.clip_percentile)) if rng.random() < cfg.clip_prob else None
            ),
            level_db=float(rng.uniform(*cfg.level_db)),
        )

    @staticmethod
    def _random_transfer(rng: np.random.Generator, n_taps: int) -> list[float]:
        """Short random FIR standing in for the primary->reference acoustic path.

        Deliberately not a pure delay+gain. A pure delay would let classical NLMS
        cancel the noise almost perfectly and make the baseline look far stronger
        than it is in a real headset, which would flatter our own result by
        comparison. An honest baseline needs a non-trivial transfer function.
        """
        decay = np.exp(-np.arange(n_taps) / max(1.0, n_taps / 3.0))
        h = rng.standard_normal(n_taps) * decay
        h[0] = abs(h[0]) + 0.5
        h = h / (np.abs(h).sum() + EPS)
        return [float(v) for v in h]

    # -- rendering --------------------------------------------------------- #
    def render(self, spec: MixSpec) -> MixResult:
        cfg = self.cfg
        sr, n = spec.sample_rate, spec.n_samples
        rng = np.random.default_rng(spec.seed ^ 0x5EED)

        clean = load_audio(spec.clean_path, sr, spec.clean_offset, n / sr)
        clean = _fit(clean, n)

        # -- room ---------------------------------------------------------- #
        if spec.rir_path:
            h = load_audio(spec.rir_path, sr)
            h = h[: int(0.5 * sr)]
            if np.abs(h).max() > EPS:
                h = h / np.abs(h).max()
                wet = fftconvolve(clean, h)[:n].astype(np.float32)
                # align: RIR direct path is at its peak, not at index 0
                d = int(np.argmax(np.abs(h)))
                wet = np.concatenate([wet[d:], np.zeros(d, dtype=np.float32)])[:n]
                speech = wet
            else:
                speech = clean
        else:
            speech = clean
        target = speech if spec.target == "reverberant" else clean

        speech_level = active_rms(speech, sr)
        speech_peak = float(np.abs(speech).max()) + EPS

        # -- continuous bed at utterance SNR ------------------------------- #
        bed = np.zeros(n, dtype=np.float32)
        for b in spec.bed:
            bed += _fit(load_audio(b.path, sr, b.offset, n / sr), n)
        if spec.bed:
            g = speech_level / (rms(bed) + EPS) * (10.0 ** (-spec.snr_db / 20.0))
            bed *= g

        # -- impulsive events at peak-to-speech-peak ratio ----------------- #
        events = np.zeros(n, dtype=np.float32)
        onsets: list[int] = []
        for e in spec.events:
            clip = load_audio(e.path, sr, 0.0, min(2.0, cfg.duration))
            if clip.size == 0 or np.abs(clip).max() <= EPS:
                continue
            # Align the clip's own transient onset to the requested time --
            # gunshot recordings routinely carry a second of leading silence, and
            # without this the labelled onset would not be where the bang is,
            # which would silently invalidate every transient metric.
            k = _onset_index(clip)
            clip = clip[k:]
            if clip.size == 0:
                continue
            clip = clip / (np.abs(clip).max() + EPS)
            clip *= speech_peak * (10.0 ** (e.peak_ratio_db / 20.0))
            lo = e.onset
            hi = min(n, lo + clip.size)
            if hi > lo:
                events[lo:hi] += clip[: hi - lo]
                onsets.append(lo)

        noise = bed + events
        noisy = speech + noise

        # -- reference microphone ------------------------------------------ #
        ref = None
        if spec.ref:
            h = np.asarray(spec.ref_taps, dtype=np.float32)
            ref_noise = fftconvolve(noise, h)[:n].astype(np.float32)
            if spec.ref_delay:
                ref_noise = np.concatenate(
                    [np.zeros(spec.ref_delay, dtype=np.float32), ref_noise]
                )[:n]
            leak = speech * (10.0 ** (spec.ref_leak_db / 20.0))
            ref = (ref_noise + leak).astype(np.float32)

        # -- front-end saturation ------------------------------------------ #
        clipped = False
        if spec.clip_percentile is not None:
            thr = float(np.percentile(np.abs(noisy), spec.clip_percentile))
            if thr > EPS:
                noisy = np.clip(noisy, -thr, thr).astype(np.float32)
                if ref is not None:
                    ref = np.clip(ref, -thr, thr).astype(np.float32)
                clipped = True

        # -- level, with a shared scale so the SNR label stays true --------- #
        scale = (10.0 ** (spec.level_db / 20.0)) / (rms(noisy) + EPS)
        peak = float(np.abs(noisy).max()) * scale
        if peak > 0.99:
            scale *= 0.99 / peak
        noisy = (noisy * scale).astype(np.float32)
        target_out = (target * scale).astype(np.float32)
        noise_out = (noise * scale).astype(np.float32)
        if ref is not None:
            ref = (ref * scale).astype(np.float32)

        meta = {
            "seed": spec.seed,
            "snr_db": spec.snr_db,
            "n_events": len(onsets),
            "event_onsets": onsets,
            "event_peak_ratios": [e.peak_ratio_db for e in spec.events][: len(onsets)],
            "event_labels": [e.label for e in spec.events][: len(onsets)],
            "bed_labels": [b.label for b in spec.bed],
            "bed_classes": [b.noise_class for b in spec.bed],
            "dominant_class": spec.dominant_class,
            "reverberant": spec.rir_path is not None,
            "clipped": clipped,
            "has_ref": ref is not None,
        }
        return MixResult(noisy, target_out, noise_out, ref, meta)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if x.shape[-1] == n:
        return x
    if x.shape[-1] > n:
        return x[..., :n]
    if x.shape[-1] == 0:
        return np.zeros(n, dtype=np.float32)
    reps = int(np.ceil(n / x.shape[-1]))
    return np.concatenate([x] * reps)[:n].astype(np.float32)


def _onset_index(x: np.ndarray, rel: float = 0.2) -> int:
    """First sample reaching ``rel`` of the clip peak -- the transient's attack."""
    thr = np.abs(x).max() * rel
    idx = np.flatnonzero(np.abs(x) >= thr)
    return int(idx[0]) if idx.size else 0


def write_specs(specs: list[MixSpec], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in specs:
            f.write(s.to_json() + "\n")
    return path


def read_specs(path: str | Path) -> list[MixSpec]:
    with open(path, encoding="utf-8") as f:
        return [MixSpec.from_dict(json.loads(line)) for line in f if line.strip()]
