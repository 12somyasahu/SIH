"""YAML -> dataclass config loading.

Kept deliberately small. Unknown keys raise rather than being silently ignored,
because a typo'd hyperparameter that quietly does nothing is expensive to find
when each training run is an overnight job.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .data.mixer import MixConfig
from .engine.train import TrainConfig
from .losses import LossWeights
from .models import SubBandDFConfig

__all__ = ["load_config", "build_from", "ExperimentConfig"]

T = TypeVar("T")


def build_from(cls: type[T], data: dict[str, Any] | None) -> T:
    """Instantiate a dataclass from a dict, recursing into nested dataclasses."""
    if data is None:
        return cls()
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")

    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(
            f"{cls.__name__}: unknown config key(s) {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )

    kw: dict[str, Any] = {}
    for k, v in data.items():
        ftype = known[k].type
        if is_dataclass(ftype) and isinstance(v, dict):
            kw[k] = build_from(ftype, v)
        elif isinstance(v, list) and k in ("snr_db", "n_bed", "event_rate_hz",
                                           "peak_ratio_db", "ref_leak_db",
                                           "ref_delay", "clip_percentile",
                                           "level_db", "encoder_strides"):
            kw[k] = tuple(v)
        else:
            kw[k] = v
    return cls(**kw)


class ExperimentConfig:
    """Bundle of the four config objects plus data paths."""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        self.model = build_from(SubBandDFConfig, raw.get("model"))
        self.mix = build_from(MixConfig, raw.get("mix"))
        train_raw = dict(raw.get("train") or {})
        loss_raw = train_raw.pop("loss", None)
        self.train = build_from(TrainConfig, train_raw)
        self.train.loss = build_from(LossWeights, loss_raw)
        self.data = raw.get("data") or {}
        self._reconcile()

    def _reconcile(self) -> None:
        """Fail loudly on cross-section mismatches rather than training a model
        whose STFT disagrees with the data it is fed."""
        if self.mix.sample_rate != self.model.sample_rate:
            raise ValueError(
                f"sample_rate mismatch: mix={self.mix.sample_rate} "
                f"model={self.model.sample_rate}"
            )
        if self.model.n_mics == 2 and self.mix.ref_prob <= 0:
            raise ValueError(
                "model.n_mics=2 but mix.ref_prob=0 -- the reference channel would "
                "always be a copy of the primary, so the model cannot learn to use it"
            )

    @property
    def want_ref(self) -> bool:
        return self.model.n_mics == 2

    def __repr__(self) -> str:
        return (
            f"ExperimentConfig(model={self.model.conv_ch}ch/{self.model.n_mics}mic, "
            f"steps={self.train.steps}, out={self.train.out_dir})"
        )


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ExperimentConfig(raw)
