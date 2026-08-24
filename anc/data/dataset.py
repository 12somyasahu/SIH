"""Torch datasets over the mixer.

Two modes, deliberately different:

* ``MixtureDataset`` (train) synthesises a fresh mixture every ``__getitem__``
  from a seed derived from (epoch, index). The training set is effectively
  unbounded and never repeats, which matters when the impulsive source pool is
  only a few thousand clips.
* ``FrozenMixtureDataset`` (eval) replays a fixed JSONL of ``MixSpec``s. Same
  clips, same SNRs, same event onsets, every single time -- otherwise day-5 and
  day-20 numbers are not comparable and the whole month of iteration is
  unmeasurable.

Windows note: DataLoader workers are *spawned*, not forked, so everything here
must be picklable and module-level imports get paid per worker. That is why
audio_io avoids librosa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .mixer import Catalog, MixConfig, MixSpec, NoiseMixer, read_specs

__all__ = ["MixtureDataset", "FrozenMixtureDataset", "collate"]


class MixtureDataset(Dataset):
    """On-the-fly synthesis. Length is nominal -- it just sets the epoch size."""

    def __init__(
        self,
        catalog: Catalog,
        cfg: MixConfig | None = None,
        length: int = 20_000,
        base_seed: int = 0,
        want_ref: bool = False,
    ):
        problems = catalog.check()
        if problems:
            raise ValueError("catalog unusable:\n  - " + "\n  - ".join(problems))
        self.mixer = NoiseMixer(catalog, cfg)
        self.length = length
        self.base_seed = base_seed
        self.want_ref = want_ref
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Call from the training loop so epochs draw different mixtures."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        seed = (self.base_seed * 1_000_003 + self.epoch * 1_000_033 + idx) & 0x7FFF_FFFF
        return _render(self.mixer, self.mixer.sample(seed), self.want_ref)


class FrozenMixtureDataset(Dataset):
    """Replays a frozen eval set from JSONL. Deterministic across machines."""

    def __init__(self, spec_path: str | Path, catalog: Catalog | None = None,
                 cfg: MixConfig | None = None, want_ref: bool = False):
        self.specs: list[MixSpec] = read_specs(spec_path)
        self.mixer = NoiseMixer(catalog or Catalog(), cfg)
        self.want_ref = want_ref

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> dict:
        return _render(self.mixer, self.specs[idx], self.want_ref)


def _render(mixer: NoiseMixer, spec: MixSpec, want_ref: bool) -> dict:
    r = mixer.render(spec)
    item = {
        "noisy": torch.from_numpy(r.noisy),
        "clean": torch.from_numpy(r.clean),
        "noise": torch.from_numpy(r.noise),
        "meta": r.meta,
    }
    if want_ref:
        ref = r.ref if r.ref is not None else r.noisy
        item["ref"] = torch.from_numpy(np.ascontiguousarray(ref))
    return item


def collate(batch: list[dict]) -> dict:
    """Stacks tensors, keeps ``meta`` as a plain list (ragged event onsets)."""
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k != "meta"}
    out["meta"] = [b["meta"] for b in batch]
    return out
