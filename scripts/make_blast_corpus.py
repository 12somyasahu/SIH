"""Bake a synthetic muzzle-blast / explosion corpus for training augmentation.

    python scripts/make_blast_corpus.py --out data/synth_blast --n 3000

Enters the normal pipeline as an ordinary `events` source with
``source: synthetic_blast``, so it shows up in the licence report as
locally generated and is trivially excluded from any ablation.

**Train only.** Do not put these in an evaluation set -- scoring a model on the
output of your own generator measures the generator. Frozen eval sets must be
built from real recordings.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from anc.data.blast import WEAPON_CLASSES, sample_params, synthesize_blast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth_blast")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--sr", type=int, default=16_000)
    ap.add_argument("--duration", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", nargs="*", default=None,
                    help=f"subset of {list(WEAPON_CLASSES)}")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    classes = a.classes or list(WEAPON_CLASSES)
    counts: Counter = Counter()

    for i in range(a.n):
        weapon = str(rng.choice(classes))
        params, weapon = sample_params(rng, weapon)
        x = synthesize_blast(params, a.sr, a.duration, rng=rng)

        # Folder name feeds the taxonomy, which routes on keywords. "gunshot"
        # and "explosion" are both impulsive keywords, so these land in the
        # events pool automatically.
        label = "gunshot_synth" if weapon != "explosion" else "explosion_synth"
        d = out / label
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"{weapon}_{i:05d}.wav", x, a.sr)
        counts[weapon] += 1

    total_h = a.n * a.duration / 3600.0
    print(f"wrote {a.n} clips ({total_h:.2f} h) -> {out.resolve()}")
    for k, v in sorted(counts.items()):
        print(f"  {k:12s} {v:6d}")
    print("\nadd to configs/data.yaml:")
    print(f"  - {{path: {a.out}, source: synthetic_blast, role: events}}")
    print("\nTRAIN ONLY -- keep these out of eval_dev.jsonl and eval_test.jsonl.")


if __name__ == "__main__":
    main()
