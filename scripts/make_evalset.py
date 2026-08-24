"""Freeze an evaluation set as JSONL mixture specs.

The set is stratified by noise class and SNR band so that the impulsive cases --
the entire point of the problem statement -- are guaranteed present in known
quantity, rather than left to a random draw that might hand you 3 gunshot clips
out of 500.

Storing specs rather than WAVs keeps a 500-clip eval set at a few hundred KB and
makes it regenerate bit-identically from the seed on any machine. Freeze it
once, early, and never change it: day-5 and day-20 numbers are only comparable
if the ruler stays the same.

    python scripts/make_evalset.py --catalog data/manifests/catalog.json \
        --out data/manifests/eval_dev.jsonl --n 500
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from anc.data.manifest import load_catalog
from anc.data.mixer import MixConfig, NoiseMixer, write_specs

# (name, snr range, event probability) -- the strata.
STRATA = [
    ("stationary_low",     (-5.0, 5.0),   0.0),
    ("stationary_high",    (5.0, 20.0),   0.0),
    ("nonstationary_low",  (-5.0, 5.0),   0.0),
    ("nonstationary_high", (5.0, 20.0),   0.0),
    ("impulsive_low",      (-5.0, 5.0),   1.0),
    ("impulsive_high",     (5.0, 20.0),   1.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500, help="total clips")
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=20260920)
    ap.add_argument("--ref-prob", type=float, default=0.0)
    a = ap.parse_args()

    cat = load_catalog(a.catalog)
    problems = cat.check()
    if problems:
        print("WARNING:", "; ".join(problems))

    per = max(1, a.n // len(STRATA))
    specs = []
    seed = a.seed

    for name, snr, ev_prob in STRATA:
        cfg = MixConfig(
            duration=a.duration,
            snr_db=snr,
            event_prob=ev_prob,
            rir_prob=0.3,
            clip_prob=0.1,
            ref_prob=a.ref_prob,
        )
        mixer = NoiseMixer(cat, cfg)
        made = 0
        while made < per:
            s = mixer.sample(seed)
            seed += 1
            # enforce the stratum: bed-only strata must actually be bed-only,
            # and the two non-impulsive strata are separated by bed class
            if ev_prob == 0.0 and s.events:
                continue
            if name.startswith("stationary") and any(
                b.noise_class != "stationary" for b in s.bed
            ):
                continue
            if name.startswith("nonstationary") and not any(
                b.noise_class == "nonstationary" for b in s.bed
            ):
                continue
            specs.append(s)
            made += 1

    p = write_specs(specs, a.out)
    counts = Counter(s.dominant_class for s in specs)
    n_ev = sum(len(s.events) for s in specs)
    print(f"wrote {len(specs)} specs -> {p}  ({Path(p).stat().st_size/1024:.1f} KB)")
    print("  by dominant class:", dict(counts))
    print(f"  total impulsive events: {n_ev}")
    print(f"  seed base: {a.seed}   (record this -- the eval set is defined by it)")


if __name__ == "__main__":
    main()
