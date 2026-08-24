"""Evaluate a checkpoint (and the classical baselines) on a frozen eval set.

    python scripts/evaluate.py --config configs/base.yaml \
        --ckpt artifacts/runs/base/last.pt --csv artifacts/eval_base.csv

Omit --ckpt to score only the baselines, which is exactly what you want on day
one: it establishes the bar before there is any model to compare against.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from anc.config import load_config
from anc.data.dataset import FrozenMixtureDataset
from anc.data.manifest import load_catalog
from anc.engine.evaluate import evaluate_baselines, evaluate_model, format_table
from anc.models import SubBandDF, SubBandDFConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", help="checkpoint; omit to evaluate baselines only")
    ap.add_argument("--specs", help="override data.val_specs")
    ap.add_argument("--limit", type=int, help="first N clips only (quick check)")
    ap.add_argument("--csv", help="write per-clip rows here")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--device")
    a = ap.parse_args()

    cfg = load_config(a.config)
    specs = a.specs or cfg.data["val_specs"]
    if not Path(specs).exists():
        raise SystemExit(f"eval specs not found: {specs}\nrun scripts/make_evalset.py first")

    cat = load_catalog(cfg.data["catalog"])
    ds = FrozenMixtureDataset(specs, cat, cfg.mix, want_ref=cfg.want_ref)
    print(f"eval set: {len(ds)} clips from {specs}")

    rows = []
    if not a.no_baselines:
        systems = ("noisy", "spectral_subtraction", "wiener")
        if cfg.want_ref:
            systems += ("nlms",)
        print(f"scoring baselines: {', '.join(systems)} ...")
        rows += evaluate_baselines(ds, cfg.mix.sample_rate, a.limit, systems)

    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        model = SubBandDF(SubBandDFConfig(**ck["model_cfg"]))
        model.load_state_dict(ck["model"])
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(dev)
        print(f"scoring model ({model.num_parameters():,} params, step {ck.get('step','?')}) on {dev} ...")
        rows += evaluate_model(model, ds, dev, a.limit)

    print()
    print(format_table(rows, targets={"si_sdr": 15.0, "stoi": 0.85, "pesq": 2.5}))

    if a.csv:
        p = Path(a.csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(p, index=False)
        print(f"\nper-clip rows -> {p}")


if __name__ == "__main__":
    main()
