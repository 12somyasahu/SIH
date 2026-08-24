"""Train SubBandDF.

    python scripts/train.py --config configs/smoke.yaml
    python scripts/train.py --config configs/base.yaml --max-minutes 480

Overrides on the command line beat the YAML, so an overnight run is a flag
change rather than a config edit that then has to be remembered and reverted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from anc.config import load_config
from anc.data.dataset import FrozenMixtureDataset, MixtureDataset
from anc.data.manifest import load_catalog
from anc.engine.train import Trainer
from anc.models import SubBandDF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", help="checkpoint to resume from")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--out-dir")
    ap.add_argument("--no-transient-loss", action="store_true",
                    help="ablation: disable the onset-weighted term")
    ap.add_argument("--device")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="permit a CPU run (refused by default -- see check_env.py)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.steps:
        cfg.train.steps = a.steps
    if a.max_minutes:
        cfg.train.max_minutes = a.max_minutes
    if a.out_dir:
        cfg.train.out_dir = a.out_dir
    if a.no_transient_loss:
        cfg.train.loss.transient = 0.0
        cfg.train.out_dir += "_notransient"

    print(cfg)
    cat = load_catalog(cfg.data["catalog"])
    print(" ", cat.summary())

    train_ds = MixtureDataset(
        cat, cfg.mix, length=cfg.data.get("train_length", 20_000), want_ref=cfg.want_ref
    )

    val_ds = None
    vp = cfg.data.get("val_specs")
    if vp and Path(vp).exists():
        val_ds = FrozenMixtureDataset(vp, cat, cfg.mix, want_ref=cfg.want_ref)
        print(f"  val: {len(val_ds)} frozen specs from {vp}")
    else:
        print(f"  val: none ({vp} missing -- run scripts/make_evalset.py)")

    model = SubBandDF(cfg.model)
    print(f"  model: {model.num_parameters():,} params, {cfg.model.n_mics} mic(s)")

    trainer = Trainer(model, train_ds, val_ds, cfg.train, device=a.device)
    if a.resume:
        trainer.load(a.resume)
        print(f"  resumed from {a.resume} at step {trainer.step}")

    out = Path(cfg.train.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_resolved.json").write_text(json.dumps(cfg.raw, indent=2), encoding="utf-8")

    print(f"\ndevice: {trainer.device}")
    if trainer.device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  "
              f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")
    else:
        # Loud on purpose. A fresh venv on Windows pulls torch's CPU-only wheel
        # by default, and the only symptom is this one line -- training then runs
        # ~20x slower with nothing else to show for it.
        print("\n" + "!" * 72)
        print("!! RUNNING ON CPU -- training will be roughly 20x slower.")
        if not torch.cuda.is_available():
            print(f"!! torch {torch.__version__} reports no CUDA.")
            if "+cpu" in torch.__version__ or "+" not in torch.__version__:
                print("!! This looks like the CPU-only wheel (PyPI's Windows default).")
                print("!!   pip uninstall -y torch")
                print("!!   pip install --index-url https://download.pytorch.org/whl/cu128 torch")
        print("!! Run scripts/check_env.py for a full diagnosis.")
        print("!" * 72)
        if not a.allow_cpu:
            raise SystemExit(
                "\nRefusing to start a long CPU run by accident. "
                "Pass --allow-cpu if this is deliberate."
            )
    print()

    summary = trainer.train()
    print(f"\ndone: {summary['steps']} steps in {summary['minutes']:.1f} min")
    print(f"checkpoints + ledger in {out}")


if __name__ == "__main__":
    main()
