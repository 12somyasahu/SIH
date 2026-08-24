"""Stratified evaluation: model vs classical baselines on a frozen set.

Reports every metric **split by noise class**. A single averaged PESQ cannot
show the thing this project exists to demonstrate -- that classical methods hold
up on stationary noise and fall over on impulsive noise. Averaging the two
together actively hides the result.

The classical baselines are evaluated on exactly the same clips, so the
comparison is like-for-like rather than quoted from a paper.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..classical import nlms_cancel, spectral_subtraction, wiener_filter
from ..data.dataset import FrozenMixtureDataset
from ..metrics import evaluate_pair, metrics_available

__all__ = ["evaluate_model", "evaluate_baselines", "format_table", "SYSTEMS"]

SYSTEMS = ("noisy", "spectral_subtraction", "wiener", "nlms", "model")


@torch.no_grad()
def evaluate_model(model, ds: FrozenMixtureDataset, device=None, limit: int | None = None) -> list[dict]:
    device = device or next(model.parameters()).device
    model = model.eval()
    rows = []
    n = len(ds) if limit is None else min(limit, len(ds))
    want_ref = model.cfg.n_mics == 2
    for i in range(n):
        it = ds[i]
        noisy = it["noisy"].unsqueeze(0).to(device)
        ref = it.get("ref")
        ref_t = ref.unsqueeze(0).to(device) if (want_ref and ref is not None) else None
        est = model.enhance_waveform(noisy, ref_t).squeeze(0).cpu().numpy()
        rows.append(_row("model", it, est))
    return rows


def evaluate_baselines(
    ds: FrozenMixtureDataset, sr: int = 16_000, limit: int | None = None,
    systems: tuple[str, ...] = ("noisy", "spectral_subtraction", "wiener"),
) -> list[dict]:
    rows = []
    n = len(ds) if limit is None else min(limit, len(ds))
    for i in range(n):
        it = ds[i]
        noisy = it["noisy"].numpy()
        for sysname in systems:
            if sysname == "noisy":
                est = noisy
            elif sysname == "spectral_subtraction":
                est = spectral_subtraction(noisy, sr)
            elif sysname == "wiener":
                est = wiener_filter(noisy, sr)
            elif sysname == "nlms":
                ref = it.get("ref")
                if ref is None:
                    continue
                est = nlms_cancel(noisy, ref.numpy())
            else:
                continue
            rows.append(_row(sysname, it, est))
    return rows


def _row(system: str, item: dict, est: np.ndarray) -> dict:
    meta = item["meta"]
    m = evaluate_pair(
        item["clean"].numpy(),
        item["noisy"].numpy(),
        np.asarray(est, dtype=np.float32),
        16_000,
        onsets=meta.get("event_onsets") or None,
    )
    m["system"] = system
    m["noise_class"] = meta.get("dominant_class", "unknown")
    m["snr_db"] = meta.get("snr_db", float("nan"))
    m["n_events"] = meta.get("n_events", 0)
    return m


# --------------------------------------------------------------------------- #
def aggregate(rows: list[dict]) -> dict[tuple[str, str], dict[str, float]]:
    """Mean of each metric, grouped by (system, noise_class). NaNs are skipped
    so that clips without events do not drag the transient means to zero."""
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["system"], r["noise_class"])].append(r)
        buckets[(r["system"], "ALL")].append(r)

    out: dict[tuple[str, str], dict[str, float]] = {}
    for key, rs in buckets.items():
        agg: dict[str, float] = {"n": float(len(rs))}
        keys = {k for r in rs for k, v in r.items() if isinstance(v, (int, float))}
        for k in keys:
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and not np.isnan(r[k])]
            agg[k] = float(np.mean(vals)) if vals else float("nan")
        out[key] = agg
    return out


def format_table(rows: list[dict], targets: dict[str, float] | None = None) -> str:
    """Human-readable report. ``targets`` marks pass/fail against the acceptance
    criteria (SNR > 15 dB, STOI > 0.85, PESQ > 2.5)."""
    agg = aggregate(rows)
    avail = metrics_available()
    classes = ["stationary", "nonstationary", "impulsive", "ALL"]
    systems = [s for s in SYSTEMS if any(k[0] == s for k in agg)]

    lines = []
    if not avail["pesq"]:
        lines.append("NOTE: PESQ unavailable (pesq not installed) -- columns show n/a.")
        lines.append("      PESQ > 2.5 is a stated acceptance target; see docs/DATA.md.\n")

    hdr = f"{'system':22s} {'class':14s} {'n':>4s} {'SI-SDR':>8s} {'dSI-SDR':>8s} {'STOI':>6s} {'PESQ':>6s} {'TRS':>7s} {'GATE':>7s}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for s in systems:
        for c in classes:
            a = agg.get((s, c))
            if not a:
                continue
            def f(k, w=8, p=2):
                v = a.get(k, float("nan"))
                return f"{'n/a':>{w}}" if v != v else f"{v:>{w}.{p}f}"
            lines.append(
                f"{s:22s} {c:14s} {int(a['n']):>4d} {f('si_sdr')} {f('si_sdr_delta')} "
                f"{f('stoi',6,3)} {f('pesq',6,2)} {f('trs_db',7)} {f('gate_db',7)}"
            )
        lines.append("")

    if targets:
        a = agg.get(("model", "ALL"), {})
        lines.append("acceptance criteria (model, all classes):")
        for k, label, thr in (
            ("si_sdr", "SI-SDR  > 15 dB", targets.get("si_sdr", 15.0)),
            ("stoi", "STOI    > 0.85", targets.get("stoi", 0.85)),
            ("pesq", "PESQ    > 2.50", targets.get("pesq", 2.5)),
        ):
            v = a.get(k, float("nan"))
            mark = "n/a " if v != v else ("PASS" if v > thr else "FAIL")
            got = "  n/a" if v != v else f"{v:5.2f}"
            lines.append(f"  [{mark}] {label:18s} got {got}")

    lines.append("")
    lines.append("TRS  = transient recovery, dB of seg-SNR gained in the 200 ms after each event (higher better)")
    lines.append("GATE = output/clean energy in that window, dB. ~0 good; very negative = speech gated out.")
    return "\n".join(lines)
