"""Render side-by-side comparison clips: audio you can listen to, spectrograms
you can point at.

Numbers in a table do not persuade anyone that a gunshot was handled well. This
writes, for the same clip, the clean reference, the noisy input, each classical
baseline and the model -- as WAVs, plus a stacked spectrogram figure with every
impulsive event onset marked.

This is both the main manual-testing loop (metrics cannot hear artefacts, musical
noise, or a hole punched through a word) and the week-4 demo artefact.

    python scripts/render_demo.py --config configs/base.yaml --ckpt artifacts/runs/base/last.pt
    python scripts/render_demo.py --config configs/smoke.yaml --ckpt artifacts/runs/smoke/last.pt --specs data/manifests/eval_smoke.jsonl --n 2

By default it picks **impulsive** clips, because that is where the interesting
differences live. Use --class to look at the others.
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    import matplotlib
except ImportError:  # optional dep -- a bare traceback here is unhelpful
    raise SystemExit(
        "matplotlib is required for the spectrogram figures.  Install it with:  pip install matplotlib     (it is in the 'demo' extra: pip install -e \".[demo]\")"
    )

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import stft  # noqa: E402

from anc.classical import spectral_subtraction, wiener_filter  # noqa: E402
from anc.config import load_config  # noqa: E402
from anc.data.dataset import FrozenMixtureDataset  # noqa: E402
from anc.data.manifest import load_catalog  # noqa: E402
from anc.metrics import evaluate_pair  # noqa: E402


def spec_db(x: np.ndarray, sr: int, n_fft: int = 512):
    f, t, Z = stft(x, sr, nperseg=n_fft, noverlap=n_fft * 3 // 4)
    return f, t, 20 * np.log10(np.abs(Z) + 1e-8)


def figure(clip: dict, sr: int, onsets: list[int], path: Path, title: str):
    names = list(clip)
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.0 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]

    # shared colour scale so panels are actually comparable
    ref = np.concatenate([clip[n] for n in names])
    _, _, S = spec_db(ref, sr)
    vmax = float(np.percentile(S, 99.5))
    vmin = vmax - 70

    for ax, name in zip(axes, names):
        f, t, S = spec_db(clip[name], sr)
        ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax,
                  extent=[t[0], t[-1], f[0] / 1000, f[-1] / 1000])
        ax.set_ylabel(f"{name}\nkHz", fontsize=8)
        ax.tick_params(labelsize=7)
        for on in onsets:
            ax.axvline(on / sr, color="#37d6c4", lw=0.9, alpha=0.85, ls="--")

    axes[-1].set_xlabel("seconds", fontsize=8)
    axes[0].set_title(f"{title}   (dashed = impulsive event onset)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--specs", help="override data.val_specs")
    ap.add_argument("--n", type=int, default=3, help="clips to render")
    ap.add_argument("--out", default="artifacts/demo")
    ap.add_argument("--class", dest="cls", default="impulsive",
                    choices=["impulsive", "nonstationary", "stationary", "any"])
    ap.add_argument("--no-baselines", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    specs = a.specs or cfg.data["val_specs"]
    if not Path(specs).exists():
        raise SystemExit(f"eval specs not found: {specs}\nrun scripts/make_evalset.py first")

    ds = FrozenMixtureDataset(specs, load_catalog(cfg.data["catalog"]), cfg.mix,
                              want_ref=cfg.want_ref)
    sr = cfg.mix.sample_rate
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = None
    if a.ckpt:
        from anc.stream.runtime import load_checkpoint
        import torch

        model = load_checkpoint(a.ckpt)
        print(f"model: {model.num_parameters():,} params")

    picked, i = [], 0
    while len(picked) < a.n and i < len(ds):
        it = ds[i]
        if a.cls == "any" or it["meta"]["dominant_class"] == a.cls:
            picked.append((i, it))
        i += 1
    if not picked:
        raise SystemExit(f"no '{a.cls}' clips in {specs}")
    print(f"rendering {len(picked)} '{a.cls}' clip(s) -> {out}\n")

    rows = []
    for n, (idx, it) in enumerate(picked):
        clean = it["clean"].numpy()
        noisy = it["noisy"].numpy()
        onsets = it["meta"].get("event_onsets") or []

        clip = {"clean": clean, "noisy": noisy}
        if not a.no_baselines:
            clip["spectral_sub"] = spectral_subtraction(noisy, sr)
            clip["wiener"] = wiener_filter(noisy, sr)
        if model is not None:
            import torch

            ref = it.get("ref")
            r = ref.unsqueeze(0) if (cfg.want_ref and ref is not None) else None
            clip["model"] = model.enhance_waveform(torch.from_numpy(noisy).unsqueeze(0), r)[0].numpy()

        stem = f"clip{n:02d}"
        for name, y in clip.items():
            sf.write(out / f"{stem}_{name}.wav", np.clip(y, -1, 1).astype(np.float32), sr)

        title = (f"{stem}  |  {it['meta']['dominant_class']}  |  "
                 f"SNR {it['meta']['snr_db']:+.1f} dB  |  {len(onsets)} event(s)")
        figure(clip, sr, onsets, out / f"{stem}.png", title)

        print(f"{stem}: {it['meta']['dominant_class']:14s} SNR {it['meta']['snr_db']:+6.1f} dB  "
              f"{len(onsets)} event(s)")
        for name, y in clip.items():
            if name == "clean":
                continue
            m = evaluate_pair(clean, noisy, y, sr, onsets or None)
            rows.append({"clip": stem, "system": name, **m})
            trs = m.get("trs_db", float("nan"))
            gate = m.get("gate_db", float("nan"))
            print(f"    {name:14s} SI-SDR {m['si_sdr']:+6.2f}  STOI {m['stoi']:.3f}"
                  + (f"  TRS {trs:+5.2f}  GATE {gate:+6.2f}" if trs == trs else ""))
        print()

    if rows:
        import pandas as pd

        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    print(f"wrote {len(picked)} figure(s) + WAVs to {out}")
    print("\nListen in this order -- noisy, then a baseline, then the model:")
    print(f"  {out / 'clip00_noisy.wav'}")
    print(f"  {out / 'clip00_wiener.wav'}")
    print(f"  {out / 'clip00_model.wav'}")
    print("\nWhat to listen for around each marked onset:")
    print("  - is the burst attenuated, or does it punch through?")
    print("  - does the SPEECH survive the 200 ms after it, or is there a hole?")
    print("  - musical noise / warbling in the gaps (classic spectral-subtraction artefact)")


if __name__ == "__main__":
    main()
