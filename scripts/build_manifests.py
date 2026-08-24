"""Scan dataset directories into a catalog JSON, with a licence report.

    python scripts/build_manifests.py --synthetic
    python scripts/build_manifests.py --config configs/data.yaml

The licence report is printed every time on purpose. The distinction between
"trained on" and "evaluated on" is a real compliance question for a DRDO/IDEX
submission, and the cheapest way not to get it wrong is to be shown the answer
on every rebuild rather than reconstructing it in week 4.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from anc.data.manifest import licence_report, load_catalog, route, save_catalog, scan_directory
from anc.data.mixer import Catalog

# Licence + acquisition status. Keep in sync with docs/DATA.md.
LICENCES = {
    "synthetic": "n/a (generated locally)",
    "librispeech": "CC BY 4.0            [train OK]",
    "vctk": "CC BY 4.0 / ODC-By   [train OK - verify tarball]",
    "dns5_noise": "mixed CC BY/CC0/BY-SA [train OK]",
    "musan": "CC BY 4.0            [train OK - verify]",
    "demand": "CC BY-SA 3.0         [train OK, share-alike]",
    "openslr_rir": "Apache 2.0           [train OK]",
    "mad": "CC BY 4.0            [train OK - DROP 'communication' class]",
    "zenodo_firearms": "see Zenodo record    [train OK]",
    "cadre_nij": "free for research    [train OK - acknowledge NIJ grant]",
    "fsd50k": "per-clip CC          [FILTER: exclude CC BY-NC clips]",
    "esc50": "CC BY-NC 3.0         [EVAL ONLY]",
    "urbansound8k": "CC BY-NC 3.0         [EVAL ONLY]",
}

SYNTHETIC_SPEC = [
    ("data/synthetic/clean", "synthetic", "clean"),
    ("data/synthetic/noise", "synthetic", "auto"),
    ("data/synthetic/rir", "synthetic", "rir"),
]


def build(entries, verbose=True) -> Catalog:
    cat = Catalog()
    for root, source, role in entries:
        clips = scan_directory(root, source=source, role=role)
        if verbose:
            print(f"  {root:44s} {len(clips):6d} clips  [{source}]")
        for pool, items in route(clips, role).items():
            getattr(cat, pool).extend(items)
    return cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use the generated toy corpus")
    ap.add_argument("--config", help="YAML with a 'sources' list of {path, source, role}")
    ap.add_argument("--out", default="data/manifests/catalog.json")
    a = ap.parse_args()

    if a.synthetic:
        entries = SYNTHETIC_SPEC
        out = a.out.replace("catalog.json", "catalog_synthetic.json")
    elif a.config:
        cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        entries = [(s["path"], s["source"], s.get("role", "auto")) for s in cfg["sources"]]
        out = a.out
    else:
        ap.error("pass --synthetic or --config")

    print("scanning:")
    cat = build(entries)
    print("\n" + cat.summary())

    problems = cat.check()
    if problems:
        print("\nWARNINGS:")
        for p in problems:
            print("  ! " + p)

    print("\nlicence provenance:")
    print(licence_report(cat, LICENCES))

    p = save_catalog(cat, out)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
