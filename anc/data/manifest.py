"""Catalog construction: scan directories, classify, record provenance.

Every clip carries the dataset it came from, because licences here are not
uniform and the difference matters for a DRDO/IDEX submission with any
transition path. ESC-50 and UrbanSound8K are CC BY-NC: fine for evaluation,
a genuine downstream liability in a training set. Recording ``source`` per clip
is what makes it possible to state -- and prove -- that the trained model saw
only permissively-licensed audio.

See docs/DATA.md for the licence table and the acquisition status of each source.
"""

from __future__ import annotations

import json
from pathlib import Path

from .audio_io import probe
from .mixer import Catalog, ClipRef
from .taxonomy import NoiseClass, classify

__all__ = ["scan_directory", "save_catalog", "load_catalog", "AUDIO_EXTS"]

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif"}


def scan_directory(
    root: str | Path,
    source: str,
    role: str = "auto",
    min_duration: float = 0.15,
    max_duration: float | None = None,
    label_from: str = "parent",
    limit: int | None = None,
) -> list[ClipRef]:
    """Recursively catalog audio under ``root``.

    Args:
        root: directory to scan.
        source: dataset name, recorded on every clip for licence provenance.
        role: ``"clean" | "bed" | "events" | "rir" | "auto"``. ``auto`` routes
            each clip by its taxonomy class (impulsive -> events, else bed).
        label_from: ``"parent"`` uses the containing folder name as the label,
            ``"stem"`` uses the filename. Most sound-event corpora are organised
            by class folder, so parent is the sensible default.
    """
    root = Path(root)
    if not root.exists():
        return []

    out: list[ClipRef] = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in AUDIO_EXTS or not p.is_file():
            continue
        try:
            info = probe(str(p))
        except Exception:
            continue
        if info.duration < min_duration:
            continue
        if max_duration and info.duration > max_duration:
            continue

        label = p.parent.name if label_from == "parent" else p.stem
        cls = classify(f"{label}_{p.stem}")
        out.append(
            ClipRef(
                path=str(p),
                duration=round(info.duration, 3),
                label=label,
                noise_class=cls.value,
                source=source,
            )
        )
        if limit and len(out) >= limit:
            break
    return out


def route(clips: list[ClipRef], role: str) -> dict[str, list[ClipRef]]:
    """Split a scanned list into catalog pools."""
    pools: dict[str, list[ClipRef]] = {"clean": [], "bed": [], "events": [], "rirs": []}
    if role in ("clean", "rir"):
        pools["rirs" if role == "rir" else "clean"] = list(clips)
        return pools
    if role == "bed":
        pools["bed"] = list(clips)
        return pools
    if role == "events":
        pools["events"] = list(clips)
        return pools
    for c in clips:  # auto
        pools["events" if c.noise_class == NoiseClass.IMPULSIVE.value else "bed"].append(c)
    return pools


def save_catalog(cat: Catalog, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        k: [c.to_dict() for c in getattr(cat, k)]
        for k in ("clean", "bed", "events", "rirs")
    }
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def load_catalog(path: str | Path) -> Catalog:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Catalog(**{k: [ClipRef(**c) for c in v] for k, v in d.items()})


def licence_report(cat: Catalog, licences: dict[str, str]) -> str:
    """Per-pool breakdown by source, for the write-up's provenance table."""
    lines = []
    for pool in ("clean", "bed", "events", "rirs"):
        clips = getattr(cat, pool)
        counts: dict[str, int] = {}
        for c in clips:
            counts[c.source] = counts.get(c.source, 0) + 1
        lines.append(f"{pool}:")
        for src, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            lines.append(f"   {n:6d}  {src:24s} {licences.get(src, 'UNKNOWN LICENCE')}")
    return "\n".join(lines)
