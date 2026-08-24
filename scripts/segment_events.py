"""Cut long-form audio into short impulsive-event clips.

Raw footage is minutes long and mostly silence, talk, or ambience with a few
seconds of actual gunfire/explosion in it. This finds the sharp transients and
extracts a short window around each one -- the unit the mixer actually wants
(see anc/data/mixer.py, which places EVENTS, not long clips).

Detection heuristic (deliberately simple, not perfect)
--------------------------------------------------------
1. A fast envelope (5 ms boxcar of |x|) finds instantaneous loudness.
2. A slow envelope (1 s median) tracks the local noise floor.
3. A candidate peak is a local maximum where fast >> slow (>= --min-ratio-db)
   AND above an absolute floor, so near-silence cannot trigger on nothing.
4. Peaks within --min-gap-s of an accepted peak are suppressed (keeps the
   loudest in the cluster) -- this is what stops a single gunshot's ground
   reflections (tens of ms later) from being counted as separate events, the
   exact bug this project's own synthetic corpus hit once already.

This WILL false-positive on loud dialogue, music hits, or a slammed door.
Always spot-check a sample of the output by ear before trusting it in
training -- use --dry-run first to see timestamps without writing anything.

Usage
-----
    # extraction only, see what would be cut, tune thresholds
    python scripts/segment_events.py --in raw_gunfire.wav --label gunshot --dry-run

    # write clips
    python scripts/segment_events.py --in raw_gunfire.wav --label gunshot \\
        --out data/raw/manual_impulsive/gunshot

    # a whole folder of source files at once
    python scripts/segment_events.py --in-dir data/raw_footage/explosion --label explosion \\
        --out data/raw/manual_impulsive/explosion

Video files (mp4/mkv/...) are not read directly -- extract audio first:
    ffmpeg -i clip.mp4 -ar 16000 -ac 1 clip.wav
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from anc.data.audio_io import load_audio

TARGET_SR = 16_000


def envelope(x: np.ndarray, sr: int, window_s: float) -> np.ndarray:
    n = max(1, int(window_s * sr))
    return np.convolve(np.abs(x), np.ones(n) / n, mode="same")


def rolling_median(x: np.ndarray, sr: int, window_s: float, stride: int = 400) -> np.ndarray:
    """Slow noise-floor track. Computed at reduced stride and upsampled by
    repetition -- a full-resolution rolling median over an hour of audio is
    needlessly slow for what is just a background-level reference."""
    n = max(1, int(window_s * sr))
    out = np.empty_like(x)
    idx = list(range(0, len(x), stride))
    vals = np.empty(len(idx))
    for i, s in enumerate(idx):
        a, b = max(0, s - n // 2), min(len(x), s + n // 2)
        vals[i] = np.median(x[a:b]) if b > a else 0.0
    for i, s in enumerate(idx):
        e = idx[i + 1] if i + 1 < len(idx) else len(x)
        out[s:e] = vals[i]
    return out


def find_events(
    x: np.ndarray,
    sr: int,
    min_ratio_db: float,
    min_gap_s: float,
    abs_floor: float,
) -> list[tuple[int, float]]:
    """Returns [(sample_index, peak_level_dbfs), ...] sorted by time."""
    fast = envelope(x, sr, 0.005)
    slow = rolling_median(fast, sr, 1.0)
    ratio_db = 20 * np.log10((fast + 1e-9) / (slow + 1e-9))

    cand = np.flatnonzero((ratio_db >= min_ratio_db) & (fast >= abs_floor))
    if cand.size == 0:
        return []

    # cluster adjacent candidate samples, keep the loudest per cluster
    gap = int(min_gap_s * sr)
    clusters: list[list[int]] = [[int(cand[0])]]
    for c in cand[1:]:
        if c - clusters[-1][-1] <= gap:
            clusters[-1].append(int(c))
        else:
            clusters.append([int(c)])

    events = []
    for cl in clusters:
        peak = max(cl, key=lambda i: fast[i])
        events.append((peak, float(20 * np.log10(fast[peak] + 1e-9))))
    return events


def process_file(
    path: Path,
    label: str,
    out_dir: Path | None,
    clip_s: float,
    pre_roll_s: float,
    min_ratio_db: float,
    min_gap_s: float,
    dry_run: bool,
    stem_prefix: str,
    start_idx: int,
    log_rows: list[dict],
) -> int:
    x = load_audio(path, TARGET_SR, mono=True)
    if x.size < TARGET_SR:  # under 1s, nothing to segment
        return start_idx

    abs_floor = max(1e-4, np.abs(x).std() * 0.5)
    events = find_events(x, TARGET_SR, min_ratio_db, min_gap_s, abs_floor)

    print(f"{path.name}: {len(x)/TARGET_SR:.1f}s -> {len(events)} candidate event(s)")
    if not events:
        return start_idx

    idx = start_idx
    for peak, level_db in events:
        t = peak / TARGET_SR
        print(f"    t={t:7.2f}s  peak={level_db:6.1f} dBFS-env" + ("  [dry-run]" if dry_run else ""))
        log_rows.append({
            "source": str(path), "label": label, "time_s": round(t, 3),
            "level_db": round(level_db, 1), "written": not dry_run,
        })
        if dry_run:
            continue

        a = max(0, peak - int(pre_roll_s * TARGET_SR))
        b = min(len(x), a + int(clip_s * TARGET_SR))
        clip = x[a:b]
        if clip.size < int(clip_s * TARGET_SR):
            clip = np.pad(clip, (0, int(clip_s * TARGET_SR) - clip.size))

        out_dir.mkdir(parents=True, exist_ok=True)
        sf.write(out_dir / f"{stem_prefix}_{idx:04d}.wav", clip.astype(np.float32), TARGET_SR)
        idx += 1
    return idx


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="in_file", help="single audio file (wav/flac; NOT video -- extract with ffmpeg first)")
    src.add_argument("--in-dir", help="directory of audio files")
    ap.add_argument("--label", required=True,
                    help="taxonomy keyword this footage contains, e.g. gunshot / explosion / artillery / shelling")
    ap.add_argument("--out", help="output folder (required unless --dry-run)")
    ap.add_argument("--clip-seconds", type=float, default=3.0)
    ap.add_argument("--pre-roll-s", type=float, default=0.3,
                    help="context kept before the detected peak")
    ap.add_argument("--min-ratio-db", type=float, default=15.0,
                    help="how far above the local noise floor a peak must be")
    ap.add_argument("--min-gap-s", type=float, default=0.5,
                    help="minimum spacing between accepted events (also suppresses a single "
                         "shot's ground reflections being counted as separate events)")
    ap.add_argument("--dry-run", action="store_true", help="list detected events, write nothing")
    ap.add_argument("--log", default=None, help="CSV of detected events (default: <out>/_detections.csv)")
    a = ap.parse_args()

    if not a.dry_run and not a.out:
        ap.error("--out is required unless --dry-run")

    files = [Path(a.in_file)] if a.in_file else sorted(
        p for p in Path(a.in_dir).iterdir()
        if p.suffix.lower() in (".wav", ".flac", ".ogg")
    )
    if not files:
        raise SystemExit("no input audio files found (video containers are not readable here -- "
                         "extract with: ffmpeg -i in.mp4 -ar 16000 -ac 1 out.wav)")

    out_dir = Path(a.out) if a.out else None
    log_rows: list[dict] = []
    idx = 0
    for f in files:
        idx = process_file(
            f, a.label, out_dir, a.clip_seconds, a.pre_roll_s,
            a.min_ratio_db, a.min_gap_s, a.dry_run, a.label, idx, log_rows,
        )

    total = len(log_rows)
    print(f"\n{total} event(s) across {len(files)} file(s)" + (" [dry-run, nothing written]" if a.dry_run else f" -> {out_dir}"))

    if log_rows and not a.dry_run:
        log_path = Path(a.log) if a.log else out_dir / "_detections.csv"
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log_rows[0]))
            w.writeheader()
            w.writerows(log_rows)
        print(f"detection log -> {log_path}")

    print("\nSPOT-CHECK before trusting these: listen to a handful of the written clips.")
    print("False positives (loud speech, music hits, doors) sound obviously wrong -- delete them.")


if __name__ == "__main__":
    main()
