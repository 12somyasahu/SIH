"""Evaluation metrics, including transient-specific ones that do not exist yet.

Standard metrics (PESQ / STOI / SI-SDR) answer "is the speech clean?" averaged
over an utterance. None of them answer the question this problem is actually
about: *what happened to the talker during and immediately after a gunshot?*
An utterance-averaged PESQ is essentially blind to a 200 ms hole.

So two additional measures are defined here, computed over the window following
each injected transient (the mixer records the onsets, which is why it had to):

* **TRS** (Transient Recovery Score, dB) -- segmental-SNR improvement in the
  post-event window. How much of the talker was recovered where it counts.
* **GATE** (dB) -- output-to-clean energy ratio in that same window. This is the
  over-suppression detector. ~0 dB means the speech survived the event; strongly
  negative means the model gated the frame and punched a hole; positive means
  residual noise was left behind. TRS alone cannot distinguish "cleaned it up"
  from "deleted everything", which is precisely the failure mode a plain SI-SNR
  objective rewards -- so the pair is reported together, never TRS on its own.

A matched set of event-free control windows is measured alongside, so a model
that simply over-suppresses everywhere is visible rather than flattered.

PESQ note
---------
``pesq`` ships no cp312 Windows wheel and needs MSVC Build Tools to compile.
PESQ > 2.5 is a stated acceptance criterion, so this is a real dependency, not
an optional nicety -- but it degrades gracefully to ``None`` so nothing else is
blocked while the toolchain is being installed. ``metrics_available()`` reports
what is live.
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = [
    "si_sdr",
    "seg_snr",
    "stoi_score",
    "pesq_score",
    "transient_metrics",
    "evaluate_pair",
    "metrics_available",
]

EPS = 1e-10

# -- optional backends ------------------------------------------------------ #
try:
    from pesq import pesq as _pesq

    _HAVE_PESQ = True
except Exception:  # pragma: no cover - environment dependent
    _HAVE_PESQ = False

try:
    from pystoi import stoi as _stoi

    _HAVE_STOI = True
except Exception:  # pragma: no cover
    _HAVE_STOI = False


def metrics_available() -> dict[str, bool]:
    return {"pesq": _HAVE_PESQ, "stoi": _HAVE_STOI, "si_sdr": True, "transient": True}


# --------------------------------------------------------------------------- #
def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    n = min(len(est), len(ref))
    est, ref = est[:n] - est[:n].mean(), ref[:n] - ref[:n].mean()
    proj = np.dot(est, ref) / (np.dot(ref, ref) + EPS) * ref
    noise = est - proj
    return float(10 * np.log10((np.dot(proj, proj) + EPS) / (np.dot(noise, noise) + EPS)))


def seg_snr(est: np.ndarray, ref: np.ndarray) -> float:
    """Signal-to-error ratio over a (short) segment, in dB."""
    n = min(len(est), len(ref))
    if n == 0:
        return float("nan")
    e, r = np.asarray(est[:n], np.float64), np.asarray(ref[:n], np.float64)
    err = e - r
    return float(10 * np.log10((np.dot(r, r) + EPS) / (np.dot(err, err) + EPS)))


def stoi_score(est: np.ndarray, ref: np.ndarray, sr: int) -> float | None:
    if not _HAVE_STOI:
        return None
    n = min(len(est), len(ref))
    try:
        return float(_stoi(ref[:n], est[:n], sr, extended=False))
    except Exception:
        return None


def pesq_score(est: np.ndarray, ref: np.ndarray, sr: int) -> float | None:
    if not _HAVE_PESQ:
        return None
    n = min(len(est), len(ref))
    mode = "wb" if sr == 16_000 else "nb"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(_pesq(sr, ref[:n], est[:n], mode))
    except Exception:
        # PESQ raises on all-silent or degenerate frames; a failed clip should
        # not take down a 500-clip evaluation sweep.
        return None


# --------------------------------------------------------------------------- #
def transient_metrics(
    clean: np.ndarray,
    noisy: np.ndarray,
    enhanced: np.ndarray,
    onsets: list[int],
    sr: int,
    window_ms: float = 200.0,
    n_controls: int = 4,
    seed: int = 0,
) -> dict[str, float]:
    """TRS / GATE over post-event windows, with event-free controls.

    Returns NaNs (not zeros) when there are no events, so that averaging across
    a mixed evaluation set cannot silently dilute the impulsive numbers with
    stationary clips.
    """
    win = int(sr * window_ms / 1000.0)
    n = min(len(clean), len(noisy), len(enhanced))
    out: dict[str, float] = {}

    def windows(starts):
        for s in starts:
            a, b = max(0, s), min(n, s + win)
            if b - a >= win // 4:
                yield a, b

    ev = list(windows(onsets))
    if ev:
        trs, gate, seg_n, seg_e = [], [], [], []
        for a, b in ev:
            sn = seg_snr(noisy[a:b], clean[a:b])
            se = seg_snr(enhanced[a:b], clean[a:b])
            seg_n.append(sn)
            seg_e.append(se)
            trs.append(se - sn)
            ce = float(np.dot(clean[a:b], clean[a:b]))
            ee = float(np.dot(enhanced[a:b], enhanced[a:b]))
            gate.append(10 * np.log10((ee + EPS) / (ce + EPS)))
        out["trs_db"] = float(np.mean(trs))
        out["gate_db"] = float(np.mean(gate))
        out["event_segsnr_noisy"] = float(np.mean(seg_n))
        out["event_segsnr_enh"] = float(np.mean(seg_e))
        out["n_events"] = float(len(ev))
    else:
        out.update(
            trs_db=np.nan, gate_db=np.nan,
            event_segsnr_noisy=np.nan, event_segsnr_enh=np.nan, n_events=0.0,
        )

    # -- event-free controls, so global over-suppression is visible --------- #
    rng = np.random.default_rng(seed)
    banned = np.zeros(n, dtype=bool)
    for s in onsets:
        banned[max(0, s - win) : min(n, s + 2 * win)] = True
    cands = [
        int(x) for x in rng.integers(0, max(1, n - win), size=n_controls * 8)
        if not banned[x : x + win].any()
    ][:n_controls]
    if cands:
        c_trs, c_gate = [], []
        for a, b in windows(cands):
            c_trs.append(seg_snr(enhanced[a:b], clean[a:b]) - seg_snr(noisy[a:b], clean[a:b]))
            ce = float(np.dot(clean[a:b], clean[a:b]))
            ee = float(np.dot(enhanced[a:b], enhanced[a:b]))
            c_gate.append(10 * np.log10((ee + EPS) / (ce + EPS)))
        out["control_trs_db"] = float(np.mean(c_trs)) if c_trs else np.nan
        out["control_gate_db"] = float(np.mean(c_gate)) if c_gate else np.nan
    else:
        out["control_trs_db"] = np.nan
        out["control_gate_db"] = np.nan
    return out


# --------------------------------------------------------------------------- #
def evaluate_pair(
    clean: np.ndarray,
    noisy: np.ndarray,
    enhanced: np.ndarray,
    sr: int,
    onsets: list[int] | None = None,
) -> dict[str, float]:
    """Full metric set for one utterance, including deltas over the noisy input.

    Deltas matter: the Aug-2024 low-SNR study showed SI-SDR *improvement* rises
    as input SNR falls while absolute SI-SDR falls, so reporting only the delta
    makes a system look better the worse the conditions get. Both are returned.
    """
    n = min(len(clean), len(noisy), len(enhanced))
    clean, noisy, enhanced = clean[:n], noisy[:n], enhanced[:n]

    m: dict[str, float] = {
        "si_sdr": si_sdr(enhanced, clean),
        "si_sdr_noisy": si_sdr(noisy, clean),
    }
    m["si_sdr_delta"] = m["si_sdr"] - m["si_sdr_noisy"]

    for name, fn in (("stoi", stoi_score), ("pesq", pesq_score)):
        e = fn(enhanced, clean, sr)
        b = fn(noisy, clean, sr)
        m[name] = np.nan if e is None else e
        m[f"{name}_noisy"] = np.nan if b is None else b
        m[f"{name}_delta"] = np.nan if (e is None or b is None) else e - b

    if onsets:
        m.update(transient_metrics(clean, noisy, enhanced, onsets, sr))
    return m
