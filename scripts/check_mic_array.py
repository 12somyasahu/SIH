"""Is the input device a real 2-element array, or one mic in a 2-channel wrapper?

Windows reports the built-in laptop microphone as "2 in", but that number is not
evidence of two capsules. Three different things all present as "2 channels":

1. **Two real capsules** -- what the two-mic ANC track needs.
2. **One capsule duplicated** -- both channels bit-identical.
3. **One capsule plus a dead channel** -- channel 2 carries only the preamp
   noise floor. This is the common case on consumer laptops and it is the one
   that is easiest to misread.

The decisive test is **correlation, especially below ~500 Hz**. Two capsules a
few centimetres apart hearing the same room are necessarily strongly correlated
there: the wavelength (0.7 m at 500 Hz) dwarfs the spacing, so both see almost
the same pressure. Near-zero low-band correlation therefore argues *against* a
working array, not for it.

That direction is easy to get backwards -- an earlier version of this script
treated low correlation as evidence of "two genuinely distinct channels" and
returned a confidently wrong verdict on a device whose right channel was dead.
Level balance and per-channel dynamic range are checked alongside so that case
is caught explicitly.

Talk, move around, and clap off to one side while it records.

    python scripts/check_mic_array.py
    python scripts/check_mic_array.py --device 9 --seconds 8
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.signal import butter, lfilter

BANDS = ((80, 500, "80-500 Hz"), (500, 2000, "0.5-2 kHz"), (2000, 6000, "2-6 kHz"))


def _band_corr(a: np.ndarray, b: np.ndarray, sr: int, lo: float, hi: float) -> float:
    hi = min(hi, 0.45 * sr)
    k, d = butter(3, [lo / (sr / 2), hi / (sr / 2)], btype="band")
    fa, fb = lfilter(k, d, a), lfilter(k, d, b)
    if fa.std() < 1e-12 or fb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(fa, fb)[0, 1])


def _envelope(x: np.ndarray, n: int = 800) -> np.ndarray:
    return np.convolve(np.abs(x), np.ones(n) / n, mode="same")


def analyse(L: np.ndarray, R: np.ndarray, sr: int) -> dict:
    rms_l = float(np.sqrt(np.mean(L**2)))
    rms_r = float(np.sqrt(np.mean(R**2)))
    eps = 1e-12
    out = {
        "rms_l": rms_l,
        "rms_r": rms_r,
        "level_diff_db": 20 * np.log10((rms_l + eps) / (rms_r + eps)),
        "identical": bool(np.allclose(L, R)),
        "corr": float(np.corrcoef(L, R)[0, 1]) if min(L.std(), R.std()) > 1e-12 else 0.0,
        # crest factor: live speech is peaky (>6); a steady noise floor is ~3-4
        "crest_l": float(np.abs(L).max() / (rms_l + eps)),
        "crest_r": float(np.abs(R).max() / (rms_r + eps)),
        "env_corr": float(np.corrcoef(_envelope(L), _envelope(R))[0, 1]),
        "bands": {lbl: _band_corr(L, R, sr, lo, hi) for lo, hi, lbl in BANDS},
    }
    span = int(0.001 * sr)
    xc = np.correlate(L - L.mean(), R - R.mean(), mode="full")
    mid = len(xc) // 2
    out["delay"] = int(np.argmax(np.abs(xc[mid - span : mid + span + 1]))) - span
    return out


def verdict(m: dict) -> tuple[bool, str, list[str]]:
    """Returns (usable_as_array, headline, reasons)."""
    low = m["bands"]["80-500 Hz"]
    reasons = []

    if m["identical"]:
        return False, "ONE capsule duplicated across both channels.", [
            "channels are bit-identical -- there is no spatial information at all"
        ]

    if abs(m["level_diff_db"]) > 12:
        quiet, loud = ("R", "L") if m["level_diff_db"] > 0 else ("L", "R")
        reasons.append(f"{abs(m['level_diff_db']):.1f} dB level gap -- {quiet} is far quieter than {loud}")
        if m[f"crest_{quiet.lower()}"] < 5:
            reasons.append(f"crest factor of {quiet} is {m[f'crest_{quiet.lower()}']:.1f} (steady noise, not speech)")
        if abs(low) < 0.1:
            reasons.append(f"low-band correlation {low:+.3f} -- {quiet} does not hear the room")
        if abs(m["env_corr"]) < 0.2:
            reasons.append(f"envelope correlation {m['env_corr']:+.3f} -- {quiet} does not track loudness")
        return False, f"ONE live capsule; channel {quiet} is dead (noise floor only).", reasons

    if abs(low) < 0.15:
        return False, "Channels are not acoustically coherent.", [
            f"low-band (80-500 Hz) correlation is only {low:+.3f}",
            "two capsules cm apart MUST correlate strongly below 500 Hz",
            "one channel is probably dead, muted, or routed from elsewhere",
        ]

    if m["corr"] > 0.999 and m["delay"] == 0:
        return False, "Effectively duplicated mono.", [
            f"correlation {m['corr']:.6f} at exactly zero delay"
        ]

    return True, "Two real capsules.", [
        f"low-band correlation {low:+.3f} (coherent, as a real array must be)",
        f"broadband correlation {m['corr']:+.3f}, delay {m['delay']:+d} samples",
        f"levels within {abs(m['level_diff_db']):.1f} dB",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, help="input device index (live_demo.py --list-devices)")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--sr", type=int, default=16_000)
    ap.add_argument("--save", default="mic_array_test.wav")
    ap.add_argument("--analyse", help="skip recording; analyse an existing stereo wav")
    a = ap.parse_args()

    import soundfile as sf

    if a.analyse:
        x, sr = sf.read(a.analyse, dtype="float32", always_2d=True)
        print(f"analysing {a.analyse}")
    else:
        import sounddevice as sd

        dev = a.device if a.device is not None else sd.default.device[0]
        info = sd.query_devices(dev)
        print(f"device {dev}: {info['name']}")
        print(f"  reports max_input_channels = {info['max_input_channels']}")
        if info["max_input_channels"] < 2:
            print("\nVERDICT: single-channel device. Two-mic track is not testable here.")
            return 1
        print(f"\nrecording {a.seconds:.0f} s at {a.sr} Hz, 2 channels ...")
        print("  -> talk, move around, and clap OFF TO ONE SIDE\n")
        x = sd.rec(int(a.seconds * a.sr), samplerate=a.sr, channels=2, dtype="float32", device=dev)
        sd.wait()
        sf.write(a.save, x, a.sr)
        sr = a.sr
        print(f"saved {a.save}")

    L, R = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    if max(L.std(), R.std()) < 1e-5:
        print("\nVERDICT: silence recorded. Check the mic is unmuted and permitted.")
        return 1

    m = analyse(L, R, sr)
    print(f"\n  RMS            L={m['rms_l']:.6f}  R={m['rms_r']:.6f}   ({m['level_diff_db']:+.1f} dB)")
    print(f"  crest factor   L={m['crest_l']:.1f}  R={m['crest_r']:.1f}   (speech >6, steady noise ~3-4)")
    print(f"  identical      {m['identical']}")
    print(f"  correlation    {m['corr']:+.6f}   envelope {m['env_corr']:+.4f}")
    print(f"  delay          {m['delay']:+d} samples ({m['delay'] / sr * 1000:+.3f} ms)")
    print("  banded correlation:")
    for _, _, lbl in BANDS:
        print(f"    {lbl:12s} {m['bands'][lbl]:+.4f}")

    usable, headline, reasons = verdict(m)
    print(f"\nVERDICT: {headline}")
    for r in reasons:
        print(f"  - {r}")

    print()
    if usable:
        print("Two-mic track is testable. Note the caveat: both capsules sit near the")
        print("talker, so the 'reference' carries almost as much speech as the primary.")
        print("Weak as a product, but an excellent demonstration -- heavy leakage is")
        print("exactly where classical NLMS cancels the talker and a learned model does")
        print("not. That comparison is the cleanest 'why AI' evidence available.")
    else:
        print("Two-mic track is NOT testable on this device. Options:")
        print("  a) drop it -- single-mic plus the impulsive-noise story is a complete")
        print("     submission, and this was already first on the cut list;")
        print("  b) borrow/buy a 2-channel USB interface or a ReSpeaker array;")
        print("  c) train the 2-mic model on synthesised reference channels (the mixer")
        print("     already generates them) and demo single-mic. Honest, but say so.")
    return 0 if usable else 1


if __name__ == "__main__":
    raise SystemExit(main())
