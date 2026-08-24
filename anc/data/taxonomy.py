"""Noise taxonomy.

Every noise clip is tagged as stationary / non-stationary / impulsive. This is
not bookkeeping -- it drives two things that the rest of the project depends on:

1. **Mixing.** Impulsive sources must NOT be mixed at an utterance-level SNR
   (see mixer.py for why). They go through a separate event injector, so the
   mixer has to know which pool a clip belongs to.
2. **Evaluation.** The problem statement's whole premise is that classical
   methods handle stationary noise and fail on impulsive noise. A single
   averaged PESQ number cannot show that. Metrics are therefore always reported
   split by this axis.

Matching is ordered: impulsive keywords win over non-stationary, which win over
stationary. That resolves genuine ambiguities ("wind" is stationary, "wind gust"
is not) in favour of the more demanding category, which is the safe direction --
a clip wrongly routed to the event injector is audible and gets caught, one
wrongly routed to the stationary bed silently weakens the training signal.
"""

from __future__ import annotations

import re
from enum import Enum

__all__ = ["NoiseClass", "classify", "CLASS_KEYWORDS"]


class NoiseClass(str, Enum):
    STATIONARY = "stationary"
    NONSTATIONARY = "nonstationary"
    IMPULSIVE = "impulsive"

    @property
    def is_event(self) -> bool:
        """True if clips of this class should go through the event injector."""
        return self is NoiseClass.IMPULSIVE


# Ordered most-specific-first within each tier.
CLASS_KEYWORDS: dict[NoiseClass, tuple[str, ...]] = {
    NoiseClass.IMPULSIVE: (
        "gunshot", "gun_shot", "gun shot", "gunfire", "gun_fire", "machine_gun",
        "machinegun", "rifle", "pistol", "revolver", "shotgun", "firearm",
        "artillery", "cannon", "shelling", "shell", "mortar", "rpg",
        "explosion", "explode", "blast", "detonation", "grenade", "ied",
        "firework", "firecracker", "burst", "impact", "door_slam", "slam",
        "hammer", "knock", "clap", "crash", "bang", "pop",
    ),
    NoiseClass.NONSTATIONARY: (
        "helicopter", "heli", "rotor", "rotorcraft", "drone", "uav", "quadcopter",
        "siren", "alarm", "horn", "whistle",
        "babble", "crowd", "chatter", "shout", "yell", "speech_babble",
        "fighter", "jet", "aircraft", "airplane", "plane", "flyby",
        "motorcycle", "truck_pass", "passing", "traffic", "transport",
        "footstep", "footsteps", "walking", "running",
        "wind_gust", "gust", "radio_chatter", "machinery", "drilling",
        "jackhammer", "chainsaw", "saw",
    ),
    NoiseClass.STATIONARY: (
        "engine_idling", "idling", "engine", "motor", "diesel", "turbine",
        "generator", "genset", "compressor", "pump",
        "hvac", "air_conditioner", "aircon", "ventilation", "fan", "blower",
        "hum", "buzz", "whine", "static", "noise_floor",
        "white", "pink", "brown", "babble_steady",
        "rain", "wind", "sea", "water", "river",
        "vehicle_interior", "cabin", "cockpit", "tank", "armored", "armoured",
        "street", "ambience", "ambient", "background", "room",
    ),
}

_ORDER = (NoiseClass.IMPULSIVE, NoiseClass.NONSTATIONARY, NoiseClass.STATIONARY)

_COMPILED = {
    cls: re.compile("|".join(re.escape(k) for k in kws)) for cls, kws in CLASS_KEYWORDS.items()
}


def classify(label: str, default: NoiseClass = NoiseClass.NONSTATIONARY) -> NoiseClass:
    """Map a free-text label / filename / class string to a NoiseClass.

    Args:
        label: any of a dataset class name, a folder name, or a filename stem.
        default: returned when nothing matches. Defaults to NONSTATIONARY, the
            middle case -- an unknown clip should neither be assumed benign
            (stationary) nor fired through the event injector (impulsive).
    """
    s = label.lower().replace("-", "_").replace(" ", "_")
    for cls in _ORDER:
        if _COMPILED[cls].search(s):
            return cls
    return default
