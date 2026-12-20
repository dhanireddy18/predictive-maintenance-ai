"""Shared feature engineering for training AND the live API.

Keeping this in one numpy-only module guarantees the model sees exactly the same
features at prediction time as it did during training (no train/serve skew), and
keeps the Vercel function small because pandas is not needed at runtime.

The engineered features come from the physics described in the AI4I 2020 paper
(Matzka, 2020): heat dissipation, mechanical power and overstrain. They are
computed ONLY from the user-supplied sensor values - the failure-mode columns
(TWF/HDF/PWF/OSF/RNF) are never used as inputs, so there is no label leakage.
"""
from __future__ import annotations

import numpy as np

# Raw inputs, in the order the API/CSV use them.
RAW_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TYPE_COLUMN = "Type"
TARGET = "Machine failure"

TYPE_CODE = {"L": 0, "M": 1, "H": 2}
# Overstrain limits (tool wear x torque, minNm) per product quality variant.
OSTRAIN_LIMIT = {0: 11000.0, 1: 12000.0, 2: 13000.0}

FEATURE_NAMES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Product type (L/M/H)",
    "Temperature difference [K]",
    "Mechanical power [W]",
    "Strain (wear x torque)",
    "Strain / type limit",
    "Distance from power-band centre [W]",
    "Power safety margin [W]",
    "Strain safety margin",
    "Wear beyond 200 min",
    "Heat-dissipation margin",
]


def build_features(air, process, rpm, torque, wear, type_code) -> np.ndarray:
    """Return an (n, 15) float array. All arguments are scalars or 1-D arrays."""
    air, process, rpm, torque, wear, type_code = (
        np.atleast_1d(np.asarray(a, dtype=float)) for a in (air, process, rpm, torque, wear, type_code)
    )
    limit = np.select(
        [type_code == 0, type_code == 1, type_code == 2],
        [OSTRAIN_LIMIT[0], OSTRAIN_LIMIT[1], OSTRAIN_LIMIT[2]],
        default=OSTRAIN_LIMIT[1],
    )
    temp_diff = process - air
    power = torque * rpm * 2.0 * np.pi / 60.0  # watts
    strain = wear * torque
    strain_ratio = strain / limit
    cols = [
        air,
        process,
        rpm,
        torque,
        wear,
        type_code,
        temp_diff,
        power,
        strain,
        strain_ratio,
        np.abs(power - 6000.0),                       # 3500-9000 W is the safe band
        np.minimum(power - 3500.0, 9000.0 - power),   # >0 inside the safe band
        1.0 - strain_ratio,                           # >0 below the overstrain limit
        np.clip(wear - 200.0, 0.0, None),             # tool-wear failure zone starts ~200 min
        np.maximum(temp_diff - 8.6, (rpm - 1380.0) / 100.0),  # >0 => heat dissipation OK
    ]
    return np.column_stack(cols)


def build_from_frame(df) -> np.ndarray:
    """Build features from a pandas DataFrame with the AI4I column names + Type."""
    codes = df[TYPE_COLUMN].astype(str).str.strip().str.upper().map(TYPE_CODE)
    if codes.isna().any():
        raise ValueError("Type column must contain only L, M or H.")
    return build_features(*(df[c].to_numpy(dtype=float) for c in RAW_COLUMNS), codes.to_numpy(dtype=float))


def risk_indicators(air, process, rpm, torque, wear, type_code) -> list[dict]:
    """Human-readable warnings based on the documented failure physics.

    These are *explanations*, shown next to the ML probability. They are not what
    the model predicts with; the model learns its own boundaries from data.
    """
    out = []
    temp_diff = process - air
    power = torque * rpm * 2.0 * np.pi / 60.0
    limit = OSTRAIN_LIMIT.get(int(type_code), OSTRAIN_LIMIT[1])
    strain = wear * torque

    if temp_diff < 8.6 and rpm < 1380:
        out.append({"severity": "high", "title": "Poor heat dissipation",
                    "detail": f"Process-air temperature gap is {temp_diff:.1f} K (< 8.6 K) while speed is {rpm:.0f} rpm (< 1380 rpm)."})
    elif temp_diff < 9.2 and rpm < 1500:
        out.append({"severity": "watch", "title": "Heat dissipation margin is thin",
                    "detail": f"Temperature gap {temp_diff:.1f} K at {rpm:.0f} rpm is close to the heat-dissipation failure region."})

    if power < 3500 or power > 9000:
        out.append({"severity": "high", "title": "Power outside safe band",
                    "detail": f"Mechanical power is {power:,.0f} W; the safe band is 3,500 - 9,000 W."})
    elif power < 4000 or power > 8500:
        out.append({"severity": "watch", "title": "Power near the band edge",
                    "detail": f"Mechanical power is {power:,.0f} W, close to the 3,500 - 9,000 W limits."})

    if strain > limit:
        out.append({"severity": "high", "title": "Overstrain limit exceeded",
                    "detail": f"Wear x torque = {strain:,.0f} minNm exceeds the {limit:,.0f} limit for this product type."})
    elif strain > 0.85 * limit:
        out.append({"severity": "watch", "title": "Approaching overstrain limit",
                    "detail": f"Wear x torque = {strain:,.0f} minNm is {strain / limit * 100:.0f}% of the {limit:,.0f} limit."})

    if wear >= 200:
        out.append({"severity": "high" if wear >= 220 else "watch", "title": "Tool in wear-out zone",
                    "detail": f"Tool wear is {wear:.0f} min; tool-wear failures occur between about 200 and 240 min."})
    elif wear >= 180:
        out.append({"severity": "watch", "title": "Tool wear approaching limit",
                    "detail": f"Tool wear is {wear:.0f} min; plan a tool change before ~200 min."})
    return out


# ---- failure modes (used by the failure-mode models and the dashboard) ----
MODES = ["TWF", "HDF", "PWF", "OSF"]   # RNF (random failures) is unpredictable by design and left out
MODE_LABELS = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
}
MODE_ACTIONS = {
    "TWF": "Inspect or replace the cutting tool soon.",
    "HDF": "Check cooling and airflow; avoid running at low speed with a small temperature gap.",
    "PWF": "Check motor load; keep torque and speed so power stays within 3,500 - 9,000 W.",
    "OSF": "Reduce torque or tool wear; the wear x torque product is near the overstrain limit.",
}
