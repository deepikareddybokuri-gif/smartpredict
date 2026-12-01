"""
data.py - load machine sensor data.

The dataset follows the schema of the public **AI4I 2020 Predictive Maintenance
Dataset** (UCI Machine Learning Repository): 10,000 machine readings with air
and process temperature, rotational speed, torque and tool wear, plus a
"Machine failure" label.

- If you download the real dataset (ai4i2020.csv) into data/, it is used.
- Otherwise we generate a realistic synthetic version with the same columns and
  the same physical failure rules described in the AI4I paper, so the project
  runs anywhere without a download.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REAL_DATA = Path(__file__).resolve().parent.parent / "data" / "ai4i2020.csv"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def generate_synthetic(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Create sensor readings + failures using the AI4I 2020 failure rules."""
    rng = np.random.default_rng(seed)

    # Product quality: L(ow) 50%, M(edium) 30%, H(igh) 20%
    types = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])

    # Air temperature: slow random walk around 300 K
    air = 300 + np.cumsum(rng.normal(0, 0.05, n))
    air = 300 + (air - air.mean()) / air.std() * 2.0
    process = air + 10 + rng.normal(0, 1.0, n)

    # Rotational speed from 2860 W power with noise; torque around 40 Nm
    speed = rng.normal(1540, 180, n).clip(1150, 2900)
    torque = (40 + (1540 - speed) * 0.04 + rng.normal(0, 6, n)).clip(3, 80)

    # Tool wear: high quality products wear tools faster
    wear_rate = {"L": 2, "M": 3, "H": 5}
    tool_wear = np.zeros(n)
    current = 0.0
    for i, t in enumerate(types):
        current += wear_rate[t] * rng.uniform(0.5, 1.5)
        if current > rng.uniform(200, 250):  # tool gets replaced
            current = 0.0
        tool_wear[i] = round(current)

    power = torque * speed * 2 * np.pi / 60  # watts
    strain = tool_wear * torque
    strain_limit = np.select([types == "L", types == "M"], [11_000, 12_000], 13_000)

    df = pd.DataFrame({
        "Type": types,
        "Air temperature [K]": air.round(1),
        "Process temperature [K]": process.round(1),
        "Rotational speed [rpm]": speed.round(),
        "Torque [Nm]": torque.round(1),
        "Tool wear [min]": tool_wear,
    })

    # The five failure modes from the AI4I paper
    df["TWF"] = ((tool_wear >= 200) & (rng.random(n) < 0.15)).astype(int)          # tool wear
    df["HDF"] = ((process - air < 8.6) & (speed < 1380)).astype(int)                # heat dissipation
    df["PWF"] = ((power < 3500) | (power > 9000)).astype(int)                       # power
    df["OSF"] = (strain > strain_limit).astype(int)                                 # overstrain
    df["RNF"] = (rng.random(n) < 0.001).astype(int)                                 # random
    df[TARGET] = df[FAILURE_MODES].max(axis=1)
    return df


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the real AI4I CSV if available, otherwise synthetic data."""
    path = Path(path) if path else REAL_DATA
    if path.exists():
        return pd.read_csv(path)
    return generate_synthetic()
