"""
features.py - feature engineering.

Raw sensor values are useful, but engineers think in physical quantities.
We add three features that directly relate to how machines fail:

- temp_diff  = process temperature - air temperature  (poor cooling -> heat failure)
- power_w    = torque x angular speed                  (too low/high power -> failure)
- strain     = tool wear x torque                      (worn tool under load -> overstrain)
"""

import numpy as np
import pandas as pd

from src.data import FEATURES

ENGINEERED = ["temp_diff", "power_w", "strain"]
TYPE_CODES = {"L": 0, "M": 1, "H": 2}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power_w"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    out["strain"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    out["Type"] = out["Type"].map(TYPE_CODES)
    return out


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the model input columns, in a fixed order."""
    return add_features(df)[FEATURES + ENGINEERED]
