"""Feature engineering helpers for the Telco Customer Churn capstone.

This module is imported by the notebook and is kept in the repository so that
the serialized scikit-learn pipeline can resolve the feature function.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _is_yes(series: pd.Series) -> pd.Series:
    """Return True for values equivalent to 'Yes' (case/space insensitive)."""
    return series.fillna("").astype(str).str.strip().str.lower().eq("yes")


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create row-level features from raw Telco customer fields.

    The function does not learn statistics from the dataset; all features are
    calculated independently for each customer. Imputation and encoding are
    handled later inside the sklearn pipeline.
    """
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    d = data.copy()

    required = ["Tenure in Months", "Monthly Charge", "Total Charges"]
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise KeyError(
            f"Missing required columns for feature engineering: {missing}. "
            f"Available columns: {list(d.columns)}"
        )

    # Convert these numeric business fields safely (some CSV exports store
    # Total Charges as text or contain blanks).
    tenure = pd.to_numeric(d["Tenure in Months"], errors="coerce")
    monthly = pd.to_numeric(d["Monthly Charge"], errors="coerce")
    total = pd.to_numeric(d["Total Charges"], errors="coerce")

    d["Tenure in Months"] = tenure
    d["Monthly Charge"] = monthly
    d["Total Charges"] = total

    addon_candidates = [
        "Online Security", "Online Backup", "Device Protection Plan",
        "Premium Tech Support", "Streaming TV", "Streaming Movies",
        "Streaming Music", "Unlimited Data",
    ]
    addon_cols = [c for c in addon_candidates if c in d.columns]

    protect_candidates = [
        "Online Security", "Online Backup",
        "Device Protection Plan", "Premium Tech Support",
    ]
    protect_cols = [c for c in protect_candidates if c in d.columns]

    if addon_cols:
        d["num_addon_services"] = sum(
            (_is_yes(d[c]).astype(int) for c in addon_cols),
            start=pd.Series(0, index=d.index, dtype="int64"),
        )
    else:
        d["num_addon_services"] = 0

    if protect_cols:
        n_protection = sum(
            (_is_yes(d[c]).astype(int) for c in protect_cols),
            start=pd.Series(0, index=d.index, dtype="int64"),
        )
    else:
        n_protection = pd.Series(0, index=d.index, dtype="int64")

    if "Internet Service" in d.columns:
        has_internet = _is_yes(d["Internet Service"])
    else:
        has_internet = pd.Series(True, index=d.index)

    d["no_protection"] = (
        has_internet & n_protection.eq(0)
    ).astype("int64")

    safe_tenure = tenure.clip(lower=1)
    d["avg_charge_per_month"] = total / safe_tenure
    d["charge_vs_history"] = monthly - d["avg_charge_per_month"]
    d["is_new_customer"] = tenure.le(6).fillna(False).astype("int64")

    tenure_group = pd.cut(
        tenure,
        bins=[-1, 6, 12, 24, 48, np.inf],
        labels=["0-6", "7-12", "13-24", "25-48", "49+"],
    ).astype("object")
    d["tenure_group"] = tenure_group.where(
        pd.notna(tenure_group), "Unknown"
    ).astype(str)

    if "Contract" in d.columns:
        d["month_to_month"] = (
            d["Contract"].fillna("").astype(str).str.lower().str.contains("month")
        ).astype("int64")

    d["charge_per_service"] = monthly / (d["num_addon_services"] + 1)

    return d
