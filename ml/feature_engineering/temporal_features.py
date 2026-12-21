"""Calendar and billing-period temporal features (Sprint 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, cyclical weekday, and billing-period progress features.

    Requires a ``date`` column convertible to datetime.
    """
    out = df.copy()
    dates = pd.to_datetime(out["date"], errors="raise")
    out["date"] = dates

    out["day_of_week_num"] = dates.dt.dayofweek.astype(int)  # 0=Mon .. 6=Sun
    out["is_weekend"] = (out["day_of_week_num"] >= 5).astype(int)
    out["day_of_month"] = dates.dt.day.astype(int)
    out["month"] = dates.dt.month.astype(int)
    out["days_in_billing_period"] = dates.dt.days_in_month.astype(int)
    out["days_remaining_in_period"] = (
        out["days_in_billing_period"] - out["day_of_month"]
    ).astype(int)
    out["billing_period_progress"] = np.round(
        out["day_of_month"] / out["days_in_billing_period"], 4
    )

    # Cyclical encoding so Sunday (6) stays numerically close to Monday (0)
    angle = 2.0 * np.pi * out["day_of_week_num"] / 7.0
    out["dow_sin"] = np.round(np.sin(angle), 6)
    out["dow_cos"] = np.round(np.cos(angle), 6)
    return out