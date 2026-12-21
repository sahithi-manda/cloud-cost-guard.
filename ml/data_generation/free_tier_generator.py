"""Generate account- and billing-period-specific free-tier entitlement tables."""

from __future__ import annotations

import calendar
from typing import Any

import numpy as np
import pandas as pd

from ml.config.constants import SERVICE_METADATA
from ml.data_generation.schema import ENTITLEMENTS_COLUMNS
from ml.data_generation.service_profiles import AccountProfile


def generate_free_tier_entitlements(
    accounts: tuple[AccountProfile, ...],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Create the normalized monthly free-tier entitlements table.

    Args:
        accounts: Tuple of simulated AWS account profiles.
        dates: Daily date range covered by the synthetic dataset.

    Returns:
        DataFrame matching ``ENTITLEMENTS_COLUMNS``, sorted by
        ``(account_id, billing_period, service)``.

    Raises:
        ValueError: If ``accounts`` or ``dates`` is empty.
    """
    if not accounts:
        raise ValueError("accounts cannot be empty.")
    if len(dates) == 0:
        raise ValueError("dates cannot be empty.")

    # Unique sorted (year, month) billing periods covered by `dates`
    unique_periods = sorted({(int(d.year), int(d.month)) for d in dates})
    rows: list[dict[str, Any]] = []

    for account in accounts:
        for year, month in unique_periods:
            billing_period = f"{year:04d}-{month:02d}"
            last_day = calendar.monthrange(year, month)[1]
            period_start = f"{year:04d}-{month:02d}-01"
            period_end = f"{year:04d}-{month:02d}-{last_day:02d}"

            for service, entitlement in account.entitlements.items():
                usage_unit = SERVICE_METADATA[service]["usage_unit"]
                limit_value = (
                    float(entitlement.monthly_free_limit)
                    if entitlement.free_tier_applicable
                    and entitlement.monthly_free_limit is not None
                    else np.nan
                )
                rows.append(
                    {
                        "account_id": account.account_id,
                        "billing_period": billing_period,
                        "service": service,
                        "usage_unit": usage_unit,
                        "free_tier_type": entitlement.free_tier_type,
                        "free_tier_applicable": bool(entitlement.free_tier_applicable),
                        "monthly_free_limit": limit_value,
                        "period_start": period_start,
                        "period_end": period_end,
                    }
                )

    df = pd.DataFrame(rows, columns=list(ENTITLEMENTS_COLUMNS))
    df = df.sort_values(
        by=["account_id", "billing_period", "service"],
        ignore_index=True,
    )
    return df