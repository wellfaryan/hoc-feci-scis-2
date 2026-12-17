from __future__ import annotations

import pandas as pd

from src.config.settings import DEFAULT_PAYDAY_END, DEFAULT_PAYDAY_START


def generate_ramadan_calendar(
    ramadan_periods: pd.DataFrame,
    pre_ramadan_days: int = 14,
    cutoff_days: int = 7,
    post_ramadan_days: int = 14,
) -> pd.DataFrame:
    """
    Generate seasonal phases from Ramadan and Eid dates.

    Manual uplift defaults to zero because seasonal
    multipliers are learned from historical orders.
    """

    required_cols = {
        "ramadan_start",
        "eid_start",
    }

    if ramadan_periods is None or ramadan_periods.empty:
        raise ValueError(
            "Ramadan period configuration is required."
        )

    if not required_cols.issubset(ramadan_periods.columns):
        raise ValueError(
            f"Required columns: {sorted(required_cols)}"
        )

    if min(
        pre_ramadan_days,
        cutoff_days,
        post_ramadan_days,
    ) < 1:
        raise ValueError(
            "Phase durations must be positive."
        )

    periods = ramadan_periods.copy()

    for col in required_cols:
        periods[col] = pd.to_datetime(
            periods[col],
            errors="coerce",
        ).dt.normalize()

    if periods[list(required_cols)].isna().any().any():
        raise ValueError("Invalid Ramadan or Eid date.")

    rows = []

    for row in periods.itertuples(index=False):

        start = row.ramadan_start
        eid = row.eid_start

        ramadan_duration = (eid - start).days

        if ramadan_duration not in (29, 30):
            raise ValueError(
                "Ramadan duration must be 29 or 30 days."
            )

        cutoff_start = eid - pd.Timedelta(
            days=cutoff_days
        )

        if cutoff_start <= start:
            raise ValueError(
                "Cut-off overlaps entire Ramadan phase."
            )

        phase_ranges = [
            (
                "Pra-Ramadan",
                start - pd.Timedelta(
                    days=pre_ramadan_days
                ),
                start - pd.Timedelta(days=1),
            ),
            (
                "Ramadan",
                start,
                cutoff_start - pd.Timedelta(days=1),
            ),
            (
                "Idul Fitri Cut-Off",
                cutoff_start,
                eid - pd.Timedelta(days=1),
            ),
            (
                "Pasca-Ramadan",
                eid,
                eid + pd.Timedelta(
                    days=post_ramadan_days - 1
                ),
            ),
        ]

        for phase, phase_start, phase_end in phase_ranges:
            rows.append({
                "year": start.year,
                "seasonal_phase": phase,
                "start_date": phase_start.date(),
                "end_date": phase_end.date(),
                "manual_uplift_adj_pct": 0.0,
                "market_benchmark_note": (
                    "Automatic Historical Learning"
                ),
            })

    calendar = pd.DataFrame(rows).sort_values(
        "start_date"
    ).reset_index(drop=True)

    starts = pd.to_datetime(calendar["start_date"])
    ends = pd.to_datetime(calendar["end_date"])

    if (starts <= ends.shift(1)).any():
        raise ValueError(
            "Overlapping Ramadan calendar phases."
        )

    return calendar


def classify_gregorian_tag(
    dates: pd.Series,
    payday_start: int = DEFAULT_PAYDAY_START,
    payday_end: int = DEFAULT_PAYDAY_END,
) -> pd.Series:
    """Classify dates into Double Day, Payday, or Normal Day (BR-02)."""
    dt = pd.to_datetime(dates)
    is_double_day = dt.dt.day == dt.dt.month

    if payday_start <= payday_end:
        is_payday = (dt.dt.day >= payday_start) & (dt.dt.day <= payday_end)
    else:
        is_payday = (dt.dt.day >= payday_start) | (dt.dt.day <= payday_end)

    tags = pd.Series("Normal Day", index=dates.index, dtype="object")
    tags.loc[is_payday] = "Payday"
    tags.loc[is_double_day] = "Double Day"
    return tags


def map_ramadan_phases(
    dates: pd.Series,
    seasonal_calendar_df: pd.DataFrame | None,
) -> tuple[pd.Series, pd.Series]:
    """Map dates to 4 Ramadan phases and their manual_uplift_adj_pct (BR-07)."""
    dt = pd.to_datetime(dates).dt.normalize()
    phases = pd.Series("Regular Season", index=dates.index, dtype="object")
    manual_adj = pd.Series(0.0, index=dates.index, dtype="float64")

    if seasonal_calendar_df is None or seasonal_calendar_df.empty:
        return phases, manual_adj

    cal = seasonal_calendar_df.copy()
    cal["start_dt"] = pd.to_datetime(cal["start_date"], errors="coerce").dt.normalize()
    cal["end_dt"] = pd.to_datetime(cal["end_date"], errors="coerce").dt.normalize()
    cal = cal.dropna(subset=["start_dt", "end_dt"])

    for row in cal.to_dict(orient="records"):
        mask = (dt >= row["start_dt"]) & (dt <= row["end_dt"])
        phases.loc[mask] = str(row["seasonal_phase"]).strip()
        adj_val = float(row.get("manual_uplift_adj_pct", 0.0) or 0.0)
        # Support either decimal (0.10) or percentage points if entered > 2.0
        if abs(adj_val) > 2.0:
            adj_val = adj_val / 100.0
        manual_adj.loc[mask] = adj_val

    return phases, manual_adj
