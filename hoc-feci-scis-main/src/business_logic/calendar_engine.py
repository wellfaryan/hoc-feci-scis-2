from __future__ import annotations

import pandas as pd

from src.config.settings import DEFAULT_PAYDAY_END, DEFAULT_PAYDAY_START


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

def validate_seasonal_calendar(cal, required_years=()):
    """Validate explicit business calendar; no inferred religious dates."""
    from src.config.settings import RAMADAN_PHASES
    if cal is None or cal.empty:
        if required_years:
            raise ValueError("Seasonal calendar required for years: " + str(list(required_years)))
        return
    required = {"start_date", "end_date", "seasonal_phase"}
    if not required.issubset(cal.columns):
        raise ValueError("Missing seasonal calendar columns")
    c = cal.copy()
    c["start"] = pd.to_datetime(c.start_date, errors="coerce").dt.normalize()
    c["end"] = pd.to_datetime(c.end_date, errors="coerce").dt.normalize()
    if c[["start", "end"]].isna().any().any() or (c.start > c.end).any():
        raise ValueError("Invalid seasonal calendar dates")
    if not c.seasonal_phase.isin(RAMADAN_PHASES).all():
        raise ValueError("Unknown seasonal phase")
    c = c.sort_values("start")
    if (c.start <= c.end.cummax().shift()).any():
        raise ValueError("Overlapping seasonal phases")
    for year in required_years:
        rows = c[c.start.dt.year.eq(year)]
        if not set(RAMADAN_PHASES).issubset(set(rows.seasonal_phase)):
            raise ValueError(f"Incomplete four-phase calendar for {year}")


def generate_ramadan_calendar(periods, pre_days=14, cutoff_days=7, post_days=14):
    if periods.empty or min(pre_days, cutoff_days, post_days) < 1:
        raise ValueError("Enter Ramadan dates and positive phase durations.")
    rows = []
    for row in periods.itertuples(index=False):
        start = pd.to_datetime(row.ramadan_start, errors="coerce")
        eid = pd.to_datetime(row.eid_start, errors="coerce")
        if pd.isna(start) or pd.isna(eid):
            raise ValueError(f"Missing Ramadan/Eid dates for {row.year}")
        start, eid = start.normalize(), eid.normalize()
        if start.year != int(row.year) or (eid-start).days not in (29, 30):
            raise ValueError(f"Invalid Ramadan period for {row.year}")
        cut = eid - pd.Timedelta(days=cutoff_days)
        if cut <= start:
            raise ValueError("Cut-off consumes Ramadan phase")
        day = pd.Timedelta(days=1)
        for phase, a, b in [
            ("Pra-Ramadan", start-pd.Timedelta(days=pre_days), start-day),
            ("Ramadan", start, cut-day),
            ("Idul Fitri Cut-Off", cut, eid-day),
            ("Pasca-Ramadan", eid, eid+pd.Timedelta(days=post_days)-day),
        ]:
            rows.append(dict(year=int(row.year), seasonal_phase=phase,
                start_date=a.date(), end_date=b.date(), manual_uplift_adj_pct=0.0,
                market_benchmark_note="Automatic Historical Learning"))
    cal = pd.DataFrame(rows).sort_values("start_date").reset_index(drop=True)
    validate_seasonal_calendar(cal)
    return cal
