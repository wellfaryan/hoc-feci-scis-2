from __future__ import annotations

import pandas as pd
import streamlit as st

from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast
from src.business_logic.calendar_engine import (
    generate_ramadan_calendar,
    validate_ramadan_coverage,
    validate_seasonal_calendar,
)
from src.utils.performance import track_performance
from src.config.settings import (
    DEFAULT_FORECAST_ENGINE,
    DEFAULT_PAYDAY_END,
    DEFAULT_PAYDAY_START,
    DEFAULT_RECENCY_WEIGHT,
    FORECAST_ENGINES,
    FORECAST_HORIZON_PRESETS,
    RAMADAN_PHASES,
    TIMESFM_DEFAULT_BATCH_SIZE,
    TIMESFM_DEFAULT_CONTEXT_LENGTH,
)
from src.services.benchmark_assistant import get_advisory_market_benchmarks


def _get_empty_seasonal_calendar() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "year",
            "seasonal_phase",
            "start_date",
            "end_date",
            "manual_uplift_adj_pct",
            "market_benchmark_note",
        ]
    )


def _normalize_calendar_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("start_date", "end_date"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce").dt.date
    if "year" in out.columns:
        out["year"] = pd.to_numeric(out["year"], errors="coerce")
    if "manual_uplift_adj_pct" in out.columns:
        out["manual_uplift_adj_pct"] = pd.to_numeric(
            out["manual_uplift_adj_pct"], errors="coerce"
        )
    return out


@st.fragment
def render_seasonal_calendar_section() -> None:
    try:
        raw_cal = st.session_state.get(
            "seasonal_calendar_df", _get_empty_seasonal_calendar()
        )
        default_cal = _normalize_calendar_df(raw_cal)

        edited_cal = st.data_editor(
            default_cal,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "year": st.column_config.NumberColumn(
                    "Year",
                    min_value=2020,
                    max_value=2035,
                    step=1,
                    format="%d",
                    required=True,
                ),
                "seasonal_phase": st.column_config.SelectboxColumn(
                    "Seasonal Phase", options=RAMADAN_PHASES, required=True
                ),
                "start_date": st.column_config.DateColumn(
                    "Start Date", format="YYYY-MM-DD", required=True
                ),
                "end_date": st.column_config.DateColumn(
                    "End Date", format="YYYY-MM-DD", required=True
                ),
                "manual_uplift_adj_pct": st.column_config.NumberColumn(
                    "Manual Uplift Adj (e.g. 0.05 = +5%)",
                    step=0.01,
                    format="%.2f",
                    default=0.0,
                ),
                "market_benchmark_note": st.column_config.TextColumn(
                    "Market Benchmark Note"
                ),
            },
            key="seasonal_cal_editor",
        )
        st.session_state["seasonal_calendar_df"] = edited_cal

    except Exception as e:
        st.error(f"Terjadi error pada bagian kalender musiman: {e}")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Refresh Bagian Ini", key="retry_cal_section"):
                st.session_state.pop("seasonal_cal_editor", None)
                st.rerun(scope="fragment")
        with col2:
            if st.button("🧹 Muat Ulang Tabel Kosong", key="reset_cal_data"):
                st.session_state.pop("seasonal_cal_editor", None)
                st.session_state["seasonal_calendar_df"] = _get_empty_seasonal_calendar()
                st.rerun(scope="fragment")


def render_auto_ramadan_calendar() -> None:
    st.subheader("Automatic Ramadan Calendar")

    default_periods = pd.DataFrame({
        "year": [2025, 2026, 2027],
        "ramadan_start": [None, None, None],
        "eid_start": [None, None, None],
    })

    periods = st.data_editor(
        st.session_state.get(
            "ramadan_periods",
            default_periods,
        ),
        num_rows="dynamic",
        column_config={
            "year": st.column_config.NumberColumn(
                "Year",
                format="%d",
            ),
            "ramadan_start": st.column_config.DateColumn(
                "Ramadan Start",
                format="YYYY-MM-DD",
            ),
            "eid_start": st.column_config.DateColumn(
                "Idul Fitri Start",
                format="YYYY-MM-DD",
            ),
        },
        key="auto_ramadan_period_editor",
    )

    c1, c2, c3 = st.columns(3)

    pre_days = c1.number_input(
        "Pra-Ramadan Days",
        min_value=1,
        max_value=60,
        value=14,
    )

    cutoff_days = c2.number_input(
        "Idul Fitri Cut-Off Days",
        min_value=1,
        max_value=28,
        value=7,
    )

    post_days = c3.number_input(
        "Pasca-Ramadan Days",
        min_value=1,
        max_value=60,
        value=14,
    )

    if st.button(
        "Generate Ramadan Calendar",
        type="primary",
    ):
        try:
            calendar = generate_ramadan_calendar(
                ramadan_periods=periods,
                pre_ramadan_days=int(pre_days),
                cutoff_days=int(cutoff_days),
                post_ramadan_days=int(post_days),
            )

            st.session_state["ramadan_periods"] = periods.copy()
            st.session_state["seasonal_calendar_df"] = calendar
            st.session_state.pop("candidate_result", None)

            st.success("Ramadan calendar generated successfully.")

        except ValueError as exc:
            st.error(str(exc))

    calendar = st.session_state.get("seasonal_calendar_df")

    if calendar is not None and not calendar.empty:
        st.dataframe(
            calendar,
            width="stretch",
        )

        st.caption(
            "Seasonal multipliers are learned from "
            "historical orders. Manual adjustment "
            "defaults to zero."
        )


def render_tab_forecasting() -> None:
    st.subheader("2. Baseline & 4-Phase Ramadan Seasonal Forecasting Engine")

    df_active = st.session_state.get("df_active")
    if df_active is None or df_active.empty:
        st.warning("Please ingest and validate historical data in Tab 1 first.")
        return

    c1, c2, c3, c4 = st.columns(4)

    horizon_mode = c1.selectbox(
        "Forecast Horizon Mode",
        options=list(FORECAST_HORIZON_PRESETS.keys()),
        index=0,
    )

    if horizon_mode == "Custom Days":
        horizon_days = c1.number_input(
            "Custom Days",
            min_value=1,
            max_value=730,
            value=365,
            step=1,
        )
    else:
        horizon_days = FORECAST_HORIZON_PRESETS[horizon_mode]
        c1.caption(f"Target horizon: **{horizon_days} days**")

    training_window = c2.selectbox(
        "Training Window (BR-01)",
        ["24-Month Recency Weighted", "Last 12 Months"],
        help="Use 24-Month Recency Weighted when forecasting a full 365-day annual cycle.",
    )
    recency_weight = c3.number_input(
        "Year 2 Recency Weight",
        min_value=1.0,
        max_value=10.0,
        value=DEFAULT_RECENCY_WEIGHT,
        step=0.5,
    )
    payday_start = c4.number_input(
        "Payday Start Day", min_value=1, max_value=31, value=DEFAULT_PAYDAY_START
    )
    payday_end = st.number_input(
        "Payday End Day", min_value=1, max_value=31, value=DEFAULT_PAYDAY_END
    )

    st.session_state["payday_start"] = int(payday_start)
    st.session_state["payday_end"] = int(payday_end)

    with st.expander("Advanced Execution, Memory & Optional TimesFM 2.5 Settings", expanded=False):
        batch_by_warehouse = st.checkbox(
            "Process Cross-Join per Warehouse (Recommended for >90 days to prevent OOM crash)",
            value=horizon_days > 90,
            help="Memecah pembuatan matriks tanggal × dimensi per warehouse agar konsumsi RAM tetap aman.",
        )

        st.markdown("---")
        e1, e2, e3 = st.columns(3)
        engine_mode = e1.selectbox(
            "Forecasting Engine Mode",
            options=FORECAST_ENGINES,
            index=FORECAST_ENGINES.index(DEFAULT_FORECAST_ENGINE),
            help=(
                "Existing Engine (Default): Authoritative statistical + Ridge baseline. "
                "Model Comparison (Shadow Mode): Keeps Existing Engine authoritative while running TimesFM 2.5 in shadow. "
                "TimesFM 2.5: Uses TimesFM 2.5 deseasonalized baseline with automatic fallback."
            ),
        )
        timesfm_context_length = e2.selectbox(
            "TimesFM Context Length (Days)",
            options=[128, 256, 512, 730, 1024],
            index=[128, 256, 512, 730, 1024].index(TIMESFM_DEFAULT_CONTEXT_LENGTH),
            disabled=(engine_mode == "Existing Engine (Default)"),
        )
        timesfm_batch_size = e3.number_input(
            "TimesFM Batch Size",
            min_value=1,
            max_value=256,
            value=TIMESFM_DEFAULT_BATCH_SIZE,
            step=4,
            disabled=(engine_mode == "Existing Engine (Default)"),
        )
        run_rolling_backtest = st.checkbox(
            "Run Rolling-Origin Backtest Comparison (Existing vs TimesFM 2.5)",
            value=False,
            disabled=(engine_mode == "Existing Engine (Default)"),
            help="Performs leak-free rolling-origin backtesting across calendar tags, Ramadan phases, brands, warehouses, and months.",
        )

    st.markdown(
        "### 4-Phase Ramadan & Idul Fitri Seasonal Calendar "
        "(`BR-07`, `BR-08`)"
    )

    st.caption(
        "Seasonal and campaign multipliers are learned "
        "from historical demand when using "
        "Calibrated Candidate."
    )

    calendar_mode = st.radio(
        "Seasonal Calendar Mode",
        options=[
            "Automatic Ramadan Calendar",
            "Manual Configuration",
        ],
        index=0,
        horizontal=True,
        key="seasonal_calendar_mode",
        help=(
            "Automatic mode generates Ramadan phases "
            "from Ramadan and Idul Fitri dates. "
            "Manual adjustment defaults to zero."
        ),
    )

    if calendar_mode == "Automatic Ramadan Calendar":
        render_auto_ramadan_calendar()
    else:
        render_seasonal_calendar_section()

    edited_cal = st.session_state.get(
        "seasonal_calendar_df",
        _get_empty_seasonal_calendar(),
    )

    with st.expander("Advisory Open-Source Market Benchmark Assistant (`BR-09`)", expanded=False):
        st.caption(
            "Strictly advisory open-source macro references. Values do NOT auto-overwrite your forecast; "
            "apply desired adjustments explicitly in `manual_uplift_adj_pct` above."
        )
        st.dataframe(get_advisory_market_benchmarks(), width="stretch")

    with st.expander("Calibrated Candidate — independent backtest"):
        from src.business_logic.calibrated_forecaster import run_candidate, metrics

        window = st.selectbox("Candidate normal-day window", [60, 90, 120], index=1)
        st.caption("Candidate assumes missing rows after launch are zero on complete extract dates. Existing engine remains unchanged.")
        if st.button("Run Candidate & Compare (
