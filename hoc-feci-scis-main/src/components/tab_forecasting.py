from __future__ import annotations

import pandas as pd
import math
from importlib.util import find_spec
import streamlit as st

from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast
from src.utils.performance import track_performance
from src.business_logic.calendar_engine import generate_ramadan_calendar, validate_seasonal_calendar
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


def _clear_forecast_results():
    for key in ("candidate_result", "forecast_output", "final_forecast_df",
                "applied_scenarios_df", "manpower_plan_df", "cogs_dict", "courier_alloc_df"):
        st.session_state.pop(key, None)


def render_auto_ramadan_calendar(required_years):
    st.subheader("Automatic Ramadan Calendar")
    with st.form("auto_ramadan_form"):
        rows = []
        for year in required_years:
            a, b = st.columns(2)
            start = a.date_input(f"Ramadan Start {year}", value=None, key=f"ramadan_start_{year}")
            eid = b.date_input(f"Idul Fitri Start {year}", value=None, key=f"eid_start_{year}")
            rows.append(dict(year=year, ramadan_start=start, eid_start=eid))
        a, b, c = st.columns(3)
        pre = a.number_input("Pra-Ramadan Days", 1, 60, 14)
        cut = b.number_input("Idul Fitri Cut-Off Days", 1, 28, 7)
        post = c.number_input("Pasca-Ramadan Days", 1, 60, 14)
        submitted = st.form_submit_button("Generate Ramadan Calendar")
    if submitted:
        try:
            cal = generate_ramadan_calendar(pd.DataFrame(rows), pre, cut, post)
            validate_seasonal_calendar(cal, required_years)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["seasonal_calendar_df"] = cal
            st.session_state["auto_calendar_df"] = cal.copy()
            _clear_forecast_results()
            st.success("Ramadan calendar generated successfully.")
    cal = st.session_state.get("auto_calendar_df", _get_empty_seasonal_calendar())
    st.dataframe(cal, width="stretch")
    return cal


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
        timesfm_available = all(find_spec(name) is not None for name in ("torch", "timesfm", "huggingface_hub"))
        available_engines = FORECAST_ENGINES if timesfm_available else ["Existing Engine (Default)", "Calibrated Candidate"]
        if not timesfm_available:
            st.caption("TimesFM unavailable: optional dependencies are not installed. Lightweight engines remain available.")
        engine_mode = e1.selectbox(
            "Forecasting Engine Mode",
            options=available_engines,
            index=available_engines.index(DEFAULT_FORECAST_ENGINE),
            key="phase02_hotfix_engine",
            help=(
                "Calibrated Candidate: Lightweight calibrated forecast. "
                "Existing Engine (Default): Authoritative statistical + Ridge baseline. "
                "Model Comparison (Shadow Mode): Keeps Existing Engine authoritative while running TimesFM 2.5 in shadow. "
                "TimesFM 2.5: Uses TimesFM 2.5 deseasonalized baseline with automatic fallback."
            ),
        )
        timesfm_context_length = e2.selectbox(
            "TimesFM Context Length (Days)",
            options=[128, 256, 512, 730, 1024],
            index=[128, 256, 512, 730, 1024].index(TIMESFM_DEFAULT_CONTEXT_LENGTH),
            disabled=(engine_mode in ("Existing Engine (Default)", "Calibrated Candidate")),
        )
        timesfm_batch_size = e3.number_input(
            "TimesFM Batch Size",
            min_value=1,
            max_value=256,
            value=TIMESFM_DEFAULT_BATCH_SIZE,
            step=4,
            disabled=(engine_mode in ("Existing Engine (Default)", "Calibrated Candidate")),
        )
        run_rolling_backtest = st.checkbox(
            "Run Rolling-Origin Backtest Comparison (Existing vs TimesFM 2.5)",
            value=False,
            disabled=(engine_mode in ("Existing Engine (Default)", "Calibrated Candidate")),
            help="Performs leak-free rolling-origin backtesting across calendar tags, Ramadan phases, brands, warehouses, and months.",
        )

    st.markdown("### 4-Phase Ramadan & Idul Fitri Seasonal Calendar (`BR-07`, `BR-08`)")
    st.caption(
        "When `Double Day` or `Payday` falls inside a Ramadan phase, campaign uplift multiplies "
        "on top of the Ramadan-Adjusted Base rather than a Normal Day baseline."
    )
    dates = pd.to_datetime(df_active["date"], errors="coerce").dropna()
    if dates.empty:
        st.error("No valid historical dates.")
        return
    required_years = list(range(dates.min().year, (dates.max() + pd.Timedelta(days=int(horizon_days))).year + 1))
    mode = st.radio("Seasonal Calendar Mode", ["Automatic Ramadan Calendar", "Manual Configuration"], horizontal=True)
    if mode == "Automatic Ramadan Calendar":
        edited_cal = render_auto_ramadan_calendar(required_years)
    else:
        render_seasonal_calendar_section()
        edited_cal = st.session_state.get("seasonal_calendar_df", _get_empty_seasonal_calendar())
    if st.session_state.get("forecast_calendar_mode") != mode:
        _clear_forecast_results()
        st.session_state["forecast_calendar_mode"] = mode

    with st.expander("Advisory Open-Source Market Benchmark Assistant (`BR-09`)", expanded=False):
        st.caption(
            "Strictly advisory open-source macro references. Values do NOT auto-overwrite your forecast; "
            "apply desired adjustments explicitly in `manual_uplift_adj_pct` above."
        )
        st.dataframe(get_advisory_market_benchmarks(), width="stretch")

    from src.services.forecast_registry import signature, metadata
    from src.services.forecast_state import publish_forecast
    with st.expander("Calibrated Candidate — independent backtest"):
        from src.business_logic.calibrated_forecaster import run_candidate, metrics
        window = st.selectbox("Candidate normal-day window", [60, 90, 120], index=1)
        config = dict(horizon=int(horizon_days), payday_start=int(payday_start), payday_end=int(payday_end), engine=engine_mode, window=window, training_window=training_window, recency=float(recency_weight), calendar_hash=signature(edited_cal), batch=bool(batch_by_warehouse), context=int(timesfm_context_length), timesfm_batch=int(timesfm_batch_size), rolling=bool(run_rolling_backtest))
        sig = signature(config, df_active)
        if st.session_state.get("phase02_config_signature") != sig:
            _clear_forecast_results()
            st.session_state.pop("forecast_metadata", None)
            st.session_state["phase02_config_signature"] = sig
        st.caption("Candidate uses observed rows only. Missing actuals are not assumed zero. Scores are experimental.")
        if st.button("Run Candidate & Compare (6 x 28 days)"):
            with st.spinner("Running independent holdout folds..."):
                try:
                    validate_seasonal_calendar(edited_cal, required_years)
                    candidate, bt, cells = run_candidate(df_active, edited_cal, int(horizon_days), int(payday_start), int(payday_end), window, training_window, float(recency_weight))
                    st.session_state["candidate_result"] = (candidate, bt, cells)
                except ValueError as exc:
                    st.session_state.pop("candidate_result", None)
                    st.error(str(exc))
        if "candidate_result" in st.session_state:
            candidate, bt, cells = st.session_state["candidate_result"]
            st.dataframe(pd.DataFrame([{"Model": k, **metrics(g)} for k,g in bt.groupby("Model")]))
            st.dataframe(pd.DataFrame([{"Model": k[0], "Phase": k[1], "Tag": k[2], **metrics(g)} for k,g in bt.groupby(["Model", "Seasonal_Phase", "Calendar_Tag"])]))
            st.dataframe(cells)
            st.download_button("Download candidate forecast", candidate.daily_forecast.to_csv(index=False), "candidate_forecast.csv", "text/csv")
            st.caption("Independent comparison does not change the active forecast until published.")
            if st.button("Use Candidate as Active Forecast", key="publish_candidate", type="primary"):
                meta = metadata(df_active, {**config, "engine": "Calibrated Candidate"}, candidate.engine_used)
                meta["calculation_version"] = "V3"
                publish_forecast(st.session_state, candidate, meta)
                st.success("Candidate published. Downstream modules will refresh below.")

    if st.button("Run Baseline & Seasonal Forecast Engine", type="primary"):
        with st.spinner("Running forecasting pipeline on active entities..."):
            try:
                validate_seasonal_calendar(edited_cal, required_years if mode == "Automatic Ramadan Calendar" or engine_mode == "Calibrated Candidate" else ())
                if engine_mode == "Calibrated Candidate":
                    if edited_cal.empty:
                        raise ValueError("Configure historical and future seasonal phases before running Candidate.")
                    res, bt, cells = run_candidate(df_active, edited_cal, int(horizon_days), int(payday_start), int(payday_end), window, training_window, float(recency_weight))
                else:
                    res = generate_baseline_and_seasonal_forecast(
                        df_active=df_active,
                        seasonal_calendar_df=edited_cal,
                        horizon_days=int(horizon_days),
                        training_window=training_window,
                        recency_weight=float(recency_weight),
                        payday_start=int(payday_start),
                        payday_end=int(payday_end),
                        batch_by_warehouse=bool(batch_by_warehouse),
                        engine_mode=engine_mode,
                        timesfm_context_length=int(timesfm_context_length),
                        timesfm_batch_size=int(timesfm_batch_size),
                        run_rolling_backtest=bool(run_rolling_backtest),
                    )
            except ValueError as exc:
                st.error(str(exc))
                return
            meta = metadata(df_active, config, res.engine_used)
            meta["calculation_version"] = "V3" if res.engine_used == "Calibrated Candidate" else "Existing / other"
            publish_forecast(st.session_state, res, meta)

    res = st.session_state.get("forecast_output")
    if res is not None:
        # Display TimesFM diagnostics & fallback status if TimesFM was requested
        diag = getattr(res, "timesfm_diagnostics", None)
        if diag is not None and diag.requested:
            if diag.used_fallback:
                st.warning(
                    f"TimesFM 2.5 fallback triggered — Existing Engine remains active. "
                    f"Reason: {diag.fallback_reason}"
                )
            else:
                st.success(
                    f"TimesFM 2.5 ({diag.checkpoint_id}) executed on {diag.device.upper()} | "
                    f"Series: {diag.series_count} | Load: {diag.load_time_sec}s | "
                    f"Inference: {diag.inference_time_sec}s | Active Output: {res.engine_used}"
                )

        k1, k2, k3 = st.columns(3)
        st.caption(f"Active forecast engine: {res.engine_used} | Run ID: {st.session_state.get('forecast_metadata', {}).get('run_id', 'N/A')}")
        st.download_button("Download active forecast CSV", res.daily_forecast.to_csv(index=False), "active_forecast.csv", "text/csv")
        def format_accuracy(value):
            return f"{value:.2f}%" if value is not None and math.isfinite(value) else "N/A"
        k1.metric("Reported WAPE (see validation status)", format_accuracy(res.overall_wape))
        k2.metric("Reported MAPE (see validation status)", format_accuracy(res.overall_mape))
        if any(v is None or not math.isfinite(v) for v in (res.overall_wape, res.overall_mape)):
            st.info("Out-of-sample accuracy is not available for this run. Use Accuracy Lab for development backtesting.")
        k3.metric("Cold-Start Pairs (<30 Days, BR-05)", f"{len(res.cold_start_pairs)}")

        if res.cold_start_pairs:
            st.info(
                f"Active pairs excluded from ML baseline due to <30 actual days (`BR-05`): "
                f"{res.cold_start_pairs}. Add manual projections in Tab 3."
            )

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**Learned Seasonal Phase Multipliers (Active History)**")
            st.dataframe(
                pd.DataFrame(
                    [{"Phase": k, "Multiplier": v} for k, v in res.phase_multipliers.items()]
                ),
                width="stretch",
            )
        with col_m2:
            st.markdown("**Warehouse Backtest Accuracy**")
            st.dataframe(res.warehouse_metrics, width="stretch")

        # Shadow Mode comparison summary
        shadow_df = getattr(res, "shadow_forecast", None)
        if shadow_df is not None and not shadow_df.empty and not res.daily_forecast.empty:
            with st.expander("Shadow Mode Forecast Volume Comparison (Authoritative vs Shadow)", expanded=True):
                auth_daily = (
                    res.daily_forecast.groupby("Date", as_index=False)["Total_Forecast_Orders"]
                    .sum()
                    .rename(columns={"Total_Forecast_Orders": "Authoritative_Orders"})
                )
                shad_daily = (
                    shadow_df.groupby("Date", as_index=False)["Total_Forecast_Orders"]
                    .sum()
                    .rename(columns={"Total_Forecast_Orders": "Shadow_Orders"})
                )
                comp_daily = auth_daily.merge(shad_daily, on="Date", how="outer").fillna(0)
                comp_daily["Diff_Orders"] = comp_daily["Shadow_Orders"] - comp_daily["Authoritative_Orders"]
                st.dataframe(comp_daily, width="stretch")

        # Rolling-Origin Backtest Report
        eval_rep = getattr(res, "evaluation_report", None)
        if eval_rep is not None and not eval_rep.overall_summary.empty:
            with st.expander("Rolling-Origin Backtest Evaluation (Existing vs TimesFM 2.5)", expanded=True):
                st.markdown("**Overall Accuracy & Bias**")
                st.dataframe(eval_rep.overall_summary, width="stretch")

                c_ev1, c_ev2 = st.columns(2)
                with c_ev1:
                    st.markdown("**By Calendar Tag (Normal, Payday, Double Day)**")
                    st.dataframe(eval_rep.calendar_tag_metrics, width="stretch")
                with c_ev2:
                    st.markdown("**By Ramadan Phase**")
                    st.dataframe(eval_rep.ramadan_phase_metrics, width="stretch")

                c_ev3, c_ev4 = st.columns(2)
                with c_ev3:
                    st.markdown("**By Warehouse**")
                    st.dataframe(eval_rep.warehouse_metrics, width="stretch")
                with c_ev4:
                    st.markdown("**By Customer / Brand**")
                    st.dataframe(eval_rep.customer_metrics, width="stretch")

                st.markdown("**Monthly Aggregate Accuracy**")
                st.dataframe(eval_rep.monthly_metrics, width="stretch")
