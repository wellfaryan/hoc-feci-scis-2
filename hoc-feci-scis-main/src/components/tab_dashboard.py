from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from src.services.forecast_state import synchronized, active_run_id

from src.services.excel_exporter import build_7_tab_excel_workbook


def render_tab_dashboard() -> None:
    st.subheader("5. Executive Dashboard & 7-Tab Excel Export")

    final_df = st.session_state.get("final_forecast_df")
    if not synchronized(st.session_state) or final_df is None or final_df.empty:
        st.warning("Complete Tabs 1–4 first to view the Executive Dashboard and export reports.")
        return

    meta = st.session_state.get("forecast_metadata", {})
    st.caption(f"Engine: {meta.get('engine')} | Version: {meta.get('calculation_version')} | Run ID: {active_run_id(st.session_state)}")
    st.caption("Dashboard filters affect displayed totals and filtered CSV only. Excel contains all entities.")
    f1, f2, f3, f4 = st.columns(4)
    granularity = f1.selectbox("Time Granularity", ["Daily", "Weekly", "Monthly"])
    sel_wh = f2.multiselect("Warehouse", sorted(final_df["Warehouse"].unique()), default=sorted(final_df["Warehouse"].unique()))
    sel_brand = f3.multiselect("Brand", sorted(final_df["Brand"].unique()), default=sorted(final_df["Brand"].unique()))
    sel_ch = f4.multiselect("Channel", sorted(final_df["Channel"].unique()), default=sorted(final_df["Channel"].unique()))

    filtered = final_df[
        (final_df["Warehouse"].isin(sel_wh))
        & (final_df["Brand"].isin(sel_brand))
        & (final_df["Channel"].isin(sel_ch))
    ].copy()

    dates = pd.to_datetime(final_df["Date"])
    start, end = dates.min().date(), dates.max().date()
    period = st.date_input("Forecast date range", value=(start, end), min_value=start, max_value=end)
    if len(period) != 2:
        return
    filtered = filtered[pd.to_datetime(filtered["Date"]).dt.date.between(*period)]
    st.download_button("Download filtered dashboard CSV", filtered.to_csv(index=False), "dashboard_filtered.csv", "text/csv")
    base = st.session_state["forecast_output"].daily_forecast
    mask = base["Warehouse"].isin(sel_wh) & base["Brand"].isin(sel_brand) & base["Channel"].isin(sel_ch) & pd.to_datetime(base["Date"]).dt.date.between(*period)
    source_total = base.loc[mask, "Total_Forecast_Orders"].sum()
    final_total = filtered["Total_Forecast_Orders"].sum()
    st.caption(f"Active forecast: {source_total:,.0f} | Final forecast: {final_total:,.0f} | Scenario difference: {final_total-source_total:,.0f}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Forecast Orders", f"{int(filtered['Total_Forecast_Orders'].sum()):,}")
    k2.metric("Baseline Orders", f"{int(filtered['Baseline_Orders'].sum()):,}")
    k3.metric("Ramadan Seasonal Uplift", f"{int(filtered['Seasonal_Uplift'].sum()):,}")
    k4.metric(
        "Campaign + New Client",
        f"{int(filtered['Campaign_Uplift'].sum() + filtered['New_Client_Orders'].sum()):,}",
    )

    dt = pd.to_datetime(filtered["Date"])
    if granularity == "Weekly":
        filtered["Period"] = dt.dt.strftime("%Y-W%V")
    elif granularity == "Monthly":
        filtered["Period"] = dt.dt.strftime("%Y-%m")
    else:
        filtered["Period"] = dt.dt.strftime("%Y-%m-%d")

    chart_df = (
        filtered.groupby("Period", as_index=False)[
            ["Baseline_Orders", "Seasonal_Uplift", "Campaign_Uplift", "New_Client_Orders"]
        ]
        .sum()
    )
    melted = chart_df.melt(
        id_vars="Period",
        value_vars=["Baseline_Orders", "Seasonal_Uplift", "Campaign_Uplift", "New_Client_Orders"],
        var_name="Component",
        value_name="Orders",
    )
    fig = px.bar(
        melted,
        x="Period",
        y="Orders",
        color="Component",
        title=f"{granularity} Order Forecast Decomposition (Active Entities Only)",
        barmode="stack",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Download 7-Tab Operational Forecast Workbook (`.xlsx`)")
    forecast_out = st.session_state.get("forecast_output")
    if st.session_state.get("operations_run_id") != active_run_id(st.session_state):
        st.warning("Operations results are not synchronized; Excel export is unavailable.")
        return
    excel_bytes = build_7_tab_excel_workbook(
        daily_forecast=final_df,
        manpower_plan=st.session_state.get("manpower_plan_df", pd.DataFrame()),
        cogs_dict=st.session_state.get("cogs_dict", {}),
        courier_alloc=st.session_state.get("courier_alloc_df", pd.DataFrame()),
        non_active_audit=st.session_state.get("non_active_audit_df", pd.DataFrame()),
        status_df=st.session_state.get("status_df", pd.DataFrame()),
        scenarios_df=st.session_state.get("applied_scenarios_df", pd.DataFrame()),
        seasonal_cal_df=st.session_state.get("seasonal_calendar_df", pd.DataFrame()),
        manpower_params_df=st.session_state.get("manpower_params_df", pd.DataFrame()),
        cogs_params_df=st.session_state.get("cogs_params_df", pd.DataFrame()),
        wape=forecast_out.overall_wape if forecast_out else 0.0,
        mape=forecast_out.overall_mape if forecast_out else float("nan"),
        run_metadata=st.session_state.get("forecast_metadata"),
    )

    st.download_button(
        label="Download 7-Tab Operational Forecast (.xlsx)",
        data=excel_bytes,
        file_name="operational_demand_forecast_v1_3.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )