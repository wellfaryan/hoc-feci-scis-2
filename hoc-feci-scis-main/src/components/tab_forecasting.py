
    # ==========================================================
    # Advisory Open-Source Market Benchmark
    # ==========================================================

    with st.expander(
        "Advisory Open-Source Market Benchmark Assistant (`BR-09`)",
        expanded=False,
    ):
        st.caption(
            "Strictly advisory open-source macro references. "
            "Values do NOT auto-overwrite your forecast; "
            "apply desired adjustments explicitly in "
            "`manual_uplift_adj_pct` above."
        )

        st.dataframe(
            get_advisory_market_benchmarks(),
            width="stretch",
        )

    # ==========================================================
    # Calibrated Candidate — Independent Backtest
    # ==========================================================

    with st.expander(
        "Calibrated Candidate — independent backtest",
        expanded=False,
    ):

        from src.business_logic.calibrated_forecaster import (
            run_candidate,
            metrics,
        )

        window = st.selectbox(
            "Candidate normal-day window",
            [60, 90, 120],
            index=1,
        )

        st.caption(
            "Candidate assumes missing rows after launch "
            "are zero on complete extract dates. "
            "Existing engine remains unchanged."
        )

        if st.button(
            "Run Candidate & Compare (6 x 28 days)"
        ):

            st.session_state.pop(
                "candidate_result",
                None,
            )

            with st.spinner(
                "Running independent holdout folds..."
            ):

                try:
                    # Validate seasonal calendar
                    validate_seasonal_calendar(
                        edited_cal
                    )

                    # Validate historical and future coverage
                    validate_ramadan_coverage(
                        seasonal_calendar_df=edited_cal,
                        required_years=[2025, 2026, 2027],
                    )

                    # Execute calibrated candidate
                    candidate, bt, cells = run_candidate(
                        df_active,
                        edited_cal,
                        int(horizon_days),
                        int(payday_start),
                        int(payday_end),
                        window,
                        training_window,
                        float(recency_weight),
                    )

                    st.session_state["candidate_result"] = (
                        candidate,
                        bt,
                        cells,
                    )

                    st.success(
                        "Candidate forecasting and "
                        "backtesting completed."
                    )

                except ValueError as exc:
                    st.error(
                        f"Validation failed: {exc}"
                    )

                except Exception as exc:
                    st.error(
                        f"Candidate execution failed: {exc}"
                    )
                    st.exception(exc)

        if "candidate_result" in st.session_state:

            candidate, bt, cells = (
                st.session_state["candidate_result"]
            )

            if bt is not None and not bt.empty:

                st.markdown(
                    "#### Overall Model Performance"
                )

                st.dataframe(
                    pd.DataFrame([
                        {
                            "Model": k,
                            **metrics(g),
                        }
                        for k, g in bt.groupby("Model")
                    ]),
                    width="stretch",
                )

                st.markdown(
                    "#### Performance by Seasonal Phase "
                    "and Calendar Tag"
                )

                st.dataframe(
                    pd.DataFrame([
                        {
                            "Model": k[0],
                            "Phase": k[1],
                            "Tag": k[2],
                            **metrics(g),
                        }
                        for k, g in bt.groupby([
                            "Model",
                            "Seasonal_Phase",
                            "Calendar_Tag",
                        ])
                    ]),
                    width="stretch",
                )

            else:
                st.warning(
                    "No backtesting results available."
                )

            st.markdown(
                "#### Learned Multiplier Cells"
            )

            st.dataframe(
                cells,
                width="stretch",
            )

            st.download_button(
                label="Download candidate forecast",
                data=candidate.daily_forecast.to_csv(
                    index=False
                ),
                file_name="candidate_forecast.csv",
                mime="text/csv",
            )

            st.caption(
                "Candidate comparison is diagnostic only; "
                "no automatic replacement of downstream "
                "forecast from this button."
            )

    # ==========================================================
    # Main Forecasting Pipeline
    # ==========================================================

    if st.button(
        "Run Baseline & Seasonal Forecast Engine",
        type="primary",
    ):

        with st.spinner(
            "Running forecasting pipeline "
            "on active entities..."
        ):

            try:
                # Step 1: Validate seasonal calendar
                validate_seasonal_calendar(
                    edited_cal
                )

                # Step 2: Validate Ramadan coverage
                validate_ramadan_coverage(
                    seasonal_calendar_df=edited_cal,
                    required_years=[2025, 2026, 2027],
                )

                # Step 3: Execute forecasting pipeline
                res = generate_baseline_and_seasonal_forecast(
                    df_active=df_active,
                    seasonal_calendar_df=edited_cal,
                    horizon_days=int(horizon_days),
                    training_window=training_window,
                    recency_weight=float(recency_weight),
                    payday_start=int(payday_start),
                    payday_end=int(payday_end),
                    batch_by_warehouse=bool(
                        batch_by_warehouse
                    ),
                    engine_mode=engine_mode,
                    timesfm_context_length=int(
                        timesfm_context_length
                    ),
                    timesfm_batch_size=int(
                        timesfm_batch_size
                    ),
                    run_rolling_backtest=bool(
                        run_rolling_backtest
                    ),
                )

                # Step 4: Store forecast result
                st.session_state["forecast_output"] = res

                st.success(
                    "Baseline and seasonal forecasting "
                    "completed successfully."
                )

            except ValueError as exc:
                st.error(
                    f"Forecast validation failed: {exc}"
                )

            except Exception as exc:
                st.error(
                    f"Forecast execution failed: {exc}"
                )
                st.exception(exc)
