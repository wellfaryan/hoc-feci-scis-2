import streamlit as st
from src.business_logic.backtesting_engine import rolling_origin
from src.business_logic.accuracy_metrics import report_levels
from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast
from src.business_logic.calibrated_forecaster import _fit_predict


def render_tab_accuracy():
    st.subheader('Accuracy Lab — development folds')
    st.warning('Experimental: current lifecycle and extract completeness are not verified as of each origin. Final 28 days reserved; no production approval.')
    hist=st.session_state.get('raw_hist_df'); cal=st.session_state.get('seasonal_calendar_df')
    if hist is None or hist.empty:
        st.info('Upload historical data first.'); return
    if st.button('Run independent development comparison'):
        for name in ['Existing','Candidate']:
            def predict(train,days):
                if name=='Existing': return generate_baseline_and_seasonal_forecast(train,cal,horizon_days=days,payday_start=25,payday_end=27).daily_forecast
                return _fit_predict(train,cal,days,25,27)[0]
            try:
                with st.spinner(name): result=rolling_origin(hist,predict,cal)
                st.write(name); st.dataframe(report_levels(result)); st.download_button('Download '+name,result.to_csv(index=False),name+'.csv')
            except ValueError as exc: st.error(str(exc))
