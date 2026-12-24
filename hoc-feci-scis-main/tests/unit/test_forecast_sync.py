from types import SimpleNamespace
import pandas as pd
from src.services.forecast_state import publish_forecast, synchronized

def test_publish_invalidates_downstream():
    state = {'final_forecast_run_id':'old','final_forecast_df':1,'operations_run_id':'old'}
    result = SimpleNamespace(daily_forecast=pd.DataFrame({'orders':[10]}))
    publish_forecast(state,result,{'run_id':'new'})
    assert state['forecast_output'] is result
    assert 'final_forecast_df' not in state
    assert not synchronized(state)
    state['final_forecast_run_id']='new'
    assert synchronized(state)
