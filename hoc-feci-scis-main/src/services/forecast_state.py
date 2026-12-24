"""Authoritative forecast publication and downstream lineage."""
DOWNSTREAM = ('final_forecast_df','applied_scenarios_df','manpower_plan_df','cogs_dict','courier_alloc_df','final_forecast_run_id','operations_run_id')

def publish_forecast(state, result, meta):
    if result.daily_forecast.empty or not meta.get('run_id'):
        raise ValueError('Nonempty forecast and run ID required.')
    for key in DOWNSTREAM:
        state.pop(key, None)
    state['forecast_output'] = result
    state['forecast_metadata'] = dict(meta)

def active_run_id(state):
    if state.get('forecast_output') is None:
        return None
    return state.get('forecast_metadata', {}).get('run_id')

def synchronized(state):
    run = active_run_id(state)
    return bool(run and state.get('final_forecast_run_id') == run)
