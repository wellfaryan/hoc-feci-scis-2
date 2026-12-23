"""Shared rolling-origin evaluator. No training on holdout observations."""
import pandas as pd
from src.business_logic.calendar_engine import classify_gregorian_tag, map_ramadan_phases
KEY=['Date','Warehouse','Brand','Channel']


def align_predictions(actual, forecast):
    return actual[KEY+['Actual']].merge(forecast[KEY+['Total_Forecast_Orders']].rename(columns={'Total_Forecast_Orders':'Pred'}),on=KEY,how='outer',validate='one_to_one')


def rolling_origin(hist, predict, cal, folds=6, days=28, payday_start=25, payday_end=27, final_holdout_days=28):
    h=hist.copy(); h.date=pd.to_datetime(h.date).dt.normalize(); last=h.date.max()-pd.Timedelta(days=final_holdout_days)
    results=[]
    for k in range(folds,0,-1):
        origin=last-pd.Timedelta(days=k*days)
        train=h[h.date<=origin].copy(); test=h[(h.date>origin)&(h.date<=origin+pd.Timedelta(days=days))]
        if train.empty or test.empty or (origin-train.date.min()).days<90 or train.date.max()!=origin: continue
        actual=test.groupby(['date','warehouse','brand','channel'],as_index=False).total_order.sum(); actual.columns=KEY+['Actual']
        pred=predict(train,days)
        if not pd.to_datetime(pred.Date).between(origin+pd.Timedelta(days=1),origin+pd.Timedelta(days=days)).all(): raise ValueError('Forecast outside holdout')
        q=align_predictions(actual,pred); q['Fold']=k; q['Origin']=origin
        q['Calendar_Tag']=classify_gregorian_tag(q.Date,payday_start,payday_end); q['Seasonal_Phase'],_=map_ramadan_phases(q.Date,cal)
        results.append(q)
    if not results: raise ValueError('Insufficient history for rolling validation')
    return pd.concat(results,ignore_index=True)
