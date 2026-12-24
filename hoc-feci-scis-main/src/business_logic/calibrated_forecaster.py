"""Candidate statistical engine; preserves existing output schema and governance input."""
from dataclasses import replace
from src.business_logic.ramadan_demand_curve import apply_dynamic_curve
from src.business_logic.adaptive_calibration import apply_recent_calibration
from src.business_logic.annual_growth import apply_annual_growth
import numpy as np
import pandas as pd
from src.business_logic.calendar_engine import classify_gregorian_tag, map_ramadan_phases
from src.business_logic.forecaster import ForecastOutput, generate_baseline_and_seasonal_forecast, _apply_seasonal_and_calendar_layers
from src.config.settings import COLD_START_MIN_DAYS

KEY = ['warehouse','brand','channel']
OUTKEY = ['Date','Warehouse','Brand','Channel']
REG = 'Regular Season'

def _calendar(d, cal, start, end):
    d = d.copy()
    d['Calendar_Tag'] = classify_gregorian_tag(d.date,start,end)
    d['Seasonal_Phase'], d['adj'] = map_ramadan_phases(d.date,cal)
    d['adj'] = d.adj.fillna(0)
    d['dow'] = d.date.dt.dayofweek
    d['event_id'] = np.where(d.Calendar_Tag.eq('Double Day'),d.date.dt.month,0)
    return d

def _fit_predict(hist, cal, horizon, start, end, window=90, shrink=10):
    h = hist.groupby(['date']+KEY,as_index=False,observed=True).total_order.sum()
    last = h.date.max()
    counts = h.groupby(KEY[:2],observed=True).date.nunique()
    eligible = counts[counts>=COLD_START_MIN_DAYS].reset_index()[KEY[:2]]
    h = h.merge(eligible,on=KEY[:2]); cold = list(counts[counts<COLD_START_MIN_DAYS].index)
    if h.empty: raise ValueError('No eligible series')
    # Only fill dates after first observation; assumes complete daily extract.
    first = h.groupby(KEY,as_index=False).date.min().rename(columns={'date':'first'})
    h = _calendar(h,cal,start,end)
    normal = h[h.Calendar_Tag.eq('Normal Day') & h.Seasonal_Phase.eq(REG)]
    recent = normal[normal.date>last-pd.Timedelta(days=window)]
    # Series mean fallback, then weekday shrinkage toward series mean.
    allmean = normal.groupby(KEY).total_order.mean().rename('old')
    rmean = recent.groupby(KEY).total_order.mean().rename('recent')
    level = first[KEY].merge(allmean.reset_index(),on=KEY,how='left').merge(rmean.reset_index(),on=KEY,how='left')
    fallback = h.groupby(KEY).total_order.mean().rename('fallback').reset_index()
    level = level.merge(fallback,on=KEY); level['level'] = level.recent.fillna(level.old).fillna(level.fallback)
    weekday = recent.groupby(KEY+['dow']).total_order.agg(['sum','count']).reset_index()
    base = level[KEY+['level']].merge(pd.DataFrame({'dow':range(7)}),how='cross').merge(weekday,on=KEY+['dow'],how='left')
    base['base'] = (base['sum'].fillna(0)+7*base.level)/(base['count'].fillna(0)+7)
    # Historical ratios use year-specific normal-day levels to avoid mixing growth with event effects.
    h['year'] = h.date.dt.year; normal = h[h.Calendar_Tag.eq('Normal Day') & h.Seasonal_Phase.eq(REG)]
    yr = normal.groupby(KEY+['year']).total_order.mean().rename('yrbase').reset_index()
    h = h.merge(yr,on=KEY+['year'],how='left').merge(base[KEY+['dow','base','level']],on=KEY+['dow'])
    h['expected'] = h.yrbase * np.where(h.level>0,h.base/h.level,1)
    h = h[h.expected>0].copy(); h['ratio'] = h.total_order/h.expected
    # Estimate joint cells directly, with pooled fallback and shrinkage.
    def factors(group, cols, name):
        a = group.groupby(cols,observed=True).agg(actual=('total_order','sum'),expected=('expected','sum'),n=('date','size')).reset_index()
        a[name] = a.actual/a.expected
        return a[cols+[name,'n']]
    cells=['Seasonal_Phase','Calendar_Tag']
    pooled=factors(h,cells,'pool')
    local=factors(h,KEY+cells,'local')
    specific=factors(h[h.event_id>0],KEY+cells+['event_id'],'specific')
    f=first[KEY].merge(pd.DataFrame({'date':pd.date_range(last+pd.Timedelta(days=1),periods=horizon)}),how='cross')
    f=_calendar(f,cal,start,end).merge(base[KEY+['dow','base']],on=KEY+['dow'])
    # Missing joint cells fall back to regular event x normal seasonal factor.
    pe=pooled[pooled.Seasonal_Phase.eq(REG)].set_index('Calendar_Tag').pool
    ps=pooled[pooled.Calendar_Tag.eq('Normal Day')].set_index('Seasonal_Phase').pool
    f['regular_event']=f.Calendar_Tag.map(pe).fillna(1)
    f['prior']=f.regular_event*f.Seasonal_Phase.map(ps).fillna(1)
    f=f.merge(pooled[cells+['pool']],on=cells,how='left').merge(local,on=KEY+cells,how='left')
    f['pool']=f.pool.fillna(f.prior); n=f.n.fillna(0)
    f['joint']=(n*f.local.fillna(f.pool)+shrink*f.pool)/(n+shrink)
    f=f.drop(columns='n').merge(specific,on=KEY+cells+['event_id'],how='left'); n=f.n.fillna(0)
    f['joint']=(n*f.specific.fillna(f.joint)+shrink*f.joint)/(n+shrink)
    # Separate regular event and Ramadan contribution for downstream accounting.
    reglocal=local[local.Seasonal_Phase.eq(REG)].drop(columns='Seasonal_Phase').rename(columns={'local':'rl','n':'rn'})
    f=f.merge(reglocal,on=KEY+['Calendar_Tag'],how='left'); n=f.rn.fillna(0)
    f['event_mult']=(n*f.rl.fillna(f.regular_event)+shrink*f.regular_event)/(n+shrink)
    f.loc[f.Seasonal_Phase.eq(REG),'event_mult']=f.loc[f.Seasonal_Phase.eq(REG),'joint']
    f.loc[f.Calendar_Tag.eq('Normal Day'),'event_mult']=1
    f.loc[f.Seasonal_Phase.eq(REG)&f.Calendar_Tag.eq('Normal Day'),'joint']=1
    f['event_mult']=f.event_mult.clip(lower=1e-6)
    f = apply_dynamic_curve(h, f, cal)
    f = apply_recent_calibration(h, f, KEY, last)
    f = apply_annual_growth(h, f, KEY, last)
    f['base'] = f.base * f.growth * f.annual_growth_factor
    f['seasonal_index']=f.joint/f.event_mult*f.curve*(1+f.adj).clip(lower=0)
    f=f.rename(columns={'date':'Date'})
    cols=OUTKEY+['Seasonal_Phase','Calendar_Tag','Baseline_Orders','Seasonal_Uplift','Campaign_Uplift','New_Client_Orders','Total_Forecast_Orders']
    out=_apply_seasonal_and_calendar_layers(f,f.base,cols)
    return out,cold,ps.to_dict(),pe.to_dict(),pooled

def metrics(d):
    from src.business_logic.accuracy_metrics import metrics as score
    return score(d)

def compare_backtest(hist,cal,start,end,window=90,folds=6,days=28,training_window='24-Month Recency Weighted',recency_weight=3.0):
    hist=hist.copy(); hist.date=pd.to_datetime(hist.date).dt.normalize(); last=hist.date.max(); frames=[]
    for k in range(folds,0,-1):
        cutoff=last-pd.Timedelta(days=k*days); train=hist[hist.date<=cutoff]; test=hist[(hist.date>cutoff)&(hist.date<=cutoff+pd.Timedelta(days=days))]
        if train.empty or test.empty or (cutoff-train.date.min()).days<90: continue
        old=generate_baseline_and_seasonal_forecast(train,cal,horizon_days=days,payday_start=start,payday_end=end,training_window=training_window,recency_weight=recency_weight).daily_forecast
        new,*_= _fit_predict(train,cal,days,start,end,window)
        actual=test.groupby(['date']+KEY,as_index=False).total_order.sum(); actual.columns=OUTKEY+['Actual']
        from src.business_logic.backtesting_engine import align_predictions
        for name, pred in [('old', old), ('new', new)]:
            q = align_predictions(actual, pred)
            q['Fold'] = k
            q['Model'] = name
            q['Seasonal_Phase'], _ = map_ramadan_phases(q.Date, cal)
            q['Calendar_Tag'] = classify_gregorian_tag(q.Date, start, end)
            frames.append(q)
    if not frames: raise ValueError('Insufficient history for backtest')
    return pd.concat(frames,ignore_index=True)

def run_candidate(hist,cal,horizon,start,end,window=90,training_window='24-Month Recency Weighted',recency_weight=3.0):
    hist=hist.copy(); hist.date=pd.to_datetime(hist.date).dt.normalize()
    out,cold,phase,event,cells=_fit_predict(hist,cal,horizon,start,end,window)
    bt=compare_backtest(hist,cal,start,end,window,training_window=training_window,recency_weight=recency_weight)
    new=bt[bt.Model.eq('new')]; m=metrics(new)
    wh=pd.DataFrame([{'Warehouse':k,**metrics(g)} for k,g in new.groupby('Warehouse')])
    result=ForecastOutput(out,m['WAPE_Pct'],m['MAPE_Pct'],wh,cold,{REG:1.,**phase},{'Normal Day':1.,**event},engine_used='Calibrated Candidate')
    return result,bt,cells
