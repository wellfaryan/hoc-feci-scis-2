"""Observed-only evaluation; unknown actuals remain unknown."""
import numpy as np
import pandas as pd


def metrics(frame):
    a = pd.to_numeric(frame.Actual, errors='raise')
    p = pd.to_numeric(frame.Pred, errors='raise')
    eligible = a.notna()
    valid = eligible & p.notna()
    x, y = a[valid], p[valid]
    if (x < 0).any() or (y < 0).any() or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid actual or prediction')
    error = (x-y).abs()
    positive = x > 0
    return dict(WAPE_Pct=100*error.sum()/x.sum() if x.sum()>0 else np.nan,
                MAPE_Pct=100*(error[positive]/x[positive]).mean() if positive.any() else np.nan,
                Bias_Pct=100*(y-x).sum()/x.sum() if x.sum()>0 else np.nan,
                MAE=error.mean(), Coverage_Pct=100*valid.sum()/eligible.sum() if eligible.any() else np.nan,
                Actual_Volume_Coverage_Pct=100*x.sum()/a[eligible].sum() if a[eligible].sum()>0 else np.nan,
                Eligible=int(eligible.sum()), Evaluated=int(valid.sum()), Unknown_Actual=int((~eligible).sum()),
                Zero_Actual=int((x==0).sum()))


def report_levels(frame):
    d=frame.copy(); d['Month']=pd.to_datetime(d.Date).dt.to_period('M').astype(str)
    rows=[]
    for name, keys in {'National':['Date'], 'Warehouse':['Date','Warehouse'], 'Brand':['Date','Brand'],
                       'Brand-Warehouse':['Date','Brand','Warehouse'], 'Monthly':['Month'],
                       'Campaign':['Date','Calendar_Tag','Seasonal_Phase']}.items():
        # Only aggregate complete matched groups; preserve missing predictions as missing.
        observed=d[d.Actual.notna()].copy()
        g=observed.groupby(['Fold']+keys,dropna=False).agg(Actual=('Actual','sum'),Pred=('Pred','sum'),n=('Pred','size'),valid=('Pred','count')).reset_index()
        g.loc[g.n!=g.valid,'Pred']=np.nan
        m=metrics(g); leaf=metrics(d)
        m['Leaf_Coverage_Pct']=leaf['Coverage_Pct']; m['Unknown_Actual']=leaf['Unknown_Actual']
        m['Target_Status']='Experimental' if m['Unknown_Actual'] or not (m['Leaf_Coverage_Pct']==100) else ('Meets metric target' if m['WAPE_Pct']<=5 and m['MAPE_Pct']<=5 else 'Target not demonstrated')
        rows.append({'Level':name,**m})
    return pd.DataFrame(rows)
