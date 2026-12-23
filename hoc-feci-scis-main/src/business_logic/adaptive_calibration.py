"""Conservative recent normal-day drift, relative to the existing baseline."""
import numpy as np

def apply_recent_calibration(history, future, keys, last, days=28, shrink=14):
    h = history[(history.date > last - __import__('pandas').Timedelta(days=days)) & history.Calendar_Tag.eq('Normal Day') & history.Seasonal_Phase.eq('Regular Season')].copy()
    h['current_expected'] = h['base']
    s = h.groupby(keys, observed=True).agg(a=('total_order','sum'), e=('current_expected','sum'), n=('date','nunique')).reset_index()
    s['growth'] = np.where(s.e>0, (s.a/s.e.replace(0,np.nan)*s.n+shrink)/(s.n+shrink),1.0)
    s['growth'] = s.growth.fillna(1).clip(.8,1.25)
    f = future.merge(s[keys+['growth']],on=keys,how='left',sort=False)
    f['growth'] = f.growth.fillna(1.0)
    return f
