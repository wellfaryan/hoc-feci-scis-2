import pandas as pd


def readiness(hist):
    rows=[]
    for wh,g in hist.groupby('warehouse'):
        dates=pd.DatetimeIndex(pd.to_datetime(g.date).dt.normalize().unique()).sort_values()
        expected=pd.date_range(dates.min(),dates.max()); missing=expected.difference(dates)
        rows.append(dict(Warehouse=wh,First_Observed=dates.min(),Last_Observed=dates.max(),Missing_Days=len(missing),Observed_Date_Coverage=100*len(dates)/len(expected),Completeness='Unverified'))
    return pd.DataFrame(rows)
