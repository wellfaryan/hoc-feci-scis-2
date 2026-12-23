import pandas as pd
from src.business_logic.calendar_engine import classify_gregorian_tag,map_ramadan_phases


def calendar_features(dates,cal,start=25,end=27):
    d=pd.DataFrame({'date':pd.to_datetime(dates).dt.normalize()}); dt=d.date.dt
    d['Calendar_Tag']=classify_gregorian_tag(d.date,start,end); d['Seasonal_Phase'],_=map_ramadan_phases(d.date,cal)
    d['is_double_day']=dt.day.eq(dt.month); d['is_payday']=dt.day.between(start,end); d['is_weekend']=dt.dayofweek.ge(5)
    d['is_ramadan']=d.Seasonal_Phase.isin(['Ramadan','Idul Fitri Cut-Off'])
    d['ramadan_campaign_interaction']=d.Seasonal_Phase+' / '+d.Calendar_Tag
    for col in ['days_to_ramadan','days_since_ramadan_start','days_to_eid','days_since_eid']: d[col]=float('nan')
    if cal is not None and not cal.empty:
        for year,g in cal.groupby('year'):
            mask=dt.year.eq(int(year))
            for phase,before,after in [('Ramadan','days_to_ramadan','days_since_ramadan_start'),('Pasca-Ramadan','days_to_eid','days_since_eid')]:
                x=g[g.seasonal_phase.eq(phase)]
                if len(x)==1:
                    delta=(d.loc[mask,'date']-pd.Timestamp(x.start_date.iloc[0])).dt.days
                    d.loc[mask,before]=-delta; d.loc[mask,after]=delta
    return d
