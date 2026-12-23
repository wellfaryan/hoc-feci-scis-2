import pandas as pd
import numpy as np
from src.business_logic.ramadan_demand_curve import apply_dynamic_curve
from src.business_logic.adaptive_calibration import apply_recent_calibration

def test_curve():
    cal=pd.DataFrame([dict(start_date='2026-02-01',end_date='2026-02-28',seasonal_phase='Ramadan'),dict(start_date='2027-02-01',end_date='2027-02-28',seasonal_phase='Ramadan')])
    h=pd.DataFrame(dict(date=pd.date_range('2026-02-01',periods=28),warehouse='DM',Seasonal_Phase='Ramadan',Calendar_Tag='Normal Day',expected=100,total_order=np.repeat([60,90,150,100],7)))
    f=h.drop(columns=['expected','total_order']).assign(date=pd.date_range('2027-02-01',periods=28))
    result=apply_dynamic_curve(h,f,cal)
    assert result.curve.iloc[14]>result.curve.iloc[0]
    assert np.isclose(result.curve.mean(),1)
    assert np.isclose(apply_dynamic_curve(h,f.iloc[:1],cal).curve.iloc[0],result.curve.iloc[0])
    assert (apply_dynamic_curve(h.iloc[:0],f,cal).curve==1).all()

def test_growth():
    h=pd.DataFrame(dict(date=pd.date_range('2026-01-01',periods=28),warehouse='DM',Seasonal_Phase='Regular Season',Calendar_Tag='Normal Day',base=100,total_order=120))
    f=pd.DataFrame({'warehouse':['DM','OTHER']})
    r=apply_recent_calibration(h,f,['warehouse'],h.date.max())
    assert 1<r.growth.iloc[0]<1.2
    assert r.growth.iloc[1]==1
