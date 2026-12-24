import pandas as pd
from src.business_logic.annual_growth import apply_annual_growth

def test_growth():
    d=pd.date_range('2025-01-01','2026-12-31')
    h=pd.DataFrame({'date':d,'brand':'A','Calendar_Tag':'Normal Day','Seasonal_Phase':'Regular Season','total_order':[100 if x.year==2025 else 130 for x in d]})
    origin=pd.Timestamp('2026-12-31')
    f=pd.DataFrame({'brand':['A','A','B'],'date':[origin,origin+pd.Timedelta(days=365),origin+pd.Timedelta(days=365)]})
    r=apply_annual_growth(h,f,['brand'],origin)
    assert r.annual_growth_factor.iloc[0]==1
    assert 1 < r.annual_growth_factor.iloc[1] < 1.3
    assert r.annual_growth_factor.iloc[2]==1
    r2=apply_annual_growth(h[h.date.dt.year==2026],f,['brand'],origin)
    assert (r2.annual_growth_factor==1).all()
