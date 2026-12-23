import pandas as pd
import numpy as np
from src.business_logic.accuracy_metrics import metrics
from src.business_logic.calendar_engine import classify_gregorian_tag
from src.business_logic.backtesting_engine import align_predictions
from src.business_logic.customer_mapping import apply_mapping
from src.business_logic.data_quality import readiness


def test_payday():
    assert classify_gregorian_tag(pd.Series(pd.to_datetime(['2026-01-24','2026-01-25','2026-01-27','2026-01-28']))).tolist()==['Normal Day','Payday','Payday','Normal Day']


def test_unknown_and_zero():
    m=metrics(pd.DataFrame({'Actual':[100,0,np.nan,50],'Pred':[90,10,20,np.nan]}))
    assert m['Coverage_Pct']==100*2/3 and m['WAPE_Pct']==20 and m['Unknown_Actual']==1
    assert np.isnan(metrics(pd.DataFrame({'Actual':[0],'Pred':[5]}))['WAPE_Pct'])


def test_mapping_and_readiness():
    h=pd.DataFrame({'warehouse':['W','W'],'brand':['A','A'],'date':pd.to_datetime(['2026-01-01','2026-01-03']),'total_order':[5,7]})
    m=pd.DataFrame({'warehouse':['W'],'alias':['A'],'brand_id':['B'],'effective_start':['2026-01-02'],'effective_end':[None],'approved':[True]})
    out,unmatched=apply_mapping(h,m)
    assert out.brand.tolist()==['A','B'] and out.total_order.sum()==12 and unmatched.total_order.sum()==5
    assert readiness(h).Missing_Days.iloc[0]==1
