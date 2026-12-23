"""Explicit approved aliases only; no fuzzy matching or order duplication."""
import pandas as pd


def apply_mapping(hist, master):
    h=hist.copy(); h['date']=pd.to_datetime(h.date).dt.normalize()
    m=master.copy(); required={'warehouse','alias','brand_id','effective_start','effective_end','approved'}
    if not required.issubset(m): raise ValueError('Missing mapping fields: '+str(required-set(m)))
    m=m[m.approved.astype(str).str.lower().isin(['true','1','yes'])].copy()
    m['effective_start']=pd.to_datetime(m.effective_start,errors='raise'); m['effective_end']=pd.to_datetime(m.effective_end,errors='raise')
    if m.effective_start.isna().any() or (m.effective_end<m.effective_start).any() or m.brand_id.isna().any(): raise ValueError('Invalid mapping')
    h['row_id']=range(len(h)); j=h.merge(m,left_on=['warehouse','brand'],right_on=['warehouse','alias'],how='left')
    j=j[(j.date>=j.effective_start)&(j.effective_end.isna()|(j.date<=j.effective_end))]
    if j.row_id.duplicated().any(): raise ValueError('Overlapping approved mappings')
    h['canonical']=h.row_id.map(j.set_index('row_id').brand_id)
    unmatched=h[h.canonical.isna()].groupby(['warehouse','brand'],as_index=False).total_order.sum()
    h['brand']=h.canonical.fillna(h.brand)
    return h.drop(columns=['row_id','canonical']),unmatched
