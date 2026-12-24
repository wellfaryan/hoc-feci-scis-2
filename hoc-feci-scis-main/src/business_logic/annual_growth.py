"""Estimate organic growth from matched regular normal-day months only."""
import numpy as np
import pandas as pd


def apply_annual_growth(history, future, keys, origin, min_months=3):
    h = history.loc[(history.date <= origin) & history.Calendar_Tag.eq('Normal Day') & history.Seasonal_Phase.eq('Regular Season')].copy()
    f = future.copy()
    f['annual_growth_rate'] = 0.0
    f['annual_growth_factor'] = 1.0
    if h.empty:
        return f
    h['month'] = h.date.dt.to_period('M')
    # Exclude incomplete boundary months; require observed normal-day support.
    h = h[h.month < origin.to_period('M')]
    m = h.groupby(keys + ['month'], observed=True).total_order.agg(['mean','count']).reset_index()
    m = m[m['count'] >= 10]
    prev = m.copy(); prev['month'] = prev.month + 12
    prev = prev.rename(columns={'mean':'previous','count':'previous_count'})
    pairs = m.merge(prev, on=keys+['month'])
    pairs = pairs[(pairs.previous > 0) & (pairs['mean'] > 0) & (pairs.month >= origin.to_period('M')-12)]
    if pairs.empty:
        return f
    pairs['log_rate'] = np.log(pairs['mean']/pairs.previous)
    rates = pairs.groupby(keys, observed=True).log_rate.agg(['median','count']).reset_index()
    rates['annual_growth_rate'] = np.expm1(rates['median'].clip(np.log(.7),np.log(1.5)) * rates['count']/(rates['count']+3))
    rates.loc[rates['count'] < min_months,'annual_growth_rate'] = 0.0
    f = f.drop(columns='annual_growth_rate').merge(rates[keys+['annual_growth_rate']],on=keys,how='left',validate='many_to_one')
    f['annual_growth_rate'] = f.annual_growth_rate.fillna(0)
    # Recent calibration already anchors demand near origin: project only forward.
    elapsed = (f.date-origin).dt.days.clip(lower=0)/365.25
    f['annual_growth_factor'] = (1+f.annual_growth_rate)**elapsed
    return f
