"""Lightweight, training-only seasonal shape estimation."""
import numpy as np
import pandas as pd

REG = 'Regular Season'

def add_phase_position(frame, calendar):
    out = frame.copy()
    out['phase_bin'] = -1
    if calendar is None or calendar.empty:
        return out
    for row in calendar.itertuples(index=False):
        a, b = pd.Timestamp(row.start_date), pd.Timestamp(row.end_date)
        mask = out.date.between(a, b) & out.Seasonal_Phase.eq(row.seasonal_phase)
        duration = (b-a).days + 1
        if duration <= 0:
            raise ValueError('Invalid seasonal phase duration')
        out.loc[mask, 'phase_bin'] = np.minimum(3, ((out.loc[mask,'date']-a).dt.days * 4 // duration)).astype(int)
    return out


def apply_dynamic_curve(history, future, calendar, shrink=7.0):
    """Learn normal-day shape, transfer to campaign days, normalize across phase calendar days.

    Shrink warehouse shape toward neutral using distinct historical dates.
    No future actuals or campaign spikes enter shape estimation.
    """
    h = add_phase_position(history, calendar)
    f = add_phase_position(future, calendar)
    h = h[(h.phase_bin >= 0) & h.Calendar_Tag.eq('Normal Day') & (h.expected > 0)].copy()
    keys = ['warehouse','Seasonal_Phase']
    h['year'] = h.date.dt.year
    # Normalize within each historical year to avoid mixing annual growth with shape.
    annual = h.groupby(keys+['year'], observed=True)[['total_order','expected']].transform('sum')
    h['shape_expected'] = h.expected * (annual.total_order / annual.expected)
    h = h[h.shape_expected > 0]
    stats = h.groupby(keys+['phase_bin'], observed=True).agg(a=('total_order','sum'), e=('shape_expected','sum'), n=('date','nunique')).reset_index()
    stats['curve'] = ((stats.a/stats.e)*stats.n + shrink)/(stats.n+shrink)
    stats['curve'] = stats.curve.clip(0.5, 2.0)
    f = f.merge(stats[keys+['phase_bin','curve']], on=keys+['phase_bin'], how='left', sort=False)
    f['curve'] = f.curve.fillna(1.0)
    # Normalize against the complete configured phase, not the requested forecast slice.
    norms = []
    if calendar is not None and not calendar.empty:
        for row in calendar.itertuples(index=False):
            a,b = pd.Timestamp(row.start_date),pd.Timestamp(row.end_date)
            dates = pd.date_range(a,b)
            bins = np.minimum(3, np.arange(len(dates))*4//len(dates))
            weights = pd.Series(bins).value_counts(normalize=True)
            s = stats[stats.Seasonal_Phase.eq(row.seasonal_phase)]
            for wh,g in s.groupby('warehouse'):
                lookup = g.set_index('phase_bin').curve
                norm = sum(float(w)*float(lookup.get(i,1.0)) for i,w in weights.items())
                norms.append((wh,a,b,row.seasonal_phase,norm))
    for wh,a,b,phase,norm in norms:
        mask = f.warehouse.eq(wh)&f.date.between(a,b)&f.Seasonal_Phase.eq(phase)
        f.loc[mask,'curve'] /= norm
    return f
