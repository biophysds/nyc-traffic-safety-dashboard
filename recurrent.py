"""CPU inference for the two saved recurrent models; no model fitting."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
COUNTS=['pedestrian_injuries','cyclist_injuries','motorist_injuries','crashes']

def load_weights(level):
    if level not in ('grid','intersection'): raise ValueError('Unsupported network level.')
    meta=json.loads((ROOT/'inference'/f'{level}.json').read_text())
    with np.load(ROOT/'inference'/f'{level}.npz',allow_pickle=False) as file:
        weights={name:file[name] for name in file.files}
    return meta,weights

def sequence(history, target, meta):
    # Identical count transform and calendar phase to the research notebook.
    required=['period']+COUNTS
    if not set(required).issubset(history.columns): raise ValueError('Expected period and four count columns.')
    d=history[required].copy()
    if not d.period.astype(str).str.fullmatch(r'\d{4}-(0[1-9]|1[0-2])').all(): raise ValueError('Periods must use YYYY-MM.')
    d['period']=pd.PeriodIndex(d.period.astype(str),freq='M')
    if d.period.duplicated().any(): raise ValueError('Duplicate months are not permitted.')
    d=d.sort_values('period')
    if not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])',str(target)):
        raise ValueError('Forecast month must use YYYY-MM.')
    target=pd.Period(target,freq='M')
    if target<=pd.Period(meta['training_end'],freq='M'): raise ValueError('Choose a month after the final training period.')
    if d.empty or d.period.iloc[-1]!=target-1: raise ValueError('The final observed month must immediately precede the forecast month.')
    w=meta['sequence_months'];d=d.tail(w)
    if len(d)!=w or list(d.period)!=list(pd.period_range(end=target-1,periods=w,freq='M')): raise ValueError(f'{w} consecutive historical months are required.')
    vals=d[COUNTS].apply(pd.to_numeric,errors='raise').to_numpy(np.float32)
    if not np.isfinite(vals).all() or (vals<0).any() or (vals!=np.floor(vals)).any(): raise ValueError('Counts must be finite nonnegative integers.')
    if (vals>1e7).any(): raise ValueError('Counts exceed a reasonable input bound.')
    months=d.period.dt.month.to_numpy();cal=np.column_stack([np.sin(2*np.pi*months/12),np.cos(2*np.pi*months/12)]).astype(np.float32)
    target_cal=np.tile(np.array([np.sin(2*np.pi*target.month/12),np.cos(2*np.pi*target.month/12)],dtype=np.float32),(w,1))
    return np.column_stack([np.log1p(vals),cal,target_cal]).astype(np.float32)

def predict(x, meta, weights):
    x=np.asarray(x,dtype=np.float32)
    if x.shape!=(meta['sequence_months'],len(meta['input_features'])): raise ValueError('Unexpected sequence shape.')
    h=np.zeros(meta['hidden'],dtype=np.float32); c=h.copy()
    w=weights
    for row in x:
        a=w['recurrent.weight_ih_l0']@row+w['recurrent.bias_ih_l0']+w['recurrent.weight_hh_l0']@h+w['recurrent.bias_hh_l0']
        if meta['architecture']=='LSTM':
            i,f,g,o=np.split(a,4)
            sig=lambda v:1/(1+np.exp(-np.clip(v,-80,80)))
            c=sig(f)*c+sig(i)*np.tanh(g);h=sig(o)*np.tanh(c)
        elif meta['architecture']=='SimpleRNN': h=np.tanh(a)
        else: raise ValueError('Unsupported saved architecture.')
    raw=np.logaddexp(0,w['output.weight']@h+w['output.bias'])
    pred=raw*np.asarray(meta['scale'],np.float32)*np.asarray(meta['calibration_factors'],np.float32)
    if not np.isfinite(pred).all() or (pred<0).any(): raise ValueError('Invalid output.')
    return pred
