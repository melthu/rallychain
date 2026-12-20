import os, sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
os.environ.setdefault('RALLYCHAIN_DATA',os.path.expanduser('~/data/coachai-projects'))
from rallychain.data import load_strokes, WOMEN
from rallychain.splits import test_matches
import pandas as pd, numpy as np
d=load_strokes(os.environ['RALLYCHAIN_DATA'])
tm=test_matches(); print('all',d.match.nunique(), 'test in data', len(tm & set(d.match)))
d=d[~d.match.isin(tm)].copy()
print('dev matches',d.match.nunique(),'strokes',len(d),'rallies',d.rally_id.nunique())
d.to_pickle('dev.pkl')
print(d.columns.tolist())
print(d.hitter.value_counts().to_string())
