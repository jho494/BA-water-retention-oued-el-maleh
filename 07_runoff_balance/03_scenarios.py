"""
Scenario runs (curve number, antecedent moisture).

Thesis section: 5.2, Table 8
Inputs:  sites.csv
Outputs: wb_results.csv
Original research script: wb/runs.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'wb'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
from importlib import import_module; globals().update(vars(import_module('02_simulation')))
import itertools
rows=[]
for lab,cn,wet in [('Average conditions, poor, soil group C (CN 85)',85,False),('Average conditions, poor, soil group D (CN 89)',89,False),('Wet conditions, poor, soil group C',85,True),('Wet conditions, poor, soil group D',89,True),('Average conditions, fair, soil group C (CN 80)',80,False),('Wet conditions, fair, soil group C',80,True)]:
    t=run(cn,wet,2.3)
    l24=run(cn,wet,2.3,'leaky',24); l6=run(cn,wet,2.3,'leaky',6)
    rows.append(dict(case=lab,runoff=t['runoff'],tight_ret=t['retained'],tight_share=t['share'],tight_inf=t['infil'],leaky24_ret=l24['retained'],leaky24_share=l24['share'],leaky24_inf=l24['infil'],leaky6_ret=l6['retained'],leaky6_share=l6['share'],leaky6_inf=l6['infil']))
df=pd.DataFrame(rows); pd.set_option('display.width',250); print(df.round(0).to_string()); df.to_csv('wb_results.csv',index=False)
# infiltration-rate sensitivity for poor C avg, tight
for ks in (0.6,4.3):
    print('ks',ks,{k:round(v) for k,v in run(85,False,ks).items()}, 'wet',{k:round(v) for k,v in run(85,True,ks).items()})
# annual runoff mm
for cn in (80,85,89):
    for wet in (False,True):
        cnu=arc3(cn) if wet else cn
        print('CN',cn,'wet' if wet else 'avg','annual runoff mm %.1f'%(scs(P,cnu).sum()/30), 'share %.1f%%'%(100*scs(P,cnu).sum()/P.sum()))
print('mean annual P', P.sum()/30)
