"""
Sensitivity of the design event (ERA5 vs. Casablanca IDF).

Thesis section: 5.2, 6.2
Inputs:  sites_depth.pkl
Outputs: design_sens.csv
Original research script: wb/design_sens.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'wb'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, pandas as pd, rasterio
exec(open(os.path.join(HERE,'04_depth.py')).read().split("rows=[]")[0].replace("g=gpd.read_file","g=gpd.read_file"))
d=pd.read_pickle('sites_depth.pkl')
def idf(t,Tr):
    a,b={10:(5.14,-0.641),20:(5.948,-0.642)}[Tr]; return a*t**b*60
P20=idf(1440,20)*24; P10=idf(1440,10)*24
def scs(P,cn): S=25400/cn-254; Ia=.2*S; return (P-Ia)**2/(P-Ia+S) if P>Ia else 0
C=lambda cn,P: scs(P,cn)/P
print('P24 T10 %.1f T20 %.1f; C20: 80 %.3f 85 %.3f 89 %.3f'%(P10,P20,C(80,P20),C(85,P20),C(89,P20)))
print('Event T10 runoff mm: 80 %.1f 85 %.1f 89 %.1f'%(scs(P10,80),scs(P10,85),scs(P10,89)))
scen=[('fair C (CN 80), n 0.045',80,.045),('poor C (CN 85), n 0.045',85,.045),('poor D (CN 89), n 0.045',89,.045),
      ('poor C (CN 85), n 0.035',85,.035),('poor C (CN 85), n 0.060',85,.060),('fair C (CN 80), n 0.060',80,.060)]
out=[]
for lab,cn,n in scen:
    ratio=C(cn,P20)/C(80,P20)
    ynew=[]
    for x in d.itertuples():
        y1=manning_depth(int(x.r),int(x.c),x.nr_,x.nc_,x.Qp*ratio,x.S,n,z0,valid)
        ynew.append(x.y_orig*y1/x.y_045)
    y=np.array(ynew); adm=d.bank.values-y; hmax=np.floor(np.minimum(adm,2.0)*2)/2
    keep=(hmax>=d.h.values); lower=(~keep)&(hmax>=1); fail=hmax<1
    out.append(dict(scenario=lab,Qp_factor=round(ratio,2),depth_median=round(np.median(y),2),keep=int(keep.sum()),lower=int(lower.sum()),fail=int(fail.sum()),
        V_lower=int(d.V.values[lower].sum()),V_fail=int(d.V.values[fail].sum()),lower_sites=','.join(d.nr.values[lower]),fail_sites=','.join(d.nr.values[fail])))
r=pd.DataFrame(out); print(r.to_string()); r.to_csv('design_sens.csv',index=False)

try:
    ds.close()   # avoids a harmless rasterio warning at interpreter exit
except Exception:
    pass
