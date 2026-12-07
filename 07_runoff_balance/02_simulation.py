"""
Daily runoff and storage simulation 1991-2020 (curve number, ERA5).

Thesis section: 5.2
Inputs:  sites.csv, ERA5
Outputs: functions used by 03
Original research script: wb/sim.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'wb'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, pandas as pd, json
d=pd.read_csv('sites.csv'); n=len(d)
j=json.load(open(IN_CLIMATE+'openmeteo_era5_hourly_precip_1991_2020.json'))
s=pd.Series([x or 0.0 for x in j['hourly']['precipitation']],index=pd.to_datetime(j['hourly']['time']))
P=s.resample('D').sum().values; YEARS=30.0
A_TOT=83.17
def arc3(cn): return cn/(0.427+0.00573*cn)
def scs(P,cn):
    S=25400.0/cn-254.0; Ia=0.2*S; return np.where(P>Ia,(P-Ia)**2/(P-Ia+S),0.0)
ezg=d.ezg_ha.values; V=d.stau_wasser_m3.values.astype(float); Af=d.stau_flaeche_m2.values.astype(float); down=d.down.values
ups=[[u for u in range(n) if down[u]==k] for k in range(n)]
local=np.array([ezg[k]-sum(ezg[u] for u in ups[k]) for k in range(n)])
order=np.argsort(ezg)
def run(cn,wet,ks,mode='tight',tr=24.0,evap=4.0,Vscale=1.0):
    cnu=arc3(cn) if wet else cn
    Q=scs(P,cnu)  # mm per day, uniform
    Vk=V*Vscale
    St=np.zeros(n); take_t=0; inf_t=0; ev_t=0
    for t in range(len(P)):
        out=np.zeros(n)
        if Q[t]>0:
            for k in order:
                inflow=Q[t]*local[k]*10.0+sum(out[u] for u in ups[k])
                room=Vk[k]-St[k]; take=min(inflow,room); St[k]+=take; take_t+=take
                out[k]=inflow-take
                if mode=='leaky' and St[k]>0:
                    a=Af[k]*(St[k]/Vk[k])**(2/3)
                    # mean wetted area during linear drawdown over tr hours ~ 0.6 a
                    loss=min(St[k],(ks/1000*tr+evap/1000*tr/24)*0.6*a)
                    inf_part=loss*ks/1000*tr/(ks/1000*tr+evap/1000*tr/24)
                    inf_t+=inf_part; ev_t+=loss-inf_part
                    out[k]+=St[k]-loss; St[k]=0.0
        if mode=='tight':
            for k in range(n):
                if St[k]>0:
                    a=Af[k]*(St[k]/Vk[k])**(2/3)
                    l=min(St[k],ks/1000*24*a); St[k]-=l; inf_t+=l
                    e=min(St[k],evap/1000*a); St[k]-=e; ev_t+=e
    tot=float(scs(P,cnu).sum())*A_TOT*10.0
    retained=inf_t+ev_t if mode=='leaky' else take_t
    return dict(runoff=tot/YEARS,retained=retained/YEARS,share=100*retained/tot,infil=inf_t/YEARS)
if __name__=='__main__':
    print('sum V',V.sum(),'sum A',Af.sum())
    for lab,cn,wet in [('avg C 80',80,False),('avg D 85',85,False),('wet C',80,True),('wet D',85,True)]:
        r=run(cn,wet,2.3); print(lab,{k:round(v) for k,v in r.items()})
