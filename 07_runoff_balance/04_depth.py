"""
Water depth and volume curves of the gabion ponds.

Thesis section: 5.2
Inputs:  dst/*
Outputs: sites_depth.pkl
Original research script: wb/depth.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'wb'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, pandas as pd, geopandas as gpd, rasterio, numba as nb
S=WORK+'dst/'
g=gpd.read_file(S+'gabionen_standorte_v5.gpkg').sort_values('nr').reset_index(drop=True)
ds=rasterio.open(S+'DEM_1m_senkenfrei_v3.tif'); z0=ds.read(1).astype(float); T=ds.transform; valid=z0!=ds.nodata
acc=rasterio.open(S+'flowacc_1m_v3.tif').read(1).astype(float); H,W=z0.shape
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1])
@nb.njit
def manning_depth(r,c,nr_,nc_,Q,S,n,z0,valid):
    H,W=z0.shape; prof_=np.empty(41)
    for t in range(-20,21):
        a=int(round(r+nr_*t)); b=int(round(c+nc_*t))
        prof_[t+20]=z0[a,b] if (0<=a<H and 0<=b<W and valid[a,b]) else 1e9
    zb=prof_[20]
    for t in range(18,23):
        if prof_[t]<zb: zb=prof_[t]
    lo=0.0; hi=6.0
    for it in range(40):
        y=0.5*(lo+hi); area=0.0; per=0.0; l=20
        while l>0 and prof_[l-1]<zb+y: l-=1
        rg=20
        while rg<40 and prof_[rg+1]<zb+y: rg+=1
        for t in range(l,rg+1):
            d=zb+y-prof_[t]
            if d>0: area+=d; per+=1.0
        for t in range(l,rg):
            per+=abs(min(prof_[t],zb+y)-min(prof_[t+1],zb+y))
        if area<=0: lo=y; continue
        q=area*(area/max(per,1e-6))**(2.0/3.0)*np.sqrt(S)/n
        if q>Q: hi=y
        else: lo=y
    return 0.5*(lo+hi)
# flow direction at site: average direction of 10-cell path down/up via acc gradient -> use D8 on filled DEM
zp=np.pad(np.where(valid,z0,np.inf),1,constant_values=np.inf); best=np.full((H,W),-1); bs=np.zeros((H,W))
for k in range(8):
    zn=zp[1+DR[k]:1+DR[k]+H,1+DC[k]:1+DC[k]+W]; s=(z0-zn)/np.hypot(DR[k],DC[k]); s[~np.isfinite(s)]=-1; m=s>bs; best[m]=k; bs[m]=s[m]
rows=[]
for _,r in g.iterrows():
    c,rw=~T*(r.geometry.x,r.geometry.y); c,rw=int(c),int(rw)
    w=acc[rw-3:rw+4,c-3:c+4]; i=np.unravel_index(w.argmax(),w.shape); rw,c=rw-3+i[0],c-3+i[1]
    # direction over 10 cells downstream
    a,b=rw,c
    for _ in range(10):
        k=best[a,b]
        if k<0: break
        a,b=a+DR[k],b+DC[k]
    dr,dc=a-rw,b-c; L=np.hypot(dr,dc) or 1; nr_,nc_=-dc/L,dr/L
    sl=max(r.sohlgef_lokal_pct,0.5)/100
    rows.append(dict(nr=r.nr,r=rw,c=c,nr_=nr_,nc_=nc_,S=sl,Qp=r.qp_t20_m3s,y_orig=r.fliesstiefe_t20_m,bank=r.uferhoehe_m,h=r.bauhoehe_m,V=r.stau_wasser_m3,cat=r.kategorie))
d=pd.DataFrame(rows)
d['y_045']=[manning_depth(int(x.r),int(x.c),x.nr_,x.nc_,x.Qp,x.S,0.045,z0,valid) for x in d.itertuples()]
print(d[['nr','Qp','y_orig','y_045','bank','h']].round(2).to_string()); print('mean abs diff',(d.y_045-d.y_orig).abs().mean())
d.to_pickle('sites_depth.pkl')

try:
    ds.close()   # avoids a harmless rasterio warning at interpreter exit
except Exception:
    pass
