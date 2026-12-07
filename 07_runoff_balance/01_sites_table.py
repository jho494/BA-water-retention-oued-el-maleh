"""
Contributing area and storage of each gabion site for the water balance.

Thesis section: 5.2
Inputs:  dst/*
Outputs: sites.csv
Original research script: wb/wb.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'wb'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, pandas as pd, geopandas as gpd, rasterio, json
S=WORK+'dst/'
g=gpd.read_file(S+'gabionen_standorte_v5.gpkg').sort_values('nr').reset_index(drop=True)
ds=rasterio.open(S+'DEM_1m_senkenfrei_v3.tif'); z=ds.read(1).astype(float); T=ds.transform; valid=z!=ds.nodata; H,W=z.shape
acc=rasterio.open(S+'flowacc_1m_v3.tif').read(1).astype(float)
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1]); DD=np.sqrt(DR**2+DC**2)
zp=np.pad(np.where(valid,z,np.inf),1,constant_values=np.inf); best=np.full((H,W),-1); bs=np.zeros((H,W))
for k in range(8):
    zn=zp[1+DR[k]:1+DR[k]+H,1+DC[k]:1+DC[k]+W]; s=(z-zn)/DD[k]; s[~np.isfinite(s)]=-1; m=s>bs; best[m]=k; bs[m]=s[m]
best[~valid]=-1
# snap each site to max-acc cell within 3 m
cells=[]
for _,r in g.iterrows():
    c,rw=~T*(r.geometry.x,r.geometry.y); c,rw=int(c),int(rw)
    w=acc[rw-3:rw+4,c-3:c+4]; i=np.unravel_index(w.argmax(),w.shape); cells.append((rw-3+i[0],c-3+i[1]))
pos={cl:k for k,cl in enumerate(cells)}
down=[-1]*len(cells)
for k,(r,c) in enumerate(cells):
    for _ in range(5000):
        kk=best[r,c]
        if kk<0: break
        r,c=r+DR[kk],c+DC[kk]
        if (r,c) in pos: down[k]=pos[(r,c)]; break
g['ezg_acc']=[acc[c]/1e4 for c in cells]; g['down']=down
print(g[['nr','ezg_ha','ezg_acc','down','stau_wasser_m3','stau_flaeche_m2','bauhoehe_m']].to_string())
g.drop(columns='geometry').to_csv('sites.csv',index=False)
