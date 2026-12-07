"""
Contributing area and flow distance of the channel heads mapped on the
orthophoto.

Thesis section: 4.2.2, Appendix 8.9
Inputs:  gerinnekoepfe.gpkg (IN_GIS), out/*.npy
Outputs: *_heads.csv
Original research script: heads/heads_v11.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'heads'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, geopandas as gpd, pandas as pd
g=gpd.read_file(IN_GIS+'GIS-Stand/gerinnekoepfe/gerinnekoepfe.gpkg',layer='beobachtet_zu_pruefen')
print(g[['nr','urteil']].T.to_string()[:600])
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1]); DD=np.sqrt(DR**2+DC**2)
for tag,O,S in [('new',WORK+'out/',WORK+'DEM_1m_detilt.tif')]:  # 'old' (uncorrected model) omitted
    ds=rasterio.open(S); T=ds.transform; acc=np.nan_to_num(np.load(O+'acc.npy')); fd=np.load(O+'fd.npy'); H,W=acc.shape
    res=[]
    for _,r in g.iterrows():
        c,rw=~T*(r.geometry.x,r.geometry.y); c,rw=int(c),int(rw)
        win=acc[rw-2:rw+3,c-2:c+3]; i=np.unravel_index(win.argmax(),win.shape); rw,c=rw-2+i[0],c-2+i[1]
        A=acc[rw,c]; p=(rw,c); L=0.0
        for _ in range(3000):
            if acc[p]>=5000: break
            k=fd[p]
            if k<0: L=np.nan; break
            p=(p[0]+DR[k],p[1]+DC[k]); L+=DD[k]
        res.append(dict(nr=r.nr,urteil=r.urteil,A_ha=A/1e4,L_m=L))
    d=pd.DataFrame(res); d.to_csv(tag+'_heads.csv',index=False)
    use=d[~d.urteil.fillna('').str.contains('raus|kein|field|Acker',case=False)]
    up=use[use.L_m>=1]
    print(tag,'n',len(use),'A median %.2f IQR %.2f–%.2f'%(use.A_ha.median(),*use.A_ha.quantile([.25,.75])),'upslope',len(up),'median L %.0f (%.0f–%.0f) sum %.0f'%(up.L_m.median(),up.L_m.min(),up.L_m.max(),up.L_m.sum()))
