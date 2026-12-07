"""
Delineate the sub-catchment above the outlet on the raw and on the corrected
model (83.2 ha instead of 84.2 ha).

Thesis section: 4.1.2, 3.5
Inputs:  DTM_1m_full_raw.tif, DTM_1m_full_detilt.tif
Outputs: ws_raw.npy, ws_detilt.npy
Original research script: ws.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, sys
sys.path.insert(0,LIB)
from hydrolib import *
from scipy import ndimage
def run(path):
    ds=rasterio.open(path); z=ds.read(1).astype(float); T=ds.transform; v=z!=ds.nodata
    zf=priority_flood(z,v); fd=d8(zf,v); idx=np.argsort(-zf[v],kind='stable'); r,c=np.nonzero(v); acc=accumulate(fd,v,r[idx],c[idx])
    return z,zf,fd,acc,T,v,ds
for nm,path in [('raw','DTM_1m_full_raw.tif'),('detilt','DTM_1m_full_detilt.tif')]:
    z,zf,fd,acc,T,v,ds=run(path)
    ox,oy=675951.1,3687520.8; R=int((T.f-oy)); C=int((ox-T.c))
    K=6; win=acc[R-K:R+K+1,C-K:C+K+1]; a,b=np.unravel_index(np.argmax(win),win.shape); R2,C2=R-K+a,C-K+b
    # upstream mask
    up=np.zeros(z.shape,bool); up[R2,C2]=True
    order=np.argsort(zf[v],kind='stable'); rr,cc=np.nonzero(v); rr=rr[order]; cc=cc[order]
    dr=np.array([-1,-1,-1,0,0,1,1,1]); dc=np.array([-1,0,1,-1,1,-1,0,1])
    # propagate: cell is upstream if its downstream is upstream; process from low to high
    for i in range(rr.size):
        r_,c_=rr[i],cc[i]; k=fd[r_,c_]
        if k>=0 and up[r_+dr[k],c_+dc[k]]: up[r_,c_]=True
    print(nm,'outlet',T.c+C2+.5,T.f-R2-.5,'acc %.2f ha'%(acc[R2,C2]/1e4),'mask %.2f ha'%(up.sum()/1e4))
    np.save('ws_%s.npy'%nm,up)
old=rasterio.open(IN_QGIS+'MCDA_Output/DEM_filled_1m.tif'); vo=old.read(1)!=old.nodata
T=rasterio.open('DTM_1m_full_raw.tif').transform; ro=int(round(T.f-old.transform.f)); co=int(round(old.transform.c-T.c))
for nm in ['raw','detilt']:
    u=np.load('ws_%s.npy'%nm); sub=u[ro:ro+vo.shape[0],co:co+vo.shape[1]]
    print(nm,'in old mask %.2f ha, outside old grid %.2f ha, old-not-new %.2f ha, new-not-old %.2f ha'%((sub&vo).sum()/1e4,(u.sum()-sub.sum())/1e4,(vo&~sub).sum()/1e4,(sub&~vo).sum()/1e4))
