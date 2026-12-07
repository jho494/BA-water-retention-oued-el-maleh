"""
Tilt correction of the full-extent 1 m DTM against Copernicus GLO-30 (with
SRTM as check), incl. bootstrap confidence interval of the tilt.

Thesis section: 4.1.2
Inputs:  DTM_1m_full_raw.tif, GLO-30 and SRTM tiles
Outputs: DTM_1m_full_detilt.tif, plane_full.npy
Original research script: detilt2.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
ds=rasterio.open('DTM_1m_full_raw.tif'); z=ds.read(1).astype(float); T=ds.transform; v=z!=ds.nodata
H,W=z.shape; rr,cc=np.mgrid[0:H,0:W]; X=T.c+cc+.5; Y=T.f-rr-.5
X0,Y0=675330.0,3686950.0   # fixed reference point (approx. catchment centre)
def ref(p):
    r=rasterio.open(p); zr=np.full(z.shape,np.nan); s=r.read(1).astype(float)
    reproject(s,zr,src_transform=r.transform,src_crs=r.crs,dst_transform=T,dst_crs=ds.crs,resampling=Resampling.bilinear,dst_nodata=np.nan); return zr
R={'GLO30':ref(IN_QGIS+'MCDA_Output/v11_detilt/ref/GLO30_N33W008.tif'),'SRTM':ref(IN_QGIS+'MCDA_Output/v11_detilt/ref/N33W008.hgt')}
w=v.astype(float); zs=ndi.uniform_filter(np.where(v,z,0),31)/np.maximum(ndi.uniform_filter(w,31),1e-9)
inner=ndi.binary_erosion(v,iterations=20); s=(slice(7,None,15),slice(7,None,15))
out={}
for k,zr in R.items():
    m=inner&np.isfinite(zr); d=(zs-zr)[s][m[s]]; x=(X-X0)[s][m[s]]; y=(Y-Y0)[s][m[s]]
    A=np.c_[np.ones_like(x),x,y]; c,*_=np.linalg.lstsq(A,d,rcond=None); e=d-A@c
    keep=np.abs(e)<3*e.std(); c,*_=np.linalg.lstsq(A[keep],d[keep],rcond=None); e=d-A@c
    # bootstrap SE
    rng=np.random.default_rng(0); bs=[]
    for i in range(300):
        j=rng.integers(0,len(d),len(d)); cb,*_=np.linalg.lstsq(A[j],d[j],rcond=None); bs.append(100*np.hypot(cb[1],cb[2]))
    out[k]=c
    print('%s n=%d off %.2f tilt %.2f %% (bootstrap 95%%: %.2f–%.2f) az %.0f, SD %.2f -> %.2f'%(k,len(d),c[0],100*np.hypot(c[1],c[2]),*np.percentile(bs,[2.5,97.5]),np.degrees(np.arctan2(c[1],c[2]))%360,d.std(),e.std()))
c=out['GLO30']; np.save('plane_full.npy',np.r_[c,X0,Y0])
zc=np.where(v,z-(c[0]+c[1]*(X-X0)+c[2]*(Y-Y0)),-99999.0)
p=ds.profile.copy()
with rasterio.open('DTM_1m_full_detilt.tif','w',**p) as o: o.write(zc.astype('float32'),1)
