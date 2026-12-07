"""
Resample the Pix4D terrain model (DTM) to a 1 m grid aligned with the
catchment grid; compares bilinear and average resampling.

Thesis section: 4.1.2, 4.2.1
Inputs:  Pix4D DTM (IN_PIX4D), DEM_filled_1m.tif (IN_QGIS)
Outputs: DTM_1m_full_raw.tif
Original research script: rebuild.py. Inline comments, printed output and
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
from rasterio.transform import from_origin
old=rasterio.open(IN_QGIS+'MCDA_Output/DEM_filled_1m.tif'); zo=old.read(1).astype(float); vo=zo!=old.nodata
src=rasterio.open(IN_PIX4D+'3_dsm_ortho/extras/dtm/malin2_dtm.tif'); print(src.crs,src.res,src.bounds,src.nodata)
# full 1 m grid aligned with old grid, covering DTM bounds
T0=old.transform; b=src.bounds
c0=np.floor((b.left-T0.c)/1); r0=np.floor((T0.f-b.top)/1)
x0=T0.c+c0; y0=T0.f-r0
W=int(np.ceil(b.right-x0)); H=int(np.ceil(y0-b.bottom)); T=from_origin(x0,y0,1,1)
z=np.full((H,W),np.nan,dtype='float32')
for rs,nm in [(Resampling.bilinear,'bil'),(Resampling.average,'avg')]:
    zz=np.full((H,W),np.nan,dtype='float32')
    reproject(rasterio.band(src,1),zz,dst_transform=T,dst_crs=src.crs,resampling=rs,src_nodata=src.nodata,dst_nodata=np.nan)
    # compare with old inside old footprint
    ro=int(round((y0-T0.f))); co=int(round((T0.c-x0)))
    sub=zz[ro:ro+zo.shape[0], co:co+zo.shape[1]]
    d=(zo-sub)[vo]; print(nm,'diff old-new: median %.3f mean %.3f p1 %.3f p99 %.3f'%(np.nanmedian(d),np.nanmean(d),np.nanpercentile(d,1),np.nanpercentile(d,99)))
    if nm=='bil': z=zz
p=dict(driver='GTiff',height=H,width=W,count=1,dtype='float32',crs=src.crs,transform=T,nodata=-99999.0,compress='deflate')
with rasterio.open('DTM_1m_full_raw.tif','w',**p) as o: o.write(np.where(np.isfinite(z),z,-99999).astype('float32'),1)
print(H,W,np.isfinite(z).sum()/1e4,'ha')
