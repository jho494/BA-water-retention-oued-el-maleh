"""
Flow routing on the full-extent model (track outside the catchment).

Thesis section: Appendix 8.1
Inputs:  dsm/dtm full extent
Outputs: zf_full.npy, valid_full.npy
Original research script: road/full.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'road'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, geopandas as gpd, heapq, numba as nb, json
from rasterio import features
from scipy import ndimage
from collections import deque
G=IN_GIS
ds=rasterio.open(WORK+'road/dsm_1m_full_detilt.tif'); z=ds.read(1).astype(np.float64); T=ds.transform
valid=(z!=-99999)&np.isfinite(z)&(z>-1000); H,W=z.shape; print(z.shape, valid.sum()/1e4,'ha')
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1]); DD=np.sqrt(DR**2+DC**2)
@nb.njit
def pf(z,valid,edge,eps):
    H,W=z.shape; zf=z.copy(); done=np.zeros((H,W),np.bool_)
    # simple heap via arrays
    import heapq
    return zf
zf=z.copy(); done=np.zeros((H,W),bool); pq=[]
edge=valid&~ndimage.binary_erosion(valid,structure=np.ones((3,3)),border_value=0)
for r,c in zip(*np.nonzero(edge)): pq.append((zf[r,c],r,c)); done[r,c]=True
heapq.heapify(pq)
while pq:
    e,r,c=heapq.heappop(pq)
    for k in range(8):
        rr,cc=r+DR[k],c+DC[k]
        if 0<=rr<H and 0<=cc<W and valid[rr,cc] and not done[rr,cc]:
            done[rr,cc]=True
            if zf[rr,cc]<=e: zf[rr,cc]=e+1e-4
            heapq.heappush(pq,(zf[rr,cc],rr,cc))
np.save('zf_full.npy',zf); np.save('valid_full.npy',valid)
print('filled')
