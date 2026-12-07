"""
Slope-area analysis of the drainage network.

Thesis section: Appendix 8.9
Inputs:  DEM, dst/*
Outputs: sa_res.npy, sa_fit.json
Original research script: sa/sa.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'sa'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, numba as nb, json
from scipy import ndimage
P=WORK+'dst/'
with rasterio.open(WORK+'DEM_1m_detilt.tif') as ds:
    z0=ds.read(1).astype(np.float64); nod=ds.nodata
valid=np.isfinite(z0)&(z0!=nod)
with rasterio.open(P+'DEM_1m_senkenfrei_v3.tif') as ds: zf=ds.read(1).astype(np.float64)
with rasterio.open(P+'flowacc_1m_v3.tif') as ds: acc=ds.read(1).astype(np.float64)
acc[~valid]=0; zf[~valid]=np.nan
H,W=z0.shape
@nb.njit(cache=False)
def d8(zf, valid):
    H, W = zf.shape; fd = -np.ones((H, W), np.int8)
    dr = np.array([-1,-1,-1,0,0,1,1,1]); dc = np.array([-1,0,1,-1,1,-1,0,1])
    for r in range(H):
        for c in range(W):
            if not valid[r, c]: continue
            best = 0.0; bk = -1
            for k in range(8):
                rr = r+dr[k]; cc = c+dc[k]
                if rr<0 or rr>=H or cc<0 or cc>=W or not valid[rr,cc]: continue
                dist = 1.41421356 if (dr[k]!=0 and dc[k]!=0) else 1.0
                s = (zf[r,c]-zf[rr,cc])/dist
                if s>best: best=s; bk=k
            fd[r,c]=bk
    return fd
@nb.njit(cache=False)
def down_slope(fd, z, n):
    H,W=fd.shape; out=np.full((H,W),np.nan)
    dr = np.array([-1,-1,-1,0,0,1,1,1]); dc = np.array([-1,0,1,-1,1,-1,0,1])
    for r0 in range(H):
        for c0 in range(W):
            if fd[r0,c0]<0: continue
            r=r0;c=c0;L=0.0
            for i in range(n):
                k=fd[r,c]
                if k<0: break
                L+=1.41421356 if (dr[k]!=0 and dc[k]!=0) else 1.0
                r+=dr[k]; c+=dc[k]
            if L>0: out[r0,c0]=(z[r0,c0]-z[r,c])/L
    return out
fd=d8(np.nan_to_num(zf),valid)
# reproduce acc check
print('max acc ha',acc.max()/1e4)
S=down_slope(fd,z0,5)   # slope over ~5 m downstream on unfilled DEM, along filled-DEM flow paths
m=valid&np.isfinite(S)&(S>0.001)&(acc>=1)
A=acc[m]; s=S[m]
bins=np.logspace(0,np.log10(acc.max()),41)
idx=np.digitize(A,bins)
res=[]
for b in range(1,len(bins)):
    sel=idx==b
    if sel.sum()<20: continue
    res.append((np.sqrt(bins[b-1]*bins[b]), np.median(s[sel]), np.percentile(s[sel],25), np.percentile(s[sel],75), int(sel.sum())))
res=np.array(res)
# piecewise two-segment fit in log space over A>=10 m2
x=np.log10(res[:,0]); y=np.log10(res[:,1]); w=np.sqrt(res[:,4])
best=None
for j in range(4,len(x)-4):
    sse=0; fits=[]
    for sl in (slice(0,j+1),slice(j,len(x))):
        p=np.polyfit(x[sl],y[sl],1,w=w[sl]); fits.append(p); sse+=np.sum(w[sl]*(np.polyval(p,x[sl])-y[sl])**2)
    if best is None or sse<best[0]: best=(sse,j,fits)
sse,j,fits=best
print('break at A = %.0f m2 (%.2f ha); slope exponent below %.2f, above %.2f'%(10**x[j],10**x[j]/1e4,fits[0][0],fits[1][0]))
for r in res: print('%10.1f m2  S_med %.3f  IQR %.3f-%.3f  n=%d'%tuple(r))
np.save('sa_res.npy',res); json.dump({'break_m2':float(10**x[j]),'theta_lo':float(fits[0][0]),'theta_hi':float(fits[1][0]),'fits':[list(map(float,f)) for f in fits]},open('sa_fit.json','w'))
