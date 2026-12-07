"""
Sensitivity of the network and the measures to the channel threshold (0.25-2
ha).

Thesis section: Appendix 8.9, Table A.10
Inputs:  DEM
Outputs: sens.json
Original research script: sa/sens.py. Inline comments, printed output and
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
from collections import Counter
exec(open(os.path.join(HERE,'01_slope_area.py')).read().split("fd=d8(")[0])   # loads z0, zf, acc, valid, d8, down_slope
fd=d8(np.nan_to_num(zf),valid)
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1])
@nb.njit(cache=False)
def main_up(fd, acc, valid):
    H, W = fd.shape; up = -np.ones((H, W), np.int8); best = np.zeros((H, W))
    dr = np.array([-1,-1,-1,0,0,1,1,1]); dc = np.array([-1,0,1,-1,1,-1,0,1])
    for r in range(H):
        for c in range(W):
            k = fd[r, c]
            if k < 0: continue
            rr = r+dr[k]; cc = c+dc[k]
            if acc[r, c] > best[rr, cc]: best[rr, cc] = acc[r, c]; up[rr, cc] = 7-k
    return up
@nb.njit(cache=False)
def walk(r, c, dirs, n):
    dr = np.array([-1,-1,-1,0,0,1,1,1]); dc = np.array([-1,0,1,-1,1,-1,0,1]); L = 0.0
    for i in range(n):
        k = dirs[r, c]
        if k < 0: break
        L += 1.41421356 if (dr[k]!=0 and dc[k]!=0) else 1.0
        r += dr[k]; c += dc[k]
    return r, c, L
@nb.njit(cache=False)
def sloc(chr_, chc, fd, up, zf, nwin):
    n=chr_.size; out=np.zeros(n)
    for i in range(n):
        r=chr_[i]; c=chc[i]
        rd,cd,Ld=walk(r,c,fd,nwin); ru,cu,Lu=walk(r,c,up,nwin)
        out[i]=100.0*(zf[ru,cu]-zf[rd,cd])/max(Ld+Lu,1.0)
    return out
up=main_up(fd,acc,valid)
zfn=np.nan_to_num(zf)
def run(thr,nwin=10):
    ch=valid&(acc>=thr); cr,cc=np.nonzero(ch); n=len(cr)
    s=sloc(cr,cc,fd,up,zfn,nwin); A=acc[cr,cc]/1e4
    cls=np.where(s>20,1,np.where(s>5,np.where(A<50,2,5),np.where(A>=5,3,4)))
    ix=-np.ones(acc.shape,int); ix[cr,cc]=np.arange(n)
    down=np.full(n,-1)
    for i in range(n):
        k=fd[cr[i],cc[i]]
        if k>=0: down[i]=ix[cr[i]+DR[k],cc[i]+DC[k]]
    mu=np.full(n,-1); best=np.zeros(n)
    for i in range(n):
        d=down[i]
        if d>=0 and A[i]>best[d]: best[d]=A[i]; mu[d]=i
    sm=cls.copy()
    for i in range(n):
        v=[cls[i]]; j=i
        for _ in range(7):
            j=down[j]
            if j<0: break
            v.append(cls[j])
        j=i
        for _ in range(7):
            j=mu[j]
            if j<0: break
            v.append(cls[j])
        sm[i]=Counter(v).most_common(1)[0][0]
    k=fd[cr,cc]; step=np.where((DR[k]!=0)&(DC[k]!=0),1.4142,1.0); step[k<0]=1.0
    Ltot=step.sum(); out={'thr_ha':thr/1e4,'win':nwin,'L_m':round(Ltot)}
    for c,name in [(1,'brush'),(2,'boulder'),(3,'gabion'),(5,'gab_cond'),(4,'dam_check')]:
        out[name+'_pct']=round(100*step[sm==c].sum()/Ltot,1)
    m=sm==2; out['n_boulder']=int(round((step[m]/(np.clip(100/np.maximum(s[m],0.1),10,50)+5)).sum()))
    return out
rows=[run(t) for t in (2500,5000,10000,20000)]+[run(5000,w) for w in (5,15)]
for r in rows: print(r)
def masked_gauss(a,m,s):
    num=ndimage.gaussian_filter(np.where(m,a,0.0),s); den=ndimage.gaussian_filter(m.astype(float),s)
    return np.where(m,num/np.maximum(den,1e-9),np.nan)
hs=[]
for sg in (0,1,2,5,11):
    zs=z0.copy() if sg==0 else masked_gauss(z0,valid,sg)
    zs=np.where(valid,zs,np.nan)
    gy,gx=np.gradient(zs); sl=np.hypot(gx,gy)*100
    v=valid&np.isfinite(sl)
    a=[(sl[v]<10).mean()*100,((sl[v]>=10)&(sl[v]<=25)).mean()*100,(sl[v]>25).mean()*100]
    hs.append({'sigma':sg,'lt10':round(a[0],1),'10_25':round(a[1],1),'gt25':round(a[2],1)}); print(hs[-1])
json.dump({'channels':rows,'hillslopes':hs},open('sens.json','w'))
