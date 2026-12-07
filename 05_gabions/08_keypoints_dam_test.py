"""
Keypoints and dam test (storage behind a dam at the keypoints of the
valleys).

Thesis section: Appendix 8.7
Inputs:  out/*.npy
Outputs: printed results
Usage:   python 08_keypoints_dam_test.py new
Original research script: kp.py. Inline comments, printed output and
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
sys.path.insert(0,LIB); from funcs import build_inflow, pool
tag=sys.argv[1]; O=WORK+'out/' if tag=='new' else WORK+'out_old/'
SRC=WORK+'DEM_1m_detilt.tif' if tag=='new' else IN_QGIS+'MCDA_Output/DEM_filled_1m.tif'
ds=rasterio.open(SRC); z0=ds.read(1).astype(float); T=ds.transform; valid=z0!=ds.nodata; H,W=z0.shape
zf=np.load(O+'zf.npy'); fd=np.load(O+'fd.npy'); acc=np.nan_to_num(np.load(O+'acc.npy'))
ch=np.load(O+'chan.npy'); cr=ch[:,0].astype(int); cc=ch[:,1].astype(int); nr_=ch[:,7]; nc_=ch[:,8]
ptr,lst=build_inflow(fd,valid)
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1])
ix=-np.ones((H,W),int); ix[cr,cc]=np.arange(len(cr))
def up1(r,c):
    t=r*W+c; best=-1; bu=None
    for j in range(ptr[t],ptr[t+1]):
        u=lst[j]; a=acc[u//W,u%W]
        if a>=2e4 and a>best: best=a; bu=(u//W,u%W)
    return bu
def dn1(r,c):
    k=fd[r,c]; 
    return None if k<0 else (r+DR[k],c+DC[k])
def path(r,c,f,L):
    pts=[(r,c,0.0)]; d=0.0
    while d<L:
        n=f(r,c)
        if n is None: break
        d+=np.hypot(n[0]-r,n[1]-c); r,c=n; pts.append((r,c,d))
    return pts
def zsm(pts,k):  # mean of zf over +-4 cells along path around index k
    a=max(0,k-4); b=min(len(pts),k+5); return np.mean([zf[p[0],p[1]] for p in pts[a:b]])
cells=np.argwhere((acc>=2e4)&valid)
res=[]
for r,c in cells:
    U=path(r,c,up1,75); D=path(r,c,dn1,75)
    Lu=U[-1][2]; Ld=D[-1][2]
    if Lu<40 or Ld<40: continue
    prof=U[::-1]+D[1:]; k0=len(U)-1
    z_here=zsm(prof,k0); z_up=zsm(prof,0); z_dn=zsm(prof,len(prof)-1)
    su=100*(z_up-z_here)/Lu; sd=100*(z_here-z_dn)/Ld
    res.append((r,c,acc[r,c]/1e4,su,sd))
res=np.array(res)
cand=res[(res[:,3]>=1.5*np.maximum(res[:,4],1e-6))&(res[:,3]-res[:,4]>=2)]
cand=cand[np.argsort(-(cand[:,3]-cand[:,4]))]
kps=[]
for r,c,a,su,sd in cand:
    if all(np.hypot(r-k[0],c-k[1])>150 for k in kps): kps.append((int(r),int(c),a,su,sd))
def dam(r,c,h):
    i=ix[r,c]
    if i<0: return None
    surf=np.full((H,W),-1e9); v,area,far,face,bedw=pool(r,c,nr_[i],nc_[i],h,0.0,1e9,z0,zf,valid,ptr,lst,surf)
    top=z0[r,c]+h; emb=0.0
    for side in (1,-1):
        for t in range(0 if side==1 else 1,200):
            a_=int(round(r+side*nr_[i]*t)); b_=int(round(c+side*nc_[i]*t))
            if a_<0 or a_>=H or b_<0 or b_>=W or not valid[a_,b_]: break
            hh=top-z0[a_,b_]
            if hh<=0: break
            emb+=3*hh+2.5*hh*hh
    return v,emb
print(tag,'n keypoints',len(kps))
for k,(r,c,a,su,sd) in enumerate(kps):
    cat='A' if sd<2 else ('B' if sd<=6 else 'C')
    out=[dam(r,c,h) for h in (1,2,3)]
    s='; '.join('%dm %s'%(h,'%.0f/%.0f r%.1f'%(o[0],o[1],o[0]/o[1]) if o else '-') for h,o in zip((1,2,3),out))
    print('KP x=%.0f y=%.0f A=%.1f ha  %.1f -> %.1f %%  cat %s | %s'%(T.c+c+.5,T.f-r-.5,a,su,sd,cat,s))
