"""
Track catchment on the full-extent model.

Thesis section: Appendix 8.1
Inputs:  *_full.npy
Outputs: acc_full.npy, road_full.npy, ...
Original research script: road/full2.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'road'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, geopandas as gpd, json
from rasterio import features
from collections import deque
G=IN_GIS
ds=rasterio.open(WORK+'road/dsm_1m_full_detilt.tif'); T=ds.transform
zf=np.load('zf_full.npy'); valid=np.load('valid_full.npy'); H,W=zf.shape
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1]); DD=np.sqrt(DR**2+DC**2)
zp=np.pad(np.where(valid,zf,np.inf),1,constant_values=np.inf)
best=np.full((H,W),-1); bs=np.zeros((H,W))
for k in range(8):
    zn=zp[1+DR[k]:1+DR[k]+H,1+DC[k]:1+DC[k]+W]; s=(zf-zn)/DD[k]; s[~np.isfinite(s)]=-1
    m=s>bs; best[m]=k; bs[m]=s[m]
best[~valid]=-1
rr,cc=np.indices((H,W)); recv=np.full(H*W,-1); ok=best>=0
recv[(rr*W+cc)[ok]]=((rr+DR[best])*W+(cc+DC[best]))[ok]
idx=np.nonzero(recv>=0)[0]; o=np.argsort(recv[idx]); src=idx[o]; dst=recv[idx][o]
st=np.searchsorted(dst,np.arange(H*W)); en=np.searchsorted(dst,np.arange(H*W),side='right')
def upstream(mask):
    lab=np.zeros(H*W,bool); f=mask.ravel(); q=deque(np.nonzero(f)[0]); lab[f]=True
    while q:
        v=q.popleft()
        for u in src[st[v]:en[v]]:
            if not lab[u]: lab[u]=True; q.append(u)
    return lab.reshape(H,W)
sub=features.rasterize([(g,1) for g in gpd.read_file(G+'Lagekarte/sub_boundary.gpkg').geometry],out_shape=(H,W),transform=T).astype(bool)
out=gpd.read_file(G+'Lagekarte/sub_outlet.gpkg')
trk=gpd.read_file(G+'Lagekarte/sub_track.gpkg')
road=features.rasterize([(g.buffer(2.5),1) for g in trk.geometry],out_shape=(H,W),transform=T).astype(bool)&valid
lab=upstream(road); up=lab&~road
print('road ha',road.sum()/1e4,'upslope ha',up.sum()/1e4,'of which outside subcatchment ha',(up&~sub).sum()/1e4)
# where does road water go: downstream path from road cells — does it end inside subcatchment outlet?
# compute flow accumulation
order=np.argsort(-zf.ravel()); acc=np.ones(H*W)*valid.ravel()
for v in order:
    r=recv[v]
    if r>=0: acc[r]+=acc[v]
# catchment at outlet in this DSM
ox,oy=out.geometry.iloc[0].x,out.geometry.iloc[0].y
col,row=~T*(ox,oy); row,col=int(row),int(col)
w=acc.reshape(H,W)[max(0,row-5):row+6,max(0,col-5):col+6]; print('max acc near outlet ha',w.max()/1e4)
np.save('acc_full.npy',acc.reshape(H,W)); np.save('up_full.npy',up); np.save('road_full.npy',road); np.save('recv_full.npy',recv)
json.dump({'road_ha':road.sum()/1e4,'up_ha':up.sum()/1e4,'up_out_ha':(up&~sub).sum()/1e4},open('full.json','w'))
