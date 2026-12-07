"""
Area draining onto the access track.

Thesis section: Appendix 8.1, 7.2
Inputs:  track line (IN_GIS), filled DEM, flow accumulation
Outputs: road.npy, up.npy, recv.npy, weg_einzugsgebiet.gpkg
Original research script: road/road.py. Inline comments, printed output and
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
ds=rasterio.open(WORK+'dst/DEM_1m_senkenfrei_v3.tif'); zf=ds.read(1).astype(float); T=ds.transform
valid=(zf!=ds.nodata)&np.isfinite(zf); H,W=zf.shape
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1]); DD=np.sqrt(DR**2+DC**2)
zp=np.pad(np.where(valid,zf,np.inf),1,constant_values=np.inf)
best=np.full((H,W),-1); bs=np.zeros((H,W))
for k in range(8):
    zn=zp[1+DR[k]:1+DR[k]+H,1+DC[k]:1+DC[k]+W]
    s=(zf-zn)/DD[k]; s[~np.isfinite(s)]=-1
    m=(s>bs); best[m]=k; bs[m]=s[m]
best[~valid]=-1
rr,cc=np.indices((H,W)); recv=np.full(H*W,-1)
ok=best>=0
recv[(rr*W+cc)[ok]]=((rr+DR[best])*W+(cc+DC[best]))[ok]
trk=gpd.read_file(G+'Lagekarte/sub_track.gpkg')
road=features.rasterize([(g.buffer(2.5),1) for g in trk.geometry],out_shape=(H,W),transform=T).astype(bool)&valid
print('road cells',road.sum())
# upstream traversal
inflow=[[] for _ in range(H*W)]
idx=np.nonzero(recv>=0)[0]
order=np.argsort(recv[idx]); src=idx[order]; dst=recv[idx][order]
starts=np.searchsorted(dst,np.arange(H*W)); ends=np.searchsorted(dst,np.arange(H*W),side='right')
lab=np.zeros(H*W,bool); rf=road.ravel()
q=deque(np.nonzero(rf)[0]); lab[rf]=True
while q:
    v=q.popleft()
    for u in src[starts[v]:ends[v]]:
        if not lab[u] and not rf[u]: lab[u]=True; q.append(u)
lab=lab.reshape(H,W)
up=lab&~road
A_up=up.sum()/1e4; A_road=road.sum()/1e4
print('upslope ha',A_up,'road ha',A_road,'catchment ha',valid.sum()/1e4)
# cells that drain onto road, entry point stats: where on road does upslope water enter
acc=rasterio.open(WORK+'dst/flowacc_1m_v3.tif').read(1)
# max accumulation of upslope cells entering road (= largest inflowing channel)
entry=up.ravel()&rf[np.clip(recv,0,None)]&(recv>=0)
ent_idx=np.nonzero(entry)[0]
print('entries',len(ent_idx),'max acc entering m2',acc.ravel()[ent_idx].max(), 'top5',np.sort(acc.ravel()[ent_idx])[-5:])
# volumes
def Q(P,CN):
    S=25400/CN-254; Ia=0.2*S; return 0 if P<=Ia else (P-Ia)**2/(P+0.8*S)
A=(A_up+A_road)*1e4
res={'A_up_ha':round(A_up,2),'A_road_ha':round(A_road,2),'A_total_ha':round(A/1e4,2),
 'Q10_mm_CN80':round(Q(70,80),1),'V10_m3_CN80':round(Q(70,80)/1000*A),
 'Q10_mm_CN85':round(Q(70,85),1),'V10_m3_CN85':round(Q(70,85)/1000*A),
 'annual_m3_avg':[round(5/1000*A),round(12/1000*A)],'annual_m3_wet':[round(31/1000*A),round(49/1000*A)]}
print(json.dumps(res,indent=1))
prof=ds.profile; prof.update(dtype='uint8',nodata=0)
with rasterio.open('road_catchment.tif','w',**prof) as o: o.write((up*1+road*2).astype('uint8'),1)
shapes=[(g,v) for g,v in features.shapes(up.astype('uint8'),mask=up,transform=T)]
from shapely.geometry import shape
poly=gpd.GeoDataFrame({'typ':['Einzugsgebiet oberhalb Weg']},geometry=[gpd.GeoSeries([shape(g) for g,v in shapes]).union_all()],crs=ds.crs)
poly['flaeche_ha']=poly.area/1e4
poly.to_file('weg_einzugsgebiet.gpkg',layer='einzugsgebiet',driver='GPKG')
json.dump(res,open('road.json','w'))
np.save('recv.npy',recv); np.save('up.npy',up); np.save('road.npy',road)
