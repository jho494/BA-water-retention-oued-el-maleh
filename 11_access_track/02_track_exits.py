"""
Points where track runoff enters the drainage network.

Thesis section: Appendix 8.1
Inputs:  road/*.npy
Outputs: weg_einzugsgebiet.gpkg (layer exits)
Original research script: road/exits.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'road'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, geopandas as gpd, pandas as pd
from shapely.geometry import Point
G=IN_GIS
recv=np.load('recv.npy'); up=np.load('up.npy'); road=np.load('road.npy'); H,W=road.shape
T=rasterio.open(WORK+'dst/flowacc_1m_v3.tif').transform
rf=road.ravel(); src=np.nonzero((up|road).ravel())[0]
exitof=np.full(H*W,-1)
# memoised path following
for s in src:
    path=[]; v=s; onroad=False
    while True:
        if exitof[v]>=0: e=exitof[v]; break
        path.append(v)
        if rf[v]: onroad=True
        nv=recv[v]
        if nv<0: e=v; break
        if onroad and not rf[nv]: e=nv; break
        v=nv
    for p in path:
        if (up|road).ravel()[p]: exitof[p]=e
e=exitof[src]; vals,cnt=np.unique(e,return_counts=True)
rr,cc=np.divmod(vals,W); xs,ys=T*(cc+0.5,rr+0.5)
df=gpd.GeoDataFrame({'area_m2':cnt},geometry=[Point(x,y) for x,y in zip(xs,ys)],crs=32629)
# cluster within 10 m
from scipy.cluster.hierarchy import fcluster, linkage
Z=linkage(np.c_[xs,ys],'single'); df['cl']=fcluster(Z,10,'distance')
c=df.groupby('cl').apply(lambda d: pd.Series({'area_m2':d.area_m2.sum(),'x':np.average(d.geometry.x,weights=d.area_m2),'y':np.average(d.geometry.y,weights=d.area_m2)})).sort_values('area_m2',ascending=False)
c['share']=c.area_m2/c.area_m2.sum()*100
g=gpd.read_file(WORK+'export/gerinne_massnahmen_bemessung_v11.gpkg')
cg=gpd.GeoDataFrame(c,geometry=gpd.points_from_xy(c.x,c.y),crs=32629)
j=gpd.sjoin_nearest(cg,g[['massnahme','geometry']],distance_col='d_gerinne_m')
j=j[~j.index.duplicated()]
print(j[['area_m2','share','d_gerinne_m','massnahme']].head(10).round(1).to_string())
print('total',c.area_m2.sum(), 'n clusters',len(c), 'top3 share',c.share.head(3).sum())
j.drop(columns=['index_right']).to_file('weg_einzugsgebiet.gpkg',layer='auslaesse_ist',driver='GPKG')

acc=rasterio.open(WORK+'dst/flowacc_1m_v3.tif').read(1).ravel()
def to_channel(v):
    while v>=0 and acc[v]<5000: v=recv[v]
    return v
ch={}
for ev,n in zip(vals,cnt):
    t=to_channel(ev); ch[t]=ch.get(t,0)+n
k=np.array(list(ch.keys())); n=np.array(list(ch.values()))
rr,cc=np.divmod(k,W); xs,ys=T*(cc+0.5,rr+0.5)
d=gpd.GeoDataFrame({'area_m2':n},geometry=[Point(x,y) for x,y in zip(xs,ys)],crs=32629)
Z=linkage(np.c_[xs,ys],'single'); d['cl']=fcluster(Z,30,'distance')
c=d.groupby('cl').apply(lambda q: pd.Series({'area_m2':q.area_m2.sum(),'x':q.geometry.x.iloc[q.area_m2.values.argmax()],'y':q.geometry.y.iloc[q.area_m2.values.argmax()]})).sort_values('area_m2',ascending=False)
c['share']=(c.area_m2/c.area_m2.sum()*100).round(1)
cg=gpd.GeoDataFrame(c,geometry=gpd.points_from_xy(c.x,c.y),crs=32629)
j=gpd.sjoin_nearest(cg,g[['massnahme','geometry']],distance_col='d')
j=j[~j.index.duplicated()]
print(j[['area_m2','share','x','y','d','massnahme']].round(1).to_string())
j.drop(columns=['index_right']).to_file('weg_einzugsgebiet.gpkg',layer='einleitung_gerinne_ist',driver='GPKG')
