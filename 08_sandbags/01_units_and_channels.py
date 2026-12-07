"""
Headwater units and channels for the sandbag check dams on the corrected
model.

Thesis section: Appendix 8.8
Inputs:  sandsack_v10.gpkg (IN_QGIS), out/*.npy
Outputs: sand/sandsack_v9_v11.gpkg
Original research script: sand/mk_v9.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'sand'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, geopandas as gpd, pandas as pd, pyogrio
from rasterio import features
from shapely.geometry import LineString, shape
from shapely.ops import unary_union
V10=IN_QGIS+'MCDA_Output/v10_sandsack/sandsack_v10.gpkg'
ds=rasterio.open(WORK+'DEM_1m_detilt.tif'); T=ds.transform; valid=ds.read(1)!=ds.nodata
acc=np.nan_to_num(np.load(WORK+'out/acc.npy')); fd=np.load(WORK+'out/fd.npy'); zf=np.load(WORK+'out/zf.npy'); H,W=acc.shape
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1])
tg0=gpd.read_file(V10,layer='teilgebiete')
order=np.argsort(zf[valid],kind='stable'); rr,cc=np.nonzero(valid); rr=rr[order]; cc=cc[order]
tgs=[]; rins=[]
for _,t in tg0.iterrows():
    m=features.rasterize([(t.geometry,1)],out_shape=(H,W),transform=T).astype(bool)&valid
    a=np.where(m,acc,0); r0,c0=np.unravel_index(a.argmax(),a.shape)
    up=np.zeros((H,W),bool); up[r0,c0]=True
    for i in range(rr.size):
        r_,c_=rr[i],cc[i]; k=fd[r_,c_]
        if k>=0 and up[r_+DR[k],c_+DC[k]]: up[r_,c_]=True
    poly=unary_union([shape(s) for s,v in features.shapes(up.astype('uint8'),mask=up,transform=T) if v==1])
    print(t.arm,t.auslass,'old %.2f ha -> new %.2f ha; outlet x %.1f y %.1f'%(t.flaeche_ha,up.sum()/1e4,T.c+c0+.5,T.f-r0-.5))
    tgs.append(dict(arm=t.arm,auslass=t.auslass,flaeche_ha=round(up.sum()/1e4,2),umfang_m=round(poly.length),geometry=poly))
    arm='%s (%s)'%(t.arm,t.auslass)
    for r_,c_ in np.argwhere(up&(acc>=1e4)):
        k=fd[r_,c_]
        if k<0: continue
        r2,c2=r_+DR[k],c_+DC[k]
        if not up[r2,c2]: continue
        rins.append(dict(arm=arm,ezg_ha=round(acc[r_,c_]/1e4,2),geometry=LineString([(T.c+c_+.5,T.f-r_-.5),(T.c+c2+.5,T.f-r2-.5)])))
crs=ds.crs
gpd.GeoDataFrame(tgs,crs=crs).to_file('sandsack_v9_v11.gpkg',layer='teilgebiete',driver='GPKG')
gpd.GeoDataFrame(rins,crs=crs).to_file('sandsack_v9_v11.gpkg',layer='rinnen',driver='GPKG')
for l in ['zaun_vorschlag','keyline_graeben','ostflanke_pruefung','ostflanke_flaeche']:
    gpd.read_file(V10,layer=l).to_file('sandsack_v9_v11.gpkg',layer=l,driver='GPKG')
print('rinnen',len(rins))
