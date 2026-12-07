"""
Water-bar positions sized by the runoff of a 10-year daily rainfall.

Thesis section: Appendix 8.1, 7.2
Inputs:  *_full.npy
Outputs: water_bars_volumen.csv
Original research script: road/bars.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'road'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, geopandas as gpd, rasterio, pandas as pd, json
from shapely.ops import linemerge
from shapely.geometry import Point
G=IN_GIS
T=rasterio.open(WORK+'road/dsm_1m_full_detilt.tif').transform
recv=np.load('recv_full.npy'); up=np.load('up_full.npy'); road=np.load('road_full.npy'); H,W=road.shape
rf=road.ravel()
tg=gpd.read_file(G+'GIS-Stand/figures.gpkg',layer='track_grade'); line=linemerge(list(tg.geometry))
wb=gpd.read_file(G+'GIS-Stand/figures.gpkg',layer='water_bars').sort_values('dist_m')
# entry cell per up cell
entry=np.full(H*W,-1)
cells=np.nonzero(up.ravel())[0]
for s in cells:
    v=s; path=[]
    while v>=0 and not rf[v] and entry[v]<0:
        path.append(v); v=recv[v]
    e = v if (v>=0 and rf[v]) else (entry[v] if v>=0 else -1)
    for p in path: entry[p]=e
rcells=np.nonzero(rf)[0]
def chain(ix):
    r,c=np.divmod(ix,W); x,y=T*(c+0.5,r+0.5); return np.array([line.project(Point(a,b)) for a,b in zip(x,y)])
ent=entry[cells]; ok=ent>=0
u,inv=np.unique(ent[ok],return_inverse=True); ch_u=chain(u); ch_up=ch_u[inv]
ch_road=chain(rcells)
bars=np.r_[wb.dist_m.values, line.length+1]   # water goes downhill (increasing chainage) to next bar
def assign(ch): return np.searchsorted(bars,ch,side='left')
a_up=np.bincount(assign(ch_up),minlength=len(bars)); a_rd=np.bincount(assign(ch_road),minlength=len(bars))
df=pd.DataFrame({'bar':list(range(1,len(wb)+1))+['Wegende'],'dist_m':list(wb.dist_m)+[round(line.length)],'grade_pct':list(wb.grade_pct)+[np.nan],'ezg_hang_m2':a_up,'weg_m2':a_rd})
Q10=27.2/1000; Q10D=35.2/1000
df['V10_m3']=(df.ezg_hang_m2+df.weg_m2)*Q10; df['V10_CN85_m3']=(df.ezg_hang_m2+df.weg_m2)*Q10D
print(df.round(0).to_string()); print(df[['ezg_hang_m2','weg_m2','V10_m3']].sum())
print(df.V10_m3.describe())
wb=wb.copy(); wb['nr']=range(1,len(wb)+1); wb['ezg_m2']=(a_up+a_rd)[:len(wb)]; wb['V10_m3']=df.V10_m3.values[:len(wb)].round(0); wb['V10_CN85_m3']=df.V10_CN85_m3.values[:len(wb)].round(0)
wb.to_file('weg_einzugsgebiet.gpkg',layer='water_bars_bemessung',driver='GPKG')
df.to_csv('water_bars_volumen.csv',index=False)
