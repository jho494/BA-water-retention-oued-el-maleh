"""
Runoff concentration along the track.

Thesis section: Appendix 8.1
Inputs:  *_full.npy
Outputs: printed results
Original research script: road/risk.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'road'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, geopandas as gpd, rasterio, pandas as pd
from shapely.ops import linemerge
from shapely.geometry import Point
G=IN_GIS
T=rasterio.open(WORK+'road/dsm_1m_full_detilt.tif').transform
acc=np.load('acc_full.npy'); road=np.load('road_full.npy')
tg=gpd.read_file(G+'GIS-Stand/figures.gpkg',layer='track_grade'); line=linemerge(list(tg.geometry))
r,c=np.nonzero(road); x,y=T*(c+0.5,r+0.5); ch=np.array([line.project(Point(a,b)) for a,b in zip(x,y)])
a=acc[r,c]
seg=pd.DataFrame({'ch':ch,'a':a}); seg['von']=(seg.ch//25*25).astype(int)
m=seg.groupby('von').a.quantile(0.95).rename('A_m2').reset_index()
tg['von']=tg.von_m.astype(int)
m=m.merge(tg[['von','grade_pct','geometry']],on='von',how='left')
m['index_AS']=m.A_m2*m.grade_pct/100
m['rang']=m.index_AS.rank(ascending=False).astype(int)
print(m.sort_values('rang')[['von','A_m2','grade_pct','index_AS','rang']].head(12).round(1).to_string())
g=gpd.GeoDataFrame(m,geometry='geometry',crs=32629); g.to_file('weg_einzugsgebiet.gpkg',layer='erosionsrisiko_abschnitte',driver='GPKG')
