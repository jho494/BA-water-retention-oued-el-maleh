"""
Longitudinal grade of the track on the raw and corrected model.

Thesis section: Appendix 8.1
Inputs:  figures.gpkg (IN_QGIS)
Outputs: _bars.npy, _secs.npy
Original research script: road/grade.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'road'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, geopandas as gpd
from shapely.ops import linemerge
tg=gpd.read_file(IN_QGIS+'MCDA_Output/v8_figures/figures.gpkg',layer='track_grade').sort_values('von_m')
wb=gpd.read_file(IN_QGIS+'MCDA_Output/v8_figures/figures.gpkg',layer='water_bars')
print('old layer: grade %.1f-%.1f mean(len-w) %.1f, bars %d, length %.0f'%(tg.grade_pct.min(),tg.grade_pct.max(),np.average(tg.grade_pct,weights=tg.bis_m-tg.von_m),len(wb),tg.bis_m.max()))
line=linemerge(list(tg.geometry)); print(line.geom_type,line.length)
for nm,f in [('raw',WORK+'DTM_1m_full_raw.tif'),('detilt',WORK+'DTM_1m_full_detilt.tif')]:
    ds=rasterio.open(f); 
    d=np.arange(0,line.length,1.0); pts=[line.interpolate(x) for x in d]
    z=np.array([v[0] for v in ds.sample([(p.x,p.y) for p in pts])],float)
    # smooth 5 m
    z[z<-1000]=np.nan; print(nm,'nan',np.isnan(z).sum()); ok=np.isfinite(z); z=np.interp(d,d[ok],z[ok])
    zs=np.convolve(z,np.ones(5)/5,'same'); zs[:2]=z[:2]; zs[-2:]=z[-2:]
    secs=[]; 
    for a in np.arange(0,line.length,25):
        b=min(a+25,line.length); ia=int(a); ib=int(b)-1
        if ib<=ia: continue
        secs.append((a,b,100*abs(zs[ib]-zs[ia])/(ib-ia)))
    g=np.array([s[2] for s in secs]); L=np.array([s[1]-s[0] for s in secs])
    # bars
    pos=0.0; bars=[]
    while True:
        k=min(int(pos//25),len(secs)-1); gr=secs[k][2]
        sp=40 if gr<=5 else (25 if gr<=10 else 18)
        pos+=sp
        if pos>=line.length: break
        bars.append(pos)
    print(nm,'grade %.1f-%.1f mean %.1f, bars %d, sections>10%%: %d'%(g.min(),g.max(),np.average(g,weights=L),len(bars),(g>10).sum()))
    np.save(nm+'_secs.npy',np.array(secs)); np.save(nm+'_bars.npy',np.array(bars))
