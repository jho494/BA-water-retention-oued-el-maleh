"""
Additional gabion sites in boulder-check reaches (S-sites).

Thesis section: 5.1.3
Inputs:  dst/gabionen_standorte_v3.gpkg
Outputs: dst/gabionen_standorte_v3b.gpkg
Original research script: scr/06_gabionen_ergaenzung.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, pandas as pd, geopandas as gpd, rasterio, shutil
from shapely.geometry import Point
from funcs import build_inflow, dam_eval, walk
OUT=WORK+"out/"; DST=WORK+"dst/"
with rasterio.open(WORK+"DEM_1m_detilt.tif") as ds:
    z0=ds.read(1).astype(float); T=ds.transform; crs=ds.crs; nod=ds.nodata
valid=np.isfinite(z0)&(z0!=nod); H,W=z0.shape
zf=np.load(OUT+"zf.npy"); fd=np.load(OUT+"fd.npy"); ch=np.load(OUT+"chan.npy"); pk=np.load(OUT+"peak.npy")
cr=ch[:,0].astype(int); cc=ch[:,1].astype(int); s_loc=ch[:,2]; s_up=ch[:,3]; hb=ch[:,4]; A=ch[:,5]; nr_=ch[:,7]; nc_=ch[:,8]
tc=pk[:,0]; Q10=pk[:,5]; Q20=pk[:,6]; y20=pk[:,8]
ptr,lst=build_inflow(fd,valid); mark=np.zeros((H,W),np.int32)
X=T.c+cc+.5; Y=T.f-cr-.5
new=[("16","Gabion reach, bed slope slightly above 5 %",675493.1,3686891.8),("S1","Gabion in boulder-check reach",675406.1,3686654.8),("S2","Gabion in boulder-check reach",675335.1,3686629.8),("S3","Gabion in boulder-check reach",675214.1,3687024.8),("S4","Gabion in boulder-check reach",675140.1,3686934.8)]
g=gpd.read_file(DST+"gabionen_standorte_v3.gpkg")
g["nr"]=g.rang.astype(int).astype(str); g["kategorie"]="Gabion reach (bed slope ≤ 5 %)"; g["sohlgef_lokal_pct"]=np.nan
rows=[]
for st,(nr,kat,x,y) in enumerate(new,1):
    i=np.hypot(X-x,Y-y).argmin(); hz=hb[i]-y20[i]; hg=min(2.0,np.floor(hz*2)/2)
    rd,cd,Ld=walk(cr[i],cc[i],fd,20,zf); s_dn=100*(zf[cr[i],cc[i]]-zf[rd,cd])/max(Ld,1)
    ok,crest,earth,vol,area,far=dam_eval(cr[i],cc[i],nr_[i],nc_[i],hg,0.0,1.0,1.0,z0,zf,valid,ptr,lst,mark,st)
    rows.append(dict(rang=15+st,nr=nr,kategorie=kat,ezg_ha=round(A[i],2),sohlgef_oberhalb_pct=round(s_up[i],2),sohlgef_unterhalb_pct=round(s_dn,2),sohlgef_lokal_pct=round(s_loc[i],2),uferhoehe_m=round(hb[i],2),qp_t10_m3s=round(Q10[i],2),qp_t20_m3s=round(Q20[i],2),fliesstiefe_t20_m=round(y20[i],2),bauhoehe_m=hg,breite_m=crest,rueckhalt_m3=round(vol,2),staulaenge_m=round(far,2),tc_min=round(tc[i],2),geometry=Point(X[i],Y[i])))
for _,r in g.iterrows():
    i=np.hypot(X-r.geometry.x,Y-r.geometry.y).argmin(); g.loc[_,"sohlgef_lokal_pct"]=round(s_loc[i],2)
out=pd.concat([g,gpd.GeoDataFrame(rows,crs=crs)],ignore_index=True); out=gpd.GeoDataFrame(out,crs=crs)
out.to_file(DST+"gabionen_standorte_v3b.gpkg",layer="gabionen_standorte",driver="GPKG")
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(out[["nr","kategorie","ezg_ha","sohlgef_lokal_pct","qp_t20_m3s","fliesstiefe_t20_m","uferhoehe_m","bauhoehe_m","breite_m","rueckhalt_m3"]].tail(6).round(1).to_string(index=False))
a=out[out.kategorie.str.startswith("Gabion reach")]; b=out[~out.kategorie.str.startswith("Gabion reach")]
print("A: n=%d Rueckhalt %.0f m3, Flaeche %.0f m2 | B: n=%d Rueckhalt %.0f m3, Flaeche %.0f m2"%(len(a),a.rueckhalt_m3.sum(),(a.breite_m*a.bauhoehe_m).sum(),len(b),b.rueckhalt_m3.sum(),(b.breite_m*b.bauhoehe_m).sum()))
pass
