"""
Gabion site search in the drainage lines (bank height, storage, spacing).

Thesis section: 5.1.3
Inputs:  out/*, dst/gerinne_massnahmen_v3.gpkg
Outputs: dst/gabionen_standorte_v3.gpkg; adds design columns to gerinne_massnahmen_v3.gpkg
Original research script: scr/05_gabionen.py. Inline comments, printed output and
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
zf=np.load(OUT+"zf.npy"); fd=np.load(OUT+"fd.npy"); acc=np.nan_to_num(np.load(OUT+"acc.npy"))
ch=np.load(OUT+"chan.npy"); pk=np.load(OUT+"peak.npy")
cr=ch[:,0].astype(int); cc=ch[:,1].astype(int); s_loc=ch[:,2]; s_up=ch[:,3]; hb=ch[:,4]; A=ch[:,5]; cls=ch[:,6].astype(int); nr_=ch[:,7]; nc_=ch[:,8]
tc,cn,cnD,C10,i10,Q10,Q20,y10,y20=pk.T
ptr,lst=build_inflow(fd,valid); mark=np.zeros((H,W),np.int32)
rows=[]; stamp=0
for i in np.nonzero(np.isin(cls,(3,5)))[0]:
    hz=hb[i]-y20[i]; hg=min(2.0,np.floor(hz*2)/2)
    if hg<1.0 or s_up[i]>5.0: continue
    rd,cd,Ld=walk(cr[i],cc[i],fd,20,zf)
    s_dn=100*(zf[cr[i],cc[i]]-zf[rd,cd])/max(Ld,1)
    if s_dn>10: continue
    stamp+=1
    ok,crest,earth,vol,area,far=dam_eval(cr[i],cc[i],nr_[i],nc_[i],hg,0.0,1.0,1.0,z0,zf,valid,ptr,lst,mark,stamp)
    if not ok or crest<=0: continue
    rows.append(dict(x=T.c+cc[i]+.5,y=T.f-cr[i]-.5,ezg_ha=A[i],sohlgef_oberhalb_pct=s_up[i],sohlgef_unterhalb_pct=s_dn,uferhoehe_m=hb[i],qp_t10_m3s=Q10[i],qp_t20_m3s=Q20[i],fliesstiefe_t20_m=y20[i],bauhoehe_m=hg,breite_m=crest,rueckhalt_m3=vol,staulaenge_m=far,klasse=int(cls[i]),tc_min=tc[i]))
d=pd.DataFrame(rows); d["score"]=d.rueckhalt_m3/(d.breite_m*d.bauhoehe_m)
print("zulaessige Gabionen-Zellen:",len(d),"von",np.isin(cls,(3,5)).sum())
d=d.sort_values("score",ascending=False); keep=[]
for _,r in d.iterrows():
    if all(np.hypot(r.x-k.x,r.y-k.y)>=50 for k in keep): keep.append(r)
k=pd.DataFrame(keep).reset_index(drop=True); k["rang"]=np.arange(1,len(k)+1)
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
cols=["rang","ezg_ha","sohlgef_oberhalb_pct","sohlgef_unterhalb_pct","uferhoehe_m","qp_t10_m3s","qp_t20_m3s","fliesstiefe_t20_m","bauhoehe_m","breite_m","rueckhalt_m3","staulaenge_m","tc_min"]
print(k[cols].round(2).to_string(index=False))
print("Summe Rueckhalt %.0f m3 an %d Standorten"%(k.rueckhalt_m3.sum(),len(k)))
g=gpd.GeoDataFrame(k[cols].round(2),geometry=[Point(a,b) for a,b in zip(k.x,k.y)],crs=crs)
g.to_file(DST+"gabionen_standorte_v3.gpkg",layer="gabionen_standorte",driver="GPKG")
# Gerinne-Layer um Abfluss und Pruefung ergaenzen
ge=gpd.read_file(DST+"gerinne_massnahmen_v3.gpkg")
X=T.c+cc+.5; Y=T.f-cr-.5
from scipy.spatial import cKDTree
tree=cKDTree(np.c_[X,Y])
q10=[];y20m=[];zul=[];ant=[];tcs=[];ae=[]
for geom in ge.geometry:
    pts=np.array(geom.coords); _,ix=tree.query(pts); ix=np.unique(ix)
    hz=hb[ix]-y20[ix]
    q10.append(round(float(np.median(Q10[ix])),2)); y20m.append(round(float(np.median(y20[ix])),2)); zul.append(round(float(np.median(hz)),1)); ant.append(round(100*float((hz>=1).mean())))
    ae.append(round(float(np.median(A[ix]*s_loc[ix]/100)),2))
ge["qp_t10_m3s"]=q10; ge["fliesstiefe_t20_m"]=y20m; ge["zul_bauhoehe_m"]=zul; ge["anteil_bauhoehe_ge1m_pct"]=ant; ge["ezg_x_gefaelle"]=ae
ge.to_file(DST+"gerinne_massnahmen_v3.gpkg",layer="gerinne_massnahmen",driver="GPKG")
m=ge.klasse==2
print("\nSteinriegel-Abschnitte: %d, davon mit zul. Bauhoehe (Median) >=1 m: %d (%.0f m von %.0f m); Riegel in geeigneten Abschnitten: %d von %d"%(m.sum(),(m&(ge.zul_bauhoehe_m>=1)).sum(),ge[m&(ge.zul_bauhoehe_m>=1)].laenge_m.sum(),ge[m].laenge_m.sum(),ge[m&(ge.zul_bauhoehe_m>=1)].steinriegel_n.sum(),ge[m].steinriegel_n.sum()))
print("Steinriegel-Abschnitte Qp T10: Median %.2f, max %.2f m3/s; Abschnitte mit Qp>1 m3/s: %d (%.0f m)"%(ge[m].qp_t10_m3s.median(),ge[m].qp_t10_m3s.max(),(m&(ge.qp_t10_m3s>1)).sum(),ge[m&(ge.qp_t10_m3s>1)].laenge_m.sum()))
pass
