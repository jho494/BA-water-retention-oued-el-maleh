"""
Export the drainage-line segments and storage-site candidates as GeoPackages
and the slope classes as raster.

Thesis section: 5.1
Inputs:  out/*
Outputs: dst/gerinne_massnahmen_v3.gpkg, stauwerk_standorte_v3.gpkg, hangzonen_SPS_v3.tif, ...
Original research script: scr/03_export.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, pandas as pd, geopandas as gpd, rasterio, os, shutil
from shapely.geometry import LineString, Point
from collections import Counter
OUT=WORK+"out/"; DST=WORK+"dst/"; os.makedirs(DST,exist_ok=True)
with rasterio.open(WORK+"DEM_1m_detilt.tif") as ds: T=ds.transform; crs=ds.crs; H,W=ds.shape
fd=np.load(OUT+"fd.npy"); ch=np.load(OUT+"chan.npy"); acc=np.nan_to_num(np.load(OUT+"acc.npy"))
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1])
cr=ch[:,0].astype(int); cc=ch[:,1].astype(int); n=len(cr)
ix=-np.ones((H,W),int); ix[cr,cc]=np.arange(n)
down=np.full(n,-1); 
for i in range(n):
    k=fd[cr[i],cc[i]]
    if k>=0: down[i]=ix[cr[i]+DR[k],cc[i]+DC[k]]
ups=[[] for _ in range(n)]
for i in range(n):
    if down[i]>=0: ups[down[i]].append(i)
mainup=np.array([max(u,key=lambda j:ch[j,5]) if u else -1 for u in ups])
cls=ch[:,6].astype(int)
# Glaettung entlang des Gerinnes (Modus ueber +-7 Zellen), damit keine Kleinstabschnitte entstehen
sm=cls.copy()
for i in range(n):
    v=[cls[i]]; j=i
    for _ in range(7):
        j=down[j]
        if j<0: break
        v.append(cls[j])
    j=i
    for _ in range(7):
        j=mainup[j]
        if j<0: break
        v.append(cls[j])
    sm[i]=Counter(v).most_common(1)[0][0]
names={1:"Buschlagen / vegetativ (Sohlgefälle > 20 %)",2:"Lose Steinriegel (5–20 %, EZG < 50 ha)",3:"Gabione (≤ 5 %, EZG ≥ 5 ha)",4:"Erd-/Versickerungsdamm prüfen (≤ 5 %, EZG < 5 ha)",5:"Gabione bedingt (5–20 %, EZG ≥ 50 ha)"}
start=np.zeros(n,bool)
for i in range(n):
    if len(ups[i])!=1 or sm[ups[i][0]]!=sm[i]: start[i]=True
X=T.c+cc+.5; Y=T.f-cr-.5
recs=[]
for i in np.nonzero(start)[0]:
    path=[i]; j=i
    while down[j]>=0 and not start[down[j]]:
        j=down[j]; path.append(j)
    pts=[(X[k],Y[k]) for k in path]
    if down[j]>=0: pts.append((X[down[j]],Y[down[j]]))
    if len(pts)<2: continue
    g=LineString(pts); p=np.array(path); s=ch[p,2]
    L=g.length
    nchk=int(round((np.where((DR[fd[cr[p],cc[p]]]!=0)&(DC[fd[cr[p],cc[p]]]!=0),1.4142,1.0)/(np.clip(100/np.maximum(s,0.1),10,50)+5)).sum())) if sm[i]==2 else 0
    recs.append(dict(klasse=int(sm[i]),massnahme=names[int(sm[i])],laenge_m=round(L,1),sohlgef_pct=round(float(np.mean(s)),1),ezg_min_ha=round(float(ch[p,5].min()),2),ezg_max_ha=round(float(ch[p,5].max()),2),uferhoehe_m=round(float(np.median(ch[p,4])),1),steinriegel_n=nchk,geometry=g))
g=gpd.GeoDataFrame(recs,crs=crs)
g.to_file(DST+"gerinne_massnahmen_v3.gpkg",layer="gerinne_massnahmen",driver="GPKG")
print(g.groupby("massnahme").agg(n=("laenge_m","size"),laenge=("laenge_m","sum"),riegel=("steinriegel_n","sum")).round(0))
# Stauwerk-Standorte (3 m Stauhoehe, 1 m Freibord)
df=pd.read_pickle(OUT+"dams_all.pkl")
def nms(d,key,mind=60):
    d=d.sort_values(key,ascending=False); keep=[]
    for _,r in d.iterrows():
        if all(np.hypot(r.x-k.x,r.y-k.y)>=mind for k in keep): keep.append(r)
    return pd.DataFrame(keep)
k=nms(df[df.h_stau==3.0],"sv"); k=k[k.sv>=1].reset_index(drop=True)
d2=df[df.h_stau==2.0].set_index("i")
k["rang"]=np.arange(1,len(k)+1)
k["bewertung_nelson"]=pd.cut(k.sv,[0,2,4,6,99],labels=["gering (<2)","mäßig (2–4)","hoch (4–6)","sehr hoch (>6)"]).astype(str)
k["speicher_2m_m3"]=[d2.speicher_m3.get(i,np.nan) for i in k.i]
out=gpd.GeoDataFrame(dict(rang=k.rang,ezg_ha=k.ezg_ha.round(1),sohlgef_oberhalb_pct=k.sohlgef_ob.round(1),uferhoehe_m=k.ufer_m.round(1),stauhoehe_m=k.h_stau,kronenlaenge_m=k.krone_m,erdbau_m3=k.erdbau_m3.round(0),speicher_m3=k.speicher_m3.round(0),speicher_2m_m3=k.speicher_2m_m3.round(0),speicherverhaeltnis=k.sv.round(2),bewertung_nelson=k.bewertung_nelson,staulaenge_m=k.stau_m.round(0),wasserflaeche_m2=k.flaeche_m2,abfluss_sps_m3_a=k.q_jahr_m3.round(0),abfluss_nelson5_m3_a=k.q_nelson.round(0),fuellungen_sps=(k.q_jahr_m3/k.speicher_m3).round(0),fuellungen_nelson=(k.q_nelson/k.speicher_m3).round(1)),geometry=[Point(a,b) for a,b in zip(k.x,k.y)],crs=crs)
out.to_file(DST+"stauwerk_standorte_v3.gpkg",layer="stauwerk_standorte",driver="GPKG")
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(out.drop(columns="geometry").to_string(index=False))
for f in ["flowacc_1m_v3.tif","DEM_1m_senkenfrei_v3.tif","hangzonen_SPS_v3.tif","hangneigung_prozent_geglaettet_v3.tif"]: shutil.copy(OUT+f,DST+f)
pass
print(os.listdir(DST))
