"""
Ponded areas (water-filled and silted-up) and daily water balance 1991-2020
for the gabions.

Thesis section: 5.2
Inputs:  dst/gabionen_standorte_v3b.gpkg, ERA5
Outputs: dst/stauflaechen_gabionen_v3.gpkg, gabionen_standorte_v3c.gpkg, out/pools.csv
Original research script: scr/07_stauflaechen_bilanz.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
"""Schritt 7: Stauflaechen (Wasser / verlandet) und Tageswasserbilanz 1991-2020 fuer die Gabionen."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio, json, numba as nb, shutil
from rasterio import features
from shapely.geometry import shape
from shapely.ops import unary_union
from funcs import build_inflow, walk
OUT=WORK+"out/"; DST=WORK+"dst/"
SRC=WORK+"DEM_1m_detilt.tif"
ERA=IN_CLIMATE+"openmeteo_era5_hourly_precip_1991_2020.json"
with rasterio.open(SRC) as ds: z0=ds.read(1).astype(float); T=ds.transform; crs=ds.crs; nod=ds.nodata; prof=ds.profile
valid=np.isfinite(z0)&(z0!=nod); H,W=z0.shape
zf=np.load(OUT+"zf.npy"); fd=np.load(OUT+"fd.npy"); acc=np.nan_to_num(np.load(OUT+"acc.npy"))
ch=np.load(OUT+"chan.npy"); pk=np.load(OUT+"peak.npy")
cr=ch[:,0].astype(int); cc=ch[:,1].astype(int); nr_=ch[:,7]; nc_=ch[:,8]; cn_up=pk[:,1]; cnD_up=pk[:,2]
X=T.c+cc+.5; Y=T.f-cr-.5
ptr,lst=build_inflow(fd,valid)

@nb.njit(cache=True)
def pool(r,c,nr_,nc_,h,grad,dmax,z0,zf,valid,ptr,lst,surf):
    """Flutet stromauf ab Kronenlinie. grad=0: waagrechter Wasserspiegel; grad>0: Verlandungskeil (m/m entlang Fliessweg).
    Schreibt Oberflaechenhoehe in surf (max). Rueckgabe: Volumen, Flaeche, Laenge."""
    H,W=z0.shape; top=z0[r,c]+h
    q=np.empty(400000,np.int64); dq=np.empty(400000,np.float64); qn=0
    seen=np.zeros(H*W,np.bool_); face=0.0; bedw=0.0
    for side in (1,-1):
        for t in range(0 if side==1 else 1,151):
            a=int(round(r+side*nr_*t)); b=int(round(c+side*nc_*t))
            if a<0 or a>=H or b<0 or b>=W or not valid[a,b]: break
            if z0[a,b]>=top: break
            face+=top-z0[a,b]
            if top-z0[a,b]>=h-0.5: bedw+=1.0
            if not seen[a*W+b]: seen[a*W+b]=True; q[qn]=a*W+b; dq[qn]=0.0; qn+=1
    vol=0.0; area=0.0; far=0.0; i=0
    while i<qn:
        t=q[i]; d=dq[i]; i+=1; a=t//W; b=t%W
        zs=top+grad*d
        dep=zs-z0[a,b]
        if dep>0:
            vol+=dep; area+=1.0
            if zs>surf[a,b]: surf[a,b]=zs
            if d>far: far=d
        for j in range(ptr[t],ptr[t+1]):
            u=lst[j]; ua=u//W; ub=u%W
            st=1.41421356 if (ua!=a and ub!=b) else 1.0
            if not seen[u] and d+st<=dmax and zf[ua,ub]<top+grad*(d+st) and qn<q.size:
                seen[u]=True; q[qn]=u; dq[qn]=d+st; qn+=1
    return vol,area,far,face,bedw

g=gpd.read_file(DST+"gabionen_standorte_v3b.gpkg")
surfW=np.full((H,W),-1e9); surfS=np.full((H,W),-1e9)
rec=[]; polysW=[]; polysS=[]
for _,r in g.iterrows():
    i=np.hypot(X-r.geometry.x,Y-r.geometry.y).argmin()
    # Sohlgefaelle ueber 100 m stromauf (Hauptlauf)
    rr,c2=cr[i],cc[i]; L=0.0
    for k in range(100):
        best=-1; bu=-1
        t=rr*W+c2
        for j in range(ptr[t],ptr[t+1]):
            u=lst[j]
            if acc[u//W,u%W]>best: best=acc[u//W,u%W]; bu=u
        if bu<0: break
        L+=1.4142 if (bu//W!=rr and bu%W!=c2) else 1.0; rr,c2=bu//W,bu%W
    S0=max((zf[rr,c2]-zf[cr[i],cc[i]])/max(L,1),0.002)
    one=np.full((H,W),-1e9); vW,aW,lW,face,bedw=pool(cr[i],cc[i],nr_[i],nc_[i],r.bauhoehe_m,0.0,1e9,z0,zf,valid,ptr,lst,one); surfW=np.maximum(surfW,one)
    mW=one>-1e8
    one2=np.full((H,W),-1e9); vS,aS,lS,_f,_b=pool(cr[i],cc[i],nr_[i],nc_[i],r.bauhoehe_m,0.667*S0,1.2*3*r.bauhoehe_m/S0,z0,zf,valid,ptr,lst,one2); surfS=np.maximum(surfS,one2)
    mS=one2>-1e8
    for m,lst_,v,a,l in ((mW,polysW,vW,aW,lW),(mS,polysS,vS,aS,lS)):
        geom=unary_union([shape(s) for s,val in features.shapes(m.astype(np.uint8),mask=m,transform=T) if val==1])
        lst_.append(dict(nr=r.nr,bauhoehe_m=r.bauhoehe_m,volumen_m3=round(v),flaeche_m2=round(a),laenge_m=round(l),mittl_tiefe_m=round(v/max(a,1),2),geometry=geom))
    rec.append(dict(face=face,bedw=bedw,ytief=r.fliesstiefe_t20_m,breite=r.breite_m,nr=r.nr,i=i,ezg=acc[cr[i],cc[i]]/1e4,cn=cn_up[i],cnD=cnD_up[i],h=r.bauhoehe_m,S0=S0*100,Vw=vW,Aw=aW,Lw=lW,Vs=vS,As=aS,Ls=lS))
d=pd.DataFrame(rec)
pd.set_option("display.width",250)
print(d[["nr","ezg","h","S0","Vw","Aw","Lw","Vs","As","Ls"]].round(1).to_string(index=False))
print("Summe Wasser: %.0f m3 auf %.0f m2 | verlandet: %.0f m3 Sediment auf %.0f m2"%(d.Vw.sum(),(surfW>-1e8).sum(),d.Vs.sum(),(surfS>-1e8).sum()))
gpd.GeoDataFrame(polysW,crs=crs).to_file(DST+"stauflaechen_gabionen_v3.gpkg",layer="wasser_gefuellt",driver="GPKG")
gpd.GeoDataFrame(polysS,crs=crs).to_file(DST+"stauflaechen_gabionen_v3.gpkg",layer="verlandet",driver="GPKG")
p2=prof.copy(); p2.update(dtype="float32",nodata=-99999.0,compress="deflate")
for nm,s in (("wassertiefe_gabionen_gefuellt_v3.tif",surfW),("sedimentmaechtigkeit_verlandet_v3.tif",surfS)):
    dep=np.where(s>-1e8,s-z0,-99999.0); dep[(dep<=0)&(dep>-9e4)]=-99999.0
    with rasterio.open(DST+nm,"w",**p2) as dst: dst.write(dep.astype("float32"),1)

# ---------- Tagesbilanz 1991-2020 ----------
j=json.load(open(ERA)); s=pd.Series([x or 0.0 for x in j["hourly"]["precipitation"]],index=pd.to_datetime(j["hourly"]["time"]))
P=s.resample("D").sum().values; years=30.0
def arc3(cn): return cn/(0.427+0.00573*cn)
def scs(P,cn):
    S=25400.0/cn-254.0; Ia=0.2*S; return np.where(P>Ia,(P-Ia)**2/(P-Ia+S),0.0)
# stromauf-Beziehung
idx=d.i.values; n=len(d); cellpos={(cr[i],cc[i]):k for k,i in enumerate(idx)}
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1])
ups=[[] for _ in range(n)]
for k,i in enumerate(idx):
    r,c=cr[i],cc[i]
    while fd[r,c]>=0:
        kk=fd[r,c]; r,c=r+DR[kk],c+DC[kk]
        if (r,c) in cellpos: ups[cellpos[(r,c)]].append(k)
order=np.argsort(d.ezg.values)
def simulate(cnarr,arcIII,ks_mm_h,state="wasser"):
    V=d.Vw.values.copy(); Af=d.Aw.values.copy()
    if state=="verlandet": V=d.Vs.values*0.0   # kein freier Stauraum
    S=np.zeros(n); cap=np.zeros(n); inf=np.zeros(n); spill=np.zeros(n); wet=np.zeros(n); full=np.zeros(n)
    tot_runoff=0.0
    for t in range(len(P)):
        got=np.zeros(n)
        for k in order:
            cn=arc3(cnarr[k]) if arcIII else cnarr[k]
            q=float(scs(P[t],cn))*d.ezg.values[k]*10.0     # mm * ha * 10 = m3
            inflow=max(q-sum(got[u] for u in ups[k]),0.0)
            room=V[k]-S[k]; take=min(inflow,room); got[k]=take; S[k]+=take; cap[k]+=take; spill[k]+=inflow-take
            if take>0 and S[k]>=0.999*V[k]: full[k]+=1
        # Versickerung ueber benetzte Flaeche
        for k in range(n):
            if S[k]>0:
                wet[k]+=1
                a=Af[k]*(S[k]/V[k])**(2.0/3.0)
                loss=min(S[k],ks_mm_h/1000.0*24.0*a); S[k]-=loss; inf[k]+=loss
                S[k]-=min(S[k],0.004*a)
    k=d.ezg.values.argmax(); cn=arc3(cnarr[k]) if arcIII else cnarr[k]
    tot=float(scs(P,cn).sum())*84.19*10.0/years
    return cap.sum()/years, inf.sum()/years, tot, wet.max()/years, (full/years), cap/years
print("\nSzenario | Jahresabfluss Gebiet m3 | zurueckgehalten m3/Jahr (Anteil) | versickert m3/Jahr | Tage mit Wasser/Jahr (max) | Vollfuellungen/Jahr (Mittel je Bauwerk)")
res={}
for lab,cnarr,a3 in (("CN II, Bodengruppe C",d.cn.values,False),("CN II, Bodengruppe D",d.cnD.values,False),("CN III (feucht), Bodengruppe C",d.cn.values,True),("CN III (feucht), Bodengruppe D",d.cnD.values,True)):
    for ks in (0.6,2.3,4.3):
        c,i_,tot,wd,fl,capk=simulate(cnarr,a3,ks)
        res[(lab,ks)]=(c,i_,tot)
        print("%-32s Ks %.1f mm/h | %7.0f | %6.0f (%2.0f %%) | %6.0f | %3.0f | %.1f"%(lab,ks,tot,c,100*c/max(tot,1),i_,wd,fl.mean()))
print("\nVerlandungsdauer: Stauraum %.0f m3; bei Sedimenteintrag Y t/ha/Jahr, Lagerungsdichte 1,3 t/m3, EZG 84,2 ha: T = %.0f / Y Jahre"%(d.Vw.sum(),d.Vw.sum()*1.3/84.19))
# ---------- Materialbedarf je Gabione (SPS 2006, S. 181-186): Mauer 1 m breit, Fundament 0,6 m, Sturzbett 0,6 m tief ----------
LAP=4.0
d["mauer_m3"]=d.face*1.0+2*1.0*1.0*d.h/2          # Ansichtsflaeche x 1 m + 1 m Einbindung je Ufer
d["fundament_m3"]=d.breite*1.0*0.6
d["sturzbett_m3"]=np.maximum(d.bedw,2)*LAP*0.6
d["seitenmauern_m3"]=2*LAP*1.0*(d.h/2+d.ytief)
d["stein_m3"]=d.mauer_m3+d.fundament_m3+d.sturzbett_m3+d.seitenmauern_m3
d["geflecht_m2"]=4.5*(d.mauer_m3+d.seitenmauern_m3)+1.2*(d.breite*1.0+np.maximum(d.bedw,2)*LAP)*2
print("\nMaterial je Gabione:"); print(d[["nr","h","breite","bedw","mauer_m3","fundament_m3","sturzbett_m3","seitenmauern_m3","stein_m3","geflecht_m2"]].round(0).to_string(index=False))
print("Summe Stein %.0f m3 (ca. %.0f t bei 1,6 t/m3), Geflecht %.0f m2"%(d.stein_m3.sum(),d.stein_m3.sum()*1.6,d.geflecht_m2.sum()))
g2=g.merge(d[["nr","mauer_m3","fundament_m3","sturzbett_m3","seitenmauern_m3","stein_m3","geflecht_m2","Vw","Aw","Vs","As"]].round(1).rename(columns={"Vw":"stau_wasser_m3","Aw":"stau_flaeche_m2","Vs":"sediment_m3","As":"sediment_flaeche_m2"}),on="nr")
gpd.GeoDataFrame(g2,crs=crs).to_file(DST+"gabionen_standorte_v3c.gpkg",layer="gabionen_standorte",driver="GPKG")
pass
d.to_csv(OUT+"pools.csv",index=False)
