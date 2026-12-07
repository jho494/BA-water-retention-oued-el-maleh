"""
Final gabion site set on the corrected elevation model (20 sites in gabion
reaches, 6 in boulder-check reaches), material demand and ponded areas.

Thesis section: 5.1.3, Appendix 8.2, 8.3
Inputs:  out/*, dst/gabionen_standorte_v3.gpkg, v5
Outputs: dst/gabionen_standorte_v5.gpkg, stauflaechen_gabionen_v5.gpkg (final)
Original research script: scr/11_standorte_v11.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
"""Schritt 9: S5-S7 im Nebengerinne zwischen S3 und Standort 12 ergaenzt; Gabionen nach Effizienz bereinigen - Standorte im Rueckstau effizienterer Bauwerke verschieben oder streichen."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio, shutil, importlib.util, sys
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from rasterio import features
from funcs import build_inflow, walk, pool
OUT=WORK+"out/"; DST=WORK+"dst/"
with rasterio.open(WORK+"DEM_1m_detilt.tif") as ds: z0=ds.read(1).astype(float); T=ds.transform; crs=ds.crs; nod=ds.nodata
valid=np.isfinite(z0)&(z0!=nod); H,W=z0.shape
zf=np.load(OUT+"zf.npy"); fd=np.load(OUT+"fd.npy"); acc=np.nan_to_num(np.load(OUT+"acc.npy"))
ch=np.load(OUT+"chan.npy"); pk=np.load(OUT+"peak.npy")
cr=ch[:,0].astype(int); cc=ch[:,1].astype(int); s_loc=ch[:,2]; s_up=ch[:,3]; hb=ch[:,4]; A=ch[:,5]; cls=ch[:,6].astype(int); nr_=ch[:,7]; nc_=ch[:,8]
tc=pk[:,0]; Q10=pk[:,5]; Q20=pk[:,6]; y20=pk[:,8]
X=T.c+cc+.5; Y=T.f-cr-.5; n=len(cr)
ptr,lst=build_inflow(fd,valid)
ix=-np.ones((H,W),int); ix[cr,cc]=np.arange(n)
DR=np.array([-1,-1,-1,0,0,1,1,1]); DC=np.array([-1,0,1,-1,1,-1,0,1])
def main_up(i):
    t=cr[i]*W+cc[i]; best=-1; bu=-1
    for j in range(ptr[t],ptr[t+1]):
        u=lst[j]
        if ix[u//W,u%W]>=0 and acc[u//W,u%W]>best: best=acc[u//W,u%W]; bu=ix[u//W,u%W]
    return bu
def S0_of(i):
    rr,c2=cr[i],cc[i]; L=0.0
    for k in range(100):
        t=rr*W+c2; best=-1; bu=-1
        for j in range(ptr[t],ptr[t+1]):
            u=lst[j]
            if acc[u//W,u%W]>best: best=acc[u//W,u%W]; bu=u
        if bu<0: break
        L+=1.4142 if (bu//W!=rr and bu%W!=c2) else 1.0; rr,c2=bu//W,bu%W
    return max((zf[rr,c2]-zf[cr[i],cc[i]])/max(L,1),0.002)
LAP=4.0
def evaluate(i,hmax=2.0):
    hz=hb[i]-y20[i]; h=min(hmax,np.floor(hz*2)/2)
    if h<1.0: return None
    rd,cd,Ld=walk(cr[i],cc[i],fd,20,zf); s_dn=100*(zf[cr[i],cc[i]]-zf[rd,cd])/max(Ld,1)
    if s_dn>10 or A[i]<5: return None
    surf=np.full((H,W),-1e9); vW,aW,lW,face,bedw=pool(cr[i],cc[i],nr_[i],nc_[i],h,0.0,1e9,z0,zf,valid,ptr,lst,surf)
    width=0
    for side in (1,-1):
        for t in range(0 if side==1 else 1,151):
            a_=int(round(cr[i]+side*nr_[i]*t)); b_=int(round(cc[i]+side*nc_[i]*t))
            if a_<0 or a_>=H or b_<0 or b_>=W or not valid[a_,b_] or z0[a_,b_]>=z0[cr[i],cc[i]]+h: break
            width+=1
    stone=face+h+width*0.6+max(bedw,2)*LAP*0.6+2*LAP*(h/2+y20[i])
    mesh=4.5*(face+h+2*LAP*(h/2+y20[i]))+1.2*(width+max(bedw,2)*LAP)*2
    return dict(i=i,h=h,width=width,vol=vW,area=aW,length=lW,stone=stone,mesh=mesh,eff=vW/stone,surf=surf,s_dn=s_dn)
g=gpd.read_file(DST+"gabionen_standorte_v3.gpkg"); g["nr"]=g.rang.astype(int).astype(str); g["kategorie"]="Gabion reach (bed slope ≤ 5 %)"
# B: zusaetzliche Standorte in Steinriegel-Strecken der groesseren Nebengerinne (EZG >= 15 ha), nach Effizienz, Abstand >= 45 m, Eff. >= 3
candB=[]
for i in np.nonzero((cls==2)&(A>=15))[0]:
    e=evaluate(i)
    if e is None or e["eff"]<3.0: continue
    e.pop("surf"); candB.append(e)
candB.sort(key=lambda e:-e["eff"]); keepB=[]
for e in candB:
    if all(np.hypot(X[e["i"]]-X[k["i"]],Y[e["i"]]-Y[k["i"]])>=45 for k in keepB) and all(np.hypot(X[e["i"]]-r.geometry.x,Y[e["i"]]-r.geometry.y)>=45 for _,r in g.iterrows()):
        keepB.append(e)
print("B-Kandidaten:",len(candB),"gewaehlt:",len(keepB))
g=pd.concat([g,gpd.GeoDataFrame([dict(nr="B%d"%(k+1),kategorie="Gabion in boulder-check reach",bauhoehe_m=2.0,geometry=Point(X[e["i"]],Y[e["i"]])) for k,e in enumerate(keepB)],crs=g.crs)],ignore_index=True)
sites=[]
for _,r in g.iterrows():
    i=np.hypot(X-r.geometry.x,Y-r.geometry.y).argmin(); e=evaluate(i,r.bauhoehe_m if np.isfinite(r.bauhoehe_m) else 2.0)
    if e is None: print("entfaellt",r.nr); continue
    e["nr"]=r.nr; e["kat"]=r.kategorie; sites.append(e)
sites.sort(key=lambda e:-e["eff"])
def depth_at(e,i):   # Wassertiefe des Staus von e an der Sohle von Zelle i
    s=e["surf"][cr[i],cc[i]]; return max(s-z0[cr[i],cc[i]],0.0) if s>-1e8 else 0.0
print("Rueckstau-Matrix (Tiefe > 0,3 m): Stau von A reicht an Standort B")
for a_ in sites:
    for b_ in sites:
        if a_ is b_: continue
        d=depth_at(a_,b_["i"])
        if d>0.05: print("  Stau von %s (Eff. %.1f) -> Standort %s (Eff. %.1f): %.2f m tief%s"%(a_["nr"],a_["eff"],b_["nr"],b_["eff"],d,"  <-- beeintraechtigt" if d>0.3 else ""))
TOL=0.3
keep=[]; log=[]
for e in sites:
    conf=[k for k in keep if depth_at(k,e["i"])>TOL or depth_at(e,k["i"])>TOL]
    if not conf: keep.append(e); log.append((e["nr"],"bleibt","")); continue
    # verschieben: stromauf bis hinter das Stauende des beeintraechtigenden Bauwerks, beste Stelle in den naechsten 40 m
    blockers=[k for k in conf if depth_at(k,e["i"])>TOL]
    moved=None
    if blockers:
        j=e["i"]; steps=0
        while j>=0 and any(depth_at(k,j)>0.0 for k in keep) and steps<200: j=main_up(j); steps+=1
        cand=[]; s2=0
        while j>=0 and s2<40:
            c=evaluate(j)
            if c is not None and not any(depth_at(k,j)>TOL or depth_at(c,k["i"])>TOL for k in keep) and all(np.hypot(X[j]-X[k["i"]],Y[j]-Y[k["i"]])>=25 for k in keep):
                cand.append(c)
            j=main_up(j); s2+=1
        if cand:
            moved=max(cand,key=lambda c:c["eff"])
    if moved is not None and moved["eff"]>=3.0:
        moved["nr"]=e["nr"]; moved["kat"]=e["kat"]; keep.append(moved)
        log.append((e["nr"],"verschoben","%.0f m stromauf, wegen %s; Eff. %.1f -> %.1f"%(np.hypot(X[moved["i"]]-X[e["i"]],Y[moved["i"]]-Y[e["i"]]),",".join(k["nr"] for k in conf),e["eff"],moved["eff"])))
    else:
        log.append((e["nr"],"gestrichen","Konflikt mit %s%s"%(",".join(k["nr"] for k in conf),"; Ersatzstelle Eff. %.1f"%moved["eff"] if moved is not None else "; keine Ersatzstelle")))
print(); [print("  %-3s %-11s %s"%l) for l in log]
rows=[]
A_=sorted([e for e in keep if e["kat"].startswith("Gabion reach")],key=lambda e:-e["eff"]); B_=sorted([e for e in keep if not e["kat"].startswith("Gabion reach")],key=lambda e:-e["eff"])
for k,e in enumerate(A_,1): e["old"]=e["nr"]; e["nr"]=str(k)
for k,e in enumerate(B_,1): e["old"]=e["nr"]; e["nr"]="S%d"%k
for rank,e in enumerate(sorted(keep,key=lambda e:-e["eff"]),1):
    i=e["i"]; surfS=np.full((H,W),-1e9); S0=S0_of(i)
    vS,aS,lS,_f,_b=pool(cr[i],cc[i],nr_[i],nc_[i],e["h"],0.667*S0,1.2*3*e["h"]/S0,z0,zf,valid,ptr,lst,surfS)
    e["surfS"]=surfS
    rows.append(dict(nr=e["nr"],nr_kandidat=e["old"],rang_effizienz=rank,kategorie=e["kat"],ezg_ha=round(A[i],1),sohlgef_lokal_pct=round(s_loc[i],1),uferhoehe_m=round(hb[i],1),qp_t20_m3s=round(Q20[i],2),fliesstiefe_t20_m=round(y20[i],2),bauhoehe_m=e["h"],breite_m=e["width"],stau_wasser_m3=round(e["vol"]),stau_flaeche_m2=round(e["area"]),staulaenge_m=round(e["length"]),sediment_m3=round(vS),stein_m3=round(e["stone"],1),geflecht_m2=round(e["mesh"]),rueckhalt_je_m3_stein=round(e["eff"],1),geometry=Point(X[i],Y[i])))
out=gpd.GeoDataFrame(rows,crs=crs); out.to_file(DST+"gabionen_standorte_v5.gpkg",layer="gabionen_standorte",driver="GPKG")
pw=[];ps=[]
for e in keep:
    for key,l in (("surf",pw),("surfS",ps)):
        m=e[key]>-1e8; l.append(dict(nr=e["nr"],geometry=unary_union([shape(s) for s,v in features.shapes(m.astype(np.uint8),mask=m,transform=T) if v==1])))
gpd.GeoDataFrame(pw,crs=crs).to_file(DST+"stauflaechen_gabionen_v5.gpkg",layer="wasser_gefuellt",driver="GPKG"); gpd.GeoDataFrame(ps,crs=crs).to_file(DST+"stauflaechen_gabionen_v5.gpkg",layer="verlandet",driver="GPKG")
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(out.drop(columns=["geometry","kategorie"]).to_string(index=False))
allW=np.max([e["surf"] for e in keep],axis=0); allS=np.max([e["surfS"] for e in keep],axis=0)
print("n=%d | Stein %.0f m3, Geflecht %.0f m2 | Rueckhalt %.0f m3 (%.1f je m3 Stein) | Wasserflaeche %.0f m2 | Sediment %.0f m3 auf %.0f m2"%(len(out),out.stein_m3.sum(),out.geflecht_m2.sum(),out.stau_wasser_m3.sum(),out.stau_wasser_m3.sum()/out.stein_m3.sum(),(allW>-1e8).sum(),out.sediment_m3.sum(),(allS>-1e8).sum()))
pass
