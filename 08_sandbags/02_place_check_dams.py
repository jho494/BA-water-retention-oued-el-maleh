"""
Placement of the sandbag check dams (deposit at 2/3 of bed slope, spacing L
= 3H/S) and reserve positions after Heede; construction type and spillway
check.

Thesis section: 4.2.3, Appendix 8.8
Inputs:  sand/sandsack_v9_v11.gpkg, DEM, flow accumulation
Outputs: sandsack_v11.gpkg + CSV
Usage:   python 02_place_check_dams.py <output.gpkg>
Original research script: sand/place_v10.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'sand'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
"""v10: Kopfsperren nach Variante C (S_d = 2/3 S, L = 3H/S) + Reservepositionen nach Heede (S in m/m).
Eingaben: sandsack_v9.gpkg (rinnen, teilgebiete), DEM_filled_1m.tif, flowacc_1m_v3.tif.
Ausgabe: sandsack_v10.gpkg (sperren, achsen, stauflaechen, reserve, teilgebiete, rinnen) + CSV."""
import sys, math, collections
import numpy as np, geopandas as gpd, pandas as pd, rasterio
from rasterio import features
from shapely.geometry import Point, LineString, shape
from shapely.ops import unary_union

G9 = WORK+'sand/sandsack_v9_v11.gpkg'
DEM = WORK+'DEM_1m_detilt.tif'
ACC = WORK+'dst/flowacc_1m_v3.tif'
OUT = sys.argv[1]

H_MAX, H_MIN = 0.5, 0.3          # Kronenhöhe über Sohle; H <= 2/3 Einschnitt (Polyakov et al. 2014, S. 415)
L_MIN = 3.0                       # Mindestabstand (Annahme)
Q10_A, Q10_B = 0.138, 0.842       # Qp10 = a*A^b aus Gerinneabschnitten v3 (Kap. 4.7)
F_Q2 = 0.72                       # Lydec 1992: a(2 J)/a(10 J) = 2.92/4.06 (Bakkas & Afilali 2018, S. 21)
C_W, H_W = 1.7, 0.25              # Wehrformel b = Q/(C h^1.5), max. Überfallhöhe
WING_STD = 0.30                   # Flügel über Überlauf (Standard)

dem = rasterio.open(DEM); Z = dem.read(1).astype(float); Z[Z == dem.nodata] = np.nan
acc = rasterio.open(ACC); A = acc.read(1).astype(float); A[A == acc.nodata] = np.nan
T = dem.transform

def rc(x, y):
    c, r = ~T * (x, y); return int(math.floor(r)), int(math.floor(c))

def zbil(x, y):
    c, r = ~T * (x, y); c -= 0.5; r -= 0.5
    c0, r0 = int(math.floor(c)), int(math.floor(r)); fc, fr = c - c0, r - r0
    try:
        v = Z[r0:r0 + 2, c0:c0 + 2]
        return (v[0, 0] * (1 - fc) * (1 - fr) + v[0, 1] * fc * (1 - fr) + v[1, 0] * (1 - fc) * fr + v[1, 1] * fc * fr)
    except Exception:
        return np.nan

rin = gpd.read_file(G9, layer='rinnen'); tg = gpd.read_file(G9, layer='teilgebiete')
key = lambda p: (round(p[0], 2), round(p[1], 2))
down, up, arm_of = {}, collections.defaultdict(list), {}
for g, arm in zip(rin.geometry, rin.arm):
    a, b = key(g.coords[0]), key(g.coords[-1])
    za, zb = Z[rc(*a)], Z[rc(*b)]
    aa, ab = A[rc(*a)], A[rc(*b)]
    if ab < aa: a, b = b, a            # Richtung: zur größeren Akkumulation
    down[a] = b; up[b].append(a); arm_of[a] = arm; arm_of[b] = arm
nodes = set(down) | set(up)
area = {n: A[rc(*n)] / 1e4 for n in nodes}
zn = {n: Z[rc(*n)] for n in nodes}
seglen = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])

def main_up(n):
    u = up.get(n, [])
    return max(u, key=lambda k: area[k]) if u else None

def walk(n, dist, direction):
    p, d = n, 0.0
    while d < dist:
        q = down.get(p) if direction == 'down' else main_up(p)
        if q is None: break
        d += seglen(p, q); p = q
    return p, d

def slope25(n):
    a, da = walk(n, 12.5, 'up'); b, db = walk(n, 12.5, 'down')
    return max((zn[a] - zn[b]) / max(da + db, 1.0), 0.005)

def flowdir(n):
    a, _ = walk(n, 5, 'up'); b, _ = walk(n, 5, 'down')
    v = np.array(b) - np.array(a); l = np.linalg.norm(v)
    return v / l if l > 0 else np.array([1.0, 0.0])

def section(n):
    """Einschnitt (niedrigere Uferhöhe innerhalb 10 m) und Profil quer zur Fließrichtung."""
    d = flowdir(n); p = np.array([-d[1], d[0]]); x0, y0 = n
    s = np.arange(-15, 15.01, 0.5)
    prof = np.array([zbil(x0 + t * p[0], y0 + t * p[1]) for t in s])
    zb = np.nanmin(prof[np.abs(s) <= 1.0])
    left = np.nanmax(prof[(s < 0) & (s >= -10)]) - zb; right = np.nanmax(prof[(s > 0) & (s <= 10)]) - zb
    return zb, min(left, right), s, prof, p

def width_at(s, prof, zc):
    i0 = int(np.argmin(np.abs(s))); lo = hi = i0
    while lo > 0 and prof[lo - 1] < zc: lo -= 1
    while hi < len(s) - 1 and prof[hi + 1] < zc: hi += 1
    return max(s[hi] - s[lo], 1.0), s[lo], s[hi]

def spacing_C(H, S): return max(L_MIN, 3 * H / S)                       # S_d = 2/3 S
def spacing_B(H, S): return max(L_MIN, H / max(S - (0.0072 + 0.0028 * S), 1e-3))   # Heede, S in m/m

def ponded(n, zc, dvec, reach):
    r0, c0 = rc(*n); R = int(reach) + 3
    sub = Z[r0 - R:r0 + R + 1, c0 - R:c0 + R + 1]
    rr, cc = np.mgrid[-R:R + 1, -R:R + 1]
    upside = (cc * dvec[0] - rr * dvec[1]) < 0.5             # gegen Fließrichtung (y-Achse invertiert)
    mask = (sub < zc) & upside & (np.hypot(rr, cc) <= reach)
    lab, _ = __import__('scipy.ndimage', fromlist=['label']).label(mask, structure=np.ones((3, 3)))
    l = lab[R, R] if mask[R, R] else 0
    if l == 0:
        return 0.0, 0, None
    m = lab == l
    vol = float(np.nansum((zc - sub)[m])); n_c = int(m.sum())
    tr = rasterio.Affine(T.a, T.b, T.c + (c0 - R) * T.a, T.d, T.e, T.f + (r0 - R) * T.e)
    poly = unary_union([shape(g) for g, v in features.shapes(m.astype('uint8'), mask=m, transform=tr) if v == 1])
    return vol, n_c, poly

# ---------- Platzierung Stufe 1 (Variante C), von den Auslässen flussaufwärts ----------
recs, polys, axes = [], [], []
outlets = [n for n in nodes if n not in down]
sid = 0
def make(n, kind, parent):
    global sid
    S = slope25(n); zb, ein, s, prof, p = section(n)
    H = min(H_MAX, 2 / 3 * ein)
    sid += 1
    r = dict(id=sid, stufe=kind, arm=arm_of[n], ezg_ha=round(area[n], 2), sohle_m=round(zb, 2), einschnitt_m=round(ein, 2),
             hoehe_m=round(H, 2), gefaelle_25m_pct=round(S * 100, 1), parent=parent, node=n)
    if H < H_MIN:
        r.update(eignung='flache Mulde – keine Sperre, Konturwall/Halbmond', H_eff=H_MIN); Hs = H_MIN
    else:
        Hs = H
    zc = zb + Hs
    w, lo, hi = width_at(s, prof, zc)
    br = math.ceil(w * 2) / 2
    r.update(krone_m=round(zc, 2), breite_m=br, dammlaenge_m=round(br + 0.8, 1),
             abstand_C_m=round(spacing_C(Hs, S), 1), abstand_B_m=round(spacing_B(Hs, S), 1))
    if 'eignung' not in r:
        r['eignung'] = 'breite Sperre – Steinwall prüfen' if br > 6 else 'Sacksperre'
    x0, y0 = n
    axes.append((sid, LineString([(x0 + (lo - 0.4) * p[0], y0 + (lo - 0.4) * p[1]), (x0 + (hi + 0.4) * p[0], y0 + (hi + 0.4) * p[1])])))
    vol, nc, poly = ponded(n, zc, flowdir(n), max(3 * r['abstand_C_m'], 10))
    r.update(stau_m3_dem=round(vol, 1), stauflaeche_m2=nc)
    if poly is not None: polys.append((sid, kind, poly))
    recs.append(r); return r

stack = []
for o in outlets:
    r = make(o, 'Stufe 1', None)
    for u in up.get(o, []): stack.append((u, seglen(u, o), r))
while stack:
    n, dist, last = stack.pop()
    if dist >= last['abstand_C_m']:
        r = make(n, 'Stufe 1', last['id']); nd, nl = 0.0, r
    else:
        nd, nl = dist, last
    for u in up.get(n, []): stack.append((u, nd + seglen(u, n), nl))

S1 = {r['id']: r for r in recs}
# Pfad zwischen Sperre und nächster Sperre flussabwärts
def path_down(nfrom, nto):
    p, d, pts = nfrom, 0.0, [nfrom]
    while p != nto and p in down:
        q = down[p]; d += seglen(p, q); p = q; pts.append(p)
    return pts, d

# ---------- Reservepositionen (Variante B) zwischen je zwei Sperren der Stufe 1 ----------
res = []
for r in list(S1.values()):
    if r['parent'] is None: continue
    d = S1[r['parent']]; pts, D = path_down(r['node'], d['node'])
    LB = d['abstand_B_m']; nint = int(round(D / LB))
    if nint < 2: continue
    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]): cum.append(cum[-1] + seglen(a, b))
    cum = np.array(cum); total = cum[-1]
    for k in range(1, nint):
        target = total - k * total / nint          # von der unteren Sperre aus gemessen
        n = pts[int(np.argmin(np.abs(cum - target)))]
        rr = make(n, 'Reserve', d['id']); rr['zwischen'] = f"{d['id']}–{r['id']}"; res.append(rr)

df = pd.DataFrame(recs)
# inkrementelle Fläche (nur Stufe 1): Fläche minus Flächen der direkt oberhalb liegenden Stufe-1-Sperren
s1 = df[df.stufe == 'Stufe 1']
child_sum = s1.groupby('parent').ezg_ha.sum()
df['ezg_inkr_ha'] = np.where(df.stufe == 'Stufe 1', (df.ezg_ha - df.id.map(child_sum).fillna(0)).clip(lower=0).round(2), np.nan)
df['abstand_gewaehlt_m'] = np.where(df.stufe == 'Stufe 1', df.abstand_C_m, df.abstand_B_m)
df['prioritaet'] = np.where(df.eignung != 'Sacksperre', 3, np.where(df.ezg_ha >= 2, 1, 2))
df['saecke'] = (np.round((8.31 * df.dammlaenge_m + 3.41) * df.hoehe_m.clip(lower=H_MIN) / 0.5)).astype(int)
# Bauweise nach Gesamtfläche
df['bauweise'] = np.select([df.ezg_ha <= 2, df.ezg_ha <= 4], ['1', '2'], '3')
# Hydraulik
df['qp10_m3s'] = (Q10_A * df.ezg_ha ** Q10_B).round(2); df['qp2_m3s'] = (F_Q2 * df.qp10_m3s).round(2)
df['freibord_moegl_m'] = np.maximum(WING_STD, df.einschnitt_m - df.hoehe_m.clip(lower=H_MIN) - 0.1).round(2)
def design(Q, br):
    need = Q / (C_W * H_W ** 1.5)
    plan = np.clip(np.ceil(need * 10) / 10, 0.9, np.maximum(br - 0.5, 0.9))
    h = (Q / (C_W * plan)) ** (2 / 3)
    return need.round(1), plan.round(1), h.round(2)
for T_, q in (('q10', 'qp10_m3s'), ('q2', 'qp2_m3s')):
    need, plan, h = design(df[q], df.breite_m)
    df[f'b_noetig_{T_}_m'], df[f'b_plan_{T_}_m'], df[f'h_ueber_{T_}_m'] = need, plan, h
    df[f'bemessung_{T_}'] = np.select([h <= WING_STD + 1e-6, h <= df.freibord_moegl_m], ['A', 'B'], 'C')
df['b_ueberlauf_plan_m'] = df.b_plan_q10_m
lb = np.where(df.bauweise == '3', np.where(df.bemessung_q2 == 'A', '2W', '3'), df.bauweise)
df['bauweise_code'] = lb
# Anker: unterste 2W-Sperre jeder zusammenhängenden 2W-Kette (Stufe 1) mit >= 4 Sperren
ids2w = set(df[(df.stufe == 'Stufe 1') & (df.bauweise_code == '2W')].id)
par = dict(zip(df.id, df.parent)); comp = {}
def root(i):
    while par.get(i) in ids2w: i = par[i]
    return i
for i in ids2w: comp.setdefault(root(i), []).append(i)
anchors = [rt for rt, m in comp.items() if len(m) >= 4]
df.loc[df.id.isin(anchors), 'bauweise_code'] = '3a'
names = {'1': '1 Sandsack', '2': '2 Sandsack verstärkt', '2W': '2* verstärkter Sandsack (low budget, Q2 ok, Wartung)',
         '3': '3 Steinsperre / Steinkern', '3a': '3a Anker-Steinsperre (in 2*-Kette)'}
df['bauweise_lowbudget'] = df.bauweise_code.map(names)
df['wartung_q10'] = np.where(df.bauweise_code == '2W', 'hoch', df.bemessung_q10.map({'A': 'gering', 'B': 'mittel', 'C': 'hoch'}))
df.loc[(df.bauweise_code == '2W') & (df.bemessung_q10 == 'C'), 'wartung_q10'] = 'hoch'

geo = gpd.GeoSeries([Point(n) for n in df.node], crs=dem.crs)
out = gpd.GeoDataFrame(df.drop(columns=['node', 'abstand_C_m', 'abstand_B_m']), geometry=geo)
out.to_file(OUT, layer='sperren', driver='GPKG')
axd = dict(axes)
gpd.GeoDataFrame(out.drop(columns='geometry'), geometry=[axd[i] for i in out.id], crs=dem.crs).to_file(OUT, layer='achsen', driver='GPKG')
gpd.GeoDataFrame({'sperre_id': [p[0] for p in polys], 'stufe': [p[1] for p in polys]}, geometry=[p[2] for p in polys], crs=dem.crs).merge(
    df[['id', 'stau_m3_dem', 'prioritaet']], left_on='sperre_id', right_on='id').drop(columns='id').to_file(OUT, layer='stauflaechen', driver='GPKG')
tg.to_file(OUT, layer='teilgebiete', driver='GPKG'); rin.to_file(OUT, layer='rinnen', driver='GPKG')
for lyr in ('zaun_vorschlag', 'keyline_graeben', 'ostflanke_pruefung', 'ostflanke_flaeche'):
    gpd.read_file(G9, layer=lyr).to_file(OUT, layer=lyr, driver='GPKG')
act = df[(df.prioritaet < 3)]
cols = ['id', 'stufe', 'arm', 'prioritaet', 'ezg_ha', 'ezg_inkr_ha', 'gefaelle_25m_pct', 'hoehe_m', 'abstand_gewaehlt_m', 'breite_m', 'dammlaenge_m',
        'saecke', 'stau_m3_dem', 'bauweise_lowbudget', 'wartung_q10', 'qp10_m3s', 'b_plan_q2_m', 'b_ueberlauf_plan_m']
act[cols].to_csv(OUT.replace('.gpkg', '_export.csv'), index=False)
print(df.groupby(['stufe', 'prioritaet']).size())
print(act.groupby('stufe').agg(n=('id', 'size'), stau=('stau_m3_dem', 'sum'), L=('abstand_gewaehlt_m', 'median'), A=('ezg_ha', 'median'), S=('gefaelle_25m_pct', 'median')))
print(act[act.stufe == 'Stufe 1'].bauweise_code.value_counts(), act[act.stufe == 'Stufe 1'].wartung_q10.value_counts())
