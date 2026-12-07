"""
Design rainfall (ERA5 + Gumbel, Casablanca IDF), curve numbers, time of
concentration, peak discharge (rational method), Manning flow depth and
admissible structure height (bank-height check).

Thesis section: 4.2.3, 5.1
Inputs:  DEM_1m_detilt.tif, out/*.npy, ESA WorldCover, ERA5 hourly precipitation (JSON)
Outputs: out/peak.npy
Original research script: scr/04_bemessung.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
"""Schritt 3: Curve Number, Bemessungsregen, Spitzenabfluss, Fliesstiefe, Uferhoehen-Pruefung, Gabionen-Standorte."""
import numpy as np, json, rasterio, numba as nb, pandas as pd
from rasterio.warp import reproject, Resampling
OUT = WORK+"out/"
SRC = WORK+"DEM_1m_detilt.tif"
WC = IN_QGIS+"Kontextdaten/ESA_WorldCover_10m_2021_v200_Umgebung.tif"
ERA = IN_CLIMATE+"openmeteo_era5_hourly_precip_1991_2020.json"
with rasterio.open(SRC) as ds:
    z0 = ds.read(1).astype(np.float64); T = ds.transform; crs = ds.crs; nod = ds.nodata; prof = ds.profile
valid = np.isfinite(z0) & (z0 != nod); H, W = z0.shape
zf = np.load(OUT + "zf.npy"); fd = np.load(OUT + "fd.npy"); acc = np.nan_to_num(np.load(OUT + "acc.npy"))

# ---------- 1) ERA5: Jahresmaxima, Gumbel, Tagesreihe ----------
j = json.load(open(ERA)); p = np.array([x if x is not None else 0.0 for x in j["hourly"]["precipitation"]])
t = pd.to_datetime(j["hourly"]["time"]); s = pd.Series(p, index=t)
print("ERA5-Gitterzelle %.2f N %.2f E | Jahresmittel %.0f mm" % (j["latitude"], j["longitude"], s.sum() / 30))
def gumbel(x, Tr):
    x = np.asarray(x); b = np.std(x, ddof=1) * np.sqrt(6) / np.pi; u = x.mean() - 0.5772 * b
    return u - b * np.log(-np.log(1 - 1.0 / Tr))
era = {}
for d in (1, 3, 6, 12, 24):
    am = s.rolling(d).sum().groupby(s.index.year).max()
    era[d] = [gumbel(am, 10), gumbel(am, 20)]
    print("  ERA5 %2d h: Jahresmax. Mittel %.1f mm, max %.1f | Gumbel T10 %.1f mm (%.1f mm/h), T20 %.1f mm" % (d, am.mean(), am.max(), era[d][0], era[d][0] / d, era[d][1]))
daily = s.resample("D").sum()
print("  Regentage >=1 mm/Jahr: %.0f | >=10 mm: %.1f | >=20 mm: %.1f | groesster Tag %.1f mm" % ((daily >= 1).sum() / 30, (daily >= 10).sum() / 30, (daily >= 20).sum() / 30, daily.max()))

# ---------- 2) IDF Casablanca (Montana, i[mm/min] = a * t[min]^b; Lydec 1992, Beob. 1961-1991, zit. n. Bakkas & Afilali 2018) ----------
MONT = {5: (4.29, -0.641), 10: (5.14, -0.641), 20: (5.948, -0.642), 50: (6.997, -0.642), 100: (7.782, -0.643)}
def idf(tmin, Tr):
    a, b = MONT[Tr]; return a * np.power(tmin, b) * 60.0          # mm/h
for d in (10, 15, 30, 60, 180, 360, 1440):
    print("  Montana %4d min: T10 %.1f mm/h (%.1f mm) | T20 %.1f mm/h (%.1f mm)" % (d, idf(d, 10), idf(d, 10) * d / 60, idf(d, 20), idf(d, 20) * d / 60))
print("  Verhaeltnis Montana/ERA5 (T10): 1 h %.1f, 6 h %.1f, 24 h %.1f" % (idf(60, 10) / era[1][0], idf(360, 10) * 6 / era[6][0], idf(1440, 10) * 24 / era[24][0]))

# ---------- 3) Curve Number (NEH-630, ARC II), Landnutzung WorldCover, HSG C (Ton 31 %, Sand 37 % -> clay loam) bzw. D ----------
lc = np.zeros((H, W), np.uint8)
with rasterio.open(WC) as ds: reproject(rasterio.band(ds, 1), lc, dst_transform=T, dst_crs=crs, resampling=Resampling.nearest)
CNtab = {10: (73, 79), 20: (70, 77), 30: (79, 84), 40: (83, 87), 50: (90, 92), 60: (91, 94)}   # (HSG C, HSG D)
cnC = np.full((H, W), 79.0); cnD = np.full((H, W), 84.0)
for k, (c, d) in CNtab.items(): cnC[lc == k] = c; cnD[lc == k] = d
print("\nLandbedeckung:", {int(k): "%.1f%%" % (100 * (lc[valid] == k).mean()) for k in np.unique(lc[valid])})
print("CN II Gebietsmittel: HSG C %.1f | HSG D %.1f" % (cnC[valid].mean(), cnD[valid].mean()))
def arc(cn, cond):
    return cn / (2.281 - 0.01281 * cn) if cond == 1 else cn / (0.427 + 0.00573 * cn) if cond == 3 else cn
def scs_q(P, cn):
    S = 25400.0 / cn - 254.0; Ia = 0.2 * S
    return np.where(P > Ia, (P - Ia) ** 2 / (P - Ia + S), 0.0)
# Jahresabfluss aus ERA5-Tageswerten (Tag = Ereignis)
for lab, cn in (("HSG C", cnC[valid].mean()), ("HSG D", cnD[valid].mean())):
    r = {c: scs_q(daily.values, arc(cn, c)).sum() / 30 for c in (1, 2, 3)}
    print("  Jahresabfluss ERA5-Tage, %s: trocken %.0f mm, mittel %.0f mm (%.0f %%), feucht %.0f mm (%.0f %%)" % (lab, r[1], r[2], 100 * r[2] / 325, r[3], 100 * r[3] / 325))
# Ereignis-Abflussbeiwert fuer Bemessungsregen (24 h, Montana)
for Tr in (10, 20):
    P = idf(1440, Tr) * 24
    print("  Bemessungstag T%d: P = %.0f mm -> Q (HSG C, ARC II) %.0f mm, C = %.2f | HSG D %.2f | ARC III (HSG C) %.2f" % (Tr, P, scs_q(P, cnC[valid].mean()), scs_q(P, cnC[valid].mean()) / P, scs_q(P, cnD[valid].mean()) / P, scs_q(P, arc(cnC[valid].mean(), 3)) / P))

# ---------- 4) laengster Fliessweg, Kirpich, rationale Formel ----------
@nb.njit(cache=True)
def acc_stats(fd, w, zf, order_r, order_c):
    H, W = fd.shape; a = np.zeros((H, W)); L = np.zeros((H, W)); ztop = zf.copy()
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    for i in range(order_r.size):
        r = order_r[i]; c = order_c[i]; a[r, c] += w[r, c]; k = fd[r, c]
        if k >= 0:
            rr = r + dr[k]; cc = c + dc[k]; a[rr, cc] += a[r, c]
            st = 1.41421356 if (dr[k] != 0 and dc[k] != 0) else 1.0
            if L[r, c] + st > L[rr, cc]: L[rr, cc] = L[r, c] + st; ztop[rr, cc] = ztop[r, c]
    return a, L, ztop
idx = np.argsort(-zf[valid], kind="stable"); vr, vc = np.nonzero(valid)
cnacc, Lmax, ztop = acc_stats(fd, np.where(valid, cnC, 0.0), zf, vr[idx], vc[idx])
cnDacc, _, _ = acc_stats(fd, np.where(valid, cnD, 0.0), zf, vr[idx], vc[idx])
ch = np.load(OUT + "chan.npy"); cr = ch[:, 0].astype(int); cc_ = ch[:, 1].astype(int)
A = acc[cr, cc_]; L = np.maximum(Lmax[cr, cc_], 10.0); S = np.maximum((ztop[cr, cc_] - zf[cr, cc_]) / L, 0.005)
tc = np.maximum(0.0195 * L ** 0.77 * S ** -0.385, 5.0)                 # Kirpich, min; Untergrenze 5 min
cn_up = cnacc[cr, cc_] / A; cnD_up = cnDacc[cr, cc_] / A
res = {}
for Tr in (10, 20):
    P24 = idf(1440, Tr) * 24
    C = scs_q(P24, cn_up) / P24
    i_tc = idf(tc, Tr)
    res[Tr] = (C, i_tc, C * i_tc * (A / 1e4) / 360.0)                   # m3/s (rationale Formel)
print("\nKonzentrationszeit (Kirpich): min %.0f, Median %.0f, max %.0f min | am Auslass: L %.0f m, tc %.0f min" % (tc.min(), np.median(tc), tc.max(), L[A.argmax()], tc[A.argmax()]))
for Tr in (10, 20):
    C, i_tc, Q = res[Tr]; k = A.argmax()
    print("T%d: Auslass (%.1f ha): C %.2f, i(tc) %.0f mm/h, Qp %.1f m3/s (%.2f m3/s/ha)" % (Tr, A[k] / 1e4, C[k], i_tc[k], Q[k], Q[k] / (A[k] / 1e4)))

# ---------- 5) Fliesstiefe nach Manning im Talquerschnitt ----------
@nb.njit(cache=True)
def manning_depth(r, c, nr_, nc_, Q, S, n, z0, valid):
    H, W = z0.shape; zb = z0[r, c]
    prof_ = np.empty(41); 
    for t in range(-20, 21):
        a = int(round(r + nr_ * t)); b = int(round(c + nc_ * t))
        prof_[t + 20] = z0[a, b] if (0 <= a < H and 0 <= b < W and valid[a, b]) else 1e9
    zb = prof_[20]
    for t in range(18, 23):
        if prof_[t] < zb: zb = prof_[t]
    lo = 0.0; hi = 6.0
    for it in range(40):
        y = 0.5 * (lo + hi); area = 0.0; per = 0.0
        # benetzte Zellen zusammenhaengend um die Mitte
        l = 20
        while l > 0 and prof_[l - 1] < zb + y: l -= 1
        rgt = 20
        while rgt < 40 and prof_[rgt + 1] < zb + y: rgt += 1
        for t in range(l, rgt + 1):
            d = zb + y - prof_[t]
            if d > 0: area += d; per += 1.0
        for t in range(l, rgt):
            per += abs(min(prof_[t], zb + y) - min(prof_[t + 1], zb + y))
        per += max(0.0, zb + y - prof_[l]) * 0 + 0.0
        if area <= 0: lo = y; continue
        q = area * (area / max(per, 1e-6)) ** (2.0 / 3.0) * np.sqrt(S) / n
        if q > Q: hi = y
        else: lo = y
    return 0.5 * (lo + hi), zb

N_MAN = 0.045
s_loc = ch[:, 2]; hb = ch[:, 4]; cls = ch[:, 6].astype(int); nr_ = ch[:, 7]; nc_ = ch[:, 8]
y = {}
for Tr in (10, 20):
    Q = res[Tr][2]; yy = np.zeros(len(cr))
    for i in range(len(cr)):
        yy[i], _ = manning_depth(cr[i], cc_[i], nr_[i], nc_[i], Q[i], max(s_loc[i], 0.5) / 100.0, N_MAN, z0, valid)
    y[Tr] = yy
    print("Fliesstiefe T%d: Median %.2f m, 90 %% %.2f m, max %.2f m" % (Tr, np.median(yy), np.percentile(yy, 90), yy.max()))
names = {1: "Buschlagen", 2: "Lose Steinriegel", 3: "Gabione", 4: "Erddamm pruefen", 5: "Gabione bedingt"}
step = np.where((np.array([-1, -1, -1, 0, 0, 1, 1, 1])[fd[cr, cc_]] != 0) & (np.array([-1, 0, 1, -1, 1, -1, 0, 1])[fd[cr, cc_]] != 0), 1.4142, 1.0)
print("\nUferhoehen-Pruefung: zulaessige Bauhoehe = Uferhoehe - Fliesstiefe (SPS 2006, S. 167/181)")
for k in (1, 2, 3, 5):
    m = cls == k
    for Tr in (10, 20):
        hz = hb[m] - y[Tr][m]
        print("  %-17s T%d: Qp Median %.2f (max %.1f) m3/s | Tiefe Median %.2f m | zul. Hoehe Median %.1f m | Laengenanteil >=1 m: %2.0f %%, >=2 m: %2.0f %%" % (names[k], Tr, np.median(res[Tr][2][m]), res[Tr][2][m].max(), np.median(y[Tr][m]), np.median(hz), 100 * step[m][hz >= 1].sum() / step[m].sum(), 100 * step[m][hz >= 2].sum() / step[m].sum()))
np.save(OUT + "peak.npy", np.c_[tc, cn_up, cnD_up, res[10][0], res[10][1], res[10][2], res[20][2], y[10], y[20]])
