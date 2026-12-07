"""
Rule-based selection of hillslope and drainage-line measures after Samaj
Pragati Sahayog (2006), incl. bed slope, bank height, boulder-check spacing
and storage-site test.

Thesis section: 4.2.2, 5.1
Inputs:  DEM_1m_detilt.tif, out/*.npy, ESA WorldCover
Outputs: out/chan.npy, slope.npy, Qann.npy, dams_all.pkl, pond_*.npy
Original research script: scr/02_auswahl.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
"""Schritt 2: Auswahlverfahren nach Samaj Pragati Sahayog (2006), ergaenzt um Nelson (1985)."""
import numpy as np, rasterio, numba as nb, json
from rasterio.warp import reproject, Resampling
from scipy import ndimage

SRC = WORK+"DEM_1m_detilt.tif"
WC = IN_QGIS+"Kontextdaten/ESA_WorldCover_10m_2021_v200_Umgebung.tif"
OUT = WORK+"out/"
R_ANNUAL = 0.325          # m, CHELSA bio12 im Gebiet (324-328 mm)
CH_THR = 5000.0           # m2, Beginn Gerinne (0,5 ha)

with rasterio.open(SRC) as ds:
    z0 = ds.read(1).astype(np.float64); prof = ds.profile; nod = ds.nodata; T = ds.transform; crs = ds.crs
valid = np.isfinite(z0) & (z0 != nod)
H, W = z0.shape
zf = np.load(OUT + "zf.npy"); fd = np.load(OUT + "fd.npy"); acc = np.nan_to_num(np.load(OUT + "acc.npy"))
DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1])

# ---------- Hangneigung (geglaettet, fuer Flaechenzonierung) ----------
def masked_gauss(a, m, s):
    num = ndimage.gaussian_filter(np.where(m, a, 0.0), s); den = ndimage.gaussian_filter(m.astype(float), s)
    return np.where(m, num / np.maximum(den, 1e-9), np.nan)
zs = masked_gauss(z0, valid, 2.0)
gy, gx = np.gradient(zs)
slope = np.hypot(gx, gy) * 100.0
slope[~np.isfinite(slope)] = np.nan
gy1, gx1 = np.gradient(np.where(valid, z0, np.nan)); slope1 = np.hypot(gx1, gy1) * 100

# ---------- Landnutzung -> Abflussbeiwert (SPS 2006, Tab. 3.3, Spalte Clay/Silty Loams) ----------
lc = np.zeros((H, W), np.uint8)
with rasterio.open(WC) as ds:
    reproject(rasterio.band(ds, 1), lc, dst_transform=T, dst_crs=crs, resampling=Resampling.nearest)
lu = np.full((H, W), 1, np.uint8)            # 1 = Weide/Grasland (Standard)
lu[lc == 40] = 0                              # Ackerland
lu[lc == 10] = 2                              # Baumbestand
tab = np.array([[0.50, 0.60, 0.72],           # cultivated 0-5, 5-10, 10-30 %
                [0.30, 0.36, 0.42],           # pasture
                [0.30, 0.35, 0.50]])          # forest
sc = np.digitize(np.nan_to_num(slope), [5, 10])          # >30 % wird wie 10-30 % behandelt
Cmap = tab[lu, sc]; Cmap[~valid] = 0
print("Landnutzung im EZG: Acker %.1f %%, Weide/sonst. %.1f %%, Wald %.1f %%" % tuple(100 * (lu[valid] == k).mean() for k in (0, 1, 2)))
print("mittlerer Abflussbeiwert C (Tab. 3.3): %.2f" % Cmap[valid].mean())

@nb.njit(cache=True)
def accumulate_w(fd, w, order_r, order_c):
    H, W = fd.shape; a = np.zeros((H, W)); dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    for i in range(order_r.size):
        r = order_r[i]; c = order_c[i]; a[r, c] += w[r, c]; k = fd[r, c]
        if k >= 0: a[r + dr[k], c + dc[k]] += a[r, c]
    return a
idx = np.argsort(-zf[valid], kind="stable"); vr, vc = np.nonzero(valid); o_r, o_c = vr[idx], vc[idx]
Cacc = accumulate_w(fd, Cmap, o_r, o_c)                   # Summe C*Flaeche (m2)
Qann = Cacc * R_ANNUAL                                    # m3/Jahr nach Q = C*R*A

# ---------- Gerinnegeometrie ----------
@nb.njit(cache=True)
def main_up(fd, acc, valid):
    H, W = fd.shape; up = -np.ones((H, W), np.int8); best = np.zeros((H, W))
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    for r in range(H):
        for c in range(W):
            k = fd[r, c]
            if k < 0: continue
            rr = r + dr[k]; cc = c + dc[k]
            if acc[r, c] > best[rr, cc]: best[rr, cc] = acc[r, c]; up[rr, cc] = 7 - k   # Richtung vom Ziel zurueck
    return up

@nb.njit(cache=True)
def walk(r, c, dirs, n, zf):
    """n Schritte entlang dirs (fd abwaerts oder up aufwaerts); liefert Endzelle, Weglaenge."""
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1]); L = 0.0
    for i in range(n):
        k = dirs[r, c]
        if k < 0: break
        L += 1.41421356 if (dr[k] != 0 and dc[k] != 0) else 1.0
        r += dr[k]; c += dc[k]
    return r, c, L

@nb.njit(cache=True)
def channel_metrics(chr_, chc, fd, up, zf, z0, valid):
    n = chr_.size
    s_loc = np.zeros(n); s_up = np.zeros(n); hb = np.zeros(n); nx = np.zeros(n); ny = np.zeros(n)
    H, W = zf.shape
    for i in range(n):
        r = chr_[i]; c = chc[i]
        rd, cd, Ld = walk(r, c, fd, 10, zf); ru, cu, Lu = walk(r, c, up, 10, zf)
        s_loc[i] = 100.0 * (zf[ru, cu] - zf[rd, cd]) / max(Ld + Lu, 1.0)
        r3, c3, L3 = walk(r, c, up, 30, zf)
        s_up[i] = 100.0 * (zf[r3, c3] - zf[r, c]) / max(L3, 1.0) if L3 >= 15 else 999.0
        # Fliessrichtung (Zeile, Spalte) und Normale
        vr_ = float(rd - ru); vc_ = float(cd - cu); nrm = np.sqrt(vr_ * vr_ + vc_ * vc_)
        if nrm == 0: vr_ = 1.0; vc_ = 0.0; nrm = 1.0
        vr_ /= nrm; vc_ /= nrm
        nr_ = -vc_; nc_ = vr_; nx[i] = nr_; ny[i] = nc_
        mL = -1e9; mR = -1e9
        for t in range(1, 11):
            a = int(round(r + nr_ * t)); b = int(round(c + nc_ * t))
            if 0 <= a < H and 0 <= b < W and valid[a, b] and z0[a, b] > mL: mL = z0[a, b]
            a = int(round(r - nr_ * t)); b = int(round(c - nc_ * t))
            if 0 <= a < H and 0 <= b < W and valid[a, b] and z0[a, b] > mR: mR = z0[a, b]
        hb[i] = min(mL, mR) - z0[r, c]
    return s_loc, s_up, hb, nx, ny

up = main_up(fd, acc, valid)
ch = valid & (acc >= CH_THR)
chr_, chc = np.nonzero(ch)
s_loc, s_up, hb, nr_, nc_ = channel_metrics(chr_, chc, fd, up, zf, z0, valid)
A_ha = acc[chr_, chc] / 1e4
print("Gerinnezellen (>=0,5 ha):", ch.sum(), "| Sohlgefaelle lokal: Median %.1f %%, Quartile %s" % (np.median(s_loc), np.percentile(s_loc, [10, 25, 75, 90]).round(1)))

# ---------- Zuordnung im Gerinne (SPS 2006, Abschn. 3.6.2, Kap. 9, 10, 12) ----------
# 1 Buschlagen/vegetativ (>20 %), 2 lose Steinriegel (5-20 %, <50 ha), 3 Gabione (<=5 %, >=5 ha),
# 4 Erddamm/Versickerungsdamm pruefen (<=5 %, <5 ha), 5 Gabione bedingt (5-20 %, >=50 ha)
cls = np.where(s_loc > 20, 1, np.where(s_loc > 5, np.where(A_ha < 50, 2, 5), np.where(A_ha >= 5, 3, 4)))
names = {1: "Buschlagen / vegetativ (Sohlgefälle > 20 %)", 2: "Lose Steinriegel (5–20 %, EZG < 50 ha)",
         3: "Gabione (≤ 5 %, EZG ≥ 5 ha)", 4: "Erd-/Versickerungsdamm prüfen (≤ 5 %, EZG < 5 ha)",
         5: "Gabione bedingt (5–20 %, EZG ≥ 50 ha)"}
clsr = np.zeros((H, W), np.uint8); clsr[chr_, chc] = cls
steplen = np.where((DR[fd[chr_, chc]] != 0) & (DC[fd[chr_, chc]] != 0), 1.4142, 1.0); steplen[fd[chr_, chc] < 0] = 1.0
print("\nGerinnelaenge gesamt %.0f m" % steplen.sum())
for k in names:
    m = cls == k
    print("  %-52s %6.0f m (%4.1f %%) | Uferhoehe Median %.1f m, Anteil >=1,5 m: %2.0f %%" % (names[k], steplen[m].sum(), 100 * steplen[m].sum() / steplen.sum(), np.median(hb[m]) if m.any() else 0, 100 * (hb[m] >= 1.5).mean() if m.any() else 0))
# Anzahl Steinriegel: HI = 1 m / Gefaelle, begrenzt 10-50 m, plus 5 m Basisbreite (SPS 2006, S. 168)
m = cls == 2
HI = np.clip(100.0 / s_loc[m], 10, 50)
print("  Steinriegel (1 m hoch): ca. %d Stueck; davon in Gerinnen mit EZG<=2 ha: %d" % (round((steplen[m] / (HI + 5)).sum()), round((steplen[m] / (HI + 5))[A_ha[m] <= 2].sum())))

# ---------- Dammstandorte: Speicher, Erdbau, Speicherverhaeltnis ----------
@nb.njit(cache=True)
def build_inflow(fd, valid):
    H, W = fd.shape; cnt = np.zeros(H * W + 1, np.int64)
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    for r in range(H):
        for c in range(W):
            k = fd[r, c]
            if k >= 0: cnt[(r + dr[k]) * W + (c + dc[k]) + 1] += 1
    ptr = np.cumsum(cnt); lst = np.zeros(ptr[-1], np.int64); pos = ptr[:-1].copy()
    for r in range(H):
        for c in range(W):
            k = fd[r, c]
            if k >= 0:
                t = (r + dr[k]) * W + (c + dc[k]); lst[pos[t]] = r * W + c; pos[t] += 1
    return ptr, lst

@nb.njit(cache=True)
def dam_eval(r, c, nr_, nc_, hF, fb, su, sd, z0, zf, valid, ptr, lst, mark, stamp):
    """Damm mit Stauziel FRL = Sohle + hF, Krone TBL = FRL + fb. Rueckgabe: ok, Kronenlaenge, Erdbau, Speicher, Flaeche, Stauwurzel."""
    H, W = z0.shape
    zb = z0[r, c]; FRL = zb + hF; TBL = FRL + fb
    topw = 0.4 * (hF + fb) + 1.0
    earth = 0.0; crest = 0.0
    q = np.empty(200000, np.int64); qn = 0
    for side in (1, -1):
        closed = False
        for t in range(0 if side == 1 else 1, 151):
            a = int(round(r + side * nr_ * t)); b = int(round(c + side * nc_ * t))
            if a < 0 or a >= H or b < 0 or b >= W or not valid[a, b]: break
            h = TBL - z0[a, b]
            if h <= 0: closed = True; break
            earth += topw * h + 0.5 * (su + sd) * h * h; crest += 1.0
            if zf[a, b] < FRL and mark[a, b] != stamp:
                mark[a, b] = stamp; q[qn] = a * W + b; qn += 1
        if not closed: return False, crest, earth, 0.0, 0.0, 0.0
    vol = 0.0; area = 0.0; i = 0; far = 0.0
    while i < qn:
        t = q[i]; i += 1; a = t // W; b = t % W
        d = FRL - z0[a, b]
        if d > 0: vol += d; area += 1.0
        dist = np.sqrt((a - r) ** 2 + (b - c) ** 2)
        if dist > far: far = dist
        for j in range(ptr[t], ptr[t + 1]):
            u = lst[j]; ua = u // W; ub = u % W
            if zf[ua, ub] < FRL and mark[ua, ub] != stamp and qn < q.size:
                mark[ua, ub] = stamp; q[qn] = u; qn += 1
    return True, crest, earth, vol, area, far

ptr, lst = build_inflow(fd, valid)
mark = np.zeros((H, W), np.int32)
SU, SD, FB = 3.0, 2.5, 1.0     # Boeschungen 1:3 / 1:2,5 (SPS: 1:2,5-4 bzw. 1:2-3), Freibord 1 m
rows = []
stamp = 0
cand = np.nonzero(s_up <= 5.0)[0]
print("\nGerinnezellen mit Sohlgefaelle oberhalb <= 5 %% (30 m): %d" % cand.size)
for i in cand:
    for hF in (2.0, 3.0):
        stamp += 1
        ok, crest, earth, vol, area, far = dam_eval(chr_[i], chc[i], nr_[i], nc_[i], hF, FB, SU, SD, z0, zf, valid, ptr, lst, mark, stamp)
        if not ok or earth <= 0: continue
        r, c = chr_[i], chc[i]
        rows.append(dict(i=int(i), r=int(r), c=int(c), x=T.c + c + .5, y=T.f - r - .5, h_stau=hF, ezg_ha=acc[r, c] / 1e4, sohlgef_ob=s_up[i], sohlgef_lok=s_loc[i],
                         ufer_m=hb[i], krone_m=crest, erdbau_m3=earth * 1.0, speicher_m3=vol, flaeche_m2=area, stau_m=far,
                         q_jahr_m3=Qann[r, c], c_mittel=Cacc[r, c] / acc[r, c]))
import pandas as pd
df = pd.DataFrame(rows)
df["sv"] = df.speicher_m3 / df.erdbau_m3
df["q40"] = 0.4 * df.q_jahr_m3
df["q_nelson"] = 0.05 * R_ANNUAL * df.ezg_ha * 1e4          # 5 % Abfluss (Nelson 1985, Tab. 2: 0-7,5 %)
df["fuellgrad_sps"] = df.q_jahr_m3 / df.speicher_m3
print("bewertete Damm-Varianten:", len(df), "| geschlossen:", len(df))
df.to_pickle(OUT + "dams_all.pkl")
np.save(OUT + "chan.npy", np.c_[chr_, chc, s_loc, s_up, hb, A_ha, cls, nr_, nc_])
np.save(OUT + "slope.npy", slope); np.save(OUT + "Qann.npy", Qann)
print(df.describe().T[["min", "50%", "max"]].round(2))

# ---------- Flaechenzonen (SPS 2006, 3.6.1): <10 % Konturwall, 10-25 % Konturgraben, >25 % vegetativ ----------
zone = np.zeros((H, W), np.uint8)
zone[valid & (slope < 10)] = 1; zone[valid & (slope >= 10) & (slope <= 25)] = 2; zone[valid & (slope > 25)] = 3
print("\nFlaechenzonen:", {k: "%.1f ha (%.0f %%)" % ((zone == k).sum() / 1e4, 100 * (zone == k).sum() / valid.sum()) for k in (1, 2, 3)})
p = prof.copy(); p.update(dtype="uint8", nodata=0, compress="deflate")
with rasterio.open(OUT + "hangzonen_SPS_v3.tif", "w", **p) as dst: dst.write(zone, 1)
p2 = prof.copy(); p2.update(dtype="float32", nodata=-99999.0, compress="deflate")
with rasterio.open(OUT + "hangneigung_prozent_geglaettet_v3.tif", "w", **p2) as dst: dst.write(np.where(valid, np.nan_to_num(slope), -99999.0).astype("float32"), 1)

# ---------- Ausgehobene Teiche (SPS 2006, Kap. 14): Gelaende <= 2 %, EZG <= 5 ha, nicht im Hauptgerinne ----------
vm = valid.astype(float)
for win, thr in ((21, 2.0), (21, 5.0)):
    ms = ndimage.uniform_filter(np.where(valid, np.nan_to_num(slope1), 0), win) / np.maximum(ndimage.uniform_filter(vm, win), 1e-9)
    full = ndimage.uniform_filter(vm, win) > 0.99
    amax = ndimage.maximum_filter(acc, win)
    okp = full & (ms <= thr)
    print("Teich-Flaechen (mittl. Gefaelle <= %.0f %% im %d-m-Fenster): %.2f ha; davon mit Zufluss 0,2-5 ha: %.2f ha; mit Zufluss >=0,5 ha: %.2f ha" % (thr, win, okp.sum() / 1e4, (okp & (amax >= 2000) & (amax <= 50000)).sum() / 1e4, (okp & (amax >= 5000) & (amax <= 50000)).sum() / 1e4))
    np.save(OUT + "pond_%d.npy" % int(thr), np.stack([okp, ms, amax]))
