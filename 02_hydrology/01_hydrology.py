"""
Depression filling (priority flood + epsilon), D8 flow directions, flow
accumulation.

Thesis section: 4.2.1
Inputs:  DEM_1m_detilt.tif
Outputs: out/zf.npy, fd.npy, acc.npy
Original research script: scr/01_hydrologie.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
"""Schritt 1: Senken fuellen (Priority-Flood + epsilon), D8, Abflussakkumulation, Gerinne, Sohlgefaelle."""
import numpy as np, rasterio, heapq, numba as nb
from scipy import ndimage

SRC = WORK+"DEM_1m_detilt.tif"
OUT = WORK+"out/"
import os; os.makedirs(OUT, exist_ok=True)

with rasterio.open(SRC) as ds:
    z0 = ds.read(1).astype(np.float64); prof = ds.profile; nod = ds.nodata; T = ds.transform
valid = np.isfinite(z0) & (z0 != nod)
H, W = z0.shape
print("shape", z0.shape, "valid", valid.sum(), "min/max", z0[valid].min(), z0[valid].max(), "crs", prof["crs"])

DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
DD = np.sqrt(DR**2 + DC**2)

def priority_flood(z, valid, eps=1e-4):
    """Barnes et al. 2014, Priority-Flood+epsilon. Randzellen = gueltige Zellen neben NoData/Bildrand."""
    H, W = z.shape
    zf = z.copy(); done = np.zeros((H, W), bool); pq = []
    edge = valid & ~ndimage.binary_erosion(valid, structure=np.ones((3, 3)), border_value=0)
    for r, c in zip(*np.nonzero(edge)):
        heapq.heappush(pq, (zf[r, c], r, c)); done[r, c] = True
    while pq:
        e, r, c = heapq.heappop(pq)
        for k in range(8):
            rr, cc = r + DR[k], c + DC[k]
            if 0 <= rr < H and 0 <= cc < W and valid[rr, cc] and not done[rr, cc]:
                done[rr, cc] = True
                if zf[rr, cc] <= e: zf[rr, cc] = e + eps
                heapq.heappush(pq, (zf[rr, cc], rr, cc))
    return zf

zf = priority_flood(z0, valid)
d = zf - z0
print("gefuellte Zellen (>1 mm):", int((d[valid] > 1e-3).sum()), "max Fuelltiefe %.2f m" % d[valid].max(), "Fuellvolumen %.0f m3" % d[valid].sum())

@nb.njit(cache=True)
def d8(zf, valid):
    H, W = zf.shape
    fd = -np.ones((H, W), np.int8)
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    for r in range(H):
        for c in range(W):
            if not valid[r, c]: continue
            best = 0.0; bk = -1
            for k in range(8):
                rr = r + dr[k]; cc = c + dc[k]
                if rr < 0 or rr >= H or cc < 0 or cc >= W or not valid[rr, cc]: continue
                dist = 1.41421356 if (dr[k] != 0 and dc[k] != 0) else 1.0
                s = (zf[r, c] - zf[rr, cc]) / dist
                if s > best: best = s; bk = k
            fd[r, c] = bk
    return fd

@nb.njit(cache=True)
def accumulate(fd, valid, order_r, order_c):
    H, W = fd.shape
    acc = np.zeros((H, W), np.float64)
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    for i in range(order_r.size):
        r = order_r[i]; c = order_c[i]
        acc[r, c] += 1.0
        k = fd[r, c]
        if k >= 0:
            acc[r + dr[k], c + dc[k]] += acc[r, c]
    return acc

fd = d8(zf, valid)
idx = np.argsort(-zf[valid], kind="stable")
rr, cc = np.nonzero(valid)
acc = accumulate(fd, valid, rr[idx], cc[idx])
acc[~valid] = np.nan
no_out = valid & (fd < 0)
print("Zellen ohne Abfluss (Auslaesse am Rand):", int(no_out.sum()))
top = np.argsort(-np.nan_to_num(acc[no_out]))[:5]
orr, occ = np.nonzero(no_out)
for i in top:
    r, c = orr[i], occ[i]
    print("  Auslass: %.1f ha bei x=%.1f y=%.1f z=%.2f" % (acc[r, c] / 1e4, T.c + c + .5, T.f - r - .5, z0[r, c]))
print("max flowacc %.2f ha von %.2f ha gesamt" % (np.nanmax(acc) / 1e4, valid.sum() / 1e4))

np.save(OUT + "zf.npy", zf); np.save(OUT + "fd.npy", fd); np.save(OUT + "acc.npy", acc)
p = prof.copy(); p.update(dtype="float32", nodata=-99999.0, compress="deflate")
with rasterio.open(OUT + "flowacc_1m_v3.tif", "w", **p) as dst:
    a = np.where(valid, acc, -99999.0).astype("float32"); dst.write(a, 1)
with rasterio.open(OUT + "DEM_1m_senkenfrei_v3.tif", "w", **p) as dst:
    dst.write(np.where(valid, zf, -99999.0).astype("float32"), 1)
