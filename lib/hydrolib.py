"""Helper functions (numba) used by the pipeline. Comments partly German."""
import numpy as np, heapq, numba as nb
from scipy import ndimage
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

