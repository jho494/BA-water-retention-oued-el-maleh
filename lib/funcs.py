"""Helper functions (numba) used by the pipeline. Comments partly German."""
import numpy as np, numba as nb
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
