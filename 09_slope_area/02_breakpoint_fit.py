"""
Three-segment fit of the slope-area relation.

Thesis section: Appendix 8.9
Inputs:  sa_res.npy
Outputs: fit3.npy
Usage:   python 02_breakpoint_fit.py sa_res.npy fit3.npy
Original research script: sa/fit3.py. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'sa'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, sys
res=np.load(sys.argv[1]); x=np.log10(res[:,0]); y=np.log10(res[:,1]); w=np.sqrt(res[:,4])
best=None
for i in range(3,len(x)-6):
    for j in range(i+3,len(x)-3):
        sse=0; ps=[]
        for sl in (slice(0,i+1),slice(i,j+1),slice(j,len(x))):
            p=np.polyfit(x[sl],y[sl],1,w=w[sl]); ps.append(p); sse+=np.sum(w[sl]*(np.polyval(p,x[sl])-y[sl])**2)
        if best is None or sse<best[0]: best=(sse,i,j,ps)
sse,i,j,ps=best
print('b1 %.0f m2, b2 %.0f m2 (%.2f ha); theta: %.2f %.2f %.2f'%(10**x[i],10**x[j],10**x[j]/1e4,-ps[0][0],-ps[1][0],-ps[2][0]))
if len(sys.argv)>2: np.save(sys.argv[2],np.array([10**x[i],10**x[j]]))
