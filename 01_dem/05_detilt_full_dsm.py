"""
Apply the tilt correction of step 03 to the full-extent surface model (DSM),
used for the access track.

Thesis section: 4.1.2, Appendix 8.1
Inputs:  GIS-Stand/weg/dsm_1m_full.tif (IN_GIS), plane_full.npy
Outputs: road/dsm_1m_full_detilt.tif
Original research script: written for this repository (the step had been done interactively). Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, 'road'); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio

# same plane as for the terrain model (01_dem/03_detilt_full_dtm.py)
c = np.load(WORK + 'plane_full.npy'); X0, Y0 = c[3], c[4]
with rasterio.open(IN_GIS + 'GIS-Stand/weg/dsm_1m_full.tif') as ds:
    z = ds.read(1).astype(float); T = ds.transform; prof = ds.profile; v = z != ds.nodata
H, W = z.shape; rr, cc = np.mgrid[0:H, 0:W]
X = T.c + (cc + .5) * T.a; Y = T.f + (rr + .5) * T.e
zc = np.where(v, z - (c[0] + c[1] * (X - X0) + c[2] * (Y - Y0)), -99999.0)
prof.update(dtype='float32', nodata=-99999.0)
with rasterio.open('dsm_1m_full_detilt.tif', 'w', **prof) as o:
    o.write(zc.astype('float32'), 1)
print('DSM corrected:', zc.shape)
