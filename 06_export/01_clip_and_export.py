"""
Clip the corrected DTM to the catchment, write the catchment polygon and
copy the final layers under their v11 names (as used in the QGIS project).

Thesis section: 4.1.2, Appendix 8.1
Inputs:  DTM_1m_full_detilt.tif, ws_detilt.npy, dst/*
Outputs: DEM_1m_detilt.tif, export/*_v11.*
Original research script: written for this repository (the step had been done interactively). Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import shutil
import numpy as np, rasterio, geopandas as gpd
from rasterio import features
from shapely.geometry import shape
from shapely.ops import unary_union

PAD = 2   # cells of nodata around the catchment

# 1) clip the corrected full-extent DTM to the catchment mask of step 01_dem/04
mask = np.load(WORK + 'ws_detilt.npy')
with rasterio.open(WORK + 'DTM_1m_full_detilt.tif') as ds:
    z = ds.read(1); T = ds.transform; prof = ds.profile
r, c = np.nonzero(mask)
r0, r1, c0, c1 = r.min() - PAD, r.max() + PAD + 1, c.min() - PAD, c.max() + PAD + 1
sub = np.where(mask[r0:r1, c0:c1], z[r0:r1, c0:c1], -99999.0).astype('float32')
T2 = rasterio.Affine(T.a, 0, T.c + c0 * T.a, 0, T.e, T.f + r0 * T.e)
prof.update(height=sub.shape[0], width=sub.shape[1], transform=T2, nodata=-99999.0, dtype='float32', compress='deflate')
with rasterio.open(WORK + 'DEM_1m_detilt.tif', 'w', **prof) as o:
    o.write(sub, 1)
print('catchment DEM %d x %d, %.2f ha' % (sub.shape[0], sub.shape[1], mask.sum() / 1e4))

# 2) final layers under their v11 names (run after steps 02-05)
E = WORK + 'export/'; D = WORK + 'dst/'
os.makedirs(E, exist_ok=True)
v = sub != -99999.0
geoms = [shape(g) for g, val in features.shapes(v.astype('uint8'), mask=v, transform=T2) if val == 1]
gpd.GeoDataFrame({'name': ['Catchment v11'], 'area_ha': [round(v.sum() / 1e4, 2)]},
                 geometry=[unary_union(geoms)], crs=prof['crs']).to_file(E + 'watershed_v11.gpkg', driver='GPKG')
shutil.copy(WORK + 'DEM_1m_detilt.tif', E + 'DEM_1m_detilt.tif')
for a, b in [('gerinne_massnahmen_v3.gpkg', 'gerinne_massnahmen_bemessung_v11.gpkg'),
             ('stauwerk_standorte_v3.gpkg', 'stauwerk_standorte_v11.gpkg'),
             ('gabionen_standorte_v5.gpkg', 'gabionen_standorte_v11.gpkg'),
             ('stauflaechen_gabionen_v5.gpkg', 'stauflaechen_gabionen_v11.gpkg'),
             ('DEM_1m_senkenfrei_v3.tif', 'DEM_1m_senkenfrei_v11.tif'),
             ('flowacc_1m_v3.tif', 'flowacc_1m_v11.tif'),
             ('hangneigung_prozent_geglaettet_v3.tif', 'hangneigung_prozent_geglaettet_v11.tif'),
             ('hangzonen_SPS_v3.tif', 'hangzonen_SPS_v11.tif'),
             ('wassertiefe_gabionen_gefuellt_v5.tif', 'wassertiefe_gabionen_gefuellt_v11.tif'),
             ('sedimentmaechtigkeit_verlandet_v5.tif', 'sedimentmaechtigkeit_verlandet_v11.tif')]:
    if os.path.exists(D + a):
        shutil.copy(D + a, E + b); print('export', b)
    else:
        print('missing (run the earlier steps first):', a)
