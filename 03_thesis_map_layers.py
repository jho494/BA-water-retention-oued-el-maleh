"""
Layers for the thesis maps added in December 2026 and the related figures in the text:
keypoints (Figure 19), guideline-row sections on the ridges re-evaluated on the corrected
model (Section 5.1.3), difference UAV DTM - GLO-30 before and after the tilt correction
(Figure 15), surface minus terrain model > 0.5 m (Appendix Figure A.10) and the sandbag
check dams that lie within the future sediment wedges of the gabions (Section 5.1.2, 7.2).

Thesis section: 4.1.2, 4.2.4, 5.1.2, 5.1.3, 7.2; Figures 15, 19, A.10; Table A.9
Inputs:  DEM_1m_detilt.tif, DTM_1m_full_detilt.tif, plane_full.npy (01_dem/03),
         road/dsm_1m_full_detilt.tif (01_dem/05), export/watershed_v11.gpkg,
         export/stauflaechen_gabionen_v11.gpkg (06_export/01), sand/sandsack_v11.gpkg (08_sandbags/02),
         MCDA_Output/v7_keyline/keyline_v7.gpkg and MCDA_Output/v11_detilt/ref/GLO30_N33W008.tif (IN_QGIS)
Outputs: maps/keypoints_v11.gpkg, maps/guideline_rows_v11.gpkg, maps/diff_uav_glo30_before.tif,
         maps/diff_uav_glo30_after.tif, maps/dsm_minus_dtm_gt05.tif; printed counts
Written for this repository. The keypoints are those printed by
05_gabions/08_keypoints_dam_test.py new; K4-K6 are numbered by increasing contributing area.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.chdir(_wd)
# ---------------------------------------------------------------------------
import numpy as np, rasterio, geopandas as gpd
from rasterio.transform import Affine
from rasterio.warp import reproject, Resampling
from rasterio.features import geometry_mask
from scipy.ndimage import uniform_filter
from shapely.geometry import Point

M = WORK + 'maps/'; os.makedirs(M, exist_ok=True)
ws = gpd.read_file(WORK + 'export/watershed_v11.gpkg').geometry.iloc[0]

def read(p):
    d = rasterio.open(p); a = d.read(1).astype(float); a[a == d.nodata] = np.nan; return d, a

# --- 1 Keypoints (output of 05_gabions/08_keypoints_dam_test.py new) -----------------
# x, y, contributing area (ha), bed slope above -> below (%), category, storage ratio of a 3 m dam
KP = [('K1', 675908, 3687442, 82.7, 3.8, 1.7, 'A', 3.7), ('K2', 675510, 3686820, 26.9, 7.3, 3.3, 'B', 2.2),
      ('K3', 675751, 3687201, 3.8, 7.3, 3.6, 'B', 2.6), ('K4', 674983, 3686850, 4.4, 15.7, 9.1, 'C', 1.0),
      ('K5', 675235, 3687077, 4.6, 18.1, 11.5, 'C', 0.9), ('K6', 675036, 3686455, 5.1, 10.6, 7.0, 'C', 1.3)]
kp = gpd.GeoDataFrame([dict(kp=k, ezg_ha=a, slope_above=s1, slope_below=s2, cat=c, ratio3m=r)
                       for k, x, y, a, s1, s2, c, r in KP],
                      geometry=[Point(x, y) for _, x, y, *_ in KP], crs='EPSG:32629')
kp['label'] = kp.kp + ' (' + kp.cat + ', ' + kp.ratio3m.map(lambda v: f'{v:.1f}') + ':1)'
kp.to_file(M + 'keypoints_v11.gpkg', layer='keypoints', driver='GPKG')

# --- 2 Guideline-row sections on the ridges, re-evaluated on the corrected model -------
# mean gradient along each row section: model smoothed over 11 m, elevation change per 5 m
dsD, dem = read(WORK + 'DEM_1m_detilt.tif'); m = np.isfinite(dem)
zs = uniform_filter(np.nan_to_num(dem), 11) / np.maximum(uniform_filter(m.astype(float), 11), 1e-9)
zs[uniform_filter(m.astype(float), 11) == 0] = np.nan
inv = ~dsD.transform
def profile(g):
    v = []
    for d in np.arange(0, g.length + 1e-9, 1.0):
        p = g.interpolate(d); c, r = inv * (p.x, p.y); v.append(zs[int(r), int(c)])
    return np.array(v)
rows = gpd.read_file(IN_QGIS + 'MCDA_Output/v7_keyline/keyline_v7.gpkg', layer='baumreihen_keyline_muster')
g = np.array([np.nanmean(np.abs(np.diff(profile(x)[::5])) / 5 * 100) for x in rows.geometry])
inside = np.array([ws.contains(x.interpolate(0.5, normalized=True)) for x in rows.geometry])
rows['grad_detilt_pct'] = g.round(2)
rows['klasse'] = np.where(~inside, 'outside catchment', np.where(g <= 3, '≤ 3 %', np.where(g <= 5, '3–5 %', '> 5 %')))
rows.to_file(M + 'guideline_rows_v11.gpkg', layer='guideline_rows', driver='GPKG')
print('guideline-row sections:', rows.klasse.value_counts().to_dict())
print('length of sections <= 3 %%: %.0f m' % rows.laenge_m[rows.klasse == '≤ 3 %'].sum())

# --- 3 Difference UAV DTM - GLO-30 before and after the tilt correction (30 m cells) ---
dT, dtm = read(WORK + 'DTM_1m_full_detilt.tif'); T = dT.transform; H, W = dtm.shape
c = np.load(WORK + 'plane_full.npy'); X0, Y0 = c[3], c[4]
rr, cc = np.mgrid[0:H, 0:W]; X = T.c + cc + .5; Y = T.f - rr - .5
raw = dtm + c[0] + c[1] * (X - X0) + c[2] * (Y - Y0)
k = 30; H2, W2 = H // k, W // k; T30 = Affine(30, 0, T.c, 0, -30, T.f)
def agg(a):
    a = a[:H2 * k, :W2 * k].reshape(H2, k, W2, k); n = np.isfinite(a).sum((1, 3))
    return np.where(n >= 0.8 * k * k, np.nansum(a, (1, 3)) / np.maximum(n, 1), np.nan)
r = rasterio.open(IN_QGIS + 'MCDA_Output/v11_detilt/ref/GLO30_N33W008.tif'); G = np.full((H2, W2), np.nan)
reproject(r.read(1).astype(float), G, src_transform=r.transform, src_crs=r.crs, dst_transform=T30,
          dst_crs=dT.crs, resampling=Resampling.average, dst_nodata=np.nan)
before = agg(raw) - G; after = agg(dtm) - G
off = np.nanmean(before)
print('UAV - GLO-30, 30 m cells: before mean %.1f m (offset removed for the map), SD %.2f m; after mean %.2f m, SD %.2f m'
      % (off, np.nanstd(before), np.nanmean(after), np.nanstd(after)))
p30 = dict(driver='GTiff', height=H2, width=W2, count=1, dtype='float32', crs=dT.crs, transform=T30, nodata=-9999)
for name, a in [('before', before - off), ('after', after)]:
    with rasterio.open(M + f'diff_uav_glo30_{name}.tif', 'w', **p30) as o:
        o.write(np.where(np.isfinite(a), a, -9999).astype('float32'), 1)

# --- 4 Surface minus terrain model > 0.5 m within the catchment ------------------------
_, dsm = read(WORK + 'road/dsm_1m_full_detilt.tif')
h = dsm - dtm; wm = geometry_mask([ws], out_shape=(H, W), transform=T, invert=True)
hv = np.where(wm & (h > 0.5), h, np.nan)
print('share of catchment with DSM - DTM > 0.5 m: %.1f %%' % (100 * np.isfinite(hv).sum() / wm.sum()))
with rasterio.open(M + 'dsm_minus_dtm_gt05.tif', 'w', **dict(p30, height=H, width=W, transform=T, compress='lzw')) as o:
    o.write(np.where(np.isfinite(hv), hv, -9999).astype('float32'), 1)

# --- 5 Sandbag check dams within the future sediment wedges of the gabions -------------
ax = gpd.read_file(WORK + 'sand/sandsack_v11.gpkg', layer='achsen')
ax = ax[(ax.prioritaet < 3) & (ax.stufe == 'Stufe 1')]
wedge = gpd.read_file(WORK + 'export/stauflaechen_gabionen_v11.gpkg', layer='verlandet')
hit = gpd.sjoin(ax, wedge[['nr', 'geometry']], predicate='intersects')
ids = sorted(set(hit.id))
print('first-stage sandbag check dams: %d; within gabion sediment wedges: %d (gabions %s), storage %.0f m3'
      % (len(ax), len(ids), ', '.join(sorted(set(hit.nr))), ax[ax.id.isin(ids)].stau_m3_dem.sum()))
