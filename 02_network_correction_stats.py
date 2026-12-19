"""
Statistics of the drainage-line network after the orthophoto check (manual
removal of 154 m, see data/manual).

Thesis section: 4.2.2, 5.1.2, Table 4
Inputs:  data/manual/gerinne_massnahmen_bemessung_v11b.gpkg, gerinne_entfernt_v11b.gpkg
Outputs: printed table
Original research script: written for this repository. Inline comments, printed output and
variable / file names are partly German (see README, glossary).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from config import *
sys.path.insert(0, LIB)
_wd = os.path.join(WORK, ''); os.makedirs(os.path.join(_wd, 'fig'), exist_ok=True); os.chdir(_wd)
# ---------------------------------------------------------------------------
import geopandas as gpd

# The orthophoto check (Section 4.2.2) was a manual GIS edit: reaches that run along a
# field edge or a dirt track were removed from the modelled network and one segment was
# cut. Both the corrected network and the removed reaches are provided in data/manual.
NAMES = {1: 'Bed > 20 %: no structure yet (brushwood deferred)', 2: 'Loose boulder checks',
         3: 'Gabion structures', 5: 'Gabion, conditional'}
g = gpd.read_file(MANUAL + 'gerinne_massnahmen_bemessung_v11b.gpkg')
rm = gpd.read_file(MANUAL + 'gerinne_entfernt_v11b.gpkg')
L = g.geometry.length.sum()
print('network after orthophoto check: %.0f m (removed %.1f m)' % (L, rm.geometry.length.sum()))
print('%-52s %8s %7s %14s' % ('Treatment', 'Length', 'Share', 'Boulder checks'))
for k, nm in NAMES.items():
    s = g[g.klasse == k]; l = s.geometry.length.sum()
    print('%-52s %8.0f %6.1f%% %14s' % (nm, l, 100 * l / L, int(s.steinriegel_n.sum()) if k == 2 else '-'))
# Peak discharge, flow depth and admissible height in Table 4 are cell-based statistics
# printed by 04_design/01_design_discharge.py.
