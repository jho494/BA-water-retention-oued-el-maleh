"""Paths used by all scripts. Adjust the four input folders to your local copy of the data.

All intermediate and result files are written below WORK. The scripts keep the
folder layout of the original working directory (out/, dst/, export/, sand/, ...).
"""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))

# --- input data (not part of the repository, see README) ---
IN_QGIS    = os.path.join(ROOT, 'data', 'qgis') + '/'      # QGIS project folder "V2" (MCDA_Output/, Kontextdaten/)
IN_GIS     = os.path.join(ROOT, 'data', 'gis') + '/'       # field/GIS data (GIS-Stand/, Lagekarte/)
IN_CLIMATE = os.path.join(ROOT, 'data', 'climate') + '/'   # ERA5 hourly precipitation (Open-Meteo JSON)
IN_PIX4D   = os.path.join(ROOT, 'data', 'pix4d') + '/'     # Pix4D project output (3_dsm_ortho/...)
MANUAL     = os.path.join(ROOT, 'data', 'manual') + '/'    # manual GIS edits (included in the repository)

# --- working / output directory ---
WORK = os.path.join(ROOT, 'work') + '/'
LIB  = os.path.join(ROOT, 'lib')
os.makedirs(WORK, exist_ok=True)
