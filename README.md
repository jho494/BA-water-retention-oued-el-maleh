# Rule-based siting of water retention structures – Oued El Maleh sub-catchment

Scripts of the bachelor thesis

> Hölzel, J. (2027): *Selecting Water Retention Structures for the Restoration of a Degraded Semi-Arid Sub-Catchment: A UAV- and GIS-Based Assessment in the Oued El Maleh Basin, Morocco.* Bachelor thesis, Department of Forestry and Environment, Eberswalde University for Sustainable Development (HNEE).

The scripts derive all quantitative results of the thesis from a 1 m UAV elevation model of an
83.2 ha sub-catchment: the correction of the elevation model, flow routing, the rule-based
selection of hillslope and drainage-line measures after Samaj Pragati Sahayog (2006), design
discharges and the bank-height check, the gabion sites, the water balance, the sandbag check
dams of the headwater units, the slope–area analysis and the drainage of the access track.
Scripts that only draw figures are not included; the figures of the thesis were produced from
the result layers of these scripts.

The scripts were written with the assistance of an AI language model (Claude, Anthropic) on the
basis of the rules and sources named in the thesis. The author specified the procedure, checked
the results for plausibility against the terrain and had them corrected where they were not
plausible (thesis, Section 4.2).

## Status of the code

These are the research scripts as they were used for the thesis, collected in the order of the
analysis and given a common path configuration. They were not refactored. Inline comments,
printed output and many variable and file names are in German (glossary below). Two steps that
had been carried out interactively were rewritten as scripts for this repository
(`06_export/01_clip_and_export.py`) or are provided as data (`data/manual`, orthophoto check).
The core chain `01_dem` → `06_export` was re-run from the input data with this repository and
reproduces the elevation model and the result layers of the thesis.

## Installation

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip ...
```

## Input data

The input data are not part of the repository (size, third-party licences). Paths are set in
`config.py`; by default they are expected below `data/`:

| Folder (config) | Files used |
|---|---|
| `data/pix4d` (`IN_PIX4D`) | `3_dsm_ortho/extras/dtm/malin2_dtm.tif` – Pix4D terrain model of the UAV survey |
| `data/qgis` (`IN_QGIS`) | `MCDA_Output/DEM_filled_1m.tif` (catchment grid of the first analysis), `MCDA_Output/v11_detilt/ref/GLO30_N33W008.tif` and `N33W008.hgt` (Copernicus GLO-30, SRTM), `Kontextdaten/ESA_WorldCover_10m_2021_v200_Umgebung.tif`, earlier layers used by single scripts (`v7_keyline`, `v8_figures`, `v10_sandsack`) |
| `data/climate` (`IN_CLIMATE`) | `openmeteo_era5_hourly_precip_1991_2020.json` – ERA5 hourly precipitation for the grid cell of the site (Open-Meteo archive API) |
| `data/gis` (`IN_GIS`) | `GIS-Stand/gerinnekoepfe/gerinnekoepfe.gpkg` (channel heads mapped on the orthophoto), `Lagekarte/sub_track.gpkg`, `sub_outlet.gpkg`, `sub_boundary.gpkg`, `GIS-Stand/figures.gpkg`, `GIS-Stand/ortho_060m.tif`, `GIS-Stand/weg/dsm_1m_full.tif` (Pix4D surface model on the full 1 m grid) |
| `data/manual` (included) | drainage network after the orthophoto check and the removed reaches (154 m); flow paths from the mapped channel heads to the network (`junctions.gpkg`, `new_heads.csv`), edited by hand after the orthophoto check |

The UAV data and derived layers are available from the author on request.

## Running

Run the scripts from the repository root in this order (the sequence that reproduces the thesis):

```
python 01_dem/01_resample_dtm.py
python 01_dem/03_detilt_full_dtm.py
python 01_dem/04_catchment_mask.py
python 01_dem/05_detilt_full_dsm.py
python 06_export/01_clip_and_export.py          # writes the catchment DEM
python 02_hydrology/01_hydrology.py
python 03_rules/01_selection_rules.py
python 03_rules/02_export_layers.py
python 04_design/01_design_discharge.py
python 05_gabions/01_gabion_sites.py            # ... then 02 to 07 in order
python 06_export/01_clip_and_export.py          # again: final layers under their v11 names
python 06_export/02_network_correction_stats.py
python 07_runoff_balance/01_sites_table.py      # then 03, 04, 05 (02 is imported by 03)
python 08_sandbags/01_units_and_channels.py
python 08_sandbags/02_place_check_dams.py work/sand/sandsack_v11.gpkg
python 09_slope_area/01_slope_area.py           # then 02 (arguments), 03
python 10_channel_heads/01_channel_heads.py
python 11_access_track/01_track_catchment.py    # then 02 to 07
python 06_export/03_thesis_map_layers.py       # layers of Figures 15, 19, A.10 (after 08_sandbags)
```

All outputs are written below `work/`.
`05_gabions/08_keypoints_dam_test.py` takes the argument `new`; its keypoints are written as a layer by `06_export/03_thesis_map_layers.py`.
Scripts that need arguments state the usage in their header.

## Scripts

| Script | Purpose | Thesis |
|---|---|---|
| `01_dem/01_resample_dtm.py` | Resample the Pix4D terrain model (DTM) to a 1 m grid aligned with the catchment grid; compares bilinear and average resampling | 4.1.2, 4.2.1 |
| `01_dem/03_detilt_full_dtm.py` | Tilt correction of the full-extent 1 m DTM against Copernicus GLO-30 (with SRTM as check), incl. bootstrap confidence interval of the tilt | 4.1.2 |
| `01_dem/04_catchment_mask.py` | Delineate the sub-catchment above the outlet on the raw and on the corrected model (83.2 ha instead of 84.2 ha) | 4.1.2, 3.5 |
| `01_dem/05_detilt_full_dsm.py` | Apply the tilt correction of step 03 to the full-extent surface model (DSM), used for the access track | 4.1.2, Appendix 8.1 |
| `02_hydrology/01_hydrology.py` | Depression filling (priority flood + epsilon), D8 flow directions, flow accumulation | 4.2.1 |
| `03_rules/01_selection_rules.py` | Rule-based selection of hillslope and drainage-line measures after Samaj Pragati Sahayog (2006), incl. bed slope, bank height, boulder-check spacing and storage-site test | 4.2.2, 5.1 |
| `03_rules/02_export_layers.py` | Export the drainage-line segments and storage-site candidates as GeoPackages and the slope classes as raster | 5.1 |
| `04_design/01_design_discharge.py` | Design rainfall (ERA5 + Gumbel, Casablanca IDF), curve numbers, time of concentration, peak discharge (rational method), Manning flow depth and admissible structure height (bank-height check) | 4.2.3, 5.1 |
| `05_gabions/01_gabion_sites.py` | Gabion site search in the drainage lines (bank height, storage, spacing) | 5.1.3 |
| `05_gabions/02_gabion_sites_supplement.py` | Additional gabion sites in boulder-check reaches (S-sites) | 5.1.3 |
| `05_gabions/03_ponds_water_balance.py` | Ponded areas (water-filled and silted-up) and daily water balance 1991-2020 for the gabions | 5.2 |
| `05_gabions/04_gabion_cleanup.py` | Remove or move gabion sites that lie in the backwater of more efficient structures | 5.1.3 |
| `05_gabions/05_gabion_sites_S5_S7.py` | Add sites S5-S7 in the side channel and repeat the clean-up | 5.1.3 |
| `05_gabions/06_gabion_sites_final.py` | Final gabion site set on the corrected elevation model (20 sites in gabion reaches, 6 in boulder-check reaches), material demand and ponded areas | 5.1.3, Appendix 8.2, 8.3 |
| `05_gabions/07_ponds_water_balance_final.py` | Ponded areas (water depth and sediment thickness rasters) and daily water balance for the final site set (run after 06) | 5.2 |
| `05_gabions/08_keypoints_dam_test.py` | Keypoints and dam test (storage behind a dam at the keypoints of the valleys) | Appendix 8.7 |
| `06_export/01_clip_and_export.py` | Clip the corrected DTM to the catchment, write the catchment polygon and copy the final layers under their v11 names (as used in the QGIS project) | 4.1.2, Appendix 8.1 |
| `06_export/02_network_correction_stats.py` | Statistics of the drainage-line network after the orthophoto check (manual removal of 154 m, see data/manual) | 4.2.2, 5.1.2, Table 4 |
| `06_export/03_thesis_map_layers.py` | Layers for the maps of the thesis: keypoints, guideline-row sections re-evaluated on the corrected model, difference UAV DTM − GLO-30 before and after the tilt correction, surface minus terrain model > 0.5 m; counts the sandbag check dams within the future sediment wedges of the gabions | 4.1.2, 4.2.4, 5.1.2, 5.1.3, 7.2, Figures 15, 19, A.10, Table A.9 |
| `07_runoff_balance/01_sites_table.py` | Contributing area and storage of each gabion site for the water balance | 5.2 |
| `07_runoff_balance/02_simulation.py` | Daily runoff and storage simulation 1991-2020 (curve number, ERA5) | 5.2 |
| `07_runoff_balance/03_scenarios.py` | Scenario runs (curve number, antecedent moisture) | 5.2, Table 8 |
| `07_runoff_balance/04_depth.py` | Water depth and volume curves of the gabion ponds | 5.2 |
| `07_runoff_balance/05_design_sensitivity.py` | Sensitivity of the design event (ERA5 vs. Casablanca IDF) | 5.2, 6.2 |
| `08_sandbags/01_units_and_channels.py` | Headwater units and channels for the sandbag check dams on the corrected model | Appendix 8.8 |
| `08_sandbags/02_place_check_dams.py` | Placement of the sandbag check dams (deposit at 2/3 of bed slope, spacing L = 3H/S) and reserve positions after Heede; construction type and spillway check | 4.2.3, Appendix 8.8 |
| `09_slope_area/01_slope_area.py` | Slope-area analysis of the drainage network | Appendix 8.9 |
| `09_slope_area/02_breakpoint_fit.py` | Three-segment fit of the slope-area relation | Appendix 8.9 |
| `09_slope_area/03_threshold_sensitivity.py` | Sensitivity of the network and the measures to the channel threshold (0.25-2 ha) | Appendix 8.9, Table A.10 |
| `10_channel_heads/01_channel_heads.py` | Contributing area and flow distance of the channel heads mapped on the orthophoto | 4.2.2, Appendix 8.9 |
| `11_access_track/01_track_catchment.py` | Area draining onto the access track | Appendix 8.1, 7.2 |
| `11_access_track/02_track_exits.py` | Points where track runoff enters the drainage network | Appendix 8.1 |
| `11_access_track/03_full_extent_flow.py` | Flow routing on the full-extent model (track outside the catchment) | Appendix 8.1 |
| `11_access_track/04_full_extent_track.py` | Track catchment on the full-extent model | Appendix 8.1 |
| `11_access_track/05_water_bars.py` | Water-bar positions sized by the runoff of a 10-year daily rainfall | Appendix 8.1, 7.2 |
| `11_access_track/06_erosion_risk.py` | Runoff concentration along the track | Appendix 8.1 |
| `11_access_track/07_track_grade.py` | Longitudinal grade of the track on the raw and corrected model | Appendix 8.1 |
| `lib/hydrolib.py`, `lib/funcs.py` | Priority-flood filling, D8, accumulation, path walking, pool filling (numba) | – |

## Glossary of German names

| German | English |
|---|---|
| Gerinne, Rinne | channel, drainage line |
| Massnahme | measure |
| Hang, Hangneigung, Hangzonen | hillslope, ground slope, slope classes |
| Sohlgefälle (sohlgef) | bed slope |
| Uferhöhe | bank height |
| Einzugsgebiet (EZG) | contributing area / catchment |
| Steinriegel | loose boulder check |
| Gabione | gabion structure |
| Buschlagen | brushwood checks |
| Sandsack(-sperre) | sandbag check dam |
| Stauwerk, Stauraum, Stauflächen | storage structure, storage volume, ponded areas |
| verlandet, Sedimentmächtigkeit | silted up, sediment thickness |
| Wassertiefe, Fließtiefe | water depth, flow depth |
| Bemessung, zul. Bauhöhe | design, admissible structure height |
| senkenfrei | depression-filled |
| Weg, Weg-Einzugsgebiet | (access) track, area draining onto the track |
| Gerinneköpfe | channel heads |
| Teilgebiete | sub-units (headwater units) |
| Auslass | outlet |

## Licence

Code: MIT (see `LICENSE`). Data in `data/manual`: CC BY 4.0, © Johannes Hölzel.
