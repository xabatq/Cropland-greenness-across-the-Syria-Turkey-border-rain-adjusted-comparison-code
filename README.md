# Cropland greenness across the Syria–Turkey border: rain-adjusted comparison — code

Python code accompanying the paper

> Ghamari, K. and Seyedzahedi, A. (2026). *Cropland greenness diverges across the Syria–Turkey border since the mid-2010s: a rain-adjusted cross-border comparison.* (submitted)

The scripts download and process MODIS NDVI, ESA CCI land cover, three precipitation products
(CHIRPS, IMERG, ERA5-Land), GHCN-Daily stations, VIIRS night lights and UCDP conflict events, run the
border-discontinuity-style comparison and robustness tests, and produce all figures of the paper.

**Authors**
- Khabat Ghamari (corresponding author, ghamari.kh@ut.ac.ir) — Kurdistan Provincial Meteorological Office, Iran Meteorological Organization, Sanandaj, Iran
- Asrin Seyedzahedi — Physics Department, University of Kurdistan, Sanandaj, Iran

Cite this software via `CITATION.cff` (GitHub "Cite this repository") or the Zenodo DOI (add after release).

## Repository layout

```
scripts/          all Python scripts (run from one working directory; see below)
requirements.txt  Python dependencies
CITATION.cff      citation metadata
.zenodo.json      Zenodo metadata
LICENSE           MIT
```

No data are included. All inputs are public and free; see *Data sources*.

## Setup

```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Tested with Python 3.8 on Windows. Maps use `basemap` (not cartopy).

**Credentials (never commit them).**
- NASA Earthdata (MODIS, IMERG, VIIRS): create a free account at https://urs.earthdata.nasa.gov. On first run `earthaccess.login()` asks for username/password in your terminal and stores them in `~/.netrc` (outside the repository). If you get 401/403 errors, authorize the *LP DAAC Data Pool* application in your Earthdata profile.
- Copernicus CDS (ERA5-Land): free account, API key in `~/.cdsapirc`.

## Data sources

| Data | Provider | Used by |
|---|---|---|
| MOD13C2 / MYD13C2 v6.1 monthly NDVI, 0.05° | NASA LP DAAC | task1, task1b |
| ESA CCI / C3S Land Cover (300 m; v2.0.7cds to 2015, v2.1.1 from 2016) | ESA CCI, Copernicus C3S CDS (manual download of the area subset) | task1e |
| CHIRPS v3 (and v2.0) | Climate Hazards Center, UCSB | task1f |
| ERA5-Land | ECMWF / Copernicus CDS | task3a |
| GPM IMERG Final v07 monthly | NASA GES DISC | task3c |
| GHCN-Daily | NOAA NCEI | task4 |
| VIIRS VNP46A4 night lights | NASA Black Marble / LAADS DAAC | task6 |
| UCDP GED (manual CSV download) | Uppsala Conflict Data Program, https://ucdp.uu.se/downloads/ | task7, task7b |

Please follow each provider's citation and licence requirements. In particular, UCDP requires its
dataset citation (and a funding statement) when the data are used.

## Run order

Run all scripts from one working directory (they import each other and look for earlier outputs
in the current folder and subfolders). Copy the `scripts/` files there, or run `python scripts/<name>.py` from the data directory with `scripts/` on `PYTHONPATH`.

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `task1_mod13c2_earthaccess.py` (`estimate`, `download`, `combine`) | Terra MODIS NDVI/EVI subset to the study region | `mod13c2_midEast_monthly.nc` |
| 1b | `task1b_myd13c2_aqua.py` | Aqua MODIS and Terra–Aqua comparison | — |
| 1c | `task1c_seasonal_maps.py` | seasonal NDVI maps and anomalies | `seasonal_maps/` |
| 1d | `task1d_trend_maps.py` | Sen slope / Mann–Kendall NDVI trend maps | `trend_maps/` |
| 1e | `task1e_landcover_fractions.py` | CCI land cover → class fractions on the 0.05° grid | `lc_fractions_005deg.nc` |
| 1f | `task1f_chirps.py` | CHIRPS monthly precipitation | `chirps_midEast_monthly*.nc` |
| 2a | `task2a_regional_analysis.py` | regional NDVI by land use, RESTREND | tables/figures |
| 3a | `task3a_era5_precip.py` (`download`, `convert`) | ERA5-Land monthly precipitation | `era5_precip_monthly.nc` |
| 3b | `task3b_precip_trends.py` | precipitation trends, CHIRPS vs ERA5-Land | maps, tables |
| 3c | `task3c_imerg.py` | IMERG monthly precipitation | `imerg_precip_monthly.nc` |
| 3d | `task3d_nsyria.py` | northern Syria vs Turkish side, rain-adjusted | `nsyria_out/` |
| 3e | `task3e_syria_pixels.py` | pixel RESTREND and step test (before/after 2011) | `syria_pixels_out/pixels.npz` |
| 3f | `task3f_border_transect.py` | border transect, jump at the border, tile bootstrap | `border_out/border_jump.csv` |
| 3g | `task3g_border_controls.py` | placebo borders, bandwidth, irrigated vs rainfed | `border_out/` |
| 3h | `task3h_event_study.py` (`era5diag`, `event`) | yearly event study | `event_out/` |
| 3i | `task3i_abandonment.py` | rain sensitivity, abandonment and recovery | `abandon_out/` |
| 3j | `task3j_r2_robust.py` | robustness to baseline R² | `r2_out/` |
| 3k | `task3k_distance_bands.py` | distance-band gradients in each country | `bands_out/` |
| 4 | `task4_ghcn_stations.py` (`inventory`, `fetch`) | GHCN-Daily station coverage | `ghcn_out/` |
| 5 | `task5_station_eval.py` | evaluation of precipitation products against stations | `station_eval_out/` |
| 6 | `task6_viirs_ntl.py` (`estimate`, `download`, …) | VIIRS annual night lights | `viirs_ntl_annual.nc` |
| 7 | `task7_ucdp.py GEDEvent_v26_1.csv` | conflict exposure vs residual NDVI | `ucdp_out/` |
| 7b | `task7b_ucdp_lags.py GEDEvent_v26_1.csv` | lagged effects, event time | `ucdp_out/` |
| 8 | `task8_robust_checks.py` | 24 robustness combinations (linear/quadratic, R² filter, border-pixel exclusion) | `robust8_out/jump_checks.csv` |
| 8b | `task8b_fake_breaks.py` | placebo break years, pre-2011 trend | `robust8_out/fake_breaks.csv` |
| 8c | `task8c_irrigation_recovery.py` | irrigated–rainfed test, recovery by year | `robust8_out/` |
| F | `make_figures.py` | all paper figures | `figures/*.png`, `figures/*.pdf` |

Each script's docstring lists its inputs, outputs, and prerequisites. Most scripts support
`estimate`-style sub-commands for downloads so you can check volumes first; downloads are resumable.

## Reproducing the figures

```bash
python make_figures.py cache      # once: stores arrays in figures/fig_cache.npz
python make_figures.py all        # all figures (PNG at 300 dpi + vector PDF)
python make_figures.py hero trends   # only selected figures
```

## Notes and caveats

- The study area is 35–44.5°E, 34.5–38.8°N; NDVI is the March–October annual maximum, rain adjustment uses a per-pixel NDVI–precipitation relation fitted on 2001–2010 (the pre-war period).
- ESA CCI class codes in `task1e_landcover_fractions.py` should be checked against the flag legend printed by the script for your file versions.
- Results are descriptive comparisons, not causal estimates; see the paper for limitations.
- The scripts were translated from Persian to English comments/messages and checked to be code-identical; they have been run on the authors' machine with real data. Runtime depends on download volume (MODIS: tens of GB before subsetting).

## Publishing on GitHub and Zenodo

1. Create a public GitHub repository and push this folder. Edit `repository-code` in `CITATION.cff`.
2. On https://zenodo.org, log in with GitHub, open *Account → GitHub*, and switch the repository on.
3. On GitHub create a Release (e.g. `v1.0.0`); Zenodo archives it and mints a DOI automatically.
4. Put the DOI in `CITATION.cff` and in the paper's "Data and code availability" section, add the DOI badge here, and commit.

## Acknowledgements

We thank the organisations that provide data freely: NASA LP DAAC and Earthdata (MODIS), NASA GES DISC (IMERG), the Climate Hazards Center, UCSB (CHIRPS), ECMWF and Copernicus C3S (ERA5-Land, land cover), ESA CCI Land Cover, NOAA NCEI (GHCN-Daily), NASA Black Marble/LAADS (VIIRS), and UCDP (GED). We also thank Claude and Anthropic for assistance with ideas, coding, and writing/editing; the authors are responsible for all content.

## License

Code: MIT (see `LICENSE`). Data remain under their providers' licences.
# Cropland-greenness-across-the-Syria-Turkey-border-rain-adjusted-comparison-code
The scripts download and process MODIS NDVI, ESA CCI land cover, three precipitation products (CHIRPS, IMERG, ERA5-Land), GHCN-Daily stations, VIIRS night lights and UCDP conflict events, run the border-discontinuity-style comparison and robustness tests, and produce all figures of the paper.
