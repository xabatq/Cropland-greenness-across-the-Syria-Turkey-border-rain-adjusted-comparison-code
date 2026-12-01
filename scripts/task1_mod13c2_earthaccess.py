"""
Download MOD13C2 (monthly Terra MODIS NDVI and EVI, 0.05 degree) with earthaccess,
subset to the study region, and save as compact NetCDF files.

Installation:   pip install earthaccess xarray netCDF4 numpy pyhdf dask
Usage (in order):
    python task1_mod13c2_earthaccess.py estimate   # only reports the number of files and the download size
    python task1_mod13c2_earthaccess.py download   # download + subset + delete raw file (resumable)
    python task1_mod13c2_earthaccess.py combine    # merge all months into a single file

Never write your Earthdata password anywhere in the code. On the first run, login()
prompts for the username and password in your own terminal and, with persist=True,
stores them in ~/.netrc.
If you get a 401/403 error, authorize the "LP DAAC Data Pool" application under
Applications in your Earthdata profile.
"""
import os
import re
import sys
import glob
from datetime import datetime

import numpy as np
import xarray as xr
import earthaccess

SHORT_NAME, VERSION = "MOD13C2", "061"
START, END = "2000-02-01", "2025-12-31"

# Subset region (degrees): Caucasus, Turkey, Syria, Iraq, Iran
LON_W, LON_E, LAT_S, LAT_N = 24.0, 66.0, 24.0, 46.0

RES = 0.05
NROW, NCOL = 3600, 7200            # global CMG grid
R0 = int(round((90 - LAT_N) / RES))
R1 = int(round((90 - LAT_S) / RES))
C0 = int(round((LON_W + 180) / RES))
C1 = int(round((LON_E + 180) / RES))
LATS = 90 - RES / 2 - np.arange(R0, R1) * RES
LONS = -180 + RES / 2 + np.arange(C0, C1) * RES

TMP, OUT = "raw_hdf", "subset_nc"
FINAL = "mod13c2_midEast_monthly.nc"
KEEP_RELIABILITY = (0, 1)           # 0=good, 1=marginal; use (0,) for stricter filtering
FILL, SCALE = -3000, 0.0001


def fname(g):
    return g.data_links()[0].split("/")[-1]


def fdate(name):
    m = re.search(r"\.A(\d{4})(\d{3})\.", name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%j")


def search():
    earthaccess.login(persist=True)
    res = earthaccess.search_data(short_name=SHORT_NAME, version=VERSION,
                                  temporal=(START, END), count=-1)
    return sorted(res, key=lambda g: fdate(fname(g)))


def estimate():
    res = search()
    sizes = [g.size() for g in res]      # megabytes
    print(f"granules: {len(res)}")
    print(f"mean size: {np.mean(sizes):.0f} MB per month")
    print(f"total download: {sum(sizes) / 1024:.1f} GB (raw files are deleted after subsetting)")
    print(f"first: {fname(res[0])}\nlast:  {fname(res[-1])}")


def _getter_pyhdf(path):
    from pyhdf.SD import SD, SDC
    f = SD(path, SDC.READ)
    names = list(f.datasets().keys())

    def get(suffix):
        k = [n for n in names if n.endswith(suffix)][0]
        return f.select(k)[R0:R1, C0:C1].astype("float32")
    return get


def _getter_gdal(path):
    try:
        from osgeo import gdal
    except ImportError:
        import rasterio  # requires GDAL with the HDF4 driver
        gdal = None

    if gdal is not None:
        subs = [s[0] for s in gdal.Open(path).GetSubDatasets()]

        def get(suffix):
            n = [s for s in subs if s.endswith(suffix)][0]
            ds = gdal.Open(n)
            return ds.GetRasterBand(1).ReadAsArray(C0, R0, C1 - C0, R1 - R0).astype("float32")
        return get

    with rasterio.open(path) as src:
        subs = list(src.subdatasets)

    def get(suffix):
        n = [s for s in subs if s.endswith(suffix)][0]
        with rasterio.open(n) as ds:
            from rasterio.windows import Window
            return ds.read(1, window=Window(C0, R0, C1 - C0, R1 - R0)).astype("float32")
    return get


def read_hdf(path):
    try:
        get = _getter_pyhdf(path)
    except ImportError:
        try:
            get = _getter_gdal(path)
        except ImportError:
            sys.exit("Neither pyhdf nor GDAL/rasterio is installed.\n"
                     "Easiest on Windows (Anaconda/Miniconda prompt):\n"
                     "  conda install -c conda-forge pyhdf\n"
                     "or: conda install -c conda-forge gdal libgdal-hdf4")

    ndvi, evi, rel = get("Monthly NDVI"), get("Monthly EVI"), get("pixel reliability")
    ok = np.isin(rel, KEEP_RELIABILITY)
    out = []
    for a in (ndvi, evi):
        a = np.where((a == FILL) | ~ok | (a < -2000) | (a > 10000), np.nan, a * SCALE)
        out.append(a.astype("float32"))
    return out


def process(path):
    name = os.path.basename(path)
    t = fdate(name)
    dst = os.path.join(OUT, f"{t:%Y-%m}.nc")
    if os.path.exists(dst):
        return
    ndvi, evi = read_hdf(path)
    enc = dict(dtype="int16", scale_factor=0.0001, _FillValue=-32768, zlib=True, complevel=4)
    ds = xr.Dataset(
        {"ndvi": (("time", "lat", "lon"), ndvi[None]),
         "evi": (("time", "lat", "lon"), evi[None])},
        coords={"time": [np.datetime64(t, "ns")], "lat": LATS, "lon": LONS})
    ds.to_netcdf(dst, encoding={"ndvi": enc, "evi": enc})


def download(chunk=12):
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    res = search()
    todo = [g for g in res if not os.path.exists(os.path.join(OUT, f"{fdate(fname(g)):%Y-%m}.nc"))]
    print(f"{len(todo)} of {len(res)} months still to do")
    for i in range(0, len(todo), chunk):
        files = earthaccess.download(todo[i:i + chunk], TMP)
        for p in files:
            p = str(p)
            process(p)
            os.remove(p)
        print(f"done {min(i + chunk, len(todo))}/{len(todo)}")


def combine():
    files = sorted(glob.glob(os.path.join(OUT, "*.nc")))
    ds = xr.open_mfdataset(files, combine="by_coords")
    ds.to_netcdf(FINAL)
    print(f"wrote {FINAL}: {ds.sizes}")


if __name__ == "__main__":
    {"estimate": estimate, "download": download, "combine": combine}[sys.argv[1]]()
