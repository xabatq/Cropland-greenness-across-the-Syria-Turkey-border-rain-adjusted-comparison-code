"""
Download MYD13C2 (monthly Aqua MODIS NDVI and EVI, 0.05 degree) with earthaccess,
subset to the study region, and save as compact NetCDF files.

Installation:   pip install earthaccess xarray netCDF4 numpy pyhdf dask
Usage (in order):
    python task1b_myd13c2_aqua.py estimate months=3,4,5   # only reports the number of files and the download size
        Options to reduce data volume (use the same ones for estimate and download): months=4  or  months=3,4,5  and  years=2003-2025
    python task1b_myd13c2_aqua.py download   # download + subset + delete raw file (resumable)
    python task1b_myd13c2_aqua.py combine    # merge all months into a single file
    python task1b_myd13c2_aqua.py compare    # compare Terra and Aqua (requires mod13c2_midEast_monthly.nc)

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

SHORT_NAME, VERSION = "MYD13C2", "061"
START, END = "2002-07-01", "2025-12-31"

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

TMP, OUT = "raw_hdf_aqua", "subset_nc_aqua"
FINAL = "myd13c2_midEast_monthly.nc"
KEEP_RELIABILITY = (0, 1)           # 0=good, 1=marginal; use (0,) for stricter filtering
FILL, SCALE = -3000, 0.0001


def fname(g):
    return g.data_links()[0].split("/")[-1]


def fdate(name):
    m = re.search(r"\.A(\d{4})(\d{3})\.", name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%j")


def parse_filters():
    """Options to reduce data volume: months=3,4,5  years=2003-2025   (both optional)"""
    months, y0, y1 = None, 0, 9999
    for a in sys.argv[2:]:
        if a.startswith("months="):
            months = {int(x) for x in a[7:].split(",")}
        elif a.startswith("years="):
            y0, y1 = (int(x) for x in a[6:].split("-"))
        else:
            sys.exit(f"unknown option {a}; use months=3,4,5 years=2003-2025")
    return months, y0, y1


def search():
    earthaccess.login(persist=True)
    res = earthaccess.search_data(short_name=SHORT_NAME, version=VERSION,
                                  temporal=(START, END), count=-1)
    months, y0, y1 = parse_filters()
    keep = []
    for g in res:
        d = fdate(fname(g))
        if (months is None or d.month in months) and y0 <= d.year <= y1:
            keep.append(g)
    return sorted(keep, key=lambda g: fdate(fname(g)))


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


def compare():
    """Annual mean of the maximum NDVI for Terra and Aqua over Syria/Turkey pixels, and their difference.
    Only months present in the Aqua file are used (the same months for both sensors).
    If the Aqua-Terra difference drifts after ~2018, it indicates a Terra sensor effect."""
    import pandas as pd
    a = xr.open_dataset(FINAL)["ndvi"]
    t = xr.open_dataset("mod13c2_midEast_monthly.nc")["ndvi"]
    if a.lat[0] < a.lat[-1] or t.lat[0] < t.lat[-1]:
        a, t = a.sortby("lat", ascending=False), t.sortby("lat", ascending=False)
    box = dict(lat=slice(38.8, 34.5), lon=slice(35.0, 44.5))
    a, t = a.sel(**box).load(), t.sel(**box).load()
    months = sorted(set(a.time.dt.month.values.tolist()))
    need = max(1, len(months) - 1) if len(months) > 1 else 1
    print("months used:", months, "| valid months required per pixel-year:", need)
    rows = []
    for y in sorted(set(a.time.dt.year.values.tolist())):
        def ymax(x):
            idx = np.where((x.time.dt.year.values == y) & np.isin(x.time.dt.month.values, months))[0]
            s = x.isel(time=idx)
            ok = s.notnull().sum("time") >= need
            return s.max("time").where(ok)
        ya, yt = ymax(a), ymax(t)
        both = ya.notnull() & yt.notnull()
        if int(both.sum()) < 100:
            continue
        rows.append(dict(year=y, terra=float(yt.where(both).mean()), aqua=float(ya.where(both).mean()),
                         aqua_minus_terra=float((ya - yt).where(both).mean()), n_pix=int(both.sum())))
    df = pd.DataFrame(rows)
    df.to_csv("terra_aqua_compare.csv", index=False, float_format="%.4f")
    print(df.round(4).to_string(index=False))
    if len(df) > 6:
        b = np.polyfit(df.year, df.aqua_minus_terra, 1)
        print(f"trend of (Aqua - Terra): {b[0] * 10:+.4f} NDVI per decade")


if __name__ == "__main__":
    {"estimate": estimate, "download": download, "combine": combine, "compare": compare}[sys.argv[1]]()
