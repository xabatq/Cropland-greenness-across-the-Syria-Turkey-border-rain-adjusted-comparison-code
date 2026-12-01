"""
Download monthly CHIRPS precipitation for the study region (0.05 degree, co-registered with NDVI)

Two methods:
  iridl : (recommended, low volume) CHIRPS v3 from the IRI Data Library via OPeNDAP; only the region and
          the required months are downloaded, not the global file.
  chc   : CHIRPS v2.0 from data.chc.ucsb.edu as a global file for each month (larger); each month is
          downloaded, subset, and the raw file is deleted.

Usage:
    python task1f_chirps.py iridl
    python task1f_chirps.py chc-estimate     # only estimates the download size
    python task1f_chirps.py chc              # resumable download
    python task1f_chirps.py combine          # after chc: merge into a single file

Output: chirps_midEast_monthly.nc  (variable precip, mm/month, dimensions time, lat, lon)
Installation: pip install xarray netCDF4 numpy requests rasterio   (rasterio only for the chc mode)

Note: after downloading, always check the printed first and last dates and the units.
"""
import os
import sys
import time
import glob
import numpy as np

LON_W, LON_E, LAT_S, LAT_N = 24.0, 66.0, 24.0, 46.0
START, END = "2000-01", "2025-12"
OUT = "chirps_midEast_monthly.nc"

IRIDL_URL = ("https://iridl.ldeo.columbia.edu/SOURCES/.UCSB/.CHIRPS/.v3p0/"
             ".monthly/.global/.precipitation/dods")
CHC_V2 = ("https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs/"
          "chirps-v2.0.{y}.{m:02d}.tif.gz")
TMP, MONTHLY = "chirps_raw", "chirps_monthly_nc"


def decode_months(t):
    """IRI time: 'months since 1960-01-01' (fractional value at mid-month). Returns: the first day of each month."""
    t = np.asarray(t, dtype="float64")
    idx = np.floor(t + 1e-6).astype(int)
    y, m = 1960 + idx // 12, idx % 12 + 1
    return np.array([np.datetime64("%04d-%02d-01" % (a, b)) for a, b in zip(y, m)],
                    dtype="datetime64[ns]")


def check_grid(lat, lon):
    import xarray as xr
    if not os.path.exists("mod13c2_midEast_monthly.nc"):
        print("(mod13c2_midEast_monthly.nc not found; grid check skipped)")
        return
    ref = xr.open_dataset("mod13c2_midEast_monthly.nc")
    ok = (len(ref.lat) == len(lat) and len(ref.lon) == len(lon)
          and np.allclose(ref.lat.values, lat, atol=1e-3)
          and np.allclose(ref.lon.values, lon, atol=1e-3))
    ref.close()
    print("grid matches NDVI grid:", ok, f"({len(lat)} x {len(lon)})")


def save(da):
    import xarray as xr
    da = da.sortby("lat", ascending=False).rename("precip")
    da.attrs["units"] = "mm/month (verify against source metadata)"
    ds = da.to_dataset()
    enc = dict(dtype="int16", scale_factor=0.1, _FillValue=-32768, zlib=True, complevel=4)
    vmax = float(da.max())
    if vmax > 3000:
        sys.exit(f"max value {vmax} too large for int16 packing; check units")
    ds.to_netcdf(OUT, encoding={"precip": enc})
    print("wrote", OUT, dict(ds.sizes))
    print("time:", str(da.time.values[0])[:7], "->", str(da.time.values[-1])[:7],
          "| mean %.1f mm/month, max %.0f" % (float(da.mean()), vmax))
    check_grid(da.lat.values, da.lon.values)


def iridl():
    import xarray as xr
    ds = xr.open_dataset(IRIDL_URL, decode_times=False)
    ren = {k: v for k, v in {"X": "lon", "Y": "lat", "T": "time"}.items()
           if k in ds.dims or k in ds.coords}
    ds = ds.rename(ren)
    var = [v for v in ds.data_vars if "precip" in v.lower()] or list(ds.data_vars)
    print("variable:", var[0], "| units attr:", ds[var[0]].attrs.get("units"))
    da = ds[var[0]]
    dates = decode_months(ds["time"].values)
    print("source time axis:", str(dates[0])[:7], "->", str(dates[-1])[:7],
          "(expected start 1981-01; if not, time decoding is off)")
    da = da.assign_coords(time=dates).sortby("lat")
    parts = []
    for y in range(int(START[:4]), int(END[:4]) + 1):
        sub = (da.sel(time=slice(f"{y}-01", f"{y}-12"))
                 .sel(lat=slice(LAT_S, LAT_N), lon=slice(LON_W, LON_E)))
        if sub.sizes["time"] == 0:
            print(y, "not in source, stopping")
            break
        for attempt in range(5):
            try:
                parts.append(sub.load())
                print(y, "ok", dict(sub.sizes))
                break
            except Exception as e:
                print(y, "retry", attempt + 1, e)
                time.sleep(10 * (attempt + 1))
        else:
            sys.exit(f"failed to download {y}")
    save(xr.concat(parts, dim="time"))


def chc_url(y, m):
    return CHC_V2.format(y=y, m=m)


def months():
    y0, m0 = int(START[:4]), int(START[5:])
    y1, m1 = int(END[:4]), int(END[5:])
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def chc_estimate():
    import requests
    ms = list(months())
    sizes = []
    for y, m in [ms[0], ms[len(ms) // 2], ms[-1]]:
        r = requests.head(chc_url(y, m), allow_redirects=True, timeout=60)
        n = int(r.headers.get("Content-Length", 0))
        print(y, m, r.status_code, f"{n / 1e6:.1f} MB")
        if n:
            sizes.append(n)
    if sizes:
        print(f"approx total for {len(ms)} months: {np.mean(sizes) * len(ms) / 1e9:.1f} GB")


def chc_read(path):
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open("/vsigzip/" + os.path.abspath(path).replace("\\", "/")) as src:
        win = from_bounds(LON_W, LAT_S, LON_E, LAT_N, src.transform)
        win = win.round_offsets().round_lengths()
        a = src.read(1, window=win).astype("float32")
        tr = src.window_transform(win)
        nd = src.nodata
    if nd is not None:
        a[a == nd] = np.nan
    a[a < 0] = np.nan
    lons = tr.c + (np.arange(a.shape[1]) + 0.5) * tr.a
    lats = tr.f + (np.arange(a.shape[0]) + 0.5) * tr.e
    return a, lats, lons


def chc():
    import requests
    import xarray as xr
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(MONTHLY, exist_ok=True)
    for y, m in months():
        dst = os.path.join(MONTHLY, f"{y}-{m:02d}.nc")
        if os.path.exists(dst):
            continue
        tmp = os.path.join(TMP, f"{y}-{m:02d}.tif.gz")
        for attempt in range(5):
            try:
                with requests.get(chc_url(y, m), stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                break
            except Exception as e:
                print(y, m, "retry", attempt + 1, e)
                time.sleep(10 * (attempt + 1))
        else:
            sys.exit(f"failed {y}-{m:02d}; rerun to resume")
        a, lats, lons = chc_read(tmp)
        t = np.datetime64(f"{y}-{m:02d}-01", "ns")
        xr.DataArray(a[None], dims=("time", "lat", "lon"),
                     coords={"time": [t], "lat": lats, "lon": lons},
                     name="precip").to_netcdf(dst)
        os.remove(tmp)
        print(y, m, "done", a.shape)


def combine():
    import xarray as xr
    files = sorted(glob.glob(os.path.join(MONTHLY, "*.nc")))
    da = xr.open_mfdataset(files, combine="by_coords")["precip"].load()
    save(da)


if __name__ == "__main__":
    cmds = {"iridl": iridl, "chc-estimate": chc_estimate, "chc": chc, "combine": combine}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python task1f_chirps.py {" + "|".join(cmds) + "}\n"
                 "recommended first: python task1f_chirps.py iridl")
    # optional start year: python task1f_chirps.py iridl 1981  ->  chirps_midEast_monthly_1981.nc
    if len(sys.argv) > 2:
        START = f"{int(sys.argv[2]):04d}-01"
        OUT = f"chirps_midEast_monthly_{int(sys.argv[2])}.nc"
        print("START =", START, "| output =", OUT)
    cmds[sys.argv[1]]()
