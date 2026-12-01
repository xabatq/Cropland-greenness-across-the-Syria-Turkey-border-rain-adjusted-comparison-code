"""
Monthly ERA5 (or ERA5-Land) precipitation for the study area, 1981-2025, from the CDS

Important: ERA5 precipitation is a short-range model forecast and does not assimilate rain
gauges. It is therefore unaffected by the collapse of station networks (Syria, Iraq), but it
carries the model's own errors (e.g. over mountains and for light rain) and may be
inhomogeneous owing to changes in the observing systems. Treat it as independent of CHIRPS,
not as more accurate.

Usage:
    # If you downloaded the file yourself from the CDS web interface (one file for all years):
    python task3a_era5_precip.py convert era5land-TotalPrec.nc
    # or download with cdsapi in 5-year chunks (requires ~/.cdsapirc):
    python task3a_era5_precip.py download
    python task3a_era5_precip.py convert
Output: era5_precip_monthly.nc  (variable precip, mm/month, dims time, lat, lon; lat descending)

Units: ERA5 monthly-mean precipitation is in metres per day and is multiplied by the number
of days in the month. Since it is not certain that ERA5-Land follows the same convention, the
script compares the result with CHIRPS (if chirps_midEast_monthly.nc or its _1981 variant is
in the folder): the ratio of mean annual precipitation should be roughly 0.7-1.4. Ratios
such as 30 or 1/30 indicate wrong units.
"""
import os
import sys
import glob
import calendar
import numpy as np

AREA = [46, 24, 24, 66]          # N, W, S, E
Y0, Y1 = 1981, 2025
OUT_DIR, OUT = "era5_precip_raw", "era5_precip_monthly.nc"


def days_in_month(times):
    """times: datetime64 array -> number of days in the month of each element."""
    t = np.asarray(times).astype("datetime64[M]")
    y = t.astype("datetime64[Y]").astype(int) + 1970
    m = (t.astype(int) % 12) + 1
    return np.array([calendar.monthrange(int(a), int(b))[1] for a, b in zip(y, m)])


def to_mm_per_month(tp_m_per_day, times):
    """ERA5 monthly-mean precipitation is in metres per day -> mm/month."""
    d = days_in_month(times)[:, None, None]
    return tp_m_per_day * 1000.0 * d


def download():
    import cdsapi
    os.makedirs(OUT_DIR, exist_ok=True)
    c = cdsapi.Client()
    for a in range(Y0, Y1 + 1, 5):
        yrs = list(range(a, min(a + 4, Y1) + 1))
        f = os.path.join(OUT_DIR, f"era5_tp_{yrs[0]}_{yrs[-1]}.nc")
        if os.path.exists(f):
            continue
        c.retrieve("reanalysis-era5-single-levels-monthly-means", {
            "product_type": "monthly_averaged_reanalysis",
            "variable": ["total_precipitation"],
            "year": [str(y) for y in yrs],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": "00:00",
            "area": AREA,
            "data_format": "netcdf",
            "download_format": "unarchived",
        }, f)
        print("downloaded", f)


def _read_one(path):
    import xarray as xr
    ds = xr.open_dataset(path)
    ren = {}
    for a, b in (("valid_time", "time"), ("latitude", "lat"), ("longitude", "lon")):
        if a in ds.dims or a in ds.coords:
            ren[a] = b
    ds = ds.rename(ren)
    v = [k for k in ds.data_vars if k in ("tp", "total_precipitation")]
    if not v:
        sys.exit(f"{path}: no tp variable; found {list(ds.data_vars)}")
    da = ds[v[0]]
    if "expver" in da.dims:     # ERA5T: the latest months may be stored under expver=5
        da = da.isel(expver=0).combine_first(da.isel(expver=1))
    if "number" in da.dims:
        da = da.isel(number=0, drop=True)
    for c in list(da.coords):
        if c not in da.dims:
            da = da.drop_vars(c)
    return da.load()


def _check_with_chirps(out):
    import xarray as xr
    cand = [f for f in ("chirps_midEast_monthly_1981.nc", "chirps_midEast_monthly.nc")
            if os.path.exists(f)]
    if not cand:
        print("(CHIRPS file not found; unit check skipped)")
        return
    ch = xr.open_dataset(cand[0])["precip"]
    t0 = max(out.time.values[0], ch.time.values[0])
    t1 = min(out.time.values[-1], ch.time.values[-1])
    a = out.sel(time=slice(t0, t1)).interp(lat=ch.lat, lon=ch.lon)
    b = ch.sel(time=slice(t0, t1))
    n = min(a.sizes["time"], b.sizes["time"])
    a, b = a.isel(time=slice(0, n)), b.isel(time=slice(0, n))
    m = np.isfinite(a.values) & np.isfinite(b.values)
    ratio = float(np.nanmean(np.where(m, a.values, np.nan)) / np.nanmean(np.where(m, b.values, np.nan)))
    print(f"unit check vs {cand[0]}: ERA5/CHIRPS mean precip ratio = {ratio:.2f} "
          "(expect about 0.7-1.4; ~30 or ~0.03 means wrong units)")


def convert(path=None):
    import xarray as xr
    if path:
        da = _read_one(path)
    else:
        files = sorted(glob.glob(os.path.join(OUT_DIR, "*.nc")))
        if not files:
            sys.exit("no files in " + OUT_DIR + "; pass a file: convert <file.nc>")
        da = xr.concat([_read_one(f) for f in files], dim="time")
    da = da.sortby("time").sortby("lat", ascending=False)
    dlat = abs(float(da.lat[1] - da.lat[0]))
    print(f"grid: {da.sizes['lat']} x {da.sizes['lon']}, step {dlat:.3f} deg "
          "(0.25 = ERA5, 0.1 = ERA5-Land)")
    print("time:", str(da.time.values[0])[:7], "->", str(da.time.values[-1])[:7],
          f"({da.sizes['time']} months; 1981-01..2025-12 would be 540)")
    print("raw value range (expected m/day, roughly 0..0.05):",
          float(da.min()), float(da.max()))
    mm = to_mm_per_month(da.values, da.time.values)
    out = xr.DataArray(mm.astype("float32"), dims=("time", "lat", "lon"),
                       coords={"time": da.time.values, "lat": da.lat.values,
                               "lon": da.lon.values},
                       name="precip", attrs={"units": "mm/month",
                                             "source": "ERA5 monthly means x days in month"})
    out.to_netcdf(OUT)
    print("wrote", OUT, dict(out.sizes))
    jan = out.sel(time=out.time.dt.month == 1).mean().item()
    jul = out.sel(time=out.time.dt.month == 7).mean().item()
    print(f"domain mean Jan {jan:.1f} mm/month, Jul {jul:.1f} mm/month "
          "(Jan should be clearly larger than Jul)")
    _check_with_chirps(out)


if __name__ == "__main__":
    cmds = {"download": download, "convert": convert}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python task3a_era5_precip.py download\n"
                 "       python task3a_era5_precip.py convert [file.nc]")
    cmds[sys.argv[1]](*sys.argv[2:3])
