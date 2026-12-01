"""
Monthly IMERG Final (GPM_3IMERGM, version 07, 0.1 degree) via earthaccess, subset to the study area.
Third source for arbitrating between CHIRPS and ERA5-Land (from June 2000; to the best of our
knowledge IMERG Final is calibrated with GPCC gauge data, which are sparse in Syria and Iraq).

Installation:   pip install earthaccess xarray netCDF4 numpy        (h5py optional, fallback reader)
Usage (in order):
    python task3c_imerg.py estimate    # number of files and download size (nothing is downloaded)
    python task3c_imerg.py download    # download + subset + delete raw file (resumable)
    python task3c_imerg.py combine     # merge into imerg_precip_monthly.nc

Output: imerg_precip_monthly.nc  (variable precip, mm/month, time, lat, lon; lat descending)
The raw monthly IMERG unit is mm/hr (mean rate); it is multiplied by 24 and by the number of days in the month.
At the end of combine the script compares the result with CHIRPS (the ratio should be about 0.7-1.4).
"""
import os
import re
import sys
import glob
import calendar
import numpy as np

SHORT_NAME, VERSION = "GPM_3IMERGM", "07"
START, END = "2000-06-01", "2025-12-31"
LON_W, LON_E, LAT_S, LAT_N = 24.0, 66.0, 24.0, 46.0
TMP, OUT_DIR, FINAL = "imerg_raw", "imerg_monthly_nc", "imerg_precip_monthly.nc"


def fname(g):
    return g.data_links()[0].split("/")[-1]


def fym(name):
    """Year and month from the file name, e.g. ...3IMERG.20230101-S000000-E235959.01.V07B.HDF5"""
    m = re.search(r"IMERG\.(\d{4})(\d{2})\d{2}", name)
    if not m:
        raise ValueError("cannot parse date from " + name)
    return int(m.group(1)), int(m.group(2))


def to_mm_per_month(rate_mm_per_hr, year, month):
    return rate_mm_per_hr * 24.0 * calendar.monthrange(year, month)[1]


def search():
    import earthaccess
    earthaccess.login(persist=True)
    res = earthaccess.search_data(short_name=SHORT_NAME, version=VERSION,
                                  temporal=(START, END), count=-1)
    return sorted(res, key=lambda g: fym(fname(g)))


def estimate():
    res = search()
    sizes = [g.size() for g in res]
    print(f"granules: {len(res)}")
    print(f"mean size: {np.mean(sizes):.1f} MB | total: {sum(sizes) / 1024:.1f} GB (raw files deleted after subsetting)")
    print("first:", fname(res[0]), "\nlast: ", fname(res[-1]))


def read_subset(path):
    """Return (precip_mm_per_hr[lat, lon], lat, lon) with ascending lat."""
    try:
        import xarray as xr
        ds = xr.open_dataset(path, group="Grid", decode_times=False)
        v = ds["precipitation"].squeeze(drop=True)
        v = v.transpose("lat", "lon")
        sub = v.sel(lat=slice(LAT_S, LAT_N), lon=slice(LON_W, LON_E))
        units = v.attrs.get("units")
        arr, lat, lon = sub.values.astype("float32"), sub["lat"].values, sub["lon"].values
        ds.close()
    except Exception as e:
        try:
            import h5py
        except ImportError:
            raise RuntimeError(f"xarray could not read {path}: {e}; install h5py as fallback")
        with h5py.File(path, "r") as f:
            g = f["Grid"]
            lat_all, lon_all = g["lat"][:], g["lon"][:]
            p = g["precipitation"][0]               # (lon, lat)
            units = g["precipitation"].attrs.get("units")
            ri = np.where((lat_all >= LAT_S) & (lat_all <= LAT_N))[0]
            ci = np.where((lon_all >= LON_W) & (lon_all <= LON_E))[0]
            arr = np.array(p[ci[0]:ci[-1] + 1, ri[0]:ri[-1] + 1]).T.astype("float32")
            lat, lon = lat_all[ri], lon_all[ci]
    arr[(arr < 0) | (arr > 1000)] = np.nan
    return arr, lat, lon, units


def process(path):
    import xarray as xr
    y, m = fym(os.path.basename(path))
    dst = os.path.join(OUT_DIR, f"{y}-{m:02d}.nc")
    if os.path.exists(dst):
        return
    arr, lat, lon, units = read_subset(path)
    if units and "hr" not in str(units).lower():
        print("WARNING: unexpected units", units, "- check conversion")
    mm = to_mm_per_month(arr, y, m)
    t = np.datetime64(f"{y}-{m:02d}-01", "ns")
    da = xr.DataArray(mm[::-1][None], dims=("time", "lat", "lon"),
                      coords={"time": [t], "lat": lat[::-1], "lon": lon}, name="precip")
    da.to_netcdf(dst)


def download(chunk=12):
    import earthaccess
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    res = search()
    todo = [g for g in res if not os.path.exists(
        os.path.join(OUT_DIR, "%d-%02d.nc" % fym(fname(g))))]
    print(f"{len(todo)} of {len(res)} months to do")
    # Raw files left over from a previous run (possibly incomplete) are removed
    for old in glob.glob(os.path.join(TMP, "*")):
        os.remove(old)
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        for attempt in range(3):
            files = earthaccess.download(batch, TMP)
            bad = []
            for p in files:
                p = str(p)
                try:
                    process(p)
                    os.remove(p)
                except Exception as e:
                    print("bad/truncated file, will re-download:", os.path.basename(p), "|", str(e)[:80])
                    os.remove(p)
                    bad.append(os.path.basename(p))
            if not bad:
                break
            batch = [g for g in batch if fname(g) in bad]
        else:
            sys.exit("could not fetch: " + ", ".join(bad) + " ; rerun to resume")
        print(f"done {min(i + chunk, len(todo))}/{len(todo)}")


def combine():
    import xarray as xr
    files = sorted(glob.glob(os.path.join(OUT_DIR, "*.nc")))
    da = xr.open_mfdataset(files, combine="by_coords")["precip"].load()
    enc = dict(dtype="int16", scale_factor=0.1, _FillValue=-32768, zlib=True, complevel=4)
    da.attrs["units"] = "mm/month"
    da.to_dataset().to_netcdf(FINAL, encoding={"precip": enc})
    print("wrote", FINAL, dict(da.sizes), "|", str(da.time.values[0])[:7], "->", str(da.time.values[-1])[:7])
    for f in ("chirps_midEast_monthly_1981.nc", "chirps_midEast_monthly.nc"):
        if os.path.exists(f):
            ch = xr.open_dataset(f)["precip"]
            t0, t1 = max(da.time.values[0], ch.time.values[0]), min(da.time.values[-1], ch.time.values[-1])
            a = da.sel(time=slice(t0, t1)).interp(lat=ch.lat, lon=ch.lon)
            b = ch.sel(time=slice(t0, t1))
            n = min(a.sizes["time"], b.sizes["time"])
            a, b = a.isel(time=slice(0, n)).values, b.isel(time=slice(0, n)).values
            m = np.isfinite(a) & np.isfinite(b)
            print(f"unit check vs {f}: IMERG/CHIRPS mean ratio = "
                  f"{np.nanmean(np.where(m, a, np.nan)) / np.nanmean(np.where(m, b, np.nan)):.2f} (expect ~0.7-1.4)")
            break


if __name__ == "__main__":
    cmds = {"estimate": estimate, "download": download, "combine": combine}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python task3c_imerg.py {estimate|download|combine}")
    cmds[sys.argv[1]]()
