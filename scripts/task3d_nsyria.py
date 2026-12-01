"""
Step 3: northern Syria, with the precipitation effect removed (RESTREND) using three precipitation sources, compared with the other side of the border in Turkey

Regions (baseline cropland pixels only: rainfed + irrigated + mosaic fraction >= CROP_MIN in min(2000, 2005)):
  NW_Syria : Syria, lon 35.5-39.0, lat 34.5-37.5   (Idlib, Aleppo)
  NE_Syria : Syria, lon 39.0-42.5, lat 35.5-37.5   (Jazira: Raqqa, Hasakah)
  NW_Turkey_side : Turkey, lon 35.5-39.0, lat 36.5-38.5   (other side of the border, west)
  NE_Turkey_side : Turkey, lon 39.0-44.0, lat 36.5-38.5   (other side of the border, east)
For each region and each year: growing-season maximum NDVI (March-October, >=3 valid months) and wet-season
(October-April) precipitation from CHIRPS, ERA5-Land and IMERG, separately.

Output (folder nsyria_out): nsyria_summary.csv, nsyria_series.csv, nsyria_series.png
Usage:  python task3d_nsyria.py
Required files in the folder: mod13c2_midEast_monthly.nc, lc_fractions_005deg.nc,
chirps_midEast_monthly_1981.nc (or without _1981), era5_precip_monthly.nc, imerg_precip_monthly.nc
Note: IMERG starts only in 2001; the year 2025 has a complete wet season (through April 2025).
"""
import os
import numpy as np

CROP_MIN = 0.30
GS = range(3, 11)
MIN_GS = 3
OUT = "nsyria_out"
REGIONS = {
    "NW_Syria": ("SY", (35.5, 34.5, 39.0, 37.5)),
    "NE_Syria": ("SY", (39.0, 35.5, 42.5, 37.5)),
    "NW_Turkey_side": ("TR", (35.5, 36.5, 39.0, 38.5)),
    "NE_Turkey_side": ("TR", (39.0, 36.5, 44.0, 38.5)),
}
PRECIP = {"CHIRPS": ("chirps_midEast_monthly_1981.nc", "chirps_midEast_monthly.nc"),
          "ERA5Land": ("era5_precip_monthly.nc",),
          "IMERG": ("imerg_precip_monthly.nc",)}


# ---------- statistics (no dependencies) ----------
def sen_mk(y, x):
    """Sen slope and p-value from the normal approximation of Mann-Kendall (no tie correction)"""
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y)
    y, x = y[ok], x[ok]
    n = len(y)
    if n < 8:
        return np.nan, np.nan, n
    i, j = np.triu_indices(n, 1)
    slopes = (y[j] - y[i]) / (x[j] - x[i])
    s = np.sign(y[j] - y[i]).sum()
    var = n * (n - 1) * (2 * n + 5) / 18.0
    z = (s - np.sign(s)) / np.sqrt(var) if s != 0 else 0.0
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    return float(np.median(slopes)), float(p), n


def restrend(ndvi, precip, years):
    """NDVI residual after linear regression on same-year precipitation; trend of the residual"""
    ok = np.isfinite(ndvi) & np.isfinite(precip)
    if ok.sum() < 8:
        return np.nan, np.nan, np.nan
    b = np.polyfit(precip[ok], ndvi[ok], 1)
    res = np.full_like(ndvi, np.nan)
    res[ok] = ndvi[ok] - np.polyval(b, precip[ok])
    sl, p, _ = sen_mk(res, years)
    return sl, p, b[0]


# ---------- data ----------
def first_existing(names):
    for n in names:
        if os.path.exists(n):
            return n
    return None


def load_masks(ndvi):
    import regionmask
    import xarray as xr
    dr = regionmask.defined_regions
    for ver in ("natural_earth_v5_0_0", "natural_earth_v4_1_0", "natural_earth"):
        if hasattr(dr, ver):
            try:
                cs = getattr(dr, ver).countries_110
                break
            except ImportError:
                continue
    else:
        raise SystemExit("no usable regionmask Natural Earth countries")
    lon, lat = ndvi.lon.values, ndvi.lat.values
    cm = cs.mask(lon, lat)
    ab = list(cs.abbrevs)
    names = list(cs.names)
    def idx(code, nm):
        for k, (a, n) in enumerate(zip(ab, names)):
            if a in (code, {"SY": "SYR", "TR": "TUR"}[code]) or n == nm:
                return cs.numbers[k]
        raise SystemExit(f"country {code} not found in regionmask: {ab[:10]}...")
    num = {"SY": idx("SY", "Syria"), "TR": idx("TR", "Turkey")}
    lc = xr.open_dataset("lc_fractions_005deg.nc")
    def crop(year):
        tot = 0
        for g in ("crop_irrigated", "crop_rainfed", "crop_mosaic"):
            tot = tot + lc[f"frac_{g}_{year}"].values
        return tot
    base = np.minimum(crop(2000), crop(2005))
    masks = {}
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    for name, (cc, (w, s, e, n)) in REGIONS.items():
        m = (cm.values == num[cc]) & (LON >= w) & (LON <= e) & (LAT >= s) & (LAT <= n) & (base >= CROP_MIN)
        masks[name] = (m, base * m)
    return masks


def ndvi_yearly(ndvi_da):
    t = ndvi_da.time
    yr, mo = t.dt.year.values, t.dt.month.values
    years = np.arange(2001, 2026)
    out = np.full((len(years),) + ndvi_da.shape[1:], np.nan, "float32")
    vals = ndvi_da.values
    for k, y in enumerate(years):
        sel = (yr == y) & np.isin(mo, list(GS))
        a = vals[sel]
        cnt = np.isfinite(a).sum(0)
        with np.errstate(all="ignore"):
            mx = np.nanmax(np.where(np.isfinite(a), a, -9), axis=0)
        mx[cnt < MIN_GS] = np.nan
        out[k] = mx
    return years, out


def wet_totals(p, years):
    """Total from October (y-1) to April (y); only years with all 7 months present"""
    t = p.time
    yr, mo = t.dt.year.values, t.dt.month.values
    key = yr + (mo >= 10)
    vals = p.values
    out = np.full((len(years),) + p.shape[1:], np.nan, "float32")
    for k, y in enumerate(years):
        sel = (key == y) & np.isin(mo, [10, 11, 12, 1, 2, 3, 4])
        if sel.sum() == 7:
            out[k] = vals[sel].sum(0)
    return out


def area_mean(arr, mask, w=None):
    """Spatial weighted mean (weight = baseline cropland fraction); at least 5 valid pixels"""
    res = np.full(arr.shape[0], np.nan)
    for k in range(arr.shape[0]):
        a = arr[k]
        ok = mask & np.isfinite(a)
        if ok.sum() >= 5 and ok.sum() >= 0.8 * mask.sum():
            res[k] = np.average(a[ok], weights=w[ok]) if w is not None else a[ok].mean()
    return res


def main():
    import xarray as xr
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    nd = xr.open_dataset("mod13c2_midEast_monthly.nc")
    v = [k for k in nd.data_vars if "ndvi" in k.lower()]
    ndvi = nd[v[0] if v else list(nd.data_vars)[0]]
    print("NDVI variable:", ndvi.name, dict(ndvi.sizes))
    masks = load_masks(ndvi)
    for k, (m, _) in masks.items():
        print(f"{k}: {int(m.sum())} cropland pixels")
    years, ny = ndvi_yearly(ndvi)
    nd_ser = {k: area_mean(ny, m, w) for k, (m, w) in masks.items()}

    pr_ser = {}
    for src, names in PRECIP.items():
        f = first_existing(names)
        if not f:
            print("missing:", src)
            continue
        p = xr.open_dataset(f)["precip"]
        p = p.sortby("lat", ascending=False) if p.lat[0] < p.lat[-1] else p
        if p.sizes["lat"] != ndvi.sizes["lat"] or p.sizes["lon"] != ndvi.sizes["lon"]:
            p = p.interp(lat=ndvi.lat, lon=ndvi.lon)
        wt = wet_totals(p.load(), years)
        pr_ser[src] = {k: area_mean(wt, m, None) for k, (m, w) in masks.items()}

    rows, ser = [], {"year": years}
    for k in masks:
        ser[f"NDVI_{k}"] = nd_ser[k]
        for s in pr_ser:
            ser[f"P_{s}_{k}"] = pr_ser[s][k]
    for k in masks:
        for y0 in (2001, 2003):
            sel = years >= y0
            sl, p, n = sen_mk(nd_ser[k][sel], years[sel])
            mean = np.nanmean(nd_ser[k][sel])
            rows.append(dict(region=k, test="NDVI raw", dataset="-", start=y0, n=n,
                             slope_per_decade=sl * 10, rel_pct_per_decade=100 * sl * 10 / mean, p=p, precip_coef=np.nan))
            for s in pr_ser:
                pv = pr_ser[s][k]
                sl, p, c = restrend(nd_ser[k][sel], pv[sel], years[sel])
                sp, pp, _ = sen_mk(pv[sel], years[sel])
                rows.append(dict(region=k, test="NDVI RESTREND", dataset=s, start=y0, n=n,
                                 slope_per_decade=sl * 10, rel_pct_per_decade=100 * sl * 10 / mean, p=p, precip_coef=c))
                rows.append(dict(region=k, test="wet-season precip", dataset=s, start=y0, n=n,
                                 slope_per_decade=sp * 10, rel_pct_per_decade=100 * sp * 10 / np.nanmean(pv[sel]), p=pp, precip_coef=np.nan))
    # Difference between the two sides of the border (Syria - Turkey) and mean before/after 2011
    for syr, tur in (("NW_Syria", "NW_Turkey_side"), ("NE_Syria", "NE_Turkey_side")):
        d = nd_ser[syr] - nd_ser[tur]
        ser[f"NDVIdiff_{syr}-{tur}"] = d
        sl, p, n = sen_mk(d, years)
        pre, post = np.nanmean(d[(years >= 2001) & (years <= 2010)]), np.nanmean(d[years >= 2012])
        rows.append(dict(region=f"{syr}-{tur}", test="NDVI diff (Syria-Turkey)", dataset="-", start=2001, n=n,
                         slope_per_decade=sl * 10, rel_pct_per_decade=np.nan, p=p, precip_coef=post - pre))
        for s in pr_ser:
            dp = pr_ser[s][syr] - pr_ser[s][tur]
            ser[f"Pdiff_{s}_{syr}-{tur}"] = dp
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "nsyria_summary.csv"), index=False, float_format="%.4g")
    pd.DataFrame(ser).to_csv(os.path.join(OUT, "nsyria_series.csv"), index=False, float_format="%.4g")
    print(pd.DataFrame(rows).round(3).to_string())
    print("(NDVI diff rows: precip_coef column = mean diff after-2012 minus 2001-2010)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(masks), 2, figsize=(12, 3 * len(masks)), sharex=True)
    for r, k in enumerate(masks):
        axs[r, 0].plot(years, nd_ser[k], "g-o", ms=3)
        axs[r, 0].set_title(f"{k}  NDVI max (Mar-Oct)", fontsize=9)
        for s in pr_ser:
            axs[r, 1].plot(years, pr_ser[s][k], "-o", ms=3, label=s)
        axs[r, 1].set_title(f"{k}  wet-season precip (mm)", fontsize=9)
        axs[r, 1].legend(fontsize=7)
        for a in axs[r]:
            a.axvline(2011, color="gray", ls=":")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "nsyria_series.png"), dpi=130)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
