"""
Steps 1 and 2: pixel-level RESTREND map and step test (before/after 2011) for northern Syria and Turkey (other side of the border)

Requires: task3d_nsyria.py in the same folder (its functions are used) and the same input files.

(a) Raw NDVI trend and the residual trend after removing precipitation (RESTREND) at each pixel, 2001-2025.
(b) Step test: NDVI = a + b*P + c*post  (post = years 2012-2025; 2011 is excluded).
    c is the NDVI jump in the post-2011 period relative to what the precipitation-NDVI relationship
    of the earlier period predicts.
The main precipitation for the maps = mean of CHIRPS and IMERG (the two sources that agree with each other); for the
summary table all four cases (CHIRPS, IMERG, ERA5Land, CI = mean of CHIRPS+IMERG) are reported separately.
Only pixels with mean maximum NDVI >= 0.15 are analysed (desert and water are excluded).

Usage:  python task3e_syria_pixels.py
Output (folder syria_pixels_out): map_trends.png, map_step.png, pixel_summary.csv, pixels.npz
"""
import os
import numpy as np
from task3d_nsyria import (ndvi_yearly, wet_totals, sen_mk, first_existing,
                           PRECIP, REGIONS, CROP_MIN)

LON_W, LON_E, LAT_S, LAT_N = 35.0, 44.5, 34.5, 38.8
MIN_MEAN_NDVI = 0.15
MIN_VALID = 15
PRE = (2001, 2010)
POST = (2012, 2025)
OUT = "syria_pixels_out"


def tcdf_p(t, df):
    """Two-sided p; uses scipy if available, otherwise a normal approximation"""
    try:
        from scipy.stats import t as T
        return 2 * T.sf(abs(t), df)
    except Exception:
        from math import erf, sqrt
        return 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))


def step_test(y, P, years):
    ok = np.isfinite(y) & np.isfinite(P) & (((years >= PRE[0]) & (years <= PRE[1])) | ((years >= POST[0]) & (years <= POST[1])))
    yy, pp, post = y[ok], P[ok], (years[ok] >= POST[0]).astype(float)
    if (post == 0).sum() < 7 or (post == 1).sum() < 10:
        return np.nan, np.nan
    X = np.column_stack([np.ones_like(pp), pp, post])
    beta, res, rk, _ = np.linalg.lstsq(X, yy, rcond=None)
    dfree = len(yy) - 3
    r = yy - X @ beta
    s2 = (r @ r) / dfree
    cov = s2 * np.linalg.inv(X.T @ X)
    t = beta[2] / np.sqrt(cov[2, 2])
    return float(beta[2]), float(tcdf_p(t, dfree))


def restrend_pix(y, P, years):
    ok = np.isfinite(y) & np.isfinite(P)
    if ok.sum() < MIN_VALID:
        return np.nan, np.nan
    b = np.polyfit(P[ok], y[ok], 1)
    r = np.full_like(y, np.nan)
    r[ok] = y[ok] - np.polyval(b, P[ok])
    sl, p, _ = sen_mk(r, years)
    return sl * 10, p


def analyze(ny, P, years, valid):
    """ny, P: (year, lat, lon). Returns four (lat, lon) arrays: restrend slope/p, step c/p"""
    shp = ny.shape[1:]
    rs, rp, sc, sp = [np.full(shp, np.nan) for _ in range(4)]
    for i, j in zip(*np.where(valid)):
        rs[i, j], rp[i, j] = restrend_pix(ny[:, i, j], P[:, i, j], years)
        sc[i, j], sp[i, j] = step_test(ny[:, i, j], P[:, i, j], years)
    return rs, rp, sc, sp


def country_masks(lat, lon):
    import regionmask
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
    cm = cs.mask(lon, lat).values
    num = {}
    for k, (a, n) in enumerate(zip(cs.abbrevs, cs.names)):
        if a in ("SY", "SYR") or n == "Syria":
            num["SY"] = cs.numbers[k]
        if a in ("TR", "TUR") or n == "Turkey":
            num["TR"] = cs.numbers[k]
    return cm, num


def main():
    import xarray as xr
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    nd = xr.open_dataset("mod13c2_midEast_monthly.nc")["ndvi"]
    nd = nd.sortby("lat", ascending=False).sel(lat=slice(LAT_N, LAT_S), lon=slice(LON_W, LON_E)).load()
    lat, lon = nd.lat.values, nd.lon.values
    years, ny = ndvi_yearly(nd)
    with np.errstate(all="ignore"):
        meanN = np.nanmean(ny, axis=0)
    nvalid = np.isfinite(ny).sum(0)
    valid = (meanN >= MIN_MEAN_NDVI) & (nvalid >= MIN_VALID)
    print("pixels:", ny.shape[1:], "valid:", int(valid.sum()))

    # precipitation
    Ps = {}
    for src, names in PRECIP.items():
        f = first_existing(names)
        p = xr.open_dataset(f)["precip"]
        if p.lat[0] < p.lat[-1]:
            p = p.sortby("lat", ascending=False)
        p = p.sel(lat=slice(LAT_N + 0.3, LAT_S - 0.3), lon=slice(LON_W - 0.3, LON_E + 0.3)).load()
        p = p.interp(lat=nd.lat, lon=nd.lon)
        Ps[src] = wet_totals(p, years)
    Ps["CI"] = (Ps["CHIRPS"] + Ps["IMERG"]) / 2

    # raw trend
    raw_s, raw_p = np.full(meanN.shape, np.nan), np.full(meanN.shape, np.nan)
    for i, j in zip(*np.where(valid)):
        sl, p, _ = sen_mk(ny[:, i, j], years)
        raw_s[i, j], raw_p[i, j] = sl * 10, p

    res = {k: analyze(ny, P, years, valid) for k, P in Ps.items()}
    np.savez_compressed(os.path.join(OUT, "pixels.npz"), lat=lat, lon=lon, years=years, raw_s=raw_s, raw_p=raw_p,
                        **{f"{k}_{n}": a for k, v in res.items() for n, a in zip(("rs", "rp", "sc", "sp"), v)})

    # summary for cropland pixels in each region
    lc = xr.open_dataset("lc_fractions_005deg.nc")
    def crop(y):
        tot = 0
        for g in ("crop_irrigated", "crop_rainfed", "crop_mosaic"):
            tot = tot + lc[f"frac_{g}_{y}"].sel(lat=nd.lat, lon=nd.lon, method="nearest").values
        return tot
    base = np.minimum(crop(2000), crop(2005))
    cm, num = country_masks(lat, lon)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    rows = []
    for name, (cc, (w, s, e, n)) in REGIONS.items():
        m = (cm == num[cc]) & (LON >= w) & (LON <= e) & (LAT >= s) & (LAT <= n) & (base >= CROP_MIN) & valid
        for k, (rs, rp, sc, sp) in res.items():
            def frac(a, pa, sign):
                ok = m & np.isfinite(pa)
                return 100 * np.mean((pa[ok] < 0.05) & (np.sign(a[ok]) == sign)) if ok.sum() else np.nan
            rows.append(dict(region=name, precip=k, n_pix=int(m.sum()),
                             restrend_median_per_dec=np.nanmedian(rs[m]), restrend_pct_sig_neg=frac(rs, rp, -1), restrend_pct_sig_pos=frac(rs, rp, 1),
                             step_median=np.nanmedian(sc[m]), step_pct_sig_neg=frac(sc, sp, -1), step_pct_sig_pos=frac(sc, sp, 1)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pixel_summary.csv"), index=False, float_format="%.4g")
    print(df.round(3).to_string())
    print("(At the 5% level, about 2.5% of pixels are expected to be significant in each direction by chance; pixels are correlated, so "
          "a high percentage indicates a spatial pattern, not a count of independent units)")

    # maps
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.basemap import Basemap

    def draw(ax, A, Pm, vmax, title):
        m = Basemap(projection="cyl", llcrnrlon=LON_W, urcrnrlon=LON_E, llcrnrlat=LAT_S, urcrnrlat=LAT_N,
                    resolution="i", ax=ax)
        m.drawmapboundary(fill_color="0.85")
        m.drawcoastlines(linewidth=0.5)
        m.drawcountries(linewidth=0.9)
        x, y = np.meshgrid(lon, lat)
        im = m.pcolormesh(x, y, np.ma.masked_invalid(A), cmap="RdYlGn", vmin=-vmax, vmax=vmax, shading="auto")
        sig = np.isfinite(Pm) & (Pm < 0.05)
        ii, jj = np.where(sig)
        ax.plot(lon[jj][::2], lat[ii][::2], "k.", ms=0.6)
        m.drawparallels(np.arange(35, 39, 1), labels=[1, 0, 0, 0], fontsize=7, linewidth=0.2)
        m.drawmeridians(np.arange(36, 45, 2), labels=[0, 0, 0, 1], fontsize=7, linewidth=0.2)
        ax.set_title(title, fontsize=9)
        return im

    rs, rp, sc, sp = res["CI"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    im = draw(axs[0], raw_s, raw_p, 0.08, "NDVI max trend 2001-2025 (per decade), raw")
    draw(axs[1], rs, rp, 0.08, "RESTREND (rain removed; P = CHIRPS+IMERG mean)")
    fig.colorbar(im, ax=axs, shrink=0.8, label="NDVI / decade (dots: p<0.05)")
    fig.savefig(os.path.join(OUT, "map_trends.png"), dpi=140)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    im = draw(axs[0], sc, sp, 0.12, "Step after 2011 (NDVI, rain-adjusted; P = CHIRPS+IMERG)")
    sc2, sp2 = res["ERA5Land"][2], res["ERA5Land"][3]
    draw(axs[1], sc2, sp2, 0.12, "Same, P = ERA5-Land")
    fig.colorbar(im, ax=axs, shrink=0.8, label="NDVI step (post - pre), dots: p<0.05")
    fig.savefig(os.path.join(OUT, "map_step.png"), dpi=140)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
