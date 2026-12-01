"""
Final precipitation test: trend maps and regional table, CHIRPS versus ERA5-Land
Inputs (next to the script):
    era5_precip_monthly.nc                       (output of task3a, 0.1 degree)
    chirps_midEast_monthly_1981.nc  (if absent: chirps_midEast_monthly.nc, from 2000 only)
Installation: xarray netCDF4 scipy matplotlib basemap regionmask pandas

Seasons (each is the precipitation total, mm):
    SON  = September to November of year y
    DJF  = December y-1 to February y
    MAM  = March to May of year y
    WET  = October y-1 to April y  (rainy season)
Periods: from the first complete year (1982 if CHIRPS starts in 1981) to 2025, and 2001 to 2025.
Trend: Sen slope and Mann-Kendall test for each pixel; maps show percent of the mean per decade.
Each source is plotted on its own grid (no interpolation). Dot = p < 0.05.
Arid areas (seasonal mean below the threshold) are shown in gray.

Output in the folder precip_out:
    precip_trend_maps_<period>.png , precip_region_trends.csv , precip_region_series.csv,
    precip_region_wet_series.png
"""
import os
import sys
import warnings
import numpy as np

OUT = "precip_out"
ALPHA = 0.05
MIN_YEARS = 15
VMAX_PCT = 15.0
MIN_MEAN_MM = {"SON": 10.0, "DJF": 15.0, "MAM": 15.0, "WET": 40.0}
MIN_COVER = 0.8
LAST_YEAR = 2025

# lon_w, lat_s, lon_e, lat_n; editable
REGIONS = {
    "Caucasus": (["GE", "GEO", "Georgia", "AM", "ARM", "Armenia", "AZ", "AZE", "Azerbaijan"], None),
    "NW_Iran":  (["IR", "IRN", "Iran"], (43.0, 35.8, 49.5, 39.8)),
    "Zagros_W": (["IR", "IRN", "Iran"], (45.0, 29.0, 51.5, 35.8)),
    "N_Syria":  (["SY", "SYR", "Syria"], (35.5, 34.5, 42.5, 37.5)),
    "Iraq":     (["IQ", "IRQ", "Iraq"], None),
    "S_Turkey": (["TR", "TUR", "Turkey", "Türkiye", "Turkiye"], (26, 35.5, 45, 38.8)),
}


# ---------- pure numpy functions ----------
def season_totals(pr, tyear, tmonth):
    """pr (T, ny, nx) -> dict season name -> (years, array). Complete years only."""
    spec = {
        "SON": lambda y: (tyear == y) & np.isin(tmonth, [9, 10, 11]),
        "DJF": lambda y: ((tyear == y - 1) & (tmonth == 12)) | ((tyear == y) & np.isin(tmonth, [1, 2])),
        "MAM": lambda y: (tyear == y) & np.isin(tmonth, [3, 4, 5]),
        "WET": lambda y: ((tyear == y - 1) & (tmonth >= 10)) | ((tyear == y) & (tmonth <= 4)),
    }
    need = {"SON": 3, "DJF": 3, "MAM": 3, "WET": 7}
    out = {}
    for name, f in spec.items():
        ys, arr = [], []
        for y in range(int(tyear.min()), min(int(tyear.max()), LAST_YEAR) + 1):
            sel = f(y)
            if sel.sum() == need[name]:
                ys.append(y)
                arr.append(pr[sel].sum(0))
        out[name] = (np.array(ys), np.array(arr, dtype="float32"))
    return out


def mk_sen(arr, years):
    """arr (T, ny, nx) with NaN. Returns: Sen slope per year, p, n."""
    from scipy.special import erfc
    T, ny, nx = arr.shape
    arr = arr.astype("float32")
    n = np.isfinite(arr).sum(0).astype("float64")
    S = np.zeros((ny, nx), dtype="float64")
    for i in range(T - 1):
        for j in range(i + 1, T):
            S += np.nan_to_num(np.sign(arr[j] - arr[i]))
    var = n * (n - 1) * (2 * n + 5) / 18.0
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(S > 0, (S - 1) / np.sqrt(var), np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
        p = erfc(np.abs(z) / np.sqrt(2.0))
    p = np.where(n >= MIN_YEARS, p, np.nan)
    pairs = [(i, j) for i in range(T - 1) for j in range(i + 1, T)]
    dt = np.array([years[j] - years[i] for i, j in pairs], dtype="float32")
    slope = np.full((ny, nx), np.nan, dtype="float32")
    step = 40
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for r0 in range(0, ny, step):
            blk = arr[:, r0:r0 + step]
            if not np.isfinite(blk).any():
                continue
            sl = np.empty((len(pairs),) + blk.shape[1:], dtype="float32")
            for k, (i, j) in enumerate(pairs):
                sl[k] = (blk[j] - blk[i]) / dt[k]
            slope[r0:r0 + step] = np.nanmedian(sl, axis=0)
    slope = np.where(n >= MIN_YEARS, slope, np.nan)
    return slope, p.astype("float32"), n


def weighted_series(arr, w):
    fin = np.isfinite(arr)
    num = (np.where(fin, arr, 0.0) * w).sum((1, 2))
    den = (fin * w).sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = num / den
    return np.where(den / w.sum() >= MIN_COVER, s, np.nan)


def trend1d(y, years, min_n=MIN_YEARS):
    from scipy.stats import kendalltau, theilslopes
    y, years = np.asarray(y, float), np.asarray(years, float)
    m = np.isfinite(y)
    if m.sum() < min_n:
        return np.nan, np.nan, int(m.sum())
    return theilslopes(y[m], years[m])[0] * 10, kendalltau(years[m], y[m])[1], int(m.sum())


# ---------- input/output ----------
def region_masks(lat, lon):
    import regionmask
    dr = regionmask.defined_regions
    nat = None
    for name in ("natural_earth_v5_1_2", "natural_earth_v5_0_0", "natural_earth_v4_1_0", "natural_earth"):
        if hasattr(dr, name):
            nat = getattr(dr, name).countries_50
            break
    lab = np.asarray(nat.mask(lon, lat))
    lon2, lat2 = np.meshgrid(lon, lat)
    cos = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    out = {}
    for rn, (codes, box) in REGIONS.items():
        ids = [n for n, a, nm in zip(nat.numbers, nat.abbrevs, nat.names) if a in codes or nm in codes]
        m = np.isin(lab, ids)
        if box:
            m &= (lon2 >= box[0]) & (lon2 <= box[2]) & (lat2 >= box[1]) & (lat2 <= box[3])
        out[rn] = m * cos
    return out


def load(path):
    import xarray as xr
    da = xr.open_dataset(path)["precip"].load()
    da = da.sortby("lat", ascending=False)
    return da


def main():
    import pandas as pd
    import matplotlib.pyplot as plt
    from mpl_toolkits.basemap import Basemap
    os.makedirs(OUT, exist_ok=True)

    ch_path = "chirps_midEast_monthly_1981.nc"
    if not os.path.exists(ch_path):
        ch_path = "chirps_midEast_monthly.nc"
        print("NOTE: CHIRPS 1981 file not found; using", ch_path, "(starts 2000)")
    data = {"CHIRPS": load(ch_path), "ERA5-Land": load("era5_precip_monthly.nc")}

    seas, grids, masks = {}, {}, {}
    for k, da in data.items():
        seas[k] = season_totals(da.values, da.time.dt.year.values, da.time.dt.month.values)
        grids[k] = (da.lat.values, da.lon.values)
        masks[k] = region_masks(da.lat.values, da.lon.values)
        print(k, "grid", da.shape[1:], "| years", seas[k]["WET"][0][[0, -1]])

    y_first = max(seas[k]["WET"][0][0] for k in seas)
    periods = {f"{y_first}-{LAST_YEAR}": y_first, f"2001-{LAST_YEAR}": 2001}

    # ---- regional table and series ----
    rows, series_rows = [], []
    wet_series = {}
    for k in data:
        for sn, (yrs, arr) in seas[k].items():
            for rn, w in masks[k].items():
                s = weighted_series(arr, w)
                for y, v in zip(yrs, s):
                    series_rows.append(dict(source=k, season=sn, region=rn, year=int(y), precip_mm=v))
                if sn == "WET":
                    wet_series[(k, rn)] = (yrs, s)
                for pn, y0 in periods.items():
                    sel = yrs >= y0
                    sl, p, n = trend1d(s[sel], yrs[sel])
                    mean = float(np.nanmean(s[sel])) if np.isfinite(s[sel]).any() else np.nan
                    rows.append(dict(source=k, season=sn, region=rn, period=pn, n_years=n,
                                     mean_mm=mean, sen_mm_per_decade=sl,
                                     sen_pct_per_decade=100 * sl / mean if mean else np.nan, p_MK=p))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "precip_region_trends.csv"), index=False)
    pd.DataFrame(series_rows).to_csv(os.path.join(OUT, "precip_region_series.csv"), index=False)
    show = tab[tab.season == "WET"].pivot_table(index=["region", "period"], columns="source",
                                                values=["sen_pct_per_decade", "p_MK"])
    print("\nWET season (Oct-Apr) trend, % of mean per decade and Mann-Kendall p:")
    print(show.round(3).to_string())
    for rn in REGIONS:
        a, b = wet_series[("CHIRPS", rn)], wet_series[("ERA5-Land", rn)]
        common = np.intersect1d(a[0], b[0])
        x = a[1][np.isin(a[0], common)]
        y = b[1][np.isin(b[0], common)]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() > 5:
            print(f"  {rn:9s} correlation CHIRPS vs ERA5-Land (WET, annual): {np.corrcoef(x[m], y[m])[0, 1]:.2f}")

    # ---- WET-season series plot ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, rn in zip(axes.ravel(), REGIONS):
        for k, c in (("CHIRPS", "tab:blue"), ("ERA5-Land", "tab:orange")):
            yrs, s = wet_series[(k, rn)]
            ax.plot(yrs, s, "o-", ms=2.5, lw=1, color=c, label=k)
            sl, p, n = trend1d(s, yrs)
            if n >= MIN_YEARS:
                m = np.isfinite(s)
                a0 = np.median(s[m] - (sl / 10) * yrs[m])
                ax.plot(yrs, a0 + (sl / 10) * yrs, "--", color=c)
        ax.set_title(rn + " | Oct-Apr precip (mm)", fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "precip_region_wet_series.png"), dpi=150)
    plt.close(fig)

    # ---- maps ----
    cmap = plt.get_cmap("BrBG")
    for pn, y0 in periods.items():
        fig, axes = plt.subplots(2, 4, figsize=(22, 10))
        for r, k in enumerate(data):
            lat, lon = grids[k]
            lon2, lat2 = np.meshgrid(lon, lat)
            stip = 3 if lat.size > 300 else 2
            for c, sn in enumerate(["SON", "DJF", "MAM", "WET"]):
                yrs, arr = seas[k][sn]
                sel = yrs >= y0
                slope, p, n = mk_sen(arr[sel], yrs[sel].astype("float32"))
                mean = np.nanmean(arr[sel], axis=0)
                pct = np.where(mean >= MIN_MEAN_MM[sn], 100 * slope * 10 / mean, np.nan)
                ax = axes[r, c]
                m = Basemap(projection="cyl", llcrnrlon=lon.min(), urcrnrlon=lon.max(),
                            llcrnrlat=lat.min(), urcrnrlat=lat.max(), resolution="i", ax=ax)
                gray = np.where(np.isfinite(mean) & (mean < MIN_MEAN_MM[sn]), 1.0, np.nan)
                from matplotlib.colors import ListedColormap
                m.pcolormesh(lon2, lat2, np.ma.masked_invalid(gray), cmap=ListedColormap(["#c8c8c8"]),
                             latlon=True, shading="auto")
                im = m.pcolormesh(lon2, lat2, np.ma.masked_invalid(pct), cmap=cmap, vmin=-VMAX_PCT,
                                  vmax=VMAX_PCT, latlon=True, shading="auto")
                sig = (p < ALPHA) & np.isfinite(pct)
                sub = np.zeros_like(sig)
                sub[::stip, ::stip] = sig[::stip, ::stip]
                m.scatter(lon2[sub], lat2[sub], s=0.8, c="k", marker=".", linewidths=0,
                          latlon=True, zorder=5)
                m.drawcoastlines(linewidth=0.4)
                m.drawcountries(linewidth=0.3)
                ax.set_title(f"{k} | {sn} | {pn}", fontsize=10)
        cax = fig.add_axes([0.35, 0.04, 0.3, 0.015])
        fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                     label="precip trend (% of mean per decade); dots p<0.05; gray = arid")
        fig.savefig(os.path.join(OUT, f"precip_trend_maps_{pn}.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
