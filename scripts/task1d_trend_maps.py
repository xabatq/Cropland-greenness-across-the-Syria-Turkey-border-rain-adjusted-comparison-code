"""
NDVI trend maps: four seasons + annual mean, with the Mann-Kendall test and Sen's slope
Input: mod13c2_midEast_monthly.nc  (variable ndvi with dimensions time, lat, lon)
Output (folder trend_maps):
    ndvi_trend_seasons_annual.png   5-panel map (DJF, MAM, JJA, SON, Annual)
    trend_<season>.png              each panel separately
    ndvi_trends.nc                  slope (NDVI per decade) and p-value for each season
    * stippling = significant trend at the p < 0.05 level

Method:
  - seasonal mean of each year (at least MIN_MONTHS valid months per season; DJF assigned to the year of January)
  - annual mean of the calendar year (at least MIN_MONTHS_ANNUAL valid months)
  - per pixel: Sen's slope (median slope over all year pairs) and the Mann-Kendall test
    (normal approximation, without tie correction; this is not a problem for continuous NDVI)
  - pixels with fewer than MIN_YEARS valid years (water, sea, permanent snow) are left white
  - pixels whose long-term mean NDVI is below BARE_NDVI (desert) are shown in gray,
    because their relative slope has no agricultural meaning
"""
import os
import warnings
import numpy as np

MIN_MONTHS = 2          # minimum valid months per season
MIN_MONTHS_ANNUAL = 9   # minimum valid months per year
MIN_YEARS = 15          # minimum valid years for the trend test
BARE_NDVI = 0.10        # below this long-term mean: desert / no cover
ALPHA = 0.05
VMAX = 0.06             # color limit, NDVI per decade
SRC = "mod13c2_midEast_monthly.nc"
OUT = "trend_maps"


def mk_sen(arr, years):
    """arr: (T, ny, nx) with NaN. Returns: Sen's slope per year, p-value, number of valid years."""
    from scipy.special import erfc
    T, ny, nx = arr.shape
    arr = arr.astype("float32")
    n = np.isfinite(arr).sum(0).astype("float64")

    S = np.zeros((ny, nx), dtype="float64")
    for i in range(T - 1):
        for j in range(i + 1, T):
            d = arr[j] - arr[i]
            S += np.nan_to_num(np.sign(d))

    var = n * (n - 1) * (2 * n + 5) / 18.0
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(S > 0, (S - 1) / np.sqrt(var),
                     np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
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
            sl = np.empty((len(pairs),) + blk.shape[1:], dtype="float32")
            for k, (i, j) in enumerate(pairs):
                sl[k] = (blk[j] - blk[i]) / dt[k]
            slope[r0:r0 + step] = np.nanmedian(sl, axis=0)
    slope = np.where(n >= MIN_YEARS, slope, np.nan)
    return slope, p.astype("float32"), n


def season_series(ds):
    """Returns a dict: name -> (years, array[T, lat, lon])."""
    months = ds.time.dt.month.values
    yrs = ds.time.dt.year.values
    sidx = np.array([1 if m in (12, 1, 2) else 2 if m in (3, 4, 5)
                     else 3 if m in (6, 7, 8) else 4 for m in months])
    syear = np.where(months == 12, yrs + 1, yrs)
    names = {1: "DJF", 2: "MAM", 3: "JJA", 4: "SON"}

    out = {}
    s_ds = ds.assign_coords(key=("time", syear * 10 + sidx))
    g = s_ds.groupby("key")
    mean, cnt = g.mean(skipna=True), g.count()
    mean = mean.where(cnt >= MIN_MONTHS)
    keys = mean.key.values
    for k, nm in names.items():
        sel = np.where(keys % 10 == k)[0]
        out[nm] = (keys[sel] // 10, mean.isel(key=sel).values)

    a_ds = ds.assign_coords(key=("time", yrs))
    g = a_ds.groupby("key")
    mean, cnt = g.mean(skipna=True), g.count()
    mean = mean.where(cnt >= MIN_MONTHS_ANNUAL)
    out["Annual"] = (mean.key.values, mean.values)
    return out


def main():
    import xarray as xr
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from mpl_toolkits.basemap import Basemap

    os.makedirs(OUT, exist_ok=True)
    ds = xr.open_dataset(SRC)["ndvi"].load()
    lat, lon = ds.lat.values, ds.lon.values
    series = season_series(ds)

    res = {}
    for nm, (yrs, arr) in series.items():
        print(nm, "years:", int(yrs[0]), "-", int(yrs[-1]), "n =", len(yrs))
        slope, p, n = mk_sen(arr, yrs.astype("float32"))
        clim = np.nanmean(arr, axis=0)
        res[nm] = dict(slope=slope * 10, p=p, clim=clim, y0=int(yrs[0]), y1=int(yrs[-1]))

    # save NetCDF
    out = xr.Dataset(coords={"lat": lat, "lon": lon})
    for nm, r in res.items():
        out[f"slope_per_decade_{nm}"] = (("lat", "lon"), r["slope"])
        out[f"p_{nm}"] = (("lat", "lon"), r["p"])
    out.to_netcdf(os.path.join(OUT, "ndvi_trends.nc"))

    # plotting
    cmap = plt.get_cmap("BrBG").copy() if hasattr(plt.get_cmap("BrBG"), "copy") else plt.get_cmap("BrBG")
    cmap.set_bad("white")
    gray = ListedColormap(["#c8c8c8"])
    lons2, lats2 = np.meshgrid(lon, lat)

    def draw(ax, nm, r):
        m = Basemap(projection="cyl", llcrnrlon=lon.min(), urcrnrlon=lon.max(),
                    llcrnrlat=lat.min(), urcrnrlat=lat.max(), resolution="i", ax=ax)
        bare = np.where(r["clim"] < BARE_NDVI, 1.0, np.nan)
        m.pcolormesh(lons2, lats2, np.ma.masked_invalid(bare), cmap=gray, latlon=True,
                     shading="auto")
        slope = np.where(r["clim"] < BARE_NDVI, np.nan, r["slope"])
        im = m.pcolormesh(lons2, lats2, np.ma.masked_invalid(slope), cmap=cmap,
                          vmin=-VMAX, vmax=VMAX, latlon=True, shading="auto")
        sig = (r["p"] < ALPHA) & np.isfinite(slope)
        sub = np.zeros_like(sig)
        sub[::3, ::3] = sig[::3, ::3]
        m.scatter(lons2[sub], lats2[sub], s=0.6, c="k", marker=".", linewidths=0,
                  latlon=True, zorder=5)
        m.drawcoastlines(linewidth=0.5)
        m.drawcountries(linewidth=0.4)
        m.drawparallels(np.arange(25, 46, 5), labels=[1, 0, 0, 0], fontsize=7, linewidth=0.2)
        m.drawmeridians(np.arange(25, 66, 10), labels=[0, 0, 0, 1], fontsize=7, linewidth=0.2)
        ax.set_title(f"{nm}  ({r['y0']}-{r['y1']})", fontsize=10)
        return im

    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    for ax, nm in zip(axes.ravel(), ["DJF", "MAM", "JJA", "SON", "Annual"]):
        im = draw(ax, nm, res[nm])
    axes.ravel()[5].axis("off")
    cax = fig.add_axes([0.70, 0.18, 0.2, 0.02])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("NDVI trend (Sen's slope, per decade)")
    fig.text(0.80, 0.30, "dots: p < %.2f (Mann-Kendall)\ngray: mean NDVI < %.2f\nwhite: water / insufficient data"
             % (ALPHA, BARE_NDVI), ha="center", fontsize=9)
    fig.savefig(os.path.join(OUT, "ndvi_trend_seasons_annual.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)

    for nm in res:
        fig, ax = plt.subplots(figsize=(9, 6.5))
        im = draw(ax, nm, res[nm])
        fig.colorbar(im, ax=ax, shrink=.7, extend="both", label="NDVI trend per decade")
        fig.savefig(os.path.join(OUT, f"trend_{nm}.png"), dpi=170, bbox_inches="tight")
        plt.close(fig)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
