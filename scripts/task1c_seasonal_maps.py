"""
Seasonal mean NDVI maps for each year
Input: mod13c2_midEast_monthly.nc (output of the combine step in task1_mod13c2_earthaccess.py)
    variables: ndvi, evi with dimensions (time, lat, lon)

Usage:  python task1c_seasonal_maps.py [input file]
Output: folder seasonal_maps containing
    - one map panel per season (all years side by side)
    - an anomaly map for each year relative to the long-term mean
    - the file seasonal_ndvi.nc with the seasonal mean of each year
DJF season: December of the previous year + January and February (assigned to the year of January).
"""
import os
import sys
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "mod13c2_midEast_monthly.nc"
OUT = "seasonal_maps"
VAR = "ndvi"
MIN_MONTHS = 2          # minimum valid months per season to accept the mean
os.makedirs(OUT, exist_ok=True)

ds = xr.open_dataset(SRC)[VAR].load()

# meteorological seasons; 'QS-DEC' moves December to the following winter
months = ds.time.dt.month.values
years0 = ds.time.dt.year.values
sidx = np.array([1 if m in (12, 1, 2) else 2 if m in (3, 4, 5)
                 else 3 if m in (6, 7, 8) else 4 for m in months])
syear = np.where(months == 12, years0 + 1, years0)      # December -> winter of the following year
ds = ds.assign_coords(key=("time", syear * 10 + sidx))   # e.g. 20052 = spring 2005

g = ds.groupby("key")
mean = g.mean(skipna=True)
count = g.count()
mean = mean.where(count >= MIN_MONTHS)

keys = mean.key.values
names = {1: "DJF", 2: "MAM", 3: "JJA", 4: "SON"}
mean = mean.assign_coords(year=("key", keys // 10),
                          season=("key", np.array([names[k % 10] for k in keys])))
mean.to_netcdf(os.path.join(OUT, "seasonal_ndvi.nc"))

# country borders if cartopy is available
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    SUB = {"subplot_kw": {"projection": ccrs.PlateCarree()}}
    KW = {"transform": ccrs.PlateCarree()}
    deco = lambda ax: (ax.add_feature(cf.BORDERS, lw=.4), ax.add_feature(cf.COASTLINE, lw=.5))
except ImportError:
    SUB, KW, deco = {}, {}, (lambda ax: None)

# complete years only (December 1999 does not exist, so DJF of 2000 is incomplete and is masked)
for s in ("DJF", "MAM", "JJA", "SON"):
    d = mean.isel(key=np.where(mean.season.values == s)[0])
    d = d.swap_dims({"key": "year"})
    d = d.dropna("year", how="all")
    clim = d.mean("year")
    years = d.year.values
    n = len(years)
    ncol = 6
    nrow = int(np.ceil(n / ncol))

    # 1) seasonal value
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), **SUB)
    for ax, y in zip(axes.ravel(), years):
        m = ax.pcolormesh(d.lon, d.lat, d.sel(year=y), vmin=0, vmax=0.8,
                          cmap="YlGn", shading="auto", **KW)
        deco(ax); ax.set_title(str(y), fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"{s} mean NDVI")
    fig.colorbar(m, ax=axes, shrink=.5, label="NDVI")
    fig.savefig(os.path.join(OUT, f"ndvi_{s}_by_year.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) anomaly relative to the whole-period mean
    anom = d - clim
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), **SUB)
    for ax, y in zip(axes.ravel(), years):
        m = ax.pcolormesh(d.lon, d.lat, anom.sel(year=y), vmin=-0.15, vmax=0.15,
                          cmap="BrBG", shading="auto", **KW)
        deco(ax); ax.set_title(str(y), fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"{s} NDVI anomaly vs {years[0]}-{years[-1]} mean")
    fig.colorbar(m, ax=axes, shrink=.5, label="NDVI anomaly")
    fig.savefig(os.path.join(OUT, f"ndvi_{s}_anomaly_by_year.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

print("done ->", OUT)
