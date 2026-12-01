"""
A) Sensitivity of NDVI to precipitation, by side of the border and period, and whether the border gap is larger in dry years
B) Abandonment and recovery of cropland (2011-2020) at the pixel level, to reveal effects hidden in the mean

Method (B): for each pixel, the NDVI residual relative to the 2001-2010 NDVI-precipitation relation (CI precipitation =
mean of CHIRPS and IMERG) and z = residual / standard deviation of the residual in 2001-2010. A "low-activity year" is
z < -1 (sensitivity: -1.5).
Categories (2011-2020): none/transient (longest run of low-activity years <=1), recovered (run >=2 and mean z in
2019-2020 >= -0.5), persistent (run >=2 and mean z in 2019-2020 < -0.5).
Caveat: linear regression performs poorly in very dry or very wet years; part of the "low activity" may be a
nonlinear precipitation effect. For this reason the result is reported for thresholds of -1 and -1.5 and for both
sides of the border, and what is meaningful is the comparison between Syria and Turkey, not the absolute figure.
Usage:  python task3i_abandonment.py
Quality filter: R^2 of the baseline NDVI-precipitation relation (R2_MIN=0.30); results with and without the filter; baseline_r2.csv and map_baseline_r2.png
Output (abandon_out): baseline_r2.csv, map_baseline_r2.png, sensitivity.csv, jump_by_rain.csv, abandonment_shares.csv, yearly_low_share.csv,
                     map_abandonment.png, hist_mean_z.png, yearly_low_share.png
Prerequisites: task3d, task3e, task3f, task3g, task3h and syria_pixels_out/pixels.npz
"""
import os
import numpy as np
from task3d_nsyria import ndvi_yearly, wet_totals, first_existing, PRECIP
from task3e_syria_pixels import LON_W, LON_E, LAT_S, LAT_N
from task3g_border_controls import load_all
from task3h_event_study import residuals, event_series

OUT = "abandon_out"
PRE = (2001, 2010)
MAXD = 100.0
R2_MIN = 0.30      # quality filter: pixels whose pre-war NDVI-precipitation relation is weak (unstable z) are excluded


# ---------- pure functions (testable) ----------
def longest_run(b):
    best = cur = 0
    for x in b:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def categorize(z, years, thr=-1.0, y0=2011, y1=2020, rec_thr=-0.5, rec_years=None):
    """z: (years,) -> 0 none/transient, 1 recovered, 2 persistent, nan if data are insufficient
    rec_years: years used to assess recovery (default: the last two years of the window)"""
    sel = (years >= y0) & (years <= y1)
    zz = z[sel]
    if np.isfinite(zz).sum() < 7:
        return np.nan, np.nan
    low = np.where(np.isfinite(zz), zz < thr, False)
    run = longest_run(low)
    if run <= 1:
        return 0, run
    end = z[np.isin(years, rec_years)] if rec_years is not None else zz[-2:]
    m = np.nanmean(end) if np.isfinite(end).any() else np.nan
    if np.isnan(m):
        return np.nan, run
    return (1 if m >= rec_thr else 2), run


def boot_mean(v, t, nboot=500, seed=0):
    ok = np.isfinite(v)
    v, t = v[ok], t[ok]
    if len(v) < 30:
        return np.nan, np.nan, np.nan
    tiles, inv = np.unique(t, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        k = rng.integers(0, len(tiles), len(tiles))
        bs.append(sums[k].sum() / cnts[k].sum())
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 6:
        return np.nan
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def pixel_slopes(ny, P, years, mask, y0, y1):
    sel = (years >= y0) & (years <= y1)
    out = np.full(mask.shape, np.nan)
    for i, j in zip(*np.where(mask)):
        y, p = ny[sel, i, j], P[sel, i, j] / 100.0
        ok = np.isfinite(y) & np.isfinite(p)
        if ok.sum() >= 6 and np.ptp(p[ok]) > 0:
            out[i, j] = np.polyfit(p[ok], y[ok], 1)[0]
    return out


def pre_r2(ny, P, years, mask, pre=PRE):
    """R^2 of the linear NDVI~P relation over the baseline years for each pixel (nan if data are insufficient)"""
    sel = (years >= pre[0]) & (years <= pre[1])
    out = np.full(mask.shape, np.nan)
    for i, j in zip(*np.where(mask)):
        y, p = ny[sel, i, j], P[sel, i, j]
        ok = np.isfinite(y) & np.isfinite(p)
        if ok.sum() < 7 or np.ptp(p[ok]) == 0 or np.var(y[ok]) == 0:
            continue
        b = np.polyfit(p[ok], y[ok], 1)
        out[i, j] = 1 - np.var(y[ok] - np.polyval(b, p[ok])) / np.var(y[ok])
    return out


# ---------- inputs ----------
def load_inputs():
    import xarray as xr
    z, dist, irr, rain, tile = load_all()
    lat, lon = z["lat"], z["lon"]
    mask = ((irr + rain) >= 0.30) & np.isfinite(dist)
    nd = xr.open_dataset("mod13c2_midEast_monthly.nc")["ndvi"]
    nd = nd.sortby("lat", ascending=False).sel(lat=slice(LAT_N, LAT_S), lon=slice(LON_W, LON_E)).load()
    years, ny = ndvi_yearly(nd)
    Ps = []
    for src in ("CHIRPS", "IMERG"):
        p = xr.open_dataset(first_existing(PRECIP[src]))["precip"]
        if p.lat[0] < p.lat[-1]:
            p = p.sortby("lat", ascending=False)
        p = p.sel(lat=slice(LAT_N + 0.3, LAT_S - 0.3), lon=slice(LON_W - 0.3, LON_E + 0.3)).load()
        Ps.append(wet_totals(p.interp(lat=nd.lat, lon=nd.lon), years))
    return lat, lon, dist, mask, tile, years, ny, (Ps[0] + Ps[1]) / 2


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    LON = np.meshgrid(lon, lat)[0]
    S = mask & (dist < 0) & (dist >= -MAXD)
    T = mask & (dist > 0) & (dist <= MAXD)
    zones = {"Syria": S, "Turkey": T}

    # ---- A) sensitivity to precipitation ----
    rows = []
    for (y0, y1) in ((2001, 2010), (2012, 2018), (2019, 2025)):
        for zn, zm in zones.items():
            sl = pixel_slopes(ny, P, years, zm, y0, y1)
            m, lo, hi = boot_mean(sl[zm], tile[zm])
            rows.append(dict(zone=zn, period=f"{y0}-{y1}", slope_ndvi_per_100mm=m, ci_low=lo, ci_high=hi, n_pix=int(np.isfinite(sl[zm]).sum())))
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(OUT, "sensitivity.csv"), index=False, float_format="%.4g")
    print("NDVI sensitivity to wet-season rain (NDVI per 100 mm), pixel-mean slope, tile-bootstrap 95% CI")
    print(sens.round(3).to_string(index=False))

    res = residuals(ny, P, years, mask)
    ev = pd.DataFrame(event_series(res, dist, tile, years, mask, nboot=100))
    band = mask & (np.abs(dist) <= 50)
    ev["band_rain_mm"] = [np.nanmean(P[k][band]) for k in range(len(years))]
    post = ev[ev.year >= 2012].copy()
    q1, q2 = np.nanpercentile(post.band_rain_mm, [33.3, 66.7])
    post["rain_class"] = np.where(post.band_rain_mm <= q1, "dry", np.where(post.band_rain_mm <= q2, "middle", "wet"))
    g = post.groupby("rain_class").agg(n_years=("year", "size"), mean_jump=("jump", "mean"), mean_rain_mm=("band_rain_mm", "mean"),
                                       years=("year", lambda s: " ".join(map(str, s))))
    g.to_csv(os.path.join(OUT, "jump_by_rain.csv"), float_format="%.4g")
    print("\nBorder jump (Turkey - Syria, rain-adjusted) by rainfall class, years >= 2012")
    print(g.to_string())
    rho = spearman(post.jump.values, post.band_rain_mm.values)
    print(f"Spearman correlation jump vs band wet-season rain, 2012-2025 (n={len(post)}): {rho:.2f}"
          " (negative = bigger jump in drier years)")

    # ---- B) abandonment and recovery ----
    pre = (years >= PRE[0]) & (years <= PRE[1])
    sd = np.nanstd(res[pre], axis=0, ddof=1)
    sd = np.where(np.isfinite(sd), np.maximum(sd, 0.02), np.nan)
    zsc = res / sd
    r2 = pre_r2(ny, P, years, mask)
    good = np.isfinite(r2) & (r2 >= R2_MIN)
    rr = []
    for zn, zm in zones.items():
        for sub, lm in (("all", np.ones_like(S)), ("lon<38E", LON < 38), ("lon 38-40.5E", (LON >= 38) & (LON < 40.5)), ("lon>=40.5E", LON >= 40.5)):
            mm = zm & lm & np.isfinite(r2)
            if mm.sum() >= 20:
                rr.append(dict(zone=zn, sub=sub, n_pix=int(mm.sum()), median_r2=float(np.median(r2[mm])),
                               pct_r2_below_min=100 * float(np.mean(r2[mm] < R2_MIN))))
    rr = pd.DataFrame(rr)
    rr.to_csv(os.path.join(OUT, "baseline_r2.csv"), index=False, float_format="%.4g")
    print(f"\nBaseline (2001-2010) NDVI~rain R^2 per pixel; filter keeps R^2 >= {R2_MIN}")
    print(rr.round(2).to_string(index=False))
    # Recovery assessment windows: 2019-2020 (2019 is a very wet year and the linear relation is weak in it),
    # 2020 alone, and 2023-2024 (later recovery; caution: possibly a sensor effect or the NDVI-precipitation relation in these years)
    WINS = ((2019, 2020), (2020,), (2023, 2024))
    subs = (("all", np.ones_like(S)), ("lon<38E", LON < 38), ("lon 38-40.5E", (LON >= 38) & (LON < 40.5)),
            ("lon>=40.5E", LON >= 40.5), ("dist<25km", np.abs(dist) < 25), ("dist 25-50km", (np.abs(dist) >= 25) & (np.abs(dist) < 50)),
            ("dist 50-100km", np.abs(dist) >= 50))
    allrows = []
    cat_maps = {}
    for thr in (-1.0, -1.5):
        for win in WINS:
            cat = np.full(mask.shape, np.nan)
            run = np.full(mask.shape, np.nan)
            for i, j in zip(*np.where(mask)):
                cat[i, j], run[i, j] = categorize(zsc[:, i, j], years, thr=thr, rec_years=list(win))
            cat_maps[(thr, win)] = cat
            for zn, zm in zones.items():
                for sub, lm in subs:
                    for flt, fm in (("all", True), (f"R2>={R2_MIN}", good)):
                        mm = zm & lm & np.isfinite(cat) & fm
                        n = int(mm.sum())
                        if n < 20:
                            continue
                        allrows.append(dict(filter=flt, threshold=thr, recovery_years="-".join(map(str, win)), zone=zn, sub=sub, n_pix=n,
                                            pct_none_transient=100 * np.mean(cat[mm] == 0), pct_recovered=100 * np.mean(cat[mm] == 1),
                                            pct_persistent=100 * np.mean(cat[mm] == 2), mean_longest_run=float(np.nanmean(run[mm]))))
    sh = pd.DataFrame(allrows)
    sh.to_csv(os.path.join(OUT, "abandonment_shares.csv"), index=False, float_format="%.4g")
    print(f"\nLow-activity (rain-adjusted z < thr) in 2011-2020: shares of cropland pixels, only R^2 >= {R2_MIN} (thr=-1; all rows in the CSV)")
    print(sh[(sh["filter"] != "all") & (sh.threshold == -1.0)].round(1).to_string(index=False))

    # share of low-activity pixels in each year
    yr_rows = []
    for k, y in enumerate(years):
        for zn, zm in zones.items():
            for flt, fm in (("all", True), (f"R2>={R2_MIN}", good)):
                v = zsc[k][zm & fm]
                v = v[np.isfinite(v)]
                if len(v) >= 50:
                    yr_rows.append({"filter": flt, "year": int(y), "zone": zn, "pct_z_below_-1": 100 * np.mean(v < -1),
                                    "pct_z_below_-1_5": 100 * np.mean(v < -1.5), "n": len(v)})
    yr = pd.DataFrame(yr_rows)
    yr.to_csv(os.path.join(OUT, "yearly_low_share.csv"), index=False, float_format="%.4g")

    mz = np.full(mask.shape, np.nan)
    sel = (years >= 2012) & (years <= 2020)
    cnt = np.isfinite(zsc[sel]).sum(0)
    with np.errstate(all="ignore"):
        mz = np.where(cnt >= 6, np.nanmean(zsc[sel], axis=0), np.nan)
    qs = []
    for zn, zm in zones.items():
        v = mz[zm & np.isfinite(mz)]
        qs.append(dict(zone=zn, n=len(v), mean=v.mean(), p10=np.percentile(v, 10), p25=np.percentile(v, 25), median=np.median(v),
                       p75=np.percentile(v, 75), p90=np.percentile(v, 90), pct_below_minus1=100 * np.mean(v < -1)))
    qd = pd.DataFrame(qs)
    print("\nDistribution of per-pixel mean z (2012-2020):")
    print(qd.round(2).to_string(index=False))
    qd.to_csv(os.path.join(OUT, "mean_z_distribution.csv"), index=False, float_format="%.4g")

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from mpl_toolkits.basemap import Basemap

    fig, axs = plt.subplots(1, 2, figsize=(7, 3.5))
    for ax, zn, col in ((axs[0], "Syria", "tab:red"), (axs[1], "Turkey", "tab:green")):
        v = mz[zones[zn] & np.isfinite(mz)]
        ax.hist(np.clip(v, -4, 4), bins=np.linspace(-4, 4, 41), color=col, alpha=0.8)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{zn}: per-pixel mean z, 2012-2020", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hist_mean_z.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    for zn, col in (("Syria", "tab:red"), ("Turkey", "tab:green")):
        for flt, ls in (("all", "-"), (f"R2>={R2_MIN}", "--")):
            d = yr[(yr.zone == zn) & (yr["filter"] == flt)]
            ax.plot(d.year, d["pct_z_below_-1"], ls, marker="o", ms=3, color=col, label=f"{zn} ({flt})")
    ax.axhline(15.9, color="gray", ls=":", lw=0.8)
    ax.set_ylabel("% cropland pixels with z < -1")
    ax.set_title("Share of low-activity pixels per year (dotted line = 15.9% expected if z~N(0,1))", fontsize=9)
    for x in (2011, 2014, 2017):
        ax.axvline(x, color="gray", ls=":", lw=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "yearly_low_share.png"), dpi=140)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    cmap = ListedColormap(["#d9d9d9", "#f4a582", "#b2182b"])
    for ax, win in zip(axs, ((2019, 2020), (2023, 2024))):
        m = Basemap(projection="cyl", llcrnrlon=LON_W, urcrnrlon=LON_E, llcrnrlat=LAT_S, urcrnrlat=LAT_N, resolution="i", ax=ax)
        m.drawmapboundary(fill_color="white")
        m.drawcoastlines(linewidth=0.5)
        m.drawcountries(linewidth=0.9)
        m.drawparallels(np.arange(35, 39, 1), labels=[1, 0, 0, 0], fontsize=7, linewidth=0.2)
        m.drawmeridians(np.arange(36, 45, 2), labels=[0, 0, 0, 1], fontsize=7, linewidth=0.2)
        x, y = np.meshgrid(lon, lat)
        im = m.pcolormesh(x, y, np.ma.masked_invalid(cat_maps[(-1.0, win)]), cmap=cmap, vmin=-0.5, vmax=2.5, shading="auto")
        ax.set_title(f"low activity 2011-2020 (z<-1), recovery judged on {'-'.join(map(str, win))}: "
                     "grey none/transient, orange recovered, red persistent", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "map_abandonment.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    m = Basemap(projection="cyl", llcrnrlon=LON_W, urcrnrlon=LON_E, llcrnrlat=LAT_S, urcrnrlat=LAT_N, resolution="i", ax=ax)
    m.drawmapboundary(fill_color="white")
    m.drawcoastlines(linewidth=0.5)
    m.drawcountries(linewidth=0.9)
    m.drawparallels(np.arange(35, 39, 1), labels=[1, 0, 0, 0], fontsize=7, linewidth=0.2)
    m.drawmeridians(np.arange(36, 45, 2), labels=[0, 0, 0, 1], fontsize=7, linewidth=0.2)
    x, y = np.meshgrid(lon, lat)
    im = m.pcolormesh(x, y, np.ma.masked_invalid(r2), cmap="viridis", vmin=0, vmax=1, shading="auto")
    fig.colorbar(im, ax=ax, shrink=0.7, label=f"R$^2$ of NDVI~rain, {PRE[0]}-{PRE[1]} (filter keeps >= {R2_MIN})")
    ax.set_title("Baseline NDVI-rain fit quality per cropland pixel", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "map_baseline_r2.png"), dpi=140)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
