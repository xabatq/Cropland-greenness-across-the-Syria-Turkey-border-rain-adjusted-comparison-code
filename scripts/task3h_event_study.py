"""
Priorities 1 and 2:
  event   : event study; the border jump in rain-adjusted residual NDVI for each year 2001-2025, together with the
            mean residual on each side of the border (within 50 km), so that the timing of the gap opening and the
            contributions of Syria and Turkey can be seen. The per-pixel NDVI-precipitation relation is fitted
            using 2001-2010 only; residuals in later years are therefore the "deviation from the pre-war relation".
            Precipitation: CI (CHIRPS+IMERG, primary), CHIRPS, IMERG, and ERA5Land excluding 2023-2024.
  era5diag: diagnose the timing of the ERA5-Land error: monthly ratio of ERA5-Land to IMERG and to CHIRPS in three
            boxes (central Turkey, western Iran, northern Syria) for 2019-2025, to identify the month from which the
            drop begins.
Usage:
    python task3h_event_study.py era5diag
    python task3h_event_study.py event
Prerequisites: task3d, task3e, task3f, task3g and the output syria_pixels_out/pixels.npz.
Output (event_out): event_study.csv, event_study.png, era5_ratio.csv
"""
import os
import sys
import numpy as np
import task3f_border_transect as bt
from task3f_border_transect import jump
from task3d_nsyria import ndvi_yearly, wet_totals, first_existing, PRECIP
from task3e_syria_pixels import LON_W, LON_E, LAT_S, LAT_N
from task3g_border_controls import load_all

OUT = "event_out"
PRE = (2001, 2010)
YEARS = np.arange(2001, 2026)
MAXD = 100.0


def residuals(ny, P, years, mask):
    """NDVI residual relative to the NDVI~P line fitted over the PRE years (per pixel)"""
    pre = (years >= PRE[0]) & (years <= PRE[1])
    res = np.full(ny.shape, np.nan, "float32")
    for i, j in zip(*np.where(mask)):
        y, p = ny[:, i, j], P[:, i, j]
        ok = pre & np.isfinite(y) & np.isfinite(p)
        if ok.sum() < 7:
            continue
        b = np.polyfit(p[ok], y[ok], 1)
        ok2 = np.isfinite(y) & np.isfinite(p)
        res[ok2, i, j] = y[ok2] - np.polyval(b, p[ok2])
    return res


def event_series(res, dist, tile, years, mask, nboot=200):
    rows = []
    bt.FIT = 50.0
    for k, y in enumerate(years):
        v = res[k]
        m = mask & np.isfinite(v)
        if m.sum() < 100:
            rows.append(dict(year=int(y), jump=np.nan, ci_low=np.nan, ci_high=np.nan, mean_syria=np.nan, mean_turkey=np.nan, n=int(m.sum())))
            continue
        j, lo, hi = jump(dist[m], v[m], tile[m], nboot=nboot)
        s = m & (dist < 0) & (dist >= -50)
        t = m & (dist > 0) & (dist <= 50)
        rows.append(dict(year=int(y), jump=j, ci_low=lo, ci_high=hi, mean_syria=float(np.mean(v[s])) if s.any() else np.nan,
                         mean_turkey=float(np.mean(v[t])) if t.any() else np.nan, n=int(m.sum())))
    return rows


def event():
    import xarray as xr
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    z, dist, irr, rain, tile = load_all()
    lat, lon = z["lat"], z["lon"]
    mask = ((irr + rain) >= 0.30) & np.isfinite(dist) & (np.abs(dist) <= MAXD)
    nd = xr.open_dataset("mod13c2_midEast_monthly.nc")["ndvi"]
    nd = nd.sortby("lat", ascending=False).sel(lat=slice(LAT_N, LAT_S), lon=slice(LON_W, LON_E)).load()
    years, ny = ndvi_yearly(nd)
    Ps = {}
    for src, names in PRECIP.items():
        p = xr.open_dataset(first_existing(names))["precip"]
        if p.lat[0] < p.lat[-1]:
            p = p.sortby("lat", ascending=False)
        p = p.sel(lat=slice(LAT_N + 0.3, LAT_S - 0.3), lon=slice(LON_W - 0.3, LON_E + 0.3)).load()
        p = p.interp(lat=nd.lat, lon=nd.lon)
        Ps[src] = wet_totals(p, years)
    Ps["CI"] = (Ps["CHIRPS"] + Ps["IMERG"]) / 2
    e = Ps["ERA5Land"].copy()
    e[np.isin(years, [2023, 2024])] = np.nan
    Ps["ERA5Land_no2023-24"] = e
    del Ps["ERA5Land"]
    rows = []
    for key, P in Ps.items():
        print("event study with P =", key, flush=True)
        res = residuals(ny, P, years, mask)
        for r in event_series(res, dist, tile.ravel().reshape(dist.shape), years, mask):
            r["precip"] = key
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "event_study.csv"), index=False, float_format="%.4g")
    print(df[df.precip == "CI"].round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for key, col in (("CI", "tab:blue"), ("CHIRPS", "tab:cyan"), ("IMERG", "tab:green"), ("ERA5Land_no2023-24", "tab:orange")):
        d = df[df.precip == key]
        axs[0].plot(d.year, d.jump, "-o", ms=3, color=col, label=key)
        if key == "CI":
            axs[0].fill_between(d.year, d.ci_low, d.ci_high, color=col, alpha=0.15)
    d = df[df.precip == "CI"]
    axs[1].plot(d.year, d.mean_syria, "-o", ms=3, color="tab:red", label="Syria side (0-50 km)")
    axs[1].plot(d.year, d.mean_turkey, "-o", ms=3, color="tab:green", label="Turkey side (0-50 km)")
    for a in axs:
        a.axhline(0, color="gray", lw=0.6)
        for x in (2011, 2014, 2017):
            a.axvline(x, color="gray", ls=":", lw=0.8)
        a.legend(fontsize=8)
    axs[0].set_ylabel("border jump of rain-adjusted NDVI\n(Turkey - Syria; band = 95% CI for CI)")
    axs[1].set_ylabel("mean residual (NDVI) by side")
    axs[1].set_title("Residual relative to the 2001-2010 NDVI-rain relation", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "event_study.png"), dpi=140)
    print("wrote", OUT)


def era5diag():
    import xarray as xr
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    boxes = {"Turkey_centre": (30, 37, 44, 40), "Iran_W": (45, 31, 51, 38), "N_Syria": (36, 35, 42, 37.3)}
    era = xr.open_dataset("era5_precip_monthly.nc")["precip"]
    ref = {"IMERG": xr.open_dataset("imerg_precip_monthly.nc")["precip"],
           "CHIRPS": xr.open_dataset(first_existing(PRECIP["CHIRPS"]))["precip"]}
    rows = []
    for bn, (w, s, e, n) in boxes.items():
        a = era.sel(lat=slice(n, s), lon=slice(w, e)).sel(time=slice("2019-01", "2025-12"))
        for rn, r in ref.items():
            if r.lat[0] < r.lat[-1]:
                r = r.sortby("lat", ascending=False)
            b = r.interp(lat=a.lat, lon=a.lon).sel(time=slice("2019-01", "2025-12"))
            t = np.intersect1d(a.time.values, b.time.values)
            aa, bb = a.sel(time=t), b.sel(time=t).where(a.sel(time=t).notnull())
            ma = aa.mean(("lat", "lon")).values
            mb = bb.mean(("lat", "lon")).values
            for k, tt in enumerate(t):
                rows.append(dict(box=bn, ref=rn, month=str(tt)[:7], era5=ma[k], ref_mm=mb[k],
                                 ratio=ma[k] / mb[k] if mb[k] >= 10 else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "era5_ratio.csv"), index=False, float_format="%.4g")
    for (bn, rn), g in df.groupby(["box", "ref"]):
        g = g.assign(year=g.month.str[:4].astype(int), mon=g.month.str[5:].astype(int))
        piv = g.pivot(index="year", columns="mon", values="ratio").round(2)
        print(f"\nERA5-Land / {rn} monthly ratio, {bn} (NaN = reference < 10 mm)")
        print(piv.to_string())
    print("\nA ratio near 1 means agreement. An abrupt drop from a specific month onward indicates a change in"
          " data production or version; a gradual decline indicates model drift.")


if __name__ == "__main__":
    cmds = {"event": event, "era5diag": era5diag}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python task3h_event_study.py {era5diag|event}")
    cmds[sys.argv[1]]()
