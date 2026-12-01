"""
Border-transect controls:
 (a) Placebo borders: the same jump estimate on lines parallel to the border, inside Syria (distance -k) and inside Turkey (+k),
     k = 60..120 km. If the jump at the real border is clearly larger than the distribution of placebo jumps, the evidence is stronger.
 (b) Sensitivity to the fitting bandwidth (30, 50, 80 km) at the real border.
 (c) Separation of irrigated and rainfed cropland (CCI): irrigated: crop_irrigated fraction >= 0.3; rainfed: (rainfed+mosaic) >= 0.3 and irrigated < 0.1.
Prerequisite: task3e must have been run and syria_pixels_out/pixels.npz must exist. Uses task3f.
Usage:  python task3g_border_controls.py
Output (border_out): placebo_jumps.csv, placebo_plot.png, bandwidth.csv, irrigated_vs_rainfed.csv
"""
import os
import numpy as np
import task3f_border_transect as bt
from task3f_border_transect import signed_distance, jump
from task3d_nsyria import ndvi_yearly
from task3e_syria_pixels import LON_W, LON_E, LAT_S, LAT_N, country_masks

OUT = "border_out"
PLACEBO_K = (60, 80, 100, 120)


def load_all():
    import xarray as xr
    import regionmask
    z = np.load(os.path.join("syria_pixels_out", "pixels.npz"))
    lat, lon = z["lat"], z["lon"]
    cm, num = country_masks(lat, lon)
    dr = regionmask.defined_regions
    for ver in ("natural_earth_v5_0_0", "natural_earth_v4_1_0"):
        if hasattr(dr, ver):
            try:
                cs = getattr(dr, ver).countries_50
                cm2, n2 = cs.mask(lon, lat).values, {}
                for k, (a, n) in enumerate(zip(cs.abbrevs, cs.names)):
                    if a in ("SY", "SYR") or n == "Syria":
                        n2["SY"] = cs.numbers[k]
                    if a in ("TR", "TUR") or n == "Turkey":
                        n2["TR"] = cs.numbers[k]
                cm, num = cm2, n2
                break
            except Exception:
                pass
    dist = signed_distance(cm, num, lat, lon)
    lc = xr.open_dataset("lc_fractions_005deg.nc")
    nd_lat = xr.DataArray(lat, dims="lat")
    nd_lon = xr.DataArray(lon, dims="lon")

    def base(g):
        a = lc[f"frac_{g}_2000"].sel(lat=nd_lat, lon=nd_lon, method="nearest").values
        b = lc[f"frac_{g}_2005"].sel(lat=nd_lat, lon=nd_lon, method="nearest").values
        return np.minimum(a, b)
    irr = base("crop_irrigated")
    rain = base("crop_rainfed") + base("crop_mosaic")
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    tile = (np.floor(LON / 0.5) * 1000 + np.floor(LAT / 0.5))
    return z, dist, irr, rain, tile


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    z, dist, irr, rain, tile = load_all()
    crop = (irr + rain) >= 0.30
    base_mask = crop & np.isfinite(dist)
    res = []
    for key in ("CI", "ERA5Land"):
        c = z[f"{key}_sc"]
        m = base_mask & np.isfinite(c)
        j, lo, hi = jump(dist[m], c[m], tile[m])
        res.append(dict(kind="real border", offset_km=0, precip=key, jump=j, ci_low=lo, ci_high=hi, n=int(m.sum())))
        for k in PLACEBO_K:
            for side, sign in (("Syria", -1), ("Turkey", +1)):
                shifted = dist - sign * k       # placebo line at d = sign*k
                if side == "Syria":
                    mm = m & (dist < 0)
                else:
                    mm = m & (dist > 0)
                j2, lo2, hi2 = jump(shifted[mm], c[mm], tile[mm], nboot=300)
                res.append(dict(kind=f"placebo in {side}", offset_km=sign * k, precip=key, jump=j2, ci_low=lo2, ci_high=hi2,
                                n=int(mm.sum())))
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT, "placebo_jumps.csv"), index=False, float_format="%.4g")
    print(df.round(3).to_string())
    for key in ("CI", "ERA5Land"):
        r = df[(df.precip == key) & (df.kind == "real border")].jump.iloc[0]
        pl = df[(df.precip == key) & (df.kind != "real border")].jump.dropna()
        print(f"{key}: real jump {r:.3f}; placebo jumps: n={len(pl)}, mean {pl.mean():.3f}, "
              f"|placebo|>=|real| in {int((pl.abs() >= abs(r)).sum())} of {len(pl)} placebos")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, col, dx in (("CI", "tab:blue", -1.5), ("ERA5Land", "tab:orange", 1.5)):
        d = df[df.precip == key]
        ax.errorbar(d.offset_km + dx, d.jump, yerr=[d.jump - d.ci_low, d.ci_high - d.jump], fmt="o", color=col, capsize=2, label=key)
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_xlabel("placebo border offset, km (0 = real border; <0 inside Syria, >0 inside Turkey)")
    ax.set_ylabel("jump in NDVI step (north - south)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "placebo_plot.png"), dpi=140)

    # (b) bandwidth
    rows = []
    c = z["CI_sc"]
    m = base_mask & np.isfinite(c)
    for fit in (30, 50, 80):
        bt.FIT = fit
        j, lo, hi = jump(dist[m], c[m], tile[m])
        rows.append(dict(bandwidth_km=fit, jump=j, ci_low=lo, ci_high=hi))
    bt.FIT = 50
    bw = pd.DataFrame(rows)
    bw.to_csv(os.path.join(OUT, "bandwidth.csv"), index=False, float_format="%.4g")
    print("\nbandwidth sensitivity (P = CI):\n", bw.round(3).to_string(index=False))

    # (c) irrigated and rainfed
    rows = []
    classes = {"irrigated": (irr >= 0.30), "rainfed": ((rain >= 0.30) & (irr < 0.10))}
    for name, cm_ in classes.items():
        for key in ("CI", "ERA5Land"):
            c = z[f"{key}_sc"]
            mm = cm_ & np.isfinite(dist) & np.isfinite(c)
            ns, nt = int(np.sum(mm & (dist < 0))), int(np.sum(mm & (dist > 0)))
            if min(ns, nt) < 20:
                rows.append(dict(cls=name, precip=key, n_syria=ns, n_turkey=nt, jump=np.nan, ci_low=np.nan, ci_high=np.nan))
                continue
            j, lo, hi = jump(dist[mm], c[mm], tile[mm])
            rows.append(dict(cls=name, precip=key, n_syria=ns, n_turkey=nt, jump=j, ci_low=lo, ci_high=hi))
    ir = pd.DataFrame(rows)
    ir.to_csv(os.path.join(OUT, "irrigated_vs_rainfed.csv"), index=False, float_format="%.4g")
    print("\nirrigated vs rainfed:\n", ir.round(3).to_string(index=False))
    print("(NaN = fewer than 20 pixels on one side)")


if __name__ == "__main__":
    main()
