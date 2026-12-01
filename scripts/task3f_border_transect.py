"""
Transect perpendicular to the Syria-Turkey border: post-2011 NDVI jump (precipitation-adjusted) as a function of signed distance from the border

Prerequisite: task3e_syria_pixels.py must have been run first (file syria_pixels_out/pixels.npz).
Signed distance: Syria negative, Turkey positive (km). The distance is measured to the midpoints of adjacent
Syria/Turkey pixel pairs on the 0.05-degree grid (accuracy about one pixel, ~5 km). The border comes from the
regionmask country mask (50m preferred).

For each baseline land-cover class (cropland, rangeland, forest):
  - the jump c (from task3e) versus distance, for the two precipitation sources CI (CHIRPS+IMERG) and ERA5Land
  - mean maximum NDVI in the pre (2001-2010) and post (2012-2025) periods versus distance
  - "jump at the border" estimate = difference of the intercepts of linear fits on the two sides (within 50 km), with a
    confidence interval from a bootstrap over 0.5-degree tiles (to account for spatial correlation)
Output (folder border_out): transect_<class>.png and border_jump.csv
Usage:  python task3f_border_transect.py
"""
import os
import numpy as np
from task3d_nsyria import ndvi_yearly, CROP_MIN
from task3e_syria_pixels import LON_W, LON_E, LAT_S, LAT_N, PRE, POST, country_masks

OUT = "border_out"
MAXD = 100.0
FIT = 50.0
BIN = 10.0
KM = 111.0
CLASSES = {  # CCI groups and baseline fraction threshold
    "cropland": (("crop_irrigated", "crop_rainfed", "crop_mosaic"), CROP_MIN),
    "rangeland": (("rangeland",), 0.5),
    "forest": (("forest",), 0.5),
}


def border_points(cm, num, lat, lon):
    """Midpoints of adjacent pixel pairs (4-neighbourhood) where one is Syria and the other Turkey -> (lon, lat)"""
    S, T = cm == num["SY"], cm == num["TR"]
    pts = []
    for a, b, dy, dx in ((S, T, 0, 1), (T, S, 0, 1), (S, T, 1, 0), (T, S, 1, 0)):
        A = a[:a.shape[0] - dy, :a.shape[1] - dx]
        B = b[dy:, dx:]
        ii, jj = np.where(A & B)
        for i, j in zip(ii, jj):
            pts.append(((lon[j] + lon[j + dx]) / 2, (lat[i] + lat[i + dy]) / 2))
    return np.array(sorted(set(pts)))


def signed_distance(cm, num, lat, lon):
    bp = border_points(cm, num, lat, lon)
    if len(bp) == 0:
        raise SystemExit("no border found between SY and TR in the mask")
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    d = np.full(cm.shape, np.nan)
    sel = np.isin(cm, [num["SY"], num["TR"]])
    for i, j in zip(*np.where(sel)):
        dx = (bp[:, 0] - LON[i, j]) * KM * np.cos(np.deg2rad(LAT[i, j]))
        dy = (bp[:, 1] - LAT[i, j]) * KM
        d[i, j] = np.sqrt(dx ** 2 + dy ** 2).min()
    return np.where(cm == num["SY"], -d, d)


def jump(d, v, tile, nboot=500, seed=0):
    """Difference of intercepts (Turkey - Syria) at d=0; confidence interval from a tile bootstrap"""
    ok = np.isfinite(d) & np.isfinite(v) & (np.abs(d) <= FIT)

    def est(idx):
        out = []
        for side in (d[idx] < 0, d[idx] > 0):
            x, y = d[idx][side], v[idx][side]
            if len(x) < 8:
                return np.nan
            out.append(np.polyfit(x, y, 1)[1])
        return out[1] - out[0]
    idx0 = np.where(ok)[0]
    if len(idx0) < 20:
        return np.nan, np.nan, np.nan
    point = est(idx0)
    tiles = np.unique(tile[idx0])
    by = {t: idx0[tile[idx0] == t] for t in tiles}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        pick = rng.choice(tiles, len(tiles))
        e = est(np.concatenate([by[t] for t in pick]))
        if np.isfinite(e):
            bs.append(e)
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) > 50 else (np.nan, np.nan))
    return point, lo, hi


def bin_stats(d, v):
    edges = np.arange(-MAXD, MAXD + BIN, BIN)
    mid = (edges[:-1] + edges[1:]) / 2
    m = np.full(len(mid), np.nan)
    q1, q3 = m.copy(), m.copy()
    for k in range(len(mid)):
        s = (d >= edges[k]) & (d < edges[k + 1]) & np.isfinite(v)
        if s.sum() >= 5:
            m[k] = np.mean(v[s])
            q1[k], q3[k] = np.percentile(v[s], [25, 75])
    return mid, m, q1, q3


def main():
    import xarray as xr
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join("syria_pixels_out", "pixels.npz"))
    lat, lon, years = z["lat"], z["lon"], z["years"]
    nd = xr.open_dataset("mod13c2_midEast_monthly.nc")["ndvi"]
    nd = nd.sortby("lat", ascending=False).sel(lat=slice(LAT_N, LAT_S), lon=slice(LON_W, LON_E)).load()
    assert nd.lat.size == lat.size and nd.lon.size == lon.size, "grid differs from task3e output"
    _, ny = ndvi_yearly(nd)
    pre = np.nanmean(ny[(years >= PRE[0]) & (years <= PRE[1])], axis=0)
    post = np.nanmean(ny[(years >= POST[0]) & (years <= POST[1])], axis=0)

    import regionmask
    cm, num = country_masks(lat, lon)
    # Prefer the 50m border if available
    try:
        dr = regionmask.defined_regions
        for ver in ("natural_earth_v5_0_0", "natural_earth_v4_1_0"):
            if hasattr(dr, ver):
                cs = getattr(dr, ver).countries_50
                cm50 = cs.mask(lon, lat).values
                n50 = {}
                for k, (a, n) in enumerate(zip(cs.abbrevs, cs.names)):
                    if a in ("SY", "SYR") or n == "Syria":
                        n50["SY"] = cs.numbers[k]
                    if a in ("TR", "TUR") or n == "Turkey":
                        n50["TR"] = cs.numbers[k]
                cm, num = cm50, n50
                print("using Natural Earth 50m country borders")
                break
    except Exception as e:
        print("50m borders unavailable, using 110m:", str(e)[:80])
    dist = signed_distance(cm, num, lat, lon)
    print("pixels within +-%d km: Syria %d, Turkey %d" % (
        MAXD, int(np.sum((dist < 0) & (dist >= -MAXD))), int(np.sum((dist > 0) & (dist <= MAXD)))))

    lc = xr.open_dataset("lc_fractions_005deg.nc")
    def base(groups):
        out = 0
        for g in groups:
            a = lc[f"frac_{g}_2000"].sel(lat=nd.lat, lon=nd.lon, method="nearest").values
            b = lc[f"frac_{g}_2005"].sel(lat=nd.lat, lon=nd.lon, method="nearest").values
            out = out + np.minimum(a, b)
        return out
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    tile = (np.floor(LON / 0.5) * 1000 + np.floor(LAT / 0.5)).ravel()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for cls, (groups, thr) in CLASSES.items():
        mask = (base(groups) >= thr) & np.isfinite(dist) & (np.abs(dist) <= MAXD) & np.isfinite(pre)
        n_s, n_t = int(np.sum(mask & (dist < 0))), int(np.sum(mask & (dist > 0)))
        print(f"{cls}: Syria pixels {n_s}, Turkey pixels {n_t}")
        if min(n_s, n_t) < 20:
            print("  too few pixels on one side; skipped")
            continue
        d = dist[mask]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for key, col in (("CI", "tab:blue"), ("ERA5Land", "tab:orange")):
            c = z[f"{key}_sc"][mask]
            mid, m, q1, q3 = bin_stats(d, c)
            axs[0].plot(mid, m, "-o", color=col, ms=4, label=f"P = {key}")
            axs[0].fill_between(mid, q1, q3, color=col, alpha=0.12)
            j, lo, hi = jump(d, c, tile.reshape(mask.shape)[mask])
            rows.append(dict(cls=cls, quantity=f"step (rain-adj), P={key}", jump_T_minus_S=j, ci_low=lo, ci_high=hi,
                             n_syria=n_s, n_turkey=n_t))
        axs[0].axvline(0, color="k", lw=1)
        axs[0].axhline(0, color="gray", lw=0.6, ls=":")
        axs[0].set_xlabel("signed distance to border, km (Syria < 0 < Turkey)")
        axs[0].set_ylabel("NDVI step after 2011 (rain-adjusted)")
        axs[0].set_title(f"{cls}: step vs distance (bin mean, IQR band)", fontsize=9)
        axs[0].legend(fontsize=8)
        for arr, lab, col in ((pre, "2001-2010", "tab:gray"), (post, "2012-2025", "tab:green")):
            mid, m, q1, q3 = bin_stats(d, arr[mask])
            axs[1].plot(mid, m, "-o", color=col, ms=4, label=lab)
        for arr, lab in ((pre, "NDVI max level 2001-2010"), (post, "NDVI max level 2012-2025")):
            j, lo, hi = jump(d, arr[mask], tile.reshape(mask.shape)[mask])
            rows.append(dict(cls=cls, quantity=lab, jump_T_minus_S=j, ci_low=lo, ci_high=hi, n_syria=n_s, n_turkey=n_t))
        axs[1].axvline(0, color="k", lw=1)
        axs[1].set_xlabel("signed distance to border, km")
        axs[1].set_ylabel("NDVI max (Mar-Oct)")
        axs[1].set_title(f"{cls}: NDVI level vs distance", fontsize=9)
        axs[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"transect_{cls}.png"), dpi=140)
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "border_jump.csv"), index=False, float_format="%.4g")
    print(df.round(3).to_string())
    print("jump = intercept(Turkey side) - intercept(Syria side) at the border, linear fits within +-%d km;" % FIT)
    print("CI = 95% bootstrap over 0.5-degree tiles. A CI excluding 0 supports a discontinuity at the border.")


if __name__ == "__main__":
    main()
