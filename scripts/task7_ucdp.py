"""
UCDP GED (georeferenced armed-conflict events) and its relation to the residual NDVI in Syrian cropland pixels.
Manual download (free): https://ucdp.uu.se/downloads/  ->  "UCDP Georeferenced Event Dataset (GED) Global version"  ->  CSV (unzip the archive)
Usage:  python task7_ucdp.py GEDEvent_v??_?.csv
Required columns: year, latitude, longitude, where_prec, best (the others are ignored)
Spatial precision: only events with where_prec <= 2 (from memory: 1 = exact, 2 = up to about 25 km); verify this value in the UCDP codebook text.

Exposure index: logarithm of (1 + number of events within 25 km of the pixel).
 A) Cross-sectional: cumulative exposure 2012-2018 versus the mean z of 2016-2018 (classes: no events / low / high)
 B) Panel: z(pixel, year) on exposure (current year + previous year), with pixel and year fixed effects, 2011-2020,
    bootstrap confidence interval over 0.5-degree tiles.
Caveat: recorded events depend on media coverage and access; the relation is not causal.
Output (ucdp_out): events_by_year.csv, cross_section.csv, panel_fe.csv
Prerequisites: task3d..task3i and task6 (functions only)
"""
import os
import sys
import numpy as np
from task6_viirs_ntl import to_grid, LAT_N, LON_W

OUT = "ucdp_out"
RADIUS = 2            # 0.05-degree block -> 0.25-degree window (~25 km)
WHERE_PREC_MAX = 2
EV_BOX = (34.0, 33.5, 46.0, 39.5)   # lon_w, lat_s, lon_e, lat_n


def grid_counts(lat, lon, year, years, H=100, W=200):
    out = np.zeros((len(years), H, W))
    ii = np.floor((LAT_N - lat) / 0.05).astype(int)
    jj = np.floor((lon - LON_W) / 0.05).astype(int)
    ok = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
    for k, y in enumerate(years):
        s = ok & (year == y)
        np.add.at(out[k], (ii[s], jj[s]), 1.0)
    return out


def box_sum(a, r):
    """Sum over a (2r+1)x(2r+1) window (zero outside the grid)"""
    H, W = a.shape
    p = np.pad(a, r, constant_values=0.0)
    return sum(p[i:i + H, j:j + W] for i in range(2 * r + 1) for j in range(2 * r + 1))


def twfe_slope(Z, X):
    """Slope of z on x with row (pixel) and column (year) fixed effects for complete arrays (n x T)"""
    dm = lambda a: a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
    zd, xd = dm(Z), dm(X)
    den = float((xd ** 2).sum())
    return float((xd * zd).sum() / den) if den > 0 else np.nan


def twfe_boot(Z, X, tile, nboot=300, seed=0):
    tiles = np.unique(tile)
    groups = [np.where(tile == t)[0] for t in tiles]
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(nboot):
        pick = rng.integers(0, len(tiles), len(tiles))
        idx = np.concatenate([groups[k] for k in pick])
        b.append(twfe_slope(Z[idx], X[idx]))
    b = np.array(b)
    return twfe_slope(Z, X), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def class_table(x, y, t, nboot=300):
    """Classes: none (x=0), low (at or below the median of positive values), high; mean of y and bootstrap interval over tiles"""
    from task3i_abandonment import boot_mean, spearman
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, t = x[ok], y[ok], t[ok]
    if len(x) < 60:
        return None
    pos = x[x > 0]
    med = np.median(pos) if len(pos) else np.inf
    out = dict(n=int(len(x)), spearman=spearman(x, y), n_none=int((x == 0).sum()))
    for name, m in (("none", x == 0), ("low", (x > 0) & (x <= med)), ("high", x > med)):
        if m.sum() >= 20:
            mm = boot_mean(y[m], t[m], nboot)
            out[f"z_{name}"], out[f"ci_{name}"], out[f"n_{name}"] = mm[0], f"{mm[1]:.2f}..{mm[2]:.2f}", int(m.sum())
    return out


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(sys.argv[1], low_memory=False)
    need = ["year", "latitude", "longitude", "where_prec", "best"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"missing columns {miss}; columns found: {list(df.columns)}")
    w, s, e, n = EV_BOX
    df = df[(df.longitude.between(w, e)) & (df.latitude.between(s, n))]
    print(f"events in box {EV_BOX}: {len(df)}; where_prec distribution:\n{df.where_prec.value_counts().sort_index().to_string()}")
    df = df[df.where_prec <= WHERE_PREC_MAX]
    ev = df.groupby("year").agg(events=("year", "size"), deaths_best=("best", "sum"))
    ev.to_csv(os.path.join(OUT, "events_by_year.csv"))
    print(f"\nEvents with where_prec <= {WHERE_PREC_MAX} in the study box, by year")
    print(ev.loc[2008:2024].to_string())

    from task3i_abandonment import load_inputs, pre_r2
    from task3h_event_study import residuals
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    m100 = mask & (np.abs(dist) <= 100)
    r2 = pre_r2(ny, P, years, m100)
    res = residuals(ny, P, years, m100)
    pre = (years >= 2001) & (years <= 2010)
    sd = np.nanstd(res[pre], axis=0, ddof=1)
    z = res / np.where(np.isfinite(sd), np.maximum(sd, 0.02), np.nan)

    ey = np.arange(2010, 2021)
    cnt = grid_counts(df.latitude.values, df.longitude.values, df.year.values, ey)
    S = np.stack([to_grid(box_sum(cnt[k], RADIUS), lat, lon) for k in range(len(ey))])     # (ey, nlat, nlon)
    syria = m100 & (dist < 0)
    good = np.isfinite(r2) & (r2 >= 0.3)
    subs = (("0-100km", np.ones_like(syria)), ("0-50km", np.abs(dist) < 50), ("50-100km", np.abs(dist) >= 50))
    flt = (("all", np.ones_like(syria)), ("R2>=0.3", good))

    # A) cross-sectional
    cum = S[(ey >= 2012) & (ey <= 2018)].sum(0)
    x = np.log1p(cum)
    zpeak = np.nanmean(z[(years >= 2016) & (years <= 2018)], axis=0)
    rows = []
    for dn, dm in subs:
        for fn, fm in flt:
            sel = syria & dm & fm
            t = class_table(x[sel], zpeak[sel], tile[sel])
            if t:
                rows.append(dict(analysis="cross-section: cum. events 2012-18 vs mean z 2016-18", dist=dn, filter=fn, **t))
    cs = pd.DataFrame(rows)
    cs.to_csv(os.path.join(OUT, "cross_section.csv"), index=False, float_format="%.3g")
    print("\nCross-section (Syria): mean z 2016-18 by exposure class")
    print(cs.round(2).to_string(index=False))

    # B) panel
    py = np.arange(2011, 2021)
    Zp = np.stack([z[years == y][0] for y in py], axis=-1)                         # (nlat, nlon, T)
    Xp = np.stack([np.log1p(S[ey == y][0] + S[ey == y - 1][0]) for y in py], axis=-1)
    rows = []
    for dn, dm in subs:
        for fn, fm in flt:
            sel = syria & dm & fm & np.isfinite(Zp).all(-1) & np.isfinite(Xp).all(-1)
            if sel.sum() < 60:
                continue
            b, lo, hi = twfe_boot(Zp[sel], Xp[sel], tile[sel])
            rows.append(dict(dist=dn, filter=fn, n_pix=int(sel.sum()), slope_z_per_logevent=b, ci_low=lo, ci_high=hi,
                             sd_x=float(Xp[sel].std())))
    pf = pd.DataFrame(rows)
    pf.to_csv(os.path.join(OUT, "panel_fe.csv"), index=False, float_format="%.3g")
    print("\nPanel with pixel and year fixed effects, 2011-2020 (Syria): d z / d log(1 + events within 25 km, this+previous year)")
    print(pf.round(3).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
