"""
Test of the lagged effect of conflict on residual NDVI (z) in Syrian cropland pixels, using UCDP GED data.
Two tests:
 (a) Distributed-lag regression with pixel and year fixed effects: z(i,t) on log(1+events within 25 km) in years t, t-1, t-2, t-3
      (individual coefficients and their sum; CI from a bootstrap over 0.5-degree tiles). NDVI is annual (March-October maximum),
      so a lag of 6-24 months corresponds roughly to the coefficients at lags of 0 to 2 years; resolution finer than one year is not possible.
 (b) Event study with an "onset year": for each pixel, the first year in which its event count within 25 km was >= a threshold;
      z (after subtracting the annual mean over all Syrian pixels) as a function of "years since onset" (k = -5..+8).
      If the threshold is small, the onset of all pixels is 2012-2013 and event time coincides with calendar year; the distribution table of
      onset years is printed so that this limitation is visible, and thresholds of 10, 50 and 200 are tried.
Run:  python task7b_ucdp_lags.py GEDEvent_v26_1.csv
Output (ucdp_out): lags_fe.csv, event_time.csv, event_time.png
Prerequisites: task7_ucdp.py and the other earlier scripts
"""
import os
import sys
import numpy as np
from task6_viirs_ntl import to_grid
from task7_ucdp import grid_counts, box_sum, RADIUS, WHERE_PREC_MAX, EV_BOX

OUT = "ucdp_out"
LAGS = (0, 1, 2, 3)
PY = np.arange(2011, 2023)          # years of z in the panel
EY = np.arange(2007, 2026)          # exposure years (for lags up to 3 years)
THRS = (10, 50, 200)
KS = np.arange(-5, 9)


def twfe_ols(Z, Xs):
    """Z (n,T), Xs list of (n,T) arrays: coefficients with row and column fixed effects"""
    dm = lambda a: a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
    y = dm(Z).ravel()
    X = np.stack([dm(x).ravel() for x in Xs], 1)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def twfe_boot(Z, Xs, tile, nboot=200, seed=0):
    tiles = np.unique(tile)
    groups = [np.where(tile == t)[0] for t in tiles]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(tiles), len(tiles))])
        bs.append(twfe_ols(Z[idx], [x[idx] for x in Xs]))
    bs = np.array(bs)
    b = twfe_ols(Z, Xs)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    s = bs.sum(1)
    return b, lo, hi, float(b.sum()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def event_time_means(zdm, onset, years, tile, ks=KS, nboot=200):
    """zdm: (T, n) z after subtracting the annual mean; onset: (n,) onset year or nan; mean at each k with CI over tiles"""
    from task3i_abandonment import boot_mean
    rows = []
    for k in ks:
        vals, tl = [], []
        for t, y in enumerate(years):
            sel = np.isfinite(onset) & (onset == y - k)
            if sel.any():
                vals.append(zdm[t][sel])
                tl.append(tile[sel])
        if not vals:
            continue
        v, tt = np.concatenate(vals), np.concatenate(tl)
        m, lo, hi = boot_mean(v, tt, nboot)
        rows.append(dict(k=int(k), mean_z=m, ci_low=lo, ci_high=hi, n_obs=int(np.isfinite(v).sum())))
    return rows


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(sys.argv[1], low_memory=False)
    w, s, e, n = EV_BOX
    df = df[(df.longitude.between(w, e)) & (df.latitude.between(s, n)) & (df.where_prec <= WHERE_PREC_MAX)]

    from task3i_abandonment import load_inputs, pre_r2
    from task3h_event_study import residuals
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    m100 = mask & (np.abs(dist) <= 100)
    r2 = pre_r2(ny, P, years, m100)
    res = residuals(ny, P, years, m100)
    pre = (years >= 2001) & (years <= 2010)
    sd = np.nanstd(res[pre], axis=0, ddof=1)
    z = res / np.where(np.isfinite(sd), np.maximum(sd, 0.02), np.nan)
    syria = m100 & (dist < 0)
    good = np.isfinite(r2) & (r2 >= 0.3)

    cnt = grid_counts(df.latitude.values, df.longitude.values, df.year.values, EY)
    S = np.stack([to_grid(box_sum(cnt[k], RADIUS), lat, lon) for k in range(len(EY))])      # (EY, nlat, nlon)
    L = np.log1p(S)

    # (a) distributed lag
    Zp = np.stack([z[years == y][0] for y in PY], axis=-1)
    Xs_full = [np.stack([L[EY == y - l][0] for y in PY], axis=-1) for l in LAGS]
    subs = (("0-100km", np.ones_like(syria)), ("0-50km", np.abs(dist) < 50), ("50-100km", np.abs(dist) >= 50))
    rows = []
    for dn, dm in subs:
        for fn, fm in (("all", np.ones_like(syria)), ("R2>=0.3", good)):
            sel = syria & dm & fm & np.isfinite(Zp).all(-1) & np.all([np.isfinite(x).all(-1) for x in Xs_full], axis=0)
            if sel.sum() < 60:
                continue
            b, lo, hi, sm, slo, shi = twfe_boot(Zp[sel], [x[sel] for x in Xs_full], tile[sel])
            r = dict(dist=dn, filter=fn, n_pix=int(sel.sum()))
            for i, l in enumerate(LAGS):
                r[f"lag{l}"], r[f"lag{l}_ci"] = b[i], f"{lo[i]:.3f}..{hi[i]:.3f}"
            r["sum_lags"], r["sum_ci"] = sm, f"{slo:.3f}..{shi:.3f}"
            rows.append(r)
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(OUT, "lags_fe.csv"), index=False, float_format="%.3g")
    print("Distributed-lag panel with pixel and year FE (Syria), z(t) on log(1+events within 25 km) at lags 0..3 years, years 2011-2022")
    print(tb.round(3).to_string(index=False))

    # (b) event study by onset year
    out = []
    for thr in THRS:
        reached = (S >= thr) & (EY >= 2011)[:, None, None]
        first = np.where(reached.any(0), EY[np.argmax(reached, axis=0)], np.nan)
        for fn, fm in (("all", np.ones_like(syria)), ("R2>=0.3", good)):
            sel = syria & fm & np.isfinite(first)
            if sel.sum() < 60:
                continue
            ons = first[sel]
            vals, cnts = np.unique(ons, return_counts=True)
            print(f"\nthreshold {thr} events/yr, filter {fn}: onset-year distribution (n={int(sel.sum())}):",
                  dict(zip(vals.astype(int).tolist(), cnts.tolist())))
            zs = z[:, sel]
            zdm = zs - np.nanmean(zs, axis=1, keepdims=True)
            for r in event_time_means(zdm, ons, years, tile[sel]):
                out.append(dict(threshold=thr, filter=fn, **r))
    et = pd.DataFrame(out)
    et.to_csv(os.path.join(OUT, "event_time.csv"), index=False, float_format="%.3g")
    print("\nEvent time (years since onset) vs year-demeaned z")
    print(et[et["filter"] == "all"].round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(THRS), figsize=(4.2 * len(THRS), 3.6), sharey=True)
    for ax, thr in zip(np.atleast_1d(axs), THRS):
        for fn, col in (("all", "tab:blue"), ("R2>=0.3", "tab:orange")):
            d = et[(et.threshold == thr) & (et["filter"] == fn)]
            ax.plot(d.k, d.mean_z, "-o", ms=3, color=col, label=fn)
            ax.fill_between(d.k, d.ci_low, d.ci_high, color=col, alpha=0.12)
        ax.axhline(0, color="gray", lw=0.6)
        ax.axvline(0, color="gray", ls=":", lw=0.7)
        ax.set_title(f"onset = first year with >= {thr} events within 25 km", fontsize=8)
        ax.set_xlabel("years since onset")
    np.atleast_1d(axs)[0].set_ylabel("mean z (year-demeaned)")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "event_time.png"), dpi=140)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
