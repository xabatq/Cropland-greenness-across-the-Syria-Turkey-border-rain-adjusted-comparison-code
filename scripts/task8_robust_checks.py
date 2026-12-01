"""
Robustness tests for the "border jump" (Turkey - Syria difference in rainfall-adjusted NDVI)

Three changes relative to the main analysis, applied simultaneously and in all combinations:
  1) NDVI~precipitation relation: linear (baseline) or quadratic (NDVI = a + b p + d p^2 + c*post)
  2) Quality filter on the baseline relation: all pixels, R2 >= 0.3, R2 >= 0.5   (linear R2 of the 2001-2010 period, as in task3i)
  3) Exclusion of pixels adjacent to the border: drop |distance| < 0, 5, 10, 15 km (a 0.05-degree pixel is ~5.5 km; mixing of the two countries)
For each combination:  border jump of the adjusted step (separate lines on the two sides, extrapolation to d=0, bootstrap over 0.5-degree tiles)
and the period-wise jump of the residuals (2012-15, 2016-18, 2019-22, 2023-24) for selected combinations.

Prerequisites: the same files and folders as task3i (mod13c2_midEast_monthly.nc, lc_fractions_005deg.nc, syria_pixels_out/pixels.npz, precipitation).
Run:   python task8_robust_checks.py
Output (robust8_out): jump_checks.csv, period_checks.csv, jump_checks.png
Run time: a few minutes.
"""
import os
import sys
import numpy as np
import pandas as pd

from task3f_border_transect import jump
from task3i_abandonment import load_inputs, pre_r2

OUT = "robust8_out"
PRE, POST = (2001, 2010), (2012, 2025)
DEGS = (1, 2)
R2S = (("all", 0.0), ("R2>=0.3", 0.3), ("R2>=0.5", 0.5))
GAPS = (0, 5, 10, 15)
PERIODS = ((2012, 2015), (2016, 2018), (2019, 2022), (2023, 2024))
MIN_MEAN_NDVI = 0.15
NBOOT = 300


def design(p, deg, mu, sd):
    z = (p - mu) / sd
    return np.column_stack([np.ones_like(z)] + [z ** k for k in range(1, deg + 1)])


def step_map(ny, P, years, mask, deg):
    """Step c from OLS: NDVI = a + f(P) + c*post  (pre 2001-2010, post 2012-2025, 2011 excluded)"""
    out = np.full(mask.shape, np.nan)
    sel = ((years >= PRE[0]) & (years <= PRE[1])) | ((years >= POST[0]) & (years <= POST[1]))
    for i, j in zip(*np.where(mask)):
        y, p = ny[:, i, j], P[:, i, j]
        ok = np.isfinite(y) & np.isfinite(p) & sel
        post = (years >= POST[0]).astype(float)
        if (ok & (post == 0)).sum() < 7 or (ok & (post == 1)).sum() < 10:
            continue
        mu, sd = p[ok].mean(), max(p[ok].std(), 1e-6)
        X = np.column_stack([design(p[ok], deg, mu, sd), post[ok]])
        beta = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        out[i, j] = beta[-1]
    return out


def resid_map(ny, P, years, mask, deg):
    """Residuals relative to the fit of the 2001-2010 baseline period (degree deg) for all years"""
    res = np.full(ny.shape, np.nan, "float32")
    pre = (years >= PRE[0]) & (years <= PRE[1])
    for i, j in zip(*np.where(mask)):
        y, p = ny[:, i, j], P[:, i, j]
        ok = pre & np.isfinite(y) & np.isfinite(p)
        if ok.sum() < 7:
            continue
        mu, sd = p[ok].mean(), max(p[ok].std(), 1e-6)
        beta = np.linalg.lstsq(design(p[ok], deg, mu, sd), y[ok], rcond=None)[0]
        ok2 = np.isfinite(y) & np.isfinite(p)
        res[ok2, i, j] = y[ok2] - design(p[ok2], deg, mu, sd) @ beta
    return res


def jump_with_gap(dist, v, tile, gap, nboot=NBOOT):
    d = np.where(np.abs(dist) >= gap, dist, np.nan)
    ok = np.isfinite(d) & np.isfinite(v)
    n_s, n_t = int(np.sum(ok & (d < 0) & (np.abs(d) <= 50))), int(np.sum(ok & (d > 0) & (d <= 50)))
    pt, lo, hi = jump(d[ok], v[ok], tile[ok], nboot=nboot)
    return pt, lo, hi, n_s, n_t


def run_checks(dist, mask, tile, years, ny, P, nboot=NBOOT):
    r2 = pre_r2(ny, P, years, mask)
    valid = mask & (np.nanmean(ny, axis=0) >= MIN_MEAN_NDVI)
    rows, prow = [], []
    steps = {deg: step_map(ny, P, years, valid, deg) for deg in DEGS}
    res = {deg: resid_map(ny, P, years, valid, deg) for deg in DEGS}
    for deg in DEGS:
        for rname, rmin in R2S:
            keep = valid & (np.isfinite(r2) & (r2 >= rmin) if rmin > 0 else True)
            for gap in GAPS:
                v = np.where(keep, steps[deg], np.nan)
                pt, lo, hi, ns, nt = jump_with_gap(dist, v, tile, gap, nboot)
                rows.append(dict(relation="linear" if deg == 1 else "quadratic", r2_filter=rname, gap_km=gap,
                                 jump=pt, ci_low=lo, ci_high=hi, n_syria=ns, n_turkey=nt))
                print(f"step  {rows[-1]['relation']:9s} {rname:8s} gap {gap:2d} km: {pt:+.3f} ({lo:+.3f},{hi:+.3f})  n={ns}/{nt}", flush=True)
                if gap in (0, 10):
                    for a, b in PERIODS:
                        sel = (years >= a) & (years <= b)
                        m = np.nanmean(res[deg][sel], axis=0)
                        m = np.where(keep, m, np.nan)
                        pt2, lo2, hi2, _, _ = jump_with_gap(dist, m, tile, gap, nboot)
                        prow.append(dict(relation=rows[-1]["relation"], r2_filter=rname, gap_km=gap, period=f"{a}-{b}",
                                         jump=pt2, ci_low=lo2, ci_high=hi2))
    return pd.DataFrame(rows), pd.DataFrame(prow), r2


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    labs, y = [], 0
    for _, r in df.iterrows():
        col = "#D55E00" if r.relation == "quadratic" else "#0072B2"
        ax.plot([r.ci_low, r.ci_high], [y, y], "-", color=col, lw=1.2)
        ax.plot(r["jump"], y, "o", color=col, ms=3.5)
        labs.append(f"{r.relation}, {r.r2_filter}, gap {int(r.gap_km)} km")
        y += 1
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs, fontsize=6)
    ax.invert_yaxis()
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Rain-adjusted NDVI step at the border (Turkey - Syria), 95 % CI")
    fig.savefig(path, dpi=150)


def main():
    os.makedirs(OUT, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    df, pdf, r2 = run_checks(dist, mask, tile, years, ny, P)
    df.to_csv(os.path.join(OUT, "jump_checks.csv"), index=False, float_format="%.4g")
    pdf.to_csv(os.path.join(OUT, "period_checks.csv"), index=False, float_format="%.4g")
    plot(df, os.path.join(OUT, "jump_checks.png"))
    print("\nPeriod jumps of mean residuals (gap 0 and 10 km):")
    print(pdf.round(3).to_string(index=False))
    ms = mask & np.isfinite(r2)
    for zn, zm in (("Syria", dist < 0), ("Turkey", dist > 0)):
        m = ms & zm & (np.abs(dist) <= 50)
        print(f"{zn}: share of pixels with R2>=0.3: {100*np.mean(r2[m]>=0.3):.0f} %, >=0.5: {100*np.mean(r2[m]>=0.5):.0f} %")


if __name__ == "__main__":
    main()
