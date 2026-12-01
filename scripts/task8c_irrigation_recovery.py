"""
(a) Test of the difference in border jump between irrigated and rainfed land (tile bootstrap, common sample for both groups)
    H0: jump(irrigated) - jump(rainfed) = 0.   Jump = Turkey-Syria difference in intercepts from the rainfall-adjusted step (linear fit, as in task3f/8).
    Irrigated: irr >= 0.3; rainfed: (rain+mosaic) >= 0.3 and irr < 0.1 (same definition as the paper). Cases: all pixels / R2>=0.3, exclusion distance 0 and 10 km.
(b) Recovery of NDVI activity by year: 2023, 2024, and recovery in both years (z >= -0.5 in both)
    for pixels that had a sustained low-activity period (>= 2 consecutive years with z < -1) during 2011-2020.
Prerequisites: the same prerequisites as task8_robust_checks.py   Run:  python task8c_irrigation_recovery.py
Output (robust8_out): irr_vs_rainfed_test.csv, recovery_by_year.csv
"""
import os
import numpy as np
import pandas as pd

from task3g_border_controls import load_all
from task3h_event_study import residuals
from task3i_abandonment import load_inputs, pre_r2, categorize
from task8_robust_checks import step_map, MIN_MEAN_NDVI, OUT, PRE

FIT = 50.0
NBOOT = 1000


def _est(d, v):
    out = []
    for side in (d < 0, d > 0):
        if side.sum() < 8:
            return np.nan
        out.append(np.polyfit(d[side], v[side], 1)[1])
    return out[1] - out[0]


def jump_diff(dist, v, tile, g1, g2, gap=0, nboot=NBOOT, seed=0):
    """Jump of group 1 and group 2 and their difference; both on the same tile-bootstrap sample"""
    d = np.where(np.abs(dist) >= gap, dist, np.nan)
    base = np.isfinite(d) & np.isfinite(v) & (np.abs(d) <= FIT)
    i1, i2 = np.where((base & g1).ravel())[0], np.where((base & g2).ravel())[0]
    d, v, t = d.ravel(), v.ravel(), tile.ravel()
    point = (_est(d[i1], v[i1]), _est(d[i2], v[i2]))
    tiles = np.unique(t[np.concatenate([i1, i2])])
    by1 = {k: i1[t[i1] == k] for k in tiles}
    by2 = {k: i2[t[i2] == k] for k in tiles}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        pick = rng.choice(tiles, len(tiles))
        a = _est(d[np.concatenate([by1[k] for k in pick])], v[np.concatenate([by1[k] for k in pick])])
        b = _est(d[np.concatenate([by2[k] for k in pick])], v[np.concatenate([by2[k] for k in pick])])
        if np.isfinite(a) and np.isfinite(b):
            bs.append((a, b))
    bs = np.array(bs)
    diff = bs[:, 0] - bs[:, 1]
    p = 2 * min(np.mean(diff <= 0), np.mean(diff >= 0))
    return point, np.percentile(bs[:, 0], [2.5, 97.5]), np.percentile(bs[:, 1], [2.5, 97.5]), np.percentile(diff, [2.5, 97.5]), p, \
        [int(((d[i] < 0)).sum()) for i in (i1, i2)], [int(((d[i] > 0)).sum()) for i in (i1, i2)]


def irrigation_test(lat, lon, dist, mask, tile, years, ny, P):
    z, dist2, irr, rain, tile2 = load_all()
    valid = mask & (np.nanmean(ny, axis=0) >= MIN_MEAN_NDVI)
    step = step_map(ny, P, years, valid, 1)
    r2 = pre_r2(ny, P, years, mask)
    g_irr = irr >= 0.3
    g_rain = ((rain >= 0.3) & (irr < 0.1)) & ~g_irr
    rows = []
    for flt, keep in (("all", np.ones_like(valid)), ("R2>=0.3", np.isfinite(r2) & (r2 >= 0.3))):
        for gap in (0, 10):
            v = np.where(keep, step, np.nan)
            pt, c1, c2, cd, p, ns, nt = jump_diff(dist, v, tile, g_irr, g_rain, gap)
            rows.append(dict(r2_filter=flt, gap_km=gap, jump_irrigated=pt[0], irr_lo=c1[0], irr_hi=c1[1],
                             jump_rainfed=pt[1], rain_lo=c2[0], rain_hi=c2[1], diff=pt[0] - pt[1], diff_lo=cd[0], diff_hi=cd[1],
                             p_boot=p, n_syria_irr=ns[0], n_turkey_irr=nt[0], n_syria_rain=ns[1], n_turkey_rain=nt[1]))
            print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1), flush=True)
    return pd.DataFrame(rows)


def recovery_by_year(dist, mask, tile, years, ny, P):
    res = residuals(ny, P, years, mask)
    pre = (years >= PRE[0]) & (years <= PRE[1])
    sd = np.nanstd(res[pre], axis=0, ddof=1)
    sd = np.where(np.isfinite(sd), np.maximum(sd, 0.02), np.nan)
    zsc = res / sd
    r2 = pre_r2(ny, P, years, mask)
    good = np.isfinite(r2) & (r2 >= 0.3)
    cats = {w: np.full(mask.shape, np.nan) for w in ("2023", "2024")}
    for i, j in zip(*np.where(mask)):
        for w, yy in (("2023", [2023]), ("2024", [2024])):
            cats[w][i, j] = categorize(zsc[:, i, j], years, thr=-1.0, rec_years=yy)[0]
    rows = []
    zones = {"Syria": mask & (dist < 0) & (dist >= -100), "Turkey": mask & (dist > 0) & (dist <= 100)}
    for zn, zm in zones.items():
        for flt, fm in (("all", True), ("R2>=0.3", good)):
            m = zm & fm & np.isfinite(cats["2023"]) & np.isfinite(cats["2024"])
            n = int(m.sum())
            low = m & (np.isin(cats["2023"], (1, 2)))        # sustained low-activity period in 2011-2020
            r23, r24 = cats["2023"] == 1, cats["2024"] == 1
            rows.append(dict(zone=zn, filter=flt, n_pix=n, n_low_spell=int(low.sum()),
                             pct_recovered_2023=100 * float((m & r23).sum()) / n, pct_recovered_2024=100 * float((m & r24).sum()) / n,
                             pct_recovered_both=100 * float((m & r23 & r24).sum()) / n,
                             pct_recovered_2023_not_2024=100 * float((m & r23 & ~r24).sum()) / n,
                             pct_of_low_spell_recovered_both=100 * float((low & r23 & r24).sum()) / max(int(low.sum()), 1)))
    df = pd.DataFrame(rows)
    print(df.round(1).to_string(index=False))
    return df


def main():
    os.makedirs(OUT, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    print("== Irrigated vs rainfed border jump ==")
    t = irrigation_test(lat, lon, dist, mask, tile, years, ny, P)
    t.to_csv(os.path.join(OUT, "irr_vs_rainfed_test.csv"), index=False, float_format="%.4g")
    print("\n== Recovery of NDVI activity by year ==")
    r = recovery_by_year(dist, mask, tile, years, ny, P)
    r.to_csv(os.path.join(OUT, "recovery_by_year.csv"), index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
