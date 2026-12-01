"""
Test of "pre-trend and placebo break dates" for the border jump (parallel trends before 2011)

(a) Placebo break: using only the 2001-2010 data; instead of 2011, we assume the FAKE years (e.g. 2005, 2006, 2007) as the break
    NDVI = a + b*P + c*1[t > Y]   and estimate the border jump c (Turkey - Syria) with the same main method.
(b) Pre-war trend difference: NDVI = a + b*P + g*(t - 2005.5) over 2001-2010; border jump g (in NDVI units per year).
If the placebo jumps are close to zero and negligible relative to 0.056, there was no differential trend between the two sides before 2011.
Prerequisites: task8_robust_checks.py and its prerequisites.   Run:  python task8b_fake_breaks.py
Output (robust8_out): fake_breaks.csv
"""
import os
import numpy as np
import pandas as pd

from task8_robust_checks import jump_with_gap, MIN_MEAN_NDVI, OUT
from task3i_abandonment import load_inputs

FAKE = (2004, 2005, 2006, 2007, 2008)
NBOOT = 300


def fake_step_map(ny, P, years, mask, brk=None, trend=False):
    out = np.full(mask.shape, np.nan)
    sel = (years >= 2001) & (years <= 2010)
    post = (years > brk).astype(float) if brk is not None else None
    tt = years - 2005.5
    for i, j in zip(*np.where(mask)):
        y, p = ny[:, i, j], P[:, i, j]
        ok = np.isfinite(y) & np.isfinite(p) & sel
        if ok.sum() < 8:
            continue
        if trend:
            X = np.column_stack([np.ones(ok.sum()), p[ok], tt[ok]])
        else:
            if (post[ok] == 0).sum() < 3 or (post[ok] == 1).sum() < 3:
                continue
            X = np.column_stack([np.ones(ok.sum()), p[ok], post[ok]])
        out[i, j] = np.linalg.lstsq(X, y[ok], rcond=None)[0][2]
    return out


def run(dist, mask, tile, years, ny, P, nboot=NBOOT):
    valid = mask & (np.nanmean(ny, axis=0) >= MIN_MEAN_NDVI)
    rows = []
    for b in FAKE:
        v = fake_step_map(ny, P, years, valid, brk=b)
        pt, lo, hi, ns, nt = jump_with_gap(dist, v, tile, 0, nboot)
        rows.append(dict(test=f"fake break after {b} (2001-2010 only)", jump=pt, ci_low=lo, ci_high=hi, n_syria=ns, n_turkey=nt))
    v = fake_step_map(ny, P, years, valid, trend=True)
    pt, lo, hi, ns, nt = jump_with_gap(dist, v * 10, tile, 0, nboot)
    rows.append(dict(test="pre-2011 NDVI trend difference (per decade)", jump=pt, ci_low=lo, ci_high=hi, n_syria=ns, n_turkey=nt))
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    return df


def main():
    os.makedirs(OUT, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    df = run(dist, mask, tile, years, ny, P)
    df.to_csv(os.path.join(OUT, "fake_breaks.csv"), index=False, float_format="%.4g")
    print("\nReference: real break (2011), linear, all pixels: 0.056 (0.024, 0.087)")


if __name__ == "__main__":
    main()
