"""
Robustness test of the border jump to the quality of the baseline NDVI-precipitation relation (R^2 over 2001-2010).
The border jump of the event-study series (residual relative to the baseline relation) is computed separately for:
  all   : all cropland pixels (<=100 km from the border)
  good  : R^2 >= R2_MIN   (valid baseline precipitation-NDVI relation; "precipitation adjustment" is meaningful)
  poor  : R^2 <  R2_MIN   (NDVI mostly does not follow precipitation; residual ~ change relative to the baseline mean)
If the jump has the same sign and timing in both subsets, the result does not depend on a weak baseline relation.
Usage:  python task3j_r2_robust.py
Output (r2_out): event_by_r2.csv, period_means_by_r2.csv, event_by_r2.png
Prerequisites: task3d..task3i
"""
import os
import numpy as np
from task3h_event_study import residuals, event_series
from task3i_abandonment import load_inputs, pre_r2, R2_MIN

OUT = "r2_out"
MAXD = 100.0
PERIODS = (("2001-2010", 2001, 2010), ("2012-2015", 2012, 2015), ("2016-2018", 2016, 2018),
           ("2019-2025", 2019, 2025), ("2023-2024", 2023, 2024))


def period_means(df):
    """df: event_series rows with columns subset and year; mean jump and mean of the two sides in each period"""
    import pandas as pd
    rows = []
    for sub, g in df.groupby("subset"):
        for name, a, b in PERIODS:
            h = g[(g.year >= a) & (g.year <= b)]
            rows.append(dict(subset=sub, period=name, mean_jump=h["jump"].mean(), mean_syria=h.mean_syria.mean(),
                             mean_turkey=h.mean_turkey.mean(), n_pix=int(h.n.max()) if len(h) else 0))
    return pd.DataFrame(rows)


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    m100 = mask & (np.abs(dist) <= MAXD)
    r2 = pre_r2(ny, P, years, m100)
    res = residuals(ny, P, years, m100)
    sets = {"all": m100, "good": m100 & np.isfinite(r2) & (r2 >= R2_MIN), "poor": m100 & np.isfinite(r2) & (r2 < R2_MIN)}
    rows = []
    for name, mk in sets.items():
        ns, nt = int((mk & (dist < 0)).sum()), int((mk & (dist > 0)).sum())
        print(f"subset {name}: Syria pixels {ns}, Turkey pixels {nt}", flush=True)
        for r in event_series(res, dist, tile, years, mk, nboot=200):
            r["subset"] = name
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "event_by_r2.csv"), index=False, float_format="%.4g")
    pm = period_means(df)
    pm.to_csv(os.path.join(OUT, "period_means_by_r2.csv"), index=False, float_format="%.4g")
    print("\nMean border jump (Turkey - Syria, residual NDVI) by period and baseline-fit class")
    print(pm.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, col in (("all", "k"), ("good", "tab:blue"), ("poor", "tab:orange")):
        d = df[df.subset == name]
        ax.plot(d.year, d["jump"], "-o", ms=3, color=col, label=name)
        if name != "all":
            ax.fill_between(d.year, d.ci_low, d.ci_high, color=col, alpha=0.12)
    ax.axhline(0, color="gray", lw=0.6)
    for x in (2011, 2014, 2017):
        ax.axvline(x, color="gray", ls=":", lw=0.7)
    ax.set_ylabel("border jump of residual NDVI (Turkey - Syria)")
    ax.set_title(f"Border jump by baseline NDVI-rain fit (R$^2$ >= {R2_MIN}: good)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "event_by_r2.png"), dpi=140)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
