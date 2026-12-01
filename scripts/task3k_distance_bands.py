"""
Distance gradient of the NDVI residual (relative to the 2001-2010 NDVI-precipitation relation) in each country.
Question: do the increase on the Turkish side and the decline on the Syrian side depend on the border (i.e. weaken
with distance from the border), or are they a country-wide trend within Turkey/Syria?  If the Turkish trend at
100-250 km from the border is the same as near the border, its cause is country-wide (irrigation, technology,
agricultural policy) and is unrelated to the "border" or to the war.
Usage:  python task3k_distance_bands.py
Output (bands_out): band_series.csv, period_means.csv, band_series.png
Prerequisites: task3d..task3i
"""
import os
import numpy as np
from task3i_abandonment import load_inputs, pre_r2, boot_mean
from task3h_event_study import residuals

OUT = "bands_out"
BANDS = ((0, 50), (50, 100), (100, 150), (150, 250))
PERIODS = (("2001-2010", 2001, 2010), ("2012-2015", 2012, 2015), ("2016-2018", 2016, 2018),
           ("2019-2022", 2019, 2022), ("2023-2024", 2023, 2024))


def band_series(res, dist, r2, tile, years, bands=BANDS, nboot=200, r2_min=0.3):
    """Mean residual for each year, country, distance band and R2 filter (with bootstrap CI over tiles)"""
    rows = []
    for zone, sg in (("Syria", -1), ("Turkey", 1)):
        side = np.sign(dist) == sg
        for a, b in bands:
            inb = side & (np.abs(dist) >= a) & (np.abs(dist) < b)
            for flt, fm in (("all", np.ones_like(inb)), (f"R2>={r2_min}", np.isfinite(r2) & (r2 >= r2_min))):
                sel = inb & fm
                n = int(sel.sum())
                if n < 30:
                    continue
                for k, y in enumerate(years):
                    m, lo, hi = boot_mean(res[k][sel], tile[sel], nboot)
                    rows.append(dict(zone=zone, band=f"{a}-{b}km", filter=flt, year=int(y), mean_resid=m, ci_low=lo, ci_high=hi, n_pix=n))
    return rows


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    m = mask & np.isfinite(dist) & (np.abs(dist) < BANDS[-1][1])
    r2 = pre_r2(ny, P, years, m)
    res = residuals(ny, P, years, m)
    df = pd.DataFrame(band_series(res, dist, r2, tile, years))
    df.to_csv(os.path.join(OUT, "band_series.csv"), index=False, float_format="%.4g")
    pm = []
    for name, a, b in PERIODS:
        h = df[(df.year >= a) & (df.year <= b)].groupby(["zone", "filter", "band"]).agg(mean_resid=("mean_resid", "mean"), n_pix=("n_pix", "first")).reset_index()
        h["period"] = name
        pm.append(h)
    pm = pd.concat(pm)
    piv = pm.pivot_table(index=["zone", "filter", "band", "n_pix"], columns="period", values="mean_resid")[[p[0] for p in PERIODS]]
    piv.to_csv(os.path.join(OUT, "period_means.csv"), float_format="%.4f")
    print("Mean NDVI residual (relative to the 2001-2010 NDVI-rain relation) by distance band and period")
    print(piv.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, zone in zip(axs, ("Syria", "Turkey")):
        for bnd in sorted(df.band.unique(), key=lambda s: int(s.split("-")[0])):
            d = df[(df.zone == zone) & (df.band == bnd) & (df["filter"] == "all")]
            ax.plot(d.year, d.mean_resid, "-o", ms=2.5, label=bnd)
        ax.axhline(0, color="gray", lw=0.6)
        for x in (2011, 2014, 2017):
            ax.axvline(x, color="gray", ls=":", lw=0.7)
        ax.set_title(f"{zone}: mean residual NDVI by distance from the border", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "band_series.png"), dpi=140)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
