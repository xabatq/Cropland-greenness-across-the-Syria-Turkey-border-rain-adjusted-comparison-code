"""
Evaluation of CHIRPS, IMERG and ERA5-Land against GHCN-Daily stations (October-April wet-season precipitation, 2001-2025)

Input: ghcn_out/wet_season_totals.csv (from task4 fetch) and the three monthly precipitation files.
Each station is matched to the nearest pixel of each product. For each station, only the years in which it has
observations are used, and the "percent of the station's own normal" (over those same years) is computed for the
station and for the products.
Groups: TU_SE (Turkey 36-38.5N, 35.5-42E), TU_other, IR_W (western Iran, lon<51.5, lat 29-39.5),
IR_other, CAUCASUS (AM+AJ+GG).
For each group: bias (%), correlation of the annual group-mean series, Sen slope (% per decade) of the observations
versus each product, and the mean percent of normal for 2018-2025 (to show the ERA5-Land drift in 2023-2024).
Only groups/years with >=3 stations are reported. Syrian and Iraqi stations do not have sufficient coverage and are excluded.

Usage:  python task5_station_eval.py
Output (station_eval_out): group_metrics.csv, group_series.csv, group_series.png, station_bias.csv
"""
import os
import numpy as np
from task3d_nsyria import wet_totals, sen_mk, first_existing, PRECIP

OUT = "station_eval_out"
YEARS = np.arange(2001, 2026)
MIN_YEARS = 15
MIN_STATIONS = 3


def group_of(r):
    c, lat, lon = r["country"], r["lat"], r["lon"]
    if c == "TU":
        return "TU_SE" if (36.0 <= lat <= 38.5 and 35.5 <= lon <= 42.0) else "TU_other"
    if c == "IR":
        return "IR_W" if (lon < 51.5 and 29.0 <= lat <= 39.5) else "IR_other"
    if c in ("AM", "AJ", "GG"):
        return "CAUCASUS"
    return None


def main():
    import xarray as xr
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    w = pd.read_csv(os.path.join("ghcn_out", "wet_season_totals.csv"))
    obs_df = w.pivot_table(index="wet_year", columns="id", values="precip_mm").reindex(YEARS)
    meta = w.drop_duplicates("id").set_index("id").loc[obs_df.columns]
    keep = obs_df.notna().sum() >= MIN_YEARS
    obs_df, meta = obs_df.loc[:, keep], meta.loc[keep]
    meta = meta.assign(group=[group_of(r) for _, r in meta.iterrows()])
    meta = meta[meta.group.notna()]
    obs_df = obs_df[meta.index]
    obs = obs_df.values
    print("stations used:", meta.group.value_counts().to_dict())

    prod = {}
    for src, names in PRECIP.items():
        f = first_existing(names)
        p = xr.open_dataset(f)["precip"].load()
        pts = p.sel(lat=xr.DataArray(meta.lat.values, dims="st"), lon=xr.DataArray(meta.lon.values, dims="st"),
                    method="nearest")
        prod[src] = wet_totals(pts, YEARS)  # (years, stations)

    def pct_normal(a, mask):
        a = np.where(mask, a, np.nan)
        return 100 * a / np.nanmean(a, axis=0, keepdims=True)

    mask = np.isfinite(obs)
    pct = {"station": pct_normal(obs, mask)}
    for s, a in prod.items():
        pct[s] = pct_normal(a, mask & np.isfinite(a))
    # bias of each station
    rows_st = []
    for k, sid in enumerate(meta.index):
        m = mask[:, k]
        d = dict(id=sid, name=meta.name.iloc[k], group=meta.group.iloc[k], n_years=int(m.sum()),
                 obs_mean_mm=np.nanmean(obs[m, k]))
        for s, a in prod.items():
            ok = m & np.isfinite(a[:, k])
            d[f"bias_pct_{s}"] = 100 * (np.mean(a[ok, k]) / np.mean(obs[ok, k]) - 1) if ok.sum() >= 8 else np.nan
        rows_st.append(d)
    pd.DataFrame(rows_st).to_csv(os.path.join(OUT, "station_bias.csv"), index=False, float_format="%.4g")

    series, rows = {"year": YEARS}, []
    groups = sorted(meta.group.unique())
    for g in groups:
        idx = np.where(meta.group.values == g)[0]
        n = np.isfinite(pct["station"][:, idx]).sum(1)
        okyr = n >= MIN_STATIONS
        if okyr.sum() < 10:
            print(g, ": too few years with >=%d stations; skipped" % MIN_STATIONS)
            continue
        gm = {k: np.where(okyr, np.nanmean(v[:, idx], axis=1), np.nan) for k, v in pct.items()}
        series[f"{g}_n"] = n
        for k, v in gm.items():
            series[f"{g}_{k}"] = v
        sl_o, p_o, _ = sen_mk(gm["station"], YEARS)
        for s in prod:
            ok = np.isfinite(gm["station"]) & np.isfinite(gm[s])
            r = np.corrcoef(gm["station"][ok], gm[s][ok])[0, 1] if ok.sum() >= 8 else np.nan
            sl, p, _ = sen_mk(gm[s], YEARS)
            bias = np.nanmedian([d[f"bias_pct_{s}"] for d, i in zip(rows_st, range(len(rows_st))) if d["group"] == g])
            late = (YEARS >= 2018)
            rows.append(dict(group=g, product=s, n_stations=len(idx), median_station_bias_pct=bias, r_group_series=r,
                             obs_trend_pct_dec=sl_o * 10, obs_trend_p=p_o, prod_trend_pct_dec=sl * 10, prod_trend_p=p,
                             obs_mean_2018_2025=np.nanmean(gm["station"][late]), prod_mean_2018_2025=np.nanmean(gm[s][late]),
                             obs_mean_2023_2024=np.nanmean(gm["station"][(YEARS >= 2023) & (YEARS <= 2024)]),
                             prod_mean_2023_2024=np.nanmean(gm[s][(YEARS >= 2023) & (YEARS <= 2024)])))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "group_metrics.csv"), index=False, float_format="%.4g")
    pd.DataFrame(series).to_csv(os.path.join(OUT, "group_series.csv"), index=False, float_format="%.4g")
    print(df.round(2).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gs = [g for g in groups if f"{g}_station" in series]
    fig, axs = plt.subplots(len(gs), 1, figsize=(10, 2.6 * len(gs)), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, g in zip(axs, gs):
        ax.plot(YEARS, series[f"{g}_station"], "k-o", ms=4, lw=2, label=f"stations (n~{int(np.nanmedian(series[g + '_n']))})")
        for s, c in (("CHIRPS", "tab:blue"), ("IMERG", "tab:green"), ("ERA5Land", "tab:orange")):
            ax.plot(YEARS, series[f"{g}_{s}"], "-", color=c, label=s)
        ax.set_title(g + " : wet-season precip, % of station normal", fontsize=9)
        ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "group_series.png"), dpi=130)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
