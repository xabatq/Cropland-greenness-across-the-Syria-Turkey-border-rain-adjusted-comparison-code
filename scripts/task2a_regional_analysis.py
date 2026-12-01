"""
Regional analysis: NDVI by land use (baseline mask) + CHIRPS precipitation + removal of the precipitation effect (RESTREND)

Inputs (next to the script):
    mod13c2_midEast_monthly.nc   (ndvi)
    chirps_midEast_monthly.nc    (precip)
    lc_fractions_005deg.nc       (frac_<group>_<year>)
Installing country borders:  pip install regionmask

For each (region x land use) combination, the following annual series are built:
    ndvi_max   maximum monthly NDVI in the calendar year
    ndvi_mean  annual mean NDVI
    ndvi_amp   seasonal amplitude (maximum - minimum)
    precip_wet total precipitation from October of the previous year to April of the same year (mm)
    ndvi_max_resid  residual of ndvi_max after regression on precip_wet
                    (if the trend of the residual remains significant, precipitation alone does not explain it)
Trend: Sen's slope (units per decade) and the Mann-Kendall test, for two periods: from START_YEAR and from 2003
(the second period controls for the effect of the severe 2000-2001 drought at the start of the series).

Baseline mask: a pixel whose fraction of the land use is >= the threshold in both 2000 and 2005.
The regional mean is computed with weights (baseline fraction x cos latitude).

Output in the folder regional_out:  regional_summary.csv, regional_series.csv, series_<landuse>.png
"""
import os
import sys
import warnings
import numpy as np

START_YEAR, END_YEAR = 2001, 2025
SECOND_START = 2003
MIN_MONTHS_YEAR = 9
GS_MONTHS = (3, 4, 5, 6, 7, 8, 9, 10)   # growing season for ndvi_max
MIN_GS_MONTHS = 3
MIN_COVER = 0.8         # minimum weighted share of valid pixels required to accept the regional value in a year
MIN_PIXELS = 5

# Region: (country ISO codes, bounding box lon_w, lat_s, lon_e, lat_n or None). Editable.
#   Countries are matched by two-letter ISO code, three-letter code or English name (regionmask differs between versions)
REGIONS = {
    "1_S_Turkey":      (["TR", "TUR", "Turkey", "Türkiye", "Turkiye"], (26, 35.5, 45, 38.8)),
    "2_Caucasus":      (["GE", "GEO", "Georgia", "AM", "ARM", "Armenia",
                         "AZ", "AZE", "Azerbaijan"], None),
    "3_Tigris_Euph":   (["SY", "SYR", "Syria", "IQ", "IRQ", "Iraq"], (38, 30, 49, 37.5)),
    "4_W_Iran_Zagros": (["IR", "IRN", "Iran"], (44, 29, 51.5, 39.5)),
}
# Land use: (group name in lc_fractions, baseline fraction threshold)
LANDUSES = {
    "irrigated": ("crop_irrigated", 0.30),
    "rainfed":   ("crop_rainfed", 0.30),
    "rangeland": ("rangeland", 0.50),
    "forest":    ("forest", 0.50),
}
OUT = "regional_out"

# Sensitivity run: python task2a_regional_analysis.py 0.15  -> cropland threshold 0.15 and folder regional_out_thr0.15
if len(sys.argv) > 1:
    _t = float(sys.argv[1])
    for _k in ("irrigated", "rainfed"):
        LANDUSES[_k] = (LANDUSES[_k][0], _t)
    OUT = f"regional_out_thr{_t}"


# ---------- computational functions (pure numpy) ----------
def yearly_ndvi_indices(ndvi, years_of_time, years, months_of_time):
    """ndvi: (T, ny, nx). Returns: dict index -> (len(years), ny, nx).
    ndvi_max is built only from the growing-season months GS_MONTHS and requires at least MIN_GS_MONTHS valid months
    (winter snow and cloud should not remove the year from the statistics). ndvi_mean and ndvi_amp still
    require at least MIN_MONTHS_YEAR valid months per year."""
    ny, nx = ndvi.shape[1:]
    out = {k: np.full((len(years), ny, nx), np.nan, "float32")
           for k in ("ndvi_max", "ndvi_mean", "ndvi_amp")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i, y in enumerate(years):
            sel = years_of_time == y
            blk = ndvi[sel]
            if blk.shape[0] == 0:
                continue
            gs = blk[np.isin(months_of_time[sel], GS_MONTHS)]
            ok_gs = np.isfinite(gs).sum(0) >= MIN_GS_MONTHS
            out["ndvi_max"][i] = np.where(ok_gs, np.nanmax(gs, 0), np.nan)
            ok = np.isfinite(blk).sum(0) >= MIN_MONTHS_YEAR
            mx, mn = np.nanmax(blk, 0), np.nanmin(blk, 0)
            out["ndvi_mean"][i] = np.where(ok, np.nanmean(blk, 0), np.nan)
            out["ndvi_amp"][i] = np.where(ok, mx - mn, np.nan)
    return out


def wet_season_precip(pr, tyear, tmonth, years):
    """Total from October (previous year) to April (year y); only if all 7 months are available."""
    ny, nx = pr.shape[1:]
    out = np.full((len(years), ny, nx), np.nan, "float32")
    for i, y in enumerate(years):
        sel = ((tyear == y - 1) & (tmonth >= 10)) | ((tyear == y) & (tmonth <= 4))
        if sel.sum() == 7:
            out[i] = pr[sel].sum(0)
    return out


def weighted_series(arr, w):
    """arr (N, ny, nx) with NaN, w (ny, nx) weights. Returns: weighted-mean series of length N."""
    fin = np.isfinite(arr)
    num = (np.where(fin, arr, 0.0) * w).sum((1, 2))
    den = (fin * w).sum((1, 2))
    cover = den / w.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        s = num / den
    return np.where(cover >= MIN_COVER, s, np.nan)


def trend(y, years, min_n=10):
    """(Sen's slope per decade, Mann-Kendall p-value, n)"""
    from scipy.stats import kendalltau, theilslopes
    y, years = np.asarray(y, float), np.asarray(years, float)
    m = np.isfinite(y)
    if m.sum() < min_n:
        return np.nan, np.nan, int(m.sum())
    slope = theilslopes(y[m], years[m])[0]
    p = kendalltau(years[m], y[m])[1]
    return slope * 10, p, int(m.sum())


def restrend(ndvi_s, precip_s):
    """Residual of ndvi after linear regression on precipitation (same length, NaN where incomplete)."""
    m = np.isfinite(ndvi_s) & np.isfinite(precip_s)
    res = np.full_like(ndvi_s, np.nan, dtype="float64")
    if m.sum() < 10:
        return res, np.nan
    b, a = np.polyfit(precip_s[m], ndvi_s[m], 1)
    res[m] = ndvi_s[m] - (a + b * precip_s[m])
    r = np.corrcoef(precip_s[m], ndvi_s[m])[0, 1]
    return res, r


# ---------- input/output ----------
def region_masks(lat, lon):
    import regionmask
    dr = regionmask.defined_regions
    nat = None
    for name in ("natural_earth_v5_1_2", "natural_earth_v5_0_0", "natural_earth_v4_1_0",
                 "natural_earth"):
        if hasattr(dr, name):
            nat = getattr(dr, name).countries_50
            break
    if nat is None:
        sys.exit("regionmask has no Natural Earth countries; update regionmask")
    lab = np.asarray(nat.mask(lon, lat))
    lon2, lat2 = np.meshgrid(lon, lat)
    masks = {}
    for rname, (codes, box) in REGIONS.items():
        pick = [(n, nm) for n, a, nm in zip(nat.numbers, nat.abbrevs, nat.names)
                if a in codes or nm in codes]
        if not pick:
            sys.exit(f"no country match for {codes}. Example names: {list(nat.names)[:8]}, "
                     f"abbrevs: {list(nat.abbrevs)[:8]}. Edit REGIONS.")
        print(rname, "countries matched:", [nm for _, nm in pick])
        m = np.isin(lab, [n for n, _ in pick])
        if box:
            m &= (lon2 >= box[0]) & (lon2 <= box[2]) & (lat2 >= box[1]) & (lat2 <= box[3])
        masks[rname] = m
        print(rname, "pixels:", int(m.sum()))
    return masks


def main():
    import xarray as xr
    import pandas as pd
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)

    nd = xr.open_dataset("mod13c2_midEast_monthly.nc")["ndvi"].load()
    pr = xr.open_dataset("chirps_midEast_monthly.nc")["precip"].load()
    lc = xr.open_dataset("lc_fractions_005deg.nc").load()
    lat, lon = nd.lat.values, nd.lon.values
    assert pr.shape[1:] == nd.shape[1:], f"grid mismatch {pr.shape} vs {nd.shape}"

    years = np.arange(START_YEAR, END_YEAR + 1)
    ti = nd.time.dt
    idx = yearly_ndvi_indices(nd.values, ti.year.values, years, ti.month.values)
    pi = pr.time.dt
    print("CHIRPS time range:", str(pr.time.values[0])[:7], "->", str(pr.time.values[-1])[:7])
    idx["precip_wet"] = wet_season_precip(pr.values, pi.year.values, pi.month.values, years)

    masks = region_masks(lat, lon)
    coslat = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))

    rows_sum, rows_ser = [], []
    store = {}
    for lu, (grp, thr) in LANDUSES.items():
        f0, f1 = lc[f"frac_{grp}_2000"].values, lc[f"frac_{grp}_2005"].values
        base = np.minimum(f0, f1)
        base = np.where(base >= thr, base, 0.0)
        for rname, rm in masks.items():
            w = base * coslat * rm
            npx = int((w > 0).sum())
            if npx < MIN_PIXELS:
                print(f"skip {rname}/{lu}: only {npx} pixels")
                continue
            ser = {k: weighted_series(v, w) for k, v in idx.items()}
            res, r = restrend(ser["ndvi_max"], ser["precip_wet"])
            ser["ndvi_max_resid"] = res
            store[(lu, rname)] = ser
            for i, y in enumerate(years):
                rows_ser.append(dict(landuse=lu, region=rname, year=y, n_pixels=npx,
                                     **{k: v[i] for k, v in ser.items()}))
            for var, s in ser.items():
                for start in (START_YEAR, SECOND_START):
                    sel = years >= start
                    sl, p, n = trend(s[sel], years[sel])
                    rows_sum.append(dict(landuse=lu, region=rname, n_pixels=npx, variable=var,
                                         period=f"{start}-{END_YEAR}", n_years=n,
                                         sen_per_decade=sl, p_MK=p,
                                         r_ndvimax_precip=r if var == "ndvi_max_resid" else np.nan))
    summ = pd.DataFrame(rows_sum)
    summ.to_csv(os.path.join(OUT, "regional_summary.csv"), index=False)
    pd.DataFrame(rows_ser).to_csv(os.path.join(OUT, "regional_series.csv"), index=False)
    show = summ[(summ.period == f"{START_YEAR}-{END_YEAR}") &
                (summ.variable.isin(["ndvi_max", "precip_wet", "ndvi_max_resid"]))]
    print(show.round(4).to_string(index=False))

    # Figure: for each land use, 4 region rows x 3 columns
    cols = [("ndvi_max", "max NDVI"), ("precip_wet", "Oct-Apr precip (mm)"),
            ("ndvi_max_resid", "NDVI residual after precip")]
    for lu in LANDUSES:
        regs = [r for r in REGIONS if (lu, r) in store]
        if not regs:
            continue
        fig, axes = plt.subplots(len(regs), 3, figsize=(15, 3 * len(regs)), squeeze=False)
        for i, rname in enumerate(regs):
            for j, (var, lab) in enumerate(cols):
                ax, s = axes[i, j], store[(lu, rname)][var]
                ax.plot(years, s, "o-", ms=3)
                for yy in (2003, 2011, 2014, 2020):
                    ax.axvline(yy, color="k", alpha=.12)
                m = np.isfinite(s)
                if m.sum() >= 10:
                    sl, p, _ = trend(s, years)
                    a = np.median(s[m] - (sl / 10) * years[m])
                    ax.plot(years, a + (sl / 10) * years, "r--")
                    ax.set_title(f"{rname} | {lab}\nSen {sl:+.3g}/dec, p={p:.3f}", fontsize=8)
                else:
                    ax.set_title(f"{rname} | {lab} (insufficient data)", fontsize=8)
        fig.suptitle(f"{lu}: baseline-mask regional series", y=1.0)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"series_{lu}.png"), dpi=140)
        plt.close(fig)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
