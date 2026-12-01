"""
Paper figures (300-dpi PNG and vector PDF) with a uniform style and colour-blind-friendly colours (Okabe-Ito):
Syria = orange-red, Turkey = blue in all figures.

Run (in the NDVI working directory, next to the other scripts and earlier outputs):
    python make_figures.py cache            # once: saves the required arrays in figures/fig_cache.npz
    python make_figures.py all              # all figures (each figure is independent; an error in one does not stop the others)
    python make_figures.py hero trends      # only the named figures

Map-based figures (require the cache):
    hero              main map: rainfall-adjusted NDVI step + border + irrigated cropland + cities (night-time light) + 6 regions with moving-average NDVI
    mean_ndvi_precip  mean NDVI and wet-season precipitation (with isohyets over NDVI)
    trends            NDVI trend, change in mean after 2011, adjusted step, precipitation trend
    landcover         land cover (CCI) in the two years with the largest difference + cropland change
    crop_types        irrigated, rainfed and mosaic land (baseline 2000/2005) with 50 and 100 km distance lines from the border
    transect          cross-section perpendicular to the border
    abandon_map       abandonment and return (requires computation, a few minutes)
CSV-based figures (no cache): checks (requires jump_checks.csv from task8), event, bands, robustness, abandon, timeline, lights, rain, hypothesis
Night-time light map: lights_maps (requires viirs_ntl_annual.nc)

CSV files are found automatically in the earlier output folders (search up to depth 3).
Output: figures/<name>.png and figures/<name>.pdf  (the PDF is used in the paper)
"""
import os
import re
import sys
import traceback
import numpy as np

OUTDIR = "figures"
CACHE = os.path.join(OUTDIR, "fig_cache.npz")
REGION = (35.0, 34.5, 44.5, 38.8)        # lon_w, lat_s, lon_e, lat_n (pixels.npz grid)
OI = dict(vermillion="#D55E00", blue="#0072B2", green="#009E73", orange="#E69F00",
          sky="#56B4E9", purple="#CC79A7", yellow="#F0E442", grey="#7F7F7F")
SYR, TUR = OI["vermillion"], OI["green"]
from matplotlib.colors import LinearSegmentedColormap as _LSC
CM_GREEN = _LSC.from_list("red_white_green", ["#b2182b", "#ef8a62", "#f7f7f7", "#7fbf7b", "#1a7f37"])   # decrease red, increase green
CM_BLUE = _LSC.from_list("brown_white_blue", ["#8c510a", "#d8b365", "#f7f7f7", "#67a9cf", "#2166ac"])   # precipitation: decrease brown, increase blue
C_IRR, C_RAIN, C_MIX = "#1f5fbf", "#4cae4f", "#e6ab02"
PRE, POST = (2001, 2010), (2012, 2025)
CROP_MIN = 0.30

NTL_CITIES = ["Aleppo", "Idlib", "Raqqa", "Deir ez-Zor", "Hasakah", "Kobani", "Qamishli", "Gaziantep", "Sanliurfa"]
CITIES = {  # (lon, lat)
    "Aleppo": (37.16, 36.20), "Idlib": (36.63, 35.93), "Raqqa": (39.01, 35.95), "Deir ez-Zor": (40.14, 35.34),
    "Hasakah": (40.75, 36.50), "Qamishli": (41.22, 37.05), "Kobani": (38.35, 36.89),
    "Gaziantep": (37.38, 37.06), "Sanliurfa": (38.79, 37.16), "Mardin": (40.74, 37.31),
}
# small regions for the moving average: name: (label, country (-1 Syria, +1 Turkey), (lon_w, lat_s, lon_e, lat_n))
AREAS = {
    "A": ("Aleppo plains", -1, (36.8, 36.0, 37.8, 36.7)),
    "B": ("Raqqa / Euphrates", -1, (38.6, 35.7, 39.6, 36.3)),
    "C": ("Khabur / Hasakah", -1, (40.2, 36.2, 41.0, 36.8)),
    "D": ("Qamishli Jazira", -1, (41.0, 36.6, 42.3, 37.1)),
    "E": ("Harran / Sanliurfa", +1, (38.6, 36.7, 39.6, 37.5)),
    "F": ("Mardin / Nusaybin", +1, (40.3, 37.15, 42.2, 37.7)),
}
COUNTRY_LABELS = {"TURKEY": (38.6, 38.45), "SYRIA": (38.3, 35.15), "IRAQ": (43.7, 34.85)}
AREA_COL = {"A": OI["vermillion"], "B": OI["orange"], "C": OI["purple"], "D": "#8B1A1A",
            "E": "#006d3b", "F": "#6cc08b"}
GROUPS = ["crop_irrigated", "crop_rainfed", "crop_mosaic", "forest", "rangeland", "sparse_bare", "urban", "water_snow"]
GROUP_COL = [C_IRR, C_RAIN, C_MIX, "#14532d", "#c9a86a", "#efe9dd", "#d73027", "#9ecae1"]
GROUP_LAB = ["Cropland, irrigated", "Cropland, rainfed", "Cropland, mosaic", "Forest", "Rangeland",
             "Sparse / bare", "Urban", "Water / snow"]


# ---------- general utilities ----------
def style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "font.family": "DejaVu Sans"})


def save(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(os.path.join(OUTDIR, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUTDIR, name + ".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("wrote", os.path.join(OUTDIR, name + ".png/.pdf"))


def find(name):
    """Finds the path of a file in the current folder or subfolders (up to depth 3); among several matches, the newest"""
    hits = []
    for root, dirs, files in os.walk("."):
        if root.count(os.sep) > 3:
            dirs[:] = []
            continue
        if name in files:
            hits.append(os.path.join(root, name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {os.getcwd()}")
    return max(hits, key=os.path.getmtime)


def read(name, **kw):
    import pandas as pd
    return pd.read_csv(find(name), **kw)


def tag(ax, s, top=False):
    """Panel label outside the axes (top-left) so that it does not overlap the legend and data"""
    if top:
        ax.text(0.0, 1.02, s, transform=ax.transAxes, va="bottom", ha="left", fontsize=9, fontweight="bold")
    else:
        ax.text(-0.015, 1.03, s, transform=ax.transAxes, va="bottom", ha="right", fontsize=9, fontweight="bold", clip_on=False)


def moving_avg(y, k=3):
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    h = k // 2
    for i in range(h, len(y) - h):
        w = y[i - h:i + h + 1]
        if np.isfinite(w).sum() >= k - 1:
            out[i] = np.nanmean(w)
    return out


# ---------- map data ----------
def build_cache():
    import xarray as xr
    from task3i_abandonment import load_inputs
    os.makedirs(OUTDIR, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    z = np.load(os.path.join("syria_pixels_out", "pixels.npz"))
    lc = xr.open_dataset("lc_fractions_005deg.nc")
    la, lo = xr.DataArray(lat, dims="lat"), xr.DataArray(lon, dims="lon")
    arrs = {}
    for v in lc.data_vars:
        m = re.match(r"frac_(.+)_(\d{4})$", v)
        if m:
            arrs[f"lc__{m.group(1)}__{m.group(2)}"] = lc[v].sel(lat=la, lon=lo, method="nearest").values.astype("float32")
    np.savez_compressed(CACHE, lat=lat, lon=lon, years=years, ny=ny, P=P, dist=dist, tile=tile,
                        step=z["CI_sc"], **arrs)
    print("wrote", CACHE, "| land-cover arrays:", len(arrs))


def load_cache():
    z = np.load(CACHE)
    D = {k: z[k] for k in ("lat", "lon", "years", "ny", "P", "dist", "tile", "step")}
    D["lc"], ys = {}, set()
    for k in z.files:
        if k.startswith("lc__"):
            _, g, y = k.split("__")
            D["lc"][(g, int(y))] = z[k]
            ys.add(int(y))
    D["lcyears"] = sorted(ys)
    base = lambda g: np.minimum(D["lc"][(g, 2000)], D["lc"][(g, 2005)])
    D["irr"] = base("crop_irrigated")
    D["rain"] = base("crop_rainfed") + base("crop_mosaic")
    D["crop"] = D["irr"] + D["rain"]
    D["cropmask"] = (D["crop"] >= CROP_MIN) & np.isfinite(D["dist"])
    return D


def sen_trend(Y, x, min_n=15):
    """Sen slope (Y units per x unit) and Mann-Kendall p-value (normal approximation) for all pixels"""
    from math import erfc, sqrt
    T = len(x)
    i, j = np.triu_indices(T, 1)
    d = (Y[j] - Y[i]).astype("float32")
    dx = (np.asarray(x)[j] - np.asarray(x)[i]).astype("float32")
    with np.errstate(all="ignore"):
        sl = np.nanmedian(d / dx[:, None, None], axis=0)
        S = np.nansum(np.sign(d), axis=0)
        n = np.isfinite(Y).sum(0).astype(float)
        var = n * (n - 1) * (2 * n + 5) / 18.0
        zz = np.where(S > 0, S - 1, np.where(S < 0, S + 1, 0)) / np.sqrt(var)
    p = np.vectorize(lambda a: erfc(abs(a) / sqrt(2)))(np.nan_to_num(zz))
    ok = n >= min_n
    return np.where(ok, sl, np.nan), np.where(ok, p, np.nan)


def mapax(ax, D, left=True, bottom=True, borders=True, border_color="k", border_lw=0.9, label_color="0.15", names=True, names_fs=7.5):
    import matplotlib.pyplot as plt
    w, s, e, n = REGION
    try:
        from mpl_toolkits.basemap import Basemap
        m = Basemap(projection="cyl", llcrnrlon=w, urcrnrlon=e, llcrnrlat=s, urcrnrlat=n, resolution="i", ax=ax)
        m.drawcoastlines(linewidth=0.4, color="0.2")
        m.drawcountries(linewidth=border_lw, color=border_color)
        m.drawparallels(np.arange(35, 39, 1), labels=[left, 0, 0, 0], fontsize=6.5, linewidth=0.15, color="0.5")
        m.drawmeridians(np.arange(36, 45, 2), labels=[0, 0, 0, bottom], fontsize=6.5, linewidth=0.15, color="0.5")
    except Exception:
        ax.set_xlim(w, e)
        ax.set_ylim(s, n)
        ax.set_aspect(1 / np.cos(np.deg2rad(36.7)))
        ax.tick_params(labelleft=left, labelbottom=bottom)
        if borders and np.isfinite(D["dist"]).any():
            sg = np.where(np.isfinite(D["dist"]), np.sign(D["dist"]), np.nan)
            ax.contour(D["lon"], D["lat"], np.ma.masked_invalid(sg), levels=[0.0], colors=border_color, linewidths=border_lw)
    if names:
        dark = label_color == "w"
        for nm, (x, y) in COUNTRY_LABELS.items():
            ax.text(x, y, nm, fontsize=names_fs, style="italic", fontweight="bold", color=label_color, ha="center", va="center", zorder=9,
                    bbox=None if dark else dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.55))
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


def field(ax, D, A, **kw):
    return ax.pcolormesh(D["lon"], D["lat"], np.ma.masked_invalid(A), shading="auto", rasterized=True, **kw)


def grey_background(ax, D):
    ax.pcolormesh(D["lon"], D["lat"], np.ma.masked_where(~np.isfinite(D["dist"]), np.zeros_like(D["dist"])),
                  cmap="Greys", vmin=-3, vmax=1, shading="auto", rasterized=True)


def add_cities(ax, names=None, ratio=None, fs=6, dark=False, ms=3.6, marker=True):
    for c, (x, y) in CITIES.items():
        if names is not None and c not in names:
            continue
        low = ratio is not None and c in ratio and ratio[c] < 0.5
        if marker:
            ax.plot(x, y, marker="v" if low else "o", ms=ms, mfc="k" if low else "white", mec="w" if dark else "k", mew=0.5, zorder=6)
        dx, dy = (0.05, 0.05) if marker else (0.07, 0.05)
        ax.text(x + dx, y + dy, c, ha="left", va="bottom", fontsize=fs, zorder=6, color="w" if dark else "k",
                bbox=None if dark else dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.65))


def city_light_ratio():
    """Ratio of city light in 2016 to 2012 from cities.csv (if available)"""
    try:
        df = read("cities.csv", index_col=0)
        a, b = "2012", "2016"
        out = {}
        for c in df.index:
            key = str(c).split("+")[0]
            out[key] = float(df.loc[c, b]) / float(df.loc[c, a])
        return out
    except Exception:
        return None


def area_mask(D, side, box):
    LON, LAT = np.meshgrid(D["lon"], D["lat"])
    w, s, e, n = box
    return D["cropmask"] & (np.sign(D["dist"]) == side) & (LON >= w) & (LON <= e) & (LAT >= s) & (LAT <= n)


# ---------- map figures ----------
def fig_hero(D):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(7.2, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[2.3, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    grey_background(ax, D)
    step = np.where(D["cropmask"], D["step"], np.nan)
    im = field(ax, D, step, cmap=CM_GREEN, vmin=-0.15, vmax=0.15)
    mapax(ax, D)
    ax.contour(D["lon"], D["lat"], np.ma.masked_invalid(np.where(np.isfinite(D["dist"]), D["irr"], np.nan)),
               levels=[0.3], colors=["#000000"], linewidths=0.5, linestyles=":")
    add_cities(ax)
    for k, (lab, side, (w, s, e, n)) in AREAS.items():
        ax.add_patch(Rectangle((w, s), e - w, n - s, fill=False, ec=AREA_COL[k], lw=1.4, ls="-" if side < 0 else "--", zorder=7))
        ax.text(w + 0.03, n - 0.04, k, color=AREA_COL[k], fontsize=9, fontweight="bold", va="top", zorder=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.8))
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01, aspect=22)
    cb.set_label("Rain-adjusted NDVI step after 2011 (post - pre)")
    h = [Line2D([], [], color="k", ls=":", lw=0.6, label="Irrigated cropland (CCI >= 30 %)"),
         Line2D([], [], color="k", marker="o", mfc="white", ls="", ms=4, label="City")]
    ax.legend(handles=h, loc="lower left", fontsize=6.5, frameon=True, framealpha=0.85, edgecolor="none")
    tag(ax, "(a)")
    years = D["years"]
    for n, k in enumerate(AREAS):
        lab, side, box = AREAS[k]
        a = fig.add_subplot(gs[1 + n // 3, n % 3])
        m = area_mask(D, side, box)
        if m.sum() < 5:
            a.text(0.5, 0.5, "no cropland pixels", transform=a.transAxes, ha="center")
            continue
        y = np.nanmean(D["ny"][:, m], axis=1)
        a.plot(years, y, "-", color=AREA_COL[k], lw=0.7, alpha=0.5)
        a.plot(years, moving_avg(y, 3), "-", color=AREA_COL[k], lw=1.8)
        a.axvline(2011, color="0.4", ls=":", lw=0.7)
        a.set_title(f"{k}  {lab} ({'Syria' if side < 0 else 'Turkey'}, n={int(m.sum())})", fontsize=7.2, color=AREA_COL[k], loc="left")
        if n % 3 == 0:
            a.set_ylabel("NDVI max")
        if n // 3 == 1:
            a.set_xlabel("Year")
        a.set_xlim(2001, 2025)
    fig.legend(handles=[Line2D([], [], color="0.3", lw=0.7, alpha=0.6, label="annual"),
                        Line2D([], [], color="0.3", lw=1.8, label="3-yr moving average")],
               loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    save(fig, "fig_hero_map")


def fig_mean_ndvi_precip(D):
    import matplotlib.pyplot as plt
    yrs = D["years"]
    nd = np.nanmean(D["ny"], axis=0)
    pr = np.nanmean(D["P"], axis=0)
    fig, axs = plt.subplots(2, 1, figsize=(6.2, 6.0), constrained_layout=True)
    grey = np.where(np.isfinite(D["dist"]), np.nan, 1)
    im = field(axs[0], D, nd, cmap="YlGn", vmin=0.05, vmax=0.75)
    mapax(axs[0], D, bottom=False)
    cs = axs[0].contour(D["lon"], D["lat"], np.ma.masked_invalid(pr), levels=[200, 300, 400, 500, 600], colors="k", linewidths=0.6)
    axs[0].clabel(cs, fmt="%d mm", fontsize=6)
    fig.colorbar(im, ax=axs[0], shrink=0.85, pad=0.01).set_label(f"Mean annual-max NDVI, {yrs[0]}-{yrs[-1]}")
    add_cities(axs[0], fs=5.5)
    tag(axs[0], "(a)")
    im = field(axs[1], D, pr, cmap="Blues", vmin=50, vmax=800)
    mapax(axs[1], D)
    axs[1].contour(D["lon"], D["lat"], np.ma.masked_invalid(np.where(D["cropmask"], 1.0, np.nan)), levels=[0.5], colors=[OI["vermillion"]], linewidths=0.6)
    fig.colorbar(im, ax=axs[1], shrink=0.85, pad=0.01).set_label("Mean wet-season (Oct-Apr) precipitation, mm\n(mean of CHIRPS v3 and IMERG)")
    tag(axs[1], "(b)")
    save(fig, "fig_mean_ndvi_precip")


def fig_trends(D):
    import matplotlib.pyplot as plt
    yrs = D["years"]
    ny, P = D["ny"], D["P"]
    sl, p = sen_trend(ny, yrs)
    sl, p = sl * 10, p
    bare = np.nanmean(ny, axis=0) < 0.10
    sl = np.where(bare, np.nan, sl)
    pre = np.nanmean(ny[(yrs >= PRE[0]) & (yrs <= PRE[1])], axis=0)
    post = np.nanmean(ny[(yrs >= POST[0]) & (yrs <= POST[1])], axis=0)
    dl = np.where(bare, np.nan, post - pre)
    psl, pp = sen_trend(P, yrs)
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.0), constrained_layout=True)
    LON, LAT = np.meshgrid(D["lon"], D["lat"])
    panels = [
        (sl, CM_GREEN, -0.06, 0.06, "NDVI trend, 2001-2025 (per decade)", "(a)", p),
        (dl, CM_GREEN, -0.15, 0.15, "Mean NDVI: 2012-2025 minus 2001-2010", "(b)", None),
        (np.where(D["cropmask"], D["step"], np.nan), CM_GREEN, -0.15, 0.15, "Rain-adjusted NDVI step after 2011\n(cropland pixels)", "(c)", None),
        (psl * 10, CM_BLUE, -100, 100, "Wet-season precipitation trend, 2001-2025\n(mm per decade)", "(d)", pp),
    ]
    for ax, (A, cm, vmin, vmax, lab, t, pv) in zip(axs.ravel(), panels):
        im = field(ax, D, A, cmap=cm, vmin=vmin, vmax=vmax)
        mapax(ax, D, left=(ax in (axs[0, 0], axs[1, 0])), bottom=True)
        if pv is not None:
            sig = np.isfinite(A) & (pv < 0.05)
            ax.scatter(LON[sig][::2], LAT[sig][::2], s=0.25, c="k", marker=".", linewidths=0, rasterized=True, zorder=5)
        cb = fig.colorbar(im, ax=ax, location="bottom", shrink=0.62, pad=0.02, aspect=32, fraction=0.05)
        cb.set_label(lab.replace("\n", " "), fontsize=6.3)
        cb.ax.tick_params(labelsize=5.8, length=2)
        tag(ax, t)
    fig.text(0.5, -0.015, "Dots in (a) and (d): Mann-Kendall p < 0.05 (every second significant pixel shown).", ha="center", fontsize=6.5)
    save(fig, "fig_trend_maps")


def best_pair(D, groups=GROUPS):
    ys = D["lcyears"]
    best = None
    for i, a in enumerate(ys):
        for b in ys[i + 1:]:
            d = float(np.mean([np.nanmean(np.abs(D["lc"][(g, b)] - D["lc"][(g, a)])) for g in groups]))
            if best is None or d > best[0]:
                best = (d, a, b)
    return best


def dominant(D, year):
    stack = np.stack([D["lc"][(g, year)] for g in GROUPS])
    return np.argmax(stack, axis=0).astype(float)


def fig_landcover(D):
    """Land-cover map: separately for each version of the CCI/C3S product (v2.0.7cds up to 2015 and v2.1.1 from 2016):
    the first and last year of the same version and the cropland change; so that the effect of a version change is not confused with real change."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    ys = [int(y) for y in D["lcyears"]]
    periods = [("v2.0.7cds", [y for y in ys if y <= 2015]), ("v2.1.1", [y for y in ys if y >= 2016])]
    periods = [(v, p) for v, p in periods if len(p) >= 2]
    cmap = ListedColormap(GROUP_COL)
    tc = lambda y: sum(D["lc"][(g, y)] for g in ("crop_irrigated", "crop_rainfed", "crop_mosaic"))
    fig, axs = plt.subplots(len(periods), 3, figsize=(7.6, 1.32 * len(periods) + 0.45), constrained_layout=True, squeeze=False)
    try:
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.02)
    except AttributeError:
        fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.02)
    k = 0
    for r, (ver, p) in enumerate(periods):
        a, b = p[0], p[-1]
        print(f"land-cover {ver}: {a} vs {b}")
        for c, y in enumerate((a, b)):
            ax = axs[r, c]
            field(ax, D, dominant(D, y), cmap=cmap, vmin=-0.5, vmax=7.5)
            mapax(ax, D, left=(c == 0), bottom=(r == len(periods) - 1), names_fs=6)
            ax.set_title(f"{y} ({ver})", fontsize=7.5, loc="left")
            tag(ax, f"({'abcdef'[k]})"); k += 1
        ax = axs[r, 2]
        im = field(ax, D, tc(b) - tc(a), cmap=CM_GREEN, vmin=-0.5, vmax=0.5)
        mapax(ax, D, left=False, bottom=(r == len(periods) - 1), names_fs=6)
        ax.set_title(f"Cropland fraction change, {a} to {b}", fontsize=7.5, loc="left")
        tag(ax, f"({'abcdef'[k]})"); k += 1
        cax = ax.inset_axes([0.56, 0.86, 0.40, 0.045])      # small horizontal colour bar inside the map
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
        cb.set_ticks([-0.5, 0, 0.5])
    # the legend is attached to the figure (not the axes) and sits below it; a wide legend attached to the axes caused constrained_layout to collapse
    fig.legend(handles=[Patch(fc=c, ec="0.5", lw=0.3, label=l) for c, l in zip(GROUP_COL, GROUP_LAB)],
               loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=6.5, columnspacing=1.2, handlelength=1.2, frameon=False)
    save(fig, "fig_landcover_two_dates")


def fig_crop_types(D):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    irr, rain = D["irr"], D["rain"]
    cat = np.zeros_like(irr)
    cat[(irr + rain) >= CROP_MIN] = 3                       # mixed cropland
    cat[(rain >= CROP_MIN) & (irr < 0.10)] = 2              # rainfed
    cat[irr >= CROP_MIN] = 1                                # irrigated
    cat = np.where(np.isfinite(D["dist"]), cat, np.nan)
    cols = ["#f0ede4", C_IRR, C_RAIN, C_MIX]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    field(ax, D, cat, cmap=ListedColormap(cols), vmin=-0.5, vmax=3.5)
    mapax(ax, D)
    d = np.ma.masked_invalid(D["dist"])
    ax.contour(D["lon"], D["lat"], d, levels=[-100, -50, 50, 100], colors="k", linewidths=0.5, linestyles=["dotted", "dashed", "dashed", "dotted"])
    add_cities(ax, fs=5.8)
    n = {k: int(np.sum(cat == v)) for k, v in (("irrigated", 1), ("rainfed", 2), ("mixed", 3))}
    ax.legend(handles=[Patch(fc=cols[1], ec="0.4", lw=0.3, label=f"Irrigated cropland (n={n['irrigated']})"),
                       Patch(fc=cols[2], ec="0.4", lw=0.3, label=f"Rainfed cropland (n={n['rainfed']})"),
                       Patch(fc=cols[3], ec="0.4", lw=0.3, label=f"Mixed (cropland mosaic) (n={n['mixed']})"),
                       Patch(fc=cols[0], ec="0.4", lw=0.3, label="Other (rangeland, bare, ...)")],
              loc="lower left", fontsize=6.3, frameon=True, framealpha=0.9, edgecolor="none")
    ax.text(0.99, 0.02, "Dashed: +-50 km, dotted: +-100 km from the border", transform=ax.transAxes, ha="right", fontsize=6.3,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    save(fig, "fig_crop_types")


def fig_transect(D):
    import matplotlib.pyplot as plt
    yrs = D["years"]
    m = D["cropmask"] & (np.abs(D["dist"]) <= 100)
    pre = np.nanmean(D["ny"][(yrs >= PRE[0]) & (yrs <= PRE[1])], axis=0)
    post = np.nanmean(D["ny"][(yrs >= POST[0]) & (yrs <= POST[1])], axis=0)
    edges = np.arange(-100, 101, 10)
    mid = (edges[:-1] + edges[1:]) / 2

    def binned(v):
        mu, se = np.full(len(mid), np.nan), np.full(len(mid), np.nan)
        for k in range(len(mid)):
            s = m & (D["dist"] >= edges[k]) & (D["dist"] < edges[k + 1]) & np.isfinite(v)
            if s.sum() >= 5:
                mu[k], se[k] = v[s].mean(), v[s].std(ddof=1) / np.sqrt(s.sum())
        return mu, 1.96 * se

    try:
        bj = read("border_jump.csv")
        bj = bj[bj.cls == "cropland"].set_index("quantity")
        j_step, j_pre, j_post = (bj.loc[q] for q in ("step (rain-adj), P=CI", "NDVI max level 2001-2010", "NDVI max level 2012-2025"))
    except Exception:
        bj = None
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for ax in axs:
        ax.axvspan(-100, 0, color=SYR, alpha=0.06, lw=0)
        ax.axvspan(0, 100, color=TUR, alpha=0.06, lw=0)
        ax.axvline(0, color="k", lw=0.8)
    for v, lab, col in ((pre, "2001-2010", OI["grey"]), (post, "2012-2025", "k")):
        mu, ci = binned(v)
        axs[0].errorbar(mid, mu, yerr=ci, fmt="-o", ms=3, lw=1.1, capsize=1.5, color=col, label=lab)
    axs[0].set_ylabel("Mean annual-max NDVI (cropland pixels)")
    axs[0].legend(loc="upper left")
    mu, ci = binned(D["step"])
    axs[1].errorbar(mid, mu, yerr=ci, fmt="-o", ms=3, lw=1.1, capsize=1.5, color="k")
    axs[1].axhline(0, color="0.5", lw=0.5, ls=":")
    axs[1].set_ylabel("Rain-adjusted NDVI step after 2011")
    for ax in axs:
        ax.set_xlabel("Signed distance to border, km")
        ax.text(-98, ax.get_ylim()[0], "Syria", color=SYR, va="bottom", fontsize=8, fontweight="bold")
        ax.text(98, ax.get_ylim()[0], "Turkey", color=TUR, va="bottom", ha="right", fontsize=8, fontweight="bold")
    if bj is not None:
        axs[0].set_title("Border jump: pre %+.3f [%.3f, %.3f]; post %+.3f [%.3f, %.3f]" % (
            j_pre.jump_T_minus_S, j_pre.ci_low, j_pre.ci_high, j_post.jump_T_minus_S, j_post.ci_low, j_post.ci_high), fontsize=6.8)
        axs[1].set_title("Border jump: %+.3f [%.3f, %.3f]" % (j_step.jump_T_minus_S, j_step.ci_low, j_step.ci_high), fontsize=6.8)
    tag(axs[0], "(a)")
    tag(axs[1], "(b)")
    save(fig, "fig_border_transect")


def fig_abandon_map(D):
    """Abandonment/return map (z < -1) with two return windows; computed from the cache (a few minutes)"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from task3h_event_study import residuals
    from task3i_abandonment import categorize
    yrs = D["years"]
    mask = D["cropmask"] & (np.abs(D["dist"]) <= 100)
    res = residuals(D["ny"], D["P"], yrs, mask)
    sd = np.nanstd(res[(yrs >= 2001) & (yrs <= 2010)], axis=0, ddof=1)
    z = res / np.where(np.isfinite(sd), np.maximum(sd, 0.02), np.nan)
    cmap = ListedColormap(["#d9d9d9", "#f4a582", "#b2182b"])
    fig, axs = plt.subplots(2, 1, figsize=(6.2, 6.0), constrained_layout=True)
    for ax, win, t in ((axs[0], (2020,), "(a)"), (axs[1], (2023, 2024), "(b)")):
        cat = np.full(mask.shape, np.nan)
        for i, j in zip(*np.where(mask)):
            cat[i, j] = categorize(z[:, i, j], yrs, thr=-1.0, rec_years=list(win))[0]
        field(ax, D, cat, cmap=cmap, vmin=-0.5, vmax=2.5)
        mapax(ax, D, bottom=(ax is axs[1]))
        ax.set_title("Low activity in 2011-2020 (z < -1 for >= 2 consecutive years); recovery judged on " + "-".join(map(str, win)), fontsize=7, loc="left")
        tag(ax, t)
    axs[0].legend(handles=[Patch(fc="#d9d9d9", label="none / transient"), Patch(fc="#f4a582", label="recovered"), Patch(fc="#b2182b", label="persistent")],
                  loc="lower left", fontsize=6.5, frameon=True, framealpha=0.9, edgecolor="none")
    save(fig, "fig_abandonment_map")


# ---------- CSV-based figures ----------
def fig_event(_=None):
    import matplotlib.pyplot as plt
    ev = read("event_study.csv")
    ci = ev[ev.precip == "CI"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    ax = axs[0]
    ax.fill_between(ci.year, ci.ci_low, ci.ci_high, color="0.75", alpha=0.5, lw=0)
    for key, col, lab in (("CHIRPS", OI["sky"], "CHIRPS"), ("IMERG", OI["green"], "IMERG"), ("ERA5Land_no2023-24", OI["orange"], "ERA5-Land*")):
        d = ev[ev.precip == key]
        ax.plot(d.year, d["jump"], "-", lw=0.9, color=col, label=lab)
    ax.plot(ci.year, ci["jump"], "-o", ms=2.5, lw=1.4, color="k", label="CHIRPS+IMERG")
    ax.set_ylabel("Border jump (Turkey - Syria)")
    ax.legend(ncol=2, loc="upper left", fontsize=6)
    ax = axs[1]
    ax.plot(ci.year, ci.mean_syria, "-o", ms=2.5, color=SYR, label="Syria (0-50 km)")
    ax.plot(ci.year, ci.mean_turkey, "-o", ms=2.5, color=TUR, label="Turkey (0-50 km)")
    ax.set_ylabel("Mean residual NDVI")
    ax.legend(loc="upper left")
    ax = axs[2]
    r2 = read("event_by_r2.csv")
    for sub, col, lab in (("good", "k", "baseline R$^2$ >= 0.3"), ("poor", OI["grey"], "baseline R$^2$ < 0.3")):
        d = r2[r2.subset == sub]
        ax.fill_between(d.year, d.ci_low, d.ci_high, color=col, alpha=0.12, lw=0)
        ax.plot(d.year, d["jump"], "-o", ms=2.5, color=col, label=lab)
    ax.set_ylabel("Border jump (Turkey - Syria)")
    ax.legend(loc="upper left")
    for a, t in zip(axs, "abc"):
        a.axhline(0, color="0.5", lw=0.5)
        a.axvline(2011, color="0.5", ls=":", lw=0.7)
        a.set_xlabel("Year")
        tag(a, f"({t})")
    save(fig, "fig_event_study")


def fig_bands(_=None):
    import matplotlib.pyplot as plt
    df = read("band_series.csv")
    df = df[df["filter"] == "all"]
    bands = sorted(df.band.unique(), key=lambda s: int(s.split("-")[0]))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, constrained_layout=True)
    for ax, zone, cmap, t in ((axs[0], "Syria", plt.cm.Oranges, "(a)"), (axs[1], "Turkey", plt.cm.Blues, "(b)")):
        for k, b in enumerate(bands):
            d = df[(df.zone == zone) & (df.band == b)]
            ax.plot(d.year, d.mean_resid, "-", lw=1.2, color=cmap(0.9 - 0.18 * k), label=b.replace("km", " km"))
        ax.axhline(0, color="0.5", lw=0.5)
        ax.axvline(2011, color="0.5", ls=":", lw=0.7)
        ax.set_title(f"{zone}: distance from the border", fontsize=8, loc="left")
        ax.set_xlabel("Year")
        ax.legend(ncol=2, loc="lower left", fontsize=6.3)
    axs[0].set_ylabel("Mean residual NDVI")
    save(fig, "fig_distance_bands")


def fig_robustness(_=None):
    import matplotlib.pyplot as plt
    bj = read("border_jump.csv")
    bj = bj[bj.cls == "cropland"].set_index("quantity")
    bw = read("bandwidth.csv")
    ir = read("irrigated_vs_rainfed.csv")
    pl = read("placebo_jumps.csv")
    rows = [("Main: CHIRPS+IMERG, 50 km", bj.loc["step (rain-adj), P=CI"], "k"),
            ("ERA5-Land precipitation", bj.loc["step (rain-adj), P=ERA5Land"], OI["blue"])]
    for _, r in bw.iterrows():
        rows.append((f"Bandwidth {int(r.bandwidth_km)} km", dict(jump_T_minus_S=r.jump, ci_low=r.ci_low, ci_high=r.ci_high), OI["blue"]))
    for _, r in ir[ir.precip == "CI"].iterrows():
        rows.append((f"{r.cls.capitalize()} cropland (n={int(r.n_syria)} / {int(r.n_turkey)})", dict(jump_T_minus_S=r.jump, ci_low=r.ci_low, ci_high=r.ci_high), OI["blue"]))
    pc = pl[(pl.precip == "CI") & (pl.kind != "real border")]
    for _, r in pc.iterrows():
        rows.append((f"Placebo border, {int(r.offset_km):+d} km", dict(jump_T_minus_S=r["jump"], ci_low=r.ci_low, ci_high=r.ci_high), OI["grey"]))
    fig, ax = plt.subplots(figsize=(5.4, 4.2), constrained_layout=True)
    for k, (lab, r, col) in enumerate(rows):
        y = len(rows) - k
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], "-", color=col, lw=1.3)
        ax.plot(r["jump_T_minus_S"], y, "o", color=col, ms=4)
    ax.set_yticks(range(len(rows), 0, -1))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Rain-adjusted NDVI step at the border (Turkey - Syria), 95 % CI")
    save(fig, "fig_robustness")


def fig_abandon(_=None):
    import matplotlib.pyplot as plt
    yl = read("yearly_low_share.csv")
    sh = read("abandonment_shares.csv")
    if "filter" in yl.columns:
        yl = yl[yl["filter"] == "all"]
    if "recovery_years" not in sh.columns:
        print("abandonment_shares.csv is from an older run of task3i_abandonment.py; re-run it first.")
        return
    sh["recovery_years"] = sh["recovery_years"].astype(str)
    fig = plt.figure(figsize=(7.4, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, :])
    for zone, col in (("Syria", SYR), ("Turkey", TUR)):
        d = yl[yl.zone == zone]
        ax.plot(d.year, d["pct_z_below_-1"], "-o", ms=3, color=col, label=zone)
    ax.axhline(15.9, color="0.5", ls=":", lw=0.8)
    ax.text(2001.2, 17, "15.9 % expected if z ~ N(0,1)", fontsize=6.5, color="0.35")
    ax.axvline(2011, color="0.5", ls=":", lw=0.6)
    ax.set_ylabel("Cropland pixels with z < -1, %")
    ax.set_xlabel("Year")
    ax.legend(loc="upper left")
    tag(ax, "(a)")
    subs = ["all", "lon<38E", "lon 38-40.5E", "lon>=40.5E", "dist<25km", "dist 25-50km", "dist 50-100km"]
    labs = ["All", "<38E", "38-40.5E", ">=40.5E", "<25 km", "25-50 km", "50-100 km"]
    sel = sh[(sh.threshold == -1.0)]
    flt = [f for f in sel["filter"].unique() if f != "all"] if "filter" in sel.columns else []
    if flt:
        sel = sel[sel["filter"] == flt[0]]
    for n, (win, t) in enumerate((("2020", "(b)"), ("2023-2024", "(c)"))):
        a = fig.add_subplot(gs[1, n])
        d = sel[sel.recovery_years == win]
        w = 0.38
        for k, (zone, col) in enumerate((("Syria", SYR), ("Turkey", TUR))):
            v = [float(d[(d.zone == zone) & (d["sub"] == s)].pct_persistent.iloc[0]) if len(d[(d.zone == zone) & (d["sub"] == s)]) else np.nan for s in subs]
            a.bar(np.arange(len(subs)) + (k - 0.5) * w, v, w, color=col, label=zone)
        a.set_xticks(range(len(subs)))
        a.set_xticklabels(labs, rotation=35, ha="right", fontsize=6.8)
        a.set_ylabel("Persistent low activity, %")
        a.set_title(f"Recovery judged on {win}" + (f" ({flt[0]})" if flt else ""), fontsize=7.5, loc="left")
        tag(a, t)
        if n == 0:
            a.legend(loc="upper left")
    save(fig, "fig_abandonment_stats")


def fig_timeline(_=None):
    import matplotlib.pyplot as plt
    ev = read("events_by_year.csv")
    ev = ev[(ev.year >= 2008) & (ev.year <= 2024)]
    ci = read("event_study.csv")
    ci = ci[ci.precip == "CI"]
    ntl = read("ntl_by_side.csv")
    fig, axs = plt.subplots(3, 1, figsize=(5.8, 6.0), sharex=True, constrained_layout=True)
    axs[0].bar(ev.year, ev.events / 1000.0, color="0.45", width=0.7)
    axs[0].set_ylabel("UCDP GED events, thousands\n(study box, where_prec <= 2)")
    axs[1].plot(ntl.year, ntl.Syria, "-o", ms=3, color=SYR, label="Syria side")
    axs[1].plot(ntl.year, ntl.Turkey, "-o", ms=3, color=TUR, label="Turkey side")
    axs[1].set_ylabel("Night-light radiance at\ncropland pixels (nW cm$^{-2}$ sr$^{-1}$)")
    axs[1].legend(loc="upper left")
    c = ci[ci.year >= 2008]
    axs[2].fill_between(c.year, c.ci_low, c.ci_high, color="0.8", lw=0)
    axs[2].plot(c.year, c["jump"], "-o", ms=3, color="k", label="Border jump (T - S)")
    axs[2].plot(c.year, c.mean_syria, "-", color=SYR, lw=1.1, label="Syria residual")
    axs[2].plot(c.year, c.mean_turkey, "-", color=TUR, lw=1.1, label="Turkey residual")
    axs[2].axhline(0, color="0.5", lw=0.5)
    axs[2].set_ylabel("Residual NDVI")
    axs[2].legend(ncol=3, loc="upper left", fontsize=6.3)
    axs[2].set_xlabel("Year")
    for a, t in zip(axs, "abc"):
        a.axvspan(2012, 2017.5, color="0.92", zorder=0)
        a.axvline(2011, color="0.5", ls=":", lw=0.7)
        tag(a, f"({t})")
    save(fig, "fig_timeline")


def fig_lights(_=None):
    import matplotlib.pyplot as plt
    ct = read("cities.csv", index_col=0)
    ntl = read("ntl_by_side.csv")
    yrs = [int(c) for c in ct.columns if str(c).isdigit()]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    cols = [OI["vermillion"], OI["orange"], OI["purple"], "#8B1A1A", OI["blue"], "#444444", OI["sky"], OI["yellow"]]
    sy = ct[ct.country == "Syria"]
    for k, (c, r) in enumerate(sy.iterrows()):
        axs[0].plot(yrs, [r[str(y)] / r[str(yrs[0])] for y in yrs], "-", lw=1.0, color=cols[k % len(cols)], label=str(c))
    tr = ct[ct.country == "Turkey"]
    for k, (c, r) in enumerate(tr.iterrows()):
        axs[1].plot(yrs, [r[str(y)] / r[str(yrs[0])] for y in yrs], "-", lw=1.2, color=["#006d3b", "#6cc08b", "#0b3d20"][k % 3], label=str(c))
    axs[0].set_title("Syrian cities (+Turkish twin city where noted)", fontsize=7, loc="left")
    axs[1].set_title("Turkish cities", fontsize=7, loc="left")
    for a in axs[:2]:
        a.axhline(1, color="0.5", lw=0.5)
        a.set_ylabel(f"Light relative to {yrs[0]}")
        a.legend(fontsize=5.6, ncol=2)
        a.set_xlabel("Year")
    axs[2].plot(ntl.year, ntl.Syria, "-o", ms=3, color=SYR, label="Syria side")
    axs[2].plot(ntl.year, ntl.Turkey, "-o", ms=3, color=TUR, label="Turkey side")
    axs[2].set_ylabel("Mean radiance, cropland pixels")
    axs[2].set_xlabel("Year")
    axs[2].legend()
    for a, t in zip(axs, "abc"):
        tag(a, f"({t})")
    save(fig, "fig_night_lights")


def fig_lights_maps(_=None):
    """VIIRS night-time light map in key years (requires viirs_ntl_annual.nc)"""
    import xarray as xr
    import matplotlib.pyplot as plt
    ds = xr.open_dataset(find("viirs_ntl_annual.nc"))
    yrs = [y for y in (2012, 2016, 2019, 2023) if y in ds.year.values]
    k = 3
    la = ds.lat.values.reshape(-1, k).mean(1)
    lo = ds.lon.values.reshape(-1, k).mean(1)
    D = dict(lat=la, lon=lo, dist=np.full((len(la), len(lo)), np.nan))
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.6), constrained_layout=True)
    for ax, y, t in zip(axs.ravel(), yrs, "abcd"):
        a = ds.ntl.sel(year=y).values
        b = np.nanmean(a.reshape(len(la), k, len(lo), k), axis=(1, 3))
        im = ax.pcolormesh(lo, la, np.log10(1 + np.ma.masked_invalid(b)), cmap="magma", vmin=0, vmax=1.6, shading="auto", rasterized=True)
        mapax(ax, D, left=(ax in axs[:, 0]), bottom=(ax in axs[1]), border_color="#2ee66b", border_lw=0.5, label_color="w", names_fs=3.8)
        add_cities(ax, names=NTL_CITIES, fs=3.5, dark=True, marker=False)
        ax.set_xlim(REGION[0], REGION[2])
        ax.set_ylim(34.0, 39.0)
        tag(ax, f"({t})  {y}", top=True)
    fig.colorbar(im, ax=axs, shrink=0.7, pad=0.01).set_label("log10(1 + radiance, nW cm$^{-2}$ sr$^{-1}$)")
    save(fig, "fig_night_lights_maps")


def fig_rain(_=None):
    import matplotlib.pyplot as plt
    sens = read("sensitivity.csv")
    sb = read("station_bias.csv")
    ns = read("nsyria_series.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8), constrained_layout=True)
    ax = axs[0]
    periods = list(dict.fromkeys(sens.period))
    w = 0.38
    for k, (zone, col) in enumerate((("Syria", SYR), ("Turkey", TUR))):
        d = sens[sens.zone == zone].set_index("period").loc[periods]
        x = np.arange(len(periods)) + (k - 0.5) * w
        ax.bar(x, d.slope_ndvi_per_100mm, w, color=col, label=zone)
        ax.errorbar(x, d.slope_ndvi_per_100mm, yerr=[d.slope_ndvi_per_100mm - d.ci_low, d.ci_high - d.slope_ndvi_per_100mm], fmt="none", ecolor="k", elinewidth=0.7, capsize=2)
    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels(periods, fontsize=7)
    ax.set_ylabel("NDVI per 100 mm wet-season rain")
    ax.legend()
    ax = axs[1]
    data = [sb["bias_pct_" + p].dropna().values for p in ("CHIRPS", "IMERG", "ERA5Land")]
    bp = ax.boxplot(data, widths=0.55, showfliers=True, flierprops=dict(markersize=2.5), patch_artist=True)
    for patch, col in zip(bp["boxes"], (OI["sky"], OI["green"], OI["orange"])):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    for med in bp["medians"]:
        med.set_color("k")
    ax.set_xticklabels(["CHIRPS", "IMERG", "ERA5-Land"], fontsize=7)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_ylabel("Bias vs station wet-season total, %")
    ax = axs[2]
    for col, c, lab in (("P_CHIRPS_NE_Syria", OI["sky"], "CHIRPS"), ("P_IMERG_NE_Syria", OI["green"], "IMERG"), ("P_ERA5Land_NE_Syria", OI["orange"], "ERA5-Land")):
        ax.plot(ns.year, ns[col], "-", lw=1.1, color=c, label=lab)
    ax.axvspan(2022.5, 2024.5, color="0.9", zorder=0)
    ax.text(2023.5, ax.get_ylim()[1] * 0.97, "ERA5-Land\nfault", ha="center", va="top", fontsize=6)
    ax.set_ylabel("Wet-season precipitation, NE Syria, mm")
    ax.set_xlabel("Year")
    ax.legend(loc="lower left", fontsize=6)
    for a, t in zip(axs, "abc"):
        tag(a, f"({t})")
    save(fig, "fig_precip_products")


def fig_hypothesis(_=None):
    """Negative result for the initial hypothesis: residual NDVI trend (2001-2025) in the western Zagros, Caucasus, Tigris-Euphrates and southern Turkey regions"""
    import matplotlib.pyplot as plt
    d = read("regional_summary.csv")
    d = d[(d.variable == "ndvi_max_resid") & (d.period == "2001-2025") & (d.landuse.isin(["irrigated", "rainfed", "rangeland", "forest"]))].dropna(subset=["sen_per_decade"])
    regs = ["2_Caucasus", "4_W_Iran_Zagros", "3_Tigris_Euph", "1_S_Turkey"]
    names = {"2_Caucasus": "South Caucasus", "4_W_Iran_Zagros": "Western Zagros (Iran)", "3_Tigris_Euph": "Tigris-Euphrates (Iraq)", "1_S_Turkey": "Southern Turkey"}
    colors = {"irrigated": OI["blue"], "rainfed": OI["orange"], "rangeland": OI["green"], "forest": OI["purple"]}
    fig, ax = plt.subplots(figsize=(5.2, 3.0), constrained_layout=True)
    for i, r in enumerate(regs):
        dd = d[d.region == r]
        for j, (_, row) in enumerate(dd.iterrows()):
            y = i + (j - (len(dd) - 1) / 2) * 0.16
            sig = row.p_MK < 0.05
            ax.plot(row.sen_per_decade, y, "o", ms=4.5, mfc=colors[row.landuse] if sig else "white", mec=colors[row.landuse])
    ax.set_yticks(range(len(regs)))
    ax.set_yticklabels([names[r] for r in regs], fontsize=7)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Sen slope of rain-adjusted annual-max NDVI, per decade")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=c, mec=c, label=k) for k, c in colors.items()] +
              [Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", label="open: p >= 0.05")], fontsize=6.3, loc="lower right")
    save(fig, "fig_hypothesis_test")


def fig_checks(_=None):
    """Robustness of the border jump: linear/quadratic relation x R2 filter x exclusion of border pixels (output of task8_robust_checks.py)"""
    import matplotlib.pyplot as plt
    df = read("jump_checks.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True, constrained_layout=True)
    gaps = sorted(df.gap_km.unique())
    r2s = list(dict.fromkeys(df.r2_filter))
    for ax, r2, t in zip(axs, r2s, "abc"):
        for k, g in enumerate(gaps):
            for m, (rel, col, off) in enumerate((("linear", OI["blue"], -0.12), ("quadratic", OI["vermillion"], 0.12))):
                r = df[(df.relation == rel) & (df.r2_filter == r2) & (df.gap_km == g)]
                if len(r) == 0:
                    continue
                r = r.iloc[0]
                ax.plot([r.ci_low, r.ci_high], [k + off] * 2, "-", color=col, lw=1.3, label=rel if k == 0 else None)
                ax.plot(r["jump"], k + off, "o", color=col, ms=3.5)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_yticks(range(len(gaps)))
        ax.set_yticklabels([f"{int(g)} km" for g in gaps])
        ax.set_title({"all": "All pixels"}.get(r2, "Baseline " + r2.replace(">=", "$\\geq$")), fontsize=8, loc="left")
        ax.set_xlabel("Border jump (Turkey - Syria)")
        tag(ax, f"({t})")
    axs[0].set_ylabel("Border pixels excluded within")
    axs[0].invert_yaxis()
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, title="NDVI-rain relation", title_fontsize=7, bbox_to_anchor=(0.5, -0.12), frameon=False)
    save(fig, "fig_robustness_checks")


MAP_FIGS = {"hero": fig_hero, "mean_ndvi_precip": fig_mean_ndvi_precip, "trends": fig_trends, "landcover": fig_landcover,
            "crop_types": fig_crop_types, "transect": fig_transect, "abandon_map": fig_abandon_map}
CSV_FIGS = {"checks": fig_checks, "event": fig_event, "bands": fig_bands, "robustness": fig_robustness, "abandon": fig_abandon,
            "timeline": fig_timeline, "lights": fig_lights, "rain": fig_rain, "hypothesis": fig_hypothesis,
            "lights_maps": fig_lights_maps}


def main():
    style()
    args = sys.argv[1:] or ["all"]
    if args == ["cache"]:
        build_cache()
        return
    names = list(MAP_FIGS) + list(CSV_FIGS) if args == ["all"] else args
    D = None
    for n in names:
        try:
            if n in MAP_FIGS:
                if D is None:
                    D = load_cache()
                MAP_FIGS[n](D)
            elif n in CSV_FIGS:
                CSV_FIGS[n]()
            else:
                print("unknown figure:", n, "| options:", ", ".join(list(MAP_FIGS) + list(CSV_FIGS)))
        except Exception:
            print(f"--- figure '{n}' failed:")
            traceback.print_exc()


if __name__ == "__main__":
    main()
