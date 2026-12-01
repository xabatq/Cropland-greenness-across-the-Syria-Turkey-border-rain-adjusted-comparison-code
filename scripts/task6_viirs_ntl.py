"""
VIIRS night-time lights (NASA Black Marble, annual product VNP46A4, ~500 m) for northern Syria, southern Turkey and northern Iraq
(35-45E, 34-39N): two tiles, h21v05 and h22v05. Downloaded with earthaccess, clipped, and saved in one small NetCDF file.

Key map years (can be changed with years=...):
   2012 start of the VIIRS record (Aleppo had only just become involved; no pre-war data)
   2014 expansion of ISIS          2016 peak of the war (same time as the image in Li et al.)
   2019 end of ISIS territorial control   2023 several years after the end
Warning: VIIRS starts in 2012; a pre-2011 baseline requires DMSP-OLS (EOG registration needed).
Night-time light is an indicator of socio-economic disruption (electricity, population, conflict); a shift in light is not synonymous with war damage.

Installation:  pip install earthaccess xarray netCDF4 numpy h5py
Run (in this order):
    python task6_viirs_ntl.py estimate
    python task6_viirs_ntl.py download
    python task6_viirs_ntl.py combine
    python task6_viirs_ntl.py analyze            # key-year maps + city time series (ntl_out/)
    python task6_viirs_ntl.py link               # relation of light change to NDVI (requires task3i and its inputs)
If the variable name in the HDF5 file differs:  python task6_viirs_ntl.py inspect raw_viirs/<file>.h5
    and then set the environment variable NTL_VAR to the end of the correct variable name.
Output of analyze: map_key_years.png, map_changes.png, cities.csv, cities.png
Output of link: link_table.csv, ntl_by_side.csv, ntl_by_side.png
"""
import os
import re
import sys
import glob
import warnings
from datetime import datetime

import numpy as np

SHORT_NAME, VERSION = "VNP46A4", "2"
START, END = "2012-01-01", "2025-12-31"
LON_W, LON_E, LAT_S, LAT_N = 35.0, 45.0, 34.0, 39.0
PPD = 240                         # pixels per degree (15 arc-seconds)
TILES = [(21, 5), (22, 5)]        # (h, v) from west to east
TMP, OUT, FINAL = "raw_viirs", "ntl_subset", "viirs_ntl_annual.nc"
FIG = "ntl_out"
FILL_DEFAULT, SCALE_DEFAULT = 65535, 0.1
BAD = ("_Num", "Quality", "_Std", "Lunar", "Covered", "Flag", "Mandatory")
KEY_YEARS = (2012, 2014, 2016, 2019, 2023)
CITIES = {   # name: (lon, lat, country)
    "Aleppo": (37.16, 36.20, "Syria"), "Idlib": (36.63, 35.93, "Syria"), "Raqqa": (39.01, 35.95, "Syria"),
    "Deir ez-Zor": (40.14, 35.34, "Syria"), "Hasakah": (40.75, 36.50, "Syria"), "Qamishli+Nusaybin": (41.22, 37.05, "Syria"),
    "Kobani+Suruc": (38.35, 36.89, "Syria"), "Homs": (36.72, 34.73, "Syria"),
    "Gaziantep": (37.38, 37.06, "Turkey"), "Sanliurfa": (38.79, 37.16, "Turkey"), "Mardin": (40.74, 37.31, "Turkey"),
    "Mosul": (43.12, 36.34, "Iraq"),
}


# ---------- pure functions ----------
def tile_of(name):
    m = re.search(r"\.h(\d{2})v(\d{2})\.", name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def year_of(name):
    m = re.search(r"\.A(\d{4})(\d{3})\.", name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%j").year


def tile_slices(h, v):
    """Row and column slices of the 2400x2400 tile that cover the study area"""
    west, north = -180.0 + 10 * h, 90.0 - 10 * v
    r0, r1 = int(round((north - LAT_N) * PPD)), int(round((north - LAT_S) * PPD))
    c0, c1 = int(round((max(west, LON_W) - west) * PPD)), int(round((min(west + 10, LON_E) - west) * PPD))
    return slice(r0, r1), slice(c0, c1)


def block_mean(a, k=12):
    """Mean of k x k blocks over the last two axes (12 pixels = 0.05 degree = NDVI grid)"""
    *lead, H, W = a.shape
    b = a.reshape(*lead, H // k, k, W // k, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(b, axis=(-3, -1))


def box_mean(a, r):
    """Mean of a (2r+1)x(2r+1) window ignoring nan (over the last two axes)"""
    H, W = a.shape[-2:]
    pad = [(0, 0)] * (a.ndim - 2) + [(r, r), (r, r)]
    p = np.pad(a, pad, constant_values=np.nan)
    st = [p[..., i:i + H, j:j + W] for i in range(2 * r + 1) for j in range(2 * r + 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.stack(st), axis=0)


def to_grid(blocks, lat, lon):
    """Sampling of the 0.05-degree block array (from 39N and 35E) at the coordinates of the NDVI pixel centres (nan outside the extent)"""
    H, W = blocks.shape[-2:]
    ii = np.rint((LAT_N - np.asarray(lat)) / 0.05 - 0.5).astype(int)
    jj = np.rint((np.asarray(lon) - LON_W) / 0.05 - 0.5).astype(int)
    out = blocks[..., np.clip(ii, 0, H - 1)[:, None], np.clip(jj, 0, W - 1)[None, :]].copy()
    bad = ((ii < 0) | (ii >= H))[:, None] | ((jj < 0) | (jj >= W))[None, :]
    out[..., bad] = np.nan
    return out


def embed(a, lat, lon, H=100, W=200):
    """Inverse of to_grid: places an array on the NDVI grid into the 0.05-degree block grid (H x W from 39N and 35E) (nan outside)"""
    ii = np.rint((LAT_N - np.asarray(lat)) / 0.05 - 0.5).astype(int)
    jj = np.rint((np.asarray(lon) - LON_W) / 0.05 - 0.5).astype(int)
    oi, oj = (ii >= 0) & (ii < H), (jj >= 0) & (jj < W)
    out = np.full((H, W), np.nan)
    out[np.ix_(ii[oi], jj[oj])] = np.asarray(a, float)[np.ix_(oi, oj)]
    return out


def pick(avail, y):
    avail = np.asarray(avail)
    return int(avail[np.argmin(np.abs(avail - y))])


def tercile_table(x, y, t, nboot=300):
    """Mean of y in the lower and upper tercile of x (+ bootstrap confidence interval over tiles) and the Spearman correlation"""
    from task3i_abandonment import boot_mean, spearman
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, t = x[ok], y[ok], t[ok]
    if len(x) < 60:
        return None
    q1, q2 = np.percentile(x, [33.3, 66.7])
    lo, hi = x <= q1, x >= q2
    mlo = boot_mean(y[lo], t[lo], nboot)
    mhi = boot_mean(y[hi], t[hi], nboot)
    return dict(n=int(len(x)), spearman=spearman(x, y), x_low_cut=float(q1), x_high_cut=float(q2),
                y_low=mlo[0], y_low_ci=f"{mlo[1]:.2f}..{mlo[2]:.2f}", y_high=mhi[0], y_high_ci=f"{mhi[1]:.2f}..{mhi[2]:.2f}")


# ---------- download and processing ----------
def search():
    import earthaccess
    earthaccess.login(persist=True)
    res = earthaccess.search_data(short_name=SHORT_NAME, version=VERSION, temporal=(START, END),
                                  bounding_box=(LON_W, LAT_S, LON_E, LAT_N), count=-1)
    keep = [g for g in res if tile_of(g.data_links()[0].split("/")[-1]) in TILES]
    return sorted(keep, key=lambda g: g.data_links()[0].split("/")[-1])


def gname(g):
    return g.data_links()[0].split("/")[-1]


def dst_of(name):
    h, v = tile_of(name)
    return os.path.join(OUT, f"{year_of(name)}_h{h}v{v}.npy")


def estimate():
    res = search()
    sizes = [g.size() for g in res]
    print(f"granules: {len(res)} (tiles {TILES})")
    print(f"mean size: {np.mean(sizes):.0f} MB; total: {sum(sizes) / 1024:.2f} GB (raw files deleted after subsetting)")
    print("years:", sorted({year_of(gname(g)) for g in res}))


def find_var(f):
    names = []
    f.visititems(lambda n, o: names.append(n) if hasattr(o, "shape") and len(o.shape) == 2 else None)
    pref = os.environ.get("NTL_VAR")
    cand = [n for n in names if pref and n.endswith(pref)]
    if not cand:
        cand = [n for n in names if "AllAngle_Composite_Snow_Free" in n and not any(b in n for b in BAD)]
    if not cand:
        cand = [n for n in names if "Composite_Snow_Free" in n and not any(b in n for b in BAD)]
    if not cand:
        sys.exit("NTL variable not found. 2-D datasets in file:\n  " + "\n  ".join(names) +
                 "\nSet NTL_VAR to the end of the right name.")
    return cand[0]


def _attr(d, key, default):
    try:
        return float(np.ravel(d.attrs[key])[0])
    except Exception:
        return default


def read_tile(path):
    import h5py
    h, v = tile_of(os.path.basename(path))
    with h5py.File(path, "r") as f:
        d = f[find_var(f)]
        raw = d[...]
        fill, scale, off = _attr(d, "_FillValue", FILL_DEFAULT), _attr(d, "scale_factor", SCALE_DEFAULT), _attr(d, "add_offset", 0.0)
    if raw.shape != (2400, 2400):
        sys.exit(f"unexpected tile shape {raw.shape}")
    a = raw.astype("float32")
    a[raw == fill] = np.nan
    a = a * scale + off
    rs, cs = tile_slices(h, v)
    return a[rs, cs]


def download(chunk=4):
    import earthaccess
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    res = search()
    todo = [g for g in res if not os.path.exists(dst_of(gname(g)))]
    print(f"{len(todo)} of {len(res)} tile-years still to do")
    for i in range(0, len(todo), chunk):
        files = earthaccess.download(todo[i:i + chunk], TMP)
        for p in files:
            p = str(p)
            np.save(dst_of(os.path.basename(p)), read_tile(p))
            os.remove(p)
        print(f"done {min(i + chunk, len(todo))}/{len(todo)}")


def combine():
    import xarray as xr
    stack, yrs = [], []
    for y in range(2012, 2031):
        fs = [os.path.join(OUT, f"{y}_h{h}v{v}.npy") for h, v in TILES]
        if all(os.path.exists(f) for f in fs):
            stack.append(np.hstack([np.load(f) for f in fs]))
            yrs.append(y)
        elif any(os.path.exists(f) for f in fs):
            print(f"year {y}: only one tile available, skipped")
    a = np.stack(stack)
    lat = LAT_N - (np.arange(a.shape[1]) + 0.5) / PPD
    lon = LON_W + (np.arange(a.shape[2]) + 0.5) / PPD
    ds = xr.Dataset({"ntl": (("year", "lat", "lon"), a)}, coords={"year": yrs, "lat": lat, "lon": lon})
    ds.ntl.attrs["units"] = "nW cm-2 sr-1"
    ds.to_netcdf(FINAL, encoding={"ntl": dict(zlib=True, complevel=4, dtype="float32")})
    print(f"wrote {FINAL}: years {yrs[0]}-{yrs[-1]}, shape {a.shape}")


def inspect():
    import h5py
    with h5py.File(sys.argv[2], "r") as f:
        def show(n, o):
            if hasattr(o, "shape") and len(o.shape) == 2:
                print(n, o.shape, o.dtype, {k: o.attrs[k] for k in ("_FillValue", "scale_factor", "add_offset") if k in o.attrs})
        f.visititems(show)


# ---------- analysis ----------
def _years_arg():
    for a in sys.argv[2:]:
        if a.startswith("years="):
            return tuple(int(x) for x in a[6:].split(","))
    return KEY_YEARS


def basemap(ax, labels=True):
    from mpl_toolkits.basemap import Basemap
    m = Basemap(projection="cyl", llcrnrlon=LON_W, urcrnrlon=LON_E, llcrnrlat=LAT_S, urcrnrlat=LAT_N, resolution="i", ax=ax)
    m.drawmapboundary(fill_color="black")
    m.drawcoastlines(linewidth=0.4, color="white")
    m.drawcountries(linewidth=0.7, color="white")
    m.drawparallels(np.arange(35, 39.1, 1), labels=[1, 0, 0, 0] if labels else [0] * 4, fontsize=6, linewidth=0.1)
    m.drawmeridians(np.arange(36, 45.1, 2), labels=[0, 0, 0, 1] if labels else [0] * 4, fontsize=6, linewidth=0.1)
    return m


def analyze():
    import xarray as xr
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    ds = xr.open_dataset(FINAL)
    avail = ds.year.values
    ntl = ds.ntl.values
    lat, lon = ds.lat.values, ds.lon.values
    ys = [pick(avail, y) for y in _years_arg()]
    ys = list(dict.fromkeys(ys))
    idx = {y: int(np.where(avail == y)[0][0]) for y in avail}
    # maps on a coarser grid (3x3 block ≈ 0.0125 degree) to keep them light
    k = 3
    la, lo = lat.reshape(-1, k).mean(1), lon.reshape(-1, k).mean(1)
    n = len(ys)
    ncol = 3
    nrow = int(np.ceil((n + 1) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 3.6 * nrow))
    axs = axs.ravel()
    for ax, y in zip(axs, ys):
        m = basemap(ax)
        a = block_mean(ntl[idx[y]], k)
        im = m.pcolormesh(*np.meshgrid(lo, la), np.log10(1 + np.ma.masked_invalid(a)), cmap="magma", vmin=0, vmax=1.6, shading="auto")
        for c, (x, yy, co) in CITIES.items():
            ax.plot(x, yy, ".", ms=2.5, color="cyan")
            if y == ys[0]:
                ax.text(x + 0.05, yy + 0.05, c, color="cyan", fontsize=5)
        ax.set_title(f"VIIRS annual night lights {y}, log10(1+radiance)", fontsize=8)
    cax = axs[n]
    cax.axis("off")
    fig.colorbar(im, ax=cax, orientation="horizontal", fraction=0.5, pad=0.2, label="log10(1 + radiance, nW cm-2 sr-1)")
    for ax in axs[n + 1:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "map_key_years.png"), dpi=130)
    plt.close(fig)

    pairs = [(ys[0], ys[min(2, n - 1)]), (ys[min(2, n - 1)], ys[-1]), (ys[0], ys[-1])]
    fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
    for ax, (a_, b_) in zip(axs, pairs):
        m = basemap(ax)
        d = np.log10(1 + block_mean(ntl[idx[b_]], k)) - np.log10(1 + block_mean(ntl[idx[a_]], k))
        im = m.pcolormesh(*np.meshgrid(lo, la), np.ma.masked_invalid(d), cmap="RdBu", vmin=-1, vmax=1, shading="auto")
        ax.set_title(f"change {a_} -> {b_} (blue: brighter, red: darker)", fontsize=8)
    fig.colorbar(im, ax=axs, shrink=0.8, label="change in log10(1 + radiance)")
    fig.savefig(os.path.join(FIG, "map_changes.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    h = int(0.15 * PPD)
    rows = {}
    for c, (x, yy, co) in CITIES.items():
        i0, j0 = int((LAT_N - yy) * PPD), int((x - LON_W) * PPD)
        sub = ntl[:, max(i0 - h, 0):i0 + h, max(j0 - h, 0):j0 + h]
        rows[c] = np.nansum(sub, axis=(1, 2))
    df = pd.DataFrame(rows, index=avail).T
    df.insert(0, "country", [CITIES[c][2] for c in df.index])
    df.to_csv(os.path.join(FIG, "cities.csv"), float_format="%.1f")
    rel = df.drop(columns="country").div(df[ys[0]], axis=0)
    rel.insert(0, "country", df.country)
    print(f"City total radiance within +-0.15 deg; ratio to {ys[0]} (key years)")
    print(rel[["country"] + ys].round(2).to_string())
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, grp in zip(axs, (("Syria", "Iraq"), ("Turkey",))):
        for c in rel.index[rel.country.isin(grp)]:
            ax.plot(avail, rel.loc[c, avail], "-o", ms=3, label=c)
        ax.axhline(1, color="gray", lw=0.6)
        ax.set_title("/".join(grp), fontsize=9)
        ax.legend(fontsize=6, ncol=2)
    axs[0].set_ylabel(f"city light relative to {ys[0]}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cities.png"), dpi=130)
    print("wrote", FIG)


def link():
    """Relation of night-time light change (25 km window) to residual NDVI in cropland pixels."""
    import xarray as xr
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from task3i_abandonment import load_inputs, pre_r2
    from task3h_event_study import residuals
    os.makedirs(FIG, exist_ok=True)
    lat, lon, dist, mask, tile, years, ny, P = load_inputs()
    m100 = mask & (np.abs(dist) <= 100)
    r2 = pre_r2(ny, P, years, m100)
    res = residuals(ny, P, years, m100)
    pre = (years >= 2001) & (years <= 2010)
    sd = np.nanstd(res[pre], axis=0, ddof=1)
    sd = np.where(np.isfinite(sd), np.maximum(sd, 0.02), np.nan)
    z = res / sd
    ds = xr.open_dataset(FINAL)
    avail = ds.year.values
    bl = block_mean(ds.ntl.values)                       # (year, 100, 200) on the 0.05-degree grid
    Lpix = to_grid(bl, lat, lon)                         # the pixel's own light
    # neighbourhood light (0.25-degree window) from pixels of the same country only; otherwise Turkish light leaks into the neighbourhood of Syrian pixels near the border
    db = embed(dist, lat, lon)
    nbs = {}
    for zn, sg in (("Syria", -1), ("Turkey", 1)):
        own = np.sign(db) == sg
        nbs[zn] = to_grid(box_mean(np.where(own[None], bl, np.nan), 2), lat, lon)
    Lnb = np.where((dist < 0)[None], nbs["Syria"], nbs["Turkey"])
    zs = {"Syria": m100 & (dist < 0), "Turkey": m100 & (dist > 0)}

    # mean light series of the cropland pixels on each side
    rows = [dict(year=int(y), **{zn: float(np.nanmean(Lpix[k][zm])) for zn, zm in zs.items()}) for k, y in enumerate(avail)]
    by = pd.DataFrame(rows)
    by.to_csv(os.path.join(FIG, "ntl_by_side.csv"), index=False, float_format="%.4g")
    print("Mean night-light radiance of cropland pixels by side (nW cm-2 sr-1)")
    print(by.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(by.year, by.Syria, "-o", ms=3, color="tab:red", label="Syria side")
    ax.plot(by.year, by.Turkey, "-o", ms=3, color="tab:green", label="Turkey side")
    ax.set_ylabel("mean radiance at cropland pixels")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ntl_by_side.png"), dpi=130)
    plt.close(fig)

    ya, yb, yc = pick(avail, 2012), pick(avail, 2016), pick(avail, 2023)
    ka, kb, kc = (int(np.where(avail == y)[0][0]) for y in (ya, yb, yc))
    lg = lambda a: np.log10(1 + a)
    xA = lg(Lnb[kb]) - lg(Lnb[ka])                       # war-time light change
    xB = lg(Lnb[kc]) - lg(Lnb[kb])                       # light recovery
    mz = lambda a, b: np.nanmean(z[(years >= a) & (years <= b)], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zpeak, zlate, zend = mz(2016, 2018), mz(2019, 2025), mz(2023, 2024)
    outcomes = {f"A: dlight {ya}->{yb} vs mean z 2016-18": (xA, zpeak),
                f"B: dlight {yb}->{yc} vs dz (2023-24 minus 2016-18)": (xB, zend - zpeak)}
    out = []
    for oname, (x, y) in outcomes.items():
        for zn, zm in zs.items():
            for dname, dm in (("0-50km", np.abs(dist) < 50), ("50-100km", np.abs(dist) >= 50)):
                for fname_, fm in (("all", True), ("R2>=0.3", np.isfinite(r2) & (r2 >= 0.3))):
                    sel = zm & dm & fm
                    t = tercile_table(x[sel], y[sel], tile[sel])
                    if t:
                        out.append(dict(outcome=oname, zone=zn, dist=dname, filter=fname_, **t))
    tb = pd.DataFrame(out)
    tb.to_csv(os.path.join(FIG, "link_table.csv"), index=False, float_format="%.3g")
    print("\nSpearman(night-light change, NDVI z outcome) and mean outcome in lowest / highest tercile of light change")
    print(tb.round(2).to_string(index=False))
    print("(low tercile of x = largest light decrease; interpret with care: light change is a proxy, not conflict data)")


if __name__ == "__main__":
    cmds = {"estimate": estimate, "download": download, "combine": combine, "inspect": inspect, "analyze": analyze, "link": link}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python task6_viirs_ntl.py {estimate|download|combine|analyze|link|inspect <file>}")
    cmds[sys.argv[1]]()
