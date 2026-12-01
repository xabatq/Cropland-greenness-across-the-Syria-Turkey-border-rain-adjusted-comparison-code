"""
Convert ESA CCI Land Cover (300 m) to the fraction of each land-use group on the 0.05 degree grid (co-registered with MOD13C2)

Input:  a folder with files *.area-subset.46.66.24.24.nc  (default: earth)
        the file mod13c2_midEast_monthly.nc, used to obtain the NDVI grid coordinates
Output: lc_fractions_005deg.nc   (variables: frac_<group>_<year> with dimensions lat, lon; values 0 to 1)
        lc_check_maps.png        check maps of irrigated and rainfed cropland, 2000 and 2025, and their difference

Usage:  python task1e_landcover_fractions.py [folder_with_files]

Important: the script first prints the class legend (flag_values / flag_meanings) from the file.
Compare the GROUPS table with it; the codes were written from memory and must be verified.
"""
import os
import re
import sys
import glob
import numpy as np

# grouping of LCCS classes
GROUPS = {
    "crop_irrigated": [20],
    "crop_rainfed":   [10, 11, 12],
    "crop_mosaic":    [30, 40],                      # mosaic of cropland and natural vegetation
    "forest":         [50, 60, 61, 62, 70, 71, 72, 80, 81, 82, 90, 160, 170],
    "rangeland":      [100, 110, 120, 121, 122, 130, 140, 180],
    "sparse_bare":    [150, 151, 152, 153, 200, 201, 202],
    "urban":          [190],
    "water_snow":     [210, 220],
}
RES = 0.05
BLOCK = 18          # 0.05 degree = 18 pixels of 300 m (1/360 degree)
LON_W, LON_E, LAT_S, LAT_N = 24.0, 66.0, 24.0, 46.0


def aggregate_fractions(lc, groups=GROUPS, block=BLOCK):
    """lc: 2-D integer array (lat, lon) whose dimensions are multiples of block. Returns: dict group -> fraction array."""
    ny, nx = lc.shape
    assert ny % block == 0 and nx % block == 0, (ny, nx)
    out = {}
    for name, codes in groups.items():
        m = np.isin(lc, codes)
        out[name] = m.reshape(ny // block, block, nx // block, block).mean(axis=(1, 3), dtype="float32")
    return out


def load_lc(path):
    """Read lccs_class, subset exactly to the domain, and sort lat from north to south."""
    import xarray as xr
    ds = xr.open_dataset(path, mask_and_scale=False)
    v = ds["lccs_class"]
    if "time" in v.dims:
        v = v.isel(time=0)
    v = v.sortby("lat", ascending=False)
    lat, lon = v.lat.values, v.lon.values
    ri = np.where((lat < LAT_N) & (lat > LAT_S))[0]
    ci = np.where((lon > LON_W) & (lon < LON_E))[0]
    arr = v.values[ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1]
    legend = (v.attrs.get("flag_values"), v.attrs.get("flag_meanings"))
    ds.close()
    return arr.astype("uint8"), legend


def main():
    import xarray as xr
    folder = sys.argv[1] if len(sys.argv) > 1 else "earth"
    files = sorted(glob.glob(os.path.join(folder, "*.nc")))
    if not files:
        sys.exit(f"no .nc files in {folder}")

    ref = xr.open_dataset("mod13c2_midEast_monthly.nc")
    lat_ref, lon_ref = ref.lat.values, ref.lon.values
    ref.close()

    fr = {}
    for i, f in enumerate(files):
        year = int(re.search(r"-(\d{4})-v", os.path.basename(f)).group(1))
        arr, legend = load_lc(f)
        if i == 0:
            print("flag_values  :", legend[0])
            print("flag_meanings:", legend[1])
            print("shape", arr.shape, " expected", (len(lat_ref) * BLOCK, len(lon_ref) * BLOCK))
            print("--> Check that the GROUPS codes match the legend above.\n")
        if arr.shape != (len(lat_ref) * BLOCK, len(lon_ref) * BLOCK):
            sys.exit(f"{f}: shape {arr.shape} does not match the NDVI grid x {BLOCK}. "
                     "The subset edges are probably offset by one pixel; send me this message.")
        res = aggregate_fractions(arr)
        for g, a in res.items():
            fr[(g, year)] = a
        tot = {g: float(res[g].mean()) for g in res}
        print(year, " ".join(f"{g}={v:.3f}" for g, v in tot.items()))

    out = xr.Dataset(coords={"lat": lat_ref, "lon": lon_ref})
    for (g, y), a in fr.items():
        out[f"frac_{g}_{y}"] = (("lat", "lon"), a)
    out.to_netcdf("lc_fractions_005deg.nc")
    print("wrote lc_fractions_005deg.nc")

    # check map
    import matplotlib.pyplot as plt
    from mpl_toolkits.basemap import Basemap
    years = sorted({y for _, y in fr})
    y0, y1 = years[0], years[-1]
    lons2, lats2 = np.meshgrid(lon_ref, lat_ref)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for row, g in enumerate(["crop_irrigated", "crop_rainfed"]):
        for col, (title, data, cmap, vmin, vmax) in enumerate([
                (f"{g} {y0}", fr[(g, y0)], "YlGn", 0, 1),
                (f"{g} {y1}", fr[(g, y1)], "YlGn", 0, 1),
                (f"change {y1}-{y0}", fr[(g, y1)] - fr[(g, y0)], "BrBG", -0.5, 0.5)]):
            ax = axes[row, col]
            m = Basemap(projection="cyl", llcrnrlon=lon_ref.min(), urcrnrlon=lon_ref.max(),
                        llcrnrlat=lat_ref.min(), urcrnrlat=lat_ref.max(), resolution="i", ax=ax)
            im = m.pcolormesh(lons2, lats2, data, cmap=cmap, vmin=vmin, vmax=vmax,
                              latlon=True, shading="auto")
            m.drawcoastlines(linewidth=0.4)
            m.drawcountries(linewidth=0.3)
            ax.set_title(title, fontsize=10)
            fig.colorbar(im, ax=ax, shrink=.7)
    fig.savefig("lc_check_maps.png", dpi=150, bbox_inches="tight")
    print("wrote lc_check_maps.png")


if __name__ == "__main__":
    main()
