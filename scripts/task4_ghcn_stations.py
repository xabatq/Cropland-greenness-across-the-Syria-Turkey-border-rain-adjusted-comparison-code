"""
Step 4: GHCN-Daily precipitation stations in the region (Iran, Iraq, Syria, Turkey, Caucasus) and their temporal coverage

Two commands:
  inventory : downloads ghcnd-stations.txt and ghcnd-inventory.txt (about 40 MB) and prints the list of
              stations with PRCP, with first and last year, and a summary by country.
  fetch     : downloads the .dly files of stations with data up to 2015 or later and, for each station and year,
              counts the days with precipitation data (to show the collapse of the Syrian/Iraqi network) and
              writes the wet-season (October-April) precipitation total for complete years.
Usage:
    python task4_ghcn_stations.py inventory
    python task4_ghcn_stations.py fetch
Output (folder ghcn_out): stations_prcp.csv, country_summary.csv, coverage_by_year.csv, wet_season_totals.csv
Note: the country code in the GHCN station ID is of the FIPS type: SY Syria, IZ Iraq, TU Turkey, IR Iran, GG Georgia,
AM Armenia, AJ Azerbaijan. The folder ghcn_out/raw is created if it does not exist. Values carrying a quality flag are recorded as missing.
"""
import os
import sys
import urllib.request

BASE = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
OUT = "ghcn_out"
RAW = os.path.join(OUT, "raw")
COUNTRIES = {"SY": "Syria", "IZ": "Iraq", "TU": "Turkey", "IR": "Iran", "GG": "Georgia", "AM": "Armenia", "AJ": "Azerbaijan"}
BOX = (24.0, 24.0, 66.0, 46.0)  # W, S, E, N


def get(name, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    urllib.request.urlretrieve(BASE + name, dst)
    return dst


def parse_stations(path):
    st = {}
    with open(path, encoding="latin-1") as f:
        for ln in f:
            st[ln[0:11]] = (float(ln[12:20]), float(ln[21:30]), ln[41:71].strip())
    return st


def parse_inventory(path):
    inv = {}
    with open(path) as f:
        for ln in f:
            if ln[31:35] == "PRCP":
                inv[ln[0:11]] = (int(ln[36:40]), int(ln[41:45]))
    return inv


def parse_dly_prcp(lines):
    """-> {(year, month): [31 values in mm or None]} from the .dly lines for PRCP; a value with a quality flag becomes None"""
    out = {}
    for ln in lines:
        if ln[17:21] != "PRCP":
            continue
        y, m = int(ln[11:15]), int(ln[15:17])
        vals = []
        for d in range(31):
            s = 21 + 8 * d
            v, q = int(ln[s:s + 5]), ln[s + 6:s + 7]
            vals.append(None if (v == -9999 or q.strip()) else v / 10.0)
        out[(y, m)] = vals
    return out


def inventory():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    st = parse_stations(get("ghcnd-stations.txt", os.path.join(RAW, "ghcnd-stations.txt")))
    inv = parse_inventory(get("ghcnd-inventory.txt", os.path.join(RAW, "ghcnd-inventory.txt")))
    rows = []
    for sid, (a, b) in inv.items():
        lat, lon, name = st[sid]
        in_box = BOX[0] <= lon <= BOX[2] and BOX[1] <= lat <= BOX[3]
        if sid[:2] in COUNTRIES or in_box:
            rows.append(dict(id=sid, country=sid[:2], name=name, lat=lat, lon=lon, first=a, last=b))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "stations_prcp.csv"), index=False)
    g = df[df.country.isin(COUNTRIES)].groupby("country")
    summ = pd.DataFrame({
        "stations_with_PRCP": g.size(),
        "first<=2000 & last>=2020": g.apply(lambda x: int(((x["first"] <= 2000) & (x["last"] >= 2020)).sum())),
        "last>=2015": g.apply(lambda x: int((x["last"] >= 2015).sum())),
        "last>=2024": g.apply(lambda x: int((x["last"] >= 2024).sum())),
        "last<2011": g.apply(lambda x: int((x["last"] < 2011).sum())),
    })
    summ.index = [f"{c} ({COUNTRIES[c]})" for c in summ.index]
    summ.to_csv(os.path.join(OUT, "country_summary.csv"))
    print(summ.to_string())
    print("\nSyria/Iraq/NE-Turkey stations with last year >= 2015:")
    sel = df[(df.country.isin(["SY", "IZ"])) & (df["last"] >= 2015)]
    print(sel.to_string(index=False) if len(sel) else "(none)")
    print("\nNote: first/last give only the range, not continuity; for continuity run: fetch")


def fetch():
    import pandas as pd
    df = pd.read_csv(os.path.join(OUT, "stations_prcp.csv"))
    df = df[df.country.isin(COUNTRIES) & (df["last"] >= 2015) & (df["first"] <= 2010)]
    print(len(df), "stations to download (PRCP last>=2015, first<=2010)")
    cov, wet = [], []
    for k, r in enumerate(df.itertuples()):
        try:
            p = get(f"all/{r.id}.dly", os.path.join(RAW, r.id + ".dly"))
        except Exception as e:
            print("failed", r.id, e)
            continue
        with open(p) as f:
            data = parse_dly_prcp(f.readlines())
        years = sorted({y for y, _ in data})
        for y in years:
            n = sum(sum(v is not None for v in data.get((y, m), [])) for m in range(1, 13))
            cov.append(dict(id=r.id, country=r.country, name=r.name, year=y, days_with_data=n))
        for y in range(2001, 2026):
            ms = [(y - 1, m) for m in (10, 11, 12)] + [(y, m) for m in (1, 2, 3, 4)]
            tot, nd, ndays = 0.0, 0, 0
            for ym in ms:
                dim = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][ym[1] - 1] + (1 if ym[1] == 2 and ym[0] % 4 == 0 else 0)
                v = [x for x in data.get(ym, [])[:dim] if x is not None]
                tot += sum(v)
                nd += len(v)
                ndays += dim
            if ndays and nd / ndays >= 0.9:
                wet.append(dict(id=r.id, country=r.country, name=r.name, lat=r.lat, lon=r.lon, wet_year=y, precip_mm=round(tot, 1)))
        if (k + 1) % 20 == 0:
            print(k + 1, "done")
    pd.DataFrame(cov).to_csv(os.path.join(OUT, "coverage_by_year.csv"), index=False)
    w = pd.DataFrame(wet)
    w.to_csv(os.path.join(OUT, "wet_season_totals.csv"), index=False)
    c = pd.DataFrame(cov)
    c = c[c.days_with_data >= 300]
    piv = c.groupby(["country", "year"]).size().unstack(0).fillna(0).astype(int)
    print("\nnumber of stations with >=300 days of PRCP per year:")
    print(piv.loc[2000:].to_string())
    print("\nwet-season totals (>=90% days available) written for", w["id"].nunique() if len(w) else 0, "stations")


if __name__ == "__main__":
    cmds = {"inventory": inventory, "fetch": fetch}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python task4_ghcn_stations.py {inventory|fetch}")
    cmds[sys.argv[1]]()
