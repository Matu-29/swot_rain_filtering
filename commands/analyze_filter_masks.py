#!/usr/bin/env python3
"""
How many SWOT L3 pixels each rain filter removes, and where, from the masks
already stored in the rain-filtered files (no filtering is re-run).

Every finite ``swh_karin`` pixel gets exactly one category:

    kept    fine_scale_filter_mask == 0
    imerg   bulldozer_mask == 1                      (IMERG > 0.1 mm/h)
    hs40    not imerg, Hs > untrustable_hs           (Hs > 40 m cut)
    mad     not imerg, fine == 1, Hs > 1.5 m         (MAD outlier OR island: cannot be told apart)
    island  not imerg, fine == 1, Hs <= 1.5 m        (always an island: the MAD test needs Hs > 1.5 m)

``fine_scale_filter_mask`` is cumulative (it also contains the bulldozer pixels),
hence the order above. Hs = 0 pixels are valid and kept as a separate flag
(``hs_zero`` dimension) so that every percentage can be recomputed without them.

Accumulators (counts, summed over the files of one month):

    A  count_total   (month, direction, category, hs_zero)
    B  count_map     (category, hs_zero, lat, lon)            global, --grid-res (1°)
    C  count_col     (direction, category, hs_zero, column)   across-track profile
    D  count_hs      (category, hs_bin)                       Hs histogram
    E  count_rain    (category, rain_bin)                     IMERG rain-rate classes
    F  count_lat     (month, direction, category, lat)        zonal profile
    G  count_<region>(category, hs_zero, lat_<region>, lon_<region>)  --regional-res (1/4°)

Direction (ascending / descending) is read from the latitude along the lines.

Writes ``mask_stats_YYYY_MM.nc`` (accumulators) and ``mask_stats_files_YYYY_MM.csv``
(one row per file, with consistency checks that must be 0).

Example::

    python commands/analyze_filter_masks.py --month 2025-06 --n-workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

FILTERED_ROOT = Path("/scale/project/wave/WW3/PROJECT/AMPHITRITE/SWOT_RAIN_FILTERED/L3")
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "mask_stats"

CATEGORIES = ("kept", "imerg", "mad", "island", "hs40")
KEPT, IMERG, MAD, ISLAND, HS40 = range(len(CATEGORIES))
DIRECTIONS = ("ascending", "descending")
MAD_HS_MIN = 1.5  # m, Hs threshold of the MAD test (swot_tools.format_ds_swot)
N_COLUMNS = 69

HS_EDGES = np.r_[np.arange(0.0, 15.0 + 1e-9, 0.25), np.inf]  # last bin: Hs >= 15 m (negative Hs -> first bin)
RAIN_BINS = ("nan", "0", "0-0.1", "0.1-0.5", "0.5-1", "1-5", ">5")
RAIN_EDGES = np.array([0.0, 0.1, 0.5, 1.0, 5.0])  # mm/h, upper-inclusive (bulldozer: rain > 0.1)

REGIONS = {  # lat_min, lat_max, lon_min, lon_max
    "gulf_stream": (26.0, 46.0, -80.0, -40.0),
    "agulhas": (-45.0, -25.0, 0.0, 40.0),
    "kuroshio": (30.0, 40.0, 140.0, 150.0),
}


def _sparse_count(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unique flat indices, counts) — small to send back from a worker."""
    return np.unique(idx, return_counts=True)


def _grid_index(lat, lon, box, res):
    """Flat cell index on a regular grid over ``box``; -1 outside."""
    la0, la1, lo0, lo1 = box
    nlat, nlon = int(round((la1 - la0) / res)), int(round((lo1 - lo0) / res))
    i = np.floor((lat - la0) / res).astype(np.int64)
    j = np.floor((lon - lo0) / res).astype(np.int64)
    ok = (i >= 0) & (i < nlat) & (j >= 0) & (j < nlon)
    return np.where(ok, i * nlon + j, -1), nlat, nlon


def classify(hs, bull, fine, untrustable_hs):
    """Category per pixel (-1 = no valid Hs) and consistency-check counts."""
    valid = np.isfinite(hs)
    is_bull, is_fine = bull == 1, fine == 1
    cat = np.full(hs.shape, -1, dtype=np.int8)
    cat[valid & ~is_fine] = KEPT
    cat[valid & is_fine & (hs <= MAD_HS_MIN)] = ISLAND
    cat[valid & is_fine & (hs > MAD_HS_MIN)] = MAD
    cat[valid & (hs > untrustable_hs)] = HS40
    cat[valid & is_bull] = IMERG
    checks = {
        "check_bull_not_fine": int((valid & is_bull & ~is_fine).sum()),     # must be 0
        "check_hs40_not_fine": int((valid & (hs > untrustable_hs) & ~is_fine).sum()),  # must be 0
    }
    return cat, checks


def rain_class(rain):
    """Index into RAIN_BINS."""
    k = np.searchsorted(RAIN_EDGES, rain, side="left") + 1  # (0,0.1] -> 2, ..., >5 -> 6
    k = np.where(rain <= 0, 1, k)
    return np.where(np.isfinite(rain), k, 0)


def analyze_file(job: tuple[str, float, float, float]) -> dict:
    path, untrustable_hs, grid_res, regional_res = job
    path = Path(path)
    parts = path.stem.split("_")  # SWOT_L3_LR_WIND_WAVE_<cyc>_<pass>_<t0>_<t1>_v3.0
    row = {"file": path.name, "cycle": int(parts[5]), "pass": int(parts[6]),
           "date": pd.Timestamp(parts[7]).strftime("%Y-%m-%d"), "error": ""}
    try:
        with xr.open_dataset(path) as ds:
            hs = ds.swh_karin.values.astype(float)
            bull = ds.bulldozer_mask.values
            fine = ds.fine_scale_filter_mask.values
            rain = ds.IMERG_rain_rate.values.astype(float)
            lat = ds.latitude.values.astype(float)
            lon = ((ds.longitude.values.astype(float) + 180.0) % 360.0) - 180.0
    except Exception as exc:  # corrupted file: report and go on
        row["error"] = f"{type(exc).__name__}: {exc}"
        return {"row": row}

    cat, checks = classify(hs, bull, fine, untrustable_hs)
    row.update(checks)

    # direction from the latitude of the swath centre, first vs last valid line
    lat_c = np.nanmean(lat, axis=1)
    lat_c = lat_c[np.isfinite(lat_c)]
    direction = 0 if lat_c.size < 2 or lat_c[-1] >= lat_c[0] else 1
    row["direction"] = DIRECTIONS[direction]

    sel = cat >= 0
    c = cat[sel].astype(np.int64)
    z = (hs[sel] == 0).astype(np.int64)
    la, lo, h, r = lat[sel], lon[sel], hs[sel], rain[sel]
    col = np.broadcast_to(np.arange(hs.shape[1]), hs.shape)[sel]
    ncat = len(CATEGORIES)

    counts = np.bincount(c, minlength=ncat)
    for k, name in enumerate(CATEGORIES):
        row[f"n_{name}"] = int(counts[k])
    row["n_valid"] = int(sel.sum())
    row["n_hs_zero"] = int(z.sum())
    row["n_imerg_nan"] = int((~np.isfinite(r)).sum())

    out = {"row": row, "direction": direction}
    out["total"] = np.bincount(c * 2 + z, minlength=ncat * 2).reshape(ncat, 2)
    out["col"] = np.bincount((c * 2 + z) * N_COLUMNS + col, minlength=ncat * 2 * N_COLUMNS).reshape(ncat, 2, N_COLUMNS)
    hs_bin = np.clip(np.searchsorted(HS_EDGES, h, side="right") - 1, 0, len(HS_EDGES) - 2)
    out["hs"] = np.bincount(c * (len(HS_EDGES) - 1) + hs_bin, minlength=ncat * (len(HS_EDGES) - 1)).reshape(ncat, -1)
    out["rain"] = np.bincount(c * len(RAIN_BINS) + rain_class(r), minlength=ncat * len(RAIN_BINS)).reshape(ncat, -1)
    lat_bin = np.clip(np.floor(la + 90.0).astype(np.int64), 0, 179)
    out["lat"] = np.bincount(c * 180 + lat_bin, minlength=ncat * 180).reshape(ncat, 180)

    gidx, nlat, nlon = _grid_index(la, lo, (-90.0, 90.0, -180.0, 180.0), grid_res)
    ok = gidx >= 0
    out["map"] = _sparse_count(((c * 2 + z) * nlat * nlon + gidx)[ok])
    for name, box in REGIONS.items():
        gidx, nlat, nlon = _grid_index(la, lo, box, regional_res)
        ok = gidx >= 0
        out[f"reg_{name}"] = _sparse_count(((c * 2 + z) * nlat * nlon + gidx)[ok])
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--month", required=True, help="YYYY-MM")
    p.add_argument("--root", type=Path, default=FILTERED_ROOT, help="Rain-filtered L3 root (YYYY/MM/ below)")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--untrustable-hs", type=float, default=40.0, help="Same value as the filtering run")
    p.add_argument("--grid-res", type=float, default=1.0, help="Global map resolution (deg)")
    p.add_argument("--regional-res", type=float, default=0.25, help="Regional map resolution (deg)")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--max-files", type=int, default=None, help="Only the first N files (tests)")
    args = p.parse_args(argv)

    year, month = args.month.split("-")
    files = sorted((args.root / year / month).glob("SWOT_L3_LR_WIND_WAVE_[0-9]*.nc"))[: args.max_files]
    print(f"{len(files)} files in {args.root / year / month}", flush=True)
    if not files:
        return 1

    ncat, ncol, nhs, nrain = len(CATEGORIES), N_COLUMNS, len(HS_EDGES) - 1, len(RAIN_BINS)
    total = np.zeros((2, ncat, 2), np.int64)
    col = np.zeros((2, ncat, 2, ncol), np.int64)
    hs = np.zeros((ncat, nhs), np.int64)
    rain = np.zeros((ncat, nrain), np.int64)
    latp = np.zeros((2, ncat, 180), np.int64)
    _, gnlat, gnlon = _grid_index(np.zeros(1), np.zeros(1), (-90.0, 90.0, -180.0, 180.0), args.grid_res)
    gmap = np.zeros(ncat * 2 * gnlat * gnlon, np.int64)
    reg_shape = {n: _grid_index(np.zeros(1), np.zeros(1), b, args.regional_res)[1:] for n, b in REGIONS.items()}
    regs = {n: np.zeros(ncat * 2 * s[0] * s[1], np.int64) for n, s in reg_shape.items()}
    rows = []

    jobs = [(str(f), args.untrustable_hs, args.grid_res, args.regional_res) for f in files]
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        for k, res in enumerate(pool.map(analyze_file, jobs, chunksize=4), 1):
            rows.append(res["row"])
            if k % 100 == 0:
                print(f"[{k}/{len(files)}]", flush=True)
            if res["row"]["error"]:
                print(f"[ERROR] {res['row']['file']}: {res['row']['error']}", flush=True)
                continue
            d = res["direction"]
            total[d] += res["total"]
            col[d] += res["col"]
            hs += res["hs"]
            rain += res["rain"]
            latp[d] += res["lat"]
            np.add.at(gmap, res["map"][0], res["map"][1])
            for n in REGIONS:
                np.add.at(regs[n], res[f"reg_{n}"][0], res[f"reg_{n}"][1])

    def centres(lo, hi, res):
        return lo + res * (np.arange(int(round((hi - lo) / res))) + 0.5)

    ds = xr.Dataset(
        {
            "count_total": (("month", "direction", "category", "hs_zero"), total[None]),
            "count_map": (("category", "hs_zero", "lat", "lon"), gmap.reshape(ncat, 2, gnlat, gnlon)),
            "count_col": (("direction", "category", "hs_zero", "column"), col),
            "count_hs": (("category", "hs_bin"), hs),
            "count_rain": (("category", "rain_bin"), rain),
            "count_lat": (("month", "direction", "category", "lat_band"), latp[None]),
        },
        coords={
            "month": [pd.Timestamp(f"{year}-{month}-01")],
            "direction": list(DIRECTIONS),
            "category": list(CATEGORIES),
            "hs_zero": [False, True],
            "lat": centres(-90.0, 90.0, args.grid_res),
            "lon": centres(-180.0, 180.0, args.grid_res),
            "column": np.arange(ncol),
            "hs_bin": HS_EDGES[:-1],
            "rain_bin": list(RAIN_BINS),
            "lat_band": np.arange(-89.5, 90.0, 1.0),
        },
        attrs={
            "source": str(args.root),
            "untrustable_hs": args.untrustable_hs,
            "mad_hs_min": MAD_HS_MIN,
            "n_files": len(files),
            "n_errors": sum(bool(r["error"]) for r in rows),
            "hs_bin": "left edge (m), last bin open",
            "rain_bin": "IMERG rain rate classes (mm/h), upper-inclusive; nan = no IMERG value",
        },
    )
    for n, (la0, la1, lo0, lo1) in REGIONS.items():
        nlat, nlon = reg_shape[n]
        ds = ds.assign_coords({f"lat_{n}": centres(la0, la1, args.regional_res),
                               f"lon_{n}": centres(lo0, lo1, args.regional_res)})
        ds[f"count_{n}"] = (("category", "hs_zero", f"lat_{n}", f"lon_{n}"), regs[n].reshape(ncat, 2, nlat, nlon))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    nc = args.out_dir / f"mask_stats_{year}_{month}.nc"
    csv = args.out_dir / f"mask_stats_files_{year}_{month}.csv"
    ds.to_netcdf(nc, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)

    t = total.sum(axis=(0, 2))
    valid = t.sum()
    print("Category shares (% of valid): " + ", ".join(f"{n} {100 * t[k] / max(valid, 1):.2f}" for k, n in enumerate(CATEGORIES)))
    for chk in ("check_bull_not_fine", "check_hs40_not_fine"):
        if chk in df and df[chk].fillna(0).sum() > 0:
            print(f"[WARN] {chk}: {int(df[chk].sum())} pixels in {int((df[chk] > 0).sum())} files")
    print(f"Saved {nc}\nSaved {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
