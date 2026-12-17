#!/usr/bin/env python3
"""
Audit SWOT L3 WindWave input files before a large rain-filtering run.

Reads only the ``swh2d`` group of each file (no filtering, no output written) and
checks everything the filter assumes: readable file, expected variables and
dimensions, decodable time, two swath bands, plausible Hs, an IMERG file for the
pass mid-time, no duplicated cycle/pass.

Writes one CSV row per file plus a printed summary of every problem found.

Example::

    python commands/check_l3_inputs.py --start-date 2025-01-01 --end-date 2025-12-31 \\
        --csv outputs/checks/l3_inputs_2025.csv --workers 16
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from swot_rain_filtering.io import parse_swot_filename_times, select_swot_files_by_date  # noqa: E402

SWOT_ROOT = Path("/scale/project/wave/WW3/PROJECT/SWOT/WindWave-L3")
PATTERN = "cycle_*/SWOT_L3_LR_WIND_WAVE_[0-9]*.nc"
IMERG_ROOT = Path(
    "/reference/remote-sensing/public/precipitation/precipitation-rate/global/nasa/multisensor/gpm_3imerghhl/v7b"
)
N_PIXELS = 69
NADIR_GAP = slice(31, 38)  # columns between the two swaths


def check_file(args: tuple[str, str]) -> dict:
    """All checks for one file; never raises (errors go to the 'error' column)."""
    path_str, imerg_root = args
    from swot_rain_filtering import rain_tools as rt
    from swot_rain_filtering import swot_tools as st

    path = Path(path_str)
    parts = path.name.split("_")
    row = {"file": path.name, "cycle": parts[5], "pass": parts[6], "error": ""}
    t0, t1 = parse_swot_filename_times(path)
    try:
        with xr.open_dataset(path, group="swh2d") as ds:
            missing = [v for v in ("time", "latitude", "longitude", "swh_karin") if v not in ds.variables]
            if missing:
                row["error"] = f"missing variables {missing}"
                return row
            row["n_lines"] = int(ds.sizes.get("num_lines", -1))
            row["n_pixels"] = int(ds.sizes.get("num_pixels", -1))
            ds = st.decode_swot_time(ds)
            time = ds.time.values
            lat = ds.latitude.values
            lon = ds.longitude.values
            hs = ds.swh_karin.values.astype(float)
    except Exception as exc:  # unreadable / corrupted / no swh2d group
        row["error"] = f"open: {type(exc).__name__}: {exc}"
        return row

    # time
    tvalid = ~np.isnat(time)
    row["time_nat_frac"] = float(1 - tvalid.mean())
    if tvalid.any():
        tmin = pd.Timestamp(time[tvalid].min())
        tmax = pd.Timestamp(time[tvalid].max())
        row["time_min"] = tmin
        row["time_max"] = tmax
        row["time_monotonic"] = bool(np.all(np.diff(time[tvalid].astype("int64")) >= 0))
        # time vs filename (should agree within a few seconds)
        row["time_vs_name_s"] = float(abs((tmin - pd.Timestamp(t0).tz_localize(None)).total_seconds()))
        t_mid = (tmin + (tmax - tmin) / 2).tz_localize("UTC")
        row["imerg_found"] = rt.imerg_closest(t_mid, imerg_root=Path(imerg_root)) is not None
    else:
        row["imerg_found"] = False

    # geolocation
    row["latlon_nan_frac"] = float((~np.isfinite(lat) | ~np.isfinite(lon)).mean())
    row["lon_min"] = float(np.nanmin(lon)) if np.isfinite(lon).any() else np.nan
    row["lon_max"] = float(np.nanmax(lon)) if np.isfinite(lon).any() else np.nan

    # Hs content
    fin = np.isfinite(hs)
    row["hs_finite_frac"] = float(fin.mean())
    row["hs_zero_frac"] = float((hs[fin] == 0).mean()) if fin.any() else np.nan
    row["hs_neg_frac"] = float((hs[fin] < 0).mean()) if fin.any() else np.nan
    row["hs_gt12_frac"] = float((hs[fin] > 12).mean()) if fin.any() else np.nan
    row["hs_gt40_frac"] = float((hs[fin] > 40).mean()) if fin.any() else np.nan
    row["hs_median"] = float(np.nanmedian(hs)) if fin.any() else np.nan

    # swath geometry (what format_ds_swot relies on)
    starts, ends = st.find_swath_bands(hs)
    row["n_bands"] = len(starts)
    row["bands"] = ";".join(f"{s}-{e}" for s, e in zip(starts, ends))
    valid_cols = (fin & (hs != 0)).any(axis=0)
    row["data_in_col0"] = bool(valid_cols[0]) if hs.shape[1] else False
    row["data_in_last_col"] = bool(valid_cols[-1]) if hs.shape[1] else False
    row["nadir_gap_pixels"] = int((fin[:, NADIR_GAP] & (hs[:, NADIR_GAP] != 0)).sum())
    return row


PROBLEMS = {
    "unreadable / missing variables": lambda d: d["error"] != "",
    "num_pixels != 69": lambda d: d["n_pixels"].fillna(N_PIXELS) != N_PIXELS,
    "time has NaT": lambda d: d["time_nat_frac"].fillna(0) > 0,
    "time not monotonic": lambda d: d["time_monotonic"].fillna(True) == False,  # noqa: E712
    "time differs from filename by > 60 s": lambda d: d["time_vs_name_s"].fillna(0) > 60,
    "no IMERG file for the pass": lambda d: d["imerg_found"] == False,  # noqa: E712
    "lat/lon has NaN": lambda d: d["latlon_nan_frac"].fillna(0) > 0,
    "no valid Hs at all": lambda d: d["hs_finite_frac"].fillna(0) == 0,
    "negative Hs": lambda d: d["hs_neg_frac"].fillna(0) > 0,
    "not exactly 2 swath bands": lambda d: d["n_bands"].fillna(2) != 2,
    "data in column 0 or last column": lambda d: d["data_in_col0"].fillna(False) | d["data_in_last_col"].fillna(False),
    "stray pixels in nadir gap": lambda d: d["nadir_gap_pixels"].fillna(0) > 0,
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--swot-root", type=Path, default=SWOT_ROOT)
    p.add_argument("--pattern", default=PATTERN)
    p.add_argument("--imerg-root", type=Path, default=IMERG_ROOT)
    p.add_argument("--start-date", required=True)
    p.add_argument("--end-date", required=True)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--every", type=int, default=1, help="Check one file out of N (quick look)")
    args = p.parse_args(argv)

    files = sorted(args.swot_root.glob(args.pattern))
    files = select_swot_files_by_date(files, start_date=args.start_date, end_date=args.end_date)[:: args.every]
    print(f"Checking {len(files)} file(s) …", flush=True)

    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(check_file, [(str(f), str(args.imerg_root)) for f in files], chunksize=8))
    df = pd.DataFrame(rows)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)

    print(f"\n=== {len(df)} files — report: {args.csv}")
    dup = df.duplicated(["cycle", "pass"], keep=False)
    print(f"{'duplicated cycle/pass':40s} {int(dup.sum()):6d}")
    for name, test in PROBLEMS.items():
        n = int(test(df).sum())
        print(f"{name:40s} {n:6d}" + ("   <-- check" if n else ""))
    if "n_bands" in df:
        print("\nswath bands per file:", dict(Counter(df["n_bands"].dropna().astype(int))))
    for col in ("hs_zero_frac", "hs_gt12_frac", "hs_gt40_frac", "hs_finite_frac"):
        if col in df:
            q = df[col].quantile([0.5, 0.99]).round(4).tolist()
            print(f"{col:16s} median={q[0]}  p99={q[1]}  max={df[col].max():.4f}")
    errors = df[df["error"] != ""]
    for _, r in errors.head(10).iterrows():
        print("ERROR", r["file"], r["error"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
