#!/usr/bin/env python3
"""
Audit rain-filtered SWOT L3 outputs (written by run_filter.py --l3).

For each output file, compare with its original L3 input and flag anything
suspicious:

- grid / values not matching the input (misalignment, wrong group);
- whole pass, or one whole swath side, masked by the filter (geometry bugs);
- unusually large removed fraction;
- IMERG rain rate missing (NaN) over the swath;
- optionally, the bulldozer and fine-scale fractions of the same cycle/pass in
  the rain-filtered L2 outputs (same IMERG, so the bulldozer fraction should be
  very close).

Writes one CSV row per file and prints a summary with the worst cases.

Example::

    python commands/check_filter_outputs.py \\
        --output-dir /scratch/ilarroch/SWOT_RAIN_FILTERED/L3_pilot_2025 \\
        --l2-root /scale/project/wave/WW3/PROJECT/AMPHITRITE/SWOT_RAIN_FILTERED/2025 \\
        --csv outputs/checks/l3_pilot_2025_outputs.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

RAW_ROOT = Path("/scale/project/wave/WW3/PROJECT/SWOT/WindWave-L3")
MIN_BAND_PIXELS = 1000  # a swath side with fewer valid pixels is not checked


def _fractions(path: Path, valid_extra=None) -> tuple[float, float]:
    """(bulldozer, fine-scale) masked fractions over finite swh_karin pixels."""
    with xr.open_dataset(path) as ds:
        hs = ds.swh_karin.values
        valid = np.isfinite(hs)
        if valid_extra is not None and valid_extra in ds:
            valid &= ds[valid_extra].values == 0
        if not valid.any():
            return np.nan, np.nan
        bull = float(ds.bulldozer_mask.values[valid].mean()) if "bulldozer_mask" in ds else np.nan
        fine = float(ds.fine_scale_filter_mask.values[valid].mean()) if "fine_scale_filter_mask" in ds else np.nan
    return bull, fine


def check_output(args: tuple[str, str, str | None]) -> dict:
    out_str, raw_root, l2_str = args
    from swot_rain_filtering.swot_tools import find_swath_bands

    out = Path(out_str)
    parts = out.name.split("_")
    row = {"file": out.name, "cycle": parts[5], "pass": parts[6], "error": ""}
    raw = Path(raw_root) / f"cycle_{parts[5]}" / out.name
    try:
        with xr.open_dataset(raw, group="swh2d") as r:
            hs_raw = r.swh_karin.values.astype(float)
        with xr.open_dataset(out) as o:
            missing = [v for v in ("swh_karin", "IMERG_rain_rate", "bulldozer_mask", "fine_scale_filter_mask")
                       if v not in o]
            if missing:
                row["error"] = f"missing {missing}"
                return row
            hs_out = o.swh_karin.values.astype(float)
            bull = o.bulldozer_mask.values
            fine = o.fine_scale_filter_mask.values
            rain = o.IMERG_rain_rate.values
    except Exception as exc:
        row["error"] = f"open: {type(exc).__name__}: {exc}"
        return row

    # same grid and same values as the input
    row["same_shape"] = hs_raw.shape == hs_out.shape
    if not row["same_shape"]:
        row["error"] = f"shape {hs_out.shape} != input {hs_raw.shape}"
        return row
    both = np.isfinite(hs_raw) & np.isfinite(hs_out)
    row["max_abs_diff_vs_input"] = float(np.max(np.abs(hs_raw[both] - hs_out[both]))) if both.any() else 0.0

    valid = np.isfinite(hs_raw)
    removed = (bull == 1) | (fine == 1)
    row["n_valid"] = int(valid.sum())
    row["bulldozer_frac"] = float(bull[valid].mean()) if valid.any() else np.nan
    row["removed_frac"] = float(removed[valid].mean()) if valid.any() else np.nan
    row["imerg_nan_frac"] = float(np.isnan(rain[valid]).mean()) if valid.any() else np.nan
    row["imerg_max"] = float(np.nanmax(rain)) if np.isfinite(rain).any() else np.nan

    # each swath side separately: one side fully wiped = geometry bug
    starts, ends = find_swath_bands(hs_raw)
    row["n_bands"] = len(starts)
    side_removed = []
    for s, e in zip(starts, ends):
        v = valid[:, s : e + 1]
        if v.sum() >= MIN_BAND_PIXELS:
            side_removed.append(float(removed[:, s : e + 1][v].mean()))
    row["side_removed_max"] = max(side_removed) if side_removed else np.nan
    row["side_removed_min"] = min(side_removed) if side_removed else np.nan

    # same cycle/pass in the L2 rain-filtered outputs
    if l2_str:
        l2 = Path(l2_str)
        row["l2_file"] = l2.name
        try:
            row["l2_bulldozer_frac"], row["l2_fine_frac"] = _fractions(l2, valid_extra="swh_karin_qual")
        except Exception as exc:  # a corrupted L2 file must not stop the L3 audit
            row["l2_error"] = f"{type(exc).__name__}: {exc}"
    return row


def index_l2(l2_root: Path) -> dict[tuple[str, str], Path]:
    """{(cycle, pass): path} for the L2 rain-filtered outputs (last version wins)."""
    idx = {}
    for p in sorted(l2_root.glob("**/SWOT_L2_LR_SSH_WindWave_*.nc")):
        parts = p.name.split("_")
        idx[(parts[5], parts[6])] = p
    return idx


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, required=True, help="Rain-filtered L3 folder")
    p.add_argument("--raw-root", type=Path, default=RAW_ROOT, help="Original L3 root (cycle_XXX/)")
    p.add_argument("--l2-root", type=Path, default=None, help="Rain-filtered L2 root, for comparison")
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--removed-warn", type=float, default=0.5, help="Flag passes with more removed")
    args = p.parse_args(argv)

    outs = sorted(args.output_dir.glob("**/SWOT_L3_LR_WIND_WAVE_[0-9]*.nc"))
    l2_idx = index_l2(args.l2_root) if args.l2_root else {}
    payloads = []
    for o in outs:
        parts = o.name.split("_")
        l2 = l2_idx.get((parts[5], parts[6]))
        payloads.append((str(o), str(args.raw_root), str(l2) if l2 else None))
    print(f"Checking {len(outs)} output file(s); {sum(p[2] is not None for p in payloads)} with an L2 match …",
          flush=True)

    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(check_output, payloads, chunksize=4)))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)

    def count(name, mask):
        n = int(mask.sum())
        print(f"{name:45s} {n:6d}" + ("   <-- check" if n else ""))
        return mask

    print(f"\n=== {len(df)} outputs — report: {args.csv}")
    count("unreadable / missing variables / bad shape", df["error"] != "")
    ok = df[df["error"] == ""]
    count("values differ from input L3", ok["max_abs_diff_vs_input"] > 1e-6)
    count("pass fully masked (> 99 %)", ok["removed_frac"] > 0.99)
    count("one swath side fully masked (> 99 %)", ok["side_removed_max"] > 0.99)
    count(f"removed fraction > {args.removed_warn:.0%}", ok["removed_frac"] > args.removed_warn)
    count("IMERG NaN on > 5 % of the swath", ok["imerg_nan_frac"] > 0.05)
    count("not exactly 2 swath bands", ok["n_bands"] != 2)

    print("\nremoved fraction  : " + "  ".join(
        f"p{int(q * 100)}={v:.3f}" for q, v in ok["removed_frac"].quantile([0.05, 0.5, 0.95]).items()))
    print("bulldozer fraction: " + "  ".join(
        f"p{int(q * 100)}={v:.3f}" for q, v in ok["bulldozer_frac"].quantile([0.05, 0.5, 0.95]).items()))

    if "l2_error" in df:
        bad_l2 = df.dropna(subset=["l2_error"])
        count("unreadable L2 rain-filtered file (comparison)", df["l2_error"].notna())
        for _, r in bad_l2.head(10).iterrows():
            print(f"    {r['l2_file']}: {r['l2_error'][:80]}")

    if "l2_bulldozer_frac" in ok and ok["l2_bulldozer_frac"].notna().any():
        m = ok.dropna(subset=["l2_bulldozer_frac"])
        d = (m["bulldozer_frac"] - m["l2_bulldozer_frac"]).abs()
        print(f"\nL2 comparison on {len(m)} passes:")
        print(f"  bulldozer |L3 - L2|   median={d.median():.4f}  p95={d.quantile(0.95):.4f}  max={d.max():.4f}")
        count("  bulldozer fraction differs from L2 by > 0.02", d > 0.02)
        print(f"  fine-scale removed    L3 median={m['removed_frac'].median():.3f}  "
              f"L2 median={m['l2_fine_frac'].median():.3f}  (L2: over swh_karin_qual == 0 pixels)")

    worst = ok.sort_values("removed_frac", ascending=False).head(8)
    print("\nHighest removed fractions:")
    for _, r in worst.iterrows():
        print(f"  {r['file']}  removed={r['removed_frac']:.3f}  bulldozer={r['bulldozer_frac']:.3f}  "
              f"side_max={r['side_removed_max']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
