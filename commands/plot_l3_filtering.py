#!/usr/bin/env python3
"""
Plot KaRIn SWH before / after rain filtering for SWOT L3 WindWave passes.

Left panel : L3 unfiltered swh_karin (``swh2d`` group of the original L3 file).
Right panel: same field where ``bulldozer_mask == 0`` and ``fine_scale_filter_mask == 0``
             (rain-filtered output of run_filter.py --l3).

One figure per pass crossing the region, plus one composite figure with every
pass of the period (later passes are drawn on top of earlier ones where they overlap).

Example::

    python commands/plot_l3_filtering.py
    python commands/plot_l3_filtering.py --start-date 2024-12-04 --end-date 2024-12-19 \\
        --bbox -45 -25 5 40 --out-dir outputs/figures/agulhas
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = Path("/scale/project/wave/WW3/PROJECT/SWOT/WindWave-L3")
FILTERED_ROOT = Path("/scale/project/wave/WW3/PROJECT/AMPHITRITE/SWOT_RAIN_FILTERED/L3_test")

# Agulhas: (lat_min, lat_max, lon_min, lon_max)
AGULHAS_BBOX = (-45.0, -25.0, 5.0, 40.0)

# SWOT_L3_LR_WIND_WAVE_<cycle>_<pass>_<start>_<end>_v3.0.nc
_L3_NAME_RE = re.compile(
    r"SWOT_L3_LR_WIND_WAVE_(\d{3})_(\d{3})_(\d{8}T\d{6})_(\d{8}T\d{6})_"
)

LAND = cfeature.NaturalEarthFeature("physical", "land", "10m", facecolor="lightgrey", edgecolor="none")
COAST = cfeature.NaturalEarthFeature("physical", "coastline", "10m", facecolor="none", edgecolor="black")


def parse_l3_name(path: Path) -> tuple[str, str, datetime] | None:
    """Return (cycle, pass, start time) from an L3 filename."""
    m = _L3_NAME_RE.search(path.name)
    if not m:
        return None
    return m.group(1), m.group(2), datetime.strptime(m.group(3), "%Y%m%dT%H%M%S")


def list_filtered_files(root: Path, start: datetime, end: datetime) -> list[Path]:
    """Filtered L3 files whose pass start time is in [start, end] (whole days)."""
    files = []
    for path in sorted(root.glob("SWOT_L3_LR_WIND_WAVE_[0-9]*.nc")):
        info = parse_l3_name(path)
        if info is not None and start <= info[2].replace(hour=0, minute=0, second=0) <= end:
            files.append(path)
    return files


def lon_to_180(lon: np.ndarray) -> np.ndarray:
    return (lon + 180.0) % 360.0 - 180.0


def lines_in_bbox(lat: np.ndarray, lon: np.ndarray, bbox, halo: int = 2) -> slice | None:
    """Along-track line range (axis 0) with at least one pixel inside ``bbox``."""
    la0, la1, lo0, lo1 = bbox
    inside = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
    lines = np.flatnonzero(inside.any(axis=1))
    if lines.size == 0:
        return None
    return slice(max(int(lines[0]) - halo, 0), min(int(lines[-1]) + halo + 1, lat.shape[0]))


def load_pass(filtered_path: Path, raw_root: Path, bbox) -> dict | None:
    """Raw and filtered SWH of one pass, cropped to the lines crossing ``bbox``."""
    cycle, _, _ = parse_l3_name(filtered_path)
    raw_path = raw_root / f"cycle_{cycle}" / filtered_path.name
    if not raw_path.is_file():
        print(f"[WARN] raw L3 file not found: {raw_path}")
        return None

    with xr.open_dataset(filtered_path) as ds_f:
        lat = ds_f.latitude.values
        lon = lon_to_180(ds_f.longitude.values)
        sl = lines_in_bbox(lat, lon, bbox)
        if sl is None:
            return None
        hs_f = ds_f.swh_karin.values[sl]
        good = (ds_f.bulldozer_mask.values[sl] == 0) & (ds_f.fine_scale_filter_mask.values[sl] == 0)
        hs_f = np.where(good, hs_f, np.nan)

    # Same swath grid as the filtered file (run_filter.py keeps every line)
    with xr.open_dataset(raw_path, group="swh2d") as ds_r:
        hs_r = ds_r.swh_karin.values[sl]

    return {"lat": lat[sl], "lon": lon[sl], "hs_raw": hs_r, "hs_filt": hs_f}


def make_axes(bbox, title: str):
    la0, la1, lo0, lo1 = bbox
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5.2), subplot_kw={"projection": ccrs.PlateCarree()},
        constrained_layout=True,
    )
    for ax, sub in zip(axes, ("L3 unfiltered", "L3 rain-filtered")):
        ax.set_extent([lo0, lo1, la0, la1], crs=ccrs.PlateCarree())
        ax.add_feature(LAND, zorder=3)
        ax.add_feature(COAST, linewidth=0.6, zorder=4)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        ax.set_title(sub, fontsize=13)
    fig.suptitle(title, fontsize=14)
    return fig, axes


def draw_pass(axes, p: dict, vmin: float, vmax: float):
    im = None
    for ax, key in zip(axes, ("hs_raw", "hs_filt")):
        im = ax.pcolormesh(
            p["lon"], p["lat"], np.ma.masked_invalid(p[key]),
            cmap="jet", vmin=vmin, vmax=vmax, shading="auto",
            transform=ccrs.PlateCarree(), zorder=2,
        )
    return im


def finish(fig, axes, im, out: Path):
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.5, pad=0.02, extend="max")
    cb.set_label("KaRIn SWH [m]")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-root", type=Path, default=RAW_ROOT, help="Original L3 root (cycle_XXX/ subfolders)")
    p.add_argument("--filtered-root", type=Path, default=FILTERED_ROOT, help="Rain-filtered L3 folder")
    p.add_argument("--start-date", default="2024-12-04", help="YYYY-MM-DD (pass start, inclusive)")
    p.add_argument("--end-date", default="2024-12-19", help="YYYY-MM-DD (pass start, inclusive)")
    p.add_argument("--bbox", type=float, nargs=4, default=AGULHAS_BBOX,
                   metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    p.add_argument("--region-name", default="Agulhas")
    p.add_argument("--vmin", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=8.0)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Default: outputs/figures/l3_filtering_<region>_<start>_<end>")
    p.add_argument("--no-per-pass", action="store_true", help="Only draw the composite figure")
    p.add_argument("--max-passes", type=int, default=None, help="Stop after N passes (quick look)")
    args = p.parse_args(argv)

    start = datetime.strptime(args.start_date, "%Y-%m-%d")
    end = datetime.strptime(args.end_date, "%Y-%m-%d")
    bbox = tuple(args.bbox)
    tag = f"{args.region_name.lower()}_{start:%Y%m%d}_{end:%Y%m%d}"
    out_dir = args.out_dir or _REPO_ROOT / "outputs" / "figures" / f"l3_filtering_{tag}"

    files = list_filtered_files(args.filtered_root, start, end)
    print(f"{len(files)} filtered file(s) between {args.start_date} and {args.end_date}")

    passes = []
    for path in files:
        data = load_pass(path, args.raw_root, bbox)
        if data is None:
            continue
        cycle, n_pass, t0 = parse_l3_name(path)
        data.update(cycle=cycle, n_pass=n_pass, t0=t0)
        passes.append(data)
        if args.max_passes is not None and len(passes) >= args.max_passes:
            break
    print(f"{len(passes)} pass(es) cross {args.region_name} {bbox}")
    if not passes:
        return 1

    # One figure per pass
    if not args.no_per_pass:
        for d in passes:
            title = (f"{args.region_name} — SWOT KaRIn L3 SWH — cycle {d['cycle']} pass {d['n_pass']} "
                     f"— {d['t0']:%Y-%m-%d %H:%M} UTC")
            fig, axes = make_axes(bbox, title)
            im = draw_pass(axes, d, args.vmin, args.vmax)
            finish(fig, axes, im, out_dir / f"c{d['cycle']}_p{d['n_pass']}_{d['t0']:%Y%m%dT%H%M}.png")

    # All passes of the period on one figure
    title = (f"{args.region_name} — SWOT KaRIn L3 SWH — {len(passes)} passes "
             f"{args.start_date} → {args.end_date}")
    fig, axes = make_axes(bbox, title)
    im = None
    for d in passes:
        im = draw_pass(axes, d, args.vmin, args.vmax)
    finish(fig, axes, im, out_dir / f"composite_{tag}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
