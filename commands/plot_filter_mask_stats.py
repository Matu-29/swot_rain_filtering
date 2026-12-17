#!/usr/bin/env python3
"""
Merge the monthly outputs of ``analyze_filter_masks.py`` and plot where and how
much the IMERG bulldozer and the MAD fine-scale filter remove.

Two ways of expressing the removed fraction:

    (a) % of valid pixels                      imerg, mad, island, hs40 (and total)
    (b) % of what is left after IMERG          "MAD step" = mad + island (+ hs40 if --hs40-in-mad)

``mad`` = MAD outlier or island with Hs > 1.5 m, ``island`` = island with Hs <= 1.5 m.
``--no-hs-zero`` drops the Hs = 0 pixels from every count.

Outputs (``--fig-dir``): totals per month, global maps, regional maps (1/4°),
across-track profile, Hs and rain-rate dependence, latitude × month Hovmöller,
per-file histograms, and ``summary.csv``.

Example::

    python commands/plot_filter_mask_stats.py
    python commands/plot_filter_mask_stats.py --no-hs-zero --fig-dir outputs/figures/mask_stats_nozero
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
STATS_DIR = REPO / "outputs" / "mask_stats"
FIG_DIR = REPO / "outputs" / "figures" / "mask_stats"

REMOVED = ("imerg", "mad", "island", "hs40")
COLORS = {"imerg": "#1f77b4", "mad": "#d62728", "island": "#ff7f0e", "hs40": "#7f7f7f",
          "mad_step": "#9467bd", "total": "black", "kept": "#2ca02c"}
LABELS = {"imerg": "IMERG bulldozer", "mad": "MAD / island, Hs > 1.5 m", "island": "island, Hs ≤ 1.5 m",
          "hs40": "Hs > 40 m", "mad_step": "MAD step (mad + island)", "total": "total removed"}
FINE_LABEL = "MAD + remove_islands"
REGION_NAMES = {"gulf_stream": "Gulf Stream", "agulhas": "Agulhas", "kuroshio": "Kuroshio"}
LAND = cfeature.NaturalEarthFeature("physical", "land", "50m", facecolor="lightgrey", edgecolor="none")


# ----------------------------------------------------------------------------- loading
def merge(stats_dir: Path, pattern: str) -> tuple[xr.Dataset, pd.DataFrame]:
    """Sum the monthly accumulators (concatenate along ``month`` where present)."""
    files = sorted(stats_dir.glob(f"mask_stats_{pattern}.nc"))
    if not files:
        raise SystemExit(f"No mask_stats_{pattern}.nc in {stats_dir}")
    dss = [xr.load_dataset(f) for f in files]
    out = xr.Dataset(coords=dss[0].drop_dims("month").coords)
    for v in dss[0].data_vars:
        if "month" in dss[0][v].dims:
            out[v] = xr.concat([d[v] for d in dss], dim="month")
        else:
            out[v] = sum(d[v] for d in dss)
    out.attrs = dict(dss[0].attrs, n_files=sum(d.attrs["n_files"] for d in dss),
                     n_errors=sum(d.attrs["n_errors"] for d in dss))
    csvs = sorted(stats_dir.glob(f"mask_stats_files_{pattern}.csv"))
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True) if csvs else pd.DataFrame()
    print(f"Merged {len(files)} months, {out.attrs['n_files']} files ({out.attrs['n_errors']} errors)")
    return out, df


def collapse_zero(da: xr.DataArray, no_hs_zero: bool) -> xr.DataArray:
    if "hs_zero" not in da.dims:
        return da
    return da.sel(hs_zero=False) if no_hs_zero else da.sum("hs_zero")


def fractions(counts: xr.DataArray, hs40_in_mad: bool = False) -> dict[str, xr.DataArray]:
    """Removed fractions (%) for options (a) and (b) from counts with a ``category`` dim."""
    valid = counts.sum("category")
    c = {k: counts.sel(category=k) for k in counts.category.values}
    mad_step = c["mad"] + c["island"] + (c["hs40"] if hs40_in_mad else 0)
    after_imerg = valid - c["imerg"]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = {k: 100 * c[k] / valid for k in REMOVED}
        f["total"] = 100 * (valid - c["kept"]) / valid
        f["mad_step"] = 100 * mad_step / valid
        f["mad_step_b"] = 100 * mad_step / after_imerg
        f["mad_b"] = 100 * c["mad"] / after_imerg
        f["island_b"] = 100 * c["island"] / after_imerg
    f["valid"] = valid
    return f


# ----------------------------------------------------------------------------- figures
def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def summary_table(ds, no_hs_zero, hs40_in_mad, out: Path) -> pd.DataFrame:
    tot = collapse_zero(ds.count_total, no_hs_zero)
    rows = []
    for label, sel in [("all", tot.sum(("month", "direction"))),
                       ("ascending", tot.sel(direction="ascending").sum("month")),
                       ("descending", tot.sel(direction="descending").sum("month"))] + \
                      [(pd.Timestamp(m).strftime("%Y-%m"), tot.sel(month=m).sum("direction")) for m in tot.month.values]:
        f = fractions(sel, hs40_in_mad)
        rows.append({"subset": label, "n_valid": int(f["valid"]),
                     **{f"a_{k}_pct": float(f[k]) for k in (*REMOVED, "mad_step", "total")},
                     **{f"b_{k}_pct": float(f[f"{k}_b"]) for k in ("mad", "island", "mad_step")}})
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.3f")
    print(f"Saved {out}")
    print(df[df.subset.isin(["all", "ascending", "descending"])].to_string(index=False, float_format="%.2f"))
    return df


def results_table(ds, hs40_in_mad, out: Path) -> pd.DataFrame:
    """Global / ascending / descending / per-region results, with and without Hs = 0, in one table."""
    subsets = [("Global", ds.count_total.sum(("month", "direction"))),
               ("Global — ascending", ds.count_total.sel(direction="ascending").sum("month")),
               ("Global — descending", ds.count_total.sel(direction="descending").sum("month"))]
    for name, title in REGION_NAMES.items():
        da = ds[f"count_{name}"]
        subsets.append((title, da.sum((f"lat_{name}", f"lon_{name}"))))
    rows = []
    for no_zero in (False, True):
        for label, cnt in subsets:
            with_zero = cnt.sum(("category", "hs_zero"))
            f = fractions(collapse_zero(cnt, no_zero), hs40_in_mad)
            rows.append({
                "Hs = 0": "excluded" if no_zero else "included",
                "subset": label,
                "valid pixels": int(f["valid"]),
                "Hs = 0 (% valid)": float(100 * cnt.sel(hs_zero=True).sum() / with_zero) if not no_zero else 0.0,
                "(a) IMERG": float(f["imerg"]),
                "(a) MAD/island Hs>1.5": float(f["mad"]),
                "(a) island Hs<=1.5": float(f["island"]),
                "(a) MAD step": float(f["mad_step"]),
                "(a) Hs>40": float(f["hs40"]),
                "(a) total removed": float(f["total"]),
                "(b) MAD/island Hs>1.5": float(f["mad_b"]),
                "(b) island Hs<=1.5": float(f["island_b"]),
                "(b) MAD step": float(f["mad_step_b"]),
            })
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False, float_format="%.2f")
    lines = ["# SWOT L3 2025 — pixels removed by the rain filters", "",
             "(a) % of valid pixels — (b) % of pixels left after IMERG. "
             "MAD step = MAD/island Hs > 1.5 m + island Hs <= 1.5 m"
             + (" + Hs > 40 m" if hs40_in_mad else "") + ". Regions = boxes of the 1/4° maps.", ""]
    for variant, block in df.groupby("Hs = 0", sort=False):
        block = block.drop(columns="Hs = 0")
        lines += [f"## Hs = 0 pixels {variant}", "", "| " + " | ".join(block.columns) + " |",
                  "|" + "|".join(["---"] + ["---:"] * (block.shape[1] - 1)) + "|"]
        for _, r in block.iterrows():
            cells = [f"{v:,}" if isinstance(v, (int, np.integer)) else f"{v:.2f}" if isinstance(v, float) else str(v)
                     for v in r.values]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines))
    print(f"Saved {out.with_suffix('.csv')} and {out.with_suffix('.md')}")
    return df


def plot_totals(summary: pd.DataFrame, out: Path, suffix: str):
    m = summary[summary.subset.str.match(r"\d{4}-\d{2}")]
    x = np.arange(len(m))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True)
    bottom = np.zeros(len(m))
    # MAD outliers and remove_islands pixels cannot be told apart from the saved
    # masks, so they are drawn as one block.
    fine_a = (m["a_mad_pct"] + m["a_island_pct"]).values
    for vals, color, label in ((m["a_imerg_pct"].values, COLORS["imerg"], LABELS["imerg"]),
                               (fine_a, COLORS["mad"], FINE_LABEL),
                               (m["a_hs40_pct"].values, COLORS["hs40"], LABELS["hs40"])):
        axes[0].bar(x, vals, bottom=bottom, color=color, label=label)
        bottom += vals
    axes[0].set_title(f"(a) removed, % of valid pixels{suffix}")
    w = 0.4
    axes[1].bar(x - w / 2, m["b_mad_pct"] + m["b_island_pct"], w, color=COLORS["mad"], label=FINE_LABEL)
    axes[1].bar(x + w / 2, m["a_imerg_pct"], w, color=COLORS["imerg"], alpha=0.5, label="IMERG (% of valid, for reference)")
    axes[1].set_title(f"(b) MAD step, % of pixels left after IMERG{suffix}")
    for ax in axes:
        ax.set_xticks(x, [s[5:] for s in m.subset])
        ax.set_xlabel("month (2025)")
        ax.set_ylabel("%")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, out)


def _map_panel(ax, lon, lat, field, title, vmax, cmap="YlOrRd", extent=None, log=False):
    if extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    log = log and np.isfinite(field).any()  # empty panel (no cell above min_valid): linear scale
    norm = matplotlib.colors.LogNorm(vmin=max(1, np.nanmin(field)), vmax=max(2, np.nanmax(field))) if log else None
    pcm = ax.pcolormesh(lon, lat, field, cmap=cmap, shading="auto", transform=ccrs.PlateCarree(),
                        vmin=None if log else 0, vmax=None if log else vmax, norm=norm, rasterized=True)
    ax.add_feature(LAND, zorder=2)
    ax.coastlines(resolution="50m", linewidth=0.4, zorder=3)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 7}
    ax.set_title(title, fontsize=10)
    plt.colorbar(pcm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.08,
                 extend="neither" if log else "max", label="valid pixels" if log else "%")


def plot_maps(counts: xr.DataArray, lat_name, lon_name, out: Path, title: str, min_valid: int,
              hs40_in_mad: bool, extent=None, hs_zero_counts=None, pct_vmax=None):
    """``pct_vmax``: fixed upper colour limit (%) for every % panel; None = 99th percentile of each panel."""
    f = fractions(counts, hs40_in_mad)
    ok = f["valid"] >= min_valid
    lon, lat = counts[lon_name].values, counts[lat_name].values
    panels = [("valid", "valid pixels", None),
              ("imerg", "(a) IMERG bulldozer, % of valid", None),
              ("mad_step", "(a) MAD step (mad + island), % of valid", None),
              ("mad", "(a) MAD / island Hs > 1.5 m, % of valid", None),
              ("island", "(a) island Hs ≤ 1.5 m, % of valid", None),
              ("mad_step_b", "(b) MAD step, % of pixels left after IMERG", None)]
    if hs_zero_counts is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            f["hs0"] = 100 * hs_zero_counts / f["valid"]
        panels.append(("hs0", "Hs = 0, % of valid", None))
    ncols = 3 if extent is None else 2
    nrows = -(-len(panels) // ncols)
    if extent is None:
        size = (18, 3.6 * nrows)
    else:
        aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])
        size = (12, nrows * (6 * aspect + 1.3))
    fig, axes = plt.subplots(nrows, ncols, figsize=size, constrained_layout=True,
                             subplot_kw={"projection": ccrs.PlateCarree()}, squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax, (key, label, _) in zip(axes.ravel(), panels):
        field = np.where(ok, f[key].values, np.nan).astype(float)
        if key == "valid":
            field = np.where(field > 0, field, np.nan)
            _map_panel(ax, lon, lat, field, label, None, cmap="viridis", extent=extent, log=True)
        else:
            if pct_vmax is not None:
                vmax = pct_vmax
            else:
                vmax = float(np.nanpercentile(field, 99)) if np.isfinite(field).any() else 1.0
                vmax = max(vmax, 0.1)
            _map_panel(ax, lon, lat, field, label, vmax, extent=extent)
    fig.suptitle(title, fontsize=13)
    save(fig, out)


def plot_columns(ds, no_hs_zero, hs40_in_mad, out: Path, suffix: str):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
    for d, ls in (("ascending", "-"), ("descending", "--")):
        cnt = ds.count_col.sel(direction=d)
        f = fractions(collapse_zero(cnt, no_hs_zero), hs40_in_mad)
        col = ds.column.values
        hide = f["valid"].values < 1000
        for k in ("imerg", "mad", "island"):
            axes[0].plot(col, np.where(hide, np.nan, f[k]), ls, color=COLORS[k], label=f"{LABELS[k]} ({d})")
        axes[1].plot(col, np.where(hide, np.nan, f["mad_step_b"]), ls, color=COLORS["mad_step"], label=d)
        with np.errstate(invalid="ignore", divide="ignore"):
            hs0 = 100 * cnt.sel(hs_zero=True).sum("category") / cnt.sum(("category", "hs_zero"))
        axes[2].plot(col, np.where(hide, np.nan, hs0), ls, color="k", label=d)
    axes[0].set_title(f"(a) removed, % of valid{suffix}")
    axes[1].set_title(f"(b) MAD step, % of pixels left after IMERG{suffix}")
    axes[2].set_title("Hs = 0, % of valid")
    for ax in axes:
        ax.set_xlabel("across-track column (num_pixels)")
        ax.set_ylabel("%")
        ax.axvspan(30.5, 37.5, color="lightgrey", alpha=0.4, lw=0)  # nadir gap
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    save(fig, out)


def plot_hs(ds, out: Path):
    cnt = ds.count_hs
    edges = cnt.hs_bin.values
    x = edges + 0.125
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True)
    for k in ("kept", "imerg", "mad", "island"):
        c = cnt.sel(category=k).values.astype(float)
        axes[0].step(x, c / max(c.sum(), 1) / 0.25, where="mid", color=COLORS[k], label=k)
    axes[0].set_title("Hs distribution per category (normalised)")
    axes[0].set_ylabel("pdf (1/m)")
    f = fractions(cnt)
    for k in ("imerg", "mad", "island", "mad_step_b"):
        axes[1].plot(x, f[k], color=COLORS.get(k, COLORS["mad_step"]),
                     label=LABELS.get(k, "(b) MAD step, % of pixels left after IMERG"))
    axes[1].axvline(1.5, color="k", lw=0.8, ls=":")
    axes[1].set_title("Removed fraction per Hs bin")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xlabel("Hs (m)  [last bin: ≥ 15 m]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, out)


def plot_rain(ds, out: Path):
    cnt = ds.count_rain
    bins = list(cnt.rain_bin.values)
    f = fractions(cnt)
    x = np.arange(len(bins))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True)
    w = 0.25
    for i, k in enumerate(("imerg", "mad_b", "island_b")):
        axes[0].bar(x + (i - 1) * w, f[k], w, color=COLORS[k.split("_")[0]],
                    label={"imerg": "IMERG, % of valid", "mad_b": "(b) mad, % left after IMERG",
                           "island_b": "(b) island, % left after IMERG"}[k])
    axes[0].set_title("Removed fraction per IMERG rain-rate class")
    axes[0].set_ylabel("%")
    share = cnt.sel(category=["mad", "island"]).sum("category")
    axes[1].bar(x, 100 * share / share.sum(), color=COLORS["mad_step"])
    axes[1].set_title("Where the MAD-step pixels fall (% of all MAD-step pixels)")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xticks(x, bins)
        ax.set_xlabel("IMERG rain rate (mm/h)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    save(fig, out)


def plot_hovmoller(ds, hs40_in_mad, out: Path, suffix: str):
    cnt = ds.count_lat.sum("direction")
    f = fractions(cnt, hs40_in_mad)
    months = pd.to_datetime(cnt.month.values)
    lat = cnt.lat_band.values
    keep = (f["valid"].sum("month") > 0).values
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True, sharey=True)
    for ax, (k, t) in zip(axes, (("imerg", "(a) IMERG, % of valid"), ("mad_step", "(a) MAD step, % of valid"),
                                  ("mad_step_b", "(b) MAD step, % left after IMERG"))):
        z = np.where(f["valid"].values >= 1000, f[k].values, np.nan).T[keep]
        vmax = float(np.nanpercentile(z, 99)) if np.isfinite(z).any() else 1
        pcm = ax.pcolormesh(np.arange(len(months)), lat[keep], z, cmap="YlOrRd", vmin=0, vmax=vmax, shading="nearest")
        ax.set_xticks(np.arange(len(months)), months.strftime("%m"))
        ax.set_xlabel("month (2025)")
        ax.set_title(t + suffix, fontsize=10)
        plt.colorbar(pcm, ax=ax, label="%", extend="max")
    axes[0].set_ylabel("latitude (°)")
    save(fig, out)


def plot_files(df: pd.DataFrame, out: Path):
    df = df[df.error.isna() | (df.error == "")] if "error" in df else df
    df = df[df.n_valid > 0]
    imerg = 100 * df.n_imerg / df.n_valid
    mad_a = 100 * (df.n_mad + df.n_island) / df.n_valid
    mad_b = 100 * (df.n_mad + df.n_island) / (df.n_valid - df.n_imerg).clip(lower=1)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
    bins = np.linspace(0, 100, 101)
    for ax, v, k, t in ((axes[0], imerg, "imerg", "IMERG, % of valid"),
                        (axes[1], mad_a, "mad_step", "(a) MAD step, % of valid"),
                        (axes[2], mad_b, "mad_step", "(b) MAD step, % left after IMERG")):
        ax.hist(v, bins=bins, color=COLORS[k])
        ax.set_yscale("log")
        ax.set_title(f"{t} — per file (median {np.nanmedian(v):.1f}%)", fontsize=10)
        ax.set_xlabel("% removed in the file")
        ax.set_ylabel("files")
        ax.grid(alpha=0.3)
    save(fig, out)
    worst = df.assign(imerg_pct=imerg, mad_step_pct=mad_a).nlargest(15, "mad_step_pct")
    print("Files with the largest MAD-step fraction:")
    print(worst[["file", "n_valid", "imerg_pct", "mad_step_pct"]].to_string(index=False, float_format="%.1f"))


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stats-dir", type=Path, default=STATS_DIR)
    p.add_argument("--pattern", default="2025_??", help="Months to merge (glob on YYYY_MM)")
    p.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    p.add_argument("--no-hs-zero", action="store_true", help="Drop Hs = 0 pixels from every count")
    p.add_argument("--hs40-in-mad", action="store_true", help="Count the Hs > 40 m cut in the MAD step")
    p.add_argument("--min-valid-global", type=int, default=2000, help="Mask 1° cells with fewer valid pixels")
    p.add_argument("--min-valid-regional", type=int, default=300, help="Mask 1/4° cells with fewer valid pixels")
    args = p.parse_args(argv)

    ds, df = merge(args.stats_dir, args.pattern)
    nz, fd = args.no_hs_zero, args.fig_dir
    suffix = " (Hs = 0 excluded)" if nz else ""
    if df.get("check_bull_not_fine", pd.Series(dtype=float)).fillna(0).sum() or \
       df.get("check_hs40_not_fine", pd.Series(dtype=float)).fillna(0).sum():
        print("[WARN] consistency checks are not all 0 — see the per-file CSV")

    results_table(ds, args.hs40_in_mad, fd / "results_table")
    summary = summary_table(ds, nz, args.hs40_in_mad, fd / "summary.csv")
    plot_totals(summary, fd / "totals_per_month.png", suffix)

    hs0 = None if nz else ds.count_map.sel(hs_zero=True).sum("category")
    plot_maps(collapse_zero(ds.count_map, nz), "lat", "lon", fd / "global_maps.png",
              f"SWOT L3 2025 — pixels removed by the rain filters (1°){suffix}",
              args.min_valid_global, args.hs40_in_mad, hs_zero_counts=hs0)
    for name, title in REGION_NAMES.items():
        da = ds[f"count_{name}"]
        lat, lon = da[f"lat_{name}"].values, da[f"lon_{name}"].values
        extent = [lon.min() - 0.125, lon.max() + 0.125, lat.min() - 0.125, lat.max() + 0.125]
        hs0 = None if nz else da.sel(hs_zero=True).sum("category")
        plot_maps(collapse_zero(da, nz), f"lat_{name}", f"lon_{name}", fd / f"regional_{name}.png",
                  f"{title} — SWOT L3 2025 — pixels removed by the rain filters (1/4°){suffix}",
                  args.min_valid_regional, args.hs40_in_mad, extent=extent, hs_zero_counts=hs0)

    plot_columns(ds, nz, args.hs40_in_mad, fd / "across_track_profile.png", suffix)
    plot_hs(ds, fd / "hs_dependence.png")
    plot_rain(ds, fd / "rain_dependence.png")
    plot_hovmoller(ds, args.hs40_in_mad, fd / "hovmoller_lat_month.png", suffix)
    if not df.empty:
        plot_files(df, fd / "per_file_histograms.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
