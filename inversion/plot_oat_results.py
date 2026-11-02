"""Plot and summarize OAT lunar crustal-thickness sensitivity results.

This script never reruns an inversion.  It reads ``results/oat_results.csv``
and the grids under ``results/grids/`` and writes figures plus ``summary.txt``
under ``results/figures``.

Example
-------
    python plot_oat_results.py
    python plot_oat_results.py --results-dir results --dpi 300
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

PARAMETER_ORDER: Sequence[str] = (
    "D",
    "rho_m",
    "p",
    "mu",
    "mare_scale",
    "mare_rho",
    "rho_crust_scale",
)

PARAMETER_COLUMN: Dict[str, str] = {
    "D": "D_km",
    "rho_m": "rho_m_kg_m3",
    "p": "porosity",
    "mu": "mu",
    "mare_scale": "mare_scale",
    "mare_rho": "mare_rho_kg_m3",
    "rho_crust_scale": "rho_crust_scale",
}

PARAMETER_LABEL: Dict[str, str] = {
    "D": "Reference Moho depth D (km)",
    "rho_m": r"Mantle density $\rho_m$ (kg m$^{-3}$)",
    "p": r"Crustal porosity $\phi$ (fraction)",
    "mu": r"Regularization coefficient $\mu$ (dimensionless)",
    "mare_scale": "Mare thickness scale (dimensionless)",
    "mare_rho": r"Mare density $\rho_{mare}$ (kg m$^{-3}$)",
    "rho_crust_scale": r"Crust density scale $\rho_c$ (dimensionless)",
}

LINE_METRICS: Sequence[Tuple[str, str]] = (
    ("T_global_km", "Global mean thickness (km)"),
    ("near_far_diff_km", "Far - near thickness (km)"),
    ("east_west_diff_km", "West - east far-side thickness (km)"),
    ("T_min_km", "Minimum thickness (km)"),
    ("T_max_km", "Maximum thickness (km)"),
)

TORNADO_METRICS: Sequence[Tuple[str, str]] = (
    ("T_global_km", "Global mean thickness (km)"),
    ("near_far_diff_km", "Far - near thickness (km)"),
    ("east_west_diff_km", "West - east far-side thickness (km)"),
)

REGION_COLUMNS: Sequence[Tuple[str, str]] = (
    ("Moscoviense_mean_km", "Moscoviense mean thickness (km)"),
    ("Crisium_mean_km", "Crisium mean thickness (km)"),
    ("Imbrium_mean_km", "Imbrium mean thickness (km)"),
    ("Serenitatis_mean_km", "Serenitatis mean thickness (km)"),
)

APOLLO_ORDER: Sequence[str] = ("Apollo 12", "Apollo 15", "Apollo 16")

REQUESTED_DIFF_RUNS: Sequence[str] = (
    "D_34",
    "D_38",
    "rho_m_3000",
    "rho_m_3400",
    "mare_scale_0.5",
    "mare_scale_1.5",
)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot existing OAT results.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory produced by oat_sensitivity_analysis.py.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Override the figures directory (default: RESULTS/figures).",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--no-two-d",
        action="store_true",
        help="Skip the D-rho_m marginal/2-D heatmap.",
    )
    return parser.parse_args(argv)


def _save_figure(
    figure: plt.Figure,
    output_path: Path,
    dpi: int,
) -> None:
    """Save a figure with a tight bounding box and close it."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=int(dpi), bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {output_path}")


def _read_results(results_dir: Path) -> pd.DataFrame:
    """Load and lightly normalize oat_results.csv."""
    csv_path = results_dir / "oat_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing OAT table: {csv_path}")
    dataframe = pd.read_csv(csv_path)
    if "status" in dataframe.columns:
        dataframe["status"] = dataframe["status"].fillna("failed").astype(str)
    return dataframe


def _successful(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return quality-passing rows, falling back to status when needed."""
    if "quality_ok" in dataframe.columns:
        mask = dataframe["quality_ok"].astype(str).str.lower().isin(("true", "1", "yes"))
        return dataframe.loc[mask].copy()
    return dataframe.loc[dataframe["status"].str.lower() == "success"].copy()


def _baseline_row(dataframe: pd.DataFrame) -> Optional[pd.Series]:
    """Return the baseline row or ``None`` if it was not recorded."""
    if "is_baseline" in dataframe.columns:
        mask = dataframe["is_baseline"].astype(str).str.lower().isin(("true", "1", "yes"))
        if mask.any():
            return dataframe.loc[mask].iloc[-1]
    if "run_id" in dataframe.columns:
        match = dataframe.loc[dataframe["run_id"].astype(str) == "baseline"]
        if not match.empty:
            return match.iloc[-1]
    return None


def _baseline_value(
    baseline: Optional[pd.Series],
    parameter: str,
    dataframe: pd.DataFrame,
) -> Optional[float]:
    """Get the baseline x-coordinate for a parameter."""
    column = PARAMETER_COLUMN[parameter]
    if baseline is not None and column in baseline.index:
        value = pd.to_numeric(baseline[column], errors="coerce")
        if pd.notna(value):
            return float(value)

    rows = dataframe.loc[dataframe["parameter"].astype(str) == parameter]
    if rows.empty:
        return None
    values = pd.to_numeric(rows[column], errors="coerce").dropna()
    if values.empty:
        return None
    # The closest value to the median is a stable fallback when no baseline
    # row exists; summaries remain valid because the script does not infer
    # physical baseline values beyond the CSV.
    return float(values.iloc[np.argmin(np.abs(values.to_numpy() - np.median(values)))])


def _parameter_curve(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    parameter: str,
    metric: str,
) -> pd.DataFrame:
    """Return a metric-vs-parameter curve including the baseline point."""
    column = PARAMETER_COLUMN[parameter]
    rows = successful.loc[successful["parameter"].astype(str) == parameter].copy()
    rows = rows.loc[pd.to_numeric(rows[metric], errors="coerce").notna()]

    if baseline is not None and metric in baseline.index:
        baseline_value = _baseline_value(baseline, parameter, dataframe)
        baseline_metric = pd.to_numeric(pd.Series([baseline[metric]]), errors="coerce").iloc[0]
        if baseline_value is not None and pd.notna(baseline_metric):
            baseline_row = {column: float(baseline_value), metric: float(baseline_metric)}
            rows = pd.concat([rows, pd.DataFrame([baseline_row])], ignore_index=True)

    for name in (column, metric):
        if name not in rows.columns:
            rows[name] = np.nan
        rows[name] = pd.to_numeric(rows[name], errors="coerce")
    return rows.dropna(subset=[column, metric]).sort_values(column)


def plot_parameter_lines(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    figures_dir: Path,
    dpi: int,
) -> None:
    """Create one multi-panel line figure per OAT parameter."""
    for parameter in PARAMETER_ORDER:
        if parameter not in set(dataframe["parameter"].astype(str)):
            print(f"WARNING: no rows for parameter {parameter}; skipping line plot.")
            continue

        figure, axes = plt.subplots(2, 3, figsize=(14.0, 8.2))
        axes_flat = axes.ravel()
        for axis, (metric, label) in zip(axes_flat, LINE_METRICS):
            curve = _parameter_curve(
                dataframe,
                successful,
                baseline,
                parameter,
                metric,
            )
            if curve.empty:
                axis.text(
                    0.5,
                    0.5,
                    f"No valid {metric}",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
                axis.set_axis_off()
                continue

            if parameter == "mu":
                axis.set_xscale("log")
            axis.plot(
                curve[PARAMETER_COLUMN[parameter]],
                curve[metric],
                marker="o",
                linewidth=1.8,
                markersize=5,
                color="tab:blue",
                label="OAT runs",
            )
            baseline_x = _baseline_value(baseline, parameter, dataframe)
            if baseline_x is not None and baseline_x > 0.0:
                axis.axvline(
                    baseline_x,
                    color="0.35",
                    linestyle="--",
                    linewidth=1.2,
                    label="Baseline",
                )
            if metric in ("near_far_diff_km", "east_west_diff_km"):
                axis.axhline(0.0, color="0.75", linewidth=0.8)
            axis.set_xlabel(PARAMETER_LABEL[parameter])
            axis.set_ylabel(label)
            axis.grid(True, linestyle="--", alpha=0.4)
            axis.legend(fontsize=8)

        axes_flat[-1].set_axis_off()
        figure.suptitle(
            f"OAT response: {parameter}",
            fontsize=14,
            fontweight="bold",
        )
        figure.tight_layout(rect=(0, 0, 1, 0.96))
        _save_figure(
            figure,
            figures_dir / f"oat_{parameter}_metrics.png",
            dpi,
        )


def _metric_range_for_parameter(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    parameter: str,
    metric: str,
) -> float:
    """Maximum minus minimum metric over one parameter's tested range."""
    curve = _parameter_curve(
        dataframe,
        successful,
        baseline,
        parameter,
        metric,
    )
    if curve.empty or not np.any(np.isfinite(curve[metric].to_numpy(dtype=float))):
        return float("nan")
    values = curve[metric].to_numpy(dtype=float)
    return float(np.nanmax(values) - np.nanmin(values))


def plot_tornado(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    figures_dir: Path,
    dpi: int,
) -> None:
    """Create horizontal sensitivity-amplitude bars for three key metrics."""
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 6.0))
    for axis, (metric, label) in zip(axes, TORNADO_METRICS):
        amplitudes = {
            parameter: _metric_range_for_parameter(
                dataframe,
                successful,
                baseline,
                parameter,
                metric,
            )
            for parameter in PARAMETER_ORDER
        }
        amplitudes = {
            key: value
            for key, value in amplitudes.items()
            if np.isfinite(value)
        }
        if not amplitudes:
            axis.text(
                0.5,
                0.5,
                f"No valid {metric}",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_axis_off()
            continue
        ordered = sorted(amplitudes.items(), key=lambda item: item[1])
        names = [item[0] for item in ordered]
        values = [item[1] for item in ordered]
        axis.barh(names, values, color="tab:orange", edgecolor="black", linewidth=0.4)
        axis.set_xlabel("Metric change over tested range (km)")
        axis.set_title(label)
        axis.grid(True, axis="x", linestyle="--", alpha=0.4)

    figure.suptitle(
        "OAT tornado summary (sorted within each panel)",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(figure, figures_dir / "oat_tornado.png", dpi)


def _maybe_exact_two_d_scan(results_dir: Path) -> Optional[pd.DataFrame]:
    """Load an exact D-rho_m scan if the user later creates one."""
    candidates = (
        results_dir / "d_rho_m_scan.csv",
        results_dir / "results" / "d_rho_m_scan.csv",
    )
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)
    return None


def _marginal_two_d_grid(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    metric: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """Reconstruct a first-order D-rho_m surface from OAT marginals."""
    if baseline is None or metric not in baseline.index:
        return None
    baseline_value = pd.to_numeric(pd.Series([baseline[metric]]), errors="coerce").iloc[0]
    if pd.isna(baseline_value):
        return None

    d_curve = _parameter_curve(dataframe, successful, baseline, "D", metric)
    rho_curve = _parameter_curve(dataframe, successful, baseline, "rho_m", metric)
    if d_curve.empty or rho_curve.empty:
        return None

    d_values = d_curve["D_km"].to_numpy(dtype=float)
    rho_values = rho_curve["rho_m_kg_m3"].to_numpy(dtype=float)
    d_delta = d_curve[metric].to_numpy(dtype=float) - float(baseline_value)
    rho_delta = rho_curve[metric].to_numpy(dtype=float) - float(baseline_value)
    surface = (
        float(baseline_value)
        + rho_delta[:, None]
        + d_delta[None, :]
    )
    return d_values, rho_values, surface, "First-order marginal reconstruction"


def plot_two_d_heatmaps(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    results_dir: Path,
    figures_dir: Path,
    dpi: int,
) -> None:
    """Plot D-rho_m heatmaps for key metrics.

    Uses an exact ``d_rho_m_scan.csv`` when available.  Otherwise uses a clearly
    labelled first-order additive reconstruction from the two OAT marginals.
    """
    exact = _maybe_exact_two_d_scan(results_dir)
    metrics = (
        ("T_global_km", "Global mean thickness (km)"),
        ("near_far_diff_km", "Far - near thickness (km)"),
        ("east_west_diff_km", "West - east far-side thickness (km)"),
        ("Apollo_chi2", r"Apollo weighted $\chi^2$ (dimensionless)"),
    )

    figure, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    plotted = False
    for axis, (metric, label) in zip(axes.ravel(), metrics):
        if exact is not None and {"D_km", "rho_m_kg_m3", metric}.issubset(exact.columns):
            pivot = exact.pivot_table(
                index="rho_m_kg_m3",
                columns="D_km",
                values=metric,
                aggfunc="mean",
            ).sort_index()
            d_values = pivot.columns.to_numpy(dtype=float)
            rho_values = pivot.index.to_numpy(dtype=float)
            surface = pivot.to_numpy(dtype=float)
            source_label = "Exact 2-D scan"
        else:
            reconstructed = _marginal_two_d_grid(
                dataframe,
                successful,
                baseline,
                metric,
            )
            if reconstructed is None:
                axis.text(
                    0.5,
                    0.5,
                    f"Missing D/rho_m data for {metric}",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
                axis.set_axis_off()
                continue
            d_values, rho_values, surface, source_label = reconstructed

        image = axis.pcolormesh(
            d_values,
            rho_values,
            surface,
            shading="auto",
            cmap="viridis",
        )
        colorbar = figure.colorbar(image, ax=axis, pad=0.02)
        colorbar.set_label(label)
        axis.set_xlabel("Reference Moho depth D (km)")
        axis.set_ylabel(r"Mantle density $\rho_m$ (kg m$^{-3}$)")
        axis.set_title(label)
        axis.grid(False)
        axis.text(
            0.02,
            0.98,
            source_label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none"},
        )
        plotted = True

    if not plotted:
        plt.close(figure)
        print("WARNING: no D-rho_m heatmap could be produced.")
        return

    figure.suptitle(
        r"D-$\rho_m$ sensitivity heatmaps (OAT marginals unless exact scan exists)",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(figure, figures_dir / "oat_D_rho_m_heatmaps.png", dpi)


def plot_apollo_comparison(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    figures_dir: Path,
    dpi: int,
) -> None:
    """Compare baseline model thickness with Apollo seismic constraints."""
    if baseline is None:
        print("WARNING: baseline row missing; skipping Apollo comparison.")
        return

    positions = np.arange(len(APOLLO_ORDER), dtype=float)
    model = np.array(
        [pd.to_numeric(pd.Series([baseline.get(f"{site.replace(' ', '')}_model_km")]), errors="coerce").iloc[0]
         for site in APOLLO_ORDER],
        dtype=float,
    )
    seismic = np.array(
        [pd.to_numeric(pd.Series([baseline.get(f"{site.replace(' ', '')}_seismic_km")]), errors="coerce").iloc[0]
         for site in APOLLO_ORDER],
        dtype=float,
    )
    sigma = np.array(
        [pd.to_numeric(pd.Series([baseline.get(f"{site.replace(' ', '')}_sigma_km")]), errors="coerce").iloc[0]
         for site in APOLLO_ORDER],
        dtype=float,
    )

    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    axis.errorbar(
        positions - 0.08,
        seismic,
        yerr=sigma,
        fmt="s",
        capsize=5,
        color="tab:red",
        label="Seismic reference (Kim et al. 2025)",
    )
    axis.plot(
        positions + 0.08,
        model,
        linestyle="none",
        marker="o",
        markersize=7,
        color="tab:blue",
        label="Baseline gravity model",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(APOLLO_ORDER)
    axis.set_ylabel("Crustal thickness (km)")
    axis.set_title("Apollo model-seismic comparison")
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, figures_dir / "oat_apollo_site_comparison.png", dpi)

    # MAE and chi-square responses for all parameters.
    figure, axes = plt.subplots(2, 4, figsize=(16.0, 8.2))
    axes_flat = axes.ravel()
    for axis, parameter in zip(axes_flat[: len(PARAMETER_ORDER)], PARAMETER_ORDER):
        curve_mae = _parameter_curve(
            dataframe,
            successful,
            baseline,
            parameter,
            "Apollo_MAE_km",
        )
        curve_chi2 = _parameter_curve(
            dataframe,
            successful,
            baseline,
            parameter,
            "Apollo_chi2",
        )
        if parameter == "mu":
            axis.set_xscale("log")
        if not curve_mae.empty:
            axis.plot(
                curve_mae[PARAMETER_COLUMN[parameter]],
                curve_mae["Apollo_MAE_km"],
                marker="o",
                color="tab:blue",
                label="MAE",
            )
        if not curve_chi2.empty and axis.get_ylim() != (0.0, 1.0):
            axis2 = axis.twinx()
            axis2.plot(
                curve_chi2[PARAMETER_COLUMN[parameter]],
                curve_chi2["Apollo_chi2"],
                marker="s",
                color="tab:red",
                label=r"$\chi^2$",
            )
            axis2.set_ylabel(r"Apollo weighted $\chi^2$")
        baseline_x = _baseline_value(baseline, parameter, dataframe)
        if baseline_x is not None and baseline_x > 0.0:
            axis.axvline(baseline_x, color="0.35", linestyle="--", linewidth=1.0)
        axis.set_xlabel(PARAMETER_LABEL[parameter])
        axis.set_ylabel("Apollo MAE (km)")
        axis.grid(True, linestyle="--", alpha=0.35)

    for axis in axes_flat[len(PARAMETER_ORDER):]:
        axis.set_axis_off()
    figure.suptitle(
        "Apollo misfit sensitivity: blue = MAE, red = weighted chi-square",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(figure, figures_dir / "oat_apollo_mae_chi2.png", dpi)


def _load_grid(run_id: str, grids_dir: Path) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load thickness, lon and lat for one run ID."""
    run_dir = grids_dir / run_id
    thickness_path = run_dir / "thickness_km.npy"
    lon_path = run_dir / "lon.npy"
    lat_path = run_dir / "lat.npy"
    missing = [path for path in (thickness_path, lon_path, lat_path) if not path.exists()]
    if missing:
        print(f"WARNING: missing grid files for {run_id}: {missing}")
        return None
    return (
        np.load(thickness_path),
        np.load(lon_path),
        np.load(lat_path),
    )


def _symmetric_limit(values: np.ndarray) -> float:
    """Return a robust symmetric color limit."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    limit = float(np.nanpercentile(np.abs(finite), 99.0))
    return max(limit, 1.0e-6)


def plot_global_maps(
    baseline_run_id: str,
    grids_dir: Path,
    figures_dir: Path,
    dpi: int,
) -> None:
    """Plot baseline near/far maps and selected OAT-minus-baseline maps."""
    baseline = _load_grid(baseline_run_id, grids_dir)
    if baseline is None:
        print("WARNING: baseline grid missing; skipping global maps.")
        return
    thickness, lon, lat = baseline
    lon2d, lat2d = np.meshgrid(lon, lat)
    signed_lon = (lon2d + 180.0) % 360.0 - 180.0
    near_mask = np.abs(signed_lon) <= 90.0
    far_mask = ~near_mask

    figure, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    panels = (
        (near_mask, "Near side (|longitude| <= 90 deg)"),
        (far_mask, "Far side (90 deg < |longitude| <= 180 deg)"),
    )
    finite = thickness[np.isfinite(thickness)]
    vmin = float(np.nanpercentile(finite, 2.0))
    vmax = float(np.nanpercentile(finite, 98.0))
    for axis, (mask, title) in zip(axes, panels):
        masked = np.where(mask, thickness, np.nan)
        image = axis.pcolormesh(
            lon2d,
            lat2d,
            masked,
            shading="auto",
            cmap="viridis_r",
            vmin=vmin,
            vmax=vmax,
        )
        colorbar = figure.colorbar(image, ax=axis, pad=0.02)
        colorbar.set_label("Crustal thickness (km)")
        axis.set_xlabel("Longitude (deg E, 0-360)")
        axis.set_ylabel("Latitude (deg N)")
        axis.set_title(title)
        axis.set_xlim(0.0, 360.0)
        axis.set_ylim(-90.0, 90.0)

    figure.suptitle("Baseline global crustal thickness", fontsize=14, fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    _save_figure(figure, figures_dir / "oat_baseline_thickness_near_far.png", dpi)

    available_runs: list[tuple[str, np.ndarray]] = []
    for run_id in REQUESTED_DIFF_RUNS:
        loaded = _load_grid(run_id, grids_dir)
        if loaded is None:
            continue
        case_thickness, case_lon, case_lat = loaded
        if (
            case_thickness.shape != thickness.shape
            or not np.allclose(case_lon, lon)
            or not np.allclose(case_lat, lat)
        ):
            print(f"WARNING: grid coordinates do not match baseline for {run_id}; skipping.")
            continue
        available_runs.append((run_id, case_thickness - thickness))

    if not available_runs:
        print("WARNING: no OAT difference maps could be produced.")
        return

    ncols = min(3, len(available_runs))
    nrows = int(math.ceil(len(available_runs) / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.5 * ncols, 4.3 * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()
    exact_lon2d, exact_lat2d = np.meshgrid(lon, lat)
    for axis, (run_id, difference) in zip(axes_flat, available_runs):
        limit = _symmetric_limit(difference)
        image = axis.pcolormesh(
            exact_lon2d,
            exact_lat2d,
            difference,
            shading="auto",
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        )
        colorbar = figure.colorbar(image, ax=axis, pad=0.02)
        colorbar.set_label("Thickness difference (km)")
        axis.set_xlabel("Longitude (deg E, 0-360)")
        axis.set_ylabel("Latitude (deg N)")
        axis.set_title(f"{run_id} - baseline")
        axis.set_xlim(0.0, 360.0)
        axis.set_ylim(-90.0, 90.0)

    for axis in axes_flat[len(available_runs):]:
        axis.set_axis_off()
    figure.suptitle(
        "Selected OAT model differences (positive = thicker than baseline)",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(figure, figures_dir / "oat_thickness_differences.png", dpi)


def plot_key_regions(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    figures_dir: Path,
    dpi: int,
) -> None:
    """Plot regional mean thickness versus each parameter."""
    figure, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    for axis, (column, label) in zip(axes.ravel(), REGION_COLUMNS):
        plotted = False
        for parameter in PARAMETER_ORDER:
            curve = _parameter_curve(
                dataframe,
                successful,
                baseline,
                parameter,
                column,
            )
            if curve.empty:
                continue
            baseline_x = _baseline_value(baseline, parameter, dataframe)
            if baseline_x is None or not np.isfinite(baseline_x) or baseline_x == 0.0:
                continue
            x_values = np.log10(
                curve[PARAMETER_COLUMN[parameter]].to_numpy(dtype=float) / baseline_x
            )
            axis.plot(
                x_values,
                curve[column],
                marker="o",
                linewidth=1.4,
                markersize=4,
                label=parameter,
            )
            plotted = True
        if baseline is not None and column in baseline.index:
            baseline_metric = pd.to_numeric(pd.Series([baseline[column]]), errors="coerce").iloc[0]
            if pd.notna(baseline_metric):
                axis.axhline(
                    baseline_metric,
                    color="0.3",
                    linestyle="--",
                    linewidth=1.0,
                    label="baseline",
                )
        axis.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0)
        axis.set_xlabel(r"$\log_{10}$(parameter value / baseline)")
        axis.set_ylabel(label)
        axis.set_title(label)
        axis.grid(True, linestyle="--", alpha=0.4)
        if plotted:
            axis.legend(fontsize=8, ncol=2)

    figure.suptitle(
        "Regional-mean sensitivity at key lunar basins",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(figure, figures_dir / "oat_key_regions.png", dpi)


def _load_optional_npy(paths: Iterable[Path]) -> Optional[np.ndarray]:
    for path in paths:
        if path.exists():
            return np.load(path)
    return None


def plot_uncertainty_summary(
    dataframe: pd.DataFrame,
    results_dir: Path,
    figures_dir: Path,
    dpi: int,
) -> None:
    """Plot ensemble quantiles when available, otherwise OAT cellwise min/max."""
    ensemble_mean = _load_optional_npy(
        (
            results_dir / "ensemble" / "mean.npy",
            results_dir / "ensemble_mean.npy",
        )
    )
    ensemble_std = _load_optional_npy(
        (
            results_dir / "ensemble" / "std.npy",
            results_dir / "ensemble_std.npy",
        )
    )
    q025 = _load_optional_npy(
        (
            results_dir / "ensemble" / "q025.npy",
            results_dir / "ensemble_q025.npy",
        )
    )
    q975 = _load_optional_npy(
        (
            results_dir / "ensemble" / "q975.npy",
            results_dir / "ensemble_q975.npy",
        )
    )
    successful = _successful(dataframe)
    run_ids = [
        str(value)
        for value in successful["run_id"].dropna().astype(str).tolist()
        if str(value) != "baseline"
    ]
    arrays = []
    lon = lat = None
    for run_id in run_ids:
        loaded = _load_grid(run_id, results_dir / "grids")
        if loaded is None:
            continue
        thickness, candidate_lon, candidate_lat = loaded
        if lon is None:
            lon, lat = candidate_lon, candidate_lat
        if arrays and thickness.shape != arrays[0].shape:
            continue
        if (
            lon is not None
            and np.allclose(candidate_lon, lon)
            and np.allclose(candidate_lat, lat)
        ):
            arrays.append(thickness)

    # Prefer a later ensemble inversion when its four summary grids exist.
    if (
        all(value is not None for value in (ensemble_mean, ensemble_std, q025, q975))
        and lon is not None
        and lat is not None
    ):
        lon2d, lat2d = np.meshgrid(lon, lat)
        figure, axes = plt.subplots(2, 2, figsize=(12.0, 9.0))
        panels = (
            (np.asarray(ensemble_mean), "Ensemble mean (km)", "viridis_r"),
            (np.asarray(ensemble_std), "Ensemble standard deviation (km)", "magma"),
            (np.asarray(q025), "2.5th percentile (km)", "viridis_r"),
            (np.asarray(q975), "97.5th percentile (km)", "viridis_r"),
        )
        for axis, (values, title, cmap) in zip(axes.ravel(), panels):
            image = axis.pcolormesh(lon2d, lat2d, values, shading="auto", cmap=cmap)
            colorbar = figure.colorbar(image, ax=axis, pad=0.02)
            colorbar.set_label(title)
            axis.set_xlabel("Longitude (deg E, 0-360)")
            axis.set_ylabel("Latitude (deg N)")
            axis.set_title(title)
        figure.suptitle("Ensemble uncertainty summary", fontsize=14, fontweight="bold")
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        _save_figure(figure, figures_dir / "oat_uncertainty_summary.png", dpi)
        return

    if arrays and lon is not None and lat is not None:
        stack = np.stack(arrays, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            oat_min = np.nanmin(stack, axis=0)
            oat_max = np.nanmax(stack, axis=0)
        np.save(results_dir / "grids" / "oat_thickness_min.npy", oat_min)
        np.save(results_dir / "grids" / "oat_thickness_max.npy", oat_max)
        np.save(results_dir / "grids" / "oat_thickness_range.npy", oat_max - oat_min)

        lon2d, lat2d = np.meshgrid(lon, lat)
        figure, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))
        panels = (
            (oat_min, "OAT cellwise minimum (km)", "viridis_r"),
            (oat_max, "OAT cellwise maximum (km)", "viridis_r"),
            (oat_max - oat_min, "OAT cellwise range (km)", "magma"),
        )
        for axis, (values, title, cmap) in zip(axes, panels):
            image = axis.pcolormesh(
                lon2d,
                lat2d,
                values,
                shading="auto",
                cmap=cmap,
            )
            colorbar = figure.colorbar(image, ax=axis, pad=0.02)
            colorbar.set_label(title)
            axis.set_xlabel("Longitude (deg E, 0-360)")
            axis.set_ylabel("Latitude (deg N)")
            axis.set_title(title)
            axis.set_xlim(0.0, 360.0)
            axis.set_ylim(-90.0, 90.0)
        figure.suptitle("OAT grid-range summary", fontsize=14, fontweight="bold")
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        _save_figure(figure, figures_dir / "oat_uncertainty_summary.png", dpi)
        return

    print("WARNING: no OAT grids or ensemble quantiles available for uncertainty map.")


def _sign_is_stable(values: np.ndarray) -> bool:
    """Return True when all finite values have the same non-zero sign."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return False
    return bool(np.all(finite > 0.0) or np.all(finite < 0.0))


def write_summary(
    dataframe: pd.DataFrame,
    successful: pd.DataFrame,
    baseline: Optional[pd.Series],
    figures_dir: Path,
) -> None:
    """Write a text interpretation of the OAT impacts and robustness."""
    lines: list[str] = []
    lines.append("OAT sensitivity summary")
    lines.append("======================")
    lines.append("")

    if baseline is not None:
        lines.append("Baseline")
        lines.append("--------")
        for metric, label in (
            ("T_global_km", "Global mean thickness (km)"),
            ("near_far_diff_km", "Far - near thickness (km)"),
            ("east_west_diff_km", "West - east far-side thickness (km)"),
            ("Apollo_MAE_km", "Apollo MAE (km)"),
            ("Apollo_chi2", "Apollo weighted chi-square"),
        ):
            value = pd.to_numeric(pd.Series([baseline.get(metric)]), errors="coerce").iloc[0]
            lines.append(f"{label}: {value:.6g}" if pd.notna(value) else f"{label}: NA")
        lines.append("")

    for metric, label in TORNADO_METRICS:
        amplitudes = {
            parameter: _metric_range_for_parameter(
                dataframe,
                successful,
                baseline,
                parameter,
                metric,
            )
            for parameter in PARAMETER_ORDER
        }
        amplitudes = {
            key: value for key, value in amplitudes.items() if np.isfinite(value)
        }
        lines.append(label)
        lines.append("-" * len(label))
        if amplitudes:
            for parameter, value in sorted(
                amplitudes.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                lines.append(f"{parameter}: range {value:.4f} km")
            lines.append(
                f"Most influential: {max(amplitudes, key=amplitudes.get)} "
                f"({max(amplitudes.values()):.4f} km range)"
            )
        else:
            lines.append("No valid finite results.")
        lines.append("")

    lines.append("Robustness of key conclusions")
    lines.append("-----------------------------")
    for parameter in PARAMETER_ORDER:
        near_curve = _parameter_curve(
            dataframe,
            successful,
            baseline,
            parameter,
            "near_far_diff_km",
        )
        east_west_curve = _parameter_curve(
            dataframe,
            successful,
            baseline,
            parameter,
            "east_west_diff_km",
        )
        near_sign = _sign_is_stable(near_curve["near_far_diff_km"].to_numpy(dtype=float))
        east_west_sign = _sign_is_stable(
            east_west_curve["east_west_diff_km"].to_numpy(dtype=float)
        )
        lines.append(
            f"{parameter}: near/far sign stable={near_sign}; "
            f"east/west sign stable={east_west_sign}"
        )

    global_ranges = {
        parameter: _metric_range_for_parameter(
            dataframe,
            successful,
            baseline,
            parameter,
            "T_global_km",
        )
        for parameter in PARAMETER_ORDER
    }
    global_ranges = {
        key: value for key, value in global_ranges.items() if np.isfinite(value)
    }
    lines.append("")
    lines.append(
        "Interpretation rule used here: a sign is robust only when every "
        "quality-passing point, including the baseline, keeps the same sign. "
        "A global-mean conclusion is treated as comparatively stable when the "
        "parameter-induced range is small compared with the baseline crustal "
        "thickness, but the numerical threshold should be chosen for the "
        "specific scientific claim."
    )
    if global_ranges:
        lines.append(
            "Largest global-mean range: "
            f"{max(global_ranges, key=global_ranges.get)} "
            f"({max(global_ranges.values()):.4f} km)."
        )
    lines.append("")
    lines.append(
        "The D-rho_m heatmap is a first-order marginal reconstruction unless "
        "results/d_rho_m_scan.csv is present. Do not interpret it as a true "
        "two-parameter nonlinear scan."
    )

    output_path = figures_dir / "summary.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {output_path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir) if args.figures_dir else results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataframe = _read_results(results_dir)
    successful = _successful(dataframe)
    baseline = _baseline_row(dataframe)

    plot_parameter_lines(
        dataframe,
        successful,
        baseline,
        figures_dir,
        args.dpi,
    )
    plot_tornado(dataframe, successful, baseline, figures_dir, args.dpi)
    if not args.no_two_d:
        plot_two_d_heatmaps(
            dataframe,
            successful,
            baseline,
            results_dir,
            figures_dir,
            args.dpi,
        )
    plot_apollo_comparison(
        dataframe,
        successful,
        baseline,
        figures_dir,
        args.dpi,
    )
    plot_global_maps(
        "baseline",
        results_dir / "grids",
        figures_dir,
        args.dpi,
    )
    plot_key_regions(
        dataframe,
        successful,
        baseline,
        figures_dir,
        args.dpi,
    )
    plot_uncertainty_summary(
        dataframe,
        results_dir,
        figures_dir,
        args.dpi,
    )
    write_summary(dataframe, successful, baseline, figures_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
