#!/usr/bin/env python3
"""Small, reproducible synthetic validation for ``mohoinv_development_8``.

The test deliberately uses the real Harmonica tesseroid forward model:

1. Build a smooth Moho surface whose true value is known.
2. Forward-model its gravity and optionally add Gaussian noise.
3. Invert the synthetic observations from a flat initial surface.
4. Report gravity-fit and model-recovery metrics and save a diagnostic figure.

This is a code-path/recovery test, not a proof that the geophysical assumptions
are unique or correct for the real Moon. The forward and inverse grids are the
same (an "inverse crime"), which is appropriate for a compact regression test.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import numpy as np

import boule as bl
import harmonica as hm

from mohoinv_development_8 import MohoInversion, MohoLayer


SAVE_DPI = 600


def apply_plot_style() -> None:
    """Use the Nature-style settings from plot_all_figures_v2.ipynb."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.fontsize": 7,
            "savefig.dpi": SAVE_DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def get_diverging_cmap():
    """Match the notebook's preferred diverging colormap with its fallback."""
    try:
        import cmocean

        return cmocean.cm.balance
    except ImportError:
        return plt.get_cmap("coolwarm")


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate mohoinv_development_8 with a known synthetic model."
    )
    parser.add_argument("--grid-size", type=int, default=30)
    parser.add_argument(
        "--grid-spacing", type=float, default=1.0, help="Grid spacing in degrees"
    )
    parser.add_argument("--positive-relief-km", type=float, default=25.0)
    parser.add_argument("--negative-relief-km", type=float, default=22.0)
    parser.add_argument("--noise-std", type=float, default=0.20, help="mGal")
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--mu", type=float, default=0.0)
    parser.add_argument("--max-iter", type=int, default=15)
    parser.add_argument("--gtol", type=float, default=1e-5)
    parser.add_argument("--test-points", type=int, default=40)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("synthetic_validation_output"),
    )
    return parser.parse_args()


def rms(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values**2)))


def build_true_surface(
    lon: np.ndarray,
    lat: np.ndarray,
    positive_relief_m: float,
    negative_relief_m: float,
) -> np.ndarray:
    """Return two broad anomalies with at least 20 km of signed relief."""
    lon2d, lat2d = np.meshgrid(lon, lat)
    lon_span = float(np.ptp(lon))
    lat_span = float(np.ptp(lat))
    positive = positive_relief_m * np.exp(
        -((lon2d - (lon.min() + 0.64 * lon_span)) / (0.18 * lon_span)) ** 2
        - ((lat2d - (lat.min() + 0.65 * lat_span)) / (0.17 * lat_span)) ** 2
    )
    negative = negative_relief_m * np.exp(
        -((lon2d - (lon.min() + 0.28 * lon_span)) / (0.16 * lon_span)) ** 2
        - ((lat2d - (lat.min() + 0.30 * lat_span)) / (0.16 * lat_span)) ** 2
    )
    return positive - negative


def environment_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "harmonica": hm.__version__,
        "boule": bl.__version__,
        "numpy": np.__version__,
    }


def save_figure(
    png_output: Path,
    pdf_output: Path,
    lon: np.ndarray,
    lat: np.ndarray,
    true_surface: np.ndarray,
    recovered_surface: np.ndarray,
    residual: np.ndarray,
    rms_history: np.ndarray,
) -> None:
    apply_plot_style()
    model_limit = max(np.max(np.abs(true_surface)), np.max(np.abs(recovered_surface)))
    residual_limit = max(float(np.nanpercentile(np.abs(residual), 99)), 1e-6)
    diverging_cmap = get_diverging_cmap()

    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.4))
    fig.subplots_adjust(
        left=0.07, right=0.985, bottom=0.10, top=0.94, wspace=0.31, hspace=0.58
    )
    map_panels = [
        (
            axes[0, 0],
            true_surface / 1e3,
            "True Moho relief",
            "Moho relief (km)",
            model_limit / 1e3,
            diverging_cmap,
        ),
        (
            axes[0, 1],
            recovered_surface / 1e3,
            "Inverted Moho relief",
            "Moho relief (km)",
            model_limit / 1e3,
            diverging_cmap,
        ),
        (
            axes[0, 2],
            residual,
            "Final gravity residual",
            "Gravity residual (mGal)",
            residual_limit,
            "PuOr_r",
        ),
    ]
    for panel_index, (ax, values, title, label, limit, cmap) in enumerate(map_panels):
        image = ax.pcolormesh(
            lon,
            lat,
            values,
            shading="auto",
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        ax.grid(True, color="0.82", linewidth=0.45, linestyle="--")
        ax.tick_params(labelsize=7, width=0.5, length=2, direction="in")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.7)
        colorbar = fig.colorbar(
            image, ax=ax, orientation="horizontal", pad=0.18, fraction=0.055, aspect=24
        )
        colorbar.set_label(label, fontsize=8)
        colorbar.locator = mticker.MaxNLocator(nbins=5)
        colorbar.update_ticks()
        colorbar.ax.tick_params(labelsize=6.5, width=0.5, length=2)
        colorbar.outline.set_linewidth(0.5)
        add_panel_label(ax, f"({chr(ord('a') + panel_index)})")

    ax_convergence = axes[1, 0]
    iterations = np.arange(rms_history.size)
    ax_convergence.plot(
        iterations,
        rms_history,
        color="#2166AC",
        marker="o",
        linewidth=1.7,
        markersize=3.5,
    )
    ax_convergence.set_xlabel("Iteration")
    ax_convergence.set_ylabel("RMS (mGal)")
    ax_convergence.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
    ax_convergence.grid(True, color="0.88", linewidth=0.6, linestyle="--")
    ax_convergence.annotate(
        f"Initial = {rms_history[0]:.2f} mGal",
        xy=(iterations[0], rms_history[0]),
        xytext=(16, -12),
        textcoords="offset points",
        fontsize=7,
        ha="left",
        va="top",
    )
    ax_convergence.annotate(
        f"Final = {rms_history[-1]:.2f} mGal",
        xy=(iterations[-1], rms_history[-1]),
        xytext=(-5, 7),
        textcoords="offset points",
        fontsize=7,
        ha="right",
        va="bottom",
    )
    add_panel_label(ax_convergence, "(d)")

    ax_scatter = axes[1, 1]
    ax_scatter.scatter(
        true_surface / 1e3,
        recovered_surface / 1e3,
        s=9,
        color="#2166AC",
        alpha=0.72,
        edgecolors="none",
        rasterized=True,
    )
    lo = min(np.min(true_surface), np.min(recovered_surface)) / 1e3
    hi = max(np.max(true_surface), np.max(recovered_surface)) / 1e3
    margin = 0.04 * (hi - lo)
    ax_scatter.plot([lo, hi], [lo, hi], color="#D73027", linestyle="--", lw=1.1)
    ax_scatter.set_xlim(lo - margin, hi + margin)
    ax_scatter.set_ylim(lo - margin, hi + margin)
    ax_scatter.set_aspect("equal", adjustable="box")
    ax_scatter.set_xlabel("True relief (km)")
    ax_scatter.set_ylabel("Inverted relief (km)")
    ax_scatter.grid(True, color="0.88", linewidth=0.6, linestyle="--")
    add_panel_label(ax_scatter, "(e)")

    ax_histogram = axes[1, 2]
    residual_values = np.asarray(residual, dtype=float)
    latitude_weights = np.cos(np.deg2rad(lat))[:, None]
    residual_weights = np.broadcast_to(latitude_weights, residual_values.shape)
    keep = np.isfinite(residual_values) & np.isfinite(residual_weights)
    residual_flat = residual_values[keep]
    weight_flat = residual_weights[keep]
    residual_mean = float(np.average(residual_flat, weights=weight_flat))
    residual_std = float(
        np.sqrt(np.average((residual_flat - residual_mean) ** 2, weights=weight_flat))
    )
    residual_rms = float(
        np.sqrt(np.average(residual_flat**2, weights=weight_flat))
    )
    histogram_limit = max(float(np.max(np.abs(residual_flat))), 1e-6)
    histogram_bins = np.linspace(-histogram_limit, histogram_limit, 31)
    ax_histogram.hist(
        residual_flat,
        bins=histogram_bins,
        weights=weight_flat,
        density=True,
        histtype="step",
        color="#7B3294",
        linewidth=2.0,
    )
    ax_histogram.axvline(0, color="0.25", linewidth=0.8, linestyle="--")
    ax_histogram.axvline(residual_mean, color="#7B3294", linewidth=1.3)
    ax_histogram.set_xlabel("Gravity residual (mGal)")
    ax_histogram.set_ylabel("Probability density")
    ax_histogram.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax_histogram.grid(True, color="0.88", linewidth=0.6, linestyle="--")
    ax_histogram.text(
        0.05,
        0.84,
        f"$\\mu$ = {residual_mean:.2f} mGal\n"
        f"$\\sigma$ = {residual_std:.2f} mGal\n"
        f"RMS = {residual_rms:.2f} mGal",
        transform=ax_histogram.transAxes,
        ha="left",
        va="top",
        color="#7B3294",
        fontsize=7.5,
        fontweight="bold",
        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
    )
    add_panel_label(ax_histogram, "(f)")

    for ax in (ax_convergence, ax_scatter, ax_histogram):
        ax.tick_params(labelsize=7, direction="out")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.7)

    fig.savefig(
        png_output,
        dpi=SAVE_DPI,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.02,
    )
    fig.savefig(
        pdf_output,
        dpi=SAVE_DPI,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.02,
    )
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.grid_size < 4:
        raise ValueError("--grid-size must be at least 4")
    if args.grid_spacing <= 0:
        raise ValueError("--grid-spacing must be positive")
    if args.positive_relief_km < 20 or args.negative_relief_km < 20:
        raise ValueError("Both relief amplitudes must be at least 20 km")
    if args.noise_std < 0:
        raise ValueError("--noise-std must be non-negative")

    started = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lon = args.grid_spacing * np.arange(args.grid_size, dtype=float)
    lat = args.grid_spacing * (
        np.arange(args.grid_size, dtype=float) - 0.5 * (args.grid_size - 1)
    )
    shape = (lat.size, lon.size)
    reference = np.full(shape, -40_000.0)
    density_contrast = np.full(shape, 500.0)
    true_surface = build_true_surface(
        lon,
        lat,
        positive_relief_m=args.positive_relief_km * 1e3,
        negative_relief_m=args.negative_relief_km * 1e3,
    )

    true_layer = MohoLayer(
        lon=lon,
        lat=lat,
        height=10_000.0,
        reference=reference,
        surface=true_surface,
        density_contrast=density_contrast,
    )
    gravity_clean = true_layer.forward(quite=True)
    gravity_observed = gravity_clean + rng.normal(0.0, args.noise_std, shape)

    initial_layer = MohoLayer(
        lon=lon,
        lat=lat,
        height=10_000.0,
        reference=reference,
        surface=np.zeros(shape),
        density_contrast=density_contrast,
    )
    initial_residual = initial_layer.forward(quite=True) - gravity_observed
    inversion = MohoInversion(
        initial_layer,
        gravity_observed,
        max_iter=args.max_iter,
        mu=args.mu,
        quite=True,
    )
    recovered = inversion.inversion_gn(gtol=args.gtol)
    final_residual = inversion.residual_2d()

    model_error = recovered - true_surface
    correlation = float(np.corrcoef(true_surface.ravel(), recovered.ravel())[0, 1])

    test_lon = rng.uniform(lon.min(), lon.max(), args.test_points)
    test_lat = rng.uniform(lat.min(), lat.max(), args.test_points)
    test_true = true_layer.forward_testset(test_lon, test_lat, quite=True)
    test_pred = inversion.layer.forward_testset(test_lon, test_lat, quite=True)
    test_residual = test_pred - test_true

    initial_rms = rms(initial_residual)
    final_rms = rms(final_residual)
    model_rmse = rms(model_error)
    model_mae = float(np.mean(np.abs(model_error)))
    test_rmse = rms(test_residual)
    rms_history = np.asarray(inversion.rms_history, dtype=float)

    checks = {
        "all_outputs_finite": bool(
            np.isfinite(recovered).all()
            and np.isfinite(final_residual).all()
            and np.isfinite(test_residual).all()
        ),
        "gravity_rms_reduced": bool(final_rms < initial_rms),
        "accepted_rms_nonincreasing": bool(np.all(np.diff(rms_history) <= 1e-10)),
        "positive_model_correlation": bool(correlation >= 0.80),
        "model_rmse_below_1_km": bool(model_rmse <= 1_000.0),
    }
    passed = all(checks.values())

    summary = {
        "status": "PASS" if passed else "FAIL",
        "environment": environment_info(),
        "configuration": {
            "grid_size": args.grid_size,
            "grid_spacing_deg": args.grid_spacing,
            "positive_relief_km": args.positive_relief_km,
            "negative_relief_km": args.negative_relief_km,
            "true_surface_min_km": float(np.min(true_surface) / 1e3),
            "true_surface_max_km": float(np.max(true_surface) / 1e3),
            "true_surface_peak_to_peak_km": float(np.ptp(true_surface) / 1e3),
            "noise_std_mgal": args.noise_std,
            "seed": args.seed,
            "mu": args.mu,
            "max_iter": args.max_iter,
            "gtol": args.gtol,
            "test_points": args.test_points,
        },
        "metrics": {
            "initial_gravity_rms_mgal": initial_rms,
            "final_gravity_rms_mgal": final_rms,
            "gravity_rms_reduction_percent": 100.0 * (1.0 - final_rms / initial_rms),
            "model_rmse_m": model_rmse,
            "model_mae_m": model_mae,
            "model_correlation": correlation,
            "held_out_gravity_rmse_mgal": test_rmse,
            "accepted_iterations": int(max(rms_history.size - 1, 0)),
            "inversion_forward_calls": int(inversion.forward_calls),
            "inversion_forward_seconds": float(inversion.forward_seconds),
            "total_seconds": float(time.perf_counter() - started),
        },
        "checks": checks,
        "interpretation": (
            "Synthetic same-physics recovery test only; passing does not establish "
            "uniqueness or freedom from systematic error in lunar data."
        ),
    }

    summary_path = args.output_dir / "summary.json"
    figure_path = args.output_dir / "diagnostics.png"
    figure_pdf_path = args.output_dir / "diagnostics.pdf"
    arrays_path = args.output_dir / "arrays.npz"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        arrays_path,
        lon=lon,
        lat=lat,
        true_surface_m=true_surface,
        recovered_surface_m=recovered,
        model_error_m=model_error,
        gravity_clean_mgal=gravity_clean,
        gravity_observed_mgal=gravity_observed,
        final_residual_mgal=final_residual,
        rms_history_mgal=rms_history,
        test_lon=test_lon,
        test_lat=test_lat,
        test_true_mgal=test_true,
        test_predicted_mgal=test_pred,
    )
    save_figure(
        figure_path,
        figure_pdf_path,
        lon,
        lat,
        true_surface,
        recovered,
        final_residual,
        rms_history,
    )

    print("\nSynthetic validation summary")
    print("-" * 40)
    print(f"Status                     : {summary['status']}")
    print(f"Initial gravity RMS        : {initial_rms:.4f} mGal")
    print(f"Final gravity RMS          : {final_rms:.4f} mGal")
    print(f"Model RMSE                 : {model_rmse / 1e3:.4f} km")
    print(f"Model correlation          : {correlation:.5f}")
    print(f"Held-out gravity RMSE      : {test_rmse:.4f} mGal")
    print(f"Summary JSON               : {summary_path}")
    print(f"Diagnostic figure          : {figure_path}")
    print(f"Diagnostic figure (PDF)    : {figure_pdf_path}")
    print(f"Saved arrays               : {arrays_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
