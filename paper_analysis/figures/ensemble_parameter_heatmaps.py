"""Plot one global parameter-search heatmap for each porosity value."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np


RUN_RE = re.compile(
    r"^global_rho(?P<rho>\d+)_D(?P<D>\d+)_p(?P<p_int>\d+)p(?P<p_frac>\d+)$"
)


def _parse_name(name):
    match = RUN_RE.fullmatch(name)
    if match is None:
        return None
    return {
        "rho_m": float(match.group("rho")),
        "D_km": float(match.group("D")) / 1000.0,
        "porosity": float(f"{match.group('p_int')}.{match.group('p_frac')}"),
    }


def load_ensemble_scores(input_dir):
    """Load Apollo MAE and validity for every ensemble model."""
    rows = []
    for folder in sorted(Path(input_dir).glob("global_rho*_D*_p*")):
        parsed = _parse_name(folder.name)
        metadata_path = folder / "other_data.pkl"
        if parsed is None or not metadata_path.exists():
            continue
        with open(metadata_path, "rb") as stream:
            metadata = pickle.load(stream)
        row = dict(parsed)
        row.update({
            "name": folder.name,
            "mae_km": float(metadata["seismic_scores"]["mae"]) / 1000.0,
            "valid": bool(metadata.get(
                "model_valid",
                metadata.get("all_finite", True)
                and not metadata.get("has_negative_thickness", False),
            )),
        })
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No ensemble metadata found under {input_dir}")
    return rows


def plot_porosity_heatmaps(input_dir, png_path, pdf_path=None, *, cmap="PuBu", dpi=600):
    """Create a 2x2 MAE heatmap with one panel per porosity value."""
    import matplotlib.pyplot as plt

    rows = load_ensemble_scores(input_dir)
    porosities = sorted({row["porosity"] for row in rows})
    if len(porosities) != 4:
        raise ValueError(f"Expected 4 porosity values, found {porosities}")

    valid_mae = np.array([row["mae_km"] for row in rows if row["valid"]])
    if valid_mae.size == 0:
        raise RuntimeError("No valid ensemble model is available for plotting")
    vmin, vmax = float(valid_mae.min()), float(valid_mae.max())

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.0), sharex=True, sharey=True)
    panel_labels = "abcd"
    image = None
    best_rows = []

    for panel_index, (ax, porosity) in enumerate(zip(axes.flat, porosities)):
        subset = [row for row in rows if np.isclose(row["porosity"], porosity)]
        D_values = np.array(sorted({row["D_km"] for row in subset}))
        rho_values = np.array(sorted({row["rho_m"] for row in subset}))
        mae = np.full((rho_values.size, D_values.size), np.nan)
        valid = np.zeros_like(mae, dtype=bool)

        for row in subset:
            i = int(np.where(np.isclose(rho_values, row["rho_m"]))[0][0])
            j = int(np.where(np.isclose(D_values, row["D_km"]))[0][0])
            mae[i, j] = row["mae_km"]
            valid[i, j] = row["valid"]

        image = ax.pcolormesh(
            D_values, rho_values, np.where(valid, mae, np.nan),
            cmap=cmap, shading="auto", vmin=vmin, vmax=vmax,
        )
        finite = np.isfinite(mae) & valid
        if finite.any():
            levels = np.linspace(vmin, vmax, 7)[1:-1]
            if np.nanmin(mae[finite]) < np.nanmax(mae[finite]):
                contours = ax.contour(
                    D_values, rho_values, np.where(valid, mae, np.nan),
                    levels=levels, colors="white", linewidths=0.55, alpha=0.65,
                )
                ax.clabel(contours, fmt="%.2f", fontsize=7, inline=True)

            best = min((row for row in subset if row["valid"]),
                       key=lambda row: row["mae_km"])
            best_rows.append(best)
            ax.scatter(
                best["D_km"], best["rho_m"], marker="*", s=220,
                color="#FF3333", edgecolors="white", linewidths=0.7, zorder=6,
                label=(f"Best: D={best['D_km']:g} km\n"
                       f"$\\rho_m$={best['rho_m']:.0f} kg m$^{{-3}}$\n"
                       f"MAE={best['mae_km']:.2f} km"),
            )
            ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88)

        invalid_i, invalid_j = np.where(np.isfinite(mae) & ~valid)
        if invalid_i.size:
            ax.scatter(D_values[invalid_j], rho_values[invalid_i], marker="x",
                       color="#666666", s=36, linewidths=1.0, zorder=7)

        ax.set_title(f"Porosity = {porosity:.2f}", fontsize=12)
        ax.text(-0.12, 1.06, f"({panel_labels[panel_index]})",
                transform=ax.transAxes, fontsize=12, fontweight="bold",
                ha="left", va="bottom")
        ax.set_xticks(D_values)
        ax.set_yticks(rho_values)
        ax.tick_params(labelsize=9, direction="out", width=0.7, length=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    for ax in axes[-1, :]:
        ax.set_xlabel("Reference Moho depth  $D$  (km)", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mantle density  $\\rho_m$  (kg m$^{-3}$)", fontsize=11)

    fig.subplots_adjust(left=0.10, right=0.87, bottom=0.10, top=0.93,
                        wspace=0.16, hspace=0.23)
    colorbar_ax = fig.add_axes([0.895, 0.16, 0.018, 0.68])
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("Apollo 12/15/16 MAE  (km)", fontsize=11)
    colorbar.ax.tick_params(labelsize=9, width=0.5, length=2)

    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white",
                pad_inches=0.02)
    if pdf_path is not None:
        pdf_path = Path(pdf_path)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight", facecolor="white",
                    pad_inches=0.02)
    return fig, rows, best_rows
