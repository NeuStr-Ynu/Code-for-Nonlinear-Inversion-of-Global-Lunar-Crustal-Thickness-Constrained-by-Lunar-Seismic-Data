"""Global 68.27% HPD model ensemble from existing inversion results.

No inversion is run here.  Valid complete models are weighted with Apollo
12/15/16 constraints, ranked globally, and retained until their cumulative
posterior probability reaches 68.27%.  The output contains the actual MAP
model and the pointwise envelope of the selected complete models.
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import xarray as xr

from ensemble_uncertainty_v3 import (
    SEISMIC,
    SIGMA,
    STATIONS,
    parse_run_name,
    periodic_bilinear,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
HPD_TARGET = 0.6827


def select_global_hpd(weights, valid, target=HPD_TARGET):
    """Select complete models by descending global posterior weight."""
    candidates = np.where(valid & np.isfinite(weights) & (weights > 0))[0]
    if candidates.size == 0:
        raise RuntimeError("No positive-weight valid model remains")
    order = candidates[np.argsort(weights[candidates])[::-1]]
    cumulative = np.cumsum(weights[order])
    count = int(np.searchsorted(cumulative, target, side="left") + 1)
    selected = order[:count]
    in_hpd = np.zeros(weights.size, dtype=bool)
    in_hpd[selected] = True
    return selected, in_hpd, float(cumulative[count - 1])


def main():
    parser = argparse.ArgumentParser(
        description="Build a global 68.27% HPD envelope from existing models"
    )
    parser.add_argument(
        "--input-dir", type=Path,
        default=PROJECT_ROOT / "golbal_data" / "ensemble_results",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=SCRIPT_DIR / "ensemble_result_v4",
    )
    parser.add_argument(
        "--hpd-probability", type=float, default=HPD_TARGET,
        help="Target cumulative posterior probability (default: 0.6827)",
    )
    args = parser.parse_args()
    if not 0 < args.hpd_probability <= 1:
        raise ValueError("--hpd-probability must lie in (0, 1]")

    candidates = sorted(args.input_dir.glob("global_rho*_D*_p*/result.nc"))
    files = [path for path in candidates if parse_run_name(path.parent.name)]
    if not files:
        raise FileNotFoundError(f"No ensemble result.nc found under {args.input_dir}")

    names = []
    D_km = []
    rho_m = []
    porosity = []
    fields = []
    station_values = []
    valid = []
    reference_lat = reference_lon = None

    for path in files:
        rho_value, D_value, porosity_value = parse_run_name(path.parent.name)
        with xr.open_dataset(path) as ds:
            field = (ds["crust_thickness_km"]
                     .transpose("lat", "lon").values.astype(float))
            lat = ds["lat"].values.astype(float)
            lon = ds["lon"].values.astype(float)
        if lat[0] > lat[-1]:
            lat, field = lat[::-1], field[::-1]
        if reference_lat is None:
            reference_lat, reference_lon = lat, lon
        elif not (np.array_equal(lat, reference_lat)
                  and np.array_equal(lon, reference_lon)):
            raise ValueError(f"Grid mismatch: {path}")

        names.append(path.parent.name)
        D_km.append(D_value)
        rho_m.append(rho_value)
        porosity.append(porosity_value)
        fields.append(field)
        valid.append(bool(np.isfinite(field).all() and np.nanmin(field) >= 0.0))
        station_values.append([
            periodic_bilinear(lat, lon, field, site["lat"], site["lon_east"])
            for site in STATIONS.values()
        ])

    stack = np.stack(fields)
    station_values = np.asarray(station_values)
    valid = np.asarray(valid, dtype=bool)
    chi2 = np.sum(((station_values - SEISMIC) / SIGMA) ** 2, axis=1)
    valid &= np.isfinite(chi2)
    if not valid.any():
        raise RuntimeError("No valid model remains")

    delta_chi2 = np.full(len(names), np.nan)
    delta_chi2[valid] = chi2[valid] - np.min(chi2[valid])
    weights = np.zeros(len(names))
    weights[valid] = np.exp(-0.5 * delta_chi2[valid])
    weights /= weights.sum()

    selected, in_hpd, achieved_probability = select_global_hpd(
        weights, valid, args.hpd_probability
    )
    map_index = int(np.argmax(weights))
    selected_stack = stack[selected]
    hpd_min = np.min(selected_stack, axis=0)
    hpd_max = np.max(selected_stack, axis=0)
    hpd_width = hpd_max - hpd_min
    hpd_halfwidth = 0.5 * hpd_width
    map_field = stack[map_index]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_nc = args.output_dir / "result.nc"
    xr.Dataset(
        data_vars={
            "crust_thickness_km": (
                ("lat", "lon"), map_field,
                {"units": "km", "long_name": "MAP complete-model crustal thickness"},
            ),
            "map_crust_thickness": (
                ("lat", "lon"), map_field,
                {"units": "km", "long_name": "MAP complete-model crustal thickness"},
            ),
            "hpd_min": (
                ("lat", "lon"), hpd_min,
                {"units": "km", "long_name": "pointwise minimum of HPD model set"},
            ),
            "hpd_max": (
                ("lat", "lon"), hpd_max,
                {"units": "km", "long_name": "pointwise maximum of HPD model set"},
            ),
            "hpd_width": (
                ("lat", "lon"), hpd_width,
                {"units": "km", "long_name": "HPD model-envelope width"},
            ),
            "hpd_halfwidth": (
                ("lat", "lon"), hpd_halfwidth,
                {"units": "km", "long_name": "half-width of HPD model envelope"},
            ),
        },
        coords={"lat": reference_lat, "lon": reference_lon},
        attrs={
            "description": "MAP complete model and global HPD model envelope",
            "weight_definition": "exp(-0.5 * delta_chi2), equal prior per grid model",
            "hpd_target_probability": float(args.hpd_probability),
            "hpd_achieved_probability": achieved_probability,
            "hpd_selection": "valid complete models ranked by descending global weight",
            "n_models_total": len(names),
            "n_models_valid": int(valid.sum()),
            "n_models_hpd": int(in_hpd.sum()),
            "map_model_name": names[map_index],
        },
    ).to_netcdf(result_nc)

    map_station = station_values[map_index]
    map_diff = map_station - SEISMIC
    metadata = {
        "description": "Global HPD complete-model ensemble uncertainty output",
        "apollo_sites": STATIONS,
        "model_names": names,
        "model_D_km": np.asarray(D_km),
        "model_mantle_rho_kgm3": np.asarray(rho_m),
        "model_porosity": np.asarray(porosity),
        "porosity_values": np.asarray(sorted(set(porosity))),
        "model_valid": valid,
        "model_chi2": chi2,
        "model_delta_chi2": delta_chi2,
        "model_weight": weights,
        "model_in_hpd": in_hpd,
        "model_apollo_station_thickness_km": station_values,
        "hpd_target_probability": float(args.hpd_probability),
        "hpd_achieved_probability": achieved_probability,
        "hpd_model_count": int(in_hpd.sum()),
        "hpd_model_names": [names[i] for i in selected],
        "hpd_weight_threshold": float(weights[selected[-1]]),
        "map_model": {
            "index": map_index,
            "name": names[map_index],
            "D_km": D_km[map_index],
            "mantle_rho_kgm3": rho_m[map_index],
            "porosity": porosity[map_index],
            "chi2": float(chi2[map_index]),
            "weight": float(weights[map_index]),
            "apollo_station_thickness_km": map_station,
        },
        "map_seismic_scores": {
            "chi2": float(chi2[map_index]),
            "mae": float(np.mean(np.abs(map_diff))),
            "rmse": float(np.sqrt(np.mean(map_diff ** 2))),
            "bias": float(np.mean(map_diff)),
        },
        "field_variables_in_result_nc": [
            "crust_thickness_km", "map_crust_thickness", "hpd_min",
            "hpd_max", "hpd_width", "hpd_halfwidth",
        ],
        "limitations": (
            "The envelope is the pointwise range of the globally selected HPD "
            "complete-model set. It is not a pointwise percentile interval or total uncertainty."
        ),
    }
    with open(args.output_dir / "other_data.pkl", "wb") as stream:
        pickle.dump(metadata, stream, protocol=pickle.HIGHEST_PROTOCOL)

    with open(args.output_dir / "model_scores.csv", "w", newline="",
              encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "model", "porosity", "D_km", "rho_m_kgm3", "valid", "chi2",
            "delta_chi2", "weight", "in_global_hpd", "Apollo12_km",
            "Apollo15_km", "Apollo16_km",
        ])
        for i, name in enumerate(names):
            writer.writerow([
                name, porosity[i], D_km[i], rho_m[i], valid[i], chi2[i],
                delta_chi2[i], weights[i], in_hpd[i], *station_values[i],
            ])

    print(f"Models: {len(names)}; valid: {valid.sum()}")
    print(f"MAP model: {names[map_index]} (weight={weights[map_index]:.6f})")
    print(
        f"Global HPD: {in_hpd.sum()} models, target={args.hpd_probability:.4f}, "
        f"achieved={achieved_probability:.6f}"
    )
    print(f"Saved: {result_nc}")
    print(f"Saved: {args.output_dir / 'other_data.pkl'}")
    print(f"Saved: {args.output_dir / 'model_scores.csv'}")


if __name__ == "__main__":
    main()
