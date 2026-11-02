"""Apollo-weighted uncertainty for the D-rho_m-porosity ensemble.

The script reads existing global inversion ``result.nc`` files.  It does not
run an inversion or draw figures.  The output layout is compatible with the
uncertainty cells in ``plot_v2/plot_all_figures_v2.ipynb``.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import re
from pathlib import Path

import numpy as np
import xarray as xr


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

SEISMIC = np.array([32.2, 29.4, 41.1])
SIGMA = np.array([6.7, 6.0, 10.6])
STATIONS = {
    "Apollo 12": {"lon_east": -23.422, "lat": -3.012,
                  "seismic_thick_km": 32.2, "sigma_km": 6.7},
    "Apollo 15": {"lon_east": 3.634, "lat": 26.132,
                  "seismic_thick_km": 29.4, "sigma_km": 6.0},
    "Apollo 16": {"lon_east": 15.498, "lat": -8.973,
                  "seismic_thick_km": 41.1, "sigma_km": 10.6},
}
RUN_RE = re.compile(
    r"^global_rho(?P<rho>\d+)_D(?P<D>\d+)_p(?P<p_int>\d+)p(?P<p_frac>\d+)$"
)


def parse_run_name(name):
    """Return mantle density, reference depth (km), and porosity."""
    match = RUN_RE.fullmatch(name)
    if match is None:
        return None
    porosity = float(f"{match.group('p_int')}.{match.group('p_frac')}")
    return (
        float(match.group("rho")),
        float(match.group("D")) / 1000.0,
        porosity,
    )


def periodic_bilinear(lat, lon, field, target_lat, target_lon):
    """Bilinearly interpolate a latitude-longitude field with periodic lon."""
    lat = np.asarray(lat, float)
    lon = np.mod(np.asarray(lon, float), 360.0)
    field = np.asarray(field, float)

    order = np.argsort(lon, kind="stable")
    lon, field = lon[order], field[:, order]
    # Remove a duplicated cyclic endpoint (for example both 0 and 360 deg).
    keep = np.r_[True, np.diff(lon) > 1e-12]
    lon, field = lon[keep], field[:, keep]
    lon_ext = np.r_[lon, lon[0] + 360.0]
    field_ext = np.c_[field, field[:, 0]]

    target_lon = float(target_lon) % 360.0
    if target_lon < lon_ext[0]:
        target_lon += 360.0
    j = int(np.clip(np.searchsorted(lon_ext, target_lon) - 1,
                    0, len(lon_ext) - 2))
    i = int(np.clip(np.searchsorted(lat, target_lat) - 1,
                    0, len(lat) - 2))
    tx = (target_lon - lon_ext[j]) / (lon_ext[j + 1] - lon_ext[j])
    ty = (target_lat - lat[i]) / (lat[i + 1] - lat[i])
    return float(
        (1 - tx) * (1 - ty) * field_ext[i, j]
        + tx * (1 - ty) * field_ext[i, j + 1]
        + (1 - tx) * ty * field_ext[i + 1, j]
        + tx * ty * field_ext[i + 1, j + 1]
    )


def weighted_step_percentile(stack, weights, q):
    """Weighted empirical-CDF percentile at every grid cell."""
    values = np.where(np.isfinite(stack), stack, np.inf)
    order = np.argsort(values, axis=0, kind="stable")
    sorted_values = np.take_along_axis(values, order, axis=0)
    grid_weights = np.broadcast_to(weights[:, None, None], stack.shape)
    sorted_weights = np.take_along_axis(grid_weights, order, axis=0)
    sorted_weights = np.where(np.isfinite(sorted_values), sorted_weights, 0.0)
    total = sorted_weights.sum(axis=0)
    cumulative = np.cumsum(sorted_weights, axis=0)
    index = np.argmax(cumulative >= q * total, axis=0)[None, ...]
    result = np.take_along_axis(sorted_values, index, axis=0)[0]
    result[total <= 0] = np.nan
    return result


def weighted_mean_std(stack, weights):
    """Posterior-weighted mean and 1-sigma spread at every grid cell."""
    finite = np.isfinite(stack)
    grid_weights = np.where(
        finite, np.broadcast_to(weights[:, None, None], stack.shape), 0.0
    )
    total = grid_weights.sum(axis=0)
    safe_total = np.where(total > 0, total, 1.0)
    mean = np.sum(np.where(finite, stack, 0.0) * grid_weights, axis=0) / safe_total
    variance = np.sum(
        np.where(finite, (stack - mean[None, ...]) ** 2, 0.0) * grid_weights,
        axis=0,
    ) / safe_total
    mean[total <= 0] = np.nan
    variance[total <= 0] = np.nan
    return mean, np.sqrt(np.maximum(variance, 0.0))


def main():
    parser = argparse.ArgumentParser(
        description="Apollo-weighted D-rho_m-porosity ensemble uncertainty"
    )
    parser.add_argument(
        "--input-dir", type=Path,
        default=PROJECT_ROOT / "golbal_data" / "ensemble_results",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=SCRIPT_DIR / "ensemble_result_v3",
    )
    args = parser.parse_args()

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
        parsed = parse_run_name(path.parent.name)
        rho_value, D_value, porosity_value = parsed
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
        is_valid = bool(np.isfinite(field).all() and np.nanmin(field) >= 0.0)
        valid.append(is_valid)
        station_values.append([
            periodic_bilinear(lat, lon, field, site["lat"], site["lon_east"])
            for site in STATIONS.values()
        ])

    stack = np.stack(fields)
    station_values = np.asarray(station_values)
    valid = np.asarray(valid, bool)
    chi2 = np.sum(((station_values - SEISMIC) / SIGMA) ** 2, axis=1)
    valid &= np.isfinite(chi2)
    if not valid.any():
        raise RuntimeError("No valid model remains")

    delta_chi2 = np.full(len(names), np.nan)
    delta_chi2[valid] = chi2[valid] - np.min(chi2[valid])
    weights = np.zeros(len(names))
    weights[valid] = np.exp(-0.5 * delta_chi2[valid])
    weights /= weights.sum()

    P16 = weighted_step_percentile(stack, weights, 0.16)
    P50 = weighted_step_percentile(stack, weights, 0.50)
    P84 = weighted_step_percentile(stack, weights, 0.84)
    lower = P50 - P16
    upper = P84 - P50
    halfwidth = 0.5 * (P84 - P16)
    weighted_mean, weighted_std = weighted_mean_std(stack, weights)
    mean_minus_1sigma = weighted_mean - weighted_std
    mean_plus_1sigma = weighted_mean + weighted_std

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_nc = args.output_dir / "result.nc"
    xr.Dataset(
        data_vars={
            "crust_thickness_km": (("lat", "lon"), P50,
                                   {"units": "km", "long_name": "weighted P50 crustal thickness"}),
            "P16": (("lat", "lon"), P16, {"units": "km"}),
            "P50": (("lat", "lon"), P50, {"units": "km"}),
            "P84": (("lat", "lon"), P84, {"units": "km"}),
            "uncertainty_lower": (("lat", "lon"), lower, {"units": "km"}),
            "uncertainty_upper": (("lat", "lon"), upper, {"units": "km"}),
            "uncertainty_halfwidth": (("lat", "lon"), halfwidth, {"units": "km"}),
            "weighted_mean": (("lat", "lon"), weighted_mean,
                              {"units": "km", "long_name": "posterior-weighted mean crustal thickness"}),
            "weighted_std_1sigma": (("lat", "lon"), weighted_std,
                                    {"units": "km", "long_name": "posterior-weighted 1-sigma model spread"}),
            "mean_minus_1sigma": (("lat", "lon"), mean_minus_1sigma, {"units": "km"}),
            "mean_plus_1sigma": (("lat", "lon"), mean_plus_1sigma, {"units": "km"}),
        },
        coords={"lat": reference_lat, "lon": reference_lon},
        attrs={
            "description": "Apollo-weighted D-rho_m-porosity ensemble; crust_thickness_km is P50",
            "quantile_method": "weighted empirical CDF (step)",
            "n_models_total": len(names),
            "n_models_valid": int(valid.sum()),
            "porosity_values": ",".join(f"{p:.2f}" for p in sorted(set(porosity))),
        },
    ).to_netcdf(result_nc)

    p50_station = np.array([
        periodic_bilinear(reference_lat, reference_lon, P50,
                          site["lat"], site["lon_east"])
        for site in STATIONS.values()
    ])
    p50_diff = p50_station - SEISMIC
    preferred_index = int(np.argmin(np.where(valid, chi2, np.inf)))
    metadata = {
        "description": "Apollo-weighted D-rho_m-porosity ensemble uncertainty output",
        "quantile_method": "step",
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
        "model_apollo_station_thickness_km": station_values,
        "minimum_chi2_model": {
            "name": names[preferred_index],
            "D_km": D_km[preferred_index],
            "mantle_rho_kgm3": rho_m[preferred_index],
            "porosity": porosity[preferred_index],
            "chi2": float(chi2[preferred_index]),
        },
        "ensemble_P50_apollo_thickness_km": p50_station,
        "seismic_scores": {
            "chi2": float(np.sum((p50_diff / SIGMA) ** 2)),
            "mae": float(np.mean(np.abs(p50_diff))),
            "rmse": float(np.sqrt(np.mean(p50_diff ** 2))),
            "bias": float(np.mean(p50_diff)),
        },
        "field_variables_in_result_nc": [
            "crust_thickness_km", "P16", "P50", "P84",
            "uncertainty_lower", "uncertainty_upper", "uncertainty_halfwidth",
            "weighted_mean", "weighted_std_1sigma",
            "mean_minus_1sigma", "mean_plus_1sigma",
        ],
        "limitations": (
            "Uncertainty represents only the existing D-rho_m-porosity ensemble "
            "constrained by Apollo 12/15/16; it is not total model uncertainty."
        ),
    }
    with open(args.output_dir / "other_data.pkl", "wb") as stream:
        pickle.dump(metadata, stream, protocol=pickle.HIGHEST_PROTOCOL)

    with open(args.output_dir / "model_scores.csv", "w", newline="",
              encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "model", "porosity", "D_km", "rho_m_kgm3", "valid", "chi2",
            "delta_chi2", "weight", "Apollo12_km", "Apollo15_km", "Apollo16_km",
        ])
        for i, name in enumerate(names):
            writer.writerow([
                name, porosity[i], D_km[i], rho_m[i], valid[i], chi2[i],
                delta_chi2[i], weights[i], *station_values[i],
            ])

    print(f"Models: {len(names)}; valid: {valid.sum()}")
    print(f"Porosity values: {sorted(set(porosity))}")
    print(f"Weight sum: {weights.sum():.12f}")
    print(f"Saved: {result_nc}")
    print(f"Saved: {args.output_dir / 'other_data.pkl'}")
    print(f"Saved: {args.output_dir / 'model_scores.csv'}")


if __name__ == "__main__":
    main()
