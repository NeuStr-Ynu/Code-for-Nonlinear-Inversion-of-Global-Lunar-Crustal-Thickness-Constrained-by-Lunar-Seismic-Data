"""Global one-at-a-time (OAT) sensitivity analysis for lunar Moho inversion.

Baseline
--------
The baseline is this project's current best-fit global model: D = 35 km,
rho_m = 3300 kg/m3, porosity = 0.10.  The separate porosity sweep has already
been completed, so this driver keeps porosity fixed and varies the remaining
OAT parameters.  Every non-baseline run changes exactly one parameter.  The
baseline values can be overridden from the command line
(``--baseline-depth-km``, ``--baseline-mantle-rho``, ``--baseline-porosity``).

How this driver fits the project
--------------------------------
It mirrors ``golbal_main/global_inversion_main.py`` (same density/topography
inputs, same global target grid, same mare and lateral-density corrections,
same Apollo 12/15/16 scoring) but runs the newer ``mohoinv_development_8`` core
and keeps every run in its own directory with atomic checkpointing.

Project modules used (unchanged by this driver):
    mohoinv_development_8.py : MohoLayer / MohoInversion
    cal_input_signal.py      : cal_bourguer_sphercial / load_mare_thickness_txt
    crust_utils.py           : compute_crust_thickness

``cal_input_signal.apply_mare_correction`` is fixed to a 2850 kg/m3 basalt
density and a unit thickness scale, so the OAT parameters ``mare_scale`` and
``mare_rho_kgm3`` are reproduced by :func:`mare_correction` below with the same
tesseroid geometry and the same ``density = rho_mare - rho_crust_eff``
convention.  The effective crustal density is scaled once by
The OAT parameter ``rho_crust_anomaly_scale`` changes only the amplitude of
the lateral crustal-density anomaly.  The global mean crustal density remains
unchanged and is used consistently for the mare correction and the inversion
density contrast.  Thus a scale of zero removes lateral density variations
without setting the physical crustal density to zero.

Two environment quirks are handled at start-up:

* ``pyshtools`` imports ``pygmt`` (Generic Mapping Tools) merely to enable its
  optional pygmt plotting helpers.  This driver never uses GMT, so that
  optional import is blocked and pyshtools falls back to its cartopy /
  matplotlib path -- no GMT session is started and no "PSL_UTF-8" banner is
  printed.
* The inversion core prints symbols the Windows console code page cannot always
  encode, so the stream error handler is relaxed (same trick as
  ``oat_sensitivity_analysis.py``).

No inversion is started on import.  Use ``--list-runs`` or ``--dry-run`` before
requesting an expensive full-resolution run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import boule as bl
import harmonica as hm


# The repository root is the directory that holds this file, ``cal_input_signal``,
# ``mohoinv_development_8``, ``Grid_mare_Du_Te40.txt`` and the GRAIL archive.
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE
sys.path.insert(0, str(HERE))

# Block the *optional* pygmt/gmt import before pyshtools is loaded.  pyshtools
# wraps it in ``try: import pygmt ... except ModuleNotFoundError``, so leaving
# None in ``sys.modules`` makes it take the no-pygmt branch: GMT is never
# started (no broken-install banner) and plotting still works through cartopy
# and matplotlib.  This driver itself does no plotting at all.
for _blocked_optional in ("pygmt", "gmt"):
    sys.modules.setdefault(_blocked_optional, None)
del _blocked_optional

from mohoinv_development_8 import MohoInversion, MohoLayer
from cal_input_signal import cal_bourguer_sphercial, load_mare_thickness_txt
from crust_utils import compute_crust_thickness


R_MOON = float(bl.Moon2015.mean_radius)
ANALYSIS_VERSION = "global-oat-v2-density-anomaly-scale"
REQUIRED_OUTPUTS = ("result.nc", "residual.nc", "other_data.pkl", "manifest.json")

DEFAULT_DENSITY_FILE = (
    PROJECT_ROOT
    / "GRAILCrustalThicknessArchive"
    / "GRAILCrustalThicknessArchive"
    / "Data"
    / "grain_density_310.sh"
)
DEFAULT_MARE_FILE = PROJECT_ROOT / "Grid_mare_Du_Te40.txt"


APOLLO_SITES = {
    "Apollo 12": {"lon_east": -23.422, "lat": -3.012, "thick_m": 32.2e3},
    "Apollo 15": {"lon_east": 3.634, "lat": 26.132, "thick_m": 29.4e3},
    "Apollo 16": {"lon_east": 15.498, "lat": -8.973, "thick_m": 41.1e3},
}


@dataclass(frozen=True)
class OATConfig:
    run_id: str
    oat_parameter: str
    oat_value: float | str
    reference_depth_m: float = 35_000.0
    mantle_rho_kgm3: float = 3300.0
    porosity: float = 0.10
    mu: float = 1e-10
    mare_scale: float = 1.0
    mare_rho_kgm3: float = 2850.0
    rho_crust_anomaly_scale: float = 1.0
    obs_height_m: float = 30_000.0
    lmax: int = 310
    max_iter: int = 20
    gtol: float = 0.05
    grid_step_deg: float = 1.0


BASELINE = OATConfig("oat_baseline", "baseline", "baseline")


def _enable_lenient_console_encoding() -> None:
    """Let the console print symbols its code page lacks instead of raising."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except Exception:
            pass


def build_oat_runs(
    grid_step_deg: float,
    baseline: OATConfig = BASELINE,
) -> list[OATConfig]:
    """Return baseline plus OAT runs; no Cartesian product is generated."""
    base = replace(baseline, grid_step_deg=grid_step_deg)
    return [
        base,
        replace(base, run_id="oat_mu_1e-11", oat_parameter="mu",
                oat_value=1e-11, mu=1e-11),
        replace(base, run_id="oat_mu_1e-9", oat_parameter="mu",
                oat_value=1e-9, mu=1e-9),
        replace(base, run_id="oat_mare_scale_0", oat_parameter="mare_scale",
                oat_value=0.0, mare_scale=0.0),
        replace(base, run_id="oat_mare_scale_0p5", oat_parameter="mare_scale",
                oat_value=0.5, mare_scale=0.5),
        replace(base, run_id="oat_mare_scale_1p5", oat_parameter="mare_scale",
                oat_value=1.5, mare_scale=1.5),
        replace(base, run_id="oat_mare_rho_2750", oat_parameter="mare_rho_kgm3",
                oat_value=2750.0, mare_rho_kgm3=2750.0),
        replace(base, run_id="oat_mare_rho_2950", oat_parameter="mare_rho_kgm3",
                oat_value=2950.0, mare_rho_kgm3=2950.0),
        replace(base, run_id="oat_rho_crust_anomaly_scale_0",
                oat_parameter="rho_crust_anomaly_scale", oat_value=0.0,
                rho_crust_anomaly_scale=0.0),
        replace(base, run_id="oat_rho_crust_anomaly_scale_0p5",
                oat_parameter="rho_crust_anomaly_scale", oat_value=0.5,
                rho_crust_anomaly_scale=0.5),
        replace(base, run_id="oat_rho_crust_anomaly_scale_1p5",
                oat_parameter="rho_crust_anomaly_scale", oat_value=1.5,
                rho_crust_anomaly_scale=1.5),
    ]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def canonical_json(data: Any) -> str:
    return json.dumps(_jsonable(data), sort_keys=True, separators=(",", ":"))


def sha256_dict(data: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    """Cheap but stable input identity without hashing a potentially huge file."""
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns}


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(_jsonable(data), stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_pickle(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_netcdf(path: Path, dataset: xr.Dataset) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the ``.nc`` suffix on the temporary file so xarray can still infer a
    # NetCDF engine; only the final rename is atomic.
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    dataset.to_netcdf(tmp)
    os.replace(tmp, path)


def load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as stream:
        value = json.load(stream)
    return set(value)


def _lon_to_360(lon: float) -> float:
    return float(lon % 360.0)


def build_global_grid(step_deg: float) -> tuple[np.ndarray, np.ndarray]:
    n_lon_edges = int(round(360.0 / step_deg)) + 1
    n_lat_edges = int(round(180.0 / step_deg)) + 1
    if n_lon_edges % 2 == 0:
        n_lon_edges += 1
    if n_lat_edges % 2 == 0:
        n_lat_edges += 1
    lon_edges = np.linspace(0.0, 360.0, n_lon_edges)
    lon_edges[-1] = 359.99999
    lat_edges = np.linspace(-90.0, 90.0, n_lat_edges)
    return (0.5 * (lon_edges[:-1] + lon_edges[1:]),
            0.5 * (lat_edges[:-1] + lat_edges[1:]))


def to_360_unique(da: xr.DataArray) -> xr.DataArray:
    converted = da.assign_coords(lon=np.mod(da.lon.values, 360.0)).sortby("lon")
    _, indices = np.unique(np.round(converted.lon.values, 10), return_index=True)
    return converted.isel(lon=np.sort(indices))


def area_weights(lat: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], shape).copy()


def weighted_stats(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict[str, float]:
    field = np.asarray(field, dtype=float)
    lon360 = np.mod(np.asarray(lon, dtype=float), 360.0)
    weights = area_weights(np.asarray(lat, dtype=float), field.shape)
    finite = np.isfinite(field) & np.isfinite(weights) & (weights >= 0)

    def stats(mask: np.ndarray) -> tuple[float, float]:
        keep = finite & mask
        values, w = field[keep], weights[keep]
        mean = float(np.average(values, weights=w))
        std = float(np.sqrt(np.average((values - mean) ** 2, weights=w)))
        return mean, std

    all_mask = np.ones(field.shape, dtype=bool)
    lon2d = np.broadcast_to(lon360[None, :], field.shape)
    far = (lon2d > 90.0) & (lon2d < 270.0)
    near = ~far
    global_mean, global_std = stats(all_mask)
    near_mean, _ = stats(near)
    far_mean, _ = stats(far)
    return {
        "area_weighted_mean": global_mean,
        "area_weighted_std": global_std,
        "nearside_area_weighted_mean": near_mean,
        "farside_area_weighted_mean": far_mean,
        "nearside_minus_farside": near_mean - far_mean,
    }


def complete_config(config: OATConfig, density_file: Path, mare_file: Path) -> dict[str, Any]:
    data = asdict(config)
    data.update({
        "analysis_version": ANALYSIS_VERSION,
        "density_file": file_identity(density_file),
        "mare_file": file_identity(mare_file),
    })
    return data


def preprocessing_key(config: OATConfig, density_file: Path, mare_file: Path) -> str:
    relevant = {
        "porosity": config.porosity,
        "reference_depth_m": config.reference_depth_m,
        "mare_scale": config.mare_scale,
        "mare_rho_kgm3": config.mare_rho_kgm3,
        "rho_crust_anomaly_scale": config.rho_crust_anomaly_scale,
        "obs_height_m": config.obs_height_m,
        "lmax": config.lmax,
        "grid_step_deg": config.grid_step_deg,
        "density_file": file_identity(density_file),
        "mare_file": file_identity(mare_file),
    }
    return sha256_dict(relevant)[:20]


def mare_correction(
    ba: xr.DataArray,
    topo: xr.DataArray,
    density_eff: xr.DataArray,
    mare_km: xr.DataArray,
    config: OATConfig,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Remove the mare-basalt gravity effect with OAT-scaled thickness/density.

    This is ``cal_input_signal.apply_mare_correction`` with the two frozen
    constants exposed: the mare thickness is ``mare_km * 1000 * mare_scale``
    (the source file is in kilometres) and the density contrast uses
    ``mare_rho_kgm3`` instead of the hard-coded 2850 kg/m3.
    """
    lon = ba.lon.values.astype(float)
    lat = ba.lat.values.astype(float)
    lon2d, lat2d = np.meshgrid(lon, lat)

    surface = topo.values
    reference = surface - mare_km.values * 1e3 * config.mare_scale
    rho_mare = config.mare_rho_kgm3 - density_eff.values

    mare_layer = hm.tesseroid_layer(
        (lon, lat),
        surface=surface,
        reference=reference,
        properties={"density": rho_mare},
    )
    coordinates = (lon2d, lat2d,
                   (R_MOON + config.obs_height_m) * np.ones_like(lon2d))
    g_mare = mare_layer.tesseroid_layer.gravity(
        coordinates, field="g_z", progressbar=False
    )
    g_mare_xr = xr.DataArray(
        g_mare, dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
        name="g_mare", attrs={"units": "mGal"},
    )
    ba_no_mare_xr = xr.DataArray(
        ba.values - g_mare_xr.values,
        dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
        name="base_gravity", attrs={"units": "mGal"},
    )
    return ba_no_mare_xr, g_mare_xr


def preprocess(
    config: OATConfig,
    cache_dir: Path,
    density_file: Path,
    mare_file: Path,
) -> dict[str, xr.DataArray]:
    """Build or load a cache that is isolated by every physical input setting."""
    expected = {
        "base_gravity": cache_dir / "base_gravity.nc",
        "topography": cache_dir / "topography.nc",
        "density_crust": cache_dir / "density_crust.nc",
        "mare_thickness": cache_dir / "mare_thickness_scaled.nc",
        "input_gravity": cache_dir / "input_gravity.nc",
    }
    if all(path.exists() for path in expected.values()):
        return {name: xr.load_dataset(path)[name] for name, path in expected.items()}

    cache_dir.mkdir(parents=True, exist_ok=True)
    ba, topo, density = cal_bourguer_sphercial(
        obs_height=config.obs_height_m,
        density_filename=str(density_file),
        porosity=config.porosity,
        lmax=config.lmax,
    )
    lon, lat = build_global_grid(config.grid_step_deg)
    ba = to_360_unique(ba).interp(lat=lat, lon=lon,
                                  kwargs={"fill_value": "extrapolate"})
    topo = to_360_unique(topo).interp(lat=lat, lon=lon,
                                      kwargs={"fill_value": "extrapolate"})
    density = to_360_unique(density).interp(lat=lat, lon=lon,
                                            kwargs={"fill_value": "extrapolate"})
    mare_original = load_mare_thickness_txt(str(mare_file))
    mare_original = to_360_unique(mare_original).interp(
        lat=lat, lon=lon, kwargs={"fill_value": "extrapolate"}
    )
    mare_scaled = mare_original * config.mare_scale
    mare_scaled.name = "mare_thickness"

    # Keep the physical effective crustal density unchanged.  The OAT scale is
    # applied only to deviations from its area-weighted global mean below.
    density_eff = density.copy()
    density_eff.name = "density_crust"

    # The correction function receives the unscaled mare thickness plus the
    # OAT scale, so thickness is changed inside the physical tesseroid
    # calculation rather than applied to the final Moho map.
    ba_no_mare, _ = mare_correction(ba, topo, density_eff, mare_original, config)
    ba_no_mare.name = "base_gravity"

    weights = np.cos(np.deg2rad(density_eff.lat))
    density_mean = density_eff.weighted(weights).mean(("lat", "lon"))
    anomaly = (
        density_eff - density_mean
    ) * config.rho_crust_anomaly_scale
    shape = anomaly.shape
    lon2d, lat2d = np.meshgrid(lon, lat)
    layer = hm.tesseroid_layer(
        (lon, lat),
        surface=(R_MOON - config.reference_depth_m) * np.ones(shape),
        reference=R_MOON * np.ones(shape),
        properties={"density": anomaly.values},
    )
    coordinates = (
        lon2d, lat2d,
        (R_MOON + config.obs_height_m) * np.ones(shape),
    )
    g_lateral = layer.tesseroid_layer.gravity(
        coordinates, field="g_z", progressbar=False
    )
    input_gravity = xr.DataArray(
        ba_no_mare.values - g_lateral,
        dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
        name="input_gravity", attrs={"units": "mGal"},
    )
    topo.name = "topography"

    values = {
        "base_gravity": ba_no_mare,
        "topography": topo,
        "density_crust": density_eff,
        "mare_thickness": mare_scaled,
        "input_gravity": input_gravity,
    }
    for name, da in values.items():
        atomic_netcdf(expected[name], da.to_dataset(name=name))
    atomic_json(cache_dir / "cache_manifest.json", {
        "analysis_version": ANALYSIS_VERSION,
        "config": asdict(config),
        "created_at": utc_now(),
        "files": [path.name for path in expected.values()],
    })
    return values


def get_apollo_topography(topo: xr.DataArray) -> list[float]:
    """Sample topography at the Apollo sites (relative to the mean sphere, m).

    ``fill_value="extrapolate"`` keeps the sampling valid at the 0/360 seam of
    coarse test grids, where a nearest-cell lookup can fall outside the grid.
    """
    values = []
    for site in APOLLO_SITES.values():
        value = float(topo.interp(
            lat=site["lat"], lon=_lon_to_360(site["lon_east"]), method="linear",
            kwargs={"fill_value": "extrapolate"},
        ).values)
        if abs(value) > 1e6:
            value -= R_MOON
        values.append(value)
    return values


def is_complete(run_dir: Path, config_sha: str) -> bool:
    if not all((run_dir / name).exists() for name in REQUIRED_OUTPUTS):
        return False
    try:
        with open(run_dir / "manifest.json", encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("status") != "complete":
            return False
        if manifest.get("config_sha256") != config_sha:
            return False
        with xr.open_dataset(run_dir / "result.nc") as ds:
            if "crust_thickness_km" not in ds:
                return False
            ds["crust_thickness_km"].load()
        with xr.open_dataset(run_dir / "residual.nc") as ds:
            if "residual_mgal" not in ds:
                return False
            ds["residual_mgal"].load()
        with open(run_dir / "other_data.pkl", "rb") as stream:
            pickle.load(stream)
        return True
    except Exception:
        return False


def run_one(
    config: OATConfig,
    inputs: dict[str, xr.DataArray],
    run_dir: Path,
    full_config: dict[str, Any],
    config_sha: str,
) -> None:
    started_at = utc_now()
    tic = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "manifest.json", {
        "run_id": config.run_id, "status": "running",
        "config": full_config, "config_sha256": config_sha,
        "started_at": started_at, "analysis_version": ANALYSIS_VERSION,
    })

    gravity = inputs["input_gravity"]
    topo = inputs["topography"]
    density = inputs["density_crust"]
    lon = gravity.lon.values.astype(float)
    lat = gravity.lat.values.astype(float)
    shape = gravity.shape
    reference = -config.reference_depth_m * np.ones(shape)
    density_contrast = config.mantle_rho_kgm3 - density.values

    layer = MohoLayer(
        lon=lon, lat=lat, height=config.obs_height_m,
        reference=reference, surface=np.zeros(shape),
        density_contrast=density_contrast,
    )
    inversion = MohoInversion(
        layer, gravity.values, max_iter=config.max_iter,
        mu=config.mu, quite=True,
    )
    inversion.inversion_gn(gtol=config.gtol)

    seismic_lons = [_lon_to_360(s["lon_east"]) for s in APOLLO_SITES.values()]
    seismic_lats = [s["lat"] for s in APOLLO_SITES.values()]
    seismic_obs = [s["thick_m"] for s in APOLLO_SITES.values()]
    seismic_topo = get_apollo_topography(topo)
    seismic_inv, seismic_diff, seismic_scores = inversion.evaluate_seismic(
        seismic_lons, seismic_lats, seismic_obs, seismic_topo
    )
    crust_km = compute_crust_thickness(
        topo.values, reference, inversion.inverted_surface
    )
    residual = inversion.residual_2d()
    topo_rel = topo.values.copy()
    if np.nanmedian(np.abs(topo_rel)) > 1e6:
        topo_rel -= R_MOON

    finite = bool(np.isfinite(crust_km).all())
    has_negative = bool(np.nanmin(crust_km) < 0.0)
    valid = finite and not has_negative
    spatial = weighted_stats(crust_km, lat, lon)
    thickness_stats = {
        "min": float(np.nanmin(crust_km)),
        "max": float(np.nanmax(crust_km)),
        "mean": float(np.nanmean(crust_km)),
        **spatial,
    }
    elapsed = time.perf_counter() - tic

    attrs = {
        "run_id": config.run_id,
        "analysis_type": "global_oat_sensitivity",
        "analysis_version": ANALYSIS_VERSION,
        "oat_parameter": config.oat_parameter,
        "oat_value": str(config.oat_value),
        "baseline_run_id": BASELINE.run_id,
        "config_sha256": config_sha,
        **{k: v for k, v in asdict(config).items()
           if isinstance(v, (str, int, float))},
    }
    result = xr.Dataset(
        data_vars={
            "crust_thickness_km": (("lat", "lon"), crust_km,
                                    {"units": "km"}),
            "topography_km": (("lat", "lon"), topo_rel / 1e3,
                              {"units": "km"}),
            "moho_surface_m": (("lat", "lon"), inversion.inverted_surface,
                               {"units": "m"}),
            "density_contrast_kgm3": (("lat", "lon"), density_contrast,
                                      {"units": "kg m-3"}),
        }, coords={"lat": lat, "lon": lon}, attrs=attrs,
    )
    residual_ds = xr.Dataset(
        {"residual_mgal": (("lat", "lon"), residual, {"units": "mGal"})},
        coords={"lat": lat, "lon": lon}, attrs=attrs,
    )
    metadata = {
        "run_id": config.run_id,
        "analysis_version": ANALYSIS_VERSION,
        "config": full_config,
        "config_sha256": config_sha,
        "oat_parameter": config.oat_parameter,
        "oat_value": config.oat_value,
        "baseline_run_id": BASELINE.run_id,
        "seismic_scores": seismic_scores,
        "seismic_thickness_inv_m": np.asarray(seismic_inv).tolist(),
        "seismic_diff_m": np.asarray(seismic_diff).tolist(),
        "apollo_sites": APOLLO_SITES,
        "rms_history_mgal": list(inversion.rms_history),
        "final_rms_mgal": inversion.rms_history[-1] if inversion.rms_history else None,
        "residual_stats": inversion.residual_stats(),
        "forward_calls": inversion.forward_calls,
        "forward_seconds": inversion.forward_seconds,
        "density_contrast_stats": {
            "min": float(np.nanmin(density_contrast)),
            "max": float(np.nanmax(density_contrast)),
            "mean": float(np.nanmean(density_contrast)),
        },
        "crust_thickness_stats_km": thickness_stats,
        "all_finite": finite,
        "has_negative_thickness": has_negative,
        "model_valid": valid,
        "started_at": started_at,
        "completed_at": utc_now(),
        "elapsed_seconds": elapsed,
    }
    atomic_netcdf(run_dir / "result.nc", result)
    atomic_netcdf(run_dir / "residual.nc", residual_ds)
    atomic_pickle(run_dir / "other_data.pkl", metadata)
    atomic_json(run_dir / "manifest.json", {
        "run_id": config.run_id,
        "status": "complete",
        "analysis_version": ANALYSIS_VERSION,
        "software": "mohoinv_development_8",
        "config": full_config,
        "config_sha256": config_sha,
        "model_valid": valid,
        "outputs": list(REQUIRED_OUTPUTS[:-1]),
        "started_at": started_at,
        "completed_at": metadata["completed_at"],
        "elapsed_seconds": elapsed,
    })


def compute_differences(root: Path, runs: list[OATConfig]) -> None:
    baseline_path = root / BASELINE.run_id / "result.nc"
    baseline_meta_path = root / BASELINE.run_id / "other_data.pkl"
    if not baseline_path.exists():
        return
    with xr.open_dataset(baseline_path) as ds:
        baseline = ds["crust_thickness_km"].load()
    mare_mask = None
    if baseline_meta_path.exists():
        with open(baseline_meta_path, "rb") as stream:
            baseline_meta = pickle.load(stream)
        baseline_cache_key = baseline_meta.get("preprocessing_key")
        if baseline_cache_key:
            baseline_mare_path = (
                root / "cache" / baseline_cache_key / "mare_thickness_scaled.nc"
            )
            if baseline_mare_path.exists():
                with xr.open_dataset(baseline_mare_path) as ds:
                    mare_mask = ds["mare_thickness"].load() > 0
    for config in runs:
        if config.run_id == BASELINE.run_id:
            continue
        run_dir = root / config.run_id
        result_path = run_dir / "result.nc"
        meta_path = run_dir / "other_data.pkl"
        if not result_path.exists() or not meta_path.exists():
            continue
        with xr.open_dataset(result_path) as ds:
            test = ds["crust_thickness_km"].load()
        test, base = xr.align(test, baseline, join="exact")
        delta = test - base
        abs_delta = abs(delta)
        diff_ds = xr.Dataset({
            "delta_crust_thickness_km": delta,
            "absolute_delta_crust_thickness_km": abs_delta,
        }, attrs={"run_id": config.run_id,
                  "baseline_run_id": BASELINE.run_id})
        atomic_netcdf(run_dir / "difference_from_baseline.nc", diff_ds)

        with open(meta_path, "rb") as stream:
            metadata = pickle.load(stream)
        lat, lon = delta.lat.values, delta.lon.values
        stats = weighted_stats(delta.values, lat, lon)
        values = delta.values[np.isfinite(delta.values)]
        difference_stats = {
            "mean_delta_km": float(np.mean(values)),
            "area_weighted_mean_delta_km": stats["area_weighted_mean"],
            "rms_delta_km": float(np.sqrt(np.mean(values ** 2))),
            "mean_absolute_delta_km": float(np.mean(np.abs(values))),
            "p95_absolute_delta_km": float(np.percentile(np.abs(values), 95)),
            "max_absolute_delta_km": float(np.max(np.abs(values))),
            "nearside_mean_delta_km": stats["nearside_area_weighted_mean"],
            "farside_mean_delta_km": stats["farside_area_weighted_mean"],
        }
        # Always use the baseline mare footprint, including for mare_scale=0.
        if mare_mask is not None:
            aligned_mask, aligned_delta = xr.align(mare_mask, delta, join="exact")
            m = aligned_mask.values & np.isfinite(aligned_delta.values)
            n = (~aligned_mask.values) & np.isfinite(aligned_delta.values)
            difference_stats["mare_region_mean_delta_km"] = float(
                np.mean(aligned_delta.values[m])) if np.any(m) else np.nan
            difference_stats["non_mare_region_mean_delta_km"] = float(
                np.mean(aligned_delta.values[n])) if np.any(n) else np.nan
        metadata["difference_from_baseline"] = difference_stats
        atomic_pickle(meta_path, metadata)


def rebuild_summary(root: Path) -> None:
    rows = []
    for meta_path in sorted(root.glob("oat_*/other_data.pkl")):
        with open(meta_path, "rb") as stream:
            meta = pickle.load(stream)
        cfg = meta["config"]
        thick = meta.get("crust_thickness_stats_km", {})
        seismic = meta.get("seismic_scores", {})
        diff = meta.get("difference_from_baseline", {})
        rows.append({
            "run_id": meta.get("run_id"),
            "oat_parameter": meta.get("oat_parameter"),
            "oat_value": meta.get("oat_value"),
            "model_valid": meta.get("model_valid"),
            "config_sha256": meta.get("config_sha256"),
            "reference_depth_km": cfg.get("reference_depth_m", 0) / 1e3,
            "mantle_rho_kgm3": cfg.get("mantle_rho_kgm3"),
            "porosity": cfg.get("porosity"),
            "mu": cfg.get("mu"),
            "mare_scale": cfg.get("mare_scale"),
            "mare_rho_kgm3": cfg.get("mare_rho_kgm3"),
            "rho_crust_anomaly_scale": cfg.get("rho_crust_anomaly_scale"),
            "final_rms_mgal": meta.get("final_rms_mgal"),
            "apollo_mae_km": seismic.get("mae", np.nan) / 1e3,
            "apollo_rmse_km": seismic.get("rmse", np.nan) / 1e3,
            "apollo_bias_km": seismic.get("bias", np.nan) / 1e3,
            "global_weighted_mean_km": thick.get("area_weighted_mean"),
            "global_weighted_std_km": thick.get("area_weighted_std"),
            "nearside_weighted_mean_km": thick.get("nearside_area_weighted_mean"),
            "farside_weighted_mean_km": thick.get("farside_area_weighted_mean"),
            "nearside_minus_farside_km": thick.get("nearside_minus_farside"),
            "min_thickness_km": thick.get("min"),
            "max_thickness_km": thick.get("max"),
            "rms_delta_km": diff.get("rms_delta_km"),
            "p95_absolute_delta_km": diff.get("p95_absolute_delta_km"),
            "max_absolute_delta_km": diff.get("max_absolute_delta_km"),
            "mare_region_mean_delta_km": diff.get("mare_region_mean_delta_km"),
            "elapsed_seconds": meta.get("elapsed_seconds"),
        })
    if not rows:
        return
    csv_tmp = root / "oat_summary.csv.tmp"
    with open(csv_tmp, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_tmp, root / "oat_summary.csv")
    atomic_json(root / "oat_summary.json", rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test-mode", action="store_true",
                      help="Use the 4-degree test grid")
    mode.add_argument("--full-resolution", action="store_true",
                      help="Use the 1-degree production grid")
    parser.add_argument("--grid-step", type=float, default=None,
                        help="Override the grid spacing in degrees "
                             "(default: 4 with --test-mode, 1 with "
                             "--full-resolution)")
    parser.add_argument("--output-dir", type=Path, default=HERE / "oat_results")
    parser.add_argument("--density-file", type=Path, default=DEFAULT_DENSITY_FILE)
    parser.add_argument("--mare-file", type=Path, default=DEFAULT_MARE_FILE)
    parser.add_argument("--baseline-depth-km", type=float, default=None,
                        help="Override the baseline reference Moho depth "
                             "(default: 35 km)")
    parser.add_argument("--baseline-mantle-rho", type=float, default=None,
                        help="Override the baseline mantle density in kg/m3 "
                             "(default: 3300)")
    parser.add_argument("--baseline-porosity", type=float, default=None,
                        help="Override the baseline crustal porosity "
                             "(default: 0.10)")
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--force", nargs="*", default=[])
    parser.add_argument("--list-runs", action="store_true",
                        help="Print the OAT schedule and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the plan without running any inversion; "
                             "defaults to the 4-degree test grid when no mode "
                             "flag is given")
    parser.add_argument("--rebuild-summary", action="store_true",
                        help="Recompute oat_summary.csv/json from saved runs")
    return parser.parse_args()


def resolve_mode(args: argparse.Namespace) -> tuple[bool, str]:
    """Return ``(test_mode, mode_name)`` for this invocation.

    Actual inversions still require an explicit ``--test-mode`` or
    ``--full-resolution``.  The planning/preview commands fall back to the
    fast 4-degree test grid so ``--dry-run`` and ``--list-runs`` work on their
    own.
    """
    if args.test_mode or args.full_resolution:
        return bool(args.test_mode), "test" if args.test_mode else "full"
    if not (args.list_runs or args.dry_run or args.rebuild_summary):
        raise SystemExit(
            "Choose --test-mode or --full-resolution explicitly. "
            "This safety check prevents an accidental production run."
        )
    print("No grid mode given: using the 4-degree test grid for this preview "
          "(pass --test-mode or --full-resolution to choose another).")
    return True, "test"


def baseline_from_args(args: argparse.Namespace) -> OATConfig:
    """Apply the optional baseline overrides on top of the project MAP model."""
    baseline = BASELINE
    if args.baseline_depth_km is not None:
        if args.baseline_depth_km <= 0.0:
            raise ValueError("--baseline-depth-km must be positive")
        baseline = replace(baseline,
                           reference_depth_m=args.baseline_depth_km * 1e3)
    if args.baseline_mantle_rho is not None:
        if args.baseline_mantle_rho <= 0.0:
            raise ValueError("--baseline-mantle-rho must be positive")
        baseline = replace(baseline, mantle_rho_kgm3=args.baseline_mantle_rho)
    if args.baseline_porosity is not None:
        if not 0.0 < args.baseline_porosity < 1.0:
            raise ValueError("--baseline-porosity must be between 0 and 1")
        baseline = replace(baseline, porosity=args.baseline_porosity)
    return baseline


def main() -> None:
    _enable_lenient_console_encoding()
    args = parse_args()
    test_mode, mode_name = resolve_mode(args)
    step = 4.0 if test_mode else 1.0
    if args.grid_step is not None:
        if args.grid_step <= 0.0 or args.grid_step > 90.0:
            raise ValueError("--grid-step must be in (0, 90] degrees")
        step = args.grid_step
    root = args.output_dir / mode_name
    baseline = baseline_from_args(args)
    runs = build_oat_runs(step, baseline)
    available = {run.run_id: run for run in runs}
    unknown = (set(args.only) | set(args.force)) - set(available)
    if unknown:
        raise ValueError(f"Unknown run_id(s): {sorted(unknown)}")
    if args.only:
        selected = [available[name] for name in args.only]
    else:
        selected = runs

    if args.list_runs:
        for run in runs:
            print(f"{run.run_id:30s} {run.oat_parameter}={run.oat_value}")
        return
    if args.rebuild_summary:
        rebuild_summary(root)
        return

    for path, label in ((args.density_file, "density"), (args.mare_file, "mare")):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label} input: {path}")
    root.mkdir(parents=True, exist_ok=True)
    completed_file = root / "completed_runs.json"
    completed = load_completed(completed_file)

    plan = []
    for config in selected:
        full_cfg = complete_config(config, args.density_file, args.mare_file)
        config_sha = sha256_dict(full_cfg)
        complete = is_complete(root / config.run_id, config_sha)
        action = "rerun" if config.run_id in args.force else ("skip" if complete else "run")
        plan.append((config, full_cfg, config_sha, action))
        print(f"{action.upper():6s} {config.run_id}  "
              f"cache={preprocessing_key(config, args.density_file, args.mare_file)}")
    if args.dry_run:
        return

    # Keep the baseline first whenever it is part of this invocation.
    plan.sort(key=lambda item: item[0].run_id != BASELINE.run_id)
    for config, full_cfg, config_sha, action in plan:
        if action == "skip":
            completed.add(config.run_id)
            continue
        run_dir = root / config.run_id
        try:
            if action == "rerun" and run_dir.exists():
                backup = root / f"{config.run_id}.previous"
                if backup.exists():
                    shutil.rmtree(backup)
                os.replace(run_dir, backup)
            key = preprocessing_key(config, args.density_file, args.mare_file)
            inputs = preprocess(config, root / "cache" / key,
                                args.density_file, args.mare_file)
            # Persist cache identity with the model metadata after successful run.
            run_one(config, inputs, run_dir, full_cfg, config_sha)
            with open(run_dir / "other_data.pkl", "rb") as stream:
                metadata = pickle.load(stream)
            metadata["preprocessing_key"] = key
            atomic_pickle(run_dir / "other_data.pkl", metadata)
            completed.add(config.run_id)
            atomic_json(completed_file, sorted(completed))
        except KeyboardInterrupt:
            raise
        except Exception as error:
            completed.discard(config.run_id)
            atomic_json(completed_file, sorted(completed))
            if run_dir.exists():
                for tmp in run_dir.glob("*.tmp*"):
                    tmp.unlink(missing_ok=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(run_dir / "manifest.json", {
                "run_id": config.run_id,
                "status": "failed",
                "config": full_cfg,
                "config_sha256": config_sha,
                "failed_at": utc_now(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            })
            print(f"FAILED {config.run_id}: {error}", file=sys.stderr)

    compute_differences(root, runs)
    rebuild_summary(root)
    atomic_json(completed_file, sorted(completed))


if __name__ == "__main__":
    main()
