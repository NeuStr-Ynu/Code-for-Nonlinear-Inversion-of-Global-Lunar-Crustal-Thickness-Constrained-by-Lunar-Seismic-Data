"""
Apollo Region Moho Inversion — μ Optimization + 3-Parameter Scan + Checkpoint
==============================================================================
Regional inversion focused on Apollo 12/15/16 landing sites.
Scans: porosity φ × mantle density ρ_m × reference crustal thickness H₀
Scoring: Apollo 12/15/16 seismic constraint MAE

Workflow:
  Phase 1: Load & clip data to Apollo region
  Phase 2: μ optimization via train/test cross-validation
  Phase 3: Precompute lateral density gravity correction per H₀
  Phase 4: Three-parameter scan with checkpoint/resume
  Phase 5: Find best run & call plotting
"""

import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import boule as bl
import harmonica as hm

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from mohoinv_development_7 import MohoLayer, MohoInversion
from crust_utils import compute_crust_thickness, save_run_to_netcdf
from local_preprocess import prepare_apollo_input

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration — modify as needed
# ═══════════════════════════════════════════════════════════════════════════════

TEST_MODE = True          # True: downsampled grid for fast validation; False: full resolution
TEST_GRID_DEG = 1.0
FULL_GRID_DEG = 0.25

# Physical parameters
OBS_HEIGHT = 30e3
R_moon = bl.Moon2015.mean_radius

# Apollo seismic constraints (Kim et al., 2025)
APOLLO_SITES = {
    "Apollo 15": {"lon_east":   3.634, "lat":  26.132, "thick_m": 29.4e3},
    "Apollo 16": {"lon_east":  15.498, "lat":  -8.973, "thick_m": 41.0e3},
    "Apollo 12": {"lon_east": -23.422, "lat":  -3.012, "thick_m": 32.0e3},
}

# Apollo region bounds
REGION_LAT_LO, REGION_LAT_HI = -15, 35
REGION_LON_LO, REGION_LON_HI = -30, 20

# μ optimization
MU_VALS = np.logspace(-10, -2, 10)
MU_TRIAL_RHO = 3220.0
MU_TRIAL_CT  = 35e3
MU_TRIAL_POR = 0.12

# Three-parameter scan ranges
POROSITY_VALS    = np.array([0.12])
MANTLE_RHO_VALS  = np.arange(3150, 3351, 50)
CRUST_THICK_VALS = np.arange(37e3, 44e3, 1e3)

# Inversion settings
MAX_ITER = 20
GTOL = 0.05

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INPUT_NC = DATA_DIR / "apollo_input_gravity_mare_corrected.nc"
DENSITY_SH = DATA_DIR / "GRAILCrustalThicknessArchive" / "GRAILCrustalThicknessArchive" / "Data" / "grain_density_310.sh"
MARE_TXT = DATA_DIR / "Grid_mare_Du_Te40.txt"

RESULTS_DIR = Path(__file__).parent / "results"
PRECOMPUTED_DIR = RESULTS_DIR / "precomputed"
COMPLETED_FILE = RESULTS_DIR / "completed_runs.json"
MU_RESULT_FILE = RESULTS_DIR / "mu_optimization.pkl"

# ═══════════════════════════════════════════════════════════════════════════════
# Utility functions
# ═══════════════════════════════════════════════════════════════════════════════

def load_completed_runs():
    if COMPLETED_FILE.exists():
        with open(COMPLETED_FILE, "r") as f:
            return set(json.load(f))
    return set()


def save_completed_runs(completed_set):
    with open(COMPLETED_FILE, "w") as f:
        json.dump(sorted(completed_set), f, indent=2)


def run_folder_name(por, rho_m, ct):
    return f"por{por:.3f}_rho{int(rho_m)}_ct{int(ct/1e3)}km"


def _crop_2d(arr2d, ii_lat, ii_lon):
    return arr2d[np.ix_(ii_lat, ii_lon)]


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Data loading & preparation
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_prepare_data():
    """
    Use local_preprocess.prepare_apollo_input() to compute all input fields
    from scratch (Bouguer gravity, mare correction, density), then optionally
    downsample for test mode.
    """
    print("=" * 60)
    print("Phase 1: Preparing data via local_preprocess.prepare_apollo_input()")
    print("=" * 60)

    grid_step = TEST_GRID_DEG if TEST_MODE else FULL_GRID_DEG

    ds = prepare_apollo_input(
        obs_height=OBS_HEIGHT,
        porosity_bouguer=0.12,
        lmax=310,
        grid_step_deg=grid_step,
        lat_range=(REGION_LAT_LO, REGION_LAT_HI),
        lon_range=(REGION_LON_LO, REGION_LON_HI),
        density_sh_path=DENSITY_SH,
        mare_txt_path=MARE_TXT,
        out_nc_path=INPUT_NC,
    )

    ba_xr = ds["bouguer_no_mare"]
    topo_xr = ds["topography"]
    density_xr = ds["density_crust"]

    # Guard: grid must have odd rows and columns
    if (ba_xr.sizes['lat'] % 2 == 0) or (ba_xr.sizes['lon'] % 2 == 0):
        raise ValueError("Grid must have odd number of rows and columns for train/test split.")

    dlat = float(ba_xr.lat.values[1] - ba_xr.lat.values[0])
    dlon = float(ba_xr.lon.values[1] - ba_xr.lon.values[0])

    print(f"Grid: lat={ba_xr.sizes['lat']} (odd={ba_xr.sizes['lat']%2==1}), "
          f"lon={ba_xr.sizes['lon']} (odd={ba_xr.sizes['lon']%2==1})")
    if TEST_MODE:
        print(f"[TEST MODE] grid_step={TEST_GRID_DEG:.2f}°")

    # The dataset is already clipped to the Apollo region by prepare_apollo_input()
    ba_mare = ba_xr
    topo_mare = topo_xr
    density_mare = density_xr

    data_shape = ba_mare.shape
    print(f"Data shape: {data_shape}")
    print(f"Lon: {float(ba_mare.lon.min()):.2f} ~ {float(ba_mare.lon.max()):.2f}")
    print(f"Lat: {float(ba_mare.lat.min()):.2f} ~ {float(ba_mare.lat.max()):.2f}")

    # Regenerate exact equal-spaced coordinates (avoid float rounding issues)
    lon_clipped = np.linspace(float(ba_mare.lon[0]), float(ba_mare.lon[-1]), len(ba_mare.lon))
    lat_clipped = np.linspace(float(ba_mare.lat[0]), float(ba_mare.lat[-1]), len(ba_mare.lat))
    ba_mare = ba_mare.assign_coords(lon=lon_clipped, lat=lat_clipped)
    topo_mare = topo_mare.assign_coords(lon=lon_clipped, lat=lat_clipped)
    density_mare = density_mare.assign_coords(lon=lon_clipped, lat=lat_clipped)

    # Meshgrid and observation coordinates
    LON, LAT = np.meshgrid(ba_mare.lon, ba_mare.lat)
    coords_full = (LON, LAT, (R_moon + OBS_HEIGHT) * np.ones_like(LON))

    # Apollo site topographies
    apollo_topos = {}
    for name, site in APOLLO_SITES.items():
        t = float(topo_mare.interp(lat=site["lat"], lon=site["lon_east"],
                                   method="linear").values)
        apollo_topos[name] = t - R_moon
        print(f"{name} topography: {apollo_topos[name]:.0f} m")

    # Lateral density anomaly (dimensionless base, scaled by porosity later)
    weights = np.cos(np.deg2rad(density_mare.lat))
    density_anomaly_raw = density_mare - density_mare.weighted(weights).mean(("lat", "lon"))

    # Save density and topography to results/ for standalone plotting
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    density_mare.name = "density_crust"
    density_mare.attrs["units"] = "kg m-3"
    density_mare.to_netcdf(RESULTS_DIR / "density_crust.nc")
    topo_mare.name = "topography"
    topo_mare.attrs["units"] = "m"
    topo_mare.to_netcdf(RESULTS_DIR / "topography.nc")
    print("Saved density_crust.nc and topography.nc to results/")

    print("Phase 1 complete.\n")
    return (ba_mare, topo_mare, density_mare, density_anomaly_raw,
            LON, LAT, coords_full, data_shape, dlat, dlon,
            apollo_topos)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: μ optimization — train/test cross-validation
# ═══════════════════════════════════════════════════════════════════════════════

def optimize_mu(ba_mare, density_mare, density_anomaly_raw,
                LON, LAT, coords_full, data_shape):
    """
    Find optimal Tikhonov regularization parameter μ via
    train/test cross-validation.

    Train set: [1::2, 1::2] (odd rows/cols) → inversion
    Test set:  [::2, ::2]   (even rows/cols) → forward_testset scoring

    Returns best_mu, mu_rms dict, mu_vals array.
    """
    print("=" * 60)
    print(f"Phase 2: μ optimization ({MU_VALS[0]:.0e} ~ {MU_VALS[-1]:.0e}, "
          f"{len(MU_VALS)} values, train/test CV)")
    print("=" * 60)

    # Lateral density correction with trial parameters
    da_trial = (1.0 - MU_TRIAL_POR) * density_anomaly_raw
    layer_t = hm.tesseroid_layer(
        (ba_mare.lon.values, ba_mare.lat.values),
        surface=(R_moon - MU_TRIAL_CT) * np.ones(data_shape),
        reference=R_moon * np.ones(data_shape),
        properties={"density": da_trial.values},
    )
    g_t = layer_t.tesseroid_layer.gravity(coords_full, field="g_z", progressbar=False)
    g_t_da = xr.DataArray(
        g_t, dims=("lat", "lon"),
        coords={"lat": ba_mare.lat.values, "lon": ba_mare.lon.values})
    ba_trial = ba_mare - g_t_da

    # Train/test split
    ba_train_mu = ba_trial[1::2, 1::2]
    ba_test_mu = ba_trial[::2, ::2]
    test_LON_mu = LON[::2, ::2]
    test_LAT_mu = LAT[::2, ::2]

    # Training density contrast & reference
    crust_dens_t_train = density_mare.values[1::2, 1::2] * (1.0 - MU_TRIAL_POR)
    dc_t_train = MU_TRIAL_RHO - crust_dens_t_train
    ref_t_train = -MU_TRIAL_CT * np.ones_like(dc_t_train)

    mu_rms = {}
    for mu_val in MU_VALS:
        ml = MohoLayer(
            lon=ba_train_mu.lon.values, lat=ba_train_mu.lat.values,
            height=OBS_HEIGHT, reference=ref_t_train,
            surface=np.zeros_like(ref_t_train),
            density_contrast=dc_t_train,
        )
        iv = MohoInversion(ml, ba_train_mu.values, max_iter=MAX_ITER,
                           mu=mu_val, quite=True)
        iv.inversion_gn(gtol=GTOL)

        g_pred = iv.layer.forward_testset(
            test_LON_mu.ravel(), test_LAT_mu.ravel(), quite=True)
        rms_test = float(np.sqrt(np.mean(
            (g_pred - ba_test_mu.values.ravel()) ** 2)))
        mu_rms[mu_val] = rms_test
        print(f"  μ={mu_val:.2e}  test-set RMS={rms_test:.4f} mGal")

    best_mu = min(mu_rms, key=mu_rms.get)
    print(f"\nOptimal μ = {best_mu:.2e}  (test-set RMS = {mu_rms[best_mu]:.4f} mGal)")

    # Save μ optimization results
    mu_data = {
        "mu_vals": MU_VALS,
        "mu_rms": mu_rms,
        "best_mu": best_mu,
        "trial_rho": MU_TRIAL_RHO,
        "trial_ct": MU_TRIAL_CT,
        "trial_por": MU_TRIAL_POR,
    }
    with open(MU_RESULT_FILE, "wb") as f:
        pickle.dump(mu_data, f)
    print(f"μ optimization results saved to {MU_RESULT_FILE}\n")

    return best_mu


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Precompute lateral density gravity correction per H₀
# ═══════════════════════════════════════════════════════════════════════════════

def precompute_input_gravity(ba_mare, density_anomaly_raw,
                             data_shape, coords_full, d_ref):
    """
    Precompute g_lateral_raw for a given reference depth H₀ = d_ref.
    Uses RAW density anomaly (no porosity scaling) — gravity is linear in
    density, so during the scan we scale by (1 - φ).

    Saves to PRECOMPUTED_DIR / input_H{d_ref_km}km.nc
    Returns (input_gravity_2d, g_lateral_raw_2d).
    """
    d_ref_km = int(d_ref / 1e3)
    nc_path = PRECOMPUTED_DIR / f"input_H{d_ref_km}km.nc"

    if nc_path.exists():
        print(f"  → input_H{d_ref_km}km.nc already exists, loading ...")
        ds = xr.load_dataset(nc_path)
        return ds["g_lateral_raw"].values

    print(f"  Computing lateral density correction for H₀={d_ref_km} km ...")

    lon = ba_mare.lon.values.astype(float)
    lat = ba_mare.lat.values.astype(float)

    layer_dens = hm.tesseroid_layer(
        (lon, lat),
        surface=(R_moon - d_ref) * np.ones(data_shape),
        reference=R_moon * np.ones(data_shape),
        properties={"density": density_anomaly_raw.values},
    )
    g_lateral_raw = layer_dens.tesseroid_layer.gravity(
        coords_full, field="g_z", progressbar=False)

    ds = xr.Dataset(
        data_vars={
            "g_lateral_raw": (("lat", "lon"), g_lateral_raw),
            "density_anomaly_raw": (("lat", "lon"), density_anomaly_raw.values),
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "reference_depth_m": float(d_ref),
            "description": "g_lateral_raw = gravity from density anomaly WITHOUT porosity scaling. "
                           "For porosity φ, g_ρ = (1-φ) * g_lateral_raw.",
        },
    )
    ds.to_netcdf(nc_path)
    print(f"  → saved {nc_path.name}")
    return g_lateral_raw


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4: Single inversion run
# ═══════════════════════════════════════════════════════════════════════════════

def run_one_inversion(ba_mare, density_mare, topo_mare,
                      g_lateral_raw, por, rho_m, ct, best_mu,
                      apollo_topos):
    """
    Execute one Moho inversion for a given parameter combination.

    Parameters
    ----------
    ba_mare : xr.DataArray, Bouguer gravity after mare correction
    density_mare : xr.DataArray, crustal density
    topo_mare : xr.DataArray, topography
    g_lateral_raw : 2D array, precomputed lateral density gravity (no porosity scaling)
    por : float, porosity
    rho_m : float, mantle density (kg/m³)
    ct : float, reference crustal thickness (m)
    best_mu : float, optimal Tikhonov regularization parameter
    apollo_topos : dict, topographic heights at Apollo sites relative to mean sphere

    Returns
    -------
    result_dict : dict with all inversion outputs
    scores : dict, seismic scores (MAE, RMSE, bias)
    """
    lon = ba_mare.lon.values.astype(float)
    lat = ba_mare.lat.values.astype(float)
    data_shape = ba_mare.shape

    # Apply porosity scaling to lateral density correction
    # g_rho = (1.0 - por) * g_lateral_raw
    g_rho = g_lateral_raw
    ba_corrected = ba_mare.values - g_rho

    # Density contrast: Δρ = ρ_m - ρ_crust * (1 - φ)
    crust_density_eff = density_mare.values * (1.0 - por)
    density_contrast = rho_m - crust_density_eff
    reference = -ct * np.ones(data_shape)

    # Moho inversion
    moho_layer = MohoLayer(
        lon=lon, lat=lat,
        height=OBS_HEIGHT,
        reference=reference,
        surface=np.zeros(data_shape),
        density_contrast=density_contrast,
    )
    inv = MohoInversion(moho_layer, ba_corrected,
                        max_iter=MAX_ITER, mu=best_mu, quite=True)
    inv.inversion_gn(gtol=GTOL)

    # Seismic scoring at Apollo sites
    seismic_lons = [s["lon_east"] for s in APOLLO_SITES.values()]
    seismic_lats = [s["lat"] for s in APOLLO_SITES.values()]
    seismic_thicks = [s["thick_m"] for s in APOLLO_SITES.values()]
    seismic_topos = list(apollo_topos.values())

    thickness_inv, diff, scores = inv.evaluate_seismic(
        seismic_lons, seismic_lats, seismic_thicks, seismic_topos)

    # Crustal thickness
    crust_thickness_km = compute_crust_thickness(
        topo_mare.values, reference, inv.inverted_surface)
    residual = inv.residual_2d()

    return {
        "g_rho": g_rho,
        "ba_input": ba_corrected,
        "g_pred": inv.layer.forward(quite=True),
        "residual": residual,
        "surface_inv": np.asarray(inv.layer.surface, dtype=float),
        "crust_thickness_km": crust_thickness_km,
        "density_contrast": density_contrast,
        "crust_density_eff": crust_density_eff,
        "rms_history": inv.rms_history,
        "thickness_inv": thickness_inv,
        "diff": diff,
        "residual_stats": inv.residual_stats(),
    }, scores


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4b: Save single run results
# ═══════════════════════════════════════════════════════════════════════════════

def save_run_results(por, rho_m, ct, best_mu, result_dict, scores,
                     ba_mare, topo_mare):
    """Save one inversion run result to disk (comprehensive NetCDF + pickle)."""
    folder = RESULTS_DIR / run_folder_name(por, rho_m, ct)
    folder.mkdir(parents=True, exist_ok=True)

    lon = ba_mare.lon.values.astype(float)
    lat = ba_mare.lat.values.astype(float)

    save_run_to_netcdf(
        out_path=folder / "run_result.nc",
        lon=lon,
        lat=lat,
        ba_obs=ba_mare.values,
        g_rho=result_dict["g_rho"],
        ba_input=result_dict["ba_input"],
        g_pred=result_dict["g_pred"],
        residual=result_dict["residual"],
        surface_inv=result_dict["surface_inv"],
        crust_thickness_km=result_dict["crust_thickness_km"],
        density_contrast=result_dict["density_contrast"],
        rms_history=result_dict["rms_history"],
        attrs={
            "porosity": float(por),
            "mantle_rho": float(rho_m),
            "reference_ct_m": float(ct),
            "mu": float(best_mu),
            "apollo_mae_m": float(scores["mae"]),
            "apollo_rmse_m": float(scores["rmse"]),
            "apollo_bias_m": float(scores["bias"]),
            "test_mode": bool(TEST_MODE),
            "grid_deg": float(TEST_GRID_DEG if TEST_MODE else FULL_GRID_DEG),
        },
    )

    # other_data.pkl — extended metadata
    ct_km = result_dict["crust_thickness_km"]
    dc = result_dict["density_contrast"]
    other_data = {
        "porosity": float(por),
        "mantle_rho_kgm3": float(rho_m),
        "reference_depth_m": float(ct),
        "obs_height_m": OBS_HEIGHT,
        "mu": float(best_mu),
        "test_mode": TEST_MODE,
        "grid_deg": TEST_GRID_DEG if TEST_MODE else FULL_GRID_DEG,
        "seismic_scores": scores,
        "seismic_thickness_inv_m": result_dict["thickness_inv"].tolist(),
        "seismic_diff_m": result_dict["diff"].tolist(),
        "rms_history_mgal": result_dict["rms_history"],
        "final_rms_mgal": result_dict["rms_history"][-1] if result_dict["rms_history"] else None,
        "residual_stats": result_dict["residual_stats"],
        "apollo_sites": [
            {"name": name, "lon_east": s["lon_east"], "lat": s["lat"],
             "seismic_thick_m": s["thick_m"]}
            for name, s in APOLLO_SITES.items()
        ],
        "density_contrast_stats": {
            "min": float(np.nanmin(dc)),
            "max": float(np.nanmax(dc)),
            "mean": float(np.nanmean(dc)),
        },
        "crust_thickness_stats_km": {
            "min": float(np.nanmin(ct_km)),
            "max": float(np.nanmax(ct_km)),
            "mean": float(np.nanmean(ct_km)),
        },
    }
    with open(folder / "other_data.pkl", "wb") as f:
        pickle.dump(other_data, f)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5: Parameter scan
# ═══════════════════════════════════════════════════════════════════════════════

def scan_parameters(ba_mare, density_mare, topo_mare,
                    density_anomaly_raw, data_shape, coords_full,
                    best_mu, apollo_topos):
    """
    Three-parameter scan: porosity × mantle density × reference thickness.
    Uses precomputed g_lateral_raw per H₀ (Phase 3) for efficiency.
    Checkpoint: skips runs already listed in completed_runs.json.
    """
    print("=" * 60)
    print("Phase 4: Three-parameter joint scan")
    print(f"  Porosity φ: {POROSITY_VALS}")
    print(f"  Mantle density ρ_m: {MANTLE_RHO_VALS[0]:.0f} ~ {MANTLE_RHO_VALS[-1]:.0f}")
    print(f"  Reference thickness H₀: {CRUST_THICK_VALS[0]/1e3:.0f} ~ "
          f"{CRUST_THICK_VALS[-1]/1e3:.0f} km")
    print(f"  Total runs: {len(POROSITY_VALS) * len(MANTLE_RHO_VALS) * len(CRUST_THICK_VALS)}")
    print("=" * 60)

    # Ensure output directories exist
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRECOMPUTED_DIR.mkdir(parents=True, exist_ok=True)

    # Load completed runs for checkpoint
    completed = load_completed_runs()
    print(f"\nPhase 0: Checkpoint — {len(completed)} runs already completed")
    if completed:
        print(f"  Completed: {sorted(completed)}")

    # Results dictionary: (por, rho_m, ct) → MAE (m)
    results = {}
    total = len(POROSITY_VALS) * len(MANTLE_RHO_VALS) * len(CRUST_THICK_VALS)
    done_new = 0
    skipped = 0

    # Phase 3 embedded: precompute per H₀
    for ct in CRUST_THICK_VALS:
        print(f"\n{'─' * 60}")
        print(f"H₀ = {ct/1e3:.0f} km")
        print(f"{'─' * 60}")

        # Precompute g_lateral_raw for this H₀
        g_lateral_raw = precompute_input_gravity(
            ba_mare, density_anomaly_raw, data_shape, coords_full, ct)

        for por in POROSITY_VALS:
            for rho_m in MANTLE_RHO_VALS:
                key = run_folder_name(por, rho_m, ct)

                if key in completed:
                    print(f"  [{key}] already completed, skipping")
                    skipped += 1
                    # Load saved MAE for results dict
                    pkl_path = RESULTS_DIR / key / "other_data.pkl"
                    if pkl_path.exists():
                        with open(pkl_path, "rb") as f:
                            d = pickle.load(f)
                        results[(por, rho_m, round(ct, 1))] = d["seismic_scores"]["mae"]
                    continue

                done_new += 1
                pending = total - len(completed)
                print(f"\n  [{done_new}] {key}  (pending: {pending})")
                print(f"    φ={por}  ρ_m={rho_m:.0f} kg/m³  H₀={ct/1e3:.0f} km")

                try:
                    result_dict, scores = run_one_inversion(
                        ba_mare, density_mare, topo_mare,
                        g_lateral_raw, por, rho_m, ct, best_mu, apollo_topos)

                    save_run_results(por, rho_m, ct, best_mu, result_dict, scores,
                                     ba_mare, topo_mare)

                    results[(por, rho_m, round(ct, 1))] = scores["mae"]
                    completed.add(key)
                    save_completed_runs(completed)

                    print(f"    → 3-site mean MAE = {scores['mae']/1e3:.3f} km  |  "
                          f"RMSE = {scores['rmse']/1e3:.3f} km  |  "
                          f"Bias = {scores['bias']/1e3:+.3f} km  |  "
                          f"RMS = {result_dict['residual_stats']['rms']:.4f} mGal")

                except Exception as e:
                    print(f"    ✗ Inversion FAILED: {e}")
                    folder = RESULTS_DIR / key
                    if folder.exists():
                        shutil.rmtree(folder)
                    print(f"    Cleaned incomplete folder, will retry next run")

    print(f"\n{'=' * 60}")
    print(f"Scan complete: {done_new} new runs, {skipped} skipped")
    print("=" * 60)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 6: Find best & plot
# ═══════════════════════════════════════════════════════════════════════════════

def find_best(results, best_mu):
    """Find optimal parameter combination and save results."""
    print("\n" + "=" * 60)
    print("Phase 5: Finding best parameters")
    print("=" * 60)

    best_key = min(results, key=results.get)
    best_por, best_rho_m, best_ct_m = best_key
    print(f"\nOptimal parameters:")
    print(f"  φ   = {best_por}")
    print(f"  ρ_m = {best_rho_m:.0f} kg/m³")
    print(f"  H₀  = {best_ct_m/1e3:.0f} km")
    print(f"  MAE = {results[best_key]/1e3:.3f} km")

    pkl_data = {
        "porosity_vals": POROSITY_VALS,
        "mantle_rho_vals": MANTLE_RHO_VALS,
        "crust_thick_vals": CRUST_THICK_VALS,
        "results_dict": results,
        "best_mu": best_mu,
        "best_por": best_por,
        "best_rho_m": best_rho_m,
        "best_ct_m": best_ct_m,
        "apollo_sites": APOLLO_SITES,
    }
    crosstest_pkl = RESULTS_DIR / "crosstest_result.pkl"
    with open(crosstest_pkl, "wb") as f:
        pickle.dump(pkl_data, f)
    print(f"Cross-validation results saved to {crosstest_pkl}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    mode_label = f"{TEST_GRID_DEG:.2f}°" if TEST_MODE else f"{FULL_GRID_DEG:.2f}°"
    print("=" * 70)
    print(f"Apollo Region Moho Inversion")
    print(f"Mode: {'TEST' if TEST_MODE else 'FULL'} ({mode_label})")
    print(f"Region: lat {REGION_LAT_LO}~{REGION_LAT_HI}, lon {REGION_LON_LO}~{REGION_LON_HI}")
    print(f"μ optimization: {MU_VALS[0]:.0e} ~ {MU_VALS[-1]:.0e}, {len(MU_VALS)} values")
    print(f"Parameter scan: φ={POROSITY_VALS}, "
          f"ρ_m={MANTLE_RHO_VALS[0]:.0f}~{MANTLE_RHO_VALS[-1]:.0f}, "
          f"H₀={CRUST_THICK_VALS[0]/1e3:.0f}~{CRUST_THICK_VALS[-1]/1e3:.0f} km")
    print(f"Total runs: {len(POROSITY_VALS) * len(MANTLE_RHO_VALS) * len(CRUST_THICK_VALS)}")
    print("=" * 70)

    # Phase 1: Load & prepare data
    (ba_mare, topo_mare, density_mare, density_anomaly_raw,
     LON, LAT, coords_full, data_shape, dlat, dlon,
     apollo_topos) = load_and_prepare_data()

    # Phase 2: μ optimization
    best_mu = optimize_mu(
        ba_mare, density_mare, density_anomaly_raw,
        LON, LAT, coords_full, data_shape)

    # Phase 3 + 4: Precompute + parameter scan
    results = scan_parameters(
        ba_mare, density_mare, topo_mare,
        density_anomaly_raw, data_shape, coords_full,
        best_mu, apollo_topos)

    # Phase 5: Find best
    find_best(results, best_mu)

    print("\n" + "=" * 70)
    print("All done!")
    print(f"Results directory: {RESULTS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
