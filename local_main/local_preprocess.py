"""
Apollo-region input data preparation.
======================================
Computes Bouguer gravity → mare correction → saves prepared NetCDF.
Replaces the old Jupyter notebook pipeline with a clean, auditable function.

Key design:
  - Bouguer correction uses (1-φ) × ρ_crust for the slab density
  - Returned density is RAW grain density (no porosity applied)
  - The inversion applies φ independently — no risk of double-counting.
"""

import numpy as np
import xarray as xr
import pyshtools as pysh
import boule as bl
import harmonica as hm
from pathlib import Path


def prepare_apollo_input(
    obs_height=30e3,
    porosity_bouguer=0.12,
    lmax=310,
    grid_step_deg=0.25,
    lat_range=(-15, 35),
    lon_range=(-30, 20),
    density_sh_path=None,
    mare_txt_path=None,
    out_nc_path=None,
):
    """
    Prepare Apollo-region inversion inputs from scratch.

    Parameters
    ----------
    obs_height : float
        Satellite observation height (m).
    porosity_bouguer : float
        Porosity used ONLY for the Bouguer slab correction.
        The returned density is raw — the inversion applies its own porosity.
    lmax : int
        Spherical harmonic truncation degree.
    grid_step_deg : float
        Target grid resolution (degrees).
    lat_range, lon_range : (float, float)
        Apollo region bounds.
    density_sh_path : str or Path
        Path to grain_density_*.sh spherical harmonic file.
    mare_txt_path : str or Path
        Path to Grid_mare_Du_Te40.txt mare thickness model.
    out_nc_path : str or Path, optional
        If given, save output to this NetCDF file.

    Returns
    -------
    ds_out : xr.Dataset
        Contains:
          - bouguer_raw         : Bouguer anomaly (no corrections)
          - bouguer_no_mare     : Bouguer after mare basalt correction
          - topography          : topography (absolute radius, m)
          - density_crust       : RAW grain density (kg/m³, NO porosity)
          - mare_thickness_km   : mare basalt thickness (km)
          - g_mare              : mare gravity correction (mGal)
          - lon_target, lat_target : grid coordinates

    Workflow
    --------
    1. Spherical-harmonic Bouguer anomaly (global)
    2. Normalise longitudes to [-180, 180)
    3. Build odd-sized target grid
    4. Interpolate all fields
    5. Tesseroid mare correction
    6. (Optionally) save NetCDF
    """
    R_moon = bl.Moon2015.mean_radius

    # ═══════════════════════════════════════════════════════════════════════
    # 1. Global Bouguer gravity via spherical harmonics
    # ═══════════════════════════════════════════════════════════════════════
    print("=" * 60)
    print("1. Computing global Bouguer gravity (spherical harmonics) ...")

    # -- Load grain density
    if density_sh_path is None:
        raise ValueError("density_sh_path is required")
    density_coeffs = pysh.SHCoeffs.from_file(str(density_sh_path), lmax=lmax)
    density_grid = density_coeffs.expand(grid="DH2", lmax=lmax, extend=False)
    density_xr = density_grid.to_xarray()

    # -- Gravity potential (GRGM1200B)
    pot = pysh.datasets.Moon.GRGM1200B()
    pot.set_omega(bl.Moon2015.angular_velocity)
    pot = pot.change_ref(
        gm=bl.Moon2015.geocentric_grav_const,
        r0=bl.Moon2015.radius,
    )
    pot_grid = pot.expand(
        lmax=lmax,
        a=bl.Moon2015.radius + obs_height,
        f=0,
        normal_gravity=False,
        extend=False,
    )
    pot_xr = pot_grid.to_xarray()

    # -- Topography
    topo = pysh.datasets.Moon.LDEM_shape_pa()
    topo_grid = topo.expand(grid="DH2", lmax=lmax, extend=False)
    topo_xr = topo_grid.to_xarray()

    # -- Coordinates
    lon0 = pot_xr.lon.values.astype(float)
    lat0 = pot_xr.lat.values.astype(float)
    lon2d, lat2d = np.meshgrid(lon0, lat0)
    gamma = bl.Moon2015.normal_gravity(latitude=lat2d, height=obs_height)

    # -- Free-air anomaly (mGal)
    freeair = -pot_xr.radial.data * 1e5 - gamma
    freeair_xr = xr.DataArray(
        freeair, dims=("lat", "lon"),
        coords={"lat": lat0, "lon": lon0}, name="freeair")

    # -- Bouguer correction (spherical harmonic finite-amplitude)
    bc, _ = pysh.gravmag.CilmPlusRhoHDH(
        topo_grid.data,
        nmax=8,
        mass=pot.mass,
        rho=density_grid.data * (1.0 - porosity_bouguer),  # φ used HERE only
        lmax=lmax,
    )
    bc_coeffs = pysh.SHGravCoeffs.from_array(
        bc, gm=bl.Moon2015.geocentric_grav_const, r0=bl.Moon2015.radius)
    bc_grid = bc_coeffs.expand(
        lmax=lmax, a=R_moon + obs_height, f=0, extend=False)
    bc_raw_xr = bc_grid.to_xarray()
    bc_xr = xr.DataArray(
        -bc_raw_xr.radial.data * 1e5,
        dims=("lat", "lon"),
        coords={"lat": lat0, "lon": lon0}, name="bc")

    # -- Bouguer anomaly
    ba_xr = xr.DataArray(
        freeair_xr.data - bc_xr.data,
        dims=("lat", "lon"),
        coords={"lat": lat0, "lon": lon0}, name="bouguer")

    print(f"   Global shape: {ba_xr.shape}")
    print(f"   Bouguer range: [{float(ba_xr.min()):.1f}, {float(ba_xr.max()):.1f}] mGal")

    # ═══════════════════════════════════════════════════════════════════════
    # 2. Normalise longitudes to [-180, 180)
    # ═══════════════════════════════════════════════════════════════════════
    print("2. Normalising longitudes to [-180, 180) ...")

    def _normalize_lon(da):
        return da.assign_coords(
            lon=(((da.lon + 180) % 360) - 180)
        ).sortby("lon")

    ba_xr = _normalize_lon(ba_xr)
    topo_xr = _normalize_lon(topo_xr)
    density_xr = _normalize_lon(density_xr)

    print(f"   Lon range: [{float(ba_xr.lon.min()):.2f}, {float(ba_xr.lon.max()):.2f}]")

    # ═══════════════════════════════════════════════════════════════════════
    # 3. Build odd-sized target grid
    # ═══════════════════════════════════════════════════════════════════════
    print("3. Building target grid ...")

    lat_lo, lat_hi = lat_range
    lon_lo, lon_hi = lon_range

    def _build_odd_grid(vmin, vmax, step):
        lo, hi = sorted([float(vmin), float(vmax)])
        n = int(round((hi - lo) / step)) + 1
        if n % 2 == 0:
            n += 1
        return lo + step * np.arange(n)

    lat_target = _build_odd_grid(lat_lo, lat_hi, grid_step_deg)
    lon_target = _build_odd_grid(lon_lo, lon_hi, grid_step_deg)
    print(f"   Grid: lat={len(lat_target)} (odd={len(lat_target)%2==1}), "
          f"lon={len(lon_target)} (odd={len(lon_target)%2==1})")

    # ═══════════════════════════════════════════════════════════════════════
    # 4. Interpolate all fields to target grid
    # ═══════════════════════════════════════════════════════════════════════
    print("4. Interpolating to target grid ...")

    def _interp(da, lat_tgt, lon_tgt):
        da2 = da.sortby("lat").sortby("lon")
        _, idx = np.unique(np.round(da2.lon.values.astype(float), 10),
                           return_index=True)
        da2 = da2.isel(lon=np.sort(idx))
        return da2.interp(lat=lat_tgt, lon=lon_tgt,
                          kwargs={"fill_value": "extrapolate"})

    ba_sub = _interp(ba_xr, lat_target, lon_target)
    topo_sub = _interp(topo_xr, lat_target, lon_target)
    density_sub = _interp(density_xr, lat_target, lon_target)

    print(f"   Sub-grid shape: {ba_sub.shape}")

    # ═══════════════════════════════════════════════════════════════════════
    # 5. Mare basalt correction
    # ═══════════════════════════════════════════════════════════════════════
    print("5. Computing mare basalt gravity correction ...")

    if mare_txt_path is None:
        raise ValueError("mare_txt_path is required")

    mare_data = np.loadtxt(mare_txt_path)
    mare_lat = np.linspace(90, -90, mare_data.shape[0])
    mare_lon = np.linspace(0, 360, mare_data.shape[1], endpoint=False)
    mare_xr = xr.DataArray(
        mare_data, dims=("lat", "lon"),
        coords={"lat": mare_lat, "lon": mare_lon}, name="mare_thickness")

    # Convert mare to [-180, 180) and interpolate
    mare_xr = mare_xr.assign_coords(
        lon=(((mare_xr.lon + 180) % 360) - 180)
    ).sortby("lon")
    mare_sub = mare_xr.interp(lat=lat_target, lon=lon_target,
                              kwargs={"fill_value": "extrapolate"})

    lon_arr = ba_sub.lon.values.astype(float)
    lat_arr = ba_sub.lat.values.astype(float)
    lon2d_g, lat2d_g = np.meshgrid(lon_arr, lat_arr)

    # Tesseroid layer: mare basalt
    surface_mare = topo_sub.values
    reference_mare = topo_sub.values - mare_sub.values * 1e3
    rho_mare = 3100.0 - density_sub.values  # excess density of basalt

    mare_layer = hm.tesseroid_layer(
        (lon_arr, lat_arr),
        surface=surface_mare,
        reference=reference_mare,
        properties={"density": rho_mare},
    )
    coords = (lon2d_g, lat2d_g, (R_moon + obs_height) * np.ones_like(lon2d_g))
    g_mare = mare_layer.tesseroid_layer.gravity(coords, field="g_z", progressbar=True)

    g_mare_xr = xr.DataArray(
        g_mare, dims=("lat", "lon"),
        coords={"lat": lat_arr, "lon": lon_arr}, name="g_mare")

    ba_no_mare_xr = xr.DataArray(
        ba_sub.values - g_mare_xr.values,
        dims=("lat", "lon"),
        coords={"lat": lat_arr, "lon": lon_arr}, name="bouguer_no_mare")

    print(f"   g_mare range:   [{float(g_mare.min()):.2f}, {float(g_mare.max()):.2f}] mGal")
    print(f"   ba_no_mare range: [{float(ba_no_mare_xr.min()):.1f}, "
          f"{float(ba_no_mare_xr.max()):.1f}] mGal")

    # ═══════════════════════════════════════════════════════════════════════
    # 6. Assemble & optionally save
    # ═══════════════════════════════════════════════════════════════════════
    print("6. Assembling output ...")

    ds_out = xr.Dataset(
        data_vars={
            "bouguer_raw":      ba_sub,
            "bouguer_no_mare":  ba_no_mare_xr,
            "topography":       topo_sub,
            "density_crust":    density_sub,       # RAW grain density
            "mare_thickness_km": mare_sub,
            "g_mare":           g_mare_xr,
        },
        attrs={
            "description": "Apollo-region input for Moho inversion.",
            "obs_height_m": float(obs_height),
            "porosity_bouguer": float(porosity_bouguer),
            "note": ("Bouguer correction used φ={porosity_bouguer}. "
                     "density_crust is RAW grain density — "
                     "the inversion must apply its own porosity scaling."),
            "lmax": int(lmax),
            "grid_step_deg": float(grid_step_deg),
            "lat_range": f"[{lat_lo}, {lat_hi}]",
            "lon_range": f"[{lon_lo}, {lon_hi}]",
            "grid_shape": f"{ba_sub.shape}",
        },
    )

    if out_nc_path is not None:
        out_nc_path = Path(out_nc_path)
        out_nc_path.parent.mkdir(parents=True, exist_ok=True)
        ds_out.to_netcdf(out_nc_path)
        print(f"   Saved: {out_nc_path}")

    print("=" * 60)
    print("Preprocessing complete.")
    print("=" * 60)

    return ds_out


# ═══════════════════════════════════════════════════════════════════════════════
# Standalone entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    prepare_apollo_input(
        obs_height=30e3,
        porosity_bouguer=0.12,
        lmax=310,
        grid_step_deg=0.25,
        lat_range=(-15, 35),
        lon_range=(-30, 20),
        density_sh_path=DATA_DIR / "GRAILCrustalThicknessArchive"
                         / "GRAILCrustalThicknessArchive" / "Data"
                         / "grain_density_310.sh",
        mare_txt_path=DATA_DIR / "Grid_mare_Du_Te40.txt",
        out_nc_path=DATA_DIR / "apollo_input_gravity_mare_corrected.nc",
    )
