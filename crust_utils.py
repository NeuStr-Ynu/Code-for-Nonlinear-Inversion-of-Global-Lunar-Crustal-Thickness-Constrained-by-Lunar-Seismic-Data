"""Crustal thickness computation and result-saving utilities."""

import numpy as np
import xarray as xr
import boule as bl


def save_run_to_netcdf(out_path, lon, lat, ba_obs, g_rho, ba_input, g_pred,
                       residual, surface_inv, crust_thickness_km, density_contrast,
                       rms_history, attrs):
    """Save a single inversion run to NetCDF."""
    attrs_clean = {}
    for k, v in attrs.items():
        if isinstance(v, (np.bool_, bool)):
            attrs_clean[k] = int(v)
        elif isinstance(v, np.generic):
            attrs_clean[k] = v.item()
        else:
            attrs_clean[k] = v

    ds = xr.Dataset(
        data_vars={
            "bouguer_obs": (("lat", "lon"), ba_obs),
            "g_rho": (("lat", "lon"), g_rho),
            "input_gravity": (("lat", "lon"), ba_input),
            "predicted_gravity": (("lat", "lon"), g_pred),
            "residual": (("lat", "lon"), residual),
            "surface_inv": (("lat", "lon"), surface_inv),
            "crust_thickness_km": (("lat", "lon"), crust_thickness_km),
            "density_contrast": (("lat", "lon"), density_contrast),
            "rms_history": (("iter",), np.asarray(rms_history, dtype=float)),
        },
        coords={
            "lat": np.asarray(lat, dtype=float),
            "lon": np.asarray(lon, dtype=float),
            "iter": np.arange(len(rms_history), dtype=int),
        },
        attrs=attrs_clean,
    )
    ds.to_netcdf(out_path)


def compute_crust_thickness(topo, reference, surface_inv):
    """
    Compute crustal thickness (km) from topography and inverted Moho surface.

    Automatically detects whether `topo` is absolute radius (distance from
    Moon centre, ~1.74e6 m) or relative to the mean sphere (~±8 km), and
    converts to relative if needed.

    Parameters
    ----------
    topo : 2D array
        Topography grid (m), absolute radius or relative to mean sphere.
    reference : 2D array
        Reference Moho offset (m), typically negative.
    surface_inv : 2D array
        Inverted Moho relief relative to reference (m).

    Returns
    -------
    crust_thickness_km : 2D array
        Crustal thickness in km.
    """
    if np.nanmedian(np.abs(topo)) > 1e6:
        topo_rel = topo - bl.Moon2015.mean_radius
    else:
        topo_rel = topo

    moho_rel = reference + surface_inv
    return (topo_rel - moho_rel) / 1e3
