"""Crustal thickness computation utilities."""

import numpy as np
import boule as bl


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
