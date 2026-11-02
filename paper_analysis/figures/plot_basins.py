import numpy as np
import cartopy.crs as ccrs
from cartopy.geodesic import Geodesic
import matplotlib.patheffects as pe

R_MOON = 1737400.0
_geod_moon = Geodesic(radius=R_MOON, flattening=0)

def _wrap180(lon_deg):
    return ((lon_deg + 180) % 360) - 180

def add_basin(
    ax, name, lat0, lon0, r_km,
    *,
    edgecolor="0.15",
    lw=0.8,
    alpha=0.75,
    n_samples=360,
    label=True,
    label_kwargs=None,
    label_position=None,   # "top" | "bottom" | None
    label_offset=(0.0, 0.0),
):
    pts = _geod_moon.circle(lon=lon0, lat=lat0, radius=r_km * 1000, n_samples=n_samples)

    lons = _wrap180(pts[:, 0])
    lats = pts[:, 1]

    # 闭合圆圈
    lons = np.append(lons, lons[0])
    lats = np.append(lats, lats[0])

    dlon = np.diff(lons)
    breaks = np.where(np.abs(dlon) > 180)[0] + 1
    segments = np.split(np.column_stack([lons, lats]), breaks)

    for seg in segments:
        if len(seg) < 2:
            continue
        ax.plot(
            seg[:, 0], seg[:, 1],
            transform=ccrs.PlateCarree(),
            color=edgecolor,
            linewidth=lw,
            alpha=alpha,
            zorder=6
        )

    # 标注
    if label:
        if label_kwargs is None:
            label_kwargs = {}

        # 计算标签位置：圆圈上方 / 下方 / 自定义偏移
        if label_position == "top":
            deg_per_km = 180.0 / (np.pi * R_MOON / 1000.0)
            angular_r = r_km * deg_per_km + 2.5
            dlon_off, dlat_off = 0.0, angular_r
        elif label_position == "bottom":
            deg_per_km = 180.0 / (np.pi * R_MOON / 1000.0)
            angular_r = r_km * deg_per_km + 2.5
            dlon_off, dlat_off = 0.0, -angular_r
        else:
            dlon_off, dlat_off = label_offset

        lon_t = _wrap180(lon0 + dlon_off)
        lat_t = lat0 + dlat_off

        ax.text(
            lon_t, lat_t, name,
            transform=ccrs.PlateCarree(),
            fontsize=13,
            ha="center",
            va="center",
            color="white",
            path_effects=[pe.withStroke(linewidth=1.2, foreground="black")],
            zorder=8,
            **label_kwargs
        )

