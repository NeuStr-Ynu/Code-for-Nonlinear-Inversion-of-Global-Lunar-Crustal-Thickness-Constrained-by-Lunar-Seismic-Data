import numpy as np
import xarray as xr
import pyshtools as pysh
import boule as bl
import harmonica as hm
import verde as vd


def cal_bourguer_sphercial(obs_height, density_filename, porosity, lmax=310):
    """
    球谐法计算布格重力异常（mGal）。
    """
    density = pysh.SHCoeffs.from_file(density_filename, lmax=lmax)
    density_grid = density.expand(grid="DH2", lmax=lmax, extend=False)
    density_xr = density_grid.to_xarray()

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

    topo = pysh.datasets.Moon.LDEM_shape_pa()
    topo_grid = topo.expand(grid="DH2", lmax=lmax, extend=False)
    topo_xr = topo_grid.to_xarray()

    lon0 = pot_xr.lon.values.astype(float)
    lat0 = pot_xr.lat.values.astype(float)
    lon2d, lat2d = np.meshgrid(lon0, lat0)
    gamma = bl.Moon2015.normal_gravity(latitude=lat2d, height=obs_height)

    freeair = -pot_xr.radial.data * 1e5 - gamma
    freeair_xr = xr.DataArray(
        freeair,
        dims=("lat", "lon"),
        coords={"lat": lat0, "lon": lon0},
        name="freeair",
    )

    bc, _ = pysh.gravmag.CilmPlusRhoHDH(
        topo_grid.data,
        nmax=8,
        mass=pot.mass,
        rho=density_grid.data * (1 - porosity),
        lmax=lmax,
    )
    bc_coff = pysh.SHGravCoeffs.from_array(
        bc,
        gm=bl.Moon2015.geocentric_grav_const,
        r0=bl.Moon2015.radius,
    )
    bc_grid = bc_coff.expand(
        lmax=lmax, a=bl.Moon2015.mean_radius + obs_height, f=0, extend=False
    )
    bc_raw_xr = bc_grid.to_xarray()
    bc_xr = xr.DataArray(
        -bc_raw_xr.radial.data * 1e5,
        dims=("lat", "lon"),
        coords={"lat": lat0, "lon": lon0},
        name="bc",
    )
    ba_xr = xr.DataArray(
        freeair_xr.data - bc_xr.data,
        dims=("lat", "lon"),
        coords={"lat": lat0, "lon": lon0},
        name="bouguer",
    )

    density_eff_xr = xr.DataArray(
        density_xr.values * (1 - porosity),
        dims=("lat", "lon"),
        coords={"lat": density_xr.lat.values, "lon": density_xr.lon.values},
        name="density_eff",
    )
    return ba_xr, topo_xr, density_eff_xr


def build_target_grid(ba_xr, test=True, region=(0, 359.99999, -90, 90)):
    """
    生成目标网格中心点坐标。
    test=True 时使用 1° 网格（lat=181, lon=360）。
    """
    nlat, nlon = ba_xr.shape
    shape_full = (nlat + 1, nlon + 1)
    shape_test = (90 * 2 + 1, 180 * 2 + 1)
    shape_use = shape_test if test else shape_full

    grid_lon, grid_lat = vd.grid_coordinates(region=region, shape=shape_use)
    lon_o = np.sort(np.unique(grid_lon))
    lat_o = np.sort(np.unique(grid_lat))
    lon = 0.5 * (lon_o[:-1] + lon_o[1:])
    lat = 0.5 * (lat_o[:-1] + lat_o[1:])
    return lon, lat


def _to_grid(da, lat_new, lon_new,is_lon360):
    da2 = da.sortby("lat")
    lon0360 = np.mod(da2.lon.values.astype(float), 360.0)
    da2 = da2.assign_coords(lon=lon0360).sortby("lon")
    _, idx = np.unique(np.round(da2.lon.values, 10), return_index=True)
    da2 = da2.isel(lon=np.sort(idx))
    return da2.interp(lat=lat_new, lon=lon_new, kwargs={"fill_value": "extrapolate"})


def load_mare_thickness_txt(txt_path):
    """
    读取 Grid_mare_Du_Te40.txt 类厚度模型，返回 xarray.DataArray。
    """
    data = np.loadtxt(txt_path)
    lat = np.linspace(90, -90, data.shape[0])
    lon = np.linspace(0, 360, data.shape[1], endpoint=False)
    return xr.DataArray(
        data,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="mare_thickness",
    )


def apply_mare_correction(ba_xr_sub, topo_xr_sub, density_xr_sub, mare_xr_sub, obs_height):
    """
    扣除月海影响：
    上表面 = topo_xr_sub
    下表面 = topo_xr_sub - mare_xr_sub
    密度 = 2850 - density_xr_sub
    """
    lon = ba_xr_sub.lon.values.astype(float)
    lat = ba_xr_sub.lat.values.astype(float)
    lon2d, lat2d = np.meshgrid(lon, lat)

    r_moon = bl.Moon2015.mean_radius
    surface = topo_xr_sub.values
    reference = topo_xr_sub.values - mare_xr_sub.values*1e3
    rho_mare = 2850.0 - density_xr_sub.values

    mare_layer = hm.tesseroid_layer(
        (lon, lat),
        surface=surface,
        reference=reference,
        properties={"density": rho_mare},
    )
    coordinates = (lon2d, lat2d, (r_moon + obs_height) * np.ones_like(lon2d))
    g_mare = mare_layer.tesseroid_layer.gravity(coordinates, field="g_z", progressbar=True)

    g_mare_xr = xr.DataArray(
        g_mare,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="g_mare",
    )
    ba_no_mare_xr = xr.DataArray(
        ba_xr_sub.values - g_mare_xr.values,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="bouguer_no_mare",
    )
    return ba_no_mare_xr, g_mare_xr


def apply_lateral_density_correction(
    ba_xr_sub,
    density_xr_sub,
    obs_height,
    crust_thick,
    porosity,
):
    """
    按 density_crust.ipynb 方法扣除月壳横向密度变化：
    1) density_anomaly = density - weighted_mean(density)
    2) density_anomaly_eff = density_anomaly * (1 - porosity)
    3) 体层: surface=R-crust_thick, reference=R
    """
    lon = ba_xr_sub.lon.values.astype(float)
    lat = ba_xr_sub.lat.values.astype(float)
    lon2d, lat2d = np.meshgrid(lon, lat)
    r_moon = bl.Moon2015.mean_radius

    weights = np.cos(np.deg2rad(density_xr_sub.lat))
    density_anomaly_xr = density_xr_sub - density_xr_sub.weighted(weights).mean(("lat", "lon"))
    density_anomaly_eff = density_anomaly_xr * (1 - porosity)

    surface = (r_moon - crust_thick) * np.ones_like(density_anomaly_eff.values)
    reference = r_moon * np.ones_like(density_anomaly_eff.values)

    dens_layer = hm.tesseroid_layer(
        (lon, lat),
        surface=surface,
        reference=reference,
        properties={"density": density_anomaly_eff.values},
    )
    coordinates = (lon2d, lat2d, (r_moon + obs_height) * np.ones_like(lon2d))
    g_lateral = dens_layer.tesseroid_layer.gravity(
        coordinates,
        field="g_z",
        progressbar=True,
    )

    g_lateral_xr = xr.DataArray(
        g_lateral,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="g_lateral_density",
    )
    ba_no_lateral_xr = xr.DataArray(
        ba_xr_sub.values - g_lateral_xr.values,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="bouguer_no_lateral_density",
    )
    return ba_no_lateral_xr, g_lateral_xr, density_anomaly_eff


def build_input_signal(
    obs_height,
    density_filename,
    porosity,
    mare_txt_path,
    crust_thick,
    lmax=310,
    test=True,
):
    """
    总入口：
    1) 球谐布格异常
    2) 统一插值到目标网格
    3) 扣除月海影响
    4) 扣除月壳横向密度变化
    返回最终输入信号和关键中间量
    """
    ba_xr, topo_xr, density_xr = cal_bourguer_sphercial(
        obs_height=obs_height,
        density_filename=density_filename,
        porosity=porosity,
        lmax=lmax,
    )

    mare_xr = load_mare_thickness_txt(mare_txt_path)
    lon, lat = build_target_grid(ba_xr, test=test)

    ba_xr_sub = _to_grid(ba_xr, lat, lon)
    topo_xr_sub = _to_grid(topo_xr, lat, lon)
    density_xr_sub = _to_grid(density_xr, lat, lon)
    mare_xr_sub = _to_grid(mare_xr, lat, lon)

    ba_no_mare_xr, g_mare_xr = apply_mare_correction(
        ba_xr_sub=ba_xr_sub,
        topo_xr_sub=topo_xr_sub,
        density_xr_sub=density_xr_sub,
        mare_xr_sub=mare_xr_sub,
        obs_height=obs_height,
    )

    ba_input_xr, g_lateral_xr, density_anomaly_eff_xr = apply_lateral_density_correction(
        ba_xr_sub=ba_no_mare_xr,
        density_xr_sub=density_xr_sub,
        obs_height=obs_height,
        crust_thick=crust_thick,
        porosity=porosity,
    )

    return {
        "lon": lon,
        "lat": lat,
        "bouguer_xr": ba_xr,
        "topo_xr": topo_xr,
        "density_xr": density_xr,
        "mare_xr": mare_xr,
        "bouguer_xr_sub": ba_xr_sub,
        "topo_xr_sub": topo_xr_sub,
        "density_xr_sub": density_xr_sub,
        "mare_xr_sub": mare_xr_sub,
        "g_mare_xr": g_mare_xr,
        "bouguer_no_mare_xr": ba_no_mare_xr,
        "density_anomaly_eff_xr": density_anomaly_eff_xr,
        "g_lateral_density_xr": g_lateral_xr,
        "input_signal_xr": ba_input_xr,
    }
