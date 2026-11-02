"""
全月面 Moho 反演 — 全局参数扫描 + 断点续传
============================================
扫描参数：全月平均孔隙度 p × 月幔密度 ρ_m × 参考月壳厚度 H₀
评分标准：Apollo 12/15/16 地震约束的高斯似然（χ²）

节省算力策略：先固定 H₀ 计算横向密度重力校正（只算 N_H 次），
然后循环 ρ_m（与 g_lateral 无关）。

断点续传：completed_runs.json 记录“运行编号 → 完整配置哈希”，只有结果文件
存在且配置完全一致时才跳过，避免复用不同孔隙度或分辨率的旧缓存。
"""

import numpy as np
import pickle
import json
import sys
import shutil
import argparse
import hashlib
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# 打印健壮性：输出被重定向到管道或文件（GBK 代码页）时也能正常打印
try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

# ══════════════════════════════════════════════════════════════════════════════
# 用户可修改配置
# ══════════════════════════════════════════════════════════════════════════════

TEST_MODE = False         # True: 4°×4° 快速验证, False: 1°×1° 全分辨率
OBS_HEIGHT = 30e3         # 观测高度 (m)
LMAX = 310                # 球谐截断阶数
MU = 1e-10                # 正则化参数

# Kim et al. (2025) 允许的全月平均地壳孔隙度范围（离散均匀先验）
POROSITY_VALS = np.array([0.06, 0.08, 0.10, 0.12], dtype=float)
#POROSITY_VALS = np.array([0.12], dtype=float)
MANTLE_RHO_VALS = np.array([3100.0, 3150, 3200.0, 3250, 3300.0, 3350, 3400.0, 3450, 3500.0])
REFERENCE_DEPTH_VALS = np.arange(20.0, 50.1, 2.5) * 1e3

MAX_ITER = 20
GTOL = 0.05

# ══════════════════════════════════════════════════════════════════════════════
# Apollo 地震约束站点
# ══════════════════════════════════════════════════════════════════════════════

APOLLO_SITES = {
    "Apollo 12": {"lon_east": -23.422, "lat": -3.012, "thick_m": 32.2e3, "sigma_m": 6.7e3},
    "Apollo 15": {"lon_east":   3.634, "lat": 26.132, "thick_m": 29.4e3, "sigma_m": 6.0e3},
    "Apollo 16": {"lon_east":  15.498, "lat": -8.973, "thick_m": 41.1e3, "sigma_m": 10.6e3},
}

# ══════════════════════════════════════════════════════════════════════════════
# 路径
# ══════════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).parent.parent
DENSITY_SH = str(PROJECT_ROOT / "GRAILCrustalThicknessArchive" / "GRAILCrustalThicknessArchive" / "Data" / "grain_density_310.sh")
MARE_TXT = str(PROJECT_ROOT / "Grid_mare_Du_Te40.txt")

RESULTS_DIR = Path(__file__).parent / "ensemble_results"
PRECOMPUTED_DIR = RESULTS_DIR / "precomputed"
COMPLETED_FILE = RESULTS_DIR / "completed_runs.json"

R_moon = None


def _load_scientific_dependencies():
    """延迟导入科学计算依赖，使 ``--dry-run`` 不需要地学环境。"""
    global xr, hm, R_moon
    global cal_bourguer_sphercial, load_mare_thickness_txt, apply_mare_correction
    global MohoLayer, MohoInversion, compute_crust_thickness

    import xarray as xr_module
    import harmonica as hm_module
    import boule as bl
    from cal_input_signal import (
        cal_bourguer_sphercial as cal_bourguer_sphercial_func,
        load_mare_thickness_txt as load_mare_thickness_txt_func,
        apply_mare_correction as apply_mare_correction_func,
    )
    from mohoinv_development_8 import MohoLayer as MohoLayerClass
    from mohoinv_development_8 import MohoInversion as MohoInversionClass
    from crust_utils import compute_crust_thickness as compute_crust_thickness_func

    xr = xr_module
    hm = hm_module
    R_moon = bl.Moon2015.mean_radius
    cal_bourguer_sphercial = cal_bourguer_sphercial_func
    load_mare_thickness_txt = load_mare_thickness_txt_func
    apply_mare_correction = apply_mare_correction_func
    MohoLayer = MohoLayerClass
    MohoInversion = MohoInversionClass
    compute_crust_thickness = compute_crust_thickness_func


# ══════════════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════════════

def _lon_to_360(lon_east):
    """将 ±180 经度转为 0~360"""
    return float((lon_east + 360) % 360)


def _build_global_grid(step_deg):
    """
    生成全局等间距中心点网格。
    返回 lon_centers, lat_centers: 1D array (0~360, -90~90)
    """
    n_lon_edges = int(360 / step_deg) + 1
    n_lat_edges = int(180 / step_deg) + 1
    if n_lon_edges % 2 == 0:
        n_lon_edges += 1
    if n_lat_edges % 2 == 0:
        n_lat_edges += 1

    lon_edges = np.linspace(0, 360, n_lon_edges)
    lon_edges[-1] = 359.99999  # 避免 harmonica 检测到 360° 与 0° 重叠
    lat_edges = np.linspace(-90, 90, n_lat_edges)

    lon = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    return lon, lat


def load_completed_runs():
    """读取 ``run_id -> config_sha256`` 映射。旧版列表不会被误复用。"""
    if COMPLETED_FILE.exists():
        with open(COMPLETED_FILE, "r") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
        print("  注意：检测到旧版 completed_runs.json；为避免配置串用，本次不复用。")
    return {}


def save_completed_runs(completed):
    """原子写入已完成反演映射，防止中断后JSON损坏。"""
    COMPLETED_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = COMPLETED_FILE.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(dict(sorted(completed.items())), f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, COMPLETED_FILE)


def porosity_tag(porosity):
    """将0.06转换为适合路径使用的p0p06。"""
    return f"p{porosity:.2f}".replace(".", "p")


def run_folder_name(porosity, rho_m, d_ref):
    """生成结果目录；保留global_rho*_D*前缀以兼容既有后处理glob。"""
    return f"global_rho{int(rho_m)}_D{int(round(d_ref))}_{porosity_tag(porosity)}"


def build_run_config(porosity, rho_m, d_ref, step_deg):
    """生成决定一次反演身份的完整配置。"""
    return {
        "porosity": float(porosity),
        "mantle_rho_kgm3": float(rho_m),
        "reference_depth_m": float(d_ref),
        "grid_step_deg": float(step_deg),
        "obs_height_m": float(OBS_HEIGHT),
        "lmax": int(LMAX),
        "mu": float(MU),
        "max_iter": int(MAX_ITER),
        "gtol": float(GTOL),
        "density_file": str(Path(DENSITY_SH).resolve()),
        "mare_file": str(Path(MARE_TXT).resolve()),
    }


def config_sha256(config):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_is_complete(run_id, expected_sha):
    """只有配置哈希与三个必需输出均一致时才允许跳过。"""
    folder = RESULTS_DIR / run_id
    manifest = folder / "manifest.json"
    required = [folder / "result.nc", folder / "residual.nc", folder / "other_data.pkl"]
    if not manifest.exists() or not all(path.exists() for path in required):
        return False
    try:
        with open(manifest, "r") as f:
            return json.load(f).get("config_sha256") == expected_sha
    except (OSError, json.JSONDecodeError):
        return False


def get_apollo_topos(topo_da):
    """从全局地形网格插值 Apollo 站点地形高度（相对平均球面, m）"""
    topos = []
    for site in APOLLO_SITES.values():
        lon360 = _lon_to_360(site["lon_east"])
        t = float(topo_da.interp(lat=site["lat"], lon=lon360, method="linear").values)
        # 如果地形是绝对半径则转为相对高度
        if t > 1e6:
            t -= R_moon
        topos.append(t)
    return topos


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1: 全局预处理
# ══════════════════════════════════════════════════════════════════════════════

def run_preprocessing(porosity, cache_dir, step_deg):
    """
    计算全局布格重力 → 插值目标网格 → 月海校正 → 保存 base_gravity.nc
    同时保存 topography.nc 和 density_crust.nc
    """
    print("=" * 60)
    print("Phase 1: 全局预处理 — 球谐布格 + 月海校正")
    print("=" * 60)

    mode_label = f"{step_deg:.0f}°×{step_deg:.0f}°"
    print(f"模式: {'TEST' if step_deg == 4.0 else 'FULL'} → {mode_label}")

    # 1a. 球谐法全局布格重力
    print("\n[1a] 计算球谐布格重力异常 ...")
    ba_xr, topo_xr, density_xr = cal_bourguer_sphercial(
        obs_height=OBS_HEIGHT,
        density_filename=DENSITY_SH,
        porosity=porosity,
        lmax=LMAX,
    )
    print(f"  全球原始 shape: {ba_xr.shape}")

    # 1b. 生成目标网格并插值
    print(f"\n[1b] 插值到目标 {mode_label} 网格 ...")
    lon_tgt, lat_tgt = _build_global_grid(step_deg)
    print(f"  lon: {lon_tgt[0]:.2f} ~ {lon_tgt[-1]:.2f}, n={len(lon_tgt)}")
    print(f"  lat: {lat_tgt[0]:.2f} ~ {lat_tgt[-1]:.2f}, n={len(lat_tgt)}")
    print(f"  grid odd: lat={len(lat_tgt) % 2 == 1}, lon={len(lon_tgt) % 2 == 1}")

    # 将 ba_xr 转为 0~360
    ba_xr_360 = ba_xr.assign_coords(
        lon=((ba_xr.lon.values + 360) % 360)
    ).sortby("lon")
    _, _idx = np.unique(np.round(ba_xr_360.lon.values, 10), return_index=True)
    ba_xr_360 = ba_xr_360.isel(lon=np.sort(_idx))

    topo_xr_360 = topo_xr.assign_coords(
        lon=((topo_xr.lon.values + 360) % 360)
    ).sortby("lon")
    _, _idx_t = np.unique(np.round(topo_xr_360.lon.values, 10), return_index=True)
    topo_xr_360 = topo_xr_360.isel(lon=np.sort(_idx_t))

    density_xr_360 = density_xr.assign_coords(
        lon=((density_xr.lon.values + 360) % 360)
    ).sortby("lon")
    _, _idx_d = np.unique(np.round(density_xr_360.lon.values, 10), return_index=True)
    density_xr_360 = density_xr_360.isel(lon=np.sort(_idx_d))

    ba_sub = ba_xr_360.interp(lat=lat_tgt, lon=lon_tgt,
                              kwargs={"fill_value": "extrapolate"})
    topo_sub = topo_xr_360.interp(lat=lat_tgt, lon=lon_tgt,
                                  kwargs={"fill_value": "extrapolate"})
    density_sub = density_xr_360.interp(lat=lat_tgt, lon=lon_tgt,
                                        kwargs={"fill_value": "extrapolate"})

    # 1c. 月海校正
    print("\n[1c] 月海玄武岩校正 ...")
    mare_xr = load_mare_thickness_txt(MARE_TXT)
    mare_sub = mare_xr.interp(lat=lat_tgt, lon=lon_tgt,
                              kwargs={"fill_value": "extrapolate"})

    ba_no_mare, g_mare = apply_mare_correction(
        ba_xr_sub=ba_sub,
        topo_xr_sub=topo_sub,
        density_xr_sub=density_sub,
        mare_xr_sub=mare_sub,
        obs_height=OBS_HEIGHT,
    )
    print(f"  g_mare  范围: {float(g_mare.min()):.2f} ~ {float(g_mare.max()):.2f} mGal")
    print(f"  ba_no_mare 范围: {float(ba_no_mare.min()):.2f} ~ {float(ba_no_mare.max()):.2f} mGal")

    # 1d. 保存
    print("\n[1d] 保存基础数据 ...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ba_no_mare.name = "base_gravity"
    ba_no_mare.attrs.update({
        "units": "mGal",
        "description": "Bouguer anomaly after mare correction",
        "porosity": float(porosity),
        "grid_step_deg": float(step_deg),
        "lmax": int(LMAX),
        "obs_height_m": float(OBS_HEIGHT),
    })
    ba_no_mare.to_netcdf(cache_dir / "base_gravity.nc")

    topo_sub.name = "topography"
    topo_sub.attrs["units"] = "m"
    topo_sub.attrs["grid_step_deg"] = float(step_deg)
    topo_sub.to_netcdf(cache_dir / "topography.nc")

    density_sub.name = "density_crust"
    density_sub.attrs["units"] = "kg m-3"
    density_sub.attrs["porosity"] = float(porosity)
    density_sub.to_netcdf(cache_dir / "density_crust.nc")

    print("  基础数据已保存。")
    return ba_no_mare, topo_sub, density_sub


# ══════════════════════════════════════════════════════════════════════════════
# Phase 2: 按 H₀ 预计算输入重力信号
# ══════════════════════════════════════════════════════════════════════════════

def precompute_input_gravity(ba_no_mare, density_sub, d_ref, porosity, cache_dir):
    """
    对给定参考深度 H₀ = d_ref (m)：
      计算横向密度重力校正 g_lateral
      返回输入重力 = ba_no_mare - g_lateral
    同时保存到 precomputed/input_D{}.nc
    """
    nc_path = cache_dir / f"input_D{int(round(d_ref))}.nc"
    if nc_path.exists():
        print(f"  → input_D{int(d_ref)}.nc 已存在，跳过")
        return xr.load_dataset(nc_path)["input_gravity"]

    print(f"  计算 H₀={d_ref/1e3:.0f} km 的横向密度校正 ...")

    lon = ba_no_mare.lon.values.astype(float)
    lat = ba_no_mare.lat.values.astype(float)
    data_shape = (len(lat), len(lon))
    LON, LAT = np.meshgrid(lon, lat)

    # 密度异常（cos 纬度加权去均值）
    weights = np.cos(np.deg2rad(density_sub.lat))
    density_anomaly = density_sub - density_sub.weighted(weights).mean(("lat", "lon"))
    # density_sub由cal_bourguer_sphercial返回，约定为已包含孔隙度的有效密度。
    density_anomaly_eff = density_anomaly

    # Tesseroid 层: 上表面 = R_moon - d_ref, 下表面 = R_moon
    layer_dens = hm.tesseroid_layer(
        (lon, lat),
        surface=(R_moon - d_ref) * np.ones(data_shape),
        reference=R_moon * np.ones(data_shape),
        properties={"density": density_anomaly_eff.values},
    )
    coords_full = (LON, LAT, (R_moon + OBS_HEIGHT) * np.ones_like(LON))
    g_lateral = layer_dens.tesseroid_layer.gravity(
        coords_full, field="g_z", progressbar=False)

    input_gravity = ba_no_mare.values - g_lateral

    # 保存为 NetCDF
    ds = xr.Dataset(
        data_vars={
            "input_gravity": (("lat", "lon"), input_gravity),
            "g_lateral": (("lat", "lon"), g_lateral),
            "density_anomaly_eff": (("lat", "lon"), density_anomaly_eff.values),
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "reference_depth_m": float(d_ref),
            "porosity": float(porosity),
            "obs_height_m": OBS_HEIGHT,
            "lmax": int(LMAX),
        },
    )
    ds.to_netcdf(nc_path)
    print(f"  → 已保存 {nc_path.name}")
    return input_gravity


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3: 单个反演 + 评分 + 保存
# ══════════════════════════════════════════════════════════════════════════════

def run_one_inversion(input_gravity, density_sub, topo_sub,
                      porosity, rho_m, d_ref, step_deg):
    """
    执行一次 Moho 反演并保存结果。

    参数
    ----
    input_gravity : 2D array, 输入重力 (mGal)
    density_sub   : xr.DataArray, 月壳密度 (kg/m³)
    topo_sub      : xr.DataArray, 地形 (m, absolute or relative)
    rho_m         : float, 月幔密度 (kg/m³)
    d_ref         : float, 参考深度 (m)

    返回
    ----
    scores : dict, 地震约束评分
    """
    lon = input_gravity.lon.values.astype(float) if hasattr(input_gravity, 'lon') else density_sub.lon.values.astype(float)
    lat = input_gravity.lat.values.astype(float) if hasattr(input_gravity, 'lat') else density_sub.lat.values.astype(float)
    go = input_gravity.values if hasattr(input_gravity, 'values') else input_gravity

    shape = go.shape

    # 密度对比度 Δρ = ρ_m - ρ_crust_eff
    # density_sub 已是 ρ_crust * (1-φ)，无需再乘
    density_contrast = rho_m - density_sub.values
    reference = -d_ref * np.ones(shape)

    # 构造 MohoLayer + 反演
    moho_layer = MohoLayer(
        lon=lon, lat=lat,
        height=OBS_HEIGHT,
        reference=reference,
        surface=np.zeros(shape),
        density_contrast=density_contrast,
    )
    inv = MohoInversion(moho_layer, go, max_iter=MAX_ITER, mu=MU, quite=True)
    inv.inversion_gn(gtol=GTOL)

    # 地震评分
    seismic_lons_360 = [_lon_to_360(s["lon_east"]) for s in APOLLO_SITES.values()]
    seismic_lats = [s["lat"] for s in APOLLO_SITES.values()]
    seismic_thicks = [s["thick_m"] for s in APOLLO_SITES.values()]
    seismic_sigmas = np.array([s["sigma_m"] for s in APOLLO_SITES.values()], dtype=float)
    seismic_topos = get_apollo_topos(topo_sub)

    thickness_inv, diff, scores = inv.evaluate_seismic(
        seismic_lons_360, seismic_lats, seismic_thicks, seismic_topos)

    # 使用Kim et al.站点后验标准差计算高斯似然评分。
    thickness_inv = np.asarray(thickness_inv, dtype=float)
    seismic_thicks_arr = np.asarray(seismic_thicks, dtype=float)
    seismic_diff = thickness_inv - seismic_thicks_arr
    normalized_residual = seismic_diff / seismic_sigmas
    apollo_chi2 = float(np.sum(normalized_residual ** 2))
    apollo_log_likelihood = float(-0.5 * apollo_chi2)
    apollo_ivw_mae_m = float(
        np.sum(np.abs(seismic_diff) / seismic_sigmas ** 2)
        / np.sum(1.0 / seismic_sigmas ** 2)
    )

    # 月壳厚度 (km)
    crust_thickness_km = compute_crust_thickness(
        topo_sub.values, reference, inv.inverted_surface)

    # 残差
    residual = np.asarray(inv.residual_2d(), dtype=float)
    crust_thickness_km = np.asarray(crust_thickness_km, dtype=float)
    has_negative_thickness = bool(np.any(crust_thickness_km < 0.0))
    all_finite = bool(
        np.all(np.isfinite(crust_thickness_km))
        and np.all(np.isfinite(residual))
        and np.all(np.isfinite(thickness_inv))
    )
    model_valid = bool(all_finite and not has_negative_thickness)

    area_w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    finite_h = np.isfinite(crust_thickness_km)
    area_weighted_mean_km = float(
        np.sum(crust_thickness_km[finite_h] * area_w[finite_h])
        / np.sum(area_w[finite_h])
    ) if np.any(finite_h) else float("nan")

    # 保存结果
    run_id = run_folder_name(porosity, rho_m, d_ref)
    folder = RESULTS_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    run_config = build_run_config(porosity, rho_m, d_ref, step_deg)
    run_sha = config_sha256(run_config)

    # result.nc: 月壳厚度 + 地形
    topo_rel = topo_sub.values
    if np.nanmedian(np.abs(topo_rel)) > 1e6:
        topo_rel = topo_rel - R_moon

    ds_result = xr.Dataset(
        data_vars={
            "crust_thickness_km": (("lat", "lon"), crust_thickness_km),
            "topography_km": (("lat", "lon"), topo_rel / 1e3),
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "porosity": float(porosity),
            "mantle_rho": float(rho_m),
            "reference_depth_m": float(d_ref),
            "mu": float(MU),
            "config_sha256": run_sha,
            "model_valid": int(model_valid),
            "has_negative_thickness": int(has_negative_thickness),
        },
    )
    ds_result.to_netcdf(folder / "result.nc")

    # residual.nc: 残差空间分布
    ds_res = xr.Dataset(
        data_vars={
            "residual_mgal": (("lat", "lon"), residual),
        },
        coords={"lat": lat, "lon": lon},
        attrs={"units": "mGal"},
    )
    ds_res.to_netcdf(folder / "residual.nc")

    # other_data.pkl: 参数字典
    other_data = {
        "porosity": float(porosity),
        "mantle_rho_kgm3": float(rho_m),
        "reference_depth_m": float(d_ref),
        "obs_height_m": OBS_HEIGHT,
        "lmax": LMAX,
        "test_mode": bool(step_deg == 4.0),
        "grid_step_deg": float(step_deg),
        "mu": float(MU),
        "config": run_config,
        "config_sha256": run_sha,
        "seismic_scores": scores,
        "seismic_thickness_inv_m": thickness_inv.tolist(),
        "seismic_diff_m": seismic_diff.tolist(),
        "seismic_sigma_m": seismic_sigmas.tolist(),
        "apollo_chi2": apollo_chi2,
        "apollo_log_likelihood": apollo_log_likelihood,
        "apollo_inverse_variance_weighted_mae_m": apollo_ivw_mae_m,
        "model_valid": model_valid,
        "has_negative_thickness": has_negative_thickness,
        "all_finite": all_finite,
        "rms_history_mgal": inv.rms_history,
        "final_rms_mgal": inv.rms_history[-1] if inv.rms_history else None,
        "residual_stats": inv.residual_stats(),
        "apollo_sites": [
            {"name": name, "lon_east": s["lon_east"], "lat": s["lat"],
             "seismic_thick_m": s["thick_m"], "sigma_m": s["sigma_m"]}
            for name, s in APOLLO_SITES.items()
        ],
        "density_contrast_stats": {
            "min": float(np.nanmin(density_contrast)),
            "max": float(np.nanmax(density_contrast)),
            "mean": float(np.nanmean(density_contrast)),
        },
        "crust_thickness_stats_km": {
            "min": float(np.nanmin(crust_thickness_km)),
            "max": float(np.nanmax(crust_thickness_km)),
            "mean": float(np.nanmean(crust_thickness_km)),
            "area_weighted_mean": area_weighted_mean_km,
        },
    }
    with open(folder / "other_data.pkl", "wb") as f:
        pickle.dump(other_data, f)

    manifest = {
        "run_id": run_id,
        "config": run_config,
        "config_sha256": run_sha,
        "model_valid": model_valid,
        "outputs": ["result.nc", "residual.nc", "other_data.pkl"],
    }
    manifest_tmp = folder / "manifest.json.tmp"
    with open(manifest_tmp, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(manifest_tmp, folder / "manifest.json")

    return {
        "mae_m": float(np.mean(np.abs(seismic_diff))),
        "rmse_m": float(np.sqrt(np.mean(seismic_diff ** 2))),
        "bias_m": float(np.mean(seismic_diff)),
        "chi2": apollo_chi2,
        "ivw_mae_m": apollo_ivw_mae_m,
        "model_valid": model_valid,
        "config_sha256": run_sha,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════════════════

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Scan porosity, mantle density and reference Moho depth."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只列出计划和运行编号，不读取数据、不执行反演。",
    )
    parser.add_argument(
        "--max-new-runs", type=int, default=None,
        help="本次最多执行多少个新反演；适合先用1组验证。",
    )
    parser.add_argument(
        "--test-mode", action="store_true",
        help="强制使用4°测试网格；默认使用配置区TEST_MODE。",
    )
    return parser.parse_args()


def preprocessing_cache_dir(porosity, step_deg):
    tag = (
        f"{porosity_tag(porosity)}_grid{step_deg:g}deg_"
        f"lmax{LMAX}_h{int(round(OBS_HEIGHT))}m"
    )
    return PRECOMPUTED_DIR / tag


def main():
    args = _parse_args()
    test_mode = bool(TEST_MODE or args.test_mode)
    step_deg = 4.0 if test_mode else 1.0
    mode_label = f"{step_deg:.0f}°×{step_deg:.0f}°"
    total = len(POROSITY_VALS) * len(REFERENCE_DEPTH_VALS) * len(MANTLE_RHO_VALS)
    print("=" * 70)
    print(f"全月面 Moho 反演 — 参数扫描 + 断点续传")
    print(f"模式: {'TEST (4°)' if test_mode else 'FULL (1°)'}  |  网格 {mode_label}")
    print(f"p:   {POROSITY_VALS.tolist()}  ({len(POROSITY_VALS)} values)")
    print(f"ρ_m: {MANTLE_RHO_VALS[0]:.0f}~{MANTLE_RHO_VALS[-1]:.0f} step {MANTLE_RHO_VALS[1]-MANTLE_RHO_VALS[0]:.0f}  "
          f"({len(MANTLE_RHO_VALS)} values)")
    print(f"H₀:  {REFERENCE_DEPTH_VALS[0]/1e3:g}~{REFERENCE_DEPTH_VALS[-1]/1e3:g} km step "
          f"{(REFERENCE_DEPTH_VALS[1]-REFERENCE_DEPTH_VALS[0])/1e3:g}  "
          f"({len(REFERENCE_DEPTH_VALS)} values)")
    print(f"μ:   {MU:.3e}")
    print(f"总反演数: {total}")
    print("=" * 70)

    planned = []
    for porosity in POROSITY_VALS:
        for d_ref in REFERENCE_DEPTH_VALS:
            for rho_m in MANTLE_RHO_VALS:
                planned.append(run_folder_name(porosity, rho_m, d_ref))
    if args.dry_run:
        for run_id in planned:
            print(run_id)
        print(f"\nDry run完成：共计划 {len(planned)} 组；未读取数据，未执行反演。")
        return

    _load_scientific_dependencies()

    # ── Phase 0: 断点续传检查 ──
    completed = load_completed_runs()
    print(f"\nPhase 0: 断点续传 — 已完成 {len(completed)} 次反演")
    if completed:
        print(f"  已完成列表: {sorted(completed)}")

    done_count = 0
    skipped_count = 0
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PRECOMPUTED_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1~3：每个孔隙度必须独立预处理；每个(p,D)只算一次横向密度校正。
    stop_requested = False
    for porosity in POROSITY_VALS:
        cache_dir = preprocessing_cache_dir(porosity, step_deg)
        base_nc = cache_dir / "base_gravity.nc"
        topo_nc = cache_dir / "topography.nc"
        dens_nc = cache_dir / "density_crust.nc"

        if base_nc.exists() and topo_nc.exists() and dens_nc.exists():
            print(f"\nPhase 1: 加载 {porosity_tag(porosity)} 的独立缓存 ...")
            ba_no_mare = xr.load_dataset(base_nc)["base_gravity"]
            topo_sub = xr.load_dataset(topo_nc)["topography"]
            density_sub = xr.load_dataset(dens_nc)["density_crust"]
        else:
            ba_no_mare, topo_sub, density_sub = run_preprocessing(
                porosity, cache_dir, step_deg
            )

        lon_ref, lat_ref = _build_global_grid(step_deg)
        if not (ba_no_mare.lon.shape == lon_ref.shape
                and ba_no_mare.lat.shape == lat_ref.shape
                and np.allclose(ba_no_mare.lon.values, lon_ref, atol=1e-6)
                and np.allclose(ba_no_mare.lat.values, lat_ref, atol=1e-6)):
            raise RuntimeError(
                f"缓存网格与当前分辨率不一致：step_deg={step_deg}"
            )

        for d_ref in REFERENCE_DEPTH_VALS:
            print(f"\n{'─' * 60}\np={porosity:.2f}, H₀={d_ref/1e3:g} km\n{'─' * 60}")
            input_grav = precompute_input_gravity(
                ba_no_mare, density_sub, d_ref, porosity, cache_dir
            )

            for rho_m in MANTLE_RHO_VALS:
                run_id = run_folder_name(porosity, rho_m, d_ref)
                folder = RESULTS_DIR / run_id
                run_config = build_run_config(porosity, rho_m, d_ref, step_deg)
                expected_sha = config_sha256(run_config)

                if run_is_complete(run_id, expected_sha):
                    if completed.get(run_id) != expected_sha:
                        completed[run_id] = expected_sha
                        save_completed_runs(completed)
                    print(f"  [{run_id}] 已完成且配置一致，跳过")
                    skipped_count += 1
                    continue

                if args.max_new_runs is not None and done_count >= args.max_new_runs:
                    stop_requested = True
                    break

                print(f"\n  [{done_count + 1}] {run_id}")
                try:
                    scores = run_one_inversion(
                        input_grav, density_sub, topo_sub,
                        porosity, rho_m, d_ref, step_deg,
                    )
                    completed[run_id] = scores["config_sha256"]
                    save_completed_runs(completed)
                    done_count += 1
                    print(
                        f"  ✓ χ²={scores['chi2']:.4f}  |  "
                        f"IVW-MAE={scores['ivw_mae_m']/1e3:.3f} km  |  "
                        f"MAE={scores['mae_m']/1e3:.3f} km"
                    )
                except Exception as e:
                    print(f"  ✗ 反演失败: {e}")
                    if folder.exists():
                        shutil.rmtree(folder)
                    print("  已清理本次不完整文件夹；下次启动会重新计算。")
            if stop_requested:
                break
        if stop_requested:
            break

    print("\n" + "=" * 70)
    status = "达到 --max-new-runs，安全停止" if stop_requested else "全部完成"
    print(f"{status}！执行 {done_count} 次新反演，跳过 {skipped_count} 次已完成")
    print(f"结果目录: {RESULTS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()