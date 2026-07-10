"""
全月面 Moho 反演 — 全局参数扫描 + 断点续传
============================================
扫描参数：月幔密度 ρ_m × 参考月壳厚度 H₀
评分标准：Apollo 12/15/16 地震约束 MAE (m)

节省算力策略：先固定 H₀ 计算横向密度重力校正（只算 N_H 次），
然后循环 ρ_m（与 g_lateral 无关）。

断点续传：completed_runs.json 记录已完成反演，重启跳过。
"""

import numpy as np
import xarray as xr
import pickle
import json
import sys
import shutil
from pathlib import Path
import boule as bl
import harmonica as hm
import pyshtools as pysh
import verde as vd

sys.path.insert(0, str(Path(__file__).parent.parent))
from cal_input_signal import cal_bourguer_sphercial, load_mare_thickness_txt, apply_mare_correction
from mohoinv_development_7 import MohoLayer, MohoInversion
from crust_utils import compute_crust_thickness

# ══════════════════════════════════════════════════════════════════════════════
# 用户可修改配置
# ══════════════════════════════════════════════════════════════════════════════

TEST_MODE = True         # True: 4°×4° 快速验证, False: 1°×1° 全分辨率
POROSITY = 0.12           # 月壳孔隙度，可修改
OBS_HEIGHT = 30e3         # 观测高度 (m)
LMAX = 310                # 球谐截断阶数

MANTLE_RHO_VALS = np.arange(3000, 3401, 100)        # 月幔密度扫描范围 (kg/m³)
REFERENCE_DEPTH_VALS = np.arange(32e3, 38e3, 1e3)   # 参考月壳厚度扫描范围 (m)
# MANTLE_RHO_VALS = np.arange(3110, 3200, 10)        # 月幔密度扫描范围 (kg/m³)
# REFERENCE_DEPTH_VALS = 35.5e3   # 参考月壳厚度扫描范围 (m)

MAX_ITER = 20
GTOL = 0.05

# ══════════════════════════════════════════════════════════════════════════════
# Apollo 地震约束站点
# ══════════════════════════════════════════════════════════════════════════════

APOLLO_SITES = {
    "Apollo 15": {"lon_east":   3.634,   "lat":  26.132,  "thick_m": 29.4e3},
    "Apollo 16": {"lon_east":  15.498,   "lat":  -8.973,  "thick_m": 41.0e3},
    "Apollo 12": {"lon_east": -23.422,   "lat":  -3.012,  "thick_m": 32.0e3},
}

# ══════════════════════════════════════════════════════════════════════════════
# 路径
# ══════════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DENSITY_SH = str(DATA_DIR / "GRAILCrustalThicknessArchive" / "GRAILCrustalThicknessArchive" / "Data" / "grain_density_310.sh")
MARE_TXT = str(DATA_DIR / "Grid_mare_Du_Te40.txt")

RESULTS_DIR = Path(__file__).parent / "results"
PRECOMPUTED_DIR = RESULTS_DIR / "precomputed"
COMPLETED_FILE = RESULTS_DIR / "completed_runs.json"

R_moon = bl.Moon2015.mean_radius


# ══════════════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════════════

def _lon_to_360(lon_east):
    """将 ±180 经度转为 0~360"""
    return float((lon_east + 360) % 360)


def _build_global_grid(step_deg):
    """
    生成全局等间距中心点网格（强制奇数行/列）。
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
    """读取已完成反演列表"""
    if COMPLETED_FILE.exists():
        with open(COMPLETED_FILE, "r") as f:
            return set(json.load(f))
    return set()


def save_completed_runs(completed_set):
    """写入已完成反演列表"""
    with open(COMPLETED_FILE, "w") as f:
        json.dump(sorted(completed_set), f, indent=2)


def run_folder_name(rho_m, d_ref):
    """生成反演结果文件夹名"""
    return f"global_rho{int(rho_m)}_D{int(d_ref)}"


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

def run_preprocessing():
    """
    计算全局布格重力 → 插值目标网格 → 月海校正 → 保存 base_gravity.nc
    同时保存 topography.nc 和 density_crust.nc
    """
    print("=" * 60)
    print("Phase 1: 全局预处理 — 球谐布格 + 月海校正")
    print("=" * 60)

    step_deg = 4.0 if TEST_MODE else 1.0
    mode_label = f"{step_deg:.0f}°×{step_deg:.0f}°"
    print(f"模式: {'TEST' if TEST_MODE else 'FULL'} → {mode_label}")

    # 1a. 球谐法全局布格重力
    print("\n[1a] 计算球谐布格重力异常 ...")
    ba_xr, topo_xr, density_xr = cal_bourguer_sphercial(
        obs_height=OBS_HEIGHT,
        density_filename=DENSITY_SH,
        porosity=POROSITY,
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
    PRECOMPUTED_DIR.mkdir(parents=True, exist_ok=True)

    ba_no_mare.name = "base_gravity"
    ba_no_mare.attrs["units"] = "mGal"
    ba_no_mare.attrs["description"] = "Bouguer anomaly after mare correction"
    ba_no_mare.to_netcdf(RESULTS_DIR / "base_gravity.nc")

    topo_sub.name = "topography"
    topo_sub.attrs["units"] = "m"
    topo_sub.to_netcdf(RESULTS_DIR / "topography.nc")

    density_sub.name = "density_crust"
    density_sub.attrs["units"] = "kg m-3"
    density_sub.to_netcdf(RESULTS_DIR / "density_crust.nc")

    print("  基础数据已保存。")
    return ba_no_mare, topo_sub, density_sub


# ══════════════════════════════════════════════════════════════════════════════
# Phase 2: 按 H₀ 预计算输入重力信号
# ══════════════════════════════════════════════════════════════════════════════

def precompute_input_gravity(ba_no_mare, density_sub, d_ref):
    """
    对给定参考深度 H₀ = d_ref (m)：
      计算横向密度重力校正 g_lateral
      返回输入重力 = ba_no_mare - g_lateral
    同时保存到 precomputed/input_D{}.nc
    """
    nc_path = PRECOMPUTED_DIR / f"input_D{int(d_ref)}.nc"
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
    # density_anomaly_eff = density_anomaly * (1.0 - POROSITY)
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
            "porosity": POROSITY,
            "obs_height_m": OBS_HEIGHT,
        },
    )
    ds.to_netcdf(nc_path)
    print(f"  → 已保存 {nc_path.name}")
    return input_gravity


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3: 单个反演 + 评分 + 保存
# ══════════════════════════════════════════════════════════════════════════════

def run_one_inversion(input_gravity, density_sub, topo_sub, rho_m, d_ref):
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
    inv = MohoInversion(moho_layer, go, max_iter=MAX_ITER, mu=1e-10, quite=True)
    inv.inversion_gn(gtol=GTOL)

    # 地震评分
    seismic_lons_360 = [_lon_to_360(s["lon_east"]) for s in APOLLO_SITES.values()]
    seismic_lats = [s["lat"] for s in APOLLO_SITES.values()]
    seismic_thicks = [s["thick_m"] for s in APOLLO_SITES.values()]
    seismic_topos = get_apollo_topos(topo_sub)

    thickness_inv, diff, scores = inv.evaluate_seismic(
        seismic_lons_360, seismic_lats, seismic_thicks, seismic_topos)

    # 月壳厚度 (km)
    crust_thickness_km = compute_crust_thickness(
        topo_sub.values, reference, inv.inverted_surface)

    # 残差
    residual = inv.residual_2d()

    # 保存结果
    folder = RESULTS_DIR / run_folder_name(rho_m, d_ref)
    folder.mkdir(parents=True, exist_ok=True)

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
            "porosity": POROSITY,
            "mantle_rho": float(rho_m),
            "reference_depth_m": float(d_ref),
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
        "porosity": POROSITY,
        "mantle_rho_kgm3": float(rho_m),
        "reference_depth_m": float(d_ref),
        "obs_height_m": OBS_HEIGHT,
        "lmax": LMAX,
        "test_mode": TEST_MODE,
        "grid_step_deg": 4.0 if TEST_MODE else 1.0,
        "seismic_scores": scores,
        "seismic_thickness_inv_m": thickness_inv.tolist(),
        "seismic_diff_m": diff.tolist(),
        "rms_history_mgal": inv.rms_history,
        "final_rms_mgal": inv.rms_history[-1] if inv.rms_history else None,
        "residual_stats": inv.residual_stats(),
        "apollo_sites": [
            {"name": name, "lon_east": s["lon_east"], "lat": s["lat"],
             "seismic_thick_m": s["thick_m"]}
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
        },
    }
    with open(folder / "other_data.pkl", "wb") as f:
        pickle.dump(other_data, f)

    return scores


# ══════════════════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════════════════

def main():
    step_deg = 4.0 if TEST_MODE else 1.0
    mode_label = f"{step_deg:.0f}°×{step_deg:.0f}°"
    print("=" * 70)
    print(f"全月面 Moho 反演 — 参数扫描 + 断点续传")
    print(f"模式: {'TEST (4°)' if TEST_MODE else 'FULL (1°)'}  |  "
          f"孔隙度 φ={POROSITY}  |  网格 {mode_label}")
    print(f"ρ_m: {MANTLE_RHO_VALS[0]:.0f}~{MANTLE_RHO_VALS[-1]:.0f} step {MANTLE_RHO_VALS[1]-MANTLE_RHO_VALS[0]:.0f}  "
          f"({len(MANTLE_RHO_VALS)} values)")
    print(f"H₀:  {REFERENCE_DEPTH_VALS[0]/1e3:.0f}~{REFERENCE_DEPTH_VALS[-1]/1e3:.0f} km step "
          f"{(REFERENCE_DEPTH_VALS[1]-REFERENCE_DEPTH_VALS[0])/1e3:.0f}  "
          f"({len(REFERENCE_DEPTH_VALS)} values)")
    print(f"总反演数: {len(MANTLE_RHO_VALS) * len(REFERENCE_DEPTH_VALS)}")
    print("=" * 70)

    # ── Phase 0: 断点续传检查 ──
    completed = load_completed_runs()
    print(f"\nPhase 0: 断点续传 — 已完成 {len(completed)} 次反演")
    if completed:
        print(f"  已完成列表: {sorted(completed)}")

    # ── Phase 1: 预处理 ──
    base_nc = RESULTS_DIR / "base_gravity.nc"
    topo_nc = RESULTS_DIR / "topography.nc"
    dens_nc = RESULTS_DIR / "density_crust.nc"

    if base_nc.exists() and topo_nc.exists() and dens_nc.exists():
        print("\nPhase 1: 基础数据已存在，直接加载 ...")
        ba_no_mare = xr.load_dataset(base_nc)["base_gravity"]
        topo_sub = xr.load_dataset(topo_nc)["topography"]
        density_sub = xr.load_dataset(dens_nc)["density_crust"]
        print(f"  已加载 base_gravity, topography, density_crust")
    else:
        ba_no_mare, topo_sub, density_sub = run_preprocessing()

    # ── Phase 2 & 3: 按 H₀ 预计算输入重力 → 扫描 ρ_m ──
    total = len(REFERENCE_DEPTH_VALS) * len(MANTLE_RHO_VALS)
    done_count = 0
    skipped_count = 0

    for d_ref in REFERENCE_DEPTH_VALS:
        print(f"\n{'─' * 60}")
        print(f"H₀ = {d_ref/1e3:.0f} km")
        print(f"{'─' * 60}")

        # Phase 2: 预计算输入重力（按 H₀，只算一次）
        input_grav = precompute_input_gravity(ba_no_mare, density_sub, d_ref)

        # Phase 3: 扫描 ρ_m
        for rho_m in MANTLE_RHO_VALS:
            key = run_folder_name(rho_m, d_ref)
            folder = RESULTS_DIR / key

            if key in completed:
                print(f"  [{key}] 已完成，跳过")
                skipped_count += 1
                continue

            done_count += 1
            pending = total - len(completed)
            print(f"\n  [{done_count}] {key}  (剩余 {pending})")

            try:
                scores = run_one_inversion(input_grav, density_sub, topo_sub, rho_m, d_ref)

                # 写入成功后加入已完成列表
                completed.add(key)
                save_completed_runs(completed)

                mae_km = scores["mae"] / 1e3
                print(f"  ✓ MAE={mae_km:.3f} km  |  "
                      f"RMSE={scores['rmse']/1e3:.3f} km  |  "
                      f"Bias={scores['bias']/1e3:+.3f} km  |  "
                      f"已保存 → completed_runs.json")

            except Exception as e:
                print(f"  ✗ 反演失败: {e}")
                # 清理不完整的文件夹
                if folder.exists():
                    shutil.rmtree(folder)
                print(f"  已清理不完整文件夹，下次启动将重新反演")

    print("\n" + "=" * 70)
    print(f"全部完成！共执行 {done_count} 次新反演，跳过 {skipped_count} 次已完成")
    print(f"结果目录: {RESULTS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
