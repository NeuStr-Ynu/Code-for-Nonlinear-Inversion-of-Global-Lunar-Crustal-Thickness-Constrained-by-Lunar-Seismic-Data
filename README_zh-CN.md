# 全球月球地壳厚度非线性反演

[English README](README.md)

本仓库包含论文 **“Nonlinear Inversion of Global Lunar Crustal Thickness
Constrained by Lunar Seismic Data”** 所使用的代码和部分反演结果。

整体流程首先在球谐域计算全球布格重力信号，再利用 tesseroid 正演扣除月海玄武岩和
地壳横向密度变化的重力效应，最后采用带 Tikhonov 正则化的 Gauss–Newton 非线性
反演恢复月球 Moho。Apollo 12、15 和 16 地震学地壳厚度用于评价模型集合，并构建
全球最高后验密度（HPD）模型集合。

发布版本以 `mohoinv_development_8.py` 为最终反演核心，保留最终 OAT 敏感性分析、
v4 集合不确定性分析、合成模型恢复测试、论文成图代码和 30 个入选 HPD 模型。

## 目录结构

```text
.
├── environment.yml                     # Windows 反演电脑使用的 Conda 环境
├── requirements.txt                    # 依赖版本参考
├── LICENSE                             # MIT License
│
├── inversion/
│   ├── mohoinv_development_8.py         # 最终非线性反演核心
│   ├── cal_input_signal.py              # 布格重力与密度校正
│   ├── crust_utils.py                   # 月壳厚度计算工具
│   ├── Grid_mare_Du_Te40.txt            # 月海玄武岩厚度网格
│   ├── global/
│   │   └── global_inversion_main_pDrho.py
│   ├── global_sensitivity_oat.py        # 最终全球 OAT 工作流
│   ├── plot_oat_results.py              # OAT 图件和摘要
│   └── validate_moho_inversion_synthetic.py
│
├── paper_analysis/
│   ├── uncertainty/
│   │   ├── ensemble_uncertainty_v4.py   # 最终全球 HPD 分析
│   │   └── ensemble_uncertainty_v3.py   # v4 导入的公共函数
│   └── figures/
│       ├── plot_all_figures_v2.ipynb    # 最终论文成图
│       ├── ensemble_parameter_heatmaps.py
│       ├── plot_basins.py
│       └── lonlat_labels.py
│
├── results/
│   ├── hpd_models/                      # 30 个 HPD 模型完整结果
│   ├── uncertainty_v4/                  # HPD 包络与模型评分
│   ├── oat/                             # OAT 摘要表
│   ├── synthetic_validation/            # 合成验证指标与图件
│   └── paper_tables/                    # 论文统计表
│
└── docs/                                # 数据和来源说明
```

本地可以保留完整的 `results/ensemble_results/`，但该目录由 `.gitignore` 排除，
不会上传到 GitHub。发布仓库改为包含 30 个入选 HPD 模型的完整运行结果。

## 核心文件说明

### 反演核心

`inversion/mohoinv_development_8.py` 定义两个主要类：

- `MohoLayer`：用球面 tesseroid 层表示 Moho，并利用 Harmonica 计算重力场；
- `MohoInversion`：采用 Bott 型对角 Jacobian 近似、一级 Tikhonov 正则化和
  Armijo 线搜索进行 Gauss–Newton 反演，同时包含物理边界处理和 Apollo 地震约束评价。

### 重力信号预处理

`inversion/cal_input_signal.py` 包含：

- 球谐域布格重力计算；
- 向反演网格插值；
- 基于 tesseroid 的月海玄武岩重力校正；
- 地壳横向密度变化校正；
- 最终反演输入信号的构建。

`inversion/crust_utils.py` 用于将反演得到的 Moho 起伏转换为月壳厚度。

### 全球反演

`inversion/global/global_inversion_main_pDrho.py` 扫描地壳孔隙度、月幔密度和参考
月壳厚度。程序支持预处理缓存、配置哈希、断点续算、Apollo 地震约束评分、4° 测试
网格和 1° 正式网格。

### OAT 敏感性分析

`inversion/global_sensitivity_oat.py` 是最终
`global-oat-v2-density-anomaly-scale` 工作流。它以 MAP 模型
（`D = 35 km`、`rho_m = 3300 kg m⁻³`、孔隙度 `= 0.10`）为基准，每次只改变
一个因素，包括正则化强度、月海厚度、月海密度和地壳横向密度异常幅度。

### 集合不确定性分析

`paper_analysis/uncertainty/ensemble_uncertainty_v4.py` 使用 Apollo 地震约束计算
模型后验权重，并按权重排序选取完整有效模型，直至达到目标 HPD 概率。它直接读取
已有反演结果，不会重新运行反演。

`ensemble_uncertainty_v3.py` 仅因 v4 会导入其中的站点常数、运行名解析和周期插值
函数而保留；最终分析入口仍为 v4。

### 合成验证与论文成图

`inversion/validate_moho_inversion_synthetic.py` 对已知 Moho 模型进行正演、加入可控
噪声、从平坦初始面反演，并输出重力拟合与模型恢复指标。

`paper_analysis/figures/plot_all_figures_v2.ipynb` 用于生成论文图件。该 notebook
按研究时实际使用的版本原样保留，其中含有本机输入路径；在其他电脑完整重绘时需要
根据数据位置进行调整。

## 依赖环境

测试环境记录在 `environment.yml` 中。

| 软件包 | 测试版本 | 用途 |
|---|---:|---|
| Python | 3.11 | 核心语言 |
| NumPy | 2.4.4 | 数值数组 |
| SciPy | 1.17.1 | 稀疏线性代数和数值工具 |
| Xarray | 2026.2.0 | 网格数据与 NetCDF 读写 |
| Pandas | 3.0.2 | 表格与分析摘要 |
| Pyshtools | 4.14.1 | 月球球谐模型 |
| Harmonica | 0.7.0 | Tesseroid 重力正演 |
| Boule | 0.6.0 | 月球参考体 `Moon2015` |
| Verde | 1.9.0 | 网格插值 |
| Matplotlib | 3.10.8 | 科学绘图 |
| Cartopy | 0.25.0 | 月球地图投影 |
| NetCDF4 | 1.7.4 | NetCDF 后端 |

## 安装

`environment.yml` 记录的是执行正式反演的 Windows 电脑所使用的 Conda 环境。
在仓库目录打开 **Anaconda Prompt** 或 **Miniforge Prompt**：

```powershell
conda env create -f environment.yml
conda activate lunar-moho
```

由于项目依赖地学、地图投影和球谐计算软件包，推荐使用 Conda。该环境文件也可以在
macOS 或 Linux 上使用，但 Conda 可能解析出不同的平台构建。

## 外部数据

完整反演需要 GRAIL 月壳密度数据，请放在：

```text
inversion/GRAILCrustalThicknessArchive/GRAILCrustalThicknessArchive/Data/
```

目录中应包含 `grain_density_310.sh`。月海厚度网格已经放在
`inversion/Grid_mare_Du_Te40.txt`。

第三方 GRAIL 产品和完整 260 模型集合不通过 Git 分发，数据结构和发布说明见
`docs/DATA.md`。

## 快速开始

### 1. 查看全球参数组合，不启动反演

```powershell
python inversion/global/global_inversion_main_pDrho.py --dry-run
```

### 2. 在 4° 测试网格上运行一个新模型

```powershell
python inversion/global/global_inversion_main_pDrho.py --test-mode --max-new-runs 1
```

### 3. 查看或预演 OAT 运行方案

```powershell
python inversion/global_sensitivity_oat.py --list-runs
python inversion/global_sensitivity_oat.py --dry-run --test-mode
```

使用 `--full-resolution` 可切换到 1° 正式网格。

### 4. 从完整反演结果重建 v4 HPD 集合

```powershell
python paper_analysis/uncertainty/ensemble_uncertainty_v4.py `
  --input-dir results/ensemble_results `
  --output-dir results/uncertainty_v4
```

### 5. 运行合成模型恢复验证

```powershell
cd inversion
python validate_moho_inversion_synthetic.py
cd ..
```

### 6. 生成论文图件

```powershell
jupyter notebook paper_analysis/figures/plot_all_figures_v2.ipynb
```

## 仓库包含的 v4 结果

归档 v4 集合包含：

- 260 个候选模型；
- 111 个物理有效模型；
- 30 个全球 68.27% HPD 模型；
- 离散 HPD 集合累计概率为 69.79%；
- MAP 模型为 `global_rho3300_D35000_p0p10`。

30 个入选模型的完整运行结果位于 `results/hpd_models/`，总计约 46 MB。每个目录包含
`result.nc`、`residual.nc`、`other_data.pkl` 和 `manifest.json`，所有文件的 SHA-256
校验值记录在 `results/hpd_models/SHA256SUMS`。

全部 260 个候选模型的评分位于 `results/uncertainty_v4/model_scores.csv`。

## 合成模型验证

归档验证中，重力 RMS 从 95.0863 mGal 降至 0.1872 mGal，恢复模型 RMSE 为
0.1282 km，相关系数为 0.99982。

![合成模型反演验证](results/synthetic_validation/diagnostics.png)

## 可复现性说明

归档 v4 使用 5 档月幔密度（`3100`、`3200`、`3300`、`3400` 和
`3500 kg m⁻³`）、13 档参考深度和 4 档孔隙度，共 260 个模型。目前保留的 global
driver 定义了 9 档月幔密度，因此 dry-run 会显示 468 个模型。若要声明端到端精确
复现归档 v4，需要先确认并恢复当时使用的密度网格；这里按要求保留科学代码原貌。

复制的科学文件均与原文件字节级一致。来源相对路径、文件大小和 SHA-256 校验值见
`docs/SOURCE_MANIFEST.tsv`。

## 致谢

感谢 Pyshtools、Harmonica、Boule、Verde、Cartopy、Matplotlib、NumPy、SciPy、
Xarray 和 Pandas 的开发者提供开源科学计算工具。感谢 GRAIL、LRO 和 Apollo 任务
团队，以及公开月球重力、地形、密度、月海玄武岩和地震学约束的研究人员。

感谢 AI 助手在代码整理、调试、文档撰写和语言表达方面提供帮助。所有科学判断、
结果核查以及最终内容的责任均由作者承担。

## 主要参考文献

- Uieda, L., & Barbosa, V. C. F. (2017). Fast nonlinear gravity inversion in
  spherical coordinates with application to the South American Moho.
  *Geophysical Journal International*, 208(1), 162–176.
- Uieda, L., Oliveira Jr, V. C., & Barbosa, V. C. F. (2013). Modeling the Earth
  with Fatiando a Terra. *Proceedings of the 12th Python in Science Conference*,
  91–98.
- Wieczorek, M. A., & Meschede, M. (2018). SHTools: Tools for working with
  spherical harmonics. *Geochemistry, Geophysics, Geosystems*, 19(8),
  2574–2592.
- Wieczorek, M. A., & Phillips, R. J. (1998). Potential anomalies on a sphere:
  Applications to the thickness of the lunar crust. *Journal of Geophysical
  Research: Planets*, 103(E1), 1715–1724.

## 引用

使用本仓库时，请引用对应的月球地壳厚度论文。

还没发:p

## 许可证

本项目采用 [MIT License](LICENSE)。该许可证适用于本仓库中的原创软件代码；
第三方数据和外部产品仍遵循各自的授权条款。
