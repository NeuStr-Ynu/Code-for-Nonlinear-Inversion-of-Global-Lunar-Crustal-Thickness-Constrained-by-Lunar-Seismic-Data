# Nonlinear Inversion of Global Lunar Crustal Thickness

[中文说明](README_zh-CN.md)

This repository contains the code and selected inversion products associated
with the study **“Nonlinear Inversion of Global Lunar Crustal Thickness
Constrained by Lunar Seismic Data.”**

The workflow computes the global Bouguer gravity signal in the spherical
harmonic domain, removes the gravitational effects of mare basalt and lateral
crustal-density variations through tesseroid forward modelling, and recovers
the lunar Moho using nonlinear Gauss–Newton inversion with Tikhonov
regularization. Apollo 12, 15, and 16 seismic crustal-thickness estimates are
used to evaluate the ensemble and construct a global highest-posterior-density
(HPD) model set.

The public release uses `mohoinv_development_8.py` as the final inversion core
and includes the final OAT sensitivity workflow, v4 ensemble analysis,
synthetic recovery test, manuscript plotting code, and the 30 selected HPD
models.

## Directory structure

```text
.
├── environment.yml                     # Conda environment used on Windows
├── requirements.txt                    # Package-version reference
├── LICENSE                             # MIT License
│
├── inversion/
│   ├── mohoinv_development_8.py         # Final nonlinear inversion engine
│   ├── cal_input_signal.py              # Bouguer and density corrections
│   ├── crust_utils.py                   # Crustal-thickness utilities
│   ├── Grid_mare_Du_Te40.txt            # Mare basalt thickness grid
│   ├── global/
│   │   └── global_inversion_main_pDrho.py
│   ├── global_sensitivity_oat.py        # Final global OAT workflow
│   ├── plot_oat_results.py              # OAT figures and summaries
│   └── validate_moho_inversion_synthetic.py
│
├── paper_analysis/
│   ├── uncertainty/
│   │   ├── ensemble_uncertainty_v4.py   # Final global HPD analysis
│   │   └── ensemble_uncertainty_v3.py   # Shared helpers imported by v4
│   └── figures/
│       ├── plot_all_figures_v2.ipynb    # Final manuscript figures
│       ├── ensemble_parameter_heatmaps.py
│       ├── plot_basins.py
│       └── lonlat_labels.py
│
├── results/
│   ├── hpd_models/                      # Complete products for 30 HPD models
│   ├── uncertainty_v4/                  # HPD envelope and model scores
│   ├── oat/                             # Compact OAT tables
│   ├── synthetic_validation/            # Validation metrics and figure
│   └── paper_tables/                    # Derived manuscript tables
│
└── docs/                                # Data and provenance documentation
```

The complete local 260-model directory may be present as
`results/ensemble_results/`, but it is intentionally excluded from Git by
`.gitignore`. The repository contains the full run products for the 30 selected
HPD models instead.

## Main components

### Inversion core

`inversion/mohoinv_development_8.py` defines the two principal classes:

- `MohoLayer` represents the Moho as a spherical tesseroid layer and evaluates
  its gravity field with Harmonica.
- `MohoInversion` performs Gauss–Newton inversion using a Bott-type diagonal
  Jacobian approximation, first-order Tikhonov regularization, Armijo line
  search, physical clipping, and Apollo seismic evaluation.

### Gravity preprocessing

`inversion/cal_input_signal.py` provides the preprocessing pipeline:

- spherical-harmonic Bouguer gravity calculation;
- interpolation onto the inversion grid;
- mare-basalt gravity correction using tesseroids;
- lateral crustal-density correction;
- construction of the final inversion input signal.

`inversion/crust_utils.py` converts the recovered Moho relief to crustal
thickness.

### Global inversion

`inversion/global/global_inversion_main_pDrho.py` performs the full-Moon
parameter scan over crustal porosity, mantle density, and reference crustal
thickness. It supports reusable preprocessing caches, configuration hashes,
checkpoint/resume, Apollo seismic scoring, a 4° test grid, and a 1° production
grid.

### OAT sensitivity analysis

`inversion/global_sensitivity_oat.py` is the final
`global-oat-v2-density-anomaly-scale` workflow. Starting from the MAP baseline
(`D = 35 km`, `rho_m = 3300 kg m⁻³`, porosity `= 0.10`), it varies one factor
at a time, including regularization strength, mare thickness, mare density,
and lateral crustal-density anomaly amplitude. Runs are written atomically and
can be resumed safely.

### Ensemble uncertainty

`paper_analysis/uncertainty/ensemble_uncertainty_v4.py` assigns posterior
weights using the Apollo seismic constraints and selects complete valid models
until the target global HPD probability is reached. It generates the MAP model
and pointwise HPD envelope without rerunning the inversion.

`ensemble_uncertainty_v3.py` is retained only because v4 imports shared station
constants, run-name parsing, and periodic interpolation from it. The final
analysis entry point is v4.

### Synthetic validation and plotting

`inversion/validate_moho_inversion_synthetic.py` forward models a known Moho,
adds controlled noise, performs an inversion from a flat starting surface, and
reports gravity-fit and model-recovery statistics.

`paper_analysis/figures/plot_all_figures_v2.ipynb` generates the manuscript
figures. It is preserved as used in the research workspace and contains
machine-specific input paths that must be adapted when reproducing the complete
figure suite on another computer.

## Dependencies

The tested Conda environment is recorded in `environment.yml`.

| Package | Tested version | Purpose |
|---|---:|---|
| Python | 3.11 | Core language |
| NumPy | 2.4.4 | Numerical arrays |
| SciPy | 1.17.1 | Sparse linear algebra and numerical tools |
| Xarray | 2026.2.0 | Labelled grids and NetCDF I/O |
| Pandas | 3.0.2 | Tables and analysis summaries |
| Pyshtools | 4.14.1 | Lunar spherical-harmonic models |
| Harmonica | 0.7.0 | Tesseroid gravity forward modelling |
| Boule | 0.6.0 | Lunar reference body (`Moon2015`) |
| Verde | 1.9.0 | Grid interpolation |
| Matplotlib | 3.10.8 | Scientific figures |
| Cartopy | 0.25.0 | Lunar map projections |
| NetCDF4 | 1.7.4 | NetCDF backend |

## Installation

The environment file records the Conda environment used on the Windows
computer where the production inversions were performed. On Windows, open
**Anaconda Prompt** or **Miniforge Prompt** in the repository directory:

```powershell
conda env create -f environment.yml
conda activate lunar-moho
```

Conda is recommended because it resolves the geospatial and spherical-harmonic
dependencies. The same file can be used on macOS or Linux, although Conda may
select different platform-specific builds.

## External data

The inversion requires the GRAIL crustal-density archive. Place it at:

```text
inversion/GRAILCrustalThicknessArchive/GRAILCrustalThicknessArchive/Data/
```

The expected directory includes `grain_density_310.sh`. The mare-thickness
grid is already included at `inversion/Grid_mare_Du_Te40.txt`.

Third-party GRAIL products and the complete 260-model ensemble are not
distributed through Git. See `docs/DATA.md` for the expected layout and data
release notes.

## Quick start

### 1. Inspect the global parameter schedule

```powershell
python inversion/global/global_inversion_main_pDrho.py --dry-run
```

### 2. Run one new inversion on the 4° test grid

```powershell
python inversion/global/global_inversion_main_pDrho.py --test-mode --max-new-runs 1
```

### 3. Inspect or preview the OAT schedule

```powershell
python inversion/global_sensitivity_oat.py --list-runs
python inversion/global_sensitivity_oat.py --dry-run --test-mode
```

Use `--full-resolution` to request the 1° production grid.

### 4. Rebuild the final v4 HPD analysis

```powershell
python paper_analysis/uncertainty/ensemble_uncertainty_v4.py `
  --input-dir results/ensemble_results `
  --output-dir results/uncertainty_v4
```

### 5. Run the synthetic recovery experiment

```powershell
cd inversion
python validate_moho_inversion_synthetic.py
cd ..
```

### 6. Generate manuscript figures

```powershell
jupyter notebook paper_analysis/figures/plot_all_figures_v2.ipynb
```

## Included v4 results

The archived v4 ensemble contains:

- 260 candidate models;
- 111 physically valid models;
- 30 models in the global 68.27% HPD set;
- 69.79% cumulative probability in the selected discrete HPD set;
- MAP model: `global_rho3300_D35000_p0p10`.

Complete run products for the 30 selected models are provided under
`results/hpd_models/` (about 46 MB). Each directory contains `result.nc`,
`residual.nc`, `other_data.pkl`, and `manifest.json`. Their SHA-256 checksums
are listed in `results/hpd_models/SHA256SUMS`.

Scores for all 260 candidates are available in
`results/uncertainty_v4/model_scores.csv`.

## Synthetic validation

The archived validation reduced gravity RMS from 95.0863 to 0.1872 mGal. The
recovered model has an RMSE of 0.1282 km and a correlation coefficient of
0.99982.

![Synthetic inversion validation](results/synthetic_validation/diagnostics.png)

## Reproducibility note

The archived v4 results use five mantle-density values (`3100`, `3200`,
`3300`, `3400`, and `3500 kg m⁻³`), 13 reference depths, and four porosities,
giving 260 models. The retained working global driver currently defines nine
mantle-density values and therefore previews 468 models. Confirm the intended
density grid before claiming an exact end-to-end reproduction of the archived
v4 ensemble; the scientific source file has been preserved unchanged.

Copied scientific files are byte-identical to their originals. Source-relative
paths, sizes, and SHA-256 hashes are recorded in `docs/SOURCE_MANIFEST.tsv`.

## Acknowledgements

We thank the developers of Pyshtools, Harmonica, Boule, Verde, Cartopy,
Matplotlib, NumPy, SciPy, Xarray, and Pandas for the open-source software used
in this work. We also acknowledge the GRAIL, LRO, and Apollo mission teams and
the researchers who made the lunar gravity, topography, density, mare-basalt,
and seismic constraints available.

We acknowledge the use of AI assistants for code organization, debugging,
documentation, and language support. All scientific decisions, verification
of the results, and responsibility for the final content remain with the
authors.

## Selected references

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

## Citation

If you use this repository, please cite the associated lunar crustal-thickness
paper.

not published yet:p

## License

This project is licensed under the [MIT License](LICENSE). The licence applies
to the original software in this repository. Third-party data and external
products remain subject to their respective terms.
