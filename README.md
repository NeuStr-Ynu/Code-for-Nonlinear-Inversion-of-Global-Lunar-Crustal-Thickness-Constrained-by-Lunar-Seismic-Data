# Lunar Moho Inversion

This repository contains the complete code for our paper on inverting the lunar Moho (crust–mantle boundary) -- Nonlinear Inversion of Global Lunar Crustal Thickness Constrained by Lunar Seismic Data. The workflow computes Bouguer gravity anomalies in the spherical harmonic domain, models the gravitational effect of mare basalt and lateral crustal density variations using tesseroid forward modeling, and performs Gauss–Newton inversion with Tikhonov regularization to recover crustal thickness.

## Directory Structure

```
.
├── mohoinv_development_7.py          # Core inversion engine (MohoLayer, MohoInversion)
├── cal_input_signal.py               # Global Bouguer gravity signal computation
├── crust_utils.py                    # Crustal thickness computation & NetCDF saving
│
├── data/
│   ├── apollo_input_gravity_mare_corrected.nc   # Precomputed Apollo-region input
│   ├── Grid_mare_Du_Te40.txt                    # Mare basalt thickness model (text grid)
│   └── GRAILCrustalThicknessArchive/
│       └── GRAILCrustalThicknessArchive/
│           ├── GRAILCrustalThicknessArchive.html
│           └── Data/
│               ├── grain_density_310.dat / .sh  # Grain density spherical harmonic coefficients
│               └── Model1_thick.dat / .sh       # Crustal thickness model coefficients
│
├── golbal_main/
│   ├── global_inversion_main.py       # Full-Moon inversion: parameter scan over ρ_m × H₀
│   └── results/                       # Output grids, residuals, and checkpoints
│
├── local_main/
│   ├── local_inversion_main.py        # Apollo-region inversion: μ opt + 3-parameter scan
│   ├── local_preprocess.py            # Apollo-region data preparation pipeline
│   └── results/                       # Output grids, residuals, and checkpoints
│
├── plot/
│   ├── plot_all_figures.ipynb         # Jupyter notebook for generating all paper figures
│   ├── plot_basins.py                 # Impact basin circle overlay on lunar maps
│   └── lonlat_labels.py              # Latitude/longitude label utilities for orthographic maps
│
└── figure_output/
    ├── pdf/                           # PDF versions of figures
    └── png/                           # PNG versions of figures
```

## File Descriptions

### Core Modules

- **`mohoinv_development_7.py`** — Defines the two main classes driving the inversion:
  - `MohoLayer`: represents a spherical tesseroid layer for the Moho. Provides forward gravity computation via `harmonica.tesseroid_layer`, arbitrary-point evaluation, and xarray export.
  - `MohoInversion`: Gauss–Newton inversion with Tikhonov regularization. Uses a Bott (1960) diagonal Jacobian approximation, first-order finite-difference regularization, and Armijo line search. Includes seismic constraint evaluation against Apollo 12/15/16 measurements (Kim et al., 2025).

- **`cal_input_signal.py`** — Computes the global Bouguer gravity input signal:
  - `cal_bourguer_sphercial()` — spherical harmonic Bouguer anomaly from GRGM1200B gravity, LDEM topography, and grain density (degree 310).
  - `apply_mare_correction()` — removes the gravitational effect of mare basalt via tesseroid forward modeling.
  - `apply_lateral_density_correction()` — corrects for lateral crustal density variations.
  - `build_input_signal()` — chains all steps into a single pipeline.

- **`crust_utils.py`** — Utility functions:
  - `compute_crust_thickness()` — converts inverted Moho surface to crustal thickness (km).
  - `save_run_to_netcdf()` — saves all inversion products (Bouguer, residual, crustal thickness, RMS history) into a NetCDF file.

### Global Inversion (`golbal_main/`)

- **`global_inversion_main.py`** — Performs a full-Moon two-parameter scan (mantle density ρ_m × reference crustal thickness H₀). Workflow includes spherical harmonic preprocessing, per-H₀ lateral density correction precomputation, Gauss–Newton inversion, and scoring against Apollo seismic constraints. Supports checkpoint/resume via `completed_runs.json`.

### Local Inversion (`local_main/`)

- **`local_inversion_main.py`** — Apollo-region three-parameter scan (porosity φ × ρ_m × H₀). Includes Tikhonov μ optimization via train/test cross-validation, precomputation of lateral density corrections, and seismic scoring. Supports checkpoint/resume.

- **`local_preprocess.py`** — Standalone data preparation pipeline for the Apollo region: computes Bouguer gravity, applies mare correction, and saves a clean NetCDF dataset. Replaces the original Jupyter notebook pipeline.

### Plotting (`plot/`)

- **`plot_all_figures.ipynb`** — Jupyter notebook that assembles all figures used in the paper.
- **`plot_basins.py`** — Draws impact basin circles on lunar Cartopy maps with automatic label positioning and 180° meridian handling.
- **`lonlat_labels.py`** — Formats and places latitude/longitude labels on lunar orthographic projections. Includes Apollo site markers with leader lines.

## Dependencies

All dependencies are open-source and freely available online:

| Library | Version (tested) | Purpose |
|---------|------------------|---------|
| [Python](https://www.python.org/) | 3.10+ | Core language |
| [NumPy](https://numpy.org/) | — | Numerical arrays and computation |
| [SciPy](https://scipy.org/) | — | Sparse matrices, constants |
| [Xarray](https://docs.xarray.dev/en/stable/) | — | Labeled multi-dimensional arrays and NetCDF I/O |
| [Pandas](https://pandas.pydata.org/) | — | Tabular data handling |
| [Pyshtools](https://shtools.github.io/SHTOOLS/) | — | Spherical harmonic Bouguer gravity computation |
| [Fatiando a Terra](https://www.fatiando.org/) | — | |
| ├ `harmonica` | — | Tesseroid forward gravity modeling |
| ├ `boule` | — | Planetary body reference ellipsoids (Moon2015) |
| └ `verde` | — | Grid interpolation utilities |
| [Matplotlib](https://matplotlib.org/) | — | Visualization |
| [Cartopy](https://scitools.org.uk/cartopy/docs/latest/) | — | Geospatial map projections |

Data sources are also publicly available:
- **GRGM1200B**: Lunar gravity field model (spherical harmonic degree 1200)
- **LDEM**: Lunar Digital Elevation Model
- **GRAIL Crustal Thickness Archive**: Grain density and crustal thickness spherical harmonic coefficients (degree 310)
- **Du et al. (2020)**: Mare basalt thickness model

## Test Mode

Both main scripts include a `TEST_MODE` flag at the top of the file for quick validation before running full-resolution inversions:

### Global Inversion (`golbal_main/global_inversion_main.py`, line 34)

```python
TEST_MODE = True         # True: 4°×4° fast validation; False: 1°×1° full resolution
```

When `True`, the inversion runs on a 4° × 4° grid (~45 × 22 points) for rapid testing. Set to `False` for full 1° × 1° resolution (~181 × 90 points).

### Local Inversion (`local_main/local_inversion_main.py`, lines 37–39)

```python
TEST_MODE = True          # True: downsampled grid for fast validation; False: full resolution
TEST_GRID_DEG = 1.0       # Grid step when TEST_MODE is True
FULL_GRID_DEG = 0.25      # Grid step when TEST_MODE is False
```

When `True`, the inversion runs on a 1° grid. Set to `False` for the full 0.25° resolution.

## Quick Start

1. Install dependencies:
   ```bash
   pip install numpy scipy xarray pandas pyshtools harmonica boule verde matplotlib cartopy
   ```

2. Run the global inversion in test mode:
   ```bash
   cd golbal_main
   python global_inversion_main.py
   ```

3. Run the local (Apollo-region) inversion in test mode:
   ```bash
   cd local_main
   python local_inversion_main.py
   ```

4. Generate figures:
   ```bash
   jupyter notebook plot/plot_all_figures.ipynb
   ```

## Acknowledgments

We sincerely thank:

- The developers of **Pyshtools**, **Fatiando a Terra**, **Cartopy**, **Matplotlib**, **NumPy**, **Xarray**, and **Pandas** for providing the open-source libraries that made this research possible.
- The **GRAIL**, **LRO**, and **Apollo** mission teams for the publicly available datasets used in this study.
- **DeepSeek** and the **Anthropic Claude** team for their powerful AI tools that made writing this code significantly easier and more enjoyable.
- All researchers in the field of planetary science for their splendid work.

## References

- Broquet, A., & Andrews-Hanna, J. C. (2024). The Moon before mare. *Icarus*, *408*, 115846.
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature*, *585*(7825), 357–362.
- Hoyer, S., & Hamman, J. (2017). xarray: N-D labeled arrays and datasets in Python. *Journal of Open Research Software*, *5*(1), 10.
- McKinney, W. (2010). Data structures for statistical computing in Python. In *Proceedings of the 9th Python in Science Conference* (pp. 51–56).
- Uieda, L., & Barbosa, V. C. F. (2017). Fast nonlinear gravity inversion in spherical coordinates with application to the South American Moho. *Geophysical Journal International*, *208*(1), 162–176.
- Uieda, L., Oliveira Jr, V. C., & Barbosa, V. C. F. (2013). Modeling the Earth with Fatiando a Terra. In *Proceedings of the 12th Python in Science Conference* (pp. 91–98).
- Wieczorek, M. A., & Meschede, M. (2018). SHTools: Tools for working with spherical harmonics. *Geochemistry, Geophysics, Geosystems*, *19*(8), 2574–2592.
- Wieczorek, M. A., & Phillips, R. J. (1998). Potential anomalies on a sphere: Applications to the thickness of the lunar crust. *Journal of Geophysical Research: Planets*, *103*(E1), 1715–1724.
