# Data requirements

## Included

- `inversion/Grid_mare_Du_Te40.txt`: mare-thickness grid at the location
  expected by the unchanged inversion drivers.
- Compact OAT summaries, v4 HPD result, manuscript tables, and synthetic
  validation artifacts under `results/`.
- `results/hpd_models/`: complete original products for the 30 models selected
  by the final v4 global HPD analysis (about 46 MB total).

## Not included

- The external `GRAILCrustalThicknessArchive/` (about 223 MB). The inversion
  scripts expect it under `inversion/GRAILCrustalThicknessArchive/`; its source
  and redistribution licence must be documented before release.
- The full 260-model v4 ensemble directory, its precomputed inputs, OAT caches,
  intermediate grids, duplicate archives, and generated figure sets. A local
  copy may exist under `results/ensemble_results/`, but that path is excluded
  from Git by `.gitignore`.
- Manuscript DOCX files, papers, and third-party PDFs.

Archive large reproducibility data separately and add persistent URLs and
checksums here before publishing the GitHub repository.
