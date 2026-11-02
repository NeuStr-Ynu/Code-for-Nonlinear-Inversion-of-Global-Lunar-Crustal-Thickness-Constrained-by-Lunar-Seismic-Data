# v4 global HPD model subset

This directory contains the 30 models selected by the final v4 global 68.27%
highest-posterior-density analysis. Their cumulative posterior probability is
0.697930454845227 (69.79%). All 30 models are marked physically valid in
`../uncertainty_v4/model_scores.csv`.

Each model directory contains the original, byte-identical run products:

- `result.nc`: crustal thickness and topography;
- `residual.nc`: gravity residual;
- `other_data.pkl`: auxiliary inversion metadata;
- `manifest.json`: run configuration and validation status.

The MAP model is `global_rho3300_D35000_p0p10`. The complete 260-model grid is
not intended for the GitHub repository; it should be archived separately in a
research-data repository. Model selection and posterior weights are recorded
in `../uncertainty_v4/model_scores.csv`. SHA-256 checksums for all 120 copied
run products are recorded in `SHA256SUMS`.
