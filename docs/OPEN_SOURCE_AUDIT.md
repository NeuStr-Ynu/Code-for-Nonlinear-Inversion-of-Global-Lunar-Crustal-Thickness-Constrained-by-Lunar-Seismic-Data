# Open-source release audit

## Retained scientific scope

- Development-8 inversion core and preprocessing helpers.
- Development-8 global ensemble inversion.
- Final OAT v2 sensitivity workflow and plotting script.
- Final v4 HPD ensemble analysis; v3 remains only as a required helper module.
- Synthetic model-recovery validation and the manuscript validation figure.
- Final manuscript figure notebook and helpers.

Historical inversion versions, development 7, v2 ensemble analysis, local
inversion, parameter experiments, preprocessing notebooks, unit tests, and
unrelated result folders were removed from this release package.

## Required before publishing

1. Add authors, affiliations, citation/DOI, contact, and acknowledgements.
2. Confirm redistribution rights for the mare grid and external GRAIL data.
3. Add persistent data-download URLs and checksums.
4. Review absolute paths embedded in the unchanged final figure notebook.
5. Run the full workflow after staging the external data.

## Configuration note

The retained development-8 global driver currently previews 468 models
(4 porosities × 9 mantle densities × 13 reference depths), while the archived
v4 result contains 260 candidates (4 × 5 × 13). This indicates that the
mantle-density grid in the working script changed after, or differs from, the
configuration used for the published v4 archive. Confirm the intended five
mantle-density values before claiming exact end-to-end reproduction; the code
has been left unchanged.

The supplied `environment.yml` records the Conda environment used for the
inversion work on the Windows computer. Conda may resolve different low-level
builds when the same environment is created on macOS or Linux.
