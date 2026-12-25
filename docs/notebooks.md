# Notebook guide

Select the checkout's `.venv` kernel after [installation](../README.md#install).
Install the needed [inputs](data.md); paper rendering uses `scripts/style.py`
and an external LaTeX installation. Reusable functions live in `scripts/`.
All notebooks import the editable `cloud_capture` package. Repeat the editable
installation when upgrading an older checkout, then restart the kernel.

On macOS with BasicTeX, install `type1cm`, `cm-super` and `dvipng` in the
active TeX distribution. Restart the kernel after changing TeX installations.
The shared plotting style uses Computer Modern Roman for both plain text
and roman math. Write titles and labels in ordinary text, with only the
mathematical expressions inside `$...$`. The examples use Matplotlib's
bundled Computer Modern fonts when `USE_TEX=False`.

For a small calculation, try the [laptop examples](../examples/README.md).
The first computes a 128-point encounter kernel with the [production
numerical settings](model.md#encounter-kernel-integration). The second uses
installed tables for a 10×10 rate scan and posterior-limit plots.

| Notebook | Purpose | Main inputs |
|---|---|---|
| [rate_analysis](../notebooks/rate_analysis.ipynb) | Detection/exclusion paper plots, intrinsic rates, robustness and third-body diagnostics | Packed summaries, event/population posteriors, rate tables for local calculations |
| [GN_model](../notebooks/GN_model.ipynb) | GW-only GN model, population comparisons, Rasskazov Figure 5 and matched full-velocity reproduction | Population/reference inputs and rate inputs where used |
| [cloud_evolution](../notebooks/cloud_evolution.ipynb) | Two-level evolution and the manuscript grid | 15 Gyr table and checksum |
| [plot_transfer_results](../notebooks/plot_transfer_results.ipynb) | Encounter diagnostics and four manuscript transfer panels | Complete Coulomb v2 library |
| [probabilities](../notebooks/probabilities.ipynb) | 45-event posterior audit, joint cuts and count/Gamma-mixture limits | Compact event posteriors |

## Rerun with rebuilt tables

Install the [production data](data.md#production-data). Open the notebook
with the project kernel and run the cells in order. All paths are relative
to the installed checkout. Edit them in the notebook if your files are elsewhere.

| Notebook | Where to select inputs |
|---|---|
| `rate_analysis.ipynb` | Set `QC_MODEL`, `QC_DIR`, `RESPONSE_DIR` and `SUMMARY_DIR` in the first code cell. |
| `cloud_evolution.ipynb` | Set `TABLE_DIR` and `TABLE_MODEL` under **Plot a downloaded cloud table**. |
| `plot_transfer_results.ipynb` | Set `results_dir` in the first code cell. |
| `02_rates_and_exclusions.ipynb` | Set `QC_MODEL`, `QC_DIR` and `RESPONSE_DIR` in the first code cell. The example computes its own small scan on first use. |

The default grid directory is `data/output/qc_rebuild_v5_15gyr_faec35e/download/`.
Keep the matching `.npz.sha256` beside the grid. The default response library
is `data/output/responses_coulomb_v2/`.

To inspect a saved grid, run the first two cells under **Plot a downloaded cloud
table**. Keep `TABLE_MODEL='legacy'` for the two-level grid. With the
released table, six samples per axis, dominant-mode display and
`GRID_MU_EV=1e-13`, the notebook saves
`figures/cloud_evolution/self-interaction_full_grid_qc.pdf`. Other settings
produce a separate plot under the table fingerprint. The last section
directly integrates the 20 solar mass example.

## Corrected v5

Use this checkout for corrected runs. The v0.1.0 release contains the
two-level results. Keep the two models' grids and summaries separate.

- Set `TABLE_MODEL = 'corrected'` in `cloud_evolution.ipynb` for saved curves.
  Put `qc_table_alpha_f_chi_corrected_v5.npz` and its `.npz.sha256` sidecar
  in `TABLE_DIR`. The grid PDF goes in a fingerprinted directory.
- The last cell independently evolves all 33 levels at 20 solar masses
  and displays the 211 and 322 fractions. This direct calculation needs
  the [v8 channel cache](data.md#rebuild-the-cloud-tables). It writes
  `two_level_SR_self_interaction_corrected.pdf` alongside the paper plot.
- Set `QC_MODEL = "corrected"` in the laptop rate example or rate notebook.
  Both read the same regular Coulomb v2 responses. The example computes
  its own rates. The rate notebook needs matching `qca5cv2` summaries for
  the selected scans. Use the [rate launcher](../cluster/README.md#rate-scans)
  with `QC_REBUILD_MODEL=corrected` to produce them. Changing the notebook
  selector cannot convert existing `qcl2cv2` rates or exclusions.

## Historical reproduction

For [archived inputs](data.md#historical-data), set `HISTORICAL=True` in
the transfer notebook or `QC_MODEL = "historical"` in either rate notebook. Store the
archived summaries in `data/output/historical/rates_summaries/`. The saved-grid
viewer uses `TABLE_MODEL='historical'`. The rebuilt two-level v2 grid uses the
regular Coulomb v2 responses and the default `HISTORICAL=False`.

## Rate analysis

**Run All** redraws the reference detection and exclusion plots from the 14
two-level v2 (`qcl2cv2`) summaries in `data/output/rates_summaries/` and recomputes
the posterior limits from 45 events. The notebook checks the QC and kernel
fingerprints, reader version, detector, population and scan settings.
Each combination of production inputs and fiducial cut has its own output directory.

- With only the fiducial scan, set `RUN_ROBUSTNESS_SCAN_PLOTS=False`.
- For a different cut, set `FIDUCIAL_PROBABILITY_THRESHOLD` to the value in
  the saved scan or `None` for the uncut scan. The default is 0.1.
- For a custom filename, edit the corresponding `SUMMARIES` entry before
  `summary_for` is created. The Thomas panel uses `radius_thomas`.
- Set `RUN_INTRINSIC=True` for Figs. S11, S13 and S14. Fig. S16 uses the
  serial spin sampler with a fixed seed and runs with the default scan plots.
  The remaining diagnostic and sampling switches are optional. Detector sampling
  recomputes its report unless `RECOMPUTE_DETECTOR_SAMPLING=False`.
- To regenerate only [Fig. S7](paper_figures.md#reproducing-fig-s7), set
  `RUN_THIRD_BODY=True` and `RUN_SCAN_PLOTS=False`. Keep the posterior
  calculation enabled. The notebook shows the two parts of S7 and a separate
  joint-rate comparison with the fractional decrease.
- For earlier BH flybys (Figs. S8 and S9), set `RUN_FLYBYS=True` and run the first three code cells
  and the cells under “BH flybys before capture”. This needs the two-level
  grid, Coulomb responses and O4 volume table. Set `RUN_SCAN_PLOTS=False` to
  skip the packed summaries. The histograms compare times and candidate
  passage counts at 10 and 30 Bohr radii. The table also checks 4 and 20.
  The depletion section needs the matching encounter bundles in the same
  response directory. It estimates the change to the joint O4 rate from
  prior flybys with permanent 211 losses and possible 322 growth. Its
  sensitivity tests leave the original rate summaries unchanged.
- To compute only the event limits, set `RUN_SCAN_PLOTS=False` and leave
  the optional calculations off. This requires no cloud grid.

The notebook derives the rate rescaling from the saved `xi` in each summary.
Use `PAPER_EXCLUSION_STYLE` for formatting. The annotations and contours
share the same posterior limits and confidence level.

Detection bounds use the event-posterior count/Gamma mixture.
`ROBUSTNESS_POSTERIOR_LEVEL` controls the matched mass-ratio comparisons.
The final section draws the nine joint 90% robustness panels. The separate
68% maximum-mass comparisons label their own cuts. Compare the
additional `Mmax_*_q_0.3_R*.pdf` panels with the fiducial case to isolate
the effect of maximum mass. R68/R90 sections keep explicit levels, and
`PAPER_POSTERIOR_LEVEL = 0.90` sets the bounds in Figs. 2 and S10b. The PDFs
with `R90_joint` in their names always use the joint 90% bound.
Missing posteriors are not replaced with integer-count bounds. Intrinsic merger
comparisons use the **z=0** BBH-default and PixelPop population posteriors.
Inspect each calculation's xi and plot rescaling; see [model conventions](model.md).

### Intrinsic comparison catalogs

The shared S13/S14 `ComparisonCatalogs` setup loads saved `catalog.npz`,
`rates.npz`, and `metadata.json` from
`data/output/rate_analysis/robustness/<RUN_NAME>/` for archived inputs. An input
fingerprint subdirectory is added under `rate_analysis/` for rebuilt grids.
The key includes all supplied parameters, the RNG seed, and input/source hashes.
Those hashes include the loaders in `rate_inputs.py` and saved-run schema
in `rate_results.py`. A change to either invalidates the cached comparison.
GWTC-5 comparisons also pin the empirical spin CSV. If you replace that file,
restart the kernel before reusing the comparison helper.
Different `p0`, population model/age/abundance, radius model or A/B coefficients,
`xi`, sample counts, and cloud/GW selections therefore have separate entries.
Successful disk hits print `Loaded comparison catalog`; incomplete or inconsistent
entries raise an error instead of silently overwriting the archive.

Compatibility with older catalogs is limited to explicitly checked changes in
bundle I/O and the `ComparisonCatalogs` cache implementation. An AST hash guards
the numerical code outside that class; all other supplied hashes must match.
Catalogs from different numerical implementations are not automatically accepted.

After updating the code in a running notebook, reload `fast_rates` and re-import
`ComparisonCatalogs` before rerunning the shared setup cell (or restart the kernel).
Cache regressions can be checked from the repository root with
`python -m pytest tests/test_comparison_catalogs.py -q`;
these tests use synthetic catalogs and do not run the capture simulation.

## Other figures

- GN reproduction uses the explicitly labeled fitted-zeta paper prescription;
  production rates use direct-ODE zeta. The notebook retains both the Figure 5
  reproduction and matched full-velocity comparison.
- Cloud inspection uses `TABLE_MODEL`, `TABLE_DIR`, `SAVE_TABLE_PLOTS` and `GRID_MU_EV`.
  The last figure solves the four two-level examples with the conservative v2
  solver. `RUN_DRAFT_TWO_LEVEL=True` adds the historical comparison under
  `figures/cloud_evolution/historical/`.
- Transfer paper panels use omega index 0, not an implicit angular average.
- The probability notebook exports the limits used by rate analysis under
  `data/output/probabilities/`; both 68% and 90% limits are retained.

PDF outputs are under `figures/rate_analysis`, `figures/gn_model`,
`figures/cloud_evolution` and `figures/probabilities`. Transfer manuscript PDFs
use `figures/<response directory>_<fingerprint>/transfer` with diagnostics in the sibling `transfers` directory.
Notebook source and selected saved outputs are tracked, while generated figure
files are ignored. See the [paper figure inventory](paper_figures.md) for exact names.
