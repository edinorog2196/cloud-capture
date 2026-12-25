# Paper figure inventory and rerun guide

The table maps each manuscript PDF to its generating notebook and inputs.

## Workflow

1. Follow [installation](../README.md#install) and [data setup](data.md).
   Select the [production inputs](notebooks.md#rerun-with-rebuilt-tables)
   for the two-level model.
2. Run `plot_transfer_results.ipynb` for the four manuscript transfer PDFs;
   these use saved response data, not a rate scan or cloud ODE solve.
3. In `cloud_evolution.ipynb`, run the first two cells under **Plot a downloaded
   cloud table**. Verify the selected grid and the PDF path printed with
   `SAVE_TABLE_PLOTS=True`. `GRID_MU_EV=1e-13` selects the approximate
   common-mu time rescaling with the original 5 solar mass seeds.
   `GRID_MU_EV=None` plots native ages. For the manuscript use
   `TABLE_MODEL='legacy'`, `GRID_NSAMPLES=6` and `DOMINANT_MODE_ONLY=True`
   with the released grid. Solid and dashed segments show 211 and 322
   dominance, respectively. The final section integrates four trajectories
   starting at 20 solar masses.
4. In `rate_analysis.ipynb`, check `QC_PATH`, `RESPONSE_DIR` and `SUMMARY_DIR`
   in the first cell. Run All draws the two-level v2 scan panels and posterior bounds.
   Enable `RUN_THIRD_BODY` for Fig. S7. Other local calculations use `RUN_INTRINSIC` and `RUN_DIAGNOSTICS`.
   Diagnostics using sampled catalogs need raw runs as well as summaries.
5. Exact manuscript-name rate exports are in the final section.
   The three exports use `PAPER_POSTERIOR_LEVEL = 0.90`. The separate R68 and R90
   exports retain their labeled levels. The notebook computes the multiplier as target xi divided by saved xi.
   For the standard suite this is 7.5 / 3 = 2.5.

Paper PDFs go to `figures/<response directory>_<fingerprint>/transfer`,
`figures/cloud_evolution` and the selected subdirectory of `figures/rate_analysis`.
The [reference rate archive](data.md#conservative-two-level-rate-summaries)
supplies all 12 packed-scan panels in this inventory. It uses two-level v2.
The cloud panel uses the same two-level grid directly.
See [notebook controls](notebooks.md) and [model caveats](model.md).

The rate scan ends at `f = 1e19 GeV`. On exclusion plots, the region
below `1/f = 1e-19 GeV^-1` repeats the last sampled row for display. The
contours use two grid cells of Gaussian smoothing. Use the unsmoothed
scan values for numerical comparisons.

## Reproducing Fig. S7

In [rate_analysis](../notebooks/rate_analysis.ipynb) set `RUN_THIRD_BODY = True` with
the default two-level model, probability cut of 0.1 and `RUN_POSTERIOR_LIMITS = True`.
Run the setup and posterior sections followed by **Third-body encounters after capture**.
The [calculation](../scripts/third_body.py) uses the installed cloud grid, response
kernels, O4 volume table, fiducial rate summary and event posteriors. It generates
fresh draws locally. No raw cluster catalogs are required. The second cell calls
the three [plotting functions](../scripts/plot_third_body.py) on the results held in
memory and saves the PDFs under `FIGURE_DIR`.

- **Top left** uses 200,000 draws per model. Each bin integrates the capture-speed
  distribution and is weighted by the intrinsic merger rate. Its area below unity
  measures the fraction with a shorter geometric encounter time than inspiral time.
- **Top right** compares the joint rate on the same draws with and without removing
  that fraction of each draw's weight. The lower panel gives the paired percentage
  decrease. Both detector calculations use the O4 table at $e_0=0.99$.
- **Bottom** compares the total, primary-mass, mass-ratio and joint selections
  with the 64-point production scan. Both rate plots use 100,000 draws at 21 masses
  and 500,000 at seven. The dashed lines use one-sided 90% GWTC-5 bounds.
  See the [orbit and weighting conventions](model.md#post-capture-encounters).

## Manuscript files and producers

| PDF basename | Notebook | Section / requirement |
|---|---|---|
| `lvk_exclusion_plane_summary_q_0.3.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `wmax_enhancement_combined.pdf` | `plot_transfer_results.ipynb` | Paper figures; response bundles and enhancement kernels |
| `detection_rate_Mbhmax_100_beta_1_fixed_f_1e19.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `two_level_SR_self_interaction.pdf` | `cloud_evolution.ipynb` | Conservative two-level v2 solver |
| `self-interaction_full_grid_qc.pdf` | `cloud_evolution.ipynb` | Two-level v2 grid, dominant 211 or 322 at μ = 10⁻¹³ eV |
| `calE_kernel_direct_vs_reference.pdf` | `plot_transfer_results.ipynb` | Paper figures; response bundles and enhancement kernels |
| `dL_transfer_summary.pdf` | `plot_transfer_results.ipynb` | Paper figures; response bundles and enhancement kernels |
| `eccentricity_summary.pdf` | `plot_transfer_results.ipynb` | Paper figures; response bundles and enhancement kernels |
| `third_body_timescale_ratio_cloud_mu1e-13_f1e19.pdf` | `rate_analysis.ipynb` | Fig. S7, top left, `RUN_THIRD_BODY` |
| `third_body_veto_joint.pdf` | `rate_analysis.ipynb` | Fig. S7, top right, `RUN_THIRD_BODY` |
| `third_body_veto_all_selections.pdf` | `rate_analysis.ipynb` | Fig. S7, bottom, `RUN_THIRD_BODY` |
| `detection_rate_Mbhmax_100_summary_fixed_f_1e19.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `LIGO_merger_rate_comparison.pdf` | `rate_analysis.ipynb` | Local calculations; `RUN_INTRINSIC` |
| `lvk_exclusion_plane_spin_p0_03.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `lvk_exclusion_plane_spin_p0_07.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `p0_panel_comparison_GW_only.pdf` | `rate_analysis.ipynb` | Local calculations; `RUN_INTRINSIC` |
| `p0_panel_comparison.pdf` | `rate_analysis.ipynb` | Local calculations; `RUN_INTRINSIC` |
| `rinfl_panel_comparison_GW_only.pdf` | `rate_analysis.ipynb` | Local calculations; `RUN_INTRINSIC` |
| `rinfl_panel_comparison.pdf` | `rate_analysis.ipynb` | Local calculations; `RUN_INTRINSIC` |
| `lvk_exclusion_plane_spin_Mmax_80.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `spin_distribution_comparison.pdf` | `rate_analysis.ipynb` | Diagnostics; `RUN_DIAGNOSTICS` |
| `lvk_exclusion_plane_spin_GWTC5.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `lvk_exclusion_plane_spin_gaussian.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `lvk_exclusion_plane_spin_logtBH_6_10.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `lvk_exclusion_plane_spin_non_perturbative.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `lvk_exclusion_plane_spin_plow_0.2.pdf` | `rate_analysis.ipynb` | Packed scan summaries |
| `lvk_exclusion_plane_spin_plow_0.05.pdf` | `rate_analysis.ipynb` | Packed scan summaries |

## Reading the transfer plots

- In the capture figure the **left** column shows 211 at α = 0.05 and the
  **right** column shows 322 at α = 0.10. The top row shows capture speeds.
  Gray shading marks GW capture and the colored curves show the cloud-only
  threshold where it exceeds the GW threshold. The bottom row shows enhancement.
- In the kernel figure, **lines** show direct calculations at α = 0.10 and
  0.20 for 211 and 322 respectively. **Markers** show their reference kernels
  at α = 0.05 and 0.10. Dashed lines and open circles indicate total probability
  at or above 0.1. The median fractional error covers only the sampled overlap
  and places no bound on individual inclinations or pericenters.

The [repository tests](../README.md#tests) check that all 27 filenames occur
in executable notebook cells. Verify the selected inputs and inspect the
rendered panels, including axis ranges and posterior levels, before use.
