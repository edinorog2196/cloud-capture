# Paper figure inventory and rerun guide

The Letter and supplement use 30 PDF files from four notebooks. The [table](#manuscript-files-and-producers) lists them in manuscript order.

## Workflow

1. Follow [installation](../README.md#install) and [data setup](data.md).
   Select the [production inputs](notebooks.md#rerun-with-rebuilt-tables)
   for the two-level model.
2. Run `plot_transfer_results.ipynb` for Figs. S3–S6 using the saved responses.
3. In `cloud_evolution.ipynb`, run the first two cells under **Plot a downloaded
   cloud table** for Fig. S2. Verify the selected grid and the PDF path printed with
   `SAVE_TABLE_PLOTS=True`. `GRID_MU_EV=1e-13` selects the approximate
   common-mu time rescaling with the original 5 solar mass seeds.
   `GRID_MU_EV=None` plots native ages. For the manuscript use
   `TABLE_MODEL='legacy'`, `GRID_NSAMPLES=6` and `DOMINANT_MODE_ONLY=True`
   with the released grid. Solid and dashed segments show 211 and 322
   dominance, respectively. Run **Paper two-level evolution** for Fig. S1,
   which integrates four trajectories starting at 20 solar masses.
4. Run [probabilities](../notebooks/probabilities.ipynb) with the compact event
   posteriors for Fig. S10a. The three rows show the mass ratio, source-frame
   primary mass and both cuts applied to the same posterior samples.
5. In [rate_analysis](../notebooks/rate_analysis.ipynb), check `QC_PATH`,
   `RESPONSE_DIR` and `SUMMARY_DIR`. Run All with the defaults to draw Figs. 1,
   2, S10b, S12 and S15–S19. Enable `RUN_THIRD_BODY` for S7,
   `RUN_FLYBYS` for S8 and S9, and `RUN_INTRINSIC` for S11, S13 and S14.
   Leave `RUN_DIAGNOSTICS` off. These figures require no raw cluster catalogs.

The [14 packed rate summaries](data.md#conservative-two-level-rate-summaries)
supply the detection scans. A scan point uses one million draws in 20 batches.
The notebook rescales model rates by the target $\xi$ divided by the value
in each summary, $7.5/3=2.5$ for the reference inputs. Use the default
one-sided 90% upper bounds. The joint exclusions use $q<0.3$ and
$M_1>50\,M_\odot$ together. The separate 68% plots are additional comparisons.

Paper PDFs go to `figures/<response directory>_<fingerprint>/transfer`,
`figures/cloud_evolution`, `figures/probabilities` and the selected subdirectory of `figures/rate_analysis`.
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
[plotting functions](../scripts/plot_third_body.py) on the results held in
memory and saves the PDFs under `FIGURE_DIR`.

- **Top** uses 200,000 draws per model. Each bin integrates the capture-speed
  distribution and is weighted by the intrinsic merger rate. The area below unity
  measures the fraction with a shorter geometric encounter time than inspiral time.
- **Bottom** compares the total, primary-mass, mass-ratio and joint selections
  with and without the third-body veto. Each pair uses the same draws and the
  O4 volume at $e_0=0.99$. The scan uses 100,000 draws at 21 masses and
  500,000 at seven. The gray curves show the full 64-point production scan
  and dashed lines show the one-sided 90% GWTC-5 bounds.

The notebook also displays and saves `third_body_veto_joint.pdf` separately.
It shows the joint rate and its fractional decrease on the same draws.
See the [orbit and weighting conventions](model.md#post-capture-encounters).

## Reproducing Figs. S8 and S9

In [rate_analysis](../notebooks/rate_analysis.ipynb), set `RUN_FLYBYS = True` and run
the first three code cells. Run **BH flybys before capture** for Fig. S8.
The two joint O4 plots use pericenter cuts of 10 and 30 Bohr radii. The
intrinsic-rate plots are additional checks. Run **Depletion before capture
and the joint O4 rate** on the same samples for Fig. S9. This step needs the
matching encounter bundles in `RESPONSE_DIR`.

## Manuscript files and producers

| Figure | PDF basename | Notebook | Inputs or section |
|---|---|---|---|
| 1 | `lvk_exclusion_plane_summary_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Fiducial joint exclusion, 90% |
| 2 | `detection_rate_comparison.pdf` | `rate_analysis.ipynb` | Fiducial detection rates |
| S1 | `two_level_SR_self_interaction.pdf` | `cloud_evolution.ipynb` | Four two-level evolutions |
| S2 | `self-interaction_full_grid_qc.pdf` | `cloud_evolution.ipynb` | Two-level grid at μ = 10⁻¹³ eV |
| S3 | `calE_kernel_direct_vs_reference.pdf` | `plot_transfer_results.ipynb` | Energy kernels |
| S4 | `dL_transfer_summary.pdf` | `plot_transfer_results.ipynb` | Angular momentum transfer |
| S5 | `eccentricity_summary.pdf` | `plot_transfer_results.ipynb` | Capture eccentricity |
| S6 | `wmax_enhancement_combined.pdf` | `plot_transfer_results.ipynb` | Capture speeds and enhancement |
| S7 | `third_body_timescale_ratio_cloud_mu1e-13_f1e19.pdf` | `rate_analysis.ipynb` | Top, `RUN_THIRD_BODY` |
| S7 | `third_body_veto_all_selections.pdf` | `rate_analysis.ipynb` | Bottom, `RUN_THIRD_BODY` |
| S8 | `pre_capture_flybys_joint_10rB.pdf` | `rate_analysis.ipynb` | Top, `RUN_FLYBYS` |
| S8 | `pre_capture_flybys_joint_30rB.pdf` | `rate_analysis.ipynb` | Bottom, `RUN_FLYBYS` |
| S9 | `pre_capture_depletion_joint_O4.pdf` | `rate_analysis.ipynb` | `RUN_FLYBYS`, cloud depletion and joint O4 rate |
| S10a | `borderline_event_posteriors.pdf` | `probabilities.ipynb` | Paired GWTC-5 event posteriors |
| S10b | `detection_rate_comparison_beta_0p5_1p5_two_f.pdf` | `rate_analysis.ipynb` | β = 0.5 and 1.5 at two values of f |
| S11 | `LIGO_merger_rate_comparison.pdf` | `rate_analysis.ipynb` | `RUN_INTRINSIC`, 200,000 draws per model and z = 0 population posteriors |
| S12 | `lvk_exclusion_plane_spin_p0_03_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusions, segregation |
| S12 | `lvk_exclusion_plane_spin_p0_07_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusions, segregation |
| S13 | `p0_panel_comparison_GW_only.pdf` | `rate_analysis.ipynb` | `RUN_INTRINSIC`, segregation, GW only |
| S13 | `p0_panel_comparison.pdf` | `rate_analysis.ipynb` | `RUN_INTRINSIC`, segregation, SC enhanced |
| S14 | `rinfl_panel_comparison_GW_only.pdf` | `rate_analysis.ipynb` | `RUN_INTRINSIC`, influence radius, GW only |
| S14 | `rinfl_panel_comparison.pdf` | `rate_analysis.ipynb` | `RUN_INTRINSIC`, influence radius, SC enhanced |
| S15 | `lvk_exclusion_plane_spin_Mmax_80_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusion, maximum mass 80 M☉ |
| S16 | `spin_distribution_comparison.pdf` | `rate_analysis.ipynb` | Initial spins, 100,000 draws per distribution |
| S17 | `lvk_exclusion_plane_spin_GWTC5_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusions, spin distribution |
| S17 | `lvk_exclusion_plane_spin_gaussian_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusions, spin distribution |
| S18 | `lvk_exclusion_plane_spin_logtBH_6_10_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusion, age distribution |
| S19 | `lvk_exclusion_plane_spin_non_perturbative_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusions, perturbativity cut |
| S19 | `lvk_exclusion_plane_spin_plow_0.2_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusions, perturbativity cut |
| S19 | `lvk_exclusion_plane_spin_plow_0.05_M1_gt50_R90_joint.pdf` | `rate_analysis.ipynb` | Joint exclusions, perturbativity cut |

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
in code cells with saved plots. They also check the separate joint-rate plot.
