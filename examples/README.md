# Laptop examples

Install the [development environment](../README.md#install), select its
`.venv` kernel, and run each notebook from top to bottom. All numerical and
plotting functions come from `scripts/`; these notebooks only configure and
call them. They use the same `style.py` LaTeX styling, tick helpers and numerical
formatters as the paper notebooks. Set `USE_TEX=False` only if LaTeX is unavailable.

| Notebook | What it computes | Required inputs |
|---|---|---|
| [01_encounter_kernels](01_encounter_kernels.ipynb) | 128-point pericenter grid for 211 encounters, energy/probability kernels, capture-speed PDF | None |
| [02_rates_and_exclusions](02_rates_and_exclusions.ipynb) | 100 cloud points (10×10) + GW reference, packed summary, rate/exclusion/sample PDFs | Selected QC table, full v2 responses, O4 tables and archived posterior limits |

For the second example, follow [data setup](../docs/data.md). Install the
`rates` group and the `comparison` group (which contains the archived posterior
limits), using the versioned, checksum-verified input bundles. The example checks
angular coverage and detector provenance and records input hashes. Missing or
stale detector tables fail without triggering regeneration.
Choose a [rebuilt cloud table](../docs/notebooks.md#rerun-with-rebuilt-tables)
and response directory in the first code cell. Run All computes the first scan. The shared scan settings record the base
seed. The diagnostics CSV records each point’s seed for replay.
For the archived example alone use [historical reproduction](../docs/notebooks.md#historical-reproduction).

The encounter example uses the production numerical preset: multipole limits
6/10, bound levels 6–35, threshold 1e-4 and at most 1000 continuum momentum
points. It retains one inclination/pericenter orientation and one mass ratio.
See [encounter benchmarks](../docs/model.md#encounter-kernel-integration).
Reruns resume compatible checkpoints. Example 02 requires the full response
library.

The rate example scans μ=2e-14–3e-13 eV and f=1e15–1e19 GeV on a 10×10 grid.
It uses 20,000 draws per point, 20 batches and four velocity nodes per
subinterval, with beta=1, the selected cloud model and the Rasskazov population. It applies
xi=7.5 in the calculation and no extra plot multiplier. Both plots use one-sided
90% posterior upper limits by default, matching the paper. Set `LEVEL = 0.68`
to compare against the 68% limits using the same saved summary.
Timings and fallback draw/rate fractions are printed.
The first run includes Numba compilation; hardware and compilation caches affect timing.
These settings demonstrate the workflow; scientific results need convergence checks.

Outputs go to `data/output/examples/` and `figures/examples/`, outside production
inputs and summaries. Figures are PDFs. In example 02, choose a new `RUN_NAME`
for changed settings. Reruns validate and reuse the saved summary.
`RUN_SAMPLE_PLOT=True` regenerates one catalog for `plot_sample_distributions`,
showing normalized detection-weighted histograms at the highest-rate point on
its largest-f slice. Set it to False for redraws that need only the summary.
The catalog remains in memory; the shared plotter saves `sample_distributions.pdf`. The default
run name is `quickstart_10x10`. The example stops if that directory holds an unfinished scan.
For rebuilt inputs the notebook appends the grid name and input fingerprint to
`RUN_NAME`. The summary is `data/output/examples/rates/<RUN_NAME>/summary.npz`.
The PDFs go to `figures/examples/<RUN_NAME>/`.
Example 01 writes `figures/examples/encounter_kernel.pdf` and
resumes compatible transfer checkpoints; use a new `RESULTS` directory when
changing its configuration.

The exclusion example tests whether model rates are consistent with the
observed-rate limits. It does not assign a posterior exclusion probability
to the cloud model. Total and eccentric rates are shown
as references. The paper workflows remain in [rate_analysis](../notebooks/rate_analysis.ipynb)
and [plot_transfer_results](../notebooks/plot_transfer_results.ipynb).

## Optional Auger calculation

The [Auger module](../scripts/qc_auger.py) implements the reaction network of
Foster and Rodd (arXiv:2611.18833). After installing the package, run this
example to evaluate the two-level overlaps without downloading any data.

```python
from cloud_capture.qc_auger import benchmark_two_level_overlaps

print(benchmark_two_level_overlaps())
```

Expect approximately `a0 = 0.18273`, `I3 = 0.015320` and `I5 = 0.00044260`.
The published grid and rates use the conservative two-level solver. The
overlap example computes its own inputs. Direct corrected v5 evolution needs
the verified v8 cache. To use an existing v5 grid in example 02, set
`QC_MODEL = "corrected"` and follow the [notebook guide](../docs/notebooks.md#corrected-v5).
