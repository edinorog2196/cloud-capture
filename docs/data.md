# Scientific inputs and results

## Production data

Download the assets for the matching code tag from
[GitHub Releases](https://github.com/edinorog2196/cloud-capture/releases).
The commands below assume a fresh checkout with the v0.1.0 assets in
`data/output/assets/`. With all assets present, verify the download first.

```bash
(cd data/output/assets && shasum -a 256 -c SHA256SUMS)
```

For the two-level grid figure, download both `qc_table_alpha_f_chi_legacy_v2.npz`
parts. For the rate notebook, also download the Coulomb v2 response ZIP,
the 14-scan ZIP and the [input bundles](#install-and-verify). From the checkout
root run

```bash
python tools/grid_parts.py join data/output/assets
unzip -n data/output/assets/responses_coulomb_v2.zip -d data/output
(cd data/output/responses_coulomb_v2 && shasum -a 256 -c SHA256SUMS)
```

The `.npz.part01` and `.npz.part02` files reconstruct one complete NPZ.
The tool checks the result against [cloud.sha256](../data/production/cloud.sha256)
and installs the NPZ and its checksum in
`data/output/qc_rebuild_v5_15gyr_faec35e/download/`. Keep both files together.
The [Slurm package](../cluster/README.md#recompute-the-cloud-tables) includes
the response library, O4 and spin inputs for recomputation.

Independent rebuilds may have different bytes, including runtime metadata.
Keep their own checksums and scan plans. The [notebook guide](notebooks.md#rerun-with-rebuilt-tables)
explains how to select a grid. New runs use the checksummed response library
and a complete production grid.

### Conservative two-level rate summaries

Extract `cloud-capture-rates-qcl2cv2.zip` from the checkout root. It contains
14 O4 summaries for the 15 Gyr two-level grid and the Coulomb v2 responses.
Verify the files before opening the [rate notebook](notebooks.md#rate-analysis).

```bash
unzip -n data/output/assets/cloud-capture-rates-qcl2cv2.zip
(cd data/output/rates_summaries && shasum -a 256 -c ../../production/rates.sha256)
```

Each archive contains 12,288 points on three 64 × 64 grids, one per mass
slope. Every point uses one million samples in 20 batches. The saved rates
use `xi=3`. The detection panels scale the rates and their standard errors
to `xi=7.5`. The `qcl2cv2` tag identifies the two-level grid and Coulomb v2 responses.

The grid in the release omits one unused module checksum from its source
inventory. All 35 other NPZ members are byte-identical to the grid used in
the scans. The summaries retain the original input digest. The reader
accepts the release digest for those original scans only when the summary
also matches its [individual checksum](../data/production/rates.sha256).
New calculations record the digest of the file they read.

The optional `cloud-capture-figures-qcl2cv2.zip` contains the 25 original manuscript
PDFs and 16 additional scan plots. Extract it in a separate directory for
comparison. For the current figure names and selections, rerun the notebooks
listed in the [figure guide](paper_figures.md).

## Install and verify

After [environment setup](../README.md#install), select the input groups
needed by your calculation.

| Group | Use |
|---|---|
| `rates` | O4 noise, detector tables and spin distribution |
| `comparison` | Event posterior samples, rate limits and comparison curves |
| `posterior` | BBH-default and PixelPop population posteriors |

Install all three GitHub input bundles using the digests in
[the bundle inventory](../data/input/bundles.json). To install a subset, edit
`groups` and check the individual groups with `--group`.

```bash
python - <<'PYTHON'
import json
from pathlib import Path
from cloud_capture.data_io import install_input_bundle

groups = {"rates", "comparison", "posterior"}
for item in json.loads(Path("data/input/bundles.json").read_text())["bundles"]:
    if item["group"] in groups:
        path = Path("data/output/assets") / item["filename"]
        count = install_input_bundle(path, sha256=item["sha256"])
        print(item["group"], count)
PYTHON
python scripts/data_io.py check-inputs --group all
```

For a local directory matching the source paths in
[`data/input/manifest.json`](../data/input/manifest.json), use
`python scripts/data_io.py install-inputs --source /path/to/inputs --group rates`.
The installer verifies each file and refuses to overwrite differing bytes.
Repeat for other groups or use `--group all`. Restart running notebook kernels
after installation.

These checks cover the base inputs. For a production calculation also
verify the selected [cloud grid and encounter library](#production-data).
The packaged cluster workflow includes its own required inputs.
The [encounter example](../examples/README.md) runs without any download.

## Input layout

Paths below are under `data/input/`.

| Directory | Contents |
|---|---|
| `cloud/` | Archived two-level grid for historical reproduction |
| `responses/` | Archived encounter kernels for historical reproduction |
| `detectors/` | O4 noise and versioned distance/volume tables, including eccentricity metadata |
| `observations/` | GWTC-5 spin CSV, compact event posteriors and archived count limits |
| `population/` | `bbh_default.h5`, `bbh_m1q_pixelpop.h5`, Rasskazov reference points |

The rate module imports without local scientific inputs. Selecting a missing
spin distribution or noise curve raises an error. Use `allow_generate=False`
when loading detector tables to reject missing or stale tables. The population
HDF5 files can be installed separately with `scripts/download_population.py`.

### Optional ET-D detector

O4 is the default. To evaluate ET-D locally, place the GWFAST curve at
`data/input/detectors/ET_D_sensitivity_GWFAST_ASD.txt`. Its two columns
are frequency in Hz and amplitude spectral density in Hz⁻¹ᐟ². The reference
file has 3,000 rows spanning 1–10,000 Hz and SHA-256
`6060d0c500108841f25bc4d16feb47eaca791597e1d0dfb7752531dbe5f74736`.
This optional file is separate from the O4 data bundle.

Generate squared luminosity distances in Mpc² for the default mass range
and the full redshifted mass range. Both use equal masses, `e0=0.99`,
SNR 8, 4,097 eccentricity samples and 32 pericenter values from 8 to 10⁵.
The SciPy backend evaluates the same harmonic sum as the direct solver
and reuses the weights across masses. Run from the checkout root.

```bash
python - <<'PYTHON'
from cloud_capture import fast_rates as rates

for n, upper in [(32, 200.), (96, rates.ET_D_DL2_MTOT_Z_MAX_DEFAULT)]:
    options = dict(detector="ET_D", Mtot_min=8., Mtot_max=upper, e0=.99)
    rates.generate_dL2_tabulation(**options, n_M=n, n_rho=32, backend="scipy")
    mass, rho, d2 = rates.get_dL2_tabulation(**options, allow_generate=False)
    print(rates.dL2_tabulation_path(**options), d2.shape)
PYTHON
python -m pytest --with-data --with-slow -q tests/test_detector_switching.py
```

The extended table reaches 5,250 solar masses in the detector frame.
An ET-D cosmological **rate** scan also needs the volume table generated by
`generate_Vdet_cosmo_tabulation(detector="ET_D", dL2_Mtot_z_max=5250.)`.
The standard [O4 suite](../cluster/README.md#rate-scans) runs independently.

### Rebuild the 211 and 322 continuum responses

Use `data/output/responses_coulomb_v2.zip` for new calculations. It contains
32 encounter bundles and 16 rate kernels, all with the same regular Coulomb
wave, plus `SHA256SUMS`. Each file records the algorithm identifier
`regular-coulomb-v1`. The response library and numerical algorithm have
separate version numbers. See [encounter conventions](model.md#encounter-kernel-integration).

The cluster package includes the extracted library. For a standalone ZIP,
extract under `data/output/` and run
`(cd data/output/responses_coulomb_v2 && shasum -a 256 -c SHA256SUMS)`.
The package builder checks the response manifest against the reference digest.

To recompute the continuum contributions using compatible bound-state inputs,
run the following commands in Bash.

```bash
set -e
out=data/output/responses_coulomb_v2
mkdir -p "$out"
for pair in 211:0.05 211:0.1 322:0.1 322:0.2; do
  for q in 0.001 0.01 0.1 0.2 0.3 0.5 0.7 1; do
    python scripts/compute_transfer.py --state "${pair%:*}" --observable all --channel both \
      --alpha "${pair#*:}" --q "$q" --results-dir "$out" --reuse-bound-from data/input/responses \
      --threshold 0.0001 --nmax-initial 6 --max-n-limit 35 --b2b-lomax 6 --b2f-lomax 10 \
      --max-rho-pts 1000 --pericenters 0 0.7853981633974483 1.5707963267948966 \
      2.356194490192345 3.141592653589793 3.9269908169872414 4.71238898038469 5.497787143782138
  done
done
python scripts/generate_enhancement.py --states 211 322 --results-dir "$out"
python scripts/run_detection_rate_task.py --results-dir "$out" --validate-kernels
```

Bound reuse checks the source settings, grid and angle mask. The driver recomputes
continuum observables and the GW cutoff for every active track. A newly exposed
bound cell is evaluated directly. When logarithmic grids differ only by rounding
(up to four floating-point spacings), the archived knots are used for both channels.
Subsequent resumes require those exact knots and the bound source hash.
The rate kernels use `alpha_ref=0.05` for 211 and `0.1` for 322. Each records
the hash of its reference encounter bundle. The second coupling for each state
is used in transfer diagnostics.

### Rebuild the cloud tables

Use the [sharded cluster launcher](../cluster/README.md#recompute-the-cloud-tables)
with the default `legacy` model for conservative two-level dynamics.
For `corrected` v5, place the trusted v8 channel file at
`data/input/cloud/qc_auger_channels_v8.pkl` and run
`python scripts/data_io.py check-inputs --group evolution`. This optional
input is separate from the v0.1.0 bundle. The launcher pins its checksum
when preparing the grid. When using `scripts/cloud_grid.py prepare` directly,
pass `--model corrected --pin-channels` for a grid usable in rate scans.
Reading an already packed grid needs only the NPZ and its checksum.
The table stores initial-mass occupations. The physical convention is
`qc_s = alpha_initial**2 * eps_s / alpha(t)`. Use
`load_physical_cloud_qc_table` or `prepare_cloud_qc_tab_data` with automatic
convention selection. See [evolution limitations](cloud_evolution_limitations.md).

Both tables have 604 shared times. The grids have shape 93 × 64 × 51
(legacy) and 93 × 67 × 51 (corrected) in initial coupling,
decay constant and spin. The shared time axis and state arrays are
`mu_times` and `results`. Extra samples are stored as a ragged array. For row
`i`, read `extra[extra_offsets[i]:extra_offsets[i+1]]`, whose columns are
`mu_time, eps211, eps322, a_st, alpha`. Prefer the physical reader or
`SavedCloudTable.curve`, which merge these samples with the shared knots.
The sampling rule draws from 32 subintervals in log time and the integrator's
accepted steps. It selects additional samples according
to errors in each peak-normalized cloud fraction, absolute spin and mass ratio.
The rate reader uses these samples to estimate growth times.

Set `QC_MODEL` and `QC_DIR` in the rate notebook or pass the grid directly to
`prepare_cloud_qc_tab_data(path)`. The default `prepare_cloud_choice_tab_data()`
loads both states from the v2 response library.

## Historical data

For a comparison with separately supplied archival data, use
[historical mode](notebooks.md#historical-reproduction). The default `--qc production` excludes
the archived grid and encounter library. For these files, use
`--qc original` with `install-inputs` or `check-inputs`. Archived summaries can be verified against
[`data/historical/rates.sha256`](../data/historical/rates.sha256).
Keep them in `data/output/historical/rates_summaries/` to separate them from
the 15 Gyr scans.

## Sources and redistribution

Upstream data licenses apply independently of the code.
The following LVK data are credited to the **LIGO Scientific Collaboration,
Virgo Collaboration and KAGRA Collaboration** and released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

| Included inputs | Source | Processing in this repository |
|---|---|---|
| `population/bbh_default.h5`, `population/bbh_m1q_pixelpop.h5` | [Population release, Zenodo 20292639](https://zenodo.org/records/20292639) | Selected archive members, renamed; source member paths and file hashes are recorded in `population/download_manifest.json`. |
| `observations/event_posteriors/compact/*` | Parameter-estimation releases [20348005](https://zenodo.org/records/20348005) and [20348006](https://zenodo.org/records/20348006) | Selected events/analyses exported as compact NPZ files with companion provenance JSON; these are derived files, not the original HDF5 release. |

Retain these credits, source links,
license links and the description of processing when redistributing these data.
This repository and its derivatives are not endorsed by the collaborations.

The source-extraction manifests distinguish member checksums from verification
of a complete upstream archive. The bundle checksum applies only to the
supplied ZIP.

`observations/Caputo_GW_spin_SR.csv` and `observations/X_ray_spin_SR.csv`
are local digitizations of the curves shown in Caputo, Franciolini and Witte,
[*Superradiance Constraints from GW231123*](https://arxiv.org/abs/2507.21788).
The X-ray curve is the comparison curve displayed in that paper; the source
link is recorded in the input manifest. These CSVs are numerical digitizations,
not upstream posterior samples or exact tabulated curves. Population comparisons
use the released BBH-default and PixelPop HDF5 posterior draws directly.

The two count tables are derived from the 104 rows in `GWTC-5.csv` using
[`extract_lvk_detection_rates`](../scripts/lvk_rates.py). The network SNR
and all reported SNRs for the selected detectors must be at least 8.
`GWTC-5_rates.csv` uses both Hanford and Livingston (24 events).
`GWTC-5_rates_L.csv` uses Livingston (45 events) and omits the q < 0.5 row.
The rate notebook takes the Livingston exposure from this table and computes
the manuscript bounds from the event posteriors.

### Catalog and curves

The [input manifest](../data/input/manifest.json) identifies each local file
by its SHA-256 digest. The following notes distinguish tabulated values from
digitized curves.

- `GWTC-5.csv` collects 104 O4b events from the LVK
  [GWTC-5.0 catalog paper](https://arxiv.org/abs/2605.27225v3)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  The source parameters and intervals match `source__pe_table.tex`.
  Instrument flags and per-pipeline SNRs agree with
  `macros__event_macros.tex` at the precision printed in the paper.
  The local table keeps extra SNR digits where available. A blank SNR
  means no reported value. The `dOmega` column is a label, not a numerical area.
- `GWTC-5_spin_BBH_distribution_z=0.2.csv` is a manual digitization
  of a component spin distribution. See the LVK
  [population analysis, Fig. 3](https://arxiv.org/abs/2605.27226)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  The `spin_gwtc5` variation normalizes this curve and samples the resulting
  distribution. The fiducial scan uses uniform spins.
- `S_h_aLIGO_O4.csv` is a comma-separated copy of the 2,736 frequency
  and amplitude spectral density pairs in
  [LIGO-T2000012-v1, aligo_O4high.txt](https://dcc.ligo.org/LIGO-T2000012-v1/public).
  This is a projected O4 sensitivity curve. Frequencies are in Hz and
  amplitude spectral densities are in Hz⁻¹ᐟ².
- `S_h_aLIGO.csv` is a manual digitization of an Advanced LIGO design
  sensitivity curve. `QCD_axion_line.csv` contains three manually digitized
  points for the QCD axion reference line. The exact source figures for
  these two curves are unconfirmed. The code license does not grant
  redistribution rights for third-party data.

## Outputs and Git

| Path | Policy / use |
|---|---|
| `data/output/rates/` | Raw runs and catalogs; ignored |
| `data/output/rates_summaries/` | Current packed summaries, ignored by Git |
| `data/output/qc_rebuild_v5_15gyr/` | Two-level shards and merged table in `download/` |
| `data/output/responses_coulomb_v2/` | Verified regular-wave 211 and 322 encounter bundles and kernels |
| `data/output/historical/` | Archived inputs and original rate summaries, ignored by Git |
| `data/output/transfers/` | Generated encounter responses; ignored |
| `data/output/examples/` | Small laptop kernels, rates and summaries; ignored |
| `figures/` | Generated figures; ignored |

Other outputs are ignored unless explicitly excepted in `.gitignore`. Input
manifests and selected small reference JSON files are tracked. Notebooks are
tracked; virtual environments, personal cluster settings and logs are ignored.

`probabilities.ipynb` writes `data/output/probabilities/joint_posterior_limits.json`.
The paper rate notebook prefers that file, falling back to
`data/input/observations/event_posteriors/joint_posterior_limits.json`.
The laptop example explicitly uses the archived input JSON for a reproducible demonstration.
Intrinsic population-rate integrals cache under `data/output/gn_model/posterior/`.
