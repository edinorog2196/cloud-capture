# ![cloud-capture](docs/title.svg)

How do superradiant boson clouds change the rate at which black holes
capture one another in galactic nuclei? This repository contains the code
and notebooks for [Khalaf et al. (2026)](https://arxiv.org/abs/2609.12052),
from individual encounters to predicted gravitational-wave detection rates.

## Citation

If you use this code in your research, please cite [our paper](https://arxiv.org/abs/2609.12052).

```bibtex
@article{Khalaf:2026jap,
    author = "Khalaf, Majed and Kuflik, Eric and Lenoci, Alessandro and
              Stone, Nicholas Chamberlain and Telem, Ofri",
    title = "{Constraining Ultralight Scalars with Black Hole Binary
              Mergers in Galactic Nuclei}",
    eprint = "2609.12052",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "9",
    year = "2026"
}
```

Please record the [software version](CITATION.cff) and cite the
[upstream data](docs/data.md#sources-and-redistribution) you use.

## Where to start

| Goal | First step |
|---|---|
| Calculate an encounter without downloading data | [Install](#install) and run the [encounter example](examples/01_encounter_kernels.ipynb) |
| Find a paper figure | Look up its notebook and PDF in the [figure guide](docs/paper_figures.md) |
| Reproduce the O4 limits | Download the [v0.1.0 assets](https://github.com/edinorog2196/cloud-capture/releases/tag/v0.1.0), follow [data setup](docs/data.md) and run [rate analysis](notebooks/rate_analysis.ipynb) |
| Rebuild the grid or rate scans | Follow the [Slurm guide](cluster/README.md) |

## Cloud evolution and rates

The conservative two-level model follows the 211 and 322 occupations and
the evolving black-hole mass and spin. The [15 Gyr grid](docs/data.md#production-data)
contains 303,552 trajectories. Both encounter states use regular Coulomb
waves. The cloud figures and all 14 O4 rate scans use this same model.

The grid identifier is `legacy` v2 and the matching scan tag is `qcl2cv2`.
This checkout also supports the [corrected v5 network](docs/notebooks.md#corrected-v5)
for evolution, grid generation and rates. It uses its own 33-level grid
and scan tag `qca5cv2`. The published v0.1.0 summaries use `legacy` v2.
To reproduce a contour, use the [scan summaries and posterior limits](docs/notebooks.md#rerun-with-rebuilt-tables).
To recompute the scans, see the [Slurm guide](cluster/README.md#rate-scans).

See [model conventions](docs/model.md), [numerical validation and limits](docs/cloud_evolution_limitations.md)
and the [Slurm workflow](cluster/README.md#recompute-the-cloud-tables).

## Install

Use **Python 3.11** for the tested environment. With
[uv](https://docs.astral.sh/uv/getting-started/installation/) installed,
start from the release tag. If you have already extracted the source ZIP,
open its root directory and start at `uv venv`.

```bash
git clone --branch v0.1.0 https://github.com/edinorog2196/cloud-capture.git
cd cloud-capture
uv venv --python 3.11
source .venv/bin/activate
uv pip install --require-hashes -r requirements-dev.lock
uv pip install --no-deps -e .
python -m pytest -q
```

`requirements.txt` contains runtime dependencies; `requirements-dev.txt` adds
pytest and JupyterLab. Cluster workers need only runtime dependencies.
This uses uv's [pip interface](https://docs.astral.sh/uv/pip/packages/).
`requirements.lock` and `requirements-dev.lock` pin the full runtime/development
dependency sets and distribution hashes for Python 3.11. Install from those locks;
the `.txt` files specify direct dependencies for maintainers. This is a pip-format
lock workflow, so it does not require `uv.lock`.

<details>
<summary>Alternative: pip</summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.lock
python -m pip install --no-deps -e .
```

</details>

The installed Python namespace is `cloud_capture`. Use imports such as
`from cloud_capture import core, data_io`. The command-line tools also run
directly from the checkout, for example `python scripts/cloud_grid.py --help`.
After upgrading an older editable installation, repeat the editable install
above and restart any running notebook kernels.
The direct scripts use Numba's disk cache. Package imports compile in memory
because cached functions refer to the module name used during compilation.
This keeps an editable install and a cluster script in the same checkout
from reading incompatible cached code.

Download the matching scientific data from [GitHub Releases](https://github.com/edinorog2196/cloud-capture/releases). Follow [data setup](docs/data.md)
before running population rates or paper calculations. The small encounter
example below needs no scientific input download. Use the checkout's `.venv`
as the notebook kernel. Plots use `scripts/style.py` and an external LaTeX installation.

<details>
<summary>Maintainers: regenerate dependency locks</summary>

Update the direct versions in `requirements.txt` / `requirements-dev.txt`, then:

```bash
uv pip compile requirements.txt --universal --python-version 3.11 --generate-hashes --no-annotate --no-header -o requirements.lock
uv pip compile requirements-dev.txt --universal --python-version 3.11 --generate-hashes --no-annotate --no-header -o requirements-dev.lock
```

Reinstall into a clean environment and run the tests before committing new locks.
The current locks were generated with uv 0.13.11.

</details>

## Try it on a laptop

Open the [two small examples](examples/README.md) in JupyterLab:

```bash
jupyter lab examples
```

1. [**Encounter kernels**](examples/01_encounter_kernels.ipynb): calculate a
   128-point pericenter grid and plot distinct b2b, b2f and GW-only curves.
   No scientific input tables required. Numerical cutoffs match production;
   only the angular/mass-ratio coverage is reduced to one case.
2. [**Rates and exclusions**](examples/02_rates_and_exclusions.ipynb): compute
   100 cloud points (10 μ × 10 f) plus a GW-only reference, using 20,000 draws per
   point. Pack the summary, plot one-sided 90% posterior upper limits on detection
   rates and inspect weighted event samples using the installed inputs.

Both reuse the main code and `style.py` LaTeX styling, and write
only to `data/output/examples/` and `figures/examples/`. These small calculations
demonstrate the workflow; production scans and convergence checks cost more.
The rate example needs a [selected cloud grid](docs/notebooks.md#rerun-with-rebuilt-tables)
and the complete response library.
Set `USE_TEX=False` only when an external LaTeX installation is unavailable.

## Tests

| Command | Coverage |
|---|---|
| `python -m pytest -q` | Fresh clone; no scientific tables or external TeX |
| `python -m pytest --with-data -q` | Routine suite plus installed-input checks |
| `python -m pytest --with-data --with-slow -q` | Also run expensive compiled integration checks |

Use `-m requires_data` or `-m slow` with the corresponding options to select a
group. Optional modules are skipped before import. Routine tests use MathText
and real small-sample Python rate bodies; the slow group checks the large
compiled kernels and parallel reductions. Missing required inputs fail an
opted-in test; the optional detector-switching test requires the [ET-D curve](docs/data.md#optional-et-d-detector).
Tests do not submit jobs or regenerate production tables.

## Workflows and layout

| Location | Purpose |
|---|---|
| `scripts/` | Shared physics, plotting and command-line tools |
| `notebooks/` | Five paper notebooks; [guide](docs/notebooks.md) |
| `examples/` | Laptop kernel, rate and exclusion examples; [guide](examples/README.md) |
| `cluster/` | Slurm launchers; [setup and sequential suite](cluster/README.md) |
| `data/input/` | Installed scientific inputs and checksum manifests |
| `data/production/`, `data/historical/` | Checksums for current inputs and archived results |
| `data/output/` | Local results, including packed summaries, ignored by Git |
| `figures/` | Generated figures, ignored by Git |
| `tests/`, `docs/` | Validation and workflow documentation |
| `tools/source_manifest.py` | Refresh the source inventory or verify it with `--check` |

To redo the paper, start with the [figure inventory](docs/paper_figures.md).
Data paths are relative to this checkout; a standalone wheel with bundled data
is not currently supported.

## License

The code is distributed under the [MIT License](LICENSE). Third-party inputs retain their own
licenses and [attribution requirements](docs/data.md#sources-and-redistribution).
