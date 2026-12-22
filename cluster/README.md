# Cluster workflow

Run the commands from the project root on shared storage with cross-node
advisory locks and hard links. The [cloud grid](#recompute-the-cloud-tables)
and [rate scans](#rate-scans) are separate stages. If you have the two-level
grid and its checksum, set `GRID_ROOT` to the parent of `download/` and
proceed to the rate scans.

## Set up once

For a source checkout, follow the [installation guide](../README.md#install)
and [data setup](../docs/data.md). Workers need only the runtime dependencies
in `requirements.lock`. Copy `cluster/local.env.example` to `cluster/local.env`.
The cluster package also supports a standalone installation.

## Recompute the cloud tables

The `cloud-capture-cluster-v5-15gyr-r5.tar.gz` package contains source code,
the dependency lockfile, the 211 and 322 encounter responses, and the O4
and spin inputs. The builder also verifies and includes the v8 Auger cache
when present. Without that file you can still build the legacy grid and
compute rates from either existing grid. It excludes historical cloud tables, user settings
and computed trajectories. Extract it into a fresh location on shared storage.
A Git checkout alone omits these scientific inputs. From an equipped checkout
you can regenerate the archive with `python cluster/build_package.py`. Transfer
the archive and its `.sha256` file together. For a fresh installation run

```bash
sha256sum -c cloud-capture-cluster-v5-15gyr-r5.tar.gz.sha256
tar -xzf cloud-capture-cluster-v5-15gyr-r5.tar.gz
cd cloud-capture-cluster-v5-15gyr-r5
sha256sum -c SHA256SUMS
python3.11 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.lock
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -c 'import cloud_capture; print(cloud_capture.__file__)'
cp cluster/local.env.example cluster/local.env
```

Edit `cluster/local.env` for your partition and account. Keep the checkout,
environment and scientific inputs fixed throughout a run. The grid manifest
records source hashes, coordinates and physical settings. Use a fresh
`GRID_ROOT` for each configuration.

| Submit argument | Equations | Published NPZ |
|---|---|---|
| `legacy` | Two levels with conserved mass and angular momentum | `qc_table_alpha_f_chi_legacy_v2.npz` |
| `corrected` | Multilevel evolution with gravitational Auger channels | `qc_table_alpha_f_chi_corrected_v5.npz` |
| `historical` | Original two-level solver for reproduction | `qc_table_alpha_f_chi_historical_v1.npz` |

By default the launcher submits the two-level grid (`legacy`) as one worker
array and one dependent merge job. To reproduce the historical solver,
run `bash cluster/launch_cloud_grid.slurm submit historical` separately.

For the corrected grid, pass `corrected` to `balanced`, `pilot-then-full` or
`submit`. Pass `both` to request separate legacy and corrected grids. The
launcher verifies `data/input/cloud/qc_auger_channels_v8.pkl` and records
its checksum in the corrected manifest. Preview the corrected pilot with

```bash
SUBMIT_DRY_RUN=1 QC_PILOT=1 bash cluster/launch_cloud_grid.slurm balanced corrected
```

### Slurm email

To enable email across logins, replace the example address and run this once
in the extracted package or checkout.

```bash
(umask 077 && printf '%s\n' 'you@example.org' > cluster/mail.conf)
SUBMIT_DRY_RUN=1 QC_PILOT=1 bash cluster/launch_cloud_grid.slurm balanced
```

Check the printed recipient and events. Each new pilot or full submission
passes `--mail-user` and `--mail-type=END,FAIL` to each worker array and its
separate pack job. The array notification covers all tasks unless you add
`ARRAY_TASKS`. Changing the file leaves queued jobs unchanged.

The file holds a single address and stays out of the release archive.
An exported `SBATCH_MAIL_USER` overrides it. Set `SBATCH_MAIL_TYPE` to change
the events. With only an event list and no saved recipient, Slurm uses its
default recipient. With neither setting the launcher reports mail disabled.

### Submit pilot and production

The two-level grid spans 15 Gyr at a reference mass of 5 solar masses.
It samples 93 couplings, 51 initial spins and 64 decay constants, giving
303,552 trajectories. The table stores a shared axis of 604 dimensionless
times and additional adaptive samples. Each row ends at its physical age
limit or earlier physical stop. The pilot tests eight trajectories on the
production time axis.

The following commands preview and then submit the pilot and production
arrays. Slurm starts the production array only after the pilot passes
packing and checksum generation. The example uses up to 256 solver CPUs.

```bash
source cluster/local.env
export GRID_ROOT="$PWD/data/output/qc_rebuild_v5_15gyr"
export QC_WORKERS=256
SUBMIT_DRY_RUN=1 bash cluster/launch_cloud_grid.slurm pilot-then-full
SUBMIT_DRY_RUN=0 bash cluster/launch_cloud_grid.slurm pilot-then-full
```

For separate pilot and production submissions, use the **alternative** below
in a fresh root with the same environment.

```bash
SUBMIT_DRY_RUN=1 QC_PILOT=1 bash cluster/launch_cloud_grid.slurm balanced
QC_PILOT=1 bash cluster/launch_cloud_grid.slurm balanced
```

After the pilot merge finishes, verify the archive before submitting the full grid.

```bash
(cd "${GRID_ROOT:-data/output/qc_rebuild_v5_15gyr}_pilot/download" && \
  sha256sum -c qc_table_alpha_f_chi_legacy_v2.npz.sha256) &&
  QC_PILOT=0 bash cluster/launch_cloud_grid.slurm balanced
```

### Scheduling and resources

The full grid goes to `${GRID_ROOT:-data/output/qc_rebuild_v5_15gyr}/download/`.
The balanced scheduler defaults to 120 workers (`QC_WORKERS`)
and 1,920 shards (`QC_MICROSHARDS`). Workers claim one shard
at a time with a single writer per HDF5 file. A worker requests one CPU,
4 GB and four days. A pack job requests two CPUs, 16 GB and 12 hours.
Override memory and wall time with `QC_WORKER_MEM`, `QC_WORKER_TIME`,
`QC_PACK_MEM` and `QC_PACK_TIME`.

`QC_TIMING_ROOT` is optional. Point it at the previous grid root,
one level above `download/`. The planner reads the matching
NPZ's configuration, completion flags and per-case runtimes. It splits
expensive regions into smaller contiguous shards and starts the longest
predicted jobs first. No previous solution is imported. The new manifest
records the boundaries and priority order so a restart keeps them even when
the previous table is removed. When only closed progress snapshots exist,
the planner ranks equal-sized shards using their average runtimes. Without
timing hints it uses a fixed order.

The two-level solver may reuse a verified 322-only solution at identical
initial parameters and solver settings when 211 is disabled. The suffix
`@reuse:i` in `ode_backend` identifies the source row. Workers retry
numerical failures and can switch to logarithmic variables for a further
[convergence check](../docs/cloud_evolution_limitations.md#two-level-balance).
An unresolved row blocks publication.

The packer streams the main data into a temporary ZIP64 file under
`download/` and buffers up to 64 MiB of adaptive samples. For larger buffers
it uses `QC_PACK_TMPDIR`, a writable `SLURM_TMPDIR` or the download filesystem.
Reserve space for the compressed table and any spilled samples.

### Monitor and resume

```bash
cat "$GRID_ROOT/legacy/submitted.jobs"
"$PYTHON" scripts/cloud_grid.py status "$GRID_ROOT/legacy"
```

Status reads progress snapshots. Use `--read-closed-shards` only after the
workers exit. On large filesystems, pass `--logs 'logs/qc-balanced-legacy_JOBID_*.log'`
with the array ID substituted for a faster estimate.

Packing logs show the model and the number of verified rows approximately
every 5%, followed by adaptive samples, source verification and SHA-256.
To follow a particular job, substitute its Slurm ID for `JOB_ID`.

```bash
tail -f logs/qc-balanced-pack-*_${JOB_ID}_*.log
```

After an interrupted array, wait for all its workers to exit. Repeat the
`balanced` command with identical settings. The scheduler
retains verified checkpoints. If submission was interrupted, reconcile
`submitted.jobs.pending` with `squeue` and `sacct` before resubmitting.
Record missing accepted jobs as `array ID` or `pack ID` in `submitted.jobs`
before moving the pending marker aside.

If only a merge failed, wait until it exits. Run just that merge on a
compute node with the original checkout and a closed grid. For example,

```bash
bash cluster/launch_cloud_grid.slurm pack "$GRID_ROOT/legacy" "$GRID_ROOT/download"
```

Pilot roots end in `_pilot`.
The packer verifies row ranges, status, finite samples, stopped tails and
hashes. For an existing NPZ without a checksum it verifies the archive
and manifest before restoring the sidecar. Use a fresh download directory
if any shards changed.

For a closed two-level grid with unresolved convergence failures in
dual-mode trajectories, preview the standalone repair with
`QC_PILOT=0 SUBMIT_DRY_RUN=1 bash cluster/launch_cloud_grid.slurm recover-legacy`.
Set `QC_EXPECT_FAILED` to the verified number of failed cases and repeat with
`SUBMIT_DRY_RUN=0`. The repair stores validated rows in `legacy_recovery/`
and applies them during packing. The original shards remain intact.

### Download the table

From the **local** checkout root, set `remote` to your cluster checkout.
Download the published table and checksum, then verify the table before starting Jupyter.

```bash
remote=user@cluster:/path/to/cloud-capture-cluster-v5-15gyr-r5
dest=data/output/qc_rebuild_v5_15gyr/download
mkdir -p "$dest"
rsync -avP "$remote/$dest/" "$dest/"
(
  cd "$dest" || exit 1
  shasum -a 256 -c qc_table_alpha_f_chi_legacy_v2.npz.sha256
)
```

## Rate scans

Use the same checkout for submission, continuation and packing. The three jobs
share `cluster/rate_inputs.sh` for input paths and output tags. The grid
launcher stops after publishing the NPZ and checksum. The rate suite is
a separate step. Use the v2 responses supplied in the cluster package or
unpack `responses_coulomb_v2.zip` under `data/output/`. Preview all 14 cases
without submitting any jobs or requiring a completed cloud table.

```bash
SUBMIT_DRY_RUN=1 bash cluster/launch_suite.sh
```

The suite and individual scan launcher default to `QC_REBUILD_MODEL=legacy`.
This selects the two-level grid under `$GRID_ROOT/download` and the responses
under `data/output/responses_coulomb_v2`, overriding any previous `QC_TABLE`
or `RESULTS_DIR` setting. The output tag is `qcl2cv2`. For the table restored
from GitHub, set `GRID_ROOT` to the parent of the downloaded `download/`
directory as described in the [data guide](../docs/data.md#production-data).
Real submission checks the model, production grid, checksum and Coulomb revision.
Keep `CLOUD_CAPTURE_HISTORICAL` unset for production. To reproduce an archived
scan, set `CLOUD_CAPTURE_HISTORICAL=1` and unset `QC_REBUILD_MODEL`. This
requires separately supplied historical tables.

To preview the same 14 scans with the corrected v5 table, run

```bash
QC_REBUILD_MODEL=corrected SUBMIT_DRY_RUN=1 bash cluster/launch_suite.sh
```

This selects `$GRID_ROOT/download/qc_table_alpha_f_chi_corrected_v5.npz`,
uses the same Coulomb v2 responses and writes summaries tagged `qca5cv2`.
Use `QC_REBUILD_MODEL=both` only for a paired suite, legacy first.
Corrected scans request 32 GiB per worker and eight workers per array.
The legacy memory and single-array overrides below apply only to legacy scans.

The legacy launcher requests 32 GiB for preparation and 30 GiB per worker.
It allows 16 concurrent workers per array, up to 64 workers on 256 CPUs.
Sixteen workers reserve 480 GiB on a 64-CPU node. Slurm may start fewer
workers if resources are busy. The preview prints `max_rate_cpus` for each
scan. Set `RATE_WORKER_MEM` to override both preparation and worker memory,
and `ARRAY_CONCURRENCY` to override the throttle.

Queued continuations inherit the environment from submission. To override
only the legacy worker memory for subsequent scans, put a single value
such as `30G` in `$GRID_ROOT/legacy_rate_worker_mem`. The submitter reads
this file each time it schedules a scan. It takes precedence over
`RATE_WORKER_MEM` for legacy workers, including new suites using that grid.
Already submitted arrays keep their requests. Remove the file to resume
using the environment or default.

### Single array for two-level scans

Sites that support array indices through 995 and at least 996 elements
can pool the four default concurrency limits into one. This preserves
the task stride and all 12,288 points. Check scheduler support first.

```bash
scontrol show config | grep -E 'MaxArraySize|SchedulerParameters'
sbatch --test-only --array=0-995%64 --cpus-per-task=4 --mem=30G cluster/launch_detection_rates.slurm
```

To enable this layout, create a marker under the selected grid root
and check the preview.

```bash
touch "$GRID_ROOT/legacy_rate_single_array"
SUBMIT_DRY_RUN=1 bash cluster/launch_suite.sh spin_gwtc5
```

With `ARRAY_CONCURRENCY=16` the preview shows one array of 996 workers,
stride 996 and concurrency 64. The launcher checks the marker at each
submission, including continuations. Remove the marker to restore four
arrays. Custom layouts and runs below 996 points retain the specified array settings.

### Scan provenance

Keep the generated `scan_plan.json` and detector fingerprint with the run.
Slurm parses commas in exported values as separators. Avoid commas in
paths and use semicolons between population triples. The packer checks the coordinates,
both mass cuts, fixed population parameters, active detectors, input hashes
and physics settings before writing a summary.
Keep the table and responses fixed for the entire scan. The suite runs one
scan at a time under the 1,000-job limit. Each full scan has 12,288 points,
giving 172,032 points across the 14 summaries.
See [notebook inputs and figure reruns](../docs/notebooks.md#rerun-with-rebuilt-tables).

## Smoke test, then launch

Set `GRID_ROOT` to the parent of `download/`. A smoke test submits two small rate points and a packing job.

```bash
TOTAL_TASKS=2 N_SAMPLES=10000 N_BATCHES=10 \
ARRAY_COUNT=1 WORKERS_PER_ARRAY=2 ARRAY_CONCURRENCY=2 RUN_SUFFIX=smoke \
bash cluster/submit_detection_rate_scan.sh
```

Check the printed job IDs with `sacct -j JOB_ID --format=JobID,State,ExitCode`,
the logs, and the packed summary. These inline overrides apply only to this command.
For one full fiducial scan, run `bash cluster/submit_detection_rate_scan.sh`.
To submit all 14 scans, run the following commands without pilot overrides.

```bash
SUBMIT_DRY_RUN=1 bash cluster/launch_suite.sh
bash cluster/launch_suite.sh
```

The suite returns after scheduling the first scan, its pack job and a Slurm
continuation. Each next scan starts only after the previous summary is packed
successfully (`afterok`). No tmux session is needed. A failed dependency stops
the chain. Cancel the pending `cloud_rates_suite_next` job to stop future
scans. To restart a subset, pass its case names in order.

```bash
bash cluster/launch_suite.sh mmax80 mmax50 p0_03 p0_07
```

## Defaults and cases

Defaults live in `launch_suite.sh`, `submit_detection_rate_scan.sh` and the
worker; the preview prints their effective values.

| Setting | Fiducial value |
|---|---|
| Initial masses / beta | 5–100 M☉; beta = 0.5, 1, 1.5 |
| Grid | 64 mu points, 1e-14–3e-12 eV; 64 f points, 1e19–1e15 GeV |
| Sampling | 1M draws, 20 batches, 4 velocity nodes, 10×10 mass strata |
| Population | Rasskazov; T=12 Gyr, k=0.00286/M☉; production radius retained |
| Radius / segregation / xi | A=0.75, B=1.601; p0=0.5; xi=3 |
| Spin / cloud age | Uniform spin 0–0.998; log-uniform age 1e8–1e10 yr |
| Capture / detector | Conservative two-level grid, Ptot<=0.1, O4, no ET |
| Coverage policies | Invalid evolution: `gw_only`; response q: `nearest` |
| Arrays | 4 arrays × 249 workers, 4 CPUs per worker, up to 16 workers per array |

There are 12,288 rate points per full scan. Resource limits must fit your site.
The approximation policies can be set to `error` for a strict single scan.
`launch_suite.sh` deliberately resets case physics to the values below; use the
single-scan launcher for other combinations. Sample/resource overrides remain supported.

| Suite case | Change from fiducial |
|---|---|
| `legacy_p01` | None; recompute first |
| `spin_gwtc5` | GWTC-5 spin distribution |
| `spin_gaussian` | Gaussian spin, mean 0.7, sigma 0.15 |
| `age_1e6_1e10` | Cloud-age lower bound 1e6 yr |
| `legacy_all` | No transition-probability cut |
| `probability_005`, `probability_02` | Cut at 0.05 or 0.2 |
| `radius_msigma` | M–sigma radius |
| `radius_alternative` | A=0.62, B=1.711; converted with gamma_star=3/2 |
| `radius_thomas` | A=0.811965811965812, B=1.3475242706135948 and xi=3 |
| `mmax80`, `mmax50` | Upper initial mass 80 or 50 M☉ |
| `p0_03`, `p0_07` | p0=0.3 or 0.7 |

See [radius conventions](../docs/model.md#radius-xi-and-units) for the common
enclosed-mass definition. To run a subset in sequence, supply the case names.

```bash
bash cluster/launch_suite.sh radius_alternative radius_thomas
```

## Results

Raw runs: `data/output/rates/`. Packed archives:
`data/output/rates_summaries/det_run_summary_<model-and-parameter-tags>.npz`.
Packing exports project-relative paths (basenames for external files) and removes
contact emails from metadata. Scientific parameters and input hashes are retained;
the original run folders are unchanged.
Use the exact `summary_file` printed by the launcher in the rate notebook's
`SUMMARIES` mapping. `OUTPUT_DIR` and `SUMMARY_FILE` override a single scan's
paths; the suite resets them. `RUN_SUFFIX` distinguishes smoke/custom runs.
Resume checks validate metadata, including the sampler, population and tables.

Rate scans use the same `cluster/mail.conf` and environment overrides as the
cloud grid. Keep validated outputs under `data/output/` with their checksums.
