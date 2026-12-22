"""Build the reproducible, self-contained QC and response handoff from this checkout."""
from __future__ import annotations

import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
NAME = 'cloud-capture-cluster-v5-15gyr-r5'
DESTINATION = ROOT / 'data/output'
RESPONSES = Path('data/output/responses_coulomb_v2')
# Restrict the archive to public sources even when a checkout also contains local tools.
RELEASE_FILES = {
    '.': (
        'LICENSE', 'CITATION.cff', 'README.md', 'requirements.txt', 'requirements.lock',
        'pyproject.toml',
    ),
    'scripts': (
        '__init__.py', 'cloud_evolution.py', 'cloud_grid.py', 'cloud_grid_legacy.py',
        'cloud_grid_pack.py', 'cloud_grid_recovery.py', 'cloud_grid_schedule.py',
        'cloud_legacy_dop.py', 'cloud_legacy_refine.py', 'cloud_qc.py', 'cloud_sampling.py',
        'cloud_table_plots.py', 'compute_transfer.py', 'continuum_grid.py', 'core.py',
        'cross_section.py', 'data_io.py', 'detection_scan_summary.py', 'detector_tables_scipy.py',
        'download_population.py', 'encounter_analysis.py', 'fast_rates.py', 'generate_S.py',
        'generate_enhancement.py', 'gn_model.py', 'gn_population.py', 'lvk_rates.py',
        'plot_fonts.py', 'plot_rates.py', 'qc_auger.py', 'rasskazov_reference.py', 'rate_inputs.py',
        'rate_numerics.py', 'rate_population.py', 'rate_results.py', 'run_detection_rate_task.py',
        'sample_plots.py', 'style.py',
    ),
    'scripts/encounter_api': (
        '__init__.py', 'angular.py', 'api.py', 'b2b.py', 'b2f.py', 'b2f_saddle.py', 'config.py',
        'physics.py', 'settings.py',
    ),
    'cluster': (
        'README.md', 'build_package.py', 'launch_balanced_cloud_grid.sh',
        'launch_capture_transfers.slurm', 'launch_cloud_grid.slurm',
        'launch_detection_rates.slurm', 'launch_suite.sh', 'local.env.example',
        'pack_detection_scan_summary.slurm', 'rate_inputs.sh', 'slurm_mail.sh',
        'submission_lock.sh', 'submit_capture_transfers.sh', 'submit_detection_rate_scan.sh',
    ),
    'docs': (
        'data.md', 'model.md', 'cloud_evolution_limitations.md', 'notebooks.md',
        'paper_figures.md', 'title.svg',
    ),
    'data/production': (
        'rates.sha256', 'cloud.sha256', 'responses.sha256',
    ),
}
# Both v1 and v2 have 48 files and a valid internal manifest. Pin the audited v2 set.
RESPONSE_MANIFEST_SHA256 = '799968ec698491ebc0e7021f51ab68d5a133b9b2ab6e56a61a58b1c2579adc53'


def _input_blobs():
    """Select checksummed Auger, O4, detector, spin and encounter inputs for this release."""
    manifest = Path('data/input/manifest.json')
    detector_manifest = Path('data/input/detectors/manifest.json')
    validated = {path: (ROOT/path).read_bytes() for path in (manifest, detector_manifest)}
    channels = Path('data/input/cloud/qc_auger_channels_v8.pkl')
    for entry in json.loads(validated[manifest]):
        path = Path(entry['path'])
        if not (entry['group'] == 'evolution' and path == channels) and not (
                entry['group'] == 'rates' and len(path.parts) >= 4
                and path.parts[2] in ('observations', 'detectors')):
            continue
        if path.is_absolute() or '..' in path.parts or path.parts[:2] != ('data','input'):
            raise ValueError(f'Invalid input path {path}')
        if path == channels and not (ROOT / path).exists():
            print(f'No {channels}. Package supports legacy evolution and rates from existing grids only.')
            continue
        blob = (ROOT / path).read_bytes()
        if len(blob) != entry['size'] or sha256(blob).hexdigest() != entry['sha256']:
            raise ValueError(f'Input checksum mismatch for {path}')
        validated[path] = blob
    sums = RESPONSES / 'SHA256SUMS'
    validated[sums] = (ROOT / sums).read_bytes()
    if sha256(validated[sums]).hexdigest() != RESPONSE_MANIFEST_SHA256:
        raise ValueError('Expected the audited response v2 manifest for both 211 and 322')
    names = set()
    for line in validated[sums].decode().splitlines():
        digest, name = line.split()
        if name != Path(name).name or name in names or not name.endswith('.npz'):
            raise ValueError(f'Invalid response file {name}')
        path = RESPONSES / name
        blob = (ROOT / path).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError(f'Invalid response checksum for {name}')
        names.add(name)
        validated[path] = blob
    if len(names) != 48:
        raise ValueError('Expected 32 encounter bundles and 16 enhancement tables')
    return validated


def build():
    """Write an archive with stable ordering, timestamps, permissions and SHA-256."""
    validated = _input_blobs()
    paths = set(validated)
    paths.update(Path(folder) / name for folder, names in RELEASE_FILES.items() for name in names)
    for path in paths:
        if (ROOT / path).resolve() != ROOT / path or not (ROOT / path).is_file():
            raise ValueError(f'Expected a regular release file at {path}')
    blobs = {p.as_posix(): validated[p] if p in validated else (ROOT/p).read_bytes()
             for p in sorted(paths)}
    doc = blobs['cluster/README.md'].decode()
    blobs['START_HERE.md'] = ('# Cloud capture on Slurm\n\n' + doc[doc.index('## Recompute the cloud tables'):].replace(
        '](../docs/', '](docs/')).encode()
    blobs['SHA256SUMS'] = ''.join(f'{sha256(blob).hexdigest()}  {path}\n'
                                  for path, blob in sorted(blobs.items())).encode()
    output = DESTINATION / (NAME + '.tar.gz')
    with TemporaryDirectory(dir=DESTINATION) as tmp:
        staging = Path(tmp) / output.name
        with staging.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w|') as archive:
                for name, blob in sorted(blobs.items()):
                    info = tarfile.TarInfo(NAME + '/' + name)
                    info.size = len(blob)
                    info.mode = 0o755 if name.endswith(('.sh','.slurm')) else 0o644
                    archive.addfile(info, BytesIO(blob))
        digest = sha256(staging.read_bytes()).hexdigest()
        check = Path(tmp) / (output.name + '.sha256')
        check.write_text(f'{digest}  {output.name}\n')
        staging.replace(output)
        check.replace(output.with_name(check.name))
    print(f'{digest}  {output} ({len(blobs)} files)')


if __name__ == '__main__':
    build()
