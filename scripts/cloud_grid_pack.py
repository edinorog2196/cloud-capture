"""Bounded I/O for notebook-layout QC archives. HDF5 stays on the caller thread."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import h5py
import numpy as np

# A production shard is usually only a few MiB. Custom grids can be much larger.
_IMAGE_LIMIT = 64 * 1024**2
_BLOCK_BYTES = 8 * 1024**2
_EXTRA_RAM = 64 * 1024**2


@contextmanager
def open_shard(path, file_sha256):
    """Hash the exact image decoded by HDF5, with a bounded large-file fallback."""
    if path.stat().st_size <= _IMAGE_LIMIT:
        image = path.read_bytes()
        digest = sha256(image).hexdigest()
        source = BytesIO(image)
    else:
        digest = file_sha256(path)
        source = path
    with h5py.File(source, 'r') as saved:
        yield saved, digest


def blocks(saved):
    """Read each dataset once per block, including variable-length extra knots."""
    curves = saved['results']
    row_bytes = curves.dtype.itemsize * curves.shape[1] * curves.shape[2]
    count = min(256, max(1, _BLOCK_BYTES // row_bytes))
    names = ['status', 'valid_output_count', 'results', 'nfev', 'njev', 'runtime_s',
             'warning_count', 'warnings', 'message']
    if 'backend' in saved:
        names.extend(('backend', 'retried'))
    names.extend(key for key in ('row_sha256', 'extra') if key in saved)
    columns = {name: saved[name] for name in names}
    for name, column in columns.items():
        if name != 'results' and column.shape != (len(curves),):
            raise ValueError(f'Invalid {name} column in checkpoint')
    for name in ('warnings', 'message', 'backend'):
        if name in columns:
            columns[name] = columns[name].asstr()
    for start in range(0, len(curves), count):
        yield start, {key: column[start:start+count] for key, column in columns.items()}


def _scratch_dir(staging):
    # Keep the archive on the destination filesystem for atomic publication.
    # Only the adaptive samples can spill to node-local storage.
    explicit = os.getenv('QC_PACK_TMPDIR')
    if explicit:
        if not Path(explicit).is_dir():
            raise NotADirectoryError(explicit)
        return explicit
    local = os.getenv('SLURM_TMPDIR')
    return local if local and os.path.isdir(local) and os.access(local, os.W_OK) else staging


@contextmanager
def _member(archive, name, shape):
    with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
        np.lib.format.write_array_header_1_0(stream, dict(
            descr=np.dtype('f8').str, fortran_order=False, shape=shape))
        yield stream


def write_archive(destination, shape, metadata, stream_rows, verify):
    """Overlap HDF5 reads with a single ordered ZIP writer and bound queued data.

    Only the extras have an unknown final shape. Spool those alone, stream the
    main array directly into ZIP64, and publish only after the final source audit.
    """
    total, nt, _ = shape
    model = str(metadata['cloud_model'])
    with tempfile.TemporaryDirectory(prefix='qc_pack_', dir=destination.parent) as staging:
        temporary = Path(staging) / 'grid.npz'
        with (tempfile.SpooledTemporaryFile(max_size=_EXTRA_RAM, dir=_scratch_dir(staging)) as extra,
              zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                              compresslevel=1, allowZip64=True) as archive):
            # Close the executor before its member, even on a producer failure.
            with (_member(archive, 'results', shape) as member,
                  ThreadPoolExecutor(max_workers=1) as writer):
                pending = None
                rows = 0
                milestone = 0
                for block in stream_rows(extra):
                    if (block.ndim != 3 or block.shape[1:] != (nt, 4)
                            or block.dtype != np.dtype('f8') or not block.flags.c_contiguous):
                        raise ValueError('Invalid results block')
                    if pending is not None:
                        pending.result()
                    pending = writer.submit(member.write, block)
                    rows += len(block)
                    if rows * 20 // total > milestone:
                        milestone = rows * 20 // total
                        print(f'QC pack {model} verified {rows}/{total} rows ({rows/total:.1%})', flush=True)
                if pending is not None:
                    pending.result()
                if rows != total:
                    raise ValueError(f'Packed {rows} rows, expected {total}')
            print(f'QC pack {model} writing metadata and adaptive samples', flush=True)
            for name, value in metadata.items():
                with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
            if 'extra_offsets' in metadata:
                count = int(metadata['extra_offsets'][-1])
                if extra.tell() != count * 5 * np.dtype('f8').itemsize:
                    raise ValueError('Unexpected adaptive sample size')
                extra.seek(0)
                with _member(archive, 'extra', (count, 5)) as member:
                    shutil.copyfileobj(extra, member, length=1024**2)
        print(f'QC pack {model} verifying source hashes', flush=True)
        verify()
        destination.hardlink_to(temporary)
    return destination
