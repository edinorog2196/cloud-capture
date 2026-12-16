"""Stream the official population archive; retain selected HDF5 members only.

HTTP ranges are validated and memory is bounded. The default stops after the
selected members; --verify-full-archive also checks Zenodo's whole-file MD5
without keeping the 25 GB archive on disk.
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.request

URL = 'https://zenodo.org/records/20292639/files/popsummary_files.tar.gz'
SIZE = 25027460133
MD5 = 'd6ca03d47767d0e522f3c1647bf7e14e'
TARGETS = {
    'gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_PowerLawRedshift_magnitude_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5': 'bbh_default.h5',
    'bbh_m1q_varcut1_popsummary.h5': 'bbh_m1q_pixelpop.h5',
    'm1m2_varcut1_popsummary.h5': 'm1m2_pixelpop.h5',
}
OUT = Path(__file__).resolve().parents[1] / 'data/input/population'
BLOCK = 32 * 1024**2
WORKERS = 24
LOCK = threading.Lock()
LAST_REQUEST = 0.


def fetch(index):
    r"""Fetch one indexed compressed-archive block with retries and throttling.

    Args:
        index: Zero-based BLOCK-sized byte-range index in the pinned archive.

    Returns:
        bytes: Exactly the requested range, after HTTP range and size checks.

    Raises:
        Exception: The final download/validation failure after eight attempts."""
    global LAST_REQUEST
    start, stop = index * BLOCK, min((index + 1) * BLOCK, SIZE) - 1
    for attempt in range(8):
        try:
            with LOCK:
                delay = 1.05 - (time.monotonic() - LAST_REQUEST)
                if delay > 0:
                    time.sleep(delay)
                LAST_REQUEST = time.monotonic()
            req = urllib.request.Request(URL, headers={
                'Range': f'bytes={start}-{stop}', 'Accept-Encoding': 'identity',
                'User-Agent': 'CAPTURE-GN-population-research/1.0'})
            with urllib.request.urlopen(req, timeout=180) as response:
                expected = f'bytes {start}-{stop}/{SIZE}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError(f'Invalid range response: {response.headers.get("Content-Range")}')
                data = response.read(stop - start + 2)
                if len(data) != stop - start + 1:
                    raise ValueError('Truncated/oversized range response')
            return data
        except Exception as exc:
            if attempt == 7:
                raise
            delay = min(5 * 2**attempt, 60)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                delay = max(delay, float(exc.headers.get('Retry-After', 60)))
            print(f'RETRY block {index}: {exc}; {delay}s', flush=True)
            time.sleep(delay)


class Stream(io.RawIOBase):
    def __init__(self):
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS)
        self.nblocks = (SIZE + BLOCK - 1) // BLOCK
        self.futures = {i: self.pool.submit(fetch, i)
                        for i in range(min(WORKERS, self.nblocks))}
        self.index = 0
        self.offset = 0
        self.block = b''
        self.position = 0
        self.md5 = hashlib.md5()
        self.started = self.last_report = time.monotonic()

    def readable(self):
        r"""Report that this archive adapter supports reads."""
        return True

    def read(self, size=-1):
        r"""Read up to size compressed bytes and update progress and archive MD5.

        Negative sizes are rejected to prevent unbounded archive reads. Returns
        bytes in archive order, although blocks are fetched concurrently."""
        if size < 0:
            raise ValueError('Streaming reader requires bounded reads')
        parts = []
        while size and self.position < SIZE:
            if self.offset == len(self.block):
                self.block = self.futures.pop(self.index).result()
                next_index = self.index + WORKERS
                if next_index < self.nblocks:
                    self.futures[next_index] = self.pool.submit(fetch, next_index)
                self.index += 1
                self.offset = 0
            take = min(size, len(self.block) - self.offset)
            part = self.block[self.offset:self.offset + take]
            self.md5.update(part)
            parts.append(part)
            self.offset += take
            self.position += take
            size -= take
        now = time.monotonic()
        if now - self.last_report > 20:
            state = dict(compressed_bytes=self.position, archive_bytes=SIZE,
                         fraction=self.position / SIZE,
                         MB_s=self.position / (now-self.started) / 1e6)
            (OUT / 'download_progress.json').write_text(json.dumps(state, indent=2))
            print('PROGRESS ' + json.dumps(state), flush=True)
            self.last_report = now
        return b''.join(parts)


def main():
    r"""Download selected population HDF5 files and record hashes/provenance.

    Verified local files are reused. Full compressed-archive MD5 verification
    is performed only when --verify-full-archive is requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-full-archive', action='store_true',
                        help='Continue after the selected members to verify the archive MD5')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    saved_manifest_path = OUT / 'download_manifest.json'
    if saved_manifest_path.exists():
        previous = json.loads(saved_manifest_path.read_text())
        previous_members = {item['local']: item for item in previous.get('members', [])}
        reusable = (previous.get('url') == URL
                    and previous.get('archive_md5_expected') == MD5
                    and set(TARGETS.values()).issubset(previous_members)
                    and (not args.verify_full_archive or previous.get('archive_md5_verified')))
        if reusable:
            for name in TARGETS.values():
                path = OUT / name
                if not path.exists():
                    reusable = False
                    break
                digest = hashlib.sha256()
                with path.open('rb') as source:
                    for block in iter(lambda: source.read(8*1024**2), b''):
                        digest.update(block)
                if digest.hexdigest() != previous_members[name]['sha256']:
                    reusable = False
                    break
        if reusable:
            print('REUSED: all selected local files match their saved SHA256 checksums.', flush=True)
            return
    manifest = dict(url=URL, archive_size=SIZE, archive_md5_expected=MD5,
                    archive_md5_verified=False, members=[], all_members=[])
    saved_names = set()
    stream = Stream()
    try:
        # gzip validates its CRC and length on reaching EOF.
        with gzip.GzipFile(fileobj=stream) as uncompressed:
            with tarfile.open(fileobj=uncompressed, mode='r|', bufsize=1024**2) as archive:
                for member in archive:
                    print(f'MEMBER {member.name} ({member.size} bytes)', flush=True)
                    manifest['all_members'].append(dict(name=member.name, size=member.size))
                    name = TARGETS.get(Path(member.name).name)
                    if name is None:
                        continue
                    if name in saved_names:
                        raise ValueError(f'Duplicate selected archive basename: {member.name}')
                    if not member.isfile():
                        raise ValueError('Selected member is not a regular file')
                    if shutil.disk_usage(OUT).free < member.size + 2*1024**3:
                        raise OSError('Insufficient free disk space for selected HDF5 member')
                    dest = OUT / name
                    temp = dest.with_suffix('.h5.partial')
                    sha = hashlib.sha256()
                    written = 0
                    with archive.extractfile(member) as source, temp.open('wb') as target:
                        for data in iter(lambda: source.read(8*1024**2), b''):
                            target.write(data)
                            sha.update(data)
                            written += len(data)
                    if written != member.size:
                        raise ValueError('Truncated tar member')
                    temp.replace(dest)
                    manifest['members'].append(dict(name=member.name, local=name,
                                                    size=written, sha256=sha.hexdigest()))
                    saved_names.add(name)
                    (OUT / 'download_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
                    print(f'SAVED {dest}', flush=True)
                    if saved_names == set(TARGETS.values()) and not args.verify_full_archive:
                        manifest['compressed_prefix_bytes'] = stream.position
                        manifest['compressed_prefix_md5'] = stream.md5.hexdigest()
                        manifest['integrity_note'] = ('Exact HTTP ranges validated; individual extracted files SHA256 recorded. '
                            'Full archive MD5 not checked because download stopped after selected members.')
                        manifest['complete'] = True
                        (OUT / 'download_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
                        print('COMPLETE: all requested members saved; unused archive suffix omitted.', flush=True)
                        return
            while uncompressed.read(1024**2):
                pass
        while stream.read(1024**2):
            pass
        manifest['archive_md5_observed'] = stream.md5.hexdigest()
        if stream.position != SIZE or stream.md5.hexdigest() != MD5:
            raise ValueError('Archive integrity check failed')
        manifest['archive_md5_verified'] = True
        (OUT / 'download_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if saved_names != set(TARGETS.values()):
            raise ValueError('Missing target members; inspect archive inventory')
        print('COMPLETE: archive checksum verified; all requested members saved.', flush=True)
    finally:
        stream.pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    main()
