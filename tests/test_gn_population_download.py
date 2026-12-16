"""Streaming download: exact bytes, selected members, and integrity reporting."""
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location('gn_download',
    Path(__file__).resolve().parents[1]/'scripts/download_population.py')
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


def make_archive():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as archive:
        for name, content in [('unwanted.bin', b'ignore'*20),
                              ('path/keep.h5', b'posterior data'*100)]:
            item = tarfile.TarInfo(name)
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
    return gzip.compress(buffer.getvalue(), mtime=0)


def configure(monkeypatch, tmp_path, *, free_bytes=4 * 1024**3):
    # The synthetic archive tests should be independent of the host disk.
    monkeypatch.setattr(download.shutil, "disk_usage", lambda path: SimpleNamespace(free=free_bytes))
    data = make_archive()
    monkeypatch.setattr(download, 'SIZE', len(data))
    monkeypatch.setattr(download, 'MD5', hashlib.md5(data).hexdigest())
    monkeypatch.setattr(download, 'BLOCK', 73)
    monkeypatch.setattr(download, 'WORKERS', 2)
    monkeypatch.setattr(download, 'OUT', tmp_path)
    monkeypatch.setattr(download, 'TARGETS', {'keep.h5': 'selected.h5'})
    monkeypatch.setattr(download, 'fetch', lambda i: data[i*73:(i+1)*73])
    return data


def test_streaming_extraction_keeps_only_selected_member_and_verifies_md5(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, 'argv', ['download', '--verify-full-archive'])
    download.main()
    assert (tmp_path/'selected.h5').read_bytes() == b'posterior data'*100
    assert not (tmp_path/'unwanted.bin').exists()
    manifest = json.loads((tmp_path/'download_manifest.json').read_text())
    assert manifest['archive_md5_verified'] is True
    assert manifest['members'][0]['sha256'] == hashlib.sha256(b'posterior data'*100).hexdigest()


def test_wrong_archive_checksum_never_reported_as_verified(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    monkeypatch.setattr(download, 'MD5', '0'*32)
    monkeypatch.setattr(sys, 'argv', ['download', '--verify-full-archive'])
    with pytest.raises(ValueError, match='integrity check'):
        download.main()
    manifest = json.loads((tmp_path/'download_manifest.json').read_text())
    assert manifest['archive_md5_verified'] is False


def test_selective_mode_records_full_archive_checksum_unverified(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, 'argv', ['download'])
    download.main()
    manifest = json.loads((tmp_path/'download_manifest.json').read_text())
    assert manifest['complete'] is True
    assert manifest['archive_md5_verified'] is False
    assert manifest['compressed_prefix_bytes'] > 0


def test_existing_verified_members_reused_without_network(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, 'argv', ['download'])
    download.main()
    def no_network(index):
        raise AssertionError('Existing files should be reused')
    monkeypatch.setattr(download, 'fetch', no_network)
    download.main()


def test_insufficient_space_stops_before_writing_selected_member(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path, free_bytes=2 * 1024**3)
    monkeypatch.setattr(sys, 'argv', ['download'])
    with pytest.raises(OSError, match='Insufficient free disk space'):
        download.main()
    assert not (tmp_path / 'selected.h5').exists()
    assert not (tmp_path / 'selected.h5.partial').exists()
