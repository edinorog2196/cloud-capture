"""Integrity checks shared by the direct and cloud-evolution Auger readers."""
from hashlib import sha256
import json
from pathlib import Path
import pickle

import pytest

import cloud_evolution as evolution
import qc_auger as auger


ROOT = Path(__file__).resolve().parents[1]
CACHE_NAME = f"qc_auger_channels_v{auger.CHANNEL_CACHE_VERSION}.pkl"
CACHE_PATH = f"data/input/cloud/{CACHE_NAME}"


def test_released_fingerprint_matches_input_manifest():
    manifest = json.loads((ROOT / "data/input/manifest.json").read_text())
    entries = [entry for entry in manifest if entry["path"] == CACHE_PATH]
    assert len(entries) == 1
    assert entries[0]["sha256"] == auger.RELEASED_CHANNEL_CACHE_SHA256


@pytest.mark.requires_data
def test_readers_verify_released_cache_copied_to_another_directory(tmp_path):
    path = tmp_path / CACHE_NAME
    path.write_bytes((ROOT / CACHE_PATH).read_bytes())
    expected = auger.load_channel_cache(path)
    assert len(expected) == 17_416
    assert all(isinstance(channel, auger.Channel) for channel in expected)
    assert evolution.load_channels(tmp_path) == expected
    assert evolution.channel_cache_sha256(tmp_path) == auger.RELEASED_CHANNEL_CACHE_SHA256

    with path.open("ab") as stream:
        stream.write(b"unexpected trailing bytes")
    with pytest.raises(ValueError, match="Auger channel cache SHA-256 mismatch"):
        auger.load_channel_cache(path)
    with pytest.raises(ValueError, match="Auger channel cache SHA-256 mismatch"):
        evolution.load_channels(tmp_path)
    with pytest.raises(ValueError, match="Auger channel cache SHA-256 mismatch"):
        evolution.channel_cache_sha256(tmp_path)


def test_custom_cache_requires_a_trusted_digest(tmp_path):
    path = tmp_path / CACHE_NAME
    channels = [auger.Channel(1, 0, 0, -.1, 0, 0, "absorption", remainder=1+2j)]
    payload = pickle.dumps(channels, protocol=2)
    path.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="Auger channel cache SHA-256 mismatch"):
        auger.load_channel_cache(path)
    with pytest.raises(ValueError, match="Auger channel cache SHA-256 mismatch"):
        evolution.load_channels(tmp_path)
    assert auger.load_channel_cache(path, expected_sha256=digest.upper()) == channels
    assert evolution.load_channels(tmp_path, expected_sha256=digest) == channels
    assert evolution.channel_cache_sha256(tmp_path, expected_sha256=digest) == digest
    path.write_bytes(pickle.dumps([]))
    with pytest.raises(ValueError, match="Auger channel cache SHA-256 mismatch"):
        evolution.load_channels(tmp_path, expected_sha256=digest)


@pytest.mark.parametrize("module", ["auger_figure3", "cloud_capture.auger_figure3",
                                    "cloud_capture.qc_auger", "qc_auger"])
@pytest.mark.parametrize("name", ["Channel", "Level"])
def test_load_restricted_channel_class_aliases(tmp_path, module, name):
    payload = pickle.GLOBAL + f"{module}\n{name}\n".encode() + pickle.STOP
    path = tmp_path / CACHE_NAME
    path.write_bytes(payload)
    assert auger.load_channel_cache(path, expected_sha256=sha256(payload).hexdigest()) is getattr(auger, name)


@pytest.mark.parametrize("payload, message", [
    (pickle.dumps(range), "Unsupported Auger channel cache global"),
    (pickle.EXT1 + b"\x01" + pickle.STOP, "Pickle extensions are forbidden"),
])
def test_allowlist_also_applies_to_custom_cache(tmp_path, payload, message):
    path = tmp_path / CACHE_NAME
    path.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    with pytest.raises(pickle.UnpicklingError, match=message):
        auger.load_channel_cache(path, expected_sha256=digest)
    with pytest.raises(pickle.UnpicklingError, match=message):
        evolution.load_channels(tmp_path, expected_sha256=digest)


def test_evolution_decodes_the_pinned_snapshot(tmp_path, monkeypatch):
    path = tmp_path / CACHE_NAME
    channels = [auger.Channel(1, 0, 0, -.1, 0, 0, "absorption")]
    payload = pickle.dumps(channels)
    path.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    original = evolution._decode_channels

    def replace_before_decode(data):
        path.write_bytes(pickle.dumps([]))
        return original(data)

    monkeypatch.setattr(evolution, "_decode_channels", replace_before_decode)
    assert evolution.load_channels(tmp_path, expected_sha256=digest) == channels
    with pytest.raises(ValueError, match="Auger channel cache SHA-256 mismatch"):
        evolution.load_channels(tmp_path, expected_sha256=digest)
