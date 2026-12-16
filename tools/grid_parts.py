"""Split or restore the two-level production grid for GitHub Releases."""

import argparse
import hashlib
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD = ROOT / "data/output/qc_rebuild_v5_15gyr_faec35e/download"
PART_BYTES = 1900 * 1024**2
BLOCK = 4 * 1024**2


def _needs_install(staged, target):
    """Check both paths for conflicts before installing either file."""
    if not target.exists() and not target.is_symlink():
        return True
    if target.is_file() and not target.is_symlink():
        with staged.open("rb") as a, target.open("rb") as b:
            if hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest():
                return False
    raise FileExistsError(f"Refusing to replace {target}")


def transfer(action, source, destination, name, expected):
    """Stream a two-part transfer, checking the complete grid before publication."""
    parts = [name + suffix for suffix in (".part01", ".part02")]
    destination.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)
        if action == "split":
            grid = source / name
            if not PART_BYTES < grid.stat().st_size <= 2 * PART_BYTES:
                raise ValueError(f"Expected a two-part grid: {grid}")
            with grid.open("rb") as incoming:
                for part in parts:
                    with (stage / part).open("xb") as out:
                        remaining = PART_BYTES
                        while remaining and (chunk := incoming.read(min(remaining, BLOCK))):
                            digest.update(chunk)
                            out.write(chunk)
                            remaining -= len(chunk)
            output = parts
        elif action == "join":
            with (stage / name).open("xb") as out:
                for i, part in enumerate(parts):
                    path = source / part
                    size = path.stat().st_size
                    if not 0 < size <= PART_BYTES or (i == 0 and size != PART_BYTES):
                        raise ValueError(f"Wrong part size: {path}")
                    with path.open("rb") as incoming:
                        while chunk := incoming.read(BLOCK):
                            digest.update(chunk)
                            out.write(chunk)
            sidecar = name + ".sha256"
            (stage / sidecar).write_text(f"{expected}  {name}\n", encoding="ascii")
            output = [sidecar, name]
        else:
            raise ValueError(action)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        missing = [f for f in output if _needs_install(stage / f, destination / f)]
        for filename in missing:
            (destination / filename).hardlink_to(stage / filename)


def main():
    """Use the grid checksum in this checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("join", "split"))
    parser.add_argument("assets", type=Path, help="Directory containing the GitHub assets")
    parser.add_argument("--grids", type=Path, default=DOWNLOAD, help="Directory for the complete NPZ files")
    args = parser.parse_args()
    paths = (args.assets, args.grids) if args.action == "join" else (args.grids, args.assets)
    for line in (ROOT / "data/production/cloud.sha256").read_text().splitlines():
        expected, name = line.split()
        transfer(args.action, *paths, name, expected)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
