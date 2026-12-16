"""Generate or check the public source inventory from the release checkout."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/source_manifest.json"
PATTERNS = (
    ".gitignore", "CITATION.cff", "LICENSE", "README.md", "pyproject.toml",
    "requirements*.txt", "requirements*.lock",
    "scripts/**/*.py", "tools/*.py", "tests/**/*.py",
    "cluster/*.slurm", "cluster/*.sh", "cluster/*.py", "cluster/local.env.example",
    "cluster/README.md", "docs/*.md", "docs/title.svg", "examples/README.md",
    "notebooks/*.ipynb", "examples/*.ipynb",
    "data/input/manifest.json", "data/input/bundles.json", "data/input/detectors/manifest.json",
    "data/input/population/*.json",
    "data/production/*.sha256", "data/historical/*.sha256",
)


def inventory(root: Path) -> list[dict[str, str]]:
    """Hash source bytes, excluding private settings, data and generated files."""
    paths = {path.relative_to(root) for pattern in PATTERNS for path in root.glob(pattern)}
    entries = []
    for path in sorted(paths):
        if any(p.startswith(".") or p == "__pycache__" for p in path.parts[:-1]):
            continue
        source = root / path
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Expected a regular source file at {path}")
        entries.append({"path": path.as_posix(),
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    return entries


def main() -> None:
    """Refresh the inventory or fail with the changed paths in check mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only report discrepancies")
    args = parser.parse_args()
    entries = inventory(ROOT)
    if args.check:
        saved = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
        if saved != entries:
            old = {row["path"]: row for row in saved}
            new = {row["path"]: row for row in entries}
            changed = sorted(p for p in old.keys() | new.keys() if old.get(p) != new.get(p))
            detail = ", ".join(changed) or "duplicate or out-of-order entries"
            raise SystemExit(f"Source manifest needs updating ({detail})")
    else:
        MANIFEST.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"{'Verified' if args.check else 'Recorded'} {len(entries)} source files")


if __name__ == "__main__":
    main()
