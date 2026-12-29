"""Validate the read-only Radeon model bundle without importing PyTorch."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path("/opt/moss")
WEIGHTS = ROOT / "checkpoints"
FILES = json.loads((ROOT / "manifest.json").read_text())


def verify_file(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Wrong file length for {path.name}")
    if "lfs" in entry:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = entry["lfs"]["sha256"]
    else:
        data = path.read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        expected = entry["blobId"]
    if actual != expected:
        raise ValueError(f"Wrong file content for {path.name}")


@lru_cache(maxsize=4)
def _check_link(path, device, inode, mtime_ns):
    entry = next(e for e in FILES if e["rfilename"] == str(path.relative_to(WEIGHTS)))
    verify_file(path, entry)


def ready():
    """Probe file sizes and validate links when their targets change."""
    try:
        for entry in FILES:
            path = WEIGHTS / entry["rfilename"]
            info = path.stat()
            if info.st_size != entry["size"]:
                return False
            if path.is_symlink():
                _check_link(path, info.st_dev, info.st_ino, info.st_mtime_ns)
        return (ROOT / "wcwidth/__init__.py").is_file()
    except (OSError, ValueError):
        return False


if __name__ == "__main__":
    for entry in FILES:
        verify_file(WEIGHTS / entry["rfilename"], entry)
    if not ready():
        raise SystemExit("The linked libraries or model files are incomplete.")
    print(f"Verified {len(FILES)} model files.")
