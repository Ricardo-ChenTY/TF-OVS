"""Download and verify the published TF-OVS measurement records and E4 protocols."""

import argparse
import errno
import hashlib
import tempfile
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ASSET_URL = (
    "https://github.com/Ricardo-ChenTY/TF-OVS/releases/download/"
    "v1.0.0/tf-ovs-reproduction-inputs-v1.zip"
)
ARCHIVE_SHA256 = "0ffe853b8e1f6f15eab0c15cbe35e34d601448c96f50652b107b7de1984a01f3"
CACHE = ROOT / ".cache" / "tf-ovs" / ARCHIVE_SHA256


def fetch_inputs(archive_path: Path | None = None) -> Path:
    if CACHE.is_dir():
        return CACHE
    if archive_path is None:
        with urlopen(ASSET_URL, timeout=60) as response:
            data = response.read()
    else:
        data = archive_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The reproduction ZIP does not match the published SHA-256.")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as tmp:
        staged = Path(tmp) / "inputs"
        with ZipFile(BytesIO(data)) as archive:
            archive.extractall(staged)
        try:
            staged.rename(CACHE)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not CACHE.is_dir():
                raise
    return CACHE


def inputs_directory():
    if not CACHE.is_dir():
        raise FileNotFoundError("Run 'python scripts/fetch_reproduction_inputs.py' to restore the published inputs.")
    return CACHE


def checked_archive(name):
    path = inputs_directory() / "artifacts" / name
    expected = path.with_name(name + ".sha256").read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Archive checksum mismatch: {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded release ZIP")
    print(fetch_inputs(parser.parse_args().archive))
