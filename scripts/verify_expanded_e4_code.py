"""Compare the public E4 runtime sources with both published protocol archives."""

import hashlib
import json
import tarfile
from pathlib import Path

from fetch_reproduction_inputs import checked_archive

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = (
    "proposal_e4_expanded_protocol_20261015.tar.gz",
    "corrclip_e4_expanded_protocol_20261015.tar.gz",
)


def main():
    matched = set()
    archives = {}
    for name in ARCHIVES:
        path = checked_archive(name)
        archives[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with tarfile.open(path) as archive:
            for member in archive:
                if not member.isfile() or "/code/" not in member.name:
                    continue
                relative = member.name.split("/code/", 1)[1]
                if not (relative.endswith(".py") or relative == "python_e4"):
                    continue
                target = relative if relative.startswith("src/") else "scripts/" + relative
                if (ROOT / target).read_bytes() != archive.extractfile(member).read():
                    raise ValueError(f"Source differs from the published E4 runtime: {target}")
                matched.add(target)
    if len(matched) != 36:
        raise ValueError(f"Expected 36 runtime files, found {len(matched)}")
    print(json.dumps(dict(status="passed", published_runtime_files=len(matched), archives=archives), indent=2))


if __name__ == "__main__":
    main()
