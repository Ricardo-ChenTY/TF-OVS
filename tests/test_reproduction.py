"""Exercise the publication cache, relocated runtimes and table checks on CPU."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import fetch_reproduction_inputs as inputs
from reproduce_e4 import prepare, relocate
from reproduce_published_statistics import compare


def test_relocation_longest_component_prefix(tmp_path):
    mapping = {'/old': str(tmp_path / 'general'), '/old/data': str(tmp_path / 'dataset')}
    assert relocate('/old/data/a.png', mapping) == tmp_path / 'dataset/a.png'
    assert relocate('/old/database/a.png', mapping) == tmp_path / 'general/database/a.png'


def test_relocation_refuses_hidden_old_path(tmp_path):
    with pytest.raises(ValueError, match='No path mapping'):
        relocate('/old-other/a.png', {'/old': str(tmp_path)})


def test_statistics_comparison_refuses_missing_row():
    with pytest.raises(ValueError):
        compare([dict(method='a', value=1)], [], ['method'], ['value'])


def test_statistics_comparison_refuses_changed_number():
    with pytest.raises(ValueError, match='mismatch'):
        compare([dict(method='a', value=1.0001)], [dict(method='a', value='1')], ['method'], ['value'])


def test_release_inputs_are_verified_and_cached(tmp_path, monkeypatch):
    bundle = tmp_path / "inputs.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr("evidence/record.txt", "published")
    cache = tmp_path / "cache" / "inputs"
    monkeypatch.setattr(inputs, "CACHE", cache)
    monkeypatch.setattr(inputs, "ASSET_URL", bundle.as_uri())
    monkeypatch.setattr(inputs, "ARCHIVE_SHA256", hashlib.sha256(bundle.read_bytes()).hexdigest())
    with pytest.raises(FileNotFoundError, match="fetch_reproduction_inputs"):
        inputs.inputs_directory()
    damaged = tmp_path / "incomplete.zip"
    damaged.write_bytes(bundle.read_bytes()[:10])
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.fetch_inputs(damaged)
    assert not cache.exists()
    assert (inputs.fetch_inputs() / "evidence/record.txt").read_text() == "published"
    bundle.unlink()
    assert inputs.fetch_inputs() == cache


def test_e4_preparation_can_retry_and_hashes_final_paths(tmp_path, monkeypatch):
    artifacts = tmp_path / "cache/artifacts"
    artifacts.mkdir(parents=True)
    monkeypatch.setattr(inputs, "CACHE", artifacts.parent)
    worker = b"# synthetic worker\n"
    weight = b"synthetic weight"
    def digest(value):
        return hashlib.sha256(value).hexdigest()

    members = {
        "code/worker.py": worker,
        "source_sha256.json": json.dumps({"/old/runs/one/code/worker.py": digest(worker),
                                          "/old/weight": digest(weight)}).encode(),
        "protocol.json": b'{"methods": ["example"], "datasets": {}}',
    }
    for name, files in [("proposal_e4_expanded_protocol_20261015.tar.gz", members),
                        ("e4_expanded_results_20261016.tar.gz", {})]:
        path = artifacts / name
        with tarfile.open(path, "w:gz") as archive:
            for filename, data in files.items():
                member = tarfile.TarInfo("fixture/" + filename)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        (artifacts / (name + ".sha256")).write_text(digest(path.read_bytes()) + "  " + name)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"path_map": {"/old": str(tmp_path)}}))
    run = tmp_path / "new-run"
    args = SimpleNamespace(group="proposal", config=config, run=run)
    with pytest.raises(FileNotFoundError):
        prepare(args)
    assert not run.exists()
    (tmp_path / "weight").write_bytes(weight)
    prepare(args)
    recorded = json.loads((run / "source_sha256.json").read_text())
    assert recorded[str(run / "code/worker.py")] == digest(worker)
    for path, expected in recorded.items():
        assert digest(Path(path).read_bytes()) == expected
