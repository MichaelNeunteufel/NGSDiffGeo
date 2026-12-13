"""Source identity in a checkout, a standalone archive and a nested archive."""

import hashlib
import shutil
import subprocess

import pytest

from benchmarks import benchmark_common


def test_archive_provenance_never_uses_an_enclosing_git_repository(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    archive = checkout / "archive"
    for root in (checkout, archive):
        (root / "benchmarks").mkdir(parents=True)
        (root / "CMakeLists.txt").write_text("project(Example)\n")

    with monkeypatch.context() as context:
        context.setattr(benchmark_common, "__file__", str(archive / "benchmarks/benchmark_common.py"))
        standalone = benchmark_common._repository_identity()
    assert standalone["revision"] is None
    assert standalone["source_manifest"]["has_changes"] is None

    git = shutil.which("git")
    if git is None:
        pytest.skip("Git is required for checkout provenance")
    command = [git, "-C", str(checkout)]
    subprocess.run([*command, "init", "--quiet"], check=True)
    subprocess.run([*command, "add", "CMakeLists.txt"], check=True)
    subprocess.run(
        [*command, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "commit", "--quiet", "-m", "Provenance fixture"],
        check=True,
    )
    revision = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()

    monkeypatch.setattr(benchmark_common, "__file__", str(archive / "benchmarks/benchmark_common.py"))
    assert benchmark_common._repository_identity() == standalone

    monkeypatch.setattr(benchmark_common, "__file__", str(checkout / "benchmarks/benchmark_common.py"))
    tracked = benchmark_common._repository_identity()
    assert tracked["revision"] == revision
    assert tracked["tracked_changes"] is False
    assert tracked["tracked_diff_sha256"] == hashlib.sha256(b"").hexdigest()
    assert tracked["source_manifest"]["has_changes"] is False
    assert tracked["source_manifest"]["sha256"] == standalone["source_manifest"]["sha256"]

    (checkout / "CMakeLists.txt").write_text("project(Modified)\n")
    modified = benchmark_common._repository_identity()
    assert modified["tracked_changes"] is True
    assert modified["tracked_diff_sha256"] != tracked["tracked_diff_sha256"]
    assert modified["source_manifest"]["sha256"] != tracked["source_manifest"]["sha256"]
    assert modified["source_manifest"]["has_changes"] is True
