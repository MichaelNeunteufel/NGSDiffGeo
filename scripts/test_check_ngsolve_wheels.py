"""Public wheel availability for builds targeting Linux and universal2 macOS."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from check_ngsolve_wheels import _read_toml, common_version, upstream_requirement, wheel_coverage


def test_release_matrix_waits_for_every_compatible_wheel():
    versions = {
        (system, tag): Version(version)
        for system in ("Linux", "macOS")
        for tag, version in (("cp311", "3.11.9"), ("cp312", "3.12.10"))
    }
    requirement = Requirement("ngsolve>=6.2.2608.post412.dev0")
    linux = "manylinux_2_28_x86_64"
    macos = "macosx_10_15_universal2"

    def wheel(platform, python="cp312", version="6.2.2610", **metadata):
        return {"filename": f"ngsolve-{version}-{python}-{python}-{platform}.whl", **metadata}

    files = [
        wheel(linux, "cp311"), wheel(macos, "cp311"), wheel(linux),
        wheel("macosx_10_15_x86_64"), wheel("macosx_11_0_arm64"),
        wheel(macos, version="6.2.2608.post325.dev0"),
        wheel(macos, yanked=""), wheel(macos, **{"requires-python": ">=3.13"}),
        {"filename": "ngsolve-6.2.2610.tar.gz"},
    ]
    older = Version("6.2.2608.post412.dev0")
    newer = Version("6.2.2610")
    targets = set(versions)
    coverage = wheel_coverage(files, requirement, versions)
    assert targets - coverage[newer] == {("macOS", "cp312")}
    files.append(wheel(macos, version=str(older)))
    coverage = wheel_coverage(files, requirement, versions)
    assert coverage[older] | coverage[newer] == targets
    assert common_version(coverage, targets) is None
    files.append(wheel(macos))
    assert common_version(wheel_coverage(files, requirement, versions), targets) == newer


@pytest.mark.parametrize(
    "bound, expected",
    [
        (">=3.12.1", [("macOS", "cp312")]),
        ("<3.12.1", [("Linux", "cp312")]),
        ("==3.12.0", [("Linux", "cp312")]),
    ],
)
def test_requires_python_uses_each_build_patch(bound, expected):
    versions = {("Linux", "cp312"): Version("3.12.10"), ("macOS", "cp312"): Version("3.12.0")}
    files = [
        {"filename": f"ngsolve-6.2.2610-cp312-cp312-{platform}.whl", "requires-python": bound}
        for platform in ("manylinux_2_28_x86_64", "macosx_10_15_universal2")
    ]
    coverage = wheel_coverage(files, Requirement("ngsolve>=6.2.2608"), versions)
    assert sorted(set(versions) - coverage[Version("6.2.2610")]) == expected


def test_preflight_rejects_mismatched_interpreter_and_abi():
    with pytest.raises(ValueError, match="does not match cp312"):
        wheel_coverage([], Requirement("ngsolve"), {("Linux", "cp312"): Version("3.13.1")})


def test_abi3_wheel_respects_index_python_bounds():
    versions = {
        ("Linux", "cp311"): Version("3.11.15"),
        ("Linux", "cp312"): Version("3.12.13"),
        ("Linux", "cp313"): Version("3.13.12"),
    }
    version = Version("6.2.2608.post153.dev0")
    requirement = Requirement(f"netgen-mesher=={version}")
    wheel = {
        "filename": f"netgen_mesher-{version}-cp312-abi3-manylinux_2_28_x86_64.whl",
        "requires-python": ">=3.10",
    }
    assert wheel_coverage([wheel], requirement, versions)[version] == {
        ("Linux", "cp312"), ("Linux", "cp313"),
    }

    wheel["requires-python"] = ">=3.14,<3.15"
    assert wheel_coverage([wheel], requirement, versions)[version] == set()


def test_package_build_and_runtime_use_the_same_nanobind_pair():
    project = _read_toml(Path(__file__).resolve().parents[1] / "pyproject.toml")
    ngsolve = upstream_requirement(project, "ngsolve")
    assert ngsolve.specifier == "==6.2.2608.post508.dev0"
    assert Version("6.2.2608.post523.dev0") not in ngsolve.specifier
    assert upstream_requirement(project, "netgen-mesher").specifier == "==6.2.2608.post150.dev0"
