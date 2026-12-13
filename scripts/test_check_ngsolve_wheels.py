"""Public wheel availability for builds targeting Linux and universal2 macOS."""

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from check_ngsolve_wheels import missing_wheels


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
    assert missing_wheels(files, requirement, versions) == [("macOS", "cp312")]
    files.append(wheel(macos, version="6.2.2608.post412.dev0"))
    assert not missing_wheels(files, requirement, versions)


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
    assert missing_wheels(files, Requirement("ngsolve>=6.2.2608"), versions) == expected


def test_preflight_rejects_mismatched_interpreter_and_abi():
    with pytest.raises(ValueError, match="does not match cp312"):
        missing_wheels([], Requirement("ngsolve"), {("Linux", "cp312"): Version("3.13.1")})
