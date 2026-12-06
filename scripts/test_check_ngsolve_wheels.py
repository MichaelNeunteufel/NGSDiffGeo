"""Public wheel availability for builds targeting Linux and universal2 macOS."""

from packaging.requirements import Requirement

from check_ngsolve_wheels import missing_wheels


def test_release_matrix_waits_for_every_compatible_wheel():
    build = "cp311-* cp312-*"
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
    assert missing_wheels(files, requirement, build) == [("macOS", "cp312")]
    files.append(wheel(macos, version="6.2.2608.post412.dev0"))
    assert not missing_wheels(files, requirement, build)
