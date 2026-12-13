"""Check the add-on's build and runtime requirements against the public wheel matrix."""

from configparser import ConfigParser
from importlib.resources import files as package_files
import json
import os
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import cpython_tags, mac_platforms
from packaging.utils import parse_wheel_filename
from packaging.version import Version


def _read_toml(path):
    try:
        from tomllib import loads
    except ModuleNotFoundError:
        from tomli import loads
    return loads(path.read_text())


def ngsolve_requirement():
    project = _read_toml(Path("pyproject.toml"))
    specifier = SpecifierSet()
    for dependencies in (project["project"]["dependencies"], project["build-system"]["requires"]):
        (requirement,) = (r for r in map(Requirement, dependencies) if r.name == "ngsolve")
        specifier &= requirement.specifier
    return Requirement(f"ngsolve{specifier}")


def build_versions(build, config):
    """Read interpreter builds from the same pinned cibuildwheel used by CI."""
    resources = package_files("cibuildwheel").joinpath("resources")
    platforms = _read_toml(resources.joinpath("build-platforms.toml"))
    images = ConfigParser()
    images.read_string(resources.joinpath("pinned_docker_images.cfg").read_text())
    image = config["manylinux-x86_64-image"]
    image = images["x86_64"].get(image, image)
    versions = {}
    for selector in build.split():
        tag = selector.removesuffix("-*")
        linux = next(
            row for row in platforms["linux"]["python_configurations"]
            if row["identifier"] == f"{tag}-manylinux_x86_64"
        )
        mac = next(
            row for row in platforms["macos"]["python_configurations"]
            if row["identifier"] == f"{tag}-macosx_universal2"
        )
        linux_version = subprocess.check_output(
            ["docker", "run", "--rm", "--platform", "linux/amd64", image,
             f"{linux['path_str']}/bin/python", "-c",
             "import platform; print(platform.python_version())"],
            text=True,
        ).strip()
        versions["Linux", tag] = Version(linux_version)
        # Universal2 installers are published under the exact CPython release.
        versions["macOS", tag] = Version(mac["url"].split("/")[-2])
    return versions


def missing_wheels(files, requirement, versions, deployment=(10, 15), glibc_minor=28):
    linux = [f"manylinux_2_{minor}_x86_64" for minor in range(5, glibc_minor + 1)]
    linux += ["manylinux1_x86_64", "manylinux2010_x86_64", "manylinux2014_x86_64"]
    mac = [p for p in mac_platforms(deployment, "x86_64") if p.endswith("_universal2")]
    targets = {}
    for (name, tag), version in versions.items():
        python = version.major, version.minor
        if tag != f"cp{python[0]}{python[1]}":
            raise ValueError(f"{name}: {version} does not match {tag}")
        tags = set(cpython_tags(python, [tag], {"Linux": linux, "macOS": mac}[name]))
        targets[name, tag] = version, tags

    for file in files:
        if file.get("yanked", False) is not False or not file["filename"].endswith(".whl"):
            continue
        _, version, _, tags = parse_wheel_filename(file["filename"])
        if version not in requirement.specifier:
            continue
        requires_python = SpecifierSet(file.get("requires-python") or "")
        for key, (python, target_tags) in list(targets.items()):
            if python in requires_python and not tags.isdisjoint(target_tags):
                del targets[key]
    return sorted(targets)


if __name__ == "__main__":
    requirement = ngsolve_requirement()
    request = Request(
        "https://pypi.org/simple/ngsolve/",
        headers={"Accept": "application/vnd.pypi.simple.v1+json"},
    )
    with urlopen(request, timeout=30) as response:
        files = json.load(response)["files"]
    config = _read_toml(Path("pyproject.toml"))["tool"]["cibuildwheel"]
    versions = build_versions(os.environ["CIBW_BUILD"], config)
    deployment = tuple(map(int, config["macos"]["environment"]["MACOSX_DEPLOYMENT_TARGET"].split(".")))
    glibc_minor = int(config["manylinux-x86_64-image"].split("_")[2])
    for (system, tag), version in versions.items():
        print(f"{system} {tag}: CPython {version}")
    missing = missing_wheels(files, requirement, versions, deployment, glibc_minor)
    if missing:
        targets = ", ".join(f"{os_name} {tag}" for os_name, tag in missing)
        print(f"Waiting for {requirement} wheels for {targets}")
    else:
        print(f"Public wheels cover all targets for {requirement}.")
    with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
        print(f"available={str(not missing).lower()}", file=outputs)
        print(f"requirement={requirement}", file=outputs)
        for name, output in (("macOS", "mac_python"), ("Linux", "linux_python")):
            selected = [str(version) for (system, _), version in versions.items() if system == name]
            print(f"{output}={json.dumps(selected)}", file=outputs)
