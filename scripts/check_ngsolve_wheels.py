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


def upstream_requirement(project, name):
    build = (Requirement(value) for value in project["build-system"]["requires"])
    runtime = (Requirement(value) for value in project["project"]["dependencies"])
    (build_requirement,) = (requirement for requirement in build if requirement.name == name)
    (runtime_requirement,) = (requirement for requirement in runtime if requirement.name == name)
    if build_requirement != runtime_requirement:
        raise ValueError(f"{name}: build and runtime requirements must agree")
    return build_requirement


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


def wheel_coverage(files, requirement, versions, deployment=(10, 15), glibc_minor=28):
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

    coverage = {}
    for file in files:
        if file.get("yanked", False) is not False or not file["filename"].endswith(".whl"):
            continue
        name, version, _, tags = parse_wheel_filename(file["filename"])
        if name != requirement.name or version not in requirement.specifier:
            continue
        requires_python = SpecifierSet(file.get("requires-python") or "")
        covered = coverage.setdefault(version, set())
        for key, (python, target_tags) in targets.items():
            if python in requires_python and not tags.isdisjoint(target_tags):
                covered.add(key)
    return coverage


def common_version(coverage, targets):
    return max((version for version, covered in coverage.items() if covered == targets), default=None)


def public_wheels(name):
    request = Request(
        f"https://pypi.org/simple/{name}/",
        headers={"Accept": "application/vnd.pypi.simple.v1+json"},
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)["files"]


if __name__ == "__main__":
    project = _read_toml(Path("pyproject.toml"))
    config = project["tool"]["cibuildwheel"]
    versions = build_versions(os.environ["CIBW_BUILD"], config)
    deployment = tuple(map(int, config["macos"]["environment"]["MACOSX_DEPLOYMENT_TARGET"].split(".")))
    glibc_minor = int(config["manylinux-x86_64-image"].split("_")[2])
    for (system, tag), version in versions.items():
        print(f"{system} {tag}: CPython {version}")

    targets = set(versions)
    pinned = {}
    for name in ("ngsolve", "netgen-mesher"):
        requirement = upstream_requirement(project, name)
        coverage = wheel_coverage(public_wheels(name), requirement, versions, deployment, glibc_minor)
        selected = common_version(coverage, targets)
        if selected is None:
            print(f"Waiting for a single {requirement} version covering the full matrix.")
            for version, covered in sorted(coverage.items()):
                missing = ", ".join(f"{system} {tag}" for system, tag in sorted(targets - covered))
                print(f"{version} still needs wheels for {missing}")
        else:
            pinned[name] = f"{name}=={selected}"
            print(f"{pinned[name]} covers all {len(targets)} targets.")

    with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
        print(f"available={str(len(pinned) == 2).lower()}", file=outputs)
        print(f"requirement={pinned.get('ngsolve', '')}", file=outputs)
        print(f"netgen_requirement={pinned.get('netgen-mesher', '')}", file=outputs)
        for name, output in (("macOS", "mac_python"), ("Linux", "linux_python")):
            selected = [str(version) for (system, _), version in versions.items() if system == name]
            print(f"{output}={json.dumps(selected)}", file=outputs)
