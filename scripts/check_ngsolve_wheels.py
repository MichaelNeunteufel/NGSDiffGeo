"""Check the add-on's build and runtime requirements against the public wheel matrix."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import cpython_tags, mac_platforms
from packaging.utils import parse_wheel_filename


def ngsolve_requirement():
    import tomllib

    project = tomllib.loads(Path("pyproject.toml").read_text())
    specifier = SpecifierSet()
    for dependencies in (project["project"]["dependencies"], project["build-system"]["requires"]):
        (requirement,) = (r for r in map(Requirement, dependencies) if r.name == "ngsolve")
        specifier &= requirement.specifier
    return Requirement(f"ngsolve{specifier}")


def missing_wheels(files, requirement, build):
    # Match the manylinux_2_28 x86-64 image and the universal2 macOS 10.15 build.
    linux = [f"manylinux_2_{minor}_x86_64" for minor in range(5, 29)]
    linux += ["manylinux1_x86_64", "manylinux2010_x86_64", "manylinux2014_x86_64"]
    mac = [p for p in mac_platforms((10, 15), "x86_64") if p.endswith("_universal2")]
    targets = {}
    for selector in build.split():
        tag = selector.removesuffix("-*")
        python = int(tag[2]), int(tag[3:])
        for name, platforms in (("Linux", linux), ("macOS", mac)):
            tags = set(cpython_tags(python, [tag], platforms))
            targets[name, tag] = (f"{python[0]}.{python[1]}", tags)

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
    missing = missing_wheels(files, requirement, os.environ["CIBW_BUILD"])
    if missing:
        targets = ", ".join(f"{os_name} {tag}" for os_name, tag in missing)
        print(f"Waiting for {requirement} wheels for {targets}")
    else:
        print(f"Public wheels cover all targets for {requirement}.")
    with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
        print(f"available={str(not missing).lower()}", file=outputs)
        print(f"requirement={requirement}", file=outputs)
