"""Inspect wheel identity and run the installed add-on on the active interpreter."""

import argparse
import ast
import ctypes
from email.parser import Parser
from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.tags import parse_tag, sys_tags
from packaging.utils import parse_wheel_filename


EXTENSION = "ngsdiffgeo/ngsdiffgeo.so"
UPSTREAM_LIBRARY = re.compile(
    r"^(lib(?:ng(?:solve|core|comp|fem|std|bla|la|bem|sbem|sfmm|lib|gui)|netgen|nanobind))[.-]"
)

UPSTREAM_PACKAGES = ("ngsolve", "netgen-mesher")
MPI_LIBRARY = re.compile(r"^(?:lib(?:mpi|mpich|open-rte|open-pal)|mpi\.)", re.I)


def inspect_macho(path, arch, *, addon):
    commands = subprocess.check_output(["otool", "-arch", arch, "-l", path], text=True)
    (minimum,) = re.findall(
        r"cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (?:macos|1)\s+minos ([\d.]+)"
        r"|cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version ([\d.]+)",
        commands, re.I,
    )
    deployment = tuple(map(int, (minimum[0] or minimum[1]).split(".")))
    loader_paths = re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (.+?) \(offset", commands)
    dependencies = re.findall(
        r"cmd LC_(?:LOAD_(?:WEAK_)?DYLIB|REEXPORT_DYLIB|LOAD_UPWARD_DYLIB)\s+"
        r"cmdsize \d+\s+name (.+?) \(offset",
        commands,
    )
    if addon:
        assert all(
            entry.startswith(("@loader_path", "@executable_path", "/usr/lib/", "/System/Library/"))
            for entry in loader_paths
        ), (path, loader_paths)
    assert all(
        entry.startswith(("@loader_path/", "@rpath/", "@executable_path/", "/usr/lib/", "/System/Library/"))
        for entry in dependencies
    ), (path, dependencies)
    print(f"Mach-O {arch} {path}: macOS {'.'.join(map(str, deployment))}; LC_RPATH {loader_paths}", flush=True)
    for dependency in dependencies:
        print(f"  loads {dependency}", flush=True)
    return deployment, dependencies


def inspect_wheel(path, target):
    _, _, _, filename_tags = parse_wheel_filename(path.name)
    with ZipFile(path) as wheel:
        assert wheel.testzip() is None, path
        (metadata,) = [name for name in wheel.namelist() if name.endswith(".dist-info/WHEEL")]
        tags = Parser().parsestr(wheel.read(metadata).decode()).get_all("Tag")
        assert filename_tags == set().union(*(parse_tag(tag) for tag in tags)), (path, tags)
        binaries = [name for name in wheel.namelist() if re.search(r"\.(so|dylib)(\.|$)", name)]
        assert binaries == [EXTENSION], binaries
        stub = "ngsdiffgeo/ngsdiffgeo.pyi"
        ast.parse(wheel.read(stub), filename=stub)
        for name in wheel.namelist():
            assert not ({".research", "AGENTS.md"} & set(Path(name).parts)), name
        print(path.name, tags, flush=True)
        with tempfile.TemporaryDirectory() as output:
            binary = Path(wheel.extract(EXTENSION, output))
            if target == "linux":
                assert {tag.platform for tag in filename_tags} == {"manylinux_2_28_x86_64"}
                header = subprocess.check_output(["readelf", "-h", binary], text=True)
                assert "Advanced Micro Devices X86-64" in header, header
                dynamic = subprocess.check_output(["readelf", "-d", "--version-info", binary], text=True)
                loader_paths = re.findall(r"(?:RUNPATH|RPATH).*?\[(.*?)\]", dynamic)
                assert all(
                    entry.startswith(("$ORIGIN", "${ORIGIN}"))
                    for paths in loader_paths
                    for entry in paths.split(":")
                ), loader_paths
                assert not any("/" in name for name in re.findall(r"Shared library: \[(.*?)\]", dynamic))
                print(dynamic, flush=True)
            else:
                architectures = subprocess.check_output(["lipo", "-archs", binary], text=True).split()
                expected = {"arm64", "x86_64"} if target == "universal2" else {target}
                assert set(architectures) == expected, architectures
                for arch in sorted(expected):
                    deployment, _ = inspect_macho(binary, arch, addon=True)
                    for tag in filename_tags:
                        match = re.fullmatch(r"macosx_(\d+)_(\d+)_" + target, tag.platform)
                        assert match, tag
                        floor = tuple(map(int, match.groups()))
                        if target == "universal2":
                            assert floor == (10, 15), tag
                        if arch == "arm64":
                            floor = max(floor, (11, 0))
                        assert deployment <= floor, (arch, deployment, tag)


def loaded_libraries():
    if sys.platform == "linux":
        paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "/" in line}
    else:
        dyld = ctypes.CDLL(None)
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        paths = {
            os.fsdecode(dyld._dyld_get_image_name(index))
            for index in range(dyld._dyld_image_count())
        }
    return {Path(path).resolve() for path in paths}


def inspect_macos_runtime(arch, loaded, package, upstream_distributions):
    # dyld reports the actual paths after native execution. Inspect the active slice of
    # every loaded native image owned by the upstream wheels, including OpenCASCADE.
    upstream_files = {
        Path(dist.locate_file(file)).resolve()
        for dist in [*upstream_distributions, distribution("netgen-occt")]
        for file in dist.files
    }
    extension = Path(package.locate_file(EXTENSION)).resolve()
    assert extension in loaded, (extension, loaded)
    mpi_loaded = sorted(path for path in loaded if MPI_LIBRARY.match(path.name))
    assert set(mpi_loaded) <= upstream_files, mpi_loaded
    deployment_floors = []
    mpi_references = set()
    for path in sorted((loaded & upstream_files) | {extension}):
        deployment, dependencies = inspect_macho(path, arch, addon=path == extension)
        deployment_floors.append(deployment)
        mpi_references.update(name for name in dependencies if MPI_LIBRARY.match(Path(name).name))
        print(f"dyld loaded {path}", flush=True)
    print(f"Maximum add-on/SDK deployment target: {max(deployment_floors)}", flush=True)
    print(f"MPI load commands: {sorted(mpi_references)}; loaded MPI images: {mpi_loaded}", flush=True)


def smoke_runtime(arch, upstream_prefix, source):
    actual_arch = platform.machine()
    if arch:
        assert actual_arch == arch, (actual_arch, arch)
    if sys.platform == "linux":
        lib = Path(sys.prefix) / "lib"
        loader_paths = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if (lib / "libmkl_rt.so.2").is_file() and str(lib) not in loader_paths:
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib), *filter(None, loader_paths)])
            os.execv(sys.executable, [sys.executable, *sys.argv])

    import netgen
    import ngsolve as ng
    import ngsdiffgeo as dg
    from netgen.occ import unit_square

    if not source:
        package = distribution("ngsdiffgeo")
        tags = Parser().parsestr(package.read_text("WHEEL")).get_all("Tag")
        assert set().union(*(parse_tag(tag) for tag in tags)).intersection(sys_tags()), tags
        assert Path(dg.__file__).resolve() == Path(package.locate_file("ngsdiffgeo/__init__.py")).resolve()
    upstream_root = (upstream_prefix or Path(sys.prefix)).resolve()
    for module in (ng, netgen):
        assert Path(module.__file__).resolve().is_relative_to(upstream_root), module.__file__

    loaded = loaded_libraries()
    libraries = sorted(path for path in loaded if UPSTREAM_LIBRARY.match(path.name))
    assert any(path.name.startswith("libngsolve.") for path in libraries), libraries
    assert any(path.name.startswith("libngcore.") for path in libraries), libraries
    assert any(path.name.startswith("libnanobind.") for path in libraries), libraries
    logical_names = {UPSTREAM_LIBRARY.match(path.name)[1] for path in libraries}
    assert len(logical_names) == len(libraries), libraries
    assert all(path.is_relative_to(upstream_root) for path in libraries), libraries
    if not source and upstream_prefix is None:
        upstream_distributions = [distribution(name) for name in UPSTREAM_PACKAGES]
        requirements = [Requirement(value) for value in package.requires]
        for upstream in upstream_distributions:
            (requirement,) = (r for r in requirements if r.name == upstream.name.lower().replace("_", "-"))
            assert str(requirement.specifier) == f"=={upstream.version}", (requirement, upstream.version)
        upstream_files = {
            Path(package.locate_file(file)).resolve()
            for package in upstream_distributions
            for file in package.files
            if UPSTREAM_LIBRARY.match(file.name)
        }
        assert set(libraries) <= upstream_files, (libraries, upstream_files)
    print(sys.version, actual_arch, platform.platform(), platform.libc_ver(), flush=True)
    for module in (ng, netgen, dg):
        print(module.__name__, module.__version__, module.__file__, flush=True)
    for path in libraries:
        print(f"Loaded {path}", flush=True)

    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.6))
    point = mesh(0.25, 0.25)
    manifold = dg.RiemannianManifold(ng.Id(2))
    alpha = dg.OneForm(ng.CF((1, 0)))
    beta = dg.OneForm(ng.CF((0, 1)))
    assert manifold.Trace(manifold.G)(point) == 2
    assert dg.Wedge(alpha, beta)[0, 1](point) == 1
    assert manifold.InnerProduct(1j * alpha, 1j * alpha, forms=True)(point) == 1
    print("Native trace, wedge and complex pairing passed", flush=True)
    if not source and upstream_prefix is None:
        for name in (*UPSTREAM_PACKAGES, "netgen-occt", "ngsolve-openblas", "mkl", "numpy"):
            try:
                print(f"{name}=={distribution(name).version}", flush=True)
            except PackageNotFoundError:
                continue
        if sys.platform == "darwin":
            inspect_macos_runtime(actual_arch, loaded_libraries(), package, upstream_distributions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--target", required=True, choices=["linux", "universal2", "arm64", "x86_64"])
    inspect.add_argument("wheels", nargs="+", type=Path)
    runtime = commands.add_parser("runtime")
    runtime.add_argument("--arch", choices=["arm64", "x86_64"])
    runtime.add_argument("--upstream-prefix", type=Path)
    runtime.add_argument("--source", action="store_true")
    args = parser.parse_args()
    if args.command == "inspect":
        for path in args.wheels:
            inspect_wheel(path, args.target)
    else:
        smoke_runtime(args.arch, args.upstream_prefix, args.source)
