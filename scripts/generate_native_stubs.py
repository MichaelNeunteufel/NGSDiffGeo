"""Generate stubs for the extension before the Python wrappers decorate it."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

import ngsolve  # Load the upstream native types and libraries first.
from nanobind.stubgen import main


if __name__ == "__main__":
    name, extension, output = sys.argv[1:]
    os.environ["NB_STUBGEN"] = "1"

    spec = spec_from_file_location(name, Path(extension))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the native extension at {extension}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    main(["--module", name, "--output-file", output])
