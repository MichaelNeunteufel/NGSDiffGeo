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
    stub = Path(output)
    text = stub.read_text(encoding="utf-8")
    # Nanobind qualifies the enum annotation but emits an unqualified default.
    text = text.replace(" = VorB.", " = ngsolve.comp.VorB.")
    # Within this class, the factory method shadows the module-level form type.
    before, start, remainder = text.partition("\nclass RiemannianManifold:\n")
    if not start:
        raise ValueError("Generated stub does not contain RiemannianManifold")
    manifold, end, after = remainder.partition("\nclass ")
    manifold = manifold.replace("a: KForm | None", "a: _KForm | None")
    manifold = manifold.replace(" -> KForm:", " -> _KForm:")
    stub.write_text(before + start + manifold + end + after + "\n_KForm = KForm\n", encoding="utf-8")
