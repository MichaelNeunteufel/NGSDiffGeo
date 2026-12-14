"""Verify native and NGSDiffGeo scalar gradient assembly with seeded scratch memory."""

import os
from pathlib import Path

from netgen.geom2d import unit_square
import ngsolve as ng
import numpy as np
import ngsdiffgeo as dg

from blocked_gradient_probe import element_matrix
from qualify_wheel import loaded_libraries


mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.3))
scalar_space = ng.H1(mesh, order=2)
blocked_space = ng.H1(mesh, order=2, dim=4)
scalar_trial, scalar_test = scalar_space.TnT()
trial, test = blocked_space.TnT()
scalar_gradient = scalar_trial.Operator("Grad")
native_gradient = trial.Operator("Grad")
addon_gradient = dg.GradCF(trial, 2)
assert tuple(native_gradient.dims) == (4, 2)
assert tuple(addon_gradient.dims) == (2, 4)

options = dict(simd_evaluate=False, bonus_intorder=3)
failures = 0
checks = 0
for direction in range(2):
    scalar_form = ng.SymbolicBFI(scalar_gradient[direction] * scalar_test, **options)
    scalar_matrix = np.asarray(element_matrix(scalar_space, scalar_form, 0.0))
    assert np.isfinite(scalar_matrix).all() and np.any(scalar_matrix)
    for component in range(4):
        native = native_gradient[component, direction]
        addon = addon_gradient[direction, component]
        expected = np.zeros((4 * len(scalar_matrix), 4 * len(scalar_matrix)))
        expected[component::4, component::4] = scalar_matrix
        zero = np.zeros_like(expected)
        for label, coefficient, target in (
            ("native", native, expected),
            ("addon", addon, expected),
            ("native first", native - addon, zero),
            ("addon first", addon - native, zero),
        ):
            form = ng.SymbolicBFI(coefficient * test[component], **options)
            for sentinel in (float("nan"), 17.625):
                result = np.asarray(element_matrix(blocked_space, form, sentinel))
                inactive = target == 0.0
                finite = np.isfinite(result)
                passed = (
                    finite.all()
                    and np.all(result[inactive] == 0.0)
                    and np.allclose(result[~inactive], target[~inactive], rtol=1e-13, atol=1e-13)
                )
                checks += 1
                failures += not passed
                if not passed:
                    print(
                        f"{label}, direction {direction}, component {component}, "
                        f"seed {sentinel}: {np.count_nonzero(~finite)} nonfinite, "
                        f"{np.count_nonzero(result[inactive])} nonzero inactive entries"
                    )

prefix = Path(os.environ["NGSOLVE_PREFIX"]).resolve()
libraries = loaded_libraries()
for name in ("libngfem.", "libngcore."):
    (library,) = (path for path in libraries if path.name.startswith(name))
    assert library.is_relative_to(prefix), library
    print(f"Loaded {library}")

print(f"{checks - failures}/{checks} scalar-assembly checks passed")
raise SystemExit(bool(failures))
