"""Contract the first physical axis in each alternating double-form block."""

import itertools

import numpy as np
import pytest

import ngsdiffgeo as dg
from ngsolve import CF, H1, InnerProduct, LinearForm, Parameter, SymbolicLFI, x

from tests._doubleform_reference import (
    alternating_basis,
    coefficient_from_array,
    doubleform_trace_components,
    metric_components,
)
from tests._kforms_support import compact_doubleform_basis


_BASIS_CASES = [
    (dim, left, right)
    for dim in (2, 3)
    for p in range(1, dim + 1)
    for q in range(1, dim + 1)
    for left in itertools.combinations(range(dim), p)
    for right in itertools.combinations(range(dim), q)
]


@pytest.mark.parametrize(("dim", "left", "right"), _BASIS_CASES)
def test_compact_trace_matches_first_slot_contraction(
    dim, left, right, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7) if dim == 2 else make_unit_cube_mesh(maxh=0.9)
    )
    point = mesh(*([0.21] * dim))
    metric = metric_components(dim)
    manifold = dg.RiemannianManifold(coefficient_from_array(metric))
    values = np.multiply.outer(
        alternating_basis(dim, left), alternating_basis(dim, right)
    )
    expected = doubleform_trace_components(
        values, np.linalg.inv(metric), len(left), len(right)
    )
    result = manifold.Trace(compact_doubleform_basis(dim, left, right))
    np.testing.assert_allclose(
        np.asarray(result(point)).reshape(-1), expected.reshape(-1), atol=1e-13
    )


def test_compact_trace_diff_form_and_metric(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.9)
    point = mesh(0.21, 0.31, 0.41)
    metric = metric_components(3)
    direction = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    t = Parameter(0)
    manifold = dg.RiemannianManifold(
        coefficient_from_array(metric) + t * coefficient_from_array(direction)
    )
    form = (1 + t) * compact_doubleform_basis(3, (0, 1), (2,))
    trace = manifold.Trace(form)
    assert any("CompactDoubleTrace" in name for name in dg.CFStats(trace)["types"])
    derivative = trace.Diff(t, CF(1))

    # Trace of (dx wedge dy) tensor dz contracts the first index of each block.
    inverse = np.linalg.inv(metric)
    variation = inverse - inverse @ direction @ inverse
    expected = (-variation[1, 2], variation[0, 2], 0)
    assert tuple(derivative.dims) == (3,)
    np.testing.assert_allclose(derivative(point), expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize(
    "mode",
    ["direct", "graph", pytest.param("native", marks=pytest.mark.native_jit)],
)
@pytest.mark.parametrize(
    ("dim", "p", "q"), [(2, 1, 2), (2, 2, 1), (3, 2, 3), (3, 3, 2), (3, 2, 2)]
)
def test_compact_trace_scalar_simd_and_compilation(
    dim, p, q, mode, make_unit_square_mesh, make_unit_cube_mesh, monkeypatch
):
    mesh = (
        make_unit_square_mesh(maxh=0.7) if dim == 2 else make_unit_cube_mesh(maxh=0.9)
    )
    metric = metric_components(dim)
    manifold = dg.RiemannianManifold(coefficient_from_array(metric))
    left, right = tuple(range(p)), tuple(range(q))
    values = np.multiply.outer(
        alternating_basis(dim, left), alternating_basis(dim, right)
    )
    expected = (1 + x) * coefficient_from_array(
        doubleform_trace_components(values, np.linalg.inv(metric), p, q)
    )
    form = compact_doubleform_basis(dim, left, right)
    trace = manifold.Trace((1 + x) * form)
    assert any("CompactDoubleTrace" in name for name in dg.CFStats(trace)["types"])
    space = H1(mesh, order=1)
    test = space.TestFunction()
    weights = coefficient_from_array(
        np.arange(1, dim ** (p + q - 2) + 1).reshape((dim,) * (p + q - 2))
    )
    value = trace
    if mode == "graph":
        value = trace.Compile(realcompile=False, maxderiv=0)
    elif mode == "native":
        monkeypatch.setenv("CCACHE_DISABLE", "1")
        value = trace.Compile(realcompile=True, wait=True, maxderiv=0)

    error = value - expected

    def assembled_residual(weight, simd):
        residual = LinearForm(space)
        integrator = SymbolicLFI(weight * test, simd_evaluate=simd)
        residual += integrator
        residual.Assemble()
        assert integrator.simd_evaluate is simd
        return np.linalg.norm(residual.vec.FV().NumPy())

    for simd in (False, True):
        assert assembled_residual(InnerProduct(error, weights), simd) < 1e-12
        # A weighted sum can hide cancellation between incorrect components.
        for index in np.ndindex(tuple(expected.dims)):
            assert assembled_residual(error[index], simd) < 1e-12, index
