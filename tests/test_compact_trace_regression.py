"""Contract the first physical axis in each alternating double-form block."""

import itertools

import numpy as np
import pytest

import ngsdiffgeo as dg
from ngsolve import CF, H1, InnerProduct, LinearForm, SymbolicLFI, x


def _alternating_basis(dim, axes):
    components = np.zeros((dim,) * len(axes))
    for permutation in itertools.permutations(axes):
        inversions = sum(
            permutation[i] > permutation[j]
            for i in range(len(axes))
            for j in range(i + 1, len(axes))
        )
        components[permutation] = (-1) ** inversions
    return components


def _compact_basis(dim, left, right):
    form = dg.DoubleForm(CF(1), p=0, q=0, dim=dim)
    for slot, axes in enumerate((left, right)):
        for axis in axes:
            covector = CF(tuple(int(i == axis) for i in range(dim)))
            form = dg.Wedge(form, dg.DoubleForm(covector, p=1 - slot, q=slot, dim=dim))
    return form


def _metric(dim):
    return np.diag(np.arange(2, dim + 2)) + 0.2 * np.ones((dim, dim))


def _coefficient(values):
    values = np.asarray(values)
    if values.ndim == 0:
        return CF(float(values))
    return CF(tuple(float(value) for value in values.flat), dims=values.shape)


def _component_trace(values, inverse_metric, p, q):
    dim = len(inverse_metric)
    result = np.zeros((dim,) * (p + q - 2))
    for output in np.ndindex(result.shape):
        left, right = output[: p - 1], output[p - 1 :]
        result[output] = sum(
            inverse_metric[i, j] * values[(i,) + left + (j,) + right]
            for i in range(dim)
            for j in range(dim)
        )
    return result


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
    metric = _metric(dim)
    manifold = dg.RiemannianManifold(_coefficient(metric))
    values = np.multiply.outer(
        _alternating_basis(dim, left), _alternating_basis(dim, right)
    )
    expected = _component_trace(values, np.linalg.inv(metric), len(left), len(right))
    result = manifold.Trace(_compact_basis(dim, left, right))
    np.testing.assert_allclose(
        np.asarray(result(point)).reshape(-1), expected.reshape(-1), atol=1e-13
    )


@pytest.mark.parametrize(
    ("dim", "p", "q"), [(2, 1, 2), (2, 2, 1), (3, 2, 3), (3, 3, 2), (3, 2, 2)]
)
def test_compact_trace_scalar_simd_and_compilation(
    dim, p, q, make_unit_square_mesh, make_unit_cube_mesh, monkeypatch
):
    monkeypatch.setenv("CCACHE_DISABLE", "1")
    mesh = (
        make_unit_square_mesh(maxh=0.7) if dim == 2 else make_unit_cube_mesh(maxh=0.9)
    )
    metric = _metric(dim)
    manifold = dg.RiemannianManifold(_coefficient(metric))
    left, right = tuple(range(p)), tuple(range(q))
    values = np.multiply.outer(
        _alternating_basis(dim, left), _alternating_basis(dim, right)
    )
    expected = (1 + x) * _coefficient(
        _component_trace(values, np.linalg.inv(metric), p, q)
    )
    trace = manifold.Trace((1 + x) * _compact_basis(dim, left, right))
    assert any("CompactDoubleTrace" in name for name in dg.CFStats(trace)["types"])
    space = H1(mesh, order=1)
    test = space.TestFunction()
    weights = _coefficient(
        np.arange(1, dim ** (p + q - 2) + 1).reshape((dim,) * (p + q - 2))
    )
    for value in (
        trace,
        trace.Compile(realcompile=False, maxderiv=0),
        trace.Compile(realcompile=True, wait=True, maxderiv=0),
    ):
        for simd in (False, True):
            residual = LinearForm(space)
            residual += SymbolicLFI(
                InnerProduct(value - expected, weights) * test,
                simd_evaluate=simd,
            )
            residual.Assemble()
            assert np.linalg.norm(residual.vec.FV().NumPy()) < 1e-12
