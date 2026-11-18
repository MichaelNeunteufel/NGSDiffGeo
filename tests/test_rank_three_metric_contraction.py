"""The rank-three metric contraction stays bilinear and differentiable."""

import pickle

import numpy as np
import pytest
from ngsolve import BilinearForm, CF, H1, Inv, Parameter, SymbolicBFI, x
from ngsolve.fem import Einsum

import ngsdiffgeo as dg


@pytest.mark.parametrize("variance", ["111", "101"])
@pytest.mark.parametrize("factor", [1.0, 1.0 + 0.5j])
def test_rank_three_metric_contraction(variance, factor, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.37, 0.49)
    shape = (2, 2, 2)
    base_metric = np.array([[2.0, 0.25], [0.25, 1.5]])
    scale = Parameter(0.8)
    metric = (1 + scale + x) * CF(tuple(base_metric.flat), dims=(2, 2))
    manifold = dg.RiemannianManifold(metric)

    a = np.arange(1, 9, dtype=float).reshape(shape)
    b = (np.arange(10.0, 2.0, -1).reshape(shape) + 1) * factor
    direction = a[::-1].copy()
    left = dg.TensorField(CF(tuple(a.flat), dims=shape), "111")
    right = dg.TensorField(CF(tuple(b.flat), dims=shape), variance)
    change = CF(tuple(direction.flat), dims=shape)
    result = manifold.InnerProduct(left, right)

    metric_scale = 1 + scale.Get() + 0.37
    inverse = np.linalg.inv(base_metric) / metric_scale
    metrics = [inverse if digit == "1" else np.eye(2) for digit in variance]

    def reference(first):
        return np.einsum("ijk,abc,ia,jb,kc->", first, b, *metrics)

    expected = reference(a)
    assert result(point) == pytest.approx(expected)
    assert result.Compile()(point) == pytest.approx(expected)
    assert result.Diff(left, change)(point) == pytest.approx(reference(direction))
    assert result.Replace({left: change})(point) == pytest.approx(reference(direction))
    # Each contracted inverse metric contributes one power of the scale.
    assert result.Diff(scale, CF(1))(point) == pytest.approx(
        -variance.count("1") * expected / metric_scale
    )


def test_rank_three_shared_operand_roundtrip(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.37, 0.49)
    manifold = dg.RiemannianManifold(CF((2, 0.25, 0.25, 1.5), dims=(2, 2)))
    a = np.arange(1, 9, dtype=float).reshape((2, 2, 2))
    field = dg.TensorField(CF(tuple(a.flat), dims=a.shape), "111")
    result = manifold.InnerProduct(field, field)
    expected = result(point)
    field, result = pickle.loads(pickle.dumps((field, result)))
    # The same operand occurs in both slots after deserialization.
    assert result.Diff(field, field)(point) == pytest.approx(2 * expected)
    assert result.Replace({field: 2 * field})(point) == pytest.approx(4 * expected)


@pytest.mark.parametrize("simd", [False, True])
def test_rank_three_metric_contraction_of_proxies(make_unit_square_mesh, simd):
    mesh = make_unit_square_mesh(maxh=0.6)
    metric = (1 + x) * CF((2, 0.25, 0.25, 1.5), dims=(2, 2))
    manifold = dg.RiemannianManifold(metric)
    space = H1(mesh, order=1)
    u, v = space.TnT()
    shape = (2, 2, 2)
    a = CF(tuple(x + j for j in range(8)), dims=shape)
    b = CF(tuple(2 - i*x for i in range(8)), dims=shape)
    left = dg.TensorField(u * a, "111")
    right = dg.TensorField(v * b, "111")
    actual = manifold.InnerProduct(left, right)
    inv = Inv(metric)
    expected = Einsum("ijk,abc,ia,jb,kc->", a, b, inv, inv, inv) * u * v

    def assemble(coefficient):
        form = BilinearForm(space)
        integrator = SymbolicBFI(coefficient, simd_evaluate=simd)
        form += integrator
        form.Assemble()
        assert integrator.simd_evaluate == simd
        return form.mat.AsVector().FV().NumPy().copy()

    np.testing.assert_allclose(assemble(actual), assemble(expected), atol=1e-12)
