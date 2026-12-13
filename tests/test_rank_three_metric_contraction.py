"""The rank-three metric pairing stays Hermitian and directionally differentiable."""

import pickle

import numpy as np
import pytest
from ngsolve import BilinearForm, CF, H1, Integrate, Inv, Parameter, SymbolicBFI, x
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

    scale_offset = 1 + scale.Get()
    metric_scale = scale_offset + 0.37
    power = variance.count("1")
    inverse = np.linalg.inv(base_metric)
    metrics = [inverse if digit == "1" else np.eye(2) for digit in variance]

    def reference(first):
        return np.einsum("ijk,abc,ia,jb,kc->", first, b.conj(), *metrics)

    expected = reference(a) / metric_scale**power
    expected_direction = reference(direction) / metric_scale**power
    assert result(point) == pytest.approx(expected)
    # Integrate the metric scale over the unit square analytically.
    weight = (scale_offset**(1 - power) - (scale_offset + 1)**(1 - power)) / (power - 1)
    compiled = result.Compile(realcompile=False, maxderiv=0)
    assert Integrate(compiled, mesh, order=12) == pytest.approx(
        weight * reference(a), rel=1e-10
    )
    assert result.Diff(left, change)(point) == pytest.approx(expected_direction)
    assert result.Replace({left: change})(point) == pytest.approx(expected_direction)
    # Each contracted inverse metric contributes one power of the scale.
    assert result.Diff(scale, CF(1))(point) == pytest.approx(
        -power * expected / metric_scale
    )


BASE_METRIC_3D = np.array(
    [[2.0, 0.25, 0.125], [0.25, 1.5, 0.20], [0.125, 0.20, 1.25]]
)


@pytest.fixture(params=[2, 3], ids=["2d", "3d"])
def rank_three_case(request, make_unit_square_mesh, make_unit_cube_mesh):
    dim = request.param
    if dim == 2:
        return dim, make_unit_square_mesh(maxh=0.6), BASE_METRIC_3D[:2, :2]
    return dim, make_unit_cube_mesh(maxh=0.8), BASE_METRIC_3D


@pytest.mark.parametrize(
    "realcompile",
    [pytest.param(False, id="graph"), pytest.param(True, marks=pytest.mark.native_jit, id="native")],
)
def test_rank_three_complex_hermitian_pairing_3d(make_unit_cube_mesh, realcompile):
    mesh = make_unit_cube_mesh(maxh=0.8)
    point = mesh(0.27, 0.41, 0.63)
    shape = (3, 3, 3)
    indices = np.arange(27).reshape(shape)
    a = 1 + 0.03*indices + 0.07j*(indices % 4)
    b = 2 - 0.02*indices + 1j*(0.3 + 0.04*(indices % 5))
    direction = (0.15 - 0.2j) * b[::-1]
    inverse = np.linalg.inv(BASE_METRIC_3D)

    def reference(right):
        return np.einsum("ijk,abc,ia,jb,kc->", a, right.conj(), inverse, inverse, inverse).item()

    metric_scale = 1.7 + x
    metric = metric_scale * CF(tuple(BASE_METRIC_3D.flat), dims=(3, 3))
    manifold = dg.RiemannianManifold(metric)
    left = dg.TensorField(CF(tuple(a.ravel().tolist()), dims=shape), "111")
    right = dg.TensorField(CF(tuple(b.ravel().tolist()), dims=shape), "111")
    change = CF(tuple(direction.ravel().tolist()), dims=shape)
    result = manifold.InnerProduct(left, right)

    assert tuple(result.dims) == ()
    assert result(point) == pytest.approx(reference(b) / (1.7 + 0.27)**3)
    expected_change = reference(direction) / (1.7 + 0.27)**3
    assert result.Diff(right, change)(point) == pytest.approx(expected_change)
    replaced = result.Replace({right: change})
    assert any("RankThreeMetricProduct" in kind for kind in dg.CFStats(replaced)["types"])
    assert replaced(point) == pytest.approx(expected_change)
    compiled = result.Compile(realcompile=realcompile, wait=True, maxderiv=0)
    expected_coefficient = reference(b) / metric_scale**3
    assert Integrate(compiled, mesh, order=8) == pytest.approx(
        Integrate(expected_coefficient, mesh, order=8), rel=1e-12,
    )


@pytest.mark.native_jit
def test_rank_three_sparse_native_contraction(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    shape = (3, 3, 3)
    a = np.zeros(shape)
    b = np.zeros(shape)
    a.flat[[0, 7, 20]] = (1.2, -0.4, 0.6)
    b.flat[[0, 5, 13, 26]] = (0.9, -1.2, 1.1, 1.3)

    # The fourth left entry starts at zero but its support is structural.
    parameter = Parameter(0.0)
    left_entries = a.ravel().tolist()
    left_entries[13] = parameter
    left = dg.TensorField(CF(tuple(left_entries), dims=shape), "111")
    right = dg.TensorField(CF(tuple(b.ravel().tolist()), dims=shape), "111")
    metric_scale = 1.7 + x
    metric = metric_scale * CF(tuple(BASE_METRIC_3D.flat), dims=(3, 3))
    result = dg.RiemannianManifold(metric).InnerProduct(left, right)
    assert any("RankThreeMetricProduct" in kind for kind in dg.CFStats(result)["types"])
    compiled = result.Compile(realcompile=True, wait=True, maxderiv=0)

    inverse = np.linalg.inv(BASE_METRIC_3D)
    for value in (0.0, 0.8):
        parameter.Set(value)
        a.flat[13] = value
        numerator = np.einsum("ijk,abc,ia,jb,kc->", a, b, inverse, inverse, inverse).item()
        reference = numerator / metric_scale**3
        assert Integrate(compiled, mesh, order=8) == pytest.approx(
            Integrate(reference, mesh, order=8), rel=1e-12,
        )


def test_rank_three_shared_operand_roundtrip(rank_three_case):
    dim, mesh, base_metric = rank_three_case
    point = mesh(*(0.37, 0.49, 0.63)[:dim])
    parameter = Parameter(0.6)
    metric = (1 + parameter + x) * CF(tuple(base_metric.flat), dims=(dim, dim))
    manifold = dg.RiemannianManifold(metric)
    a = np.arange(1, dim**3 + 1, dtype=float).reshape((dim,) * 3)
    field = dg.TensorField(CF(tuple(a.flat), dims=a.shape), "111")
    result = manifold.InnerProduct(field, field)
    compiled = result.Compile(realcompile=False, maxderiv=0)
    expected = result(point)
    initial_scale = 1 + parameter.Get() + 0.37

    parameter.Set(1.05)
    scale = 1 + parameter.Get() + 0.37
    expected *= (initial_scale / scale)**3
    assert result(point) == pytest.approx(expected)
    assert compiled(point) == pytest.approx(expected)
    assert result.Diff(parameter, CF(1))(point) == pytest.approx(-3*expected / scale)
    inverse = manifold.G_inv.coef
    raised = result.Replace({inverse: 2 * inverse})
    assert raised(point) == pytest.approx(8 * expected)
    if dim == 3:
        assert any("RankThreeMetricProduct" in kind for kind in dg.CFStats(raised)["types"])

    field, result = pickle.loads(pickle.dumps((field, result)))
    # The same operand occurs in both slots after deserialization.
    assert result(point) == pytest.approx(expected)
    assert result.Diff(field, field)(point) == pytest.approx(2 * expected)
    replaced = result.Replace({field: 2 * field})
    if dim == 3:
        assert any("RankThreeMetricProduct" in kind for kind in dg.CFStats(replaced)["types"])
    assert replaced(point) == pytest.approx(4 * expected)


@pytest.mark.parametrize(
    ("rank_three_case", "simd", "realcompile"),
    [
        pytest.param(2, False, False, id="2d-scalar"),
        pytest.param(2, True, False, id="2d-simd"),
        pytest.param(3, False, False, id="3d-scalar"),
        pytest.param(3, True, False, id="3d-simd"),
        pytest.param(3, True, True, marks=pytest.mark.native_jit, id="3d-native-simd"),
    ],
    indirect=["rank_three_case"],
)
def test_rank_three_metric_contraction_of_proxies(rank_three_case, simd, realcompile):
    dim, mesh, base_metric = rank_three_case
    metric = (1 + x) * CF(tuple(base_metric.flat), dims=(dim, dim))
    manifold = dg.RiemannianManifold(metric)
    space = H1(mesh, order=1)
    u, v = space.TnT()
    shape = (dim,) * 3
    a = CF(tuple(x + j for j in range(dim**3)), dims=shape)
    b = CF(tuple(2 - i*x for i in range(dim**3)), dims=shape)
    left = dg.TensorField(u * a, "111")
    right = dg.TensorField(v * b, "111")
    actual = manifold.InnerProduct(left, right)
    if realcompile:
        actual = actual.Compile(realcompile=True, wait=True, maxderiv=2)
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
