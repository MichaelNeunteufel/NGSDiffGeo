"""Hodge orientation and derivatives must agree across form representations."""

import itertools
import math
import pickle

import numpy as np
import pytest

import ngsdiffgeo as dg
from ngsdiffgeo import ngsdiffgeo as cpp
from ngsolve import CF, ET, Id, IntegrationRule, Norm, Parameter, VOL, exp, x, y, z

from tests._helpers import assert_l2_close


def _permutation_sign(indices):
    inversions = sum(
        indices[i] > indices[j]
        for i in range(len(indices))
        for j in range(i + 1, len(indices))
    )
    return (-1) ** inversions


def _basis_tensor(dim, indices):
    """Components of dx[indices[0]] wedge ... in the coordinate orientation."""
    if not indices:
        return CF(1)
    values = tuple(
        _permutation_sign(component) if sorted(component) == list(indices) else 0
        for component in itertools.product(range(dim), repeat=len(indices))
    )
    return CF(values, dims=(dim,) * len(indices))


def _basis_form(dim, indices):
    result = dg.ScalarField(1, dim=dim)
    for axis in indices:
        result = dg.Wedge(result, dg.OneForm(_basis_tensor(dim, (axis,))))
    return result


def _double_basis(dim, left_indices, right_indices, *, dense=False):
    result = dg.DoubleForm(CF(1), p=0, q=0, dim=dim)
    wedge = cpp._WedgeDenseDoubleForms if dense else dg.Wedge
    for slot, indices in enumerate((left_indices, right_indices)):
        for axis in indices:
            factor = dg.DoubleForm(
                _basis_tensor(dim, (axis,)), p=1 - slot, q=slot, dim=dim
            )
            result = wedge(result, factor)
    return result


def _metric(dim, parameter=0):
    coordinates = (x, y, z)
    return CF(
        tuple(
            2 + i + coordinates[i] + parameter if i == j else 0.15
            for i in range(dim)
            for j in range(dim)
        ),
        dims=(dim, dim),
    )


def _dense_hodge(value, degree, manifold):
    """Full-index definition, independent of compact Hodge maps and dispatch."""
    dim = manifold.dim
    epsilon = manifold.VolumeForm(VOL) * _basis_tensor(dim, tuple(range(dim)))
    if degree == 0:
        return value * epsilon
    inputs = "abc"[:degree]
    raised = "ijk"[:degree]
    output = "uvw"[: dim - degree]
    signature = ",".join(
        [inputs, *(i + j for i, j in zip(raised, inputs)), raised + output]
    )
    return dg.Einsum(
        signature + "->" + output,
        value,
        *([manifold.G_inv] * degree),
        epsilon,
    ) / math.factorial(degree)


_BASIS_CASES = [
    pytest.param(dim, indices, id=f"dim{dim}-basis{indices}")
    for dim in (2, 3)
    for degree in range(dim + 1)
    for indices in itertools.combinations(range(dim), degree)
]
_FORM_DEGREES = [(dim, degree) for dim in (2, 3) for degree in range(dim + 1)]


@pytest.mark.parametrize(("dim", "indices"), _BASIS_CASES)
@pytest.mark.parametrize("slot", ["kform", "left", "right"])
def test_hodge_basis_orientation(
    dim, indices, slot, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7)
        if dim == 2
        else make_unit_cube_mesh(maxh=0.8)
    )
    manifold = dg.RiemannianManifold(Id(dim))
    complement = tuple(axis for axis in range(dim) if axis not in indices)
    expected = _permutation_sign(indices + complement) * _basis_tensor(
        dim, complement
    )
    if slot == "kform":
        form = _basis_form(dim, indices)
        result = dg.star(form, manifold)
        assert result.degree == dim - len(indices)
        inverse = dg.inv_star(result, manifold)
    else:
        left, right = (indices, ()) if slot == "left" else ((), indices)
        form = _double_basis(dim, left, right)
        result = dg.star(form, manifold, slot=slot)
        degrees = (
            (dim - len(indices), 0) if slot == "left" else (0, dim - len(indices))
        )
        assert (result.degree_left, result.degree_right) == degrees
        inverse = dg.inv_star(result, manifold, slot=slot)
    assert tuple(result.dims) == tuple(expected.dims)
    assert_l2_close(result, expected, mesh, tol=1e-12)
    assert_l2_close(inverse, form, mesh, tol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(("p", "q"), [(1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("slot", ["left", "right", "both"])
def test_doubleform_hodge_matches_reachable_dense_path(
    dim, p, q, slot, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7)
        if dim == 2
        else make_unit_cube_mesh(maxh=0.8)
    )
    manifold = dg.RiemannianManifold(_metric(dim))
    compact = _double_basis(dim, tuple(range(p)), tuple(range(q)))
    dense = _double_basis(dim, tuple(range(p)), tuple(range(q)), dense=True)
    compact_star = dg.star(compact, manifold, slot=slot)
    dense_star = dg.star(dense, manifold, slot=slot)
    assert any(
        "CompactHodgeMap" in name for name in dg.CFStats(compact_star)["types"]
    )
    # In particular, ordinary (1,1) wrappers would not force this fallback.
    assert not any(
        "CompactHodgeMap" in name for name in dg.CFStats(dense_star)["types"]
    )
    assert_l2_close(compact, dense, mesh, tol=1e-12)
    assert_l2_close(compact_star, dense_star, mesh, tol=1e-10)


@pytest.mark.parametrize("slot", ["left", "right", "both"])
def test_doubleform_hodge_replace_compact_with_dense(
    slot, make_unit_cube_mesh, rm_euclidean_3d
):
    mesh = make_unit_cube_mesh(maxh=0.8)
    points = mesh.MapToAllElements(IntegrationRule(ET.TET, 1), VOL)
    assert len(points) > 0
    compact = _double_basis(3, (0, 1), (0,))
    star = dg.star(compact, rm_euclidean_3d, slot=slot)

    dx, dy, dz = np.eye(3)
    dx_dz = np.outer(dx, dz) - np.outer(dz, dx)
    data = np.multiply.outer(dx_dz, dy)
    dense = dg.DoubleForm(CF(tuple(data.flat), dims=data.shape), p=2, q=1, dim=3)
    assert any("CompactHodgeMap" in name for name in dg.CFStats(star)["types"])
    replaced = star.Replace({compact: dense})

    # In the standard orientation, star(dx wedge dz) = -dy and star(dy) = dz wedge dx.
    left = dx_dz if slot == "right" else -dy
    right = dy if slot == "left" else -dx_dz
    expected = np.multiply.outer(left, right)
    assert tuple(replaced.dims) == expected.shape
    reference = np.broadcast_to(expected.ravel(), (len(points), expected.size))
    np.testing.assert_allclose(replaced(points), reference, atol=1e-12, rtol=0)


_SCALAR_CASES = [
    pytest.param(2, kind, dependencies, id=f"dim2-{kind}-{dependencies}")
    for kind in ("zero", "constant", "coordinate", "parameter")
    for dependencies in ("form", "metric", "both")
] + [
    pytest.param(3, kind, "both", id=f"dim3-{kind}-both")
    for kind in ("zero", "coordinate")
]


@pytest.mark.parametrize(("dim", "kind", "dependencies"), _SCALAR_CASES)
@pytest.mark.parametrize("operation", ["inner", "left", "right", "both"])
def test_doubleform_shared_scalar_dependencies(
    dim, kind, dependencies, operation, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7)
        if dim == 2
        else make_unit_cube_mesh(maxh=0.8)
    )
    if kind == "parameter":
        variable = Parameter(0)
    else:
        value = {"zero": CF(0), "constant": CF(2), "coordinate": x}[kind]
        variable = dg.ScalarField(value, dim=dim)
    form_depends = int(dependencies != "metric")
    metric_depends = int(dependencies != "form")
    form_variable = variable if form_depends else CF(0)
    metric_variable = variable if metric_depends else CF(0)
    base = 1 * dg.DoubleForm(Id(dim), p=1, q=1, dim=dim)
    form = base + form_variable * base
    manifold = dg.RiemannianManifold(exp(metric_variable) * Id(dim))

    if operation == "inner":
        result = manifold.InnerProduct(form, base, forms=True)
        constant = CF(dim)
        exponent = -2
    else:
        result = dg.star(form, manifold, slot=operation)
        euclidean = dg.RiemannianManifold(Id(dim))
        constant = dg.star(base, euclidean, slot=operation)
        exponent = (dim - 2) if operation == "both" else (dim / 2 - 1)

    expected = (1 + form_variable) * exp(exponent * metric_variable) * constant
    derivative = (
        form_depends + exponent * metric_depends * (1 + form_variable)
    ) * exp(exponent * metric_variable) * constant
    direction = 1 + x
    assert_l2_close(result, expected, mesh, tol=1e-10)
    assert_l2_close(
        result.Diff(variable, direction), direction * derivative, mesh, tol=1e-9
    )
    # Diff without a direction uses DiffJacobi; a scalar variable keeps the shape.
    jacobian = result.Diff(variable)
    assert tuple(jacobian.dims) == tuple(result.dims)
    assert_l2_close(jacobian, derivative, mesh, tol=1e-9)
    assert_l2_close(
        result.Diff(variable, direction).Compile(realcompile=False),
        direction * derivative,
        mesh,
        tol=1e-9,
    )
    if dependencies == "form":
        # NGSolve's inverse-metric node does not implement Transform; retain
        # replacement coverage where it does not require changing that node.
        replacement = CF(0.35)
        assert_l2_close(
            result.Replace({variable: replacement}),
            (1 + replacement) * constant,
            mesh,
            tol=1e-9,
        )
    saved_variable, saved_result = pickle.loads(pickle.dumps((variable, result)))
    assert_l2_close(
        saved_result.Diff(saved_variable, direction),
        direction * derivative,
        mesh,
        tol=1e-9,
    )


def test_compact_hodge_shared_anisotropic_parameter(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    point = mesh(0.21, 0.31, 0.41)
    t = Parameter(4)
    manifold = dg.RiemannianManifold(CF((t, 0, 0, 0, 1, 0, 0, 0, 1), dims=(3, 3)))
    form = dg.ScalarField(t, dim=3) * _basis_form(3, (0,))
    result = dg.star(form, manifold)
    derivative = result.Diff(t, CF(1))
    compiled = derivative.Compile(realcompile=False)

    # For g = diag(t, 1, 1), star(t dx) = sqrt(t) dy wedge dz.
    basis = np.array([0, 0, 0, 0, 0, 1, 0, -1, 0])
    for root in (2, 3):
        t.Set(root**2)
        assert result(point) == pytest.approx(root * basis, rel=0, abs=1e-12)
        for value in (derivative, compiled):
            assert value(point) == pytest.approx(basis / (2 * root), rel=0, abs=1e-12)


@pytest.mark.parametrize(("dim", "degree"), _FORM_DEGREES)
def test_compact_kform_hodge_symbolic_contract(
    dim, degree, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7)
        if dim == 2
        else make_unit_cube_mesh(maxh=0.8)
    )
    input_parameter = Parameter(0.4)
    metric_parameter = Parameter(0.3)
    manifold = dg.RiemannianManifold(_metric(dim, metric_parameter))
    form = dg.ScalarField(1 + input_parameter, dim=dim) * _basis_form(
        dim, tuple(range(degree))
    )
    result = dg.star(form, manifold)
    expected = _dense_hodge(form, degree, manifold)
    assert result.degree == dim - degree
    assert result.dim_space == dim
    assert tuple(result.dims) == (dim,) * (dim - degree)
    if 0 < degree < dim:
        assert any(
            "CompactHodgeMap" in name for name in dg.CFStats(result)["types"]
        )
    for value in (
        result,
        result.Compile(realcompile=False),
        pickle.loads(pickle.dumps(result)),
    ):
        assert_l2_close(value, expected, mesh, tol=1e-10)
    for parameter in (input_parameter, metric_parameter):
        assert_l2_close(
            result.Diff(parameter, 1 + x),
            expected.Diff(parameter, 1 + x),
            mesh,
            tol=1e-9,
        )
    assert_l2_close(
        result.Replace({input_parameter: CF(0.7)}),
        _dense_hodge(form.Replace({input_parameter: CF(0.7)}), degree, manifold),
        mesh,
        tol=1e-10,
    )
    assert_l2_close(
        dg.star(result, manifold),
        (-1) ** (degree * (dim - degree)) * form,
        mesh,
        tol=1e-10,
    )
    volume_tensor = manifold.VolumeForm(VOL) * _basis_tensor(dim, tuple(range(dim)))
    assert_l2_close(
        dg.Wedge(form, result),
        manifold.InnerProduct(form, form, forms=True) * volume_tensor,
        mesh,
        tol=1e-10,
    )


@pytest.mark.parametrize("degree", [1, 2])
def test_compact_kform_hodge_preserves_complex_values(degree, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    parameter = Parameter(1.2)
    form = ((1 + 2j) * parameter) * _basis_form(3, tuple(range(degree)))
    manifold = dg.RiemannianManifold(_metric(3))
    result = dg.star(form, manifold)
    expected = _dense_hodge(form, degree, manifold)
    for value in (
        result,
        result.Compile(realcompile=False),
        pickle.loads(pickle.dumps(result)),
    ):
        assert value.is_complex
        assert_l2_close(Norm(value - expected), CF(0), mesh, tol=1e-10)
    derivative = result.Diff(parameter, CF(1))
    assert derivative.is_complex
    assert_l2_close(Norm(derivative - expected / parameter), CF(0), mesh, tol=1e-9)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("end_degree", ["scalar", "top"])
def test_kform_hodge_end_degrees_depend_only_on_volume(
    dim, end_degree, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7)
        if dim == 2
        else make_unit_cube_mesh(maxh=0.8)
    )
    degree = 0 if end_degree == "scalar" else dim
    metric_parameter = Parameter(0.3)
    manifold = dg.RiemannianManifold(_metric(dim, metric_parameter))
    form = (1 + x) * _basis_form(dim, tuple(range(degree)))
    result = dg.star(form, manifold)
    volume = manifold.VolumeForm(VOL)
    direction = 1 + y
    replacement = CF(2 + y)
    if degree == 0:
        epsilon = _basis_tensor(dim, tuple(range(dim)))
        expected = (1 + x) * volume * epsilon
        volume_derivative = (1 + x) * direction * epsilon
        replaced_volume = (1 + x) * replacement * epsilon
    else:
        expected = (1 + x) / volume
        volume_derivative = -(1 + x) * direction / volume**2
        replaced_volume = (1 + x) / replacement

    # End degrees depend on the volume alone, including during replacement.
    assert_l2_close(result, expected, mesh, tol=1e-10)
    metric_replacement = {metric_parameter: CF(0.7)}
    assert_l2_close(
        result.Replace(metric_replacement),
        expected.Replace(metric_replacement),
        mesh,
        tol=1e-10,
    )
    inverse_derivative = result.Diff(manifold.G_inv, Id(dim))
    assert tuple(inverse_derivative.dims) == tuple(result.dims)
    assert_l2_close(Norm(inverse_derivative), CF(0), mesh, tol=1e-12)
    assert_l2_close(
        result.Replace({manifold.G_inv: 3 * Id(dim)}), expected, mesh, tol=1e-10
    )
    assert_l2_close(result.Diff(volume, direction), volume_derivative, mesh, tol=1e-10)
    assert_l2_close(
        result.Replace({volume: replacement}), replaced_volume, mesh, tol=1e-10
    )


@pytest.mark.parametrize(("dim", "degree"), _FORM_DEGREES)
@pytest.mark.parametrize("value", [0, x], ids=["zero", "coordinate"])
def test_kform_hodge_keeps_shared_scalar_dependencies(
    dim, degree, value, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7)
        if dim == 2
        else make_unit_cube_mesh(maxh=0.8)
    )
    variable = dg.ScalarField(value, dim=dim)
    basis = _basis_form(dim, tuple(range(degree)))
    form = basis + variable * basis
    manifold = dg.RiemannianManifold(exp(variable) * Id(dim))
    result = dg.star(form, manifold)
    complement = tuple(range(degree, dim))
    constant = _basis_tensor(dim, complement)
    exponent = dim / 2 - degree
    expected = exp(exponent * variable) * (1 + exponent * (1 + variable)) * constant
    direction = 1 + x
    assert_l2_close(
        result.Diff(variable, direction), direction * expected, mesh, tol=1e-9
    )
    assert_l2_close(result.Diff(variable), expected, mesh, tol=1e-9)
    saved_variable, saved_result = pickle.loads(pickle.dumps((variable, result)))
    assert_l2_close(
        saved_result.Diff(saved_variable, direction), direction * expected, mesh, tol=1e-9
    )


@pytest.mark.parametrize(("dim", "degree"), [(2, 2), (3, 2), (3, 3)])
def test_compact_hodge_non_alternating_symbolic_direction(
    dim, degree, make_unit_square_mesh, make_unit_cube_mesh
):
    mesh = (
        make_unit_square_mesh(maxh=0.7)
        if dim == 2
        else make_unit_cube_mesh(maxh=0.8)
    )
    manifold = dg.RiemannianManifold(_metric(dim))
    form = _basis_form(dim, tuple(range(degree)))
    result = dg.star(form, manifold)
    direction = CF(
        tuple(1 + i + x for i in range(dim**degree)), dims=(dim,) * degree
    )
    if degree == dim:
        # The existing top-form contract selects the canonical component,
        # even when a symbolic direction is not an alternating tensor.
        canonical = sum(axis * dim ** (dim - axis - 1) for axis in range(dim))
        expected = (
            direction.Reshape((direction.dim,))[canonical] / manifold.VolumeForm(VOL)
        )
    else:
        expected = _dense_hodge(direction, degree, manifold)
    assert_l2_close(result.Diff(form, direction), expected, mesh, tol=1e-9)
    assert_l2_close(result.Replace({form: direction}), expected, mesh, tol=1e-9)
    jacobian = result.Diff(form)
    assert tuple(jacobian.dims) == tuple(result.dims) + tuple(form.dims)
    contracted = (
        jacobian.Reshape((result.dim, form.dim)) * direction.Reshape((form.dim,))
    ).Reshape(tuple(result.dims))
    assert_l2_close(contracted, expected, mesh, tol=1e-9)


@pytest.mark.native_jit
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(CF(0), id="constant-zero"),
        pytest.param(Parameter(0), id="parameter-zero"),
    ],
)
def test_compact_kform_hodge_and_shared_scalar_derivative_realcompile(
    value, make_unit_square_mesh,
):
    mesh = make_unit_square_mesh(maxh=0.7)
    variable = dg.ScalarField(value, dim=2)
    manifold = dg.RiemannianManifold(exp(variable) * _metric(2))
    basis = dg.OneForm(CF((1 + x, 2 + y)))
    form = basis + variable * basis
    result = dg.star(form, manifold)
    expected = _dense_hodge(basis, 1, dg.RiemannianManifold(_metric(2)))
    assert_l2_close(
        result.Compile(realcompile=True, wait=True, maxderiv=0),
        expected,
        mesh,
        tol=1e-10,
    )
    assert_l2_close(
        result.Diff(variable, 1 + x).Compile(realcompile=True, wait=True, maxderiv=0),
        (1 + x) * expected,
        mesh,
        tol=1e-9,
    )
