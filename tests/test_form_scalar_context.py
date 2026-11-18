"""Ambient dimensions inferred from context must preserve symbolic operands."""

import operator
import pickle

import pytest
from ngsolve import CF, Id, ZeroCF, x, y

import ngsdiffgeo as dg
from tests._helpers import assert_l2_close


def _scalar(value, dim, kind):
    if kind == "double":
        return dg.DoubleForm(value, p=0, q=0, dim=dim)
    return dg.ScalarField(value, dim=dim)


@pytest.mark.parametrize("unknown_kind", ["scalar", "double"])
@pytest.mark.parametrize("known_kind", ["scalar", "double"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("operation", [operator.add, operator.sub, operator.mul])
def test_scalar_arithmetic_infers_dimension_and_preserves_operands(
    unknown_kind, known_kind, reverse, operation, make_unit_square_mesh
):
    unknown = _scalar(CF(0), 0, unknown_kind)
    known = _scalar(2 + y, 2, known_kind)
    left, right = (known, unknown) if reverse else (unknown, known)
    result = operation(left, right)
    assert result.dim_space == 2
    assert unknown.dim_space == 0
    assert tuple(result.dims) == ()

    # Archive the variables together with the expression to retain identity.
    unknown, known, result = pickle.loads(pickle.dumps((unknown, known, result)))
    direction = 1 + x
    left, right = (2 + y, direction) if reverse else (direction, 2 + y)
    expected = operation(left, right)
    derivative = (
        (2 + y) * direction
        if operation is operator.mul
        else (-direction if reverse and operation is operator.sub else direction)
    )
    mesh = make_unit_square_mesh(maxh=0.7)
    assert_l2_close(result.Replace({unknown: direction}), expected, mesh, tol=1e-12)
    actual = result.Diff(unknown, direction)
    assert_l2_close(actual, derivative, mesh, tol=1e-12)
    assert_l2_close(actual.Compile(realcompile=False), derivative, mesh, tol=1e-12)


@pytest.mark.parametrize("kind", ["scalar", "double"])
@pytest.mark.parametrize("reverse", [False, True])
def test_scalar_division_infers_dimension_without_losing_variable(
    kind, reverse, make_unit_square_mesh
):
    unknown = _scalar(2 + x, 0, kind)
    known = _scalar(3 + y, 2, kind)
    result = known / unknown if reverse else unknown / known
    expected = -(3 + y) / (2 + x) ** 2 if reverse else 1 / (3 + y)
    assert result.dim_space == 2
    assert unknown.dim_space == 0
    assert_l2_close(
        result.Diff(unknown, CF(1)), expected,
        make_unit_square_mesh(maxh=0.7), tol=1e-12,
    )


@pytest.mark.parametrize("kind", ["scalar", "double"])
@pytest.mark.parametrize("value", [CF(0), 2 + x])
@pytest.mark.parametrize("inverse", [False, True])
def test_scalar_hodge_infers_dimension_and_preserves_variable(
    kind, value, inverse, make_unit_square_mesh
):
    scalar = _scalar(value, 0, kind)
    manifold = dg.RiemannianManifold(CF((2, 0.25, 0.25, 3), dims=(2, 2)))
    operation = dg.inv_star if inverse else dg.star
    result = operation(scalar, manifold)
    expected = operation(_scalar(1 + y, 2, kind), manifold)
    assert result.dim_space == 2
    assert scalar.dim_space == 0
    scalar, result = pickle.loads(pickle.dumps((scalar, result)))
    mesh = make_unit_square_mesh(maxh=0.7)
    assert_l2_close(result.Diff(scalar, 1 + y), expected, mesh, tol=1e-12)
    assert_l2_close(result.Replace({scalar: 1 + y}), expected, mesh, tol=1e-12)


@pytest.mark.parametrize("scalar_dim", [0, 2])
@pytest.mark.parametrize("slot", ["left", "right", "both"])
@pytest.mark.parametrize("inverse", [False, True])
def test_scalar_hodge_double_conversion_preserves_variable(
    scalar_dim, slot, inverse, make_unit_square_mesh
):
    scalar = dg.ScalarField(CF(0), dim=scalar_dim)
    manifold = dg.RiemannianManifold(CF((2, 0.25, 0.25, 3), dims=(2, 2)))
    operation = dg.inv_star if inverse else dg.star
    result = operation(scalar, manifold, double=True, slot=slot)
    direction = dg.DoubleForm(1 + y, p=0, q=0, dim=2)
    expected = operation(direction, manifold, slot=slot)
    assert isinstance(result, dg.DoubleForm)
    assert result.dim_space == 2
    assert scalar.dim_space == scalar_dim
    scalar, result = pickle.loads(pickle.dumps((scalar, result)))
    mesh = make_unit_square_mesh(maxh=0.7)
    assert_l2_close(result.Diff(scalar, 1 + y), expected, mesh, tol=1e-12)
    assert_l2_close(result.Replace({scalar: 1 + y}), expected, mesh, tol=1e-12)


@pytest.mark.parametrize("kind", ["scalar", "double"])
@pytest.mark.parametrize("forms", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scalar_dim", [0, 2])
def test_inner_product_resolves_scalar_dimensions_and_preserves_both_variables(
    kind, forms, reverse, scalar_dim, make_unit_square_mesh
):
    unknown = _scalar(CF(0), scalar_dim, kind)
    known = _scalar(2 + y, 2, kind)
    manifold = dg.RiemannianManifold(Id(2))
    left, right = (known, unknown) if reverse else (unknown, known)
    result = manifold.InnerProduct(left, right, forms=forms)
    mesh = make_unit_square_mesh(maxh=0.7)
    assert_l2_close(result.Diff(unknown, CF(1)), 2 + y, mesh, tol=1e-12)
    assert_l2_close(
        result.Diff(unknown, CF(1)).Diff(known, CF(1)), CF(1), mesh, tol=1e-12
    )
    assert_l2_close(result.Replace({unknown: 1 + x}), (1 + x) * (2 + y), mesh, tol=1e-12)


@pytest.mark.parametrize("method", [False, True])
def test_scalar_slot_inner_product_preserves_promoted_variable(
    method, make_unit_square_mesh
):
    scalar = dg.ScalarField(CF(0))
    manifold = dg.RiemannianManifold(Id(2))
    result = (
        manifold.SlotInnerProduct(scalar)
        if method else dg.slot_inner_product(scalar, manifold)
    )
    assert result.dim_space == 2
    mesh = make_unit_square_mesh(maxh=0.7)
    assert_l2_close(result.Diff(scalar, 1 + x), 1 + x, mesh, tol=1e-12)
    assert_l2_close(result.Replace({scalar: 1 + x}), 1 + x, mesh, tol=1e-12)


@pytest.mark.parametrize("kind", ["scalar", "double"])
def test_scalar_dimension_stays_unknown_without_context(kind):
    a, b = _scalar(x, 0, kind), _scalar(2 + y, 0, kind)
    for result in (a + b, a - b, a * b, a / b):
        assert result.dim_space == 0


@pytest.mark.parametrize("kind", ["scalar", "double"])
@pytest.mark.parametrize("scalar_dim", [0, 2])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("operation", [operator.add, operator.sub])
def test_scalar_and_formal_zero_resolve_dimension_in_both_orders(
    kind, scalar_dim, reverse, operation, make_unit_square_mesh
):
    scalar = _scalar(2 + x, scalar_dim, kind)
    zero_dim = 2 if scalar_dim == 0 else 0
    zero = (
        dg.FormalZeroDoubleForm(0, 0, zero_dim)
        if kind == "double" else dg.FormalZeroKForm(0, zero_dim)
    )
    left, right = (zero, scalar) if reverse else (scalar, zero)
    result = operation(left, right)
    assert result.dim_space == 2
    assert scalar.dim_space == scalar_dim
    assert zero.dim_space == zero_dim
    sign = -1 if reverse and operation is operator.sub else 1
    assert_l2_close(
        result.Diff(scalar, CF(1)), CF(sign),
        make_unit_square_mesh(maxh=0.7), tol=1e-12,
    )


@pytest.mark.parametrize("degree", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_doubleform_wedge_preserves_scalar_context(
    degree, reverse, make_unit_square_mesh
):
    scalar = _scalar(CF(0), 0, "double")
    coefficient = 2 + y if degree == 0 else CF((1 + x, 2 + y))
    form = dg.DoubleForm(coefficient, p=degree, q=0, dim=2)
    left, right = (form, scalar) if reverse else (scalar, form)
    result = dg.Wedge(left, right)
    assert (result.degree_left, result.degree_right, result.dim_space) == (degree, 0, 2)
    assert scalar.dim_space == 0

    mesh = make_unit_square_mesh(maxh=0.7)
    direction = 1 + x
    expected = direction * coefficient
    assert_l2_close(result.Diff(scalar, direction), expected, mesh, tol=1e-12)
    assert_l2_close(result.Replace({scalar: direction}), expected, mesh, tol=1e-12)


@pytest.mark.parametrize("kind", ["scalar", "double"])
@pytest.mark.parametrize("operation", [dg.star, dg.inv_star])
def test_formal_scalar_hodge_infers_dimension(kind, operation, make_unit_square_mesh):
    if kind == "scalar":
        formal = dg.FormalZeroKForm(0, 0)
        expected_dims = (2, 2)
    else:
        formal = dg.FormalZeroDoubleForm(0, 0, 0)
        expected_dims = (2, 2, 2, 2)
    result = operation(formal, dg.RiemannianManifold(Id(2)))
    assert isinstance(result, type(formal))
    assert result.dim_space == 2
    assert formal.dim_space == 0
    concrete = dg.materialize_zero(result)
    assert tuple(concrete.dims) == expected_dims
    mesh = make_unit_square_mesh(maxh=0.7)
    assert_l2_close(concrete, ZeroCF(expected_dims), mesh, tol=1e-12)


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
def test_scalar_with_formal_doubleform_preserves_operand(
    operation, make_unit_square_mesh
):
    scalar = dg.ScalarField(CF(0), dim=2)
    formal = dg.FormalZeroDoubleForm(0, 0, 0)
    result = operation(scalar, formal)
    assert isinstance(result, dg.DoubleForm)
    assert (result.degree_left, result.degree_right, result.dim_space) == (0, 0, 2)

    mesh = make_unit_square_mesh(maxh=0.7)
    direction = 1 + x
    assert_l2_close(result.Diff(scalar, direction), direction, mesh, tol=1e-12)
    assert_l2_close(result.Replace({scalar: direction}), direction, mesh, tol=1e-12)


@pytest.mark.parametrize("kind", ["scalar", "double"])
def test_known_scalar_dimension_mismatch_still_raises(kind):
    a, b = _scalar(x, 2, kind), _scalar(y, 3, kind)
    for operation in (operator.add, operator.sub, operator.mul, operator.truediv):
        with pytest.raises(ValueError, match="dimension"):
            operation(a, b)
        with pytest.raises(ValueError, match="dimension"):
            operation(b, a)
    manifold = dg.RiemannianManifold(Id(2))
    for operation in (dg.star, dg.inv_star):
        with pytest.raises(ValueError, match="dimension"):
            operation(b, manifold)
    with pytest.raises(ValueError, match="dimension"):
        manifold.InnerProduct(a, b)
