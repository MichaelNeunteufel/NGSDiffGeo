"""
Behavioral checks for implicit double-form coercions.

These tests are intentionally separate from the hard-guard dispatch tests:
they document cases where the implicit/coerced path is currently numerically
equivalent to the explicit path.
"""

import pickle

import pytest

import ngsdiffgeo as dg
from ngsolve import CF, Id, x, y, z

from tests._helpers import l2_error


def test_equivalent_coercion_doubleform_add_plain_matrix(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.3)

    df = dg.DoubleForm(
        CF((1 + x, x - y, x - y, 2 + y), dims=(2, 2)), p=1, q=1, dim=2
    )
    mat = CF((2 + x, y, x * y, 3 - y), dims=(2, 2))

    mixed = df + mat
    explicit = df.coef + mat

    assert isinstance(mixed, dg.DoubleForm)
    assert l2_error(mixed.coef, explicit, mesh) == pytest.approx(0.0)


def test_equivalent_coercion_doubleform_sub_plain_matrix(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.3)

    df = dg.DoubleForm(
        CF((1 + x, x - y, x - y, 2 + y), dims=(2, 2)), p=1, q=1, dim=2
    )
    mat = CF((2 + x, y, x * y, 3 - y), dims=(2, 2))

    mixed = df - mat
    explicit = df.coef - mat

    assert isinstance(mixed, dg.DoubleForm)
    assert l2_error(mixed.coef, explicit, mesh) == pytest.approx(0.0)


def test_scalar_doubleform_subtracts_raw_scalar_coefficient(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.5)

    df = dg.DoubleForm(x + y + z, p=0, q=0, dim=3)
    scalar = CF(x + y + z)

    left = df - scalar
    right = scalar - df

    assert isinstance(left, dg.DoubleForm)
    assert isinstance(right, dg.DoubleForm)
    assert left.degree_left == left.degree_right == 0
    assert right.degree_left == right.degree_right == 0
    assert l2_error(left.coef, 0, mesh) == pytest.approx(0.0)
    assert l2_error(right.coef, 0, mesh) == pytest.approx(0.0)


def test_equivalent_coercion_wedge_tensor11_autopromotion(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.3)

    tensor_11 = dg.TensorField(
        CF((1 + x, x * y, x * y, 2 + y), dims=(2, 2)),
        "11",
    )
    df = dg.DoubleForm(
        CF((2 - x, x + y, x + y, 3 + x), dims=(2, 2)), p=1, q=1, dim=2
    )

    mixed = dg.Wedge(tensor_11, df)
    explicit = dg.Wedge(dg.DoubleForm(tensor_11, p=1, q=1, dim=2), df)

    assert isinstance(mixed, dg.DoubleForm)
    assert l2_error(mixed.coef, explicit.coef, mesh) == pytest.approx(0.0)


def test_equivalent_coercion_sym_tensor11_autopromotion(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.3)

    tensor_11 = dg.TensorField(
        CF((1 + x, 2 * x - y, x + y, 2 + y), dims=(2, 2)),
        "11",
    )

    mixed = dg.Sym(tensor_11)
    explicit = dg.Sym(dg.DoubleForm(tensor_11, p=1, q=1, dim=2))

    assert isinstance(mixed, dg.DoubleForm)
    assert l2_error(mixed.coef, explicit.coef, mesh) == pytest.approx(0.0)


def test_equivalent_coercion_star_double_scalar_promotion(
    make_unit_cube_mesh, rm_euclidean_3d
):
    mesh = make_unit_cube_mesh(maxh=0.5)
    rm = rm_euclidean_3d

    scalar = 1 + x + y + z

    mixed = dg.star(scalar, rm, double=True)
    explicit = dg.star(dg.DoubleForm(scalar, p=0, q=0, dim=3), rm, double=True)

    assert isinstance(mixed, dg.DoubleForm)
    assert l2_error(mixed.coef, explicit.coef, mesh) == pytest.approx(0.0)


def test_equivalent_coercion_inv_star_double_scalar_promotion(
    make_unit_cube_mesh, rm_euclidean_3d
):
    mesh = make_unit_cube_mesh(maxh=0.5)
    rm = rm_euclidean_3d

    scalar = 1 + x + y + z

    mixed = dg.inv_star(scalar, rm, double=True)
    explicit = dg.inv_star(
        dg.DoubleForm(scalar, p=0, q=0, dim=3), rm, double=True
    )

    assert isinstance(mixed, dg.DoubleForm)
    assert l2_error(mixed.coef, explicit.coef, mesh) == pytest.approx(0.0)


def test_equivalent_coercion_trace_sigma_tensor11_autopromotion(
    make_unit_square_mesh, rm_euclidean_2d
):
    mesh = make_unit_square_mesh(maxh=0.3)
    rm = rm_euclidean_2d

    phi = dg.DoubleForm(
        CF((1 + x, x - y, x - y, 2 + y), dims=(2, 2)), p=1, q=1, dim=2
    )
    sigma_tensor = dg.TensorField(
        CF((2 + x, x * y, x * y, 3 - y), dims=(2, 2)),
        "11",
    )

    mixed = rm.TraceSigma(phi, sigma_tensor)
    explicit = rm.TraceSigma(phi, dg.DoubleForm(sigma_tensor, p=1, q=1, dim=2))

    assert l2_error(mixed, explicit, mesh) == pytest.approx(0.0)


@pytest.mark.parametrize("compact", [True, False], ids=["compact", "dense"])
@pytest.mark.parametrize("factor", [0.0, 1.0, 1j], ids=["zero", "real", "complex"])
@pytest.mark.parametrize("non_diagonal", [False, True], ids=["euclidean", "non-diagonal"])
def test_trace_sigma_preserves_twoform_operand(
    compact, factor, non_diagonal, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.31, 0.39)
    if non_diagonal:
        metric = CF((2, 1, 1, 3), dims=(2, 2))
        coefficients = CF((2, -1, 3, 5), dims=(2, 2))
        # Raising both slots of the area form divides it by det(g).
        contraction = -4 / 5
    else:
        metric = Id(2)
        coefficients = CF((0, 1, 0, 0), dims=(2, 2))
        contraction = 1

    manifold = dg.RiemannianManifold(metric)
    phi = dg.DoubleForm(coefficients, p=1, q=1, dim=2)

    def twoform(scale):
        if compact:
            return dg.TwoForm((scale,), dim=2)
        return dg.TwoForm(CF((0, scale, -scale, 0), dims=(2, 2)), dim=2)

    sigma = twoform(factor)
    value = manifold.TraceSigma(phi, sigma)
    restored = pickle.loads(pickle.dumps((sigma, value)))
    for operand, result in ((sigma, value), restored):
        assert result(point) == pytest.approx(factor * contraction)
        assert result.Diff(operand, twoform(1))(point) == pytest.approx(contraction)
        jacobian = result.Diff(operand)
        assert tuple(jacobian.dims) == (2, 2)
        _, upper, lower, _ = jacobian(point)
        assert upper - lower == pytest.approx(contraction)
        replaced = result.Replace({operand: twoform(2)})
        assert replaced(point) == pytest.approx(2 * contraction)


@pytest.mark.parametrize("mask", ["10", "01", "00"])
@pytest.mark.parametrize("form_kind", ["double-form", "formal-zero", "scalar"])
def test_trace_sigma_rejects_non_covariant_typed_sigma(mask, form_kind):
    manifold = dg.RiemannianManifold(CF((2, 0, 0, 3), dims=(2, 2)))
    components = CF((1, 2, 3, 4), dims=(2, 2))
    sigma = dg.TensorField(components, mask)
    if form_kind == "double-form":
        phi = dg.DoubleForm(components, p=1, q=1, dim=2)
    elif form_kind == "formal-zero":
        phi = dg.FormalZeroDoubleForm(1, 1, dim=2)
    else:
        phi = dg.ScalarField(CF(2), dim=2)

    with pytest.raises(TypeError, match="TraceSigma.*covariant"):
        manifold.TraceSigma(phi, sigma)


@pytest.mark.parametrize(
    "mask, expected", [("11", 35 / 9), ("10", 29 / 3), ("01", 23 / 2), ("00", 29)]
)
def test_trace_sigma_after_explicit_lowering(mask, expected, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.31, 0.39)
    manifold = dg.RiemannianManifold(CF((2, 0, 0, 3), dims=(2, 2)))
    phi = dg.DoubleForm(CF((2, -1, 3, 5), dims=(2, 2)), p=1, q=1, dim=2)
    components = CF((1, 2, 3, 4), dims=(2, 2))
    sigma = dg.TensorField(components, mask)
    for axis, variance in enumerate(mask):
        if variance == "0":
            sigma = manifold.Lower(sigma, axis)

    # The manual contraction sums phi_ij times the raised components of sigma.
    assert sigma.covariant_indices == "11"
    assert manifold.TraceSigma(phi, sigma)(point) == pytest.approx(expected)
    assert manifold.TraceSigma(phi, components)(point) == pytest.approx(35 / 9)


@pytest.mark.parametrize(
    "build, component, base_value, degree",
    [
        pytest.param(lambda a, i, rm: dg.Wedge(a, i), (0, 1, 0, 1), 2.25, 1, id="wedge-left"),
        pytest.param(lambda a, i, rm: dg.Wedge(i, a), (0, 1, 0, 1), 2.25, 1, id="wedge-right"),
        pytest.param(lambda a, i, rm: a**2, (0, 1, 0, 1), 2.5, 2, id="power"),
        pytest.param(lambda a, i, rm: dg.Sym(a), (0, 0), 1.25, 1, id="sym"),
        pytest.param(lambda a, i, rm: rm.TraceSigma(i, a), (), 2.25, 1, id="trace-sigma"),
    ],
)
@pytest.mark.parametrize("scale", [0, 1], ids=["zero-tensor", "nonzero-tensor"])
def test_implicit_doubleform_operations_retain_tensor_operand(
    build, component, base_value, degree, scale, make_unit_square_mesh, rm_euclidean_2d
):
    mesh = make_unit_square_mesh()
    point = mesh(0.25, 0.4)
    direction = CF((1 + x, 0, 0, 1), dims=(2, 2))
    tensor = dg.TensorField(scale * direction, "11")
    identity = dg.DoubleForm(Id(2), p=1, q=1, dim=2)
    result = build(tensor, identity, rm_euclidean_2d)

    def value(coefficient):
        return coefficient[component](point) if component else coefficient(point)

    # At x=0.25 the wedge component is tr(A) or 2 det(A) for A wedge A.
    # The other selected entries are homogeneous of degree one in A.
    assert value(result) == pytest.approx(scale**degree * base_value)
    derivative = degree * scale ** (degree - 1) * base_value
    restored_pair = pickle.loads(pickle.dumps((tensor, result)))
    for operand, expression in ((tensor, result), restored_pair):
        assert value(expression.Diff(operand, direction)) == pytest.approx(derivative)
        assert value(expression.Replace({operand: 2 * direction})) == pytest.approx(
            2**degree * base_value
        )


def test_implicit_doubleform_wedge_jacobian_contracts_tensor_axes(make_unit_square_mesh):
    mesh = make_unit_square_mesh()
    point = mesh(0.25, 0.4)
    direction = CF((1 + x, 0, 0, 1), dims=(2, 2))
    tensor = dg.TensorField(direction, "11")
    identity = dg.DoubleForm(Id(2), p=1, q=1, dim=2)
    result = dg.Wedge(tensor, identity)

    jacobian = result.Diff(tensor)
    contracted = dg.Einsum("ijklab,ab->ijkl", jacobian, direction)

    assert tuple(jacobian.dims) == (2,) * 6
    assert contracted[0, 1, 0, 1](point) == pytest.approx(2.25)
    assert result.Diff(tensor.coef, direction)[0, 1, 0, 1](point) == pytest.approx(2.25)
