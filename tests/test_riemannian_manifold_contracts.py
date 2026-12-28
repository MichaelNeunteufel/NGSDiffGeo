"""Regression tests for RiemannianManifold expression-graph contracts."""

import pickle

import pytest
from netgen.libngpy._meshing import NgException
from ngsolve import CF, Id, x, y, z

import ngsdiffgeo as dg
import ngsolve
from ngsdiffgeo import ngsdiffgeo as cpp
from tests._helpers import assert_l2_close


@pytest.mark.parametrize(
    "metric",
    [CF(1), CF((1, 2, 3, 4, 5, 6), dims=(2, 3))],
    ids=["scalar", "rectangular"],
)
def test_metric_requires_square_matrix(metric):
    with pytest.raises(NgException, match="input must be a square matrix"):
        dg.RiemannianManifold(metric)


def test_metric_rejects_unsupported_square_dimension():
    with pytest.raises(NgException, match="only 2D and 3D manifolds"):
        dg.RiemannianManifold(Id(4))


@pytest.mark.parametrize("kind", ["ProxyFunction", "GridFunction"])
def test_direct_metric_requires_regge_space(make_unit_square_mesh, kind):
    mesh = make_unit_square_mesh(maxh=0.7)
    space = ngsolve.MatrixValued(ngsolve.H1(mesh))
    metric = (
        space.TrialFunction() if kind == "ProxyFunction" else ngsolve.GridFunction(space)
    )

    with pytest.raises(NgException, match=f"{kind} must be from HCurlCurlFESpace"):
        dg.RiemannianManifold(metric)


def test_scalar_has_no_normal_component(rm_euclidean_2d):
    with pytest.raises(NgException, match="cannot take normal component"):
        rm_euclidean_2d.ProjectTensor(dg.ScalarField(x, dim=2), mode="normal")


@pytest.mark.parametrize("operation", ["d_cov", "delta_cov"])
def test_native_block_derivative_rejects_invalid_slot(operation):
    manifold = cpp.RiemannianManifold(Id(2))
    form = cpp.DoubleForm(Id(2), 1, 1, 2)
    with pytest.raises(NgException, match=f"{operation}: slot must be"):
        getattr(manifold, operation)(form, 2)


def test_native_covdiv_default_contracts_left_block(make_unit_square_mesh):
    manifold = cpp.RiemannianManifold(Id(2))
    mesh = make_unit_square_mesh(maxh=0.7)
    point = mesh(0.2, 0.3)
    form = cpp.DoubleForm(CF((x, 2 * x, 3 * y, 4 * y), dims=(2, 2)), 1, 1, 2)

    # Column divergences are (4, 6), row divergences are (1, 4).
    for result in (
        manifold.CovDiv(form),
        manifold.CovDiv(form, "left"),
        manifold.CovDiv(form, ngsolve.VOL),
        manifold.CovDiv(form, vb=ngsolve.VOL),
    ):
        assert isinstance(result, cpp.DoubleForm)
        assert (result.degree_left, result.degree_right) == (0, 1)
        assert result(point) == pytest.approx((4, 6))

    right = manifold.CovDiv(form, "right")
    assert (right.degree_left, right.degree_right) == (1, 0)
    assert right(point) == pytest.approx((1, 4))


def test_native_covdiv_does_not_skip_an_empty_left_block(make_unit_square_mesh):
    manifold = cpp.RiemannianManifold(Id(2))
    form = cpp.DoubleForm(CF((x, 2 * y)), 0, 1, 2)
    for args in ((), ("left",)):
        with pytest.raises(NgException, match="left slot degree is zero"):
            manifold.CovDiv(form, *args)

    right = manifold.CovDiv(form, 1)
    assert (right.degree_left, right.degree_right) == (0, 0)
    mesh = make_unit_square_mesh(maxh=0.7)
    assert right(mesh(0.2, 0.3)) == pytest.approx(3)

    public = dg.RiemannianManifold(Id(2))
    zero = public.CovDiv(form)
    assert isinstance(zero, dg.FormalZeroDoubleForm)
    assert (zero.degree_left, zero.degree_right) == (-1, 1)


def test_native_covdiv_preserves_tensor_positional_region(make_unit_square_mesh):
    manifold = cpp.RiemannianManifold(Id(2))
    vector = cpp.VectorField(CF((x, 2 * y)))
    mesh = make_unit_square_mesh(maxh=0.7)
    point = mesh(1, 0.3, VOL_or_BND=ngsolve.BND)
    assert manifold.CovDiv(vector, ngsolve.BND)(point) == pytest.approx(2)


@pytest.mark.parametrize(
    "operation, expected", [("S", (-5, 3, 2, -1)), ("J", (-2, 3, 2, 2))]
)
def test_native_doubleform_trace_adjustment(operation, expected, make_unit_square_mesh):
    manifold = cpp.RiemannianManifold(Id(2))
    form = cpp.DoubleForm(CF((1, 2, 3, 5), dims=(2, 2)), 1, 1, 2)
    apply = getattr(manifold, operation)
    result = apply(form)
    assert isinstance(result, cpp.DoubleForm)
    assert (result.degree_left, result.degree_right) == (1, 1)
    mesh = make_unit_square_mesh(maxh=0.7)
    point = mesh(0.2, 0.3)
    assert result(point) == pytest.approx(expected)

    # A zero-valued operand must still be addressable by Diff and Replace.
    zero = cpp.DoubleForm(CF((0, 0, 0, 0), dims=(2, 2)), 1, 1, 2)
    expression = apply(zero)
    assert expression.Diff(zero, form)(point) == pytest.approx(expected)
    assert expression.Replace({zero: form})(point) == pytest.approx(expected)


@pytest.mark.parametrize("p", [0, 2])
@pytest.mark.parametrize("api", [cpp, dg], ids=["native", "public"])
def test_rank_two_form_keeps_tensor_interpretation(api, p, make_unit_square_mesh):
    manifold = api.RiemannianManifold(Id(2))
    form = api.DoubleForm(CF((0, 2, -2, 0), dims=(2, 2)), p, 2 - p, 2)
    mesh = make_unit_square_mesh(maxh=0.7)
    for result in (manifold.S(form), manifold.J(form)):
        assert isinstance(result, api.TensorField)
        assert not isinstance(result, api.DoubleForm)
        assert result(mesh(0.2, 0.3)) == pytest.approx((0, -2, 2, 0))


def test_metric_rejects_test_proxy_hidden_by_native_zero_simplification(
    make_unit_square_mesh,
):
    mesh = make_unit_square_mesh(maxh=0.7)
    _, test = ngsolve.H1(mesh).TnT()
    zero_matrix = CF((0, 0, 0, 0), dims=(2, 2))
    hidden_test = cpp._ScaleCoefficient(zero_matrix, test)
    metric = cpp._SumCoefficients(Id(2), hidden_test)

    with pytest.raises(Exception, match="test function not allowed"):
        dg.RiemannianManifold(metric)


@pytest.mark.parametrize("operation", ["transpose", "trace", "inner", "S", "J"])
@pytest.mark.parametrize("action", ["diff", "replace"])
def test_tensor_algebra_preserves_wrapper_transformations(
    operation, action, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    tensor = dg.TensorField(CF((0, 0, 0, 0), dims=(2, 2)), "11")
    replacement = dg.TensorField(CF((x, 1, 2, y), dims=(2, 2)), "11")
    other = dg.TensorField(CF((1, 2, 3, 4), dims=(2, 2)), "11")

    operations = {
        "transpose": lambda value: manifold.Transpose(value),
        "trace": lambda value: manifold.Trace(value),
        "inner": lambda value: manifold.InnerProduct(value, other),
        "S": lambda value: manifold.S(value),
        "J": lambda value: manifold.J(value),
    }
    expression = operations[operation](tensor)
    actual = (
        expression.Diff(tensor, replacement)
        if action == "diff"
        else expression.Replace({tensor: replacement})
    )
    expected = operations[operation](replacement)

    assert_l2_close(actual, expected, mesh, tol=1e-12)


@pytest.mark.parametrize("action", ["diff", "replace"])
def test_lower_preserves_wrapper_transformations(action, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    vector = dg.VectorField(CF((0, 0)))
    replacement = dg.VectorField(CF((x, y)))

    expression = manifold.Lower(vector)
    actual = (
        expression.Diff(vector, replacement)
        if action == "diff"
        else expression.Replace({vector: replacement})
    )

    assert_l2_close(actual, manifold.Lower(replacement), mesh, tol=1e-12)


@pytest.mark.parametrize("action", ["diff", "replace"])
def test_covariant_derivative_preserves_zero_wrapper_transformations(
    action, make_unit_square_mesh,
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    vector = dg.VectorField(CF((0, 0)))
    replacement = dg.VectorField(CF((x, y)))

    expression = manifold.CovDerivative(vector)
    actual = (
        expression.Diff(vector, replacement)
        if action == "diff"
        else expression.Replace({vector: replacement})
    )

    assert_l2_close(actual, manifold.CovDerivative(replacement), mesh, tol=1e-10)


@pytest.mark.parametrize("action", ["diff", "replace"])
def test_cross_preserves_zero_wrapper_transformations(action, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(Id(3))
    left = dg.VectorField(CF((0, 0, 0)))
    replacement = dg.VectorField(CF((x, y, z)))
    right = dg.VectorField(CF((1, 2, 3)))

    expression = manifold.Cross(left, right)
    actual = (
        expression.Diff(left, replacement)
        if action == "diff"
        else expression.Replace({left: replacement})
    )

    assert_l2_close(actual, manifold.Cross(replacement, right), mesh, tol=1e-12)


@pytest.mark.parametrize("operation", ["trace_sigma", "slot_inner", "s"])
@pytest.mark.parametrize("action", ["diff", "replace"])
def test_double_form_algebra_preserves_wrapper_transformations(
    operation, action, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    form = dg.DoubleForm(CF((0, 0, 0, 0), dims=(2, 2)), p=1, q=1, dim=2)
    replacement = dg.DoubleForm(
        CF((x, 1, 2, y), dims=(2, 2)), p=1, q=1, dim=2
    )
    sigma = dg.DoubleForm(Id(2), p=1, q=1, dim=2)
    operations = {
        "trace_sigma": lambda value: manifold.TraceSigma(value, sigma),
        "slot_inner": lambda value: manifold.SlotInnerProduct(value),
        "s": lambda value: manifold.s(value),
    }

    expression = operations[operation](form)
    actual = (
        expression.Diff(form, replacement)
        if action == "diff"
        else expression.Replace({form: replacement})
    )
    expected = operations[operation](replacement)

    assert_l2_close(actual, expected, mesh, tol=1e-12)


def test_project_tensor_validates_mode_before_scalar_identity_shortcut():
    manifold = dg.RiemannianManifold(Id(2))

    with pytest.raises((ValueError, NgException), match="mode"):
        manifold.ProjectTensor(dg.ScalarField(1, dim=2), 99)


@pytest.mark.parametrize("operation", ["lower", "inner", "trace", "transpose"])
def test_optimized_low_rank_nodes_pickle_and_preserve_replacement(
    operation, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    tensor = dg.TensorField(CF((0, 0, 0, 0), dims=(2, 2)), "11")
    tensor_replacement = dg.TensorField(CF((x, 1, 2, y), dims=(2, 2)), "11")
    vector = dg.VectorField(CF((0, 0)))
    vector_replacement = dg.VectorField(CF((x, y)))
    other = dg.TensorField(CF((1, 2, 3, 4), dims=(2, 2)), "11")

    if operation == "lower":
        source = vector
        replacement = vector_replacement
        apply = manifold.Lower
    else:
        source = tensor
        replacement = tensor_replacement
        apply = {
            "inner": lambda value: manifold.InnerProduct(value, other),
            "trace": manifold.Trace,
            "transpose": manifold.Transpose,
        }[operation]

    source, expression = pickle.loads(pickle.dumps((source, apply(source))))
    actual = expression.Replace({source: replacement})
    assert_l2_close(actual, apply(replacement), mesh, tol=1e-12)
