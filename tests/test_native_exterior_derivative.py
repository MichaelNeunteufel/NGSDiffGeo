"""Regression tests for exterior derivatives of native finite-element fields."""

import pickle

import ngsdiffgeo as dg
import ngsolve as ng
import numpy as np
import pytest
from ngsolve.meshes import MakeStructured2DMesh, MakeStructured3DMesh

from tests._helpers import assert_l2_close


def _mesh(curved):
    mesh = MakeStructured3DMesh(hexes=False, nx=2)
    if curved:
        x, y, z = ng.x, ng.y, ng.z
        displacement = ng.GridFunction(ng.VectorH1(mesh, order=2))
        displacement.Set(ng.CF((0.04*x*y, 0.03*y*z, -0.02*x*z)))
        mesh.SetDeformation(displacement)
    return mesh


def _as_form(field, degree):
    if degree == 0:
        return dg.ScalarField(field, dim=3)
    if degree == 1:
        return dg.OneForm(field)
    return dg.TwoForm(field, dim=3)


def _independent(derivative):
    if derivative.degree == 1:
        return derivative.coef
    if derivative.degree == 2:
        return ng.CF((derivative[0, 1], derivative[0, 2], derivative[1, 2]))
    return derivative[0, 1, 2]


def _assert_same_matrix(actual, reference):
    actual_data, actual_columns, actual_rows = actual.CSR()
    ref_data, ref_columns, ref_rows = reference.CSR()
    assert np.array_equal(actual_columns, ref_columns)
    assert np.array_equal(actual_rows, ref_rows)
    relative_error = np.linalg.norm(np.asarray(actual_data) - ref_data) / np.linalg.norm(ref_data)
    assert relative_error < 2e-12


def _native_derivative(field, degree):
    if degree == 0:
        return ng.grad(field)
    if degree == 1:
        curl = ng.curl(field)
        return ng.CF((curl[2], -curl[1], curl[0]))
    divergence = ng.div(field)
    return divergence[0] if divergence.dims else divergence


@pytest.mark.parametrize(
    "space_type, degree", [(ng.H1, 0), (ng.HCurl, 1), (ng.HDiv, 2)],
    ids=["H1", "HCurl", "HDiv"],
)
@pytest.mark.parametrize("curved", [False, True], ids=["affine", "curved"])
def test_exterior_derivative_of_gridfunction(space_type, degree, curved):
    mesh = _mesh(curved)
    field = ng.GridFunction(space_type(mesh, order=2))
    x, y, z = ng.x, ng.y, ng.z
    if degree == 0:
        source = x*x + 2*x*y + y*z + z*z
        analytic = ng.CF((2*x + 2*y, 2*x + z, y + 2*z))
    else:
        source = ng.CF((2*x + 3*y + z, x - y + 4*z, 4*x - 3*y + 2*z))
        analytic = ng.CF((-2, 3, -7)) if degree == 1 else ng.CF(3)

    field.Set(source)
    derivative = dg.d(_as_form(field, degree))

    assert derivative.degree == degree + 1
    assert derivative.dim_space == 3
    assert tuple(derivative.dims) == (3,) * (degree + 1)
    assert any(
        "NativeFEExteriorDerivativeValue" in kind
        for kind in dg.CFStats(derivative)["types"]
    )
    # On a curved mesh interpolation need not reproduce the physical
    # polynomial. Compare the derivative of the interpolated field there.
    reference = _native_derivative(field, degree) if curved else analytic
    assert_l2_close(_independent(derivative), reference, mesh, tol=2e-11)

    compiled = _independent(derivative).Compile(maxderiv=0)
    field.Set(2 * source)
    updated = _native_derivative(field, degree) if curved else 2 * analytic
    assert_l2_close(compiled, updated, mesh, tol=2e-11)


@pytest.mark.parametrize(
    "space_type, degree", [(ng.H1, 0), (ng.HCurl, 1), (ng.HDiv, 2)],
    ids=["H1", "HCurl", "HDiv"],
)
@pytest.mark.parametrize("curved", [False, True], ids=["affine", "curved"])
def test_exterior_derivative_of_trial_and_test_functions(space_type, degree, curved):
    mesh = _mesh(curved)
    space = space_type(mesh, order=2)
    trial, test = space.TnT()
    dtrial = _independent(dg.d(_as_form(trial, degree)))
    dtest = _independent(dg.d(_as_form(test, degree)))

    actual = ng.BilinearForm(space)
    actual += ng.InnerProduct(dtrial, dtest) * ng.dx
    actual.Assemble()

    reference = ng.BilinearForm(space)
    reference += ng.InnerProduct(
        _native_derivative(trial, degree), _native_derivative(test, degree)
    ) * ng.dx
    reference.Assemble()

    _assert_same_matrix(actual.mat, reference.mat)


@pytest.mark.parametrize(
    "space_type, degree", [(ng.HCurl, 1), (ng.HDiv, 2)], ids=["HCurl", "HDiv"]
)
@pytest.mark.parametrize("curved", [False, True], ids=["affine", "curved"])
def test_exterior_derivative_of_complex_proxies(space_type, degree, curved):
    mesh = _mesh(curved)
    space = space_type(mesh, order=2, complex=True)
    trial, test = space.TnT()
    dtrial = _independent(dg.d(_as_form(trial, degree)))
    dtest = _independent(dg.d(_as_form(test, degree)))
    native_trial = _native_derivative(trial, degree)
    native_test = _native_derivative(test, degree)
    assert dtrial.is_complex == native_trial.is_complex
    assert dtest.is_complex == native_test.is_complex

    weight = 1 + 2j * ng.x
    actual = ng.BilinearForm(space)
    actual += ng.InnerProduct(weight * dtrial, dtest) * ng.dx
    actual.Assemble()

    reference = ng.BilinearForm(space)
    reference += ng.InnerProduct(weight * native_trial, native_test) * ng.dx
    reference.Assemble()

    _assert_same_matrix(actual.mat, reference.mat)


@pytest.mark.parametrize("complex_space", [False, True], ids=["real", "complex"])
def test_hcurl_proxy_exterior_derivative_squared_retains_intermediate(complex_space):
    mesh = _mesh(curved=True)
    space = ng.HCurl(mesh, order=2, complex=complex_space)
    derivative = dg.d(dg.OneForm(space.TrialFunction()))
    squared = dg.d(derivative)

    assert squared.degree == 3
    assert squared.dim_space == 3
    assert tuple(squared.dims) == (3, 3, 3)
    assert squared.is_complex == complex_space
    assert ng.Integrate(ng.InnerProduct(squared.coef, squared.coef), mesh) == 0

    replacement = dg.TwoForm((0, 0, ng.x), dim=3)
    rebuilt = squared.Replace({derivative: replacement.coef})
    assert_l2_close(rebuilt[0, 1, 2], ng.CF(1), mesh, tol=2e-11)


def test_exterior_derivative_of_hcurl_retains_form_operand():
    mesh = _mesh(False)
    x, y, z = ng.x, ng.y, ng.z
    field = ng.GridFunction(ng.HCurl(mesh, order=2))
    field.Set(ng.CF((0, x, y)))
    form = dg.OneForm(field)
    derivative = dg.d(form)
    direction = ng.CF((y*z, x*z + 2*x, x*y + 3*y))
    exact = ng.CF((2, 0, 3))

    for result in (derivative.Replace({form: direction}), derivative.Diff(form, direction)):
        components = ng.CF((result[0, 1], result[0, 2], result[1, 2]))
        assert_l2_close(components, exact, mesh, tol=2e-11)


def test_exterior_derivative_keeps_coordinate_times_hcurl_product_rule():
    mesh = _mesh(False)
    x, y, z = ng.x, ng.y, ng.z
    source = ng.CF((2*x + 3*y + z, x - y + 4*z, 4*x - 3*y + 2*z))
    field = ng.GridFunction(ng.HCurl(mesh, order=2))
    field.Set(source)

    derivative = dg.d(dg.OneForm(x * field))
    exact = ng.CF((source[1] - 2*x, source[2] + 3*x, -7*x))
    assert_l2_close(_independent(derivative), exact, mesh, tol=2e-9)


@pytest.mark.parametrize(
    "compile_mode",
    ["direct", "graph", pytest.param("native", marks=pytest.mark.native_jit)],
)
def test_exterior_derivative_of_hcurl_on_true_boundary(compile_mode):
    mesh = _mesh(False)
    x, y, z = ng.x, ng.y, ng.z
    field = ng.GridFunction(ng.HCurl(mesh, order=2))
    field.Set(ng.CF((2*x + 3*y + z, x - y + 4*z, 4*x - 3*y + 2*z)))
    derivative = _independent(dg.d(dg.OneForm(field)))
    if compile_mode != "direct":
        derivative = derivative.Compile(realcompile=compile_mode == "native", wait=True, maxderiv=0)
    difference = derivative - ng.CF((-2, 3, -7))

    assert ng.Integrate(ng.InnerProduct(difference, difference) * ng.ds, mesh) < 2e-17


def test_hdiv_twoform_flux_orientation_and_symbolic_operations():
    mesh = _mesh(False)
    x, y, z = ng.x, ng.y, ng.z
    field = ng.GridFunction(ng.HDiv(mesh, order=2))
    field.Set(ng.CF((1 + x, 2 + y, 4 + z)))
    form = dg.TwoForm(field)
    actual = ng.CF((form[0, 1], form[0, 2], form[1, 2]))
    expected = ng.CF((field[2], -field[1], field[0]))
    assert_l2_close(actual, expected, mesh, tol=2e-12)

    derivative = dg.d(form)
    direction = dg.TwoForm((x*y, x*z, y*z + 4*x), dim=3).coef
    exact = ng.CF(4)

    for result in (derivative.Replace({form: direction}), derivative.Diff(form, direction)):
        assert_l2_close(result[0, 1, 2], exact, mesh, tol=2e-11)


def test_hdiv_components_have_the_independent_tuple_meaning():
    mesh = _mesh(False)
    x, y, z = ng.x, ng.y, ng.z
    field = ng.GridFunction(ng.HDiv(mesh, order=2))
    field.Set(ng.CF((2*x + 3*y + z, x - y + 4*z, 4*x - 3*y + 2*z)))

    form = dg.TwoForm((field[0], field[1], field[2]), dim=3)
    derivative = dg.d(form)[0, 1, 2]
    # The increasing-index components are (q_x, q_y, q_z).
    # Their alternating derivative is d_x q_z - d_y q_y + d_z q_x.
    assert_l2_close(derivative, ng.CF(6), mesh, tol=2e-9)



def test_hcurl_exterior_derivative_has_positive_orientation_in_two_dimensions():
    mesh = MakeStructured2DMesh(quads=False, nx=2)
    field = ng.GridFunction(ng.HCurl(mesh, order=2))
    x, y = ng.x, ng.y
    field.Set(ng.CF((2*x + 3*y, 5*x + 7*y)))

    derivative = dg.d(dg.OneForm(field))

    assert derivative.degree == 2
    assert derivative.dim_space == 2
    assert_l2_close(derivative[0, 1], ng.CF(2), mesh, tol=2e-11)


@pytest.mark.parametrize("space_type, degree", [(ng.HCurl, 1), (ng.HDiv, 2)])
def test_native_exterior_derivative_gridfunction_archive(space_type, degree):
    mesh = _mesh(False)
    x, y, z = ng.x, ng.y, ng.z
    field = ng.GridFunction(space_type(mesh, order=2))
    field.Set(ng.CF((x + y, 2*x, 3*y + z)))
    derivative = dg.d(_as_form(field, degree))

    restored = pickle.loads(pickle.dumps(derivative))

    assert restored.degree == degree + 1
    assert restored.dim_space == 3
    assert any(
        "NativeFEExteriorDerivativeValue" in kind
        for kind in dg.CFStats(restored)["types"]
    )
    # The restored field owns the archived mesh. The original mesh is a
    # different owner and is evaluated through the numerical fallback.
    assert_l2_close(_independent(restored), _independent(derivative), mesh, tol=2e-10)


def test_hcurl_exterior_derivative_proxy_linearization():
    mesh = _mesh(False)
    space = ng.HCurl(mesh, order=2)
    trial, test = space.TnT()
    state = ng.GridFunction(space)
    state.Set(ng.CF((ng.x, 2*ng.x, 3*ng.y + ng.z)))

    du = _independent(dg.d(dg.OneForm(trial)))
    dv = _independent(dg.d(dg.OneForm(test)))
    nonlinear = ng.BilinearForm(space)
    nonlinear += (1 + ng.InnerProduct(du, du)) * ng.InnerProduct(du, dv) * ng.dx
    nonlinear.AssembleLinearization(state.vec)

    du = _native_derivative(trial, 1)
    dv = _native_derivative(test, 1)
    ds = _native_derivative(state, 1)
    tangent = (
        (1 + ng.InnerProduct(ds, ds)) * ng.InnerProduct(du, dv)
        + 2 * ng.InnerProduct(ds, du) * ng.InnerProduct(ds, dv)
    )
    reference = ng.BilinearForm(space)
    reference += tangent * ng.dx
    reference.Assemble()
    _assert_same_matrix(nonlinear.mat, reference.mat)


@pytest.mark.parametrize("simd", [False, True], ids=["scalar", "simd"])
@pytest.mark.parametrize("compiled", [False, True], ids=["direct", "graph"])
def test_frozen_hcurl_derivative_in_nonlinear_form(simd, compiled):
    mesh = _mesh(False)
    field = ng.GridFunction(ng.HCurl(mesh, order=2))
    field.Set(ng.CF((0, ng.x**2, ng.y)))
    space = ng.H1(mesh, order=1)
    trial, test = space.TnT()
    state = ng.GridFunction(space)
    state.Set(1 + ng.y)

    derivative = dg.d(dg.OneForm(field))[0, 1]
    integrand = derivative * trial**2 * test
    if compiled:
        integrand = integrand.Compile()
    integrator = ng.SymbolicBFI(integrand, simd_evaluate=simd)
    nonlinear = ng.BilinearForm(space)
    nonlinear += integrator
    nonlinear.AssembleLinearization(state.vec)

    tangent = ng.BilinearForm(space)
    tangent += 2 * ng.curl(field)[2] * state * trial * test * ng.dx
    tangent.Assemble()
    assert integrator.simd_evaluate == simd
    _assert_same_matrix(nonlinear.mat, tangent.mat)
