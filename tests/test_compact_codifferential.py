"""Check the compact 3D codifferential against the Hodge composition."""

import pickle

import pytest
from netgen.occ import OCCGeometry, Pnt, Sphere
import ngsolve as ng
import ngsdiffgeo as dg

from tests._helpers import assert_l2_close


def _metric(parameter=0):
    x, y, z = ng.x, ng.y, ng.z
    g01 = 0.1 + 0.05*z
    g02 = 0.12 + 0.04*y
    g12 = 0.08 + 0.03*x
    return ng.CF(
        (2 + 0.3*x + parameter, g01, g02,
         g01, 2.5 + 0.4*y, g12,
         g02, g12, 3 + 0.5*z),
        dims=(3, 3),
    )


def _components(parameter=0):
    x, y, z = ng.x, ng.y, ng.z
    return 1 + x*y + parameter*(1 + x), 2 + x*z + y, 3 + y*z + z*z


def _star_delta(manifold, form):
    return manifold.star(dg.d(manifold.star(form)))


def _uses_direct_codifferential(coefficient):
    return any("CompactCoderivative" in name for name in dg.CFStats(coefficient)["types"])


@pytest.mark.parametrize(
    "realcompile",
    [pytest.param(False, id="graph"), pytest.param(True, marks=pytest.mark.native_jit, id="native")],
)
def test_compact_codifferential_matches_hodge_composition(make_unit_cube_mesh, realcompile):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(_metric())
    form = dg.KForm.from_independent(_components(), k=2, dim=3)
    result = manifold.delta(form)
    expected = _star_delta(manifold, form)

    graph_types = dg.CFStats(result)["types"]
    assert any("CompactCoderivative" in name for name in graph_types)
    assert not any("CompiledCoefficientFunction" in name for name in graph_types), (
        "Outer graphs must reuse the precomputed numerical codifferential"
    )
    assert isinstance(result, dg.OneForm)
    assert result.dim_space == 3
    assert tuple(result.dims) == (3,)
    assert_l2_close(result, expected, mesh, tol=2e-8)
    assert_l2_close(
        result.Compile(realcompile=realcompile, wait=True, maxderiv=0),
        expected,
        mesh,
        tol=2e-8,
    )


def test_compact_codifferential_differentiates_shared_parameter(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    parameter = ng.Parameter(0.2)
    manifold = dg.RiemannianManifold(_metric(parameter))
    form = dg.KForm.from_independent(_components(parameter), k=2, dim=3)
    result = manifold.delta(form)
    expected = _star_delta(manifold, form)

    assert _uses_direct_codifferential(result)
    direction = 1 + ng.x
    assert_l2_close(result.Diff(parameter, direction), expected.Diff(parameter, direction), mesh, tol=2e-8)
    assert_l2_close(result.Diff(parameter), expected.Diff(parameter), mesh, tol=2e-8)

    parameter.Set(0.6)
    assert_l2_close(result, expected, mesh, tol=2e-8)


def test_compact_codifferential_retains_full_form_replacements(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(_metric())
    form = dg.KForm.from_independent(_components(), k=2, dim=3)
    result = manifold.delta(form)
    # A direction supplied for the whole form can contain arbitrary tensor entries.
    direction = ng.CF(
        (ng.x, ng.y, 1 + ng.z,
         2*ng.x, ng.y*ng.z, 3 + ng.x,
         ng.x*ng.y, 1 + ng.z*ng.z, ng.z),
        dims=(3, 3),
    )
    expected = _star_delta(manifold, dg.TwoForm(direction, dim=3))

    assert _uses_direct_codifferential(result)
    assert_l2_close(result.Diff(form, direction), expected, mesh, tol=2e-8)
    assert_l2_close(result.Replace({form: direction}), expected, mesh, tol=2e-8)

    restored_form, restored_result = pickle.loads(pickle.dumps((form, result)))
    assert_l2_close(restored_result, result, mesh, tol=2e-8)
    assert_l2_close(restored_result.Replace({restored_form: direction}), expected, mesh, tol=2e-8)


def test_compact_codifferential_uses_hodge_path_for_grid_function(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    coefficients = ng.GridFunction(ng.VectorH1(mesh, order=2))
    coefficients.Set(ng.CF(_components()))
    manifold = dg.RiemannianManifold(_metric())
    form = dg.KForm.from_independent(coefficients, k=2, dim=3)

    result = manifold.delta(form)
    assert not _uses_direct_codifferential(result)
    assert_l2_close(result, _star_delta(manifold, form), mesh, tol=2e-8)


def test_compact_codifferential_uses_hodge_path_for_constant_metric(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(ng.Id(3))
    form = dg.KForm.from_independent(_components(), k=2, dim=3)

    result = manifold.delta(form)
    assert not _uses_direct_codifferential(result)
    assert_l2_close(result, _star_delta(manifold, form), mesh, tol=2e-8)


def test_compact_codifferential_on_curved_boundary():
    geometry = OCCGeometry(Sphere(Pnt(0, 0, 0), 1))
    mesh = ng.Mesh(geometry.GenerateMesh(maxh=0.8)).Curve(3)
    manifold = dg.RiemannianManifold(_metric())
    form = dg.KForm.from_independent(_components(), k=2, dim=3)

    error = manifold.delta(form) - _star_delta(manifold, form)
    squared_error = ng.Integrate(ng.InnerProduct(error, error), mesh, ng.BND, order=6)
    assert squared_error < (2e-8)**2


def _cubic_one_form_and_derivative():
    x, y, z = ng.x, ng.y, ng.z
    one_form = (
        x*y*y + 2*y*z*z,
        2*x*x*y + 3*x*z*z,
        x*y*y + 5*x*y*z + z*x*x,
    )
    # Public independent components are ordered as (01, 02, 12).
    derivative = (2*x*y + z*z, y*y + y*z + 2*z*x, 2*x*y - x*z)
    return one_form, derivative


@pytest.mark.parametrize(
    "realcompile",
    [pytest.param(False, id="graph"), pytest.param(True, marks=pytest.mark.native_jit, id="native")],
)
def test_compact_codifferential_of_exterior_derivative_uses_exact_coordinates(
    make_unit_cube_mesh, realcompile,
):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(_metric())
    components, derivative = _cubic_one_form_and_derivative()
    amplitude = ng.Parameter(0.7)
    alpha = dg.OneForm(tuple(amplitude * component for component in components))
    explicit_d = dg.TwoForm(derivative, dim=3)

    result = manifold.delta(dg.d(alpha))
    expected = manifold.delta(explicit_d)

    assert _uses_direct_codifferential(result)
    assert not any("GradCoefficientFunction" in name for name in dg.CFStats(result)["types"])
    assert_l2_close(result, amplitude * expected, mesh, tol=5e-13)
    assert_l2_close(result, amplitude * _star_delta(manifold, explicit_d), mesh, tol=1e-9)

    compiled = result.Compile(realcompile=realcompile, wait=True, maxderiv=0)
    assert_l2_close(compiled, amplitude * expected, mesh, tol=5e-13)
    amplitude.Set(1.2)
    assert_l2_close(compiled, amplitude * expected, mesh, tol=5e-13)


def test_codifferential_of_exterior_derivative_keeps_unsupported_fallback(
    make_unit_cube_mesh,
):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(_metric())
    components, derivative = _cubic_one_form_and_derivative()
    # The extra branch is inactive throughout the cube and its stencil points.
    extra = ng.IfPos(ng.x - 2, ng.y * ng.z, 0)
    alpha = dg.OneForm((components[0] + extra, *components[1:]))
    explicit_d = dg.TwoForm(derivative, dim=3)

    d_alpha = dg.d(alpha)
    result = manifold.delta(d_alpha)

    assert not _uses_direct_codifferential(result)
    assert_l2_close(result, _star_delta(manifold, d_alpha), mesh, tol=5e-13)
    # The original fallback differentiates twice with a numerical stencil.
    assert_l2_close(result, manifold.delta(explicit_d), mesh, tol=1e-7)


def test_compact_codifferential_of_exterior_derivative_on_curved_boundary():
    geometry = OCCGeometry(Sphere(Pnt(0, 0, 0), 1))
    mesh = ng.Mesh(geometry.GenerateMesh(maxh=0.8)).Curve(3)
    x, y, z = ng.x, ng.y, ng.z
    scale = 2 + x/4 + y/5 + z/6
    manifold = dg.RiemannianManifold(scale * ng.Id(3))
    components, (mu01, mu02, mu12) = _cubic_one_form_and_derivative()

    dual = ng.CF((mu12, -mu02, mu01))
    curl_dual = ng.CF((4*x + y, -x - 2*y, -2*z - 2*x))
    grad_scale = ng.CF((0.25, 0.2, 1/6))
    # For g = scale * I, delta(mu) is curl(dual / sqrt(scale)) / sqrt(scale).
    expected = curl_dual / scale - ng.Cross(grad_scale, dual) / (2*scale*scale)
    error = manifold.delta(dg.d(dg.OneForm(components))) - expected

    squared_error = ng.Integrate(ng.InnerProduct(error, error), mesh, ng.BND, order=6)
    assert squared_error < (2e-10)**2
