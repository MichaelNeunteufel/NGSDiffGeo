"""The geometric curvature operator is independent of metric representation."""
import ngsolve as ng
import ngsdiffgeo as dg
import numpy as np
import pytest
from ngsolve.meshes import MakeStructured2DMesh, MakeStructured3DMesh


@pytest.fixture(params=[2, 3])
def metric_case(request):
    dim = request.param
    mesh = (MakeStructured2DMesh(False, nx=1, ny=1) if dim == 2 else
            MakeStructured3DMesh(False, nx=1, ny=1, nz=1))
    coords = (ng.x, ng.y, ng.z)
    g = ng.CF(tuple(2 + coords[i]**2 if i == j else 0.2
                    for i in range(dim) for j in range(dim)), dims=(dim, dim))
    fes = ng.HCurlCurl(mesh, order=2)
    gf = ng.GridFunction(fes)
    gf.Set(g)
    assert ng.sqrt(ng.Integrate(ng.InnerProduct(gf-g, gf-g), mesh)) < 1e-12
    return dim, mesh, g, gf


def l2(cf, mesh):
    return ng.sqrt(ng.Integrate(ng.InnerProduct(cf, cf), mesh))


@pytest.mark.parametrize('sign', [False, True])
def test_curvature_metric_representations_and_identities(metric_case, sign):
    dim, mesh, g, gf = metric_case
    cf_manifold = dg.RiemannianManifold(g, change_riemann_sign=sign)
    regge = dg.RiemannianManifold(gf, change_riemann_sign=sign)
    assert l2(cf_manifold.Curvature-regge.Curvature, mesh) < 2e-7
    assert l2(regge.Curvature-gf.Operator('curvature')/ng.Det(gf), mesh) < 1e-12
    for mf in (cf_manifold, regge):
        if dim == 2:
            assert isinstance(mf.Curvature, dg.ScalarField)
            assert l2(mf.Gauss-mf.Curvature, mesh) < 1e-12
            assert l2(mf.Gauss-0.5*mf.Scalar, mesh) < 2e-7
        else:
            assert mf.Curvature.covariant_indices == '00'
            assert l2(mf.Curvature + mf.Raise(mf.Einstein, [0, 1]), mesh) < 2e-7
        assert l2(mf.Curvature.Compile()-mf.Curvature, mesh) < 1e-12


@pytest.mark.parametrize('sign', [False, True])
def test_proxy_curvature_matches_gridfunction(metric_case, sign):
    dim, mesh, g, gf = metric_case
    trial = gf.space.TrialFunction()
    proxy = dg.RiemannianManifold(trial, change_riemann_sign=sign)
    regge = dg.RiemannianManifold(gf, change_riemann_sign=sign)
    assert tuple(proxy.Curvature.dims) == (() if dim == 2 else (dim, dim))
    # Energy supplies all nonlinear native proxy values from the metric state.
    energy = ng.BilinearForm(gf.space)
    energy += ng.Variation(ng.InnerProduct(proxy.Curvature, proxy.Curvature)*ng.dx(bonus_intorder=16))
    expected = ng.Integrate(ng.InnerProduct(regge.Curvature, regge.Curvature), mesh, order=20)
    assert energy.Energy(gf.vec) == pytest.approx(expected, rel=1e-10, abs=1e-12)
    normalized = ng.Integrate(ng.InnerProduct(gf.Operator('curvature'),
                                             gf.Operator('curvature'))/ng.Det(gf)**2, mesh, order=20)
    assert energy.Energy(gf.vec) == pytest.approx(normalized, rel=1e-10, abs=1e-12)
    if dim == 2:
        assert isinstance(proxy.Curvature, dg.ScalarField)
        gauss_energy = ng.BilinearForm(gf.space)
        gauss_energy += ng.Variation(proxy.Gauss**2*ng.dx(bonus_intorder=16))
        assert gauss_energy.Energy(gf.vec) == pytest.approx(normalized, rel=1e-10, abs=1e-12)


def test_inward_sff_matches_outward_paper_convention():
    mesh = MakeStructured3DMesh(False, nx=1, ny=1, nz=1)
    # For g = a(x)^2 I, the left face has outward-paper II_yy = -a'(0) = -1.
    g = (1 + ng.x)**2 * ng.Id(3)
    mf = dg.RiemannianManifold(g, normal_sign=-1)
    left = ng.IfPos(1e-8 - ng.x, 1, 0)
    faces = ng.dx(element_boundary=True)

    assert ng.Integrate(left * (mf.normal[0] - 1)**2 * faces, mesh) < 1e-10
    assert ng.Integrate(left * (mf.SFF.coef[1, 1] + 1)**2 * faces, mesh) < 1e-10
    assert ng.Integrate(left * (mf.MeanCurvature + 2)**2 * faces, mesh) < 1e-10

    normal_flat = mf.Lower(mf.normal)
    normal_square = dg.DoubleForm(
        dg.TensorProduct(normal_flat, normal_flat), p=1, q=1, dim=3
    )
    q_facet = mf.Raise(mf.star(dg.Wedge(normal_square, mf.SFF)), [0, 1])
    einstein_facet = mf.Raise(mf.S(mf.SFF), [0, 1], vb=ng.BND)
    difference = q_facet.coef + einstein_facet.coef
    assert ng.Integrate(ng.InnerProduct(difference, difference) * faces, mesh) < 1e-10


@pytest.mark.parametrize("normal_sign", [1, -1])
def test_curved_sff_on_quadratic_paraboloid(normal_sign):
    curvature = 0.6
    mesh = MakeStructured3DMesh(
        hexes=False, nx=1, ny=1, nz=1, secondorder=True,
        mapping=lambda x, y, z: (x, y, z + 0.5 * curvature * (x**2 + y**2)),
    )
    metric = ng.CF((2, 0.3, 0.2, 0.3, 3, 0.4, 0.2, 0.4, 4), dims=(3, 3))
    manifold = dg.RiemannianManifold(metric, normal_sign=normal_sign)
    tangent_x = ng.CF((1, 0, curvature * ng.x))
    tangent_y = ng.CF((0, 1, curvature * ng.y))
    normal_covector = ng.CF((-curvature * ng.x, -curvature * ng.y, 1))
    normal = ng.Inv(metric) * normal_covector
    # The quadratic graph has F_xx = F_yy = curvature * e_z and F_xy = 0.
    expected_diagonal = normal_sign * curvature / ng.sqrt(ng.InnerProduct(normal_covector, normal))
    gram_xx = ng.InnerProduct(metric * tangent_x, tangent_x)
    gram_xy = ng.InnerProduct(metric * tangent_x, tangent_y)
    gram_yy = ng.InnerProduct(metric * tangent_y, tangent_y)
    expected_mean = expected_diagonal * (gram_xx + gram_yy) / (gram_xx * gram_yy - gram_xy**2)

    sff = manifold.SFF.coef
    off_diagonal = ng.InnerProduct(tangent_x, sff * tangent_y)
    normal_component = sff * normal
    error = (
        (ng.InnerProduct(tangent_x, sff * tangent_x) - expected_diagonal)**2
        + (ng.InnerProduct(tangent_y, sff * tangent_y) - expected_diagonal)**2
        + off_diagonal**2
        + ng.InnerProduct(normal_component, normal_component)
        + (manifold.MeanCurvature - expected_mean)**2
    )

    top = ng.ds("top", bonus_intorder=8)
    graph_distance = ng.z - 1 - 0.5 * curvature * (ng.x**2 + ng.y**2)
    on_top = ng.IfPos(1e-12 - graph_distance**2, 1, 0)
    element_facets = ng.dx(element_boundary=True, bonus_intorder=8)
    area = ng.Integrate(ng.CF(1) * top, mesh)
    assert area > 1
    assert ng.Integrate(on_top * element_facets, mesh) == pytest.approx(area, abs=1e-11)
    assert ng.Integrate(error * top, mesh) < 1e-18
    assert ng.Integrate(on_top * error * element_facets, mesh) < 1e-18


@pytest.fixture(params=[2, 3], ids=["2d", "3d"])
def warped_metric_case(request, make_unit_square_mesh, make_unit_cube_mesh):
    dim = request.param
    if dim == 2:
        mesh = make_unit_square_mesh(maxh=0.6)
        point = mesh(0.31, 0.39)
    else:
        mesh = make_unit_cube_mesh(maxh=0.7)
        point = mesh(0.31, 0.39, 0.27)
    metric = ng.CF(
        tuple(
            1 + (ng.x - 0.31)**2 if i == j == 1 else int(i == j)
            for i in range(dim) for j in range(dim)
        ),
        dims=(dim, dim),
    )
    mixed = np.array(((2, 1, 3), (1, -1, 4), (3, 4, 5)))[:dim, :dim]
    return metric, mixed, point


@pytest.mark.parametrize("change_sign", [False, True])
def test_lichnerowicz_annihilates_parallel_metric(warped_metric_case, change_sign):
    metric, _, point = warped_metric_case
    manifold = dg.RiemannianManifold(metric, change_riemann_sign=change_sign)
    result = manifold.LichnerowiczLaplacian(dg.TensorField(metric, "11"))

    assert result.covariant_indices == "11"
    np.testing.assert_allclose(result(point), 0, rtol=0, atol=1e-8)


@pytest.mark.parametrize("change_sign", [False, True])
def test_lichnerowicz_on_nondiagonal_curvature_direction(warped_metric_case, change_sign):
    metric, direction, point = warped_metric_case
    dim = len(direction)
    form = dg.TensorField(ng.CF(tuple(direction.ravel().tolist()), dims=(dim, dim)), "11")
    manifold = dg.RiemannianManifold(metric, change_riemann_sign=change_sign)

    # At x=0.31 the Christoffel symbols vanish, but their derivatives do not.
    # The rough Laplacian is -YH-HY, and the warped two-plane has curvature -1.
    plane = np.diag([1, 1] + [0] * (dim - 2))
    y_slot = np.diag([0, 1] + [0] * (dim - 2))
    rough = -y_slot @ direction - direction @ y_slot
    curvature = np.trace(plane @ direction) * plane - plane @ direction @ plane
    expected = rough - 2 * curvature + plane @ direction + direction @ plane

    result = manifold.LichnerowiczLaplacian(form)
    np.testing.assert_allclose(result(point), expected.ravel(), rtol=0, atol=1e-6)


@pytest.mark.parametrize("change_sign", [False, True])
@pytest.mark.parametrize("metric_variation", [False, True], ids=["mixed", "metric"])
def test_curvature_linearizations_match_centered_difference(
    warped_metric_case, change_sign, metric_variation
):
    metric, mixed, point = warped_metric_case
    dim = len(mixed)
    coefficient = (
        metric if metric_variation else ng.CF(tuple(mixed.ravel().tolist()), dims=(dim, dim))
    )
    variation = dg.TensorField(coefficient, "11")
    manifold = dg.RiemannianManifold(metric, change_riemann_sign=change_sign)
    trace = manifold.Trace(variation)
    ricci_derivative = -0.5 * (
        manifold.LichnerowiczLaplacian(variation)
        + manifold.CovHessian(trace)
        - 2 * manifold.CovDef(manifold.CovDiv(variation))
    )
    scalar_derivative = (
        manifold.CovDiv(manifold.CovDiv(manifold.S(variation)))
        - manifold.InnerProduct(manifold.Ricci, variation)
    )
    einstein_derivative = ricci_derivative - 0.5 * (
        scalar_derivative * metric + manifold.Scalar * variation
    )
    volume = manifold.VolumeForm(ng.VOL)
    density_derivative = (einstein_derivative + 0.5 * trace * manifold.Einstein) * volume

    step = 5e-5
    plus = dg.RiemannianManifold(metric + step * coefficient, change_riemann_sign=change_sign)
    minus = dg.RiemannianManifold(metric - step * coefficient, change_riemann_sign=change_sign)
    plus_density = plus.Einstein * plus.VolumeForm(ng.VOL)
    minus_density = minus.Einstein * minus.VolumeForm(ng.VOL)
    for derivative, upper, lower in (
        (ricci_derivative, plus.Ricci, minus.Ricci),
        (einstein_derivative, plus.Einstein, minus.Einstein),
        (density_derivative, plus_density, minus_density),
    ):
        expected = (np.array(upper(point)) - np.array(lower(point))) / (2 * step)
        np.testing.assert_allclose(derivative(point), expected, rtol=0, atol=1e-6)

    # Tutorial 12 also expresses the density variation using CovEin.
    sigma_form = dg.DoubleForm(coefficient, p=1, q=1, dim=dim)
    curvature_term = manifold.TraceSigma(manifold.Riemann, sigma_form)
    if change_sign:
        curvature_term = -curvature_term
    ricci_action = ng.Sym(manifold.Ricci.coef * manifold.Raise(variation, 0).coef)
    reduced_density_derivative = (
        manifold.CovEin(variation)
        + curvature_term
        + 0.5 * manifold.InnerProduct(manifold.Ricci, variation) * metric
        + 0.5 * trace * manifold.Ricci
        + ricci_action
        - 0.5 * manifold.Scalar * variation
        - 0.25 * trace * manifold.Scalar * metric
    ) * volume
    expected_density = (np.array(plus_density(point)) - np.array(minus_density(point))) / (2 * step)
    np.testing.assert_allclose(reduced_density_derivative(point), expected_density, rtol=0, atol=1e-6)


@pytest.mark.parametrize("change_sign", [False, True])
def test_signed_proxy_curvature(change_sign):
    mesh = MakeStructured3DMesh(False, nx=1, ny=1, nz=1)
    metric = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
    metric.Set(ng.CF((1, 0, 0, 0, 1 + ng.x**2, 0, 0, 0, 1), dims=(3, 3)))
    manifold = dg.RiemannianManifold(
        metric.space.TrialFunction(), change_riemann_sign=change_sign
    )

    def signed_integral(component):
        form = ng.BilinearForm(metric.space)
        form += ng.Variation(component * ng.dx(bonus_intorder=18))
        return form.Energy(metric.vec)

    # For g = dx² + f² dy² + dz², only the xy-plane is curved.
    # With f = sqrt(1+x²), K = -f''/f and R_xyyx = f² K by default.
    riemann = np.pi / 4 if change_sign else -np.pi / 4
    curvature = -0.25 - np.pi / 8
    for component, expected in (
        (manifold.Riemann[0, 1, 1, 0], riemann),
        (manifold.Curvature[2, 2], curvature),
        (manifold.Ricci[0, 0], curvature),
        (manifold.Scalar, 2 * curvature),
        (manifold.Einstein[2, 2], -curvature),
    ):
        assert signed_integral(component) == pytest.approx(expected, abs=1e-10)
