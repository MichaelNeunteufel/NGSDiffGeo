"""The matrix incompatibility represents two covariant derivatives."""

from itertools import permutations

import ngsolve as ng
import ngsdiffgeo as dg
import pytest
from netgen.meshing import Element3D, MeshPoint, Pnt
from netgen.meshing import Mesh as NetgenMesh
from netgen.occ import unit_cube, unit_square


def levi_civita(indices):
    if len(set(indices)) != len(indices):
        return 0
    inversions = sum(a > b for i, a in enumerate(indices) for b in indices[i + 1:])
    return (-1) ** inversions


def constant_metric_inc(sigma, metric, dim):
    """Independent component formula; constant metrics have zero connection."""
    coordinates = (ng.x, ng.y, ng.z)
    if dim == 2:
        return (
            sigma[1, 1].Diff(ng.x).Diff(ng.x)
            - sigma[1, 0].Diff(ng.x).Diff(ng.y)
            - sigma[0, 1].Diff(ng.y).Diff(ng.x)
            + sigma[0, 0].Diff(ng.y).Diff(ng.y)
        ) / ng.Det(metric)
    components = []
    for i in range(dim):
        for j in range(dim):
            value = ng.CF(0)
            for a, b in permutations(range(dim), 2):
                for c, d in permutations(range(dim), 2):
                    sign = levi_civita((i, a, b)) * levi_civita((j, c, d))
                    if sign:
                        value += sign * sigma[b, d].Diff(coordinates[c]).Diff(coordinates[a])
            components.append(value / ng.Det(metric))
    return ng.CF(tuple(components), dims=(dim, dim))


@pytest.fixture(params=[2, 3])
def geometry(request):
    dim = request.param
    shape = unit_square if dim == 2 else unit_cube
    return dim, ng.Mesh(shape.GenerateMesh(maxh=1))


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("anisotropic", [False, True])
def test_covinc_matrix_constant_metric(geometry, degree, anisotropic):
    dim, mesh = geometry
    metric = ng.CF(tuple(
        (2 + i if i == j else 0.2) if anisotropic else int(i == j)
        for i in range(dim) for j in range(dim)
    ), dims=(dim, dim))
    manifold = dg.RiemannianManifold(metric)
    # Deliberately nonsymmetric: transposing the output must be detectable.
    sigma = ng.CF(tuple((
        (i + 1) * (j + 2) * ng.x**degree
        + (2 * i - j + 1) * ng.y**degree
        + ((i - j) * ng.x * ng.y if degree == 2 else 0)
        ) / dim**2
        for i in range(dim) for j in range(dim)
    ), dims=(dim, dim))
    result = manifold.CovInc(dg.TensorField(sigma, "11"), matrix=True)
    expected = constant_metric_inc(sigma, metric, dim)
    assert tuple(result.dims) == (() if dim == 2 else (dim, dim))
    assert result.covariant_indices == ("" if dim == 2 else "00")
    for value in (result, result.Compile()):
        difference = value - expected
        error = ng.sqrt(ng.Integrate(ng.InnerProduct(difference, difference), mesh))
        assert error < 3e-7


@pytest.mark.parametrize("simd", [False, True])
def test_covinc_linear_regression_and_quadratic_normalization(simd):
    mesh = ng.Mesh(unit_cube.GenerateMesh(maxh=1))
    manifold = dg.RiemannianManifold(ng.Id(3))
    space = ng.L2(mesh, order=0)
    test = space.TestFunction()
    for degree, expected in ((1, 0), (2, 2)):
        sigma = dg.TensorField(ng.CF(tuple(
            ng.x**degree if i == j == 1 else 0
            for i in range(3) for j in range(3)
        ), dims=(3, 3)), "11")
        result = manifold.CovInc(sigma, matrix=True)
        reference = ng.CF(tuple(expected if i == j == 2 else 0
                                for i in range(3) for j in range(3)), dims=(3, 3))
        difference = result - reference
        assert ng.sqrt(ng.Integrate(ng.InnerProduct(difference, difference), mesh)) < 3e-8
        linear = ng.LinearForm(space)
        integrator = ng.SymbolicLFI(result[2, 2] * test, simd_evaluate=simd)
        linear += integrator
        linear.Assemble()
        assert integrator.simd_evaluate is simd
        assert sum(linear.vec.FV().NumPy()) == pytest.approx(expected, abs=3e-8)


@pytest.mark.parametrize(
    ("shear", "diagonal"),
    [(0, 1), (ng.x * ng.y, ng.x**2)],
    ids=["constant", "quadratic-compatible"],
)
def test_covinc_matrix_vanishes_for_compatible_strains(shear, diagonal):
    mesh = ng.Mesh(unit_cube.GenerateMesh(maxh=1))
    manifold = dg.RiemannianManifold(ng.Id(3))
    # These are sym gradients of (0, y, 0) and (0, x**2 * y, 0).
    sigma = ng.CF((0, shear, 0, shear, diagonal, 0, 0, 0, 0), dims=(3, 3))
    result = manifold.CovInc(dg.TensorField(sigma, "11"), matrix=True)
    assert ng.sqrt(ng.Integrate(ng.InnerProduct(result, result), mesh)) < 3e-8


@pytest.mark.parametrize(
    "matrix_space",
    [False, pytest.param(True, marks=pytest.mark.slow_integration)],
    ids=["scalar-H1", "matrix-H1"],
)
@pytest.mark.parametrize("curved", [False, True], ids=["flat", "curved"])
def test_covinc_matrix_assembles_h1_proxies(matrix_space, curved):
    netgen_mesh = NetgenMesh(dim=3)
    points = [
        netgen_mesh.Add(MeshPoint(Pnt(*coordinates)))
        for coordinates in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    ]
    netgen_mesh.SetMaterial(1, "domain")
    netgen_mesh.Add(Element3D(1, points))
    mesh = ng.Mesh(netgen_mesh)
    scale = 1 + ng.x
    metric = ((scale**2) if curved else 1) * ng.Id(3)
    manifold = dg.RiemannianManifold(metric)
    component = ng.CF((0, 0, 0, 0, 1, 0, 0, 0, 0), dims=(3, 3))
    space = ng.H1(mesh, order=2)
    if matrix_space:
        space = ng.MatrixValued(space)
    trial = space.TrialFunction()
    field = ng.GridFunction(space)
    field.Set(ng.x**2 * component if matrix_space else ng.x**2)
    tensor = trial if matrix_space else trial * component
    result = manifold.CovInc(dg.TensorField(scale * tensor, "11"), matrix=True)
    assert result.covariant_indices == "00"

    test_space = ng.NumberSpace(mesh)
    test = test_space.TestFunction()
    rule = ng.IntegrationRule(ng.ET.TET, 1)
    form = ng.BilinearForm(trialspace=space, testspace=test_space)
    integrator = ng.SymbolicBFI(result[2, 2] * test, simd_evaluate=False)
    integrator.SetIntegrationRule(ng.ET.TET, rule)
    form += integrator
    form.Assemble()

    # For sigma_11 = f(x) and g = (1 + x)^2 I, this component is
    # (f'' - 3 f'/(1 + x) + 3 f/(1 + x)^2)/(1 + x)^6.
    expected = 2 / scale**6 if curved else 2 + 6 * ng.x
    reference = ng.LinearForm(test_space)
    reference_integrator = ng.SymbolicLFI(expected * test, simd_evaluate=False)
    reference_integrator.SetIntegrationRule(ng.ET.TET, rule)
    reference += reference_integrator
    reference.Assemble()
    residual = reference.vec.CreateVector()
    residual.data = form.mat * field.vec - reference.vec
    assert ng.Norm(residual) < 1e-8


def test_covinc_matrix_curved_metric_dual_and_parallel_tensor():
    mesh = ng.Mesh(unit_cube.GenerateMesh(maxh=1))
    metric = (1 + ng.x)**2 * ng.Id(3)
    manifold = dg.RiemannianManifold(metric)
    sigma = dg.TensorField(ng.CF((ng.y, ng.x, 0, 2 * ng.x, ng.x**2, ng.z,
                                  ng.y, 0, 1 + ng.z), dims=(3, 3)), "11")
    full = dg.DoubleForm(manifold.CovInc(sigma), p=2, q=2, dim=3)
    dual = -4 * manifold.Raise(manifold.star(full), [0, 1])
    matrix = manifold.CovInc(sigma, matrix=True)
    error = matrix - dual
    assert ng.sqrt(ng.Integrate(ng.InnerProduct(error, error), mesh)) < 3e-7
    parallel = manifold.CovInc(manifold.G, matrix=True)
    assert ng.sqrt(ng.Integrate(ng.InnerProduct(parallel, parallel), mesh)) < 3e-7


def test_covinc_matrix_curved_metric_component_reference():
    mesh = ng.Mesh(unit_cube.GenerateMesh(maxh=1))
    manifold = dg.RiemannianManifold((1 + ng.x)**2 * ng.Id(3))
    sigma = dg.TensorField(ng.CF((0, 1, 0, 0, 0, 0, 0, 0, 0), dims=(3, 3)), "11")
    # Direct Christoffel/component differentiation for sigma_01=1.
    # The two off-diagonal entries differ, detecting an output transpose.
    reference = ng.CF((0, -1, 0, -2, 0, 0, 0, 0, 0), dims=(3, 3)) / (1 + ng.x)**8
    difference = manifold.CovInc(sigma, matrix=True) - reference
    assert ng.sqrt(ng.Integrate(ng.InnerProduct(difference, difference), mesh)) < 3e-8


@pytest.mark.parametrize("curved", [False, True], ids=["flat", "curved"])
def test_covinc_matrix_and_two_row_curls_derivative_order(curved):
    mesh = ng.Mesh(unit_cube.GenerateMesh(maxh=1))
    center = 0.31
    point = mesh(center, 0.29, 0.27)
    offset = ng.x - center

    if curved:
        metric = ng.CF((1, 0, 0, 0, 1 + offset**2, 0, 0, 0, 1), dims=(3, 3))
        shear = 1
        # At x=center, g=I and Gamma=0. The x derivatives of Gamma^y_xy
        # and Gamma^y_yx are one. With sigma_yz=sigma_zy=1, the ordered
        # Hessian entries H_xx,yz, H_xx,zy, H_xy,xz and H_xy,zx are -1.
        # The two contractions give E_zy and E_yz, respectively.
        expected_matrix = (0, 0, 0, 0, 0, 0, 0, 1, 0)
        expected_second_curl = (0, 0, 0, 0, 0, 1, 0, 0, 0)
    else:
        metric = ng.Id(3)
        shear = 0.5 * offset**2
        # The two ordinary x derivatives of the shear give unit entries in
        # H_xx,yz and H_xx,zy. Both contractions give -E_yz - E_zy.
        expected_matrix = (0, 0, 0, 0, 0, -1, 0, -1, 0)
        expected_second_curl = expected_matrix

    manifold = dg.RiemannianManifold(metric)
    sigma = dg.TensorField(ng.CF((0, 0, 0, 0, 0, shear, 0, shear, 0), dims=(3, 3)), "11")
    matrix = manifold.Lower(manifold.CovInc(sigma, matrix=True), [0, 1])
    first_curl = manifold.Lower(manifold.CovCurl(sigma), 1)
    second_curl = manifold.Lower(manifold.CovCurl(manifold.Transpose(first_curl)), 1)

    assert matrix(point) == pytest.approx(expected_matrix, rel=0, abs=1e-10)
    assert second_curl(point) == pytest.approx(expected_second_curl, rel=0, abs=1e-10)


@pytest.mark.parametrize("matrix", [False, True])
def test_covinc_requires_covariant_rank_two(matrix):
    manifold = dg.RiemannianManifold(ng.Id(3))
    for field in (dg.TensorField(ng.Id(3), "10"),
                  dg.TensorField(ng.CF(tuple(range(27)), dims=(3, 3, 3)), "111")):
        with pytest.raises(Exception, match="CovInc: expected a covariant rank-two tensor"):
            manifold.CovInc(field, matrix=matrix)
