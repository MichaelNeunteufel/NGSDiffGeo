"""Full ambient derivatives retain their normal part on true boundary rules."""

import pickle
from math import asinh, sqrt

import ngsdiffgeo as dg
import ngsolve as ng
import pytest
from netgen.occ import Circle, Glue, OCCGeometry, Pnt, Rectangle, Sphere, X
from ngsolve.meshes import (
    MakeStructured2DMesh,
    MakeStructured3DMesh,
    MakeStructuredSurfaceMesh,
)


def _mesh(dim, tensor_product=False):
    if dim == 2:
        return MakeStructured2DMesh(tensor_product, nx=2, ny=2)
    return MakeStructured3DMesh(tensor_product, nx=1, ny=1, nz=1)


def _boundary_form_integral(coefficient, mesh, simd):
    space = ng.NumberSpace(mesh)
    trial, test = space.TnT()
    integrator = ng.SymbolicBFI(
        coefficient * trial * test,
        ng.BND,
        simd_evaluate=simd,
        bonus_intorder=10,
    )
    form = ng.BilinearForm(space)
    form += integrator
    form.Assemble()
    return ng.Norm(form.mat.AsVector()), integrator.simd_evaluate


def _polynomial(dim):
    coordinates = (ng.x, ng.y, ng.z)[:dim]
    value = sum((i + 1) * coordinate**3 for i, coordinate in enumerate(coordinates))
    gradient = ng.CF(tuple(3 * (i + 1) * coordinate**2
                           for i, coordinate in enumerate(coordinates)))
    return value, gradient


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("tensor_product", [False, True])
@pytest.mark.parametrize("simd", [False, True])
def test_ambient_gradient_on_true_boundary(dim, tensor_product, simd):
    mesh = _mesh(dim, tensor_product)
    value, expected = _polynomial(dim)
    gradient = dg.GradCF(value, dim)
    difference = gradient - expected
    error = ng.InnerProduct(difference, difference)

    integral, simd_enabled = _boundary_form_integral(error, mesh, simd)

    assert integral < 2e-17
    assert simd_enabled == simd
    # This assertion reaches ds directly, rather than all element boundaries.
    assert abs(ng.Integrate(error * ng.ds, mesh)) < 2e-17


@pytest.mark.parametrize("material", ["left", "right"])
@pytest.mark.parametrize("compiled", [False, True])
def test_nested_gradient_uses_defined_side_at_material_interface(material, compiled):
    left = Rectangle(1, 1).Face()
    left.name = "left"
    left.edges.Max(X).name = "interface"
    right = Rectangle(1, 1).Face().Move((1, 0, 0))
    right.name = "right"
    right.edges.Min(X).name = "interface"
    geometry = OCCGeometry(Glue([left, right]), dim=2)
    mesh = ng.Mesh(geometry.GenerateMesh(maxh=0.5))
    interface = ng.ds(definedon=mesh.Boundaries("interface"))

    value = mesh.MaterialCF({material: ng.x**2 + ng.y**2})
    hessian = dg.GradCF(2 * dg.GradCF(value, 2), 2)
    if compiled:
        hessian = hessian.Compile()
    difference = hessian - 4 * ng.Id(2)
    squared_error = ng.InnerProduct(difference, difference)

    assert ng.Integrate(ng.CF(1) * interface, mesh) == pytest.approx(1)
    assert ng.Integrate(squared_error * interface, mesh) < 1e-11


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("simd", [False, True])
def test_gridfunction_normal_derivative_on_true_boundary(dim, simd):
    mesh = _mesh(dim)
    value, expected = _polynomial(dim)
    field = ng.GridFunction(ng.H1(mesh, order=3))
    field.Set(value)
    gradient = dg.GradCF(field, dim)
    normal = ng.specialcf.normal(dim)
    error = ng.InnerProduct(gradient - expected, normal)**2

    integral, simd_enabled = _boundary_form_integral(error, mesh, simd)

    assert integral < 2e-17
    assert simd_enabled == simd


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    "mode",
    [
        "graph",
        pytest.param("native", marks=pytest.mark.native_jit),
        "pickled-graph",
    ],
)
def test_compiled_gradient_of_volume_only_operator_on_true_boundary(dim, mode):
    mesh = _mesh(dim)
    value, _ = _polynomial(dim)
    field = ng.GridFunction(ng.L2(mesh, order=3))
    field.Set(value)
    # This native derivative has no boundary evaluator. GradCF must sample
    # it in the adjacent volume, including through a semantic scalar wrapper.
    source = dg.ScalarField(ng.grad(field)[0], dim=dim)
    gradient = dg.GradCF(source, dim)
    expected = ng.CF(tuple(6 * ng.x if i == 0 else 0 for i in range(dim)))
    if mode == "native":
        expression = gradient.Compile(realcompile=True, wait=True, maxderiv=0)
    else:
        expression = gradient.Compile()
        if mode == "pickled-graph":
            # Restore the evaluation mesh together with its GridFunction;
            # otherwise boundary stencil points trigger a foreign-mesh search.
            mesh, expression = pickle.loads(pickle.dumps((mesh, expression)))

    for simd in (False, True):
        difference = expression - expected
        error, simd_enabled = _boundary_form_integral(
            ng.InnerProduct(difference, difference), mesh, simd
        )
        assert error < 2e-14
        assert simd_enabled == simd


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("simd", [False, True])
def test_tensor_gradient_preserves_axes_on_true_boundary(dim, simd):
    mesh = _mesh(dim)
    value, derivative = _polynomial(dim)
    tensor = ng.CF((value, 2 * value, -3 * value, 4 * value), dims=(2, 2))
    expected = ng.CF(tuple(scale * derivative[i]
                           for i in range(dim) for scale in (1, 2, -3, 4)),
                     dims=(dim, 2, 2))
    gradient = dg.GradCF(tensor, dim)
    assert tuple(gradient.dims) == (dim, 2, 2)

    for expression in (gradient, gradient.Compile(), pickle.loads(pickle.dumps(gradient))):
        difference = expression - expected
        error = ng.InnerProduct(difference, difference)
        integral, simd_enabled = _boundary_form_integral(error, mesh, simd)
        assert integral < 2e-15
        assert simd_enabled == simd


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("simd", [False, True])
def test_mean_curvature_has_analytic_true_boundary_integral(dim, simd):
    mesh = _mesh(dim)
    manifold = dg.RiemannianManifold((1 + ng.x)**2 * ng.Id(dim))
    expected = -(dim - 1) * ng.specialcf.normal(dim)[0] / (1 + ng.x)**2

    error, simd_enabled = _boundary_form_integral(
        (manifold.MeanCurvature - expected)**2, mesh, simd
    )
    assert error < 2e-17
    assert simd_enabled == simd
    assert ng.Integrate(manifold.MeanCurvature**2 * ng.ds(bonus_intorder=10), mesh) == pytest.approx(
        (dim - 1)**2 * 17 / 16, rel=2e-10, abs=2e-10
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("simd", [False, True])
def test_ambient_gradient_on_curved_true_boundary(dim, simd):
    geometry = (OCCGeometry(Circle((0, 0), 1).Face(), dim=2) if dim == 2
                else OCCGeometry(Sphere(Pnt(0, 0, 0), 1)))
    mesh = ng.Mesh(geometry.GenerateMesh(maxh=0.7)).Curve(3)
    value, expected = _polynomial(dim)
    difference = dg.GradCF(value, dim) - expected
    error, simd_enabled = _boundary_form_integral(
        ng.InnerProduct(difference, difference), mesh, simd
    )
    reference, _ = _boundary_form_integral(ng.InnerProduct(expected, expected), mesh, simd)
    # Curved 3D element Jacobians amplify numerical differentiation error;
    # compare the relative L2 error rather than an absolute squared residual.
    assert error < 1e-16 * reference
    assert simd_enabled == simd


@pytest.mark.parametrize("dim", [2, 3])
def test_complex_ambient_gradient_on_true_boundary(dim):
    mesh = _mesh(dim)
    value, derivative = _polynomial(dim)
    gradient = dg.GradCF((1 + 2j) * value, dim)
    difference = gradient - (1 + 2j) * derivative
    error = ng.InnerProduct(difference, difference).real
    assert gradient.is_complex
    assert abs(ng.Integrate(error * ng.ds, mesh)) < 2e-16


@pytest.mark.parametrize(
    "compile_mode",
    ["direct", "graph", pytest.param("native", marks=pytest.mark.native_jit)],
)
def test_full_gradient_requires_a_volume_extension_on_surface_only_mesh(compile_mode):
    mesh = MakeStructuredSurfaceMesh(quads=False, nx=1, ny=1)
    gradient = dg.GradCF(ng.x + ng.z, 3)
    if compile_mode != "direct":
        gradient = gradient.Compile(
            realcompile=compile_mode == "native", maxderiv=0, wait=True
        )

    squared_norm = ng.InnerProduct(gradient, gradient)
    with pytest.raises(Exception, match="requires an adjacent volume mesh element"):
        ng.Integrate(squared_norm * ng.ds, mesh)
    assert ng.Integrate(squared_norm * ng.ds, _mesh(3)) == pytest.approx(12)

    tangential = dg.GradCF(ng.x + ng.z, 3, surface=True)
    assert ng.Integrate(ng.InnerProduct(tangential, tangential) * ng.ds, mesh) == pytest.approx(1)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("simd", [False, True])
@pytest.mark.parametrize("normal_sign", [1, -1])
def test_regge_boundary_curvatures_use_the_full_volume_metric(dim, simd, normal_sign):
    mesh = _mesh(dim)
    metric = (1 + ng.x)**2 * ng.Id(dim)
    field = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
    field.Set(metric)
    regge = dg.RiemannianManifold(field, normal_sign=normal_sign)
    analytic = dg.RiemannianManifold(metric, normal_sign=normal_sign)
    normal = ng.specialcf.normal(dim)
    expected_sff = -normal_sign * normal[0] * (ng.Id(dim) - ng.OuterProduct(normal, normal))
    expected_mean = -normal_sign * (dim - 1) * normal[0] / (1 + ng.x)**2

    for result, expected in ((regge.SFF, expected_sff),
                             (regge.MeanCurvature, expected_mean)):
        for expression in (result, result.Compile()):
            difference = expression - expected
            error = ng.InnerProduct(difference, difference)
            integral, simd_enabled = _boundary_form_integral(error, mesh, simd)
            assert integral < 2e-17
            assert simd_enabled == simd

    for result, expected in ((regge.SFF, analytic.SFF),
                             (regge.MeanCurvature, analytic.MeanCurvature)):
        difference = result - expected
        error = ng.InnerProduct(difference, difference)
        assert abs(ng.Integrate(error * ng.ds, mesh)) < 2e-17
        assert abs(ng.Integrate(error * ng.dx(element_boundary=True), mesh)) < 2e-17

    if dim == 2:
        assert abs(ng.Integrate((regge.GeodesicCurvature - expected_mean)**2 * ng.ds, mesh)) < 2e-17

    # Native volume curvature must still use the full original Regge metric.
    difference = regge.Scalar - analytic.Scalar
    assert ng.sqrt(ng.Integrate(difference**2, mesh)) < 3e-7


@pytest.mark.parametrize("normal_sign", [1, -1])
@pytest.mark.parametrize(
    "element_boundary", [False, True], ids=["true-boundary", "element-facets"]
)
@pytest.mark.parametrize(
    "stretch_derivative", [0.0, 0.25], ids=["euclidean", "variable-metric"]
)
def test_curved_disk_second_fundamental_form_and_curvatures(
    normal_sign, element_boundary, stretch_derivative
):
    geometry = OCCGeometry(Circle((0, 0), 1).Face(), dim=2)
    mesh = ng.Mesh(geometry.GenerateMesh(maxh=0.25)).Curve(4)
    measure = (
        ng.dx(element_boundary=True, bonus_intorder=8)
        if element_boundary
        else ng.ds(bonus_intorder=8)
    )
    stretch = 1 + stretch_derivative * ng.x
    metric = ng.CF((stretch**2, 0, 0, 1), dims=(2, 2))
    manifold = dg.RiemannianManifold(metric, normal_sign=normal_sign)
    weingarten = ng.specialcf.Weingarten(2)
    if stretch_derivative == 0:
        expected_sff = -normal_sign * weingarten
        expected_curvature = -normal_sign * ng.Trace(weingarten)
    else:
        normal = ng.specialcf.normal(2)
        tangent = ng.CF((-normal[1], normal[0]))
        tangent_norm_squared = ng.InnerProduct(metric * tangent, tangent)
        tangent_form = metric * tangent / tangent_norm_squared
        dual_normal_norm = ng.sqrt((normal[0] / stretch)**2 + normal[1]**2)
        # For g = diag(stretch^2, 1), Gamma^x_xx = stretch'/stretch is
        # the only connection coefficient. Use the realized facet curvature.
        connection = stretch_derivative * normal[0] * tangent[0]**2 / stretch
        euclidean_sff = -ng.InnerProduct(weingarten * tangent, tangent)
        sff_tt = normal_sign * (euclidean_sff + connection) / dual_normal_norm
        expected_sff = sff_tt * ng.OuterProduct(tangent_form, tangent_form)
        expected_curvature = sff_tt / tangent_norm_squared

    sff = manifold.SFF
    assert tuple(sff.dims) == (2, 2)
    assert sff.covariant_indices == "11"
    differences = (
        sff - expected_sff,
        manifold.MeanCurvature - expected_curvature,
        manifold.GeodesicCurvature - expected_curvature,
    )
    squared_error = sum(ng.InnerProduct(value, value) for value in differences)
    assert ng.Integrate(squared_error * measure, mesh) < 1e-14


@pytest.mark.parametrize("simd", [False, True])
def test_curved_disk_second_fundamental_form_in_boundary_assembly(simd):
    geometry = OCCGeometry(Circle((0, 0), 1).Face(), dim=2)
    mesh = ng.Mesh(geometry.GenerateMesh(maxh=0.25)).Curve(4)
    manifold = dg.RiemannianManifold(ng.Id(2))
    weingarten = ng.specialcf.Weingarten(2)
    difference = manifold.SFF.Compile() + weingarten

    error, simd_enabled = _boundary_form_integral(
        ng.InnerProduct(difference, difference), mesh, simd
    )

    assert simd_enabled == simd
    assert error < 1e-14


def test_regge_second_fundamental_form_on_quadratic_boundary():
    mesh = MakeStructured2DMesh(quads=False, nx=2, ny=2)
    kappa = 0.5
    height = kappa * ng.x**2 / 2
    deformation = ng.GridFunction(ng.VectorH1(mesh, order=2))
    deformation.Set(ng.CF((0, height)))
    mesh.SetDeformation(deformation)
    metric = ng.CF(((1 + ng.x / 4)**2, 0, 0, 1), dims=(2, 2))
    field = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
    field.Set(metric)
    metric_error = field - metric
    assert ng.Integrate(ng.InnerProduct(metric_error, metric_error), mesh) < 1e-20
    manifold = dg.RiemannianManifold(field)

    tangent = ng.CF((1, kappa * ng.x))
    tangent_lowered = metric * tangent
    tangent_norm_squared = ng.InnerProduct(tangent_lowered, tangent)
    # The metric maps isometrically by (x,y) -> (x+x^2/8,y). The bottom
    # curve in those Euclidean coordinates has the signed curvature below.
    expected_curvature = -kappa / tangent_norm_squared**1.5
    # The first component of the unnormalized tangent is one.
    expected_dual = tangent / tangent_norm_squared
    raised = manifold.Raise(dg.OneForm(ng.CF((1, 0))), vb=ng.BND)
    expected_sff = (
        expected_curvature
        * ng.OuterProduct(tangent_lowered, tangent_lowered)
        / tangent_norm_squared
    )
    differences = (
        manifold.SFF - expected_sff,
        manifold.MeanCurvature - expected_curvature,
        manifold.GeodesicCurvature - expected_curvature,
        raised - expected_dual,
    )
    squared_error = sum(ng.InnerProduct(value, value) for value in differences)
    on_bottom = ng.IfPos(1e-12 - (ng.y - height)**2, 1, 0)
    measures = (
        (ng.CF(1), ng.ds("bottom", bonus_intorder=8)),
        (on_bottom, ng.dx(element_boundary=True, bonus_intorder=8)),
    )
    length = (sqrt(1 + kappa**2) + asinh(kappa) / kappa) / 2
    for restriction, measure in measures:
        assert ng.Integrate(restriction * measure, mesh) == pytest.approx(
            length, abs=1e-12
        )
    errors = tuple(
        ng.Integrate(squared_error * restriction * measure, mesh)
        for restriction, measure in measures
    )
    assert errors == pytest.approx((0, 0), abs=1e-14)
