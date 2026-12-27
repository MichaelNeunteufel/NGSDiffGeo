"""Check Regge metric algebra on true exterior boundary rules."""

import numpy as np
import ngsdiffgeo as dg
import ngsolve as ng
import pytest
from ngsolve.meshes import MakeStructured2DMesh, MakeStructured3DMesh


def _boundary_setup(dim):
    if dim == 2:
        mesh = MakeStructured2DMesh(quads=False, nx=2, ny=2)
    else:
        mesh = MakeStructured3DMesh(hexes=False, nx=1, ny=1, nz=1)
    matrix = np.array([[3, 1, 0.5], [1, 4, 0.75], [0.5, 0.75, 5]])[:dim, :dim]
    metric = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
    metric.Set(ng.CF(tuple(matrix.ravel()), dims=(dim, dim)))

    ambient = ng.CF(tuple(matrix.ravel()), dims=(dim, dim))
    normal = ng.specialcf.normal(dim)
    normal_projector = ng.OuterProduct(normal, normal)
    tangent_projector = ng.Id(dim) - normal_projector
    # Invert the restriction to the tangent space by adjoining a unit
    # eigenvalue in the Euclidean normal direction.
    inverse = ng.Inv(tangent_projector * ambient * tangent_projector + normal_projector)
    return mesh, metric, ambient, inverse - normal_projector


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("normal_sign", [-1, 1])
def test_regge_boundary_metric_algebra(dim, normal_sign):
    mesh, metric, ambient, inverse = _boundary_setup(dim)
    manifold = dg.RiemannianManifold(metric, normal_sign=normal_sign)
    components = ng.CF(tuple(range(1, dim + 1)))
    one_form = dg.OneForm(components)
    vector = dg.VectorField(components)
    covariant_metric = ambient * inverse * ambient
    projector = inverse * ambient
    dual_normal = ng.Inv(ambient) * ng.specialcf.normal(dim)
    unit_normal = normal_sign * dual_normal / ng.sqrt(ng.InnerProduct(ambient * dual_normal, dual_normal))
    tensor = dg.TensorField(ng.Id(dim), "11")

    checks = [
        (manifold.G_F_inv, inverse),
        (manifold.G_F, covariant_metric),
        (manifold.normal, unit_normal),
        (manifold.Raise(one_form, vb=ng.BND), inverse * components),
        (manifold.Lower(vector, vb=ng.BND), covariant_metric * components),
        (manifold.ProjectTensor(vector, "F"), projector * components),
        (manifold.Trace(tensor, vb=ng.BND), ng.Trace(inverse)),
        (manifold.InnerProduct(one_form, vector, vb=ng.BND),
         ng.InnerProduct(components, projector * components)),
    ]
    for actual, expected in checks:
        error = ng.CF(actual) - expected
        squared_error = ng.InnerProduct(error, error)
        for measure in (ng.ds, ng.dx(element_boundary=True)):
            assert ng.Integrate(squared_error * measure, mesh) == pytest.approx(0, abs=1e-22)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("simd", [False, True])
def test_regge_boundary_mass_matrix(compiled, simd):
    mesh, metric, _, inverse = _boundary_setup(2)
    manifold = dg.RiemannianManifold(metric)
    space = ng.H1(mesh, order=2)
    trial, test = space.TnT()
    direction = ng.CF((1, 0))
    one_form = dg.OneForm(direction)
    tensor = dg.TensorField(ng.CF((1, 0, 0, 0), dims=(2, 2)), "11")

    def matrix(weight):
        if compiled:
            weight = weight.Compile()
        integrator = ng.SymbolicBFI(weight * trial * test, ng.BND, simd_evaluate=simd)
        form = ng.BilinearForm(space)
        form += integrator
        form.Assemble()
        assert integrator.simd_evaluate == simd
        return form.mat.AsVector().FV().NumPy().copy()

    expected = matrix(inverse[0, 0])
    assert np.linalg.norm(expected) > 0
    for weight in (
        manifold.G_F_inv[0, 0],
        manifold.Raise(one_form, vb=ng.BND)[0],
        manifold.Trace(tensor, vb=ng.BND),
        manifold.InnerProduct(one_form, one_form, vb=ng.BND),
    ):
        np.testing.assert_allclose(matrix(weight), expected, atol=1e-12, rtol=1e-12)


def test_regge_boundary_raise_keeps_boundary_trial_function():
    mesh, metric, _, inverse = _boundary_setup(2)
    manifold = dg.RiemannianManifold(metric)
    space = ng.SurfaceL2(mesh, order=1)
    trial, test = space.TnT()
    direction = ng.CF((1, 0))

    raised = manifold.Raise(dg.OneForm(trial * direction), vb=ng.BND)
    actual = ng.BilinearForm(space)
    actual += raised[0] * test * ng.ds
    actual.Assemble()

    expected = ng.BilinearForm(space)
    expected += inverse[0, 0] * trial * test * ng.ds
    expected.Assemble()

    assert ng.Norm(expected.mat.AsVector()) > 0
    assert ng.Norm(actual.mat.AsVector() - expected.mat.AsVector()) < 1e-12


def test_regge_boundary_raise_symbolic_operands():
    mesh, metric, _, inverse = _boundary_setup(2)
    manifold = dg.RiemannianManifold(metric)
    components = ng.CF((2, 3))
    direction = ng.CF((5, 7))
    one_form = dg.OneForm(components)
    raised = manifold.Raise(one_form, vb=ng.BND)
    metric_direction = ng.GridFunction(metric.space)
    direction_cf = ng.CF((2, -1, -1, 3), dims=(2, 2))
    metric_direction.Set(direction_cf)
    checks = (
        (raised.Diff(one_form, direction), inverse * direction),
        (raised.Diff(one_form), inverse),
        (raised.Replace({one_form: direction}), inverse * direction),
        (raised.Diff(metric, metric_direction), -inverse * direction_cf * inverse * components),
    )
    for actual, expected in checks:
        error = ng.CF(actual) - expected
        assert ng.Integrate(ng.InnerProduct(error, error) * ng.ds, mesh) == pytest.approx(
            0, abs=1e-22
        )
