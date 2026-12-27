"""Check metric operations with distinct geometric and element-side rules."""

import numpy as np
import pytest
from netgen.occ import Box, OCCGeometry, Pnt, Rectangle, Y, Z

import ngsdiffgeo as dg
import ngsolve as ng

from tests._doubleform_reference import coefficient_from_array


def _metric_field(mesh, matrix, kind):
    metric = coefficient_from_array(matrix)
    if kind == "regge":
        field = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
        field.Set(metric, dual=True)
        return field
    return metric


@pytest.mark.parametrize(
    "dim, rule, kind",
    [
        (2, "ds", "analytic"),
        (3, "ds", "analytic"),
        (3, "geometric-edge", "analytic"),
        (3, "element-edge", "regge"),
    ],
    ids=[
        "analytic-ds-2d", "analytic-ds-3d", "analytic-geometric-edge",
        "regge-element-edge",
    ],
)
def test_embedded_metric_algebra(dim, rule, kind):
    edge = rule in ("geometric-edge", "element-edge")
    if dim == 2:
        geometry = Rectangle(1, 1).Face()
        geometry.edges.Min(Y).name = "metric-facet"
    else:
        geometry = Box(Pnt(0, 0, 0), Pnt(1, 1, 1))
        face = geometry.faces.Min(Z)
        face.name = "metric-facet"
        face.edges.Min(Y).name = "metric-edge"
    mesh = ng.Mesh(OCCGeometry(geometry, dim=dim).GenerateMesh(maxh=0.6))

    if rule == "ds":
        def integral(field):
            return ng.Integrate(field * ng.ds("metric-facet"), mesh)
    elif rule == "geometric-edge":
        region = mesh.BBoundaries("metric-edge")

        def integral(field):
            return ng.Integrate(field, mesh, definedon=region)
    else:
        on_stratum = ng.IfPos(1e-14 - ng.y**2 - ng.z**2, 1, 0)
        measure = ng.dx(element_vb=ng.BBND)

        def integral(field):
            return ng.Integrate(field * on_stratum * measure, mesh)

    stratum_measure = integral(ng.CF(1))
    if rule == "element-edge":
        # A geometric edge can occur on more than one incident tetrahedron.
        assert stratum_measure >= 1 - 1e-12
    else:
        assert stratum_measure == pytest.approx(1)

    g = np.array([[3, 1, 0.5], [1, 4, 0.75], [0.5, 0.75, 5]])[:dim, :dim]
    manifold = dg.RiemannianManifold(_metric_field(mesh, g, kind))
    tangent = np.eye(dim)[:, :1 if edge else dim - 1]
    inverse = tangent @ np.linalg.inv(tangent.T @ g @ tangent) @ tangent.T
    projector = inverse @ g
    vector_values = np.arange(1, dim + 1)
    form_values = np.arange(2, dim + 2)
    vector = dg.VectorField(ng.CF(tuple(vector_values)))
    form = dg.OneForm(ng.CF(tuple(form_values)))
    tensor = dg.TensorField(ng.Id(dim), "11")
    vb = ng.BBND if edge else ng.BND

    checks = (
        (manifold.Raise(form, vb=vb), inverse @ form_values, "0"),
        (manifold.Lower(vector, vb=vb), g @ projector @ vector_values, "1"),
        (manifold.ProjectTensor(vector, "E" if edge else "F"), projector @ vector_values, "0"),
        (manifold.Trace(tensor, vb=vb), np.trace(inverse), ""),
        (manifold.InnerProduct(form, form, vb=vb), form_values @ inverse @ form_values, ""),
        (manifold.InnerProduct(form, vector, vb=vb), form_values @ projector @ vector_values, ""),
    )

    for result, reference, variance in checks:
        assert tuple(result.dims) == np.shape(reference)
        assert result.covariant_indices == variance
        assert np.linalg.norm(reference) > 0
        error = result.coef - coefficient_from_array(np.asarray(reference))
        assert integral(ng.InnerProduct(error, error)) < 1e-22


@pytest.mark.parametrize("kind", ["analytic", "regge"])
def test_true_vertex_metric_algebra(kind, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    vertices = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(_metric_field(mesh, np.array([[3, 1], [1, 4]]), kind))
    scalar = dg.ScalarField(2, dim=2)
    vector = dg.VectorField(ng.CF((1, 2)))
    form = dg.OneForm(ng.CF((2, 3)))
    tensor = dg.TensorField(ng.Id(2), "11")

    count = ng.Integrate(ng.CF(1), mesh, definedon=vertices)
    assert count == pytest.approx(4)
    for result, reference, variance in (
        (manifold.ProjectTensor(scalar, "E"), ng.CF(2), ""),
        (manifold.ProjectTensor(vector, "E"), ng.CF((0, 0)), "0"),
        (manifold.Raise(form, vb=ng.BBND), ng.CF((0, 0)), "0"),
        (manifold.Lower(vector, vb=ng.BBND), ng.CF((0, 0)), "1"),
        (manifold.Trace(tensor, vb=ng.BBND), ng.CF(0), ""),
        (manifold.InnerProduct(form, vector, vb=ng.BBND), ng.CF(0), ""),
        (manifold.InnerProduct(scalar, scalar, vb=ng.BBND), ng.CF(4), ""),
    ):
        assert tuple(result.dims) == tuple(reference.dims)
        assert result.covariant_indices == variance
        error = result.coef - reference
        assert ng.Integrate(ng.InnerProduct(error, error), mesh, definedon=vertices) < 1e-24


@pytest.mark.parametrize("kind", ["analytic", "regge"])
def test_volume_metric_algebra_3d(kind, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.6)
    g = np.array([[3, 1, 0.5], [1, 4, 0.75], [0.5, 0.75, 5]])
    inverse = np.linalg.inv(g)
    manifold = dg.RiemannianManifold(_metric_field(mesh, g, kind))
    vector_values, form_values = np.array([1, 2, 3]), np.array([2, -3, 5])
    vector = dg.VectorField(ng.CF(tuple(vector_values)))
    form = dg.OneForm(ng.CF(tuple(form_values)))
    tensor = dg.TensorField(ng.Id(3), "11")

    for result, reference in (
        (manifold.G, g),
        (manifold.G_inv, inverse),
        (manifold.Raise(form), inverse @ form_values),
        (manifold.Lower(vector), g @ vector_values),
        (manifold.Trace(tensor), np.trace(inverse)),
        (manifold.InnerProduct(form, form), form_values @ inverse @ form_values),
    ):
        error = result.coef - coefficient_from_array(reference)
        assert ng.Integrate(ng.InnerProduct(error, error), mesh) < 1e-22
