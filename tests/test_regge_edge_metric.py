"""Protect the distinction between true edges and element-side edge rules."""

import ngsdiffgeo as dg
import ngsolve as ng
import pytest
from netgen.libngpy._meshing import NgException
from netgen.occ import Box, Glue, OCCGeometry, Pnt, Y, Z


@pytest.fixture
def edge_geometry():
    cube = Box(Pnt(0, 0, 0), Pnt(1, 1, 1))
    cube.faces.Min(Z).edges.Min(Y).name = "metric-edge"
    mesh = ng.Mesh(OCCGeometry(cube).GenerateMesh(maxh=0.6))
    ambient = ng.CF((3, 1, 0.5, 1, 4, 0.75, 0.5, 0.75, 5), dims=(3, 3))
    metric = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
    metric.Set(ambient)
    region = mesh.BBoundaries("metric-edge")
    assert ng.Integrate(ng.CF(1), mesh, definedon=region) == pytest.approx(1)
    return mesh, region, metric, ambient


def _side_dependent_quantities(manifold):
    components = ng.CF((1, 2, 3))
    vector = dg.VectorField(components)
    one_form = dg.OneForm(components)
    mixed_tensor = dg.TensorField(ng.Id(3), "01")
    double_form = dg.DoubleForm(ng.Id(3), p=1, q=1, dim=3)
    return (
        manifold.G_E,
        manifold.Lower(vector, vb=ng.BBND),
        manifold.ProjectTensor(vector, "E"),
        manifold.ProjectDoubleForm(double_form, left="E", right="E"),
        manifold.InnerProduct(one_form, vector, vb=ng.BBND),
        manifold.Trace(mixed_tensor, vb=ng.BBND),
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_regge_edge_requires_volume_side_for_ambient_algebra(edge_geometry, compiled):
    mesh, region, metric, ambient = edge_geometry
    regge = dg.RiemannianManifold(metric)
    analytic = dg.RiemannianManifold(ambient)
    for result, reference in zip(
        _side_dependent_quantities(regge), _side_dependent_quantities(analytic), strict=True
    ):
        result = ng.CF(result)
        if compiled:
            result = result.Compile()
        norm = ng.InnerProduct(result, result)
        with pytest.raises(NgException, match="Regge edge.*volume element"):
            ng.Integrate(norm, mesh, definedon=region)
        error = result - ng.CF(reference)
        assert ng.Integrate(
            ng.InnerProduct(error, error) * ng.dx(element_vb=ng.BBND), mesh
        ) == pytest.approx(0, abs=1e-20)


def test_regge_intrinsic_edge_algebra_on_true_edge(edge_geometry):
    mesh, region, metric, _ = edge_geometry
    manifold = dg.RiemannianManifold(metric)
    one_form = dg.OneForm(ng.CF((2, 3, 5)))
    covariant_tensor = dg.TensorField(ng.Id(3), "11")
    inverse = ng.CF((1 / 3, 0, 0, 0, 0, 0, 0, 0, 0), dims=(3, 3))
    checks = (
        (manifold.G_E_inv, inverse),
        (manifold.Raise(one_form, vb=ng.BBND), ng.CF((2 / 3, 0, 0))),
        (manifold.Trace(covariant_tensor, vb=ng.BBND), ng.CF(1 / 3)),
        (manifold.InnerProduct(one_form, one_form, vb=ng.BBND), ng.CF(4 / 3)),
        (manifold.VolumeForm(ng.BBND), ng.CF(3**0.5)),
    )
    for result, reference in checks:
        error = ng.CF(result) - reference
        assert ng.Integrate(ng.InnerProduct(error, error), mesh, definedon=region) == pytest.approx(
            0, abs=1e-22
        )


def test_regge_edge_projection_uses_each_element_metric():
    lower = Box(Pnt(0, -1, 0), Pnt(1, 0, 1))
    upper = Box(Pnt(0, 0, 0), Pnt(1, 1, 1))
    lower.mat("lower")
    upper.mat("upper")
    lower.faces.Min(Z).edges.Max(Y).name = "interface-edge"
    upper.faces.Min(Z).edges.Min(Y).name = "interface-edge"
    mesh = ng.Mesh(OCCGeometry(Glue([lower, upper])).GenerateMesh(maxh=0.6))
    region = mesh.BBoundaries("interface-edge")
    assert ng.Integrate(ng.CF(1), mesh, definedon=region) == pytest.approx(1)

    # The face y=0 has the same tangential pullback on both sides.
    # On its edge z=0 with tangent e_x, the projection of e_y is g_xy e_x.
    jump = mesh.MaterialCF({"lower": -0.5, "upper": 0.5})
    ambient = ng.CF((1, jump, 0, jump, 1, 0, 0, 0, 1), dims=(3, 3))
    metric = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
    metric.Set(ambient)
    vector = dg.VectorField(ng.CF((0, 1, 0)))
    projection = dg.RiemannianManifold(metric).ProjectTensor(vector, "E")
    direction = ng.CF((0, 2, 0))
    variation = projection.Diff(vector, direction)
    replacement = projection.Replace({vector: direction})

    # Select the interface edge among all element edges of each material.
    on_interface_edge = ng.IfPos(1e-14 - ng.y**2 - ng.z**2, 1, 0)
    for material, expected in (("lower", -0.5), ("upper", 0.5)):
        measure = ng.dx(material, element_vb=ng.BBND)
        assert ng.Integrate(on_interface_edge * measure, mesh) == pytest.approx(1)
        for value, integral in ((projection, expected), (variation, 2 * expected),
                                (replacement, 2 * expected)):
            assert ng.Integrate(value[0] * on_interface_edge * measure, mesh) == pytest.approx(
                integral, abs=1e-12
            )

    for value in (projection, variation, replacement):
        with pytest.raises(NgException, match="Regge edge.*volume element"):
            ng.Integrate(value[0], mesh, definedon=region)
