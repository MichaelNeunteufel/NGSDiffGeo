import pytest
import ngsdiffgeo as dg
import ngsolve as ng
from netgen.occ import unit_square, unit_cube


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("regge", [False, True])
@pytest.mark.parametrize("op", ["one", "vector", "div", "left", "right"])
def test_regge_face_connection(regge, op, dim):
    domain = unit_square if dim == 2 else unit_cube
    mesh = ng.Mesh(domain.GenerateMesh(maxh=0.7))
    y = ng.y
    scale = 1 + y
    metric = scale**2 * ng.Id(dim)
    if regge:
        gf = ng.GridFunction(ng.HCurlCurl(mesh, order=2))
        gf.Set(metric, dual=True)
        error = gf - metric
        assert ng.Integrate(ng.InnerProduct(error, error), mesh) < 1e-20
        metric = gf
    manifold = dg.RiemannianManifold(metric)
    form = dg.OneForm(ng.CF((0, y) + (0,) * (dim - 2)))

    # On x=1, Gamma^y_yy = 1/(1+y). Each dy contributes -Gamma,
    # each y-vector contributes +Gamma, and tracing divides by g_yy.
    if op == "one":
        value = manifold.CovDerivative(form, vb=ng.BND)[1, 1]
        expected = 1 / scale
    elif op == "vector":
        vector = dg.VectorField(ng.CF((0, y) + (0,) * (dim - 2)))
        value = manifold.CovDerivative(vector, vb=ng.BND)[1, 1]
        expected = 1 + y / scale
    elif op == "div":
        value = manifold.CovDiv(form, vb=ng.BND)
        expected = (1 + (dim - 3) * y / scale) / scale**2
    else:
        tensor = ng.OuterProduct(form, ng.CF((0, 1) + (0,) * (dim - 2)))
        field = dg.DoubleForm(tensor, p=1, q=1, dim=dim)
        value = manifold.CovDiv(field, slot=op, vb=ng.BND)[1]
        expected = (1 + (dim - 4) * y / scale) / scale**2

    face = mesh.Boundaries("right" if dim == 2 else "front")
    assert ng.Integrate((1 - ng.x)**2, mesh, definedon=face) < 1e-20
    assert ng.Integrate(ng.CF(1), mesh, definedon=face) == pytest.approx(1)
    assert ng.Integrate((value - expected)**2, mesh, definedon=face) < 1e-18
