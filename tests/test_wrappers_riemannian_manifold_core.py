import pytest

import ngsdiffgeo as dg
from netgen.occ import Box, OCCGeometry, Pnt, Y, Z, unit_cube, unit_square
from ngsolve import (
    BBND,
    BND,
    CF,
    CoefficientFunction,
    Cof,
    Det,
    GridFunction,
    HCurlCurl,
    Id,
    InnerProduct,
    Integrate,
    Inv,
    Mesh,
    OuterProduct,
    VOL,
    ZeroCF,
    dx,
    sin,
    cos,
    specialcf,
    sqrt,
    x,
    y,
    z,
)

from tests._helpers import get_diff_op, l2_inner, l2_norm_bnd


@pytest.mark.parametrize("interpolate", [True, False])
def test_volume_forms_vectors_2d(interpolate):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.2))
    cf_metric = dg.CigarSoliton().metric

    if interpolate:
        metric = GridFunction(HCurlCurl(mesh, order=2))
        metric.Set(cf_metric, dual=True)
    else:
        metric = cf_metric
    mf = dg.RiemannianManifold(metric=metric)
    tang = specialcf.tangential(mesh.dim)
    nv = specialcf.normal(2)
    assert sqrt(
        Integrate((mf.VolumeForm(VOL) - sqrt(Det(metric))) ** 2, mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.VolumeForm(BND) - sqrt(metric[tang, tang])) ** 2
            * dx(element_boundary=True),
            mesh,
        )
    ) == pytest.approx(0)

    assert sqrt(
        Integrate(
            (mf.normal - 1 / sqrt(Inv(metric) * nv * nv) * Inv(metric) * nv) ** 2
            * dx(element_boundary=True),
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.tangent - 1 / sqrt(metric[tang, tang]) * tang) ** 2
            * dx(element_boundary=True),
            mesh,
        )
    ) == pytest.approx(0)

    return


def test_raise_lower_multiple_indices_identity_metric():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.35))
    mf = dg.RiemannianManifold(Id(2))

    A = CF((x + y, x - y, x**2, sin(y)), dims=(2, 2))
    A11 = dg.TensorField(A, "11")

    raised = mf.Raise(A11, [0, 1])
    assert raised.covariant_indices == "00"
    assert l2_inner(raised.coef, A, mesh) == pytest.approx(0)

    lowered = mf.Lower(raised, [0, 1])
    assert lowered.covariant_indices == "11"
    assert l2_inner(lowered.coef, A, mesh) == pytest.approx(0)


def test_raise_lower_multiple_indices_errors():
    mf = dg.RiemannianManifold(Id(2))
    A = CF((x, y, x + y, x - y), dims=(2, 2))
    A11 = dg.TensorField(A, "11")
    A00 = dg.TensorField(A, "00")

    with pytest.raises(Exception):
        mf.Raise(A11, [0, 1, 2])

    with pytest.raises(Exception):
        mf.Raise(A11, [2])

    with pytest.raises(Exception):
        mf.Raise(mf.Raise(A11, 0), [0])

    with pytest.raises(Exception):
        mf.Lower(A00, [0, 1, 2])

    with pytest.raises(Exception):
        mf.Lower(A00, [2])

    with pytest.raises(Exception):
        mf.Lower(A11, [0])


@pytest.mark.parametrize("interpolate", [True, False])
def test_volume_forms_vectors_3d(interpolate):
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.3))
    cf_metric = dg.WarpedProduct().metric

    if interpolate:
        metric = GridFunction(HCurlCurl(mesh, order=2))
        metric.Set(cf_metric, dual=True)
    else:
        metric = cf_metric
    mf = dg.RiemannianManifold(metric=metric)
    nv = specialcf.normal(mesh.dim)
    assert sqrt(
        Integrate((mf.VolumeForm(VOL) - sqrt(Det(metric))) ** 2, mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.VolumeForm(BND) - sqrt(Cof(metric) * nv * nv)) ** 2
            * dx(element_boundary=True),
            mesh,
        )
    ) == pytest.approx(0)
    # TODO: test for BBND

    assert sqrt(
        Integrate(
            (mf.normal - 1 / sqrt(Inv(metric) * nv * nv) * Inv(metric) * nv) ** 2
            * dx(element_boundary=True),
            mesh,
        )
    ) == pytest.approx(0)

    # TODO: test tangent

    return


@pytest.mark.parametrize(
    "property_name, variance",
    [("G_F_inv", "00"), ("G_E", "11"), ("G_E_inv", "00")],
)
def test_submanifold_metric_bindings(property_name, variance):
    cube = Box(Pnt(0, 0, 0), Pnt(1, 1, 1))
    face = cube.faces.Min(Z)
    face.name = "metric-face"
    face.edges.Min(Y).name = "metric-edge"
    mesh = Mesh(OCCGeometry(cube).GenerateMesh(maxh=0.6))
    metric = CF((3, 1, 0.5, 1, 4, 0.75, 0.5, 0.75, 5), dims=(3, 3))
    manifold = dg.RiemannianManifold(metric)

    if property_name == "G_F_inv":
        region = mesh.Boundaries("metric-face")
        # The restriction to z=0 is the xy block, with determinant 11.
        expected = CF((4, -1, 0, -1, 3, 0, 0, 0, 0), dims=(3, 3)) / 11
    else:
        region = mesh.BBoundaries("metric-edge")
        # The edge y=z=0 has Euclidean unit tangent e_x and metric length √3.
        normalization = sqrt(3)
        if property_name == "G_E":
            covector = CF((3, 1, 0.5)) / normalization
            expected = OuterProduct(covector, covector)
        else:
            tangent = CF((1, 0, 0)) / normalization
            expected = OuterProduct(tangent, tangent)

    value = getattr(manifold, property_name)
    assert isinstance(value, dg.TensorField)
    assert tuple(value.dims) == (3, 3)
    assert value.covariant_indices == variance
    assert Integrate(CF(1), mesh, definedon=region) == pytest.approx(1)
    error = value.coef - expected
    assert Integrate(InnerProduct(error, error), mesh, definedon=region) < 1e-24


@pytest.mark.parametrize(
    "property_name, variance", [("G_E", "11"), ("G_E_inv", "00")]
)
def test_point_metric_bindings(property_name, variance, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    points = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(CF((2, 1, 1, 3), dims=(2, 2)))

    metric = getattr(manifold, property_name)

    assert isinstance(metric, dg.TensorField)
    assert tuple(metric.dims) == (2, 2)
    assert metric.covariant_indices == variance
    squared_norm = InnerProduct(metric.coef, metric.coef)
    assert Integrate(squared_norm, mesh, definedon=points) == pytest.approx(0)


@pytest.mark.parametrize(
    "operation, input_type, output_type, variance",
    [
        ("Raise", dg.OneForm, dg.VectorField, "0"),
        ("Lower", dg.VectorField, dg.OneForm, "1"),
    ],
)
def test_point_musical_maps(
    operation, input_type, output_type, variance, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    points = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(CF((2, 1, 1, 3), dims=(2, 2)))
    operand = input_type(CF((1, 2)))

    value = getattr(manifold, operation)(operand, vb=BBND)

    assert isinstance(value, output_type)
    assert tuple(value.dims) == (2,)
    assert value.covariant_indices == variance
    squared_norm = InnerProduct(value.coef, value.coef)
    assert Integrate(squared_norm, mesh, definedon=points) == pytest.approx(0)


def test_point_trace_of_mixed_identity(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    points = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(Id(2))

    trace = manifold.Trace(dg.TensorField(Id(2), "10"), vb=BBND)

    assert isinstance(trace, dg.ScalarField)
    assert tuple(trace.dims) == ()
    assert Integrate(trace, mesh, definedon=points) == pytest.approx(0)


def test_point_mixed_trace_preserves_uncontracted_axes(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    points = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(Id(2))
    tensor = dg.TensorField(CF(tuple(range(1, 17)), dims=(2,) * 4), "1100")

    trace = manifold.Trace(tensor, vb=BBND, index1=0, index2=2)

    assert tuple(trace.dims) == (2, 2)
    assert trace.covariant_indices == "10"
    squared_norm = InnerProduct(trace.coef, trace.coef)
    assert Integrate(squared_norm, mesh, definedon=points) == pytest.approx(0)


@pytest.mark.parametrize(
    "left_mask, right_mask",
    [("11", "11"), ("00", "00"), ("11", "00"), ("110", "001")],
)
def test_point_tensor_pairing(left_mask, right_mask, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    points = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(CF((2, 1, 1, 3), dims=(2, 2)))
    shape = (2,) * len(left_mask)
    components = CF(tuple(range(1, 2 ** len(left_mask) + 1)), dims=shape)
    left = dg.TensorField(components, left_mask)
    right = dg.TensorField(components, right_mask)

    product = manifold.InnerProduct(left, right, vb=BBND)

    assert isinstance(product, dg.ScalarField)
    assert tuple(product.dims) == ()
    assert Integrate(product, mesh, definedon=points) == pytest.approx(0)


def test_point_pairing_does_not_exhaust_tensor_index_labels(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    points = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(Id(2))
    # A matrix for every axis would require 54 labels. The shaped zero
    # avoids allocating a dense array while exercising the rank contract.
    rank = 27
    zero = ZeroCF((2,) * rank)
    left = dg.TensorField(zero, "1" * rank)
    right = dg.TensorField(zero, "0" * rank)

    product = manifold.InnerProduct(left, right, vb=BBND)

    assert isinstance(product, dg.ScalarField)
    assert tuple(product.dims) == ()
    assert Integrate(product, mesh, definedon=points) == pytest.approx(0)


def test_point_measure_and_normalized_scalar_pairing(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    points = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(CF((2, 1, 1, 3), dims=(2, 2)))
    left = dg.ScalarField(2, dim=2)
    right = dg.ScalarField(3, dim=2)

    density = manifold.VolumeForm(BBND)
    product = manifold.InnerProduct(left, right, vb=BBND, forms=True)

    assert Integrate(CF(1), mesh, definedon=points) == pytest.approx(4)
    assert Integrate(density, mesh, definedon=points) == pytest.approx(4)
    assert isinstance(product, dg.ScalarField)
    assert Integrate(product * density, mesh, definedon=points) == pytest.approx(24)
    assert Integrate(manifold.star(left, vb=BBND), mesh, definedon=points) == pytest.approx(8)


def test_normal_sign_flips_boundary_normal():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    mf_pos = dg.RiemannianManifold(Id(dim), normal_sign=1.0)
    mf_neg = dg.RiemannianManifold(Id(dim), normal_sign=-1.0)
    assert l2_norm_bnd(mf_pos.normal + mf_neg.normal, mesh) < 1e-8


@pytest.mark.parametrize("normal_sign", [0, 2, -0.5, float("nan")])
def test_normal_sign_rejects_values_other_than_unit_orientation(normal_sign):
    with pytest.raises(Exception, match="normal_sign"):
        dg.RiemannianManifold(Id(2), normal_sign=normal_sign)


def test_canonical_covariant_names_and_compatibility_aliases():
    manifold = dg.RiemannianManifold(Id(2))
    scalar = dg.ScalarField(x + y, dim=2)

    derivative = manifold.CovDerivative(scalar)
    hessian = manifold.CovHessian(scalar)
    with pytest.warns(DeprecationWarning, match="CovDerivative"):
        old_derivative = manifold.CovDeriv(scalar)
    with pytest.warns(DeprecationWarning, match="CovHessian"):
        old_hessian = manifold.CovHesse(scalar)

    assert derivative.covariant_indices == old_derivative.covariant_indices
    assert hessian.covariant_indices == old_hessian.covariant_indices


def test_riemann_sign_flips_tensor():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    metric = dg.Sphere2().metric
    mf_pos = dg.RiemannianManifold(metric, change_riemann_sign=False)
    mf_neg = dg.RiemannianManifold(metric, change_riemann_sign=True)
    diff = mf_pos.Riemann - dg.Einsum("ijkl->ijlk", mf_neg.Riemann)
    assert sqrt(Integrate(mf_pos.InnerProduct(diff, diff), mesh)) < 1e-8


@pytest.mark.parametrize("interpolate", [True, False])
def test_metric_inverse_derivative_2d(interpolate):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    cf_metric = dg.TestMetric(dim=2, order=4)
    if interpolate:
        metric = GridFunction(HCurlCurl(mesh, order=2))
        metric.Set(cf_metric, dual=True)
    else:
        metric = cf_metric
    mf = dg.RiemannianManifold(metric=metric)

    assert sqrt(
        Integrate(InnerProduct(mf.G - metric, mf.G - metric), mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(InnerProduct(mf.G_inv - Inv(metric), mf.G_inv - Inv(metric)), mesh)
    ) == pytest.approx(0)

    g_grad = (
        get_diff_op("grad", cf=metric) if not interpolate else metric.Operator("grad")
    )
    assert (
        sqrt(Integrate(InnerProduct(mf.G_deriv - g_grad, mf.G_deriv - g_grad), mesh))
        < 1e-10
    )
    chr1 = (
        get_diff_op(name="christoffel", cf=metric)
        if not interpolate
        else metric.Operator("christoffel")
    )

    assert (
        sqrt(
            Integrate(
                InnerProduct(
                    mf.Christoffel(second_kind=False) - chr1,
                    mf.Christoffel(second_kind=False) - chr1,
                ),
                mesh,
            )
        )
        < 1e-10
    )
    chr2 = (
        get_diff_op(name="christoffel2", cf=metric)
        if not interpolate
        else metric.Operator("christoffel2")
    )
    assert (
        sqrt(
            Integrate(
                InnerProduct(
                    mf.Christoffel(second_kind=True) - chr2,
                    mf.Christoffel(second_kind=True) - chr2,
                ),
                mesh,
            )
        )
        < 1e-10
    )

    return


@pytest.mark.parametrize("interpolate", [True, False])
def test_metric_inverse_derivative_3d(interpolate):
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.3))
    cf_metric = dg.TestMetric(dim=3, order=4)  # WarpedProduct

    if interpolate:
        metric = GridFunction(HCurlCurl(mesh, order=2))
        metric.Set(cf_metric, dual=True)
    else:
        metric = cf_metric

    mf = dg.RiemannianManifold(metric=metric)

    assert sqrt(
        Integrate(InnerProduct(mf.G - metric, mf.G - metric), mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(InnerProduct(mf.G_inv - Inv(metric), mf.G_inv - Inv(metric)), mesh)
    ) == pytest.approx(0)

    g_grad = (
        get_diff_op("grad", cf=metric) if not interpolate else metric.Operator("grad")
    )
    assert (
        sqrt(Integrate(InnerProduct(mf.G_deriv - g_grad, mf.G_deriv - g_grad), mesh))
        < 1e-10
    )
    chr1 = (
        get_diff_op(name="christoffel", cf=metric)
        if not interpolate
        else metric.Operator("christoffel")
    )

    assert (
        sqrt(
            Integrate(
                InnerProduct(
                    mf.Christoffel(second_kind=False) - chr1,
                    mf.Christoffel(second_kind=False) - chr1,
                ),
                mesh,
            )
        )
        < 1e-10
    )
    chr2 = (
        get_diff_op(name="christoffel2", cf=metric)
        if not interpolate
        else metric.Operator("christoffel2")
    )
    assert (
        sqrt(
            Integrate(
                InnerProduct(
                    mf.Christoffel(second_kind=True) - chr2,
                    mf.Christoffel(second_kind=True) - chr2,
                ),
                mesh,
            )
        )
        < 1e-10
    )

    return


@pytest.mark.parametrize("interpolate", [True, False])
def test_inner_product(interpolate):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    cf_metric = dg.CigarSoliton().metric
    if interpolate:
        metric = GridFunction(HCurlCurl(mesh, order=2))
        metric.Set(cf_metric, dual=True)
    else:
        metric = cf_metric
    mf = dg.RiemannianManifold(metric=metric)

    f = CoefficientFunction(x**2 * y - 0.1 * y * x)
    g = CoefficientFunction(x * y**2 + 0.1 * y * x - 0.73 * x)

    fs = dg.ScalarField(f, dim=2)
    gs = dg.ScalarField(g, dim=2)

    v = CF((10 * x * y**3 - x**2, y**4 * x - y))
    w = CF((y**2 * x - 0.1 * y * x**2, 10 * x * y**3 + x**2 - y))

    vv = dg.VectorField(v)
    vo = dg.OneForm(v)
    wv = dg.VectorField(w)
    wo = dg.OneForm(w)

    A = CF((10 * x * y**3 - x**2, y**4 * x - y, sin(x * y), cos(x) * y**2), dims=(2, 2))
    Acon = dg.TensorField(A, "00")
    Acov = dg.TensorField(A, "11")
    Amix1 = dg.TensorField(A, "10")
    Amix2 = dg.TensorField(A, "01")

    B = OuterProduct(v, w)
    Bcon = dg.TensorProduct(vv, wv)
    Bcov = dg.TensorProduct(vo, wo)
    Bmix1 = dg.TensorProduct(vo, wv)
    Bmix2 = dg.TensorProduct(vv, wo)

    assert sqrt(
        Integrate((mf.InnerProduct(fs, gs) - InnerProduct(f, g)) ** 2, mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate((mf.InnerProduct(vv, wo) - InnerProduct(v, w)) ** 2, mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(vv, wv) - metric[w, v]) ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(vo, wo) - Inv(metric)[w, v]) ** 2,
            mesh,
        )
    ) == pytest.approx(0)

    assert sqrt(
        Integrate((mf.InnerProduct(Acon, Bcov) - InnerProduct(A, B)) ** 2, mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(Acon, Bcon) - InnerProduct(metric * A * metric, B)) ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (
                mf.InnerProduct(Acov, Bcov)
                - InnerProduct(Inv(metric) * A * Inv(metric), B)
            )
            ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate((mf.InnerProduct(Amix2, Bmix1) - InnerProduct(A, B)) ** 2, mesh)
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(Amix1, Bmix1) - InnerProduct(Inv(metric) * A * metric, B))
            ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(Amix2, Bmix2) - InnerProduct(metric * A * Inv(metric), B))
            ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(Amix2, Bcon) - InnerProduct(metric * A, B)) ** 2, mesh
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(Acov, Bmix2) - InnerProduct(A * Inv(metric), B)) ** 2, mesh
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(Acon, Bmix1) - InnerProduct(A * metric, B)) ** 2, mesh
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (mf.InnerProduct(Amix1, Bcov) - InnerProduct(Inv(metric) * A, B)) ** 2, mesh
        )
    ) == pytest.approx(0)

    return


@pytest.mark.parametrize("interpolate", [True, False])
def test_contraction(interpolate):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.2))
    cf_metric = dg.CigarSoliton().metric

    if interpolate:
        metric = GridFunction(HCurlCurl(mesh, order=2))
        metric.Set(cf_metric, dual=True)
    else:
        metric = cf_metric

    mf = dg.RiemannianManifold(metric=metric)
    v = CF((10 * x * y**3 - x**2, y**4 * x - y))
    w = CF((y**2 * x - 0.1 * y * x**2, 10 * x * y**3 + x**2 - y))

    vv = dg.VectorField(v)
    vo = dg.OneForm(v)
    wv = dg.VectorField(w)
    wo = dg.OneForm(w)

    A = CF((10 * x * y**3 - x**2, y**4 * x - y, sin(x * y), cos(x) * y**2), dims=(2, 2))
    Acon = dg.TensorField(A, "00")
    Acov = dg.TensorField(A, "11")
    Amix1 = dg.TensorField(A, "10")
    Amix2 = dg.TensorField(A, "01")

    B = OuterProduct(v, w)

    assert sqrt(
        Integrate(
            (
                mf.InnerProduct(wv, mf.Contraction(Acon, vv, 0))
                - mf.InnerProduct(dg.TensorProduct(vv, wv), Acon)
            )
            ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (
                mf.InnerProduct(wv, mf.Contraction(Acon, vv, 1))
                - mf.InnerProduct(dg.TensorProduct(wv, vv), Acon)
            )
            ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (
                mf.InnerProduct(wv, mf.Contraction(Acov, vv, 0))
                - mf.InnerProduct(dg.TensorProduct(vv, wv), Acov)
            )
            ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    assert sqrt(
        Integrate(
            (
                mf.InnerProduct(wv, mf.Contraction(Acov, vv, 1))
                - mf.InnerProduct(dg.TensorProduct(wv, vv), Acov)
            )
            ** 2,
            mesh,
        )
    ) == pytest.approx(0)
    return


if __name__ == "__main__":
    pytest.main([__file__])
