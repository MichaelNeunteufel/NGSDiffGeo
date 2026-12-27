import ngsdiffgeo as dg
import pytest
from netgen.libngpy._meshing import NgException
from netgen.occ import unit_square, unit_cube
from ngsolve import (
    BND,
    CF,
    CoefficientFunction,
    Grad,
    GridFunction,
    HCurlCurl,
    InnerProduct,
    Integrate,
    Inv,
    L2,
    MatrixValued,
    Mesh,
    VOL,
    VectorL2,
    cos,
    ds,
    dx,
    fem,
    sin,
    sqrt,
    x,
    y,
    z,
    Id,
)

from tests._helpers import assert_l2_close

order = 6
addorder = 6


def cov_der_s(s, mesh, gfgamma, cov=True):
    Xgf = GridFunction(L2(mesh, order=order + addorder))
    Xgf.Set(s)
    if cov:
        return Grad(Xgf)
    else:
        return Inv(gfgamma) * Grad(Xgf)


def cov_der_v(X, mesh, gfgamma, contra=True):
    Xgf = GridFunction(VectorL2(mesh, order=order + addorder))
    Xgf.Set(X)
    christoffel2 = gfgamma.Operator("christoffel2")
    if contra:
        return Grad(Xgf).trans + christoffel2[X, :, :]
    else:
        return (Grad(Xgf) - christoffel2 * X).trans


def cov_der_t(A, derivative, chr2, contra):
    term = derivative
    for i, con in enumerate(contra):
        str_con = "ila,jk->ijk"
        str_cov = "ial,jk->ijk"
        if con:
            signature = list(str_con)
            signature[2] = str_con[4 + i]
            signature[4 + i] = str_con[1]
            # print("con signature", "".join(signature))
            term = term + fem.Einsum("".join(signature), chr2, A)
        else:
            signature = list(str_cov)
            signature[1] = str_cov[4 + i]
            signature[4 + i] = str_cov[2]
            # print("cov signature", "".join(signature))
            term = term - fem.Einsum("".join(signature), chr2, A)
    return term


def test_cov_der_scalar():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.2))
    metric = dg.CigarSoliton().metric
    mf = dg.RiemannianManifold(metric=metric)
    gf_metric = GridFunction(HCurlCurl(mesh, order=5))
    gf_metric.Set(metric, dual=True)

    f = CoefficientFunction(x**2 * y - 0.1 * y * x)
    sf = dg.ScalarField(f, dim=2)

    term1 = cov_der_s(f, mesh, gf_metric, cov=True)
    term2 = mf.CovDerivative(sf)
    assert_l2_close(term2, CF((2 * x * y - 0.1 * y, x**2 - 0.1 * x)), mesh, tol=1e-12)
    assert_l2_close(term2, term1, mesh, tol=1e-12)

    return


def test_cov_der_vector():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.15))
    metric = dg.CigarSoliton().metric
    mf = dg.RiemannianManifold(metric=metric)
    gf_metric = GridFunction(HCurlCurl(mesh, order=5))
    gf_metric.Set(metric, dual=True)

    v = CF((10 * x * y**3 - x**2, y**4 * z * x - y))
    vv = dg.VectorField(v)
    ov = dg.OneForm(v)

    term1 = cov_der_v(v, mesh, gf_metric, contra=True)
    term2 = mf.CovDerivative(vv)
    assert sqrt(Integrate(InnerProduct(term1 - term2, term1 - term2), mesh)) < 5e-7

    term1 = cov_der_v(v, mesh, gf_metric, contra=False)
    term2 = mf.CovDerivative(ov)
    assert sqrt(Integrate(InnerProduct(term1 - term2, term1 - term2), mesh)) < 5e-7

    return


def test_cov_der_matrix():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.15))
    metric = dg.CigarSoliton().metric
    mf = dg.RiemannianManifold(metric=metric)
    gf_metric = GridFunction(HCurlCurl(mesh, order=5))
    gf_metric.Set(metric, dual=True)

    A = CF((10 * x * y**3 - x**2, y**4 * x - y, sin(x * y), cos(x) * y**2), dims=(2, 2))
    Acon = dg.TensorField(A, "00")
    Acov = dg.TensorField(A, "11")
    Amix1 = dg.TensorField(A, "10")
    Amix2 = dg.TensorField(A, "01")

    reference_field = GridFunction(MatrixValued(L2(mesh, order=order + addorder)))
    reference_field.Set(A)
    derivative = fem.Einsum("ijk->kij", Grad(reference_field))
    chr2 = gf_metric.Operator("christoffel2")

    term1 = cov_der_t(A, derivative, chr2, contra=(True, True))
    term2 = mf.CovDerivative(Acon)
    assert sqrt(Integrate(InnerProduct(term1 - term2, term1 - term2), mesh)) < 5e-7

    term1 = cov_der_t(A, derivative, chr2, contra=(False, False))
    term2 = mf.CovDerivative(Acov)
    assert sqrt(Integrate(InnerProduct(term1 - term2, term1 - term2), mesh)) < 5e-7

    term1 = cov_der_t(A, derivative, chr2, contra=(False, True))
    term2 = mf.CovDerivative(Amix1)
    assert sqrt(Integrate(InnerProduct(term1 - term2, term1 - term2), mesh)) < 5e-7

    term1 = cov_der_t(A, derivative, chr2, contra=(True, False))
    term2 = mf.CovDerivative(Amix2)
    assert sqrt(Integrate(InnerProduct(term1 - term2, term1 - term2), mesh)) < 5e-7

    return


def test_integration_by_parts_2d():
    metric = dg.CigarSoliton().metric
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.15))
    mf = dg.RiemannianManifold(metric)
    # The metric and trigonometric fields require extra quadrature accuracy.
    volume = dx(bonus_intorder=4)
    boundary = ds(bonus_intorder=4)
    omega_T = dg.ScalarField(mf.VolumeForm(VOL), dim=2)
    omega_S = dg.ScalarField(mf.VolumeForm(BND), dim=2)

    f = dg.ScalarField(CF(x**2 * y - 0.1 * y * x), dim=2)
    g = dg.ScalarField(CF(x * y**2 + 0.1 * y * x - 0.73 * x), dim=2)

    X = dg.VectorField(CF((10 * x * y**3 - x**2, y**4 * x - y)))
    # Y = dg.VectorField(CF((y**2 * x - 0.1 * y * x**2, 10 * x * y**3 + x**2 - y)))

    alpha = dg.OneForm(CF((sin(x * y), cos(x) * y**2)))
    beta = dg.OneForm(
        CF((0.2 * y * x**2 + 0.37 * x**3, 2 * x**2 * y**2 + 0.1 * x**2 - 1.34 * y))
    )

    A = dg.TensorField(
        CF(
            (10 * x * y**3 - x**2, y**4 * x - y, sin(x * y), cos(x) * y**2), dims=(2, 2)
        ),
        "00",
    )
    B = dg.TensorProduct(alpha, X)
    C = dg.TensorProduct(alpha, beta)

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.CovDerivative(f), X) * omega_T * volume, mesh)
            - Integrate(
                -mf.InnerProduct(mf.CovDiv(X), f) * omega_T * volume
                + f * mf.InnerProduct(X, mf.normal) * omega_S * boundary,
                mesh,
            )
        )
        < 1e-8
    )

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.CovDerivative(X), A) * omega_T * volume, mesh)
            - Integrate(
                -mf.InnerProduct(mf.CovDiv(A), X) * omega_T * volume
                + mf.InnerProduct(dg.TensorProduct(mf.normal, X), A) * omega_S * boundary,
                mesh,
            )
        )
        < 1e-8
    )

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.CovCurl(X), f) * omega_T * volume, mesh)
            - Integrate(
                mf.InnerProduct(X, mf.CovRot(f)) * omega_T * volume
                + f * mf.InnerProduct(X, mf.tangent) * omega_S * boundary,
                mesh,
            )
        )
        < 1e-8
    )

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.CovCurl(C), X) * omega_T * volume, mesh)
            - Integrate(
                mf.InnerProduct(C, mf.CovRot(X)) * omega_T * volume
                + mf.InnerProduct(C, dg.TensorProduct(X, mf.tangent)) * omega_S * boundary,
                mesh,
            )
        )
        < 5e-8
    )

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.CovInc(C, True), f) * omega_T * volume, mesh)
            - 0.5
            * Integrate(
                mf.InnerProduct(mf.CovCurl(C), mf.CovRot(f)) * omega_T * volume
                + f
                * mf.InnerProduct(mf.CovCurl(C), mf.tangent)
                * omega_S
                * volume(element_boundary=True),
                mesh,
            )
            - 0.5
            * Integrate(
                mf.InnerProduct(C, mf.CovRot(mf.CovRot(f))) * omega_T * volume
                + (
                    mf.InnerProduct(C, dg.TensorProduct(mf.CovRot(f), mf.tangent))
                    + f * mf.InnerProduct(mf.CovCurl(C), mf.tangent)
                )
                * omega_S
                * volume(element_boundary=True),
                mesh,
            )
        )
        < 1e-7
    )

    assert (
        abs(
            Integrate(
                mf.InnerProduct(mf.CovDiv(B), mf.CovDerivative(f)) * omega_T * volume, mesh
            )
            - Integrate(
                -mf.InnerProduct(B, mf.CovHessian(f)) * omega_T * volume
                + mf.InnerProduct(B, dg.TensorProduct(mf.normal, mf.CovDerivative(f)))
                * omega_S
                * volume(element_boundary=True),
                mesh,
            )
        )
        < 1e-7
    )

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.Trace(mf.CovHessian(f)), g) * omega_T * volume, mesh)
            - Integrate(
                -mf.InnerProduct(mf.CovDerivative(f), mf.CovDerivative(g)) * omega_T * volume
                + mf.InnerProduct(mf.CovDerivative(f), mf.normal)
                * g
                * omega_S
                * volume(element_boundary=True),
                mesh,
            )
        )
        < 5e-8
    )
    return


def test_integration_by_parts_3d():
    metric = dg.WarpedProduct().metric
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.1))
    mf = dg.RiemannianManifold(metric)
    omega_T = mf.VolumeForm(VOL)
    omega_S = mf.VolumeForm(BND)

    X = dg.VectorField(CF((10 * x * y**3 - x**2 * z, y**4 * x - y * z, z * x * y)))
    Y = dg.VectorField(
        CF(
            (
                y**2 * x * z - 0.1 * y * x**2,
                10 * x * y**3 + x**2 - y * z,
                sin(z) + cos(x * y),
            )
        )
    )

    alpha = dg.OneForm(CF((sin(x * y), cos(x) * y**2, 2 * x * y * z)))
    beta = dg.OneForm(
        CF(
            (
                0.2 * y * x**2 + 0.37 * x**3 * z,
                2 * x**2 * y**2 + 0.1 * x**2 - 1.34 * y * z,
                cos(x * y) + 0.1 * z,
            )
        )
    )

    assert (
        abs(
            Integrate(
                mf.InnerProduct(mf.CovCurl(X), Y) * omega_T * dx(bonus_intorder=3), mesh
            )
            - Integrate(
                mf.InnerProduct(X, mf.CovCurl(Y)) * omega_T * dx(bonus_intorder=3)
                - mf.InnerProduct(mf.Cross(X, mf.normal), Y)
                * omega_S
                * ds(bonus_intorder=3),
                mesh,
            )
        )
        < 1e-8
    )

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.CovCurl(X), alpha) * omega_T * dx, mesh)
            - Integrate(
                mf.InnerProduct(X, mf.CovCurl(alpha)) * omega_T * dx
                - mf.InnerProduct(mf.Cross(X, mf.normal), alpha) * omega_S * ds,
                mesh,
            )
        )
        < 1e-7
    )

    assert (
        abs(
            Integrate(mf.InnerProduct(mf.CovCurl(alpha), beta) * omega_T * dx, mesh)
            - Integrate(
                mf.InnerProduct(alpha, mf.CovCurl(beta)) * omega_T * dx
                - mf.InnerProduct(mf.Cross(alpha, mf.normal), beta) * omega_S * ds,
                mesh,
            )
        )
        < 1e-8
    )
    return


@pytest.mark.parametrize(
    ("left_type", "right_type", "non_diagonal_value"),
    [
        pytest.param(dg.VectorField, dg.VectorField, (0.5, -1, 1.5), id="vectors"),
        pytest.param(dg.VectorField, dg.OneForm, (0, 0, 1), id="vector-form"),
        pytest.param(dg.OneForm, dg.VectorField, (0, -0.5, 1), id="form-vector"),
        pytest.param(dg.OneForm, dg.OneForm, (0, 0, 0.5), id="forms"),
    ],
)
@pytest.mark.parametrize("non_diagonal", [False, True], ids=["euclidean", "non-diagonal"])
def test_cross_volume_tensor(
    left_type, right_type, non_diagonal_value, non_diagonal, make_unit_cube_mesh
):
    mesh = make_unit_cube_mesh(maxh=0.8)
    point = mesh(0.2, 0.3, 0.4)
    if non_diagonal:
        metric = CF((2, 1, 0, 1, 2, 1, 0, 1, 2), dims=(3, 3))
        # The value is (a x b)/2 in coordinates, where a and b are the
        # covariant representatives and sqrt(det(g)) = 2.
        expected = non_diagonal_value
    else:
        metric = Id(3)
        expected = (0, 0, 1)
    manifold = dg.RiemannianManifold(metric)
    left = left_type(CF((1, 0, 0)))
    right = right_type(CF((0, 1, 0)))

    for first, second, sign in ((left, right, 1), (right, left, -1)):
        actual = manifold.Cross(first, second)
        assert tuple(actual.dims) == (3,)
        assert actual.covariant_indices == "0"
        assert actual(point) == pytest.approx(
            tuple(sign * component for component in expected), abs=1e-12
        )


@pytest.mark.parametrize("dim, expected", [(2, "1"), (3, "10")])
def test_covcurl_tensor_variance(dim, expected):
    manifold = dg.RiemannianManifold(Id(dim))
    curl = manifold.CovCurl(dg.TensorField(Id(dim), "11"))
    assert curl.covariant_indices == expected

    with pytest.raises(NgException, match="CovCurl: only available.*covariant indices 10"):
        manifold.CovCurl(dg.TensorField(Id(dim), "10"))


def test_covcurl_one_form_2d_euclidean(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))

    curl = manifold.CovCurl(dg.OneForm(CF((-y, x))))

    assert tuple(curl.dims) == ()
    assert curl.covariant_indices == ""
    assert curl(mesh(0.2, 0.3)) == pytest.approx(2)


def test_covcurl_rowwise_covariant_tensor_3d_euclidean():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.3))
    mf = dg.RiemannianManifold(Id(3))

    T = dg.TensorField(
        CF(
            (
                0,
                -z,
                y,
                z,
                0,
                -x,
                -y,
                x,
                0,
            ),
            dims=(3, 3),
        ),
        "11",
    )

    out = mf.CovCurl(T)
    expected = dg.TensorField(
        CF(
            (
                2,
                0,
                0,
                0,
                2,
                0,
                0,
                0,
                2,
            ),
            dims=(3, 3),
        ),
        "10",
    )

    assert out.covariant_indices == "10"
    assert (
        sqrt(
            Integrate(
                InnerProduct(out.coef - expected.coef, out.coef - expected.coef), mesh
            )
        )
        < 1e-10
    )


if __name__ == "__main__":
    pytest.main([__file__])
