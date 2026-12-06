from math import sqrt

import pytest
from netgen.meshing import Element3D, MeshPoint, Pnt
from netgen.meshing import Mesh as NetgenMesh
from netgen.occ import unit_cube, unit_square
from ngsolve import BBND, CF, Id, IfPos, Integrate, Mesh, dx, specialcf, x, y, z
from ngsolve.fem import Einsum

import ngsdiffgeo as dg
from tests._helpers import l2_error, l2_error_bbnd, l2_norm


def test_hodge_star_2d_euclidean():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.25))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    dx = dg.OneForm(CF((1, 0)))
    dy = dg.OneForm(CF((0, 1)))

    star_dx = dg.star(dx, rm)
    star_dy = dg.star(dy, rm)

    assert l2_error(star_dx, dy, mesh) < 1e-12
    assert l2_error(star_dy, -dx, mesh) < 1e-12

    # star of 1 should be the (oriented) area form matching dx^dy with our normalization
    area = dg.Wedge(dx, dy)
    star_one = dg.star(dg.ScalarField(CF(1), dim=dim), rm)
    assert l2_error(star_one, area, mesh) < 1e-12

    # star of top-form returns scalar
    back_to_scalar = dg.star(star_one, rm)
    assert l2_error(back_to_scalar, dg.ScalarField(CF(1), dim=dim), mesh) < 1e-12

    # star-star identity: (-1)^{k(n-k)} for k=1,n=2 gives -1
    ss = dg.star(star_dx, rm)
    assert l2_error(ss, -dx, mesh) < 1e-12


def test_hodge_star_3d_euclidean():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.35))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    dx = dg.OneForm(CF((1, 0, 0)))
    dy = dg.OneForm(CF((0, 1, 0)))
    dz = dg.OneForm(CF((0, 0, 1)))

    expected_star_dx = dg.Wedge(dy, dz)
    star_dx = dg.star(dx, rm)
    assert l2_error(star_dx, expected_star_dx, mesh) < 1e-12

    # star-star identity with k=1, n=3 gives +1
    ss = dg.star(star_dx, rm)
    assert l2_error(ss, dx, mesh) < 1e-12

    # star of zero preserves typing and degree
    zero_form = dg.OneForm(CF((0, 0, 0)))
    star_zero = dg.star(zero_form, rm)
    assert isinstance(star_zero, dg.KForm)
    assert star_zero.degree == 2
    assert l2_norm(star_zero, mesh) < 1e-12


@pytest.mark.parametrize("dim", [2, 3])
def test_star_star_identity(dim):
    mesh = (
        Mesh(unit_square.GenerateMesh(maxh=0.3))
        if dim == 2
        else Mesh(unit_cube.GenerateMesh(maxh=0.35))
    )
    rm = dg.RiemannianManifold(Id(dim))

    if dim == 2:
        dx = dg.OneForm(CF((1, 0)))
        dy = dg.OneForm(CF((0, 1)))
        forms = [
            (dg.ScalarField(CF(1), dim=dim), 0),
            (dx, 1),
            (dy, 1),
            (dg.Wedge(dx, dy), 2),
        ]
    else:
        dx = dg.OneForm(CF((1, 0, 0)))
        dy = dg.OneForm(CF((0, 1, 0)))
        dz = dg.OneForm(CF((0, 0, 1)))
        forms = [
            (dg.ScalarField(CF(1), dim=dim), 0),
            (dx, 1),
            (dy, 1),
            (dz, 1),
            (dg.Wedge(dy, dz), 2),
            (dg.Wedge(dz, dx), 2),
            (dg.Wedge(dx, dy), 2),
            (dg.Wedge(dx, dg.Wedge(dy, dz)), 3),
        ]

    for form, k in forms:
        sign = (-1) ** (k * (dim - k))
        ss = rm.star(rm.star(form))
        assert l2_error(ss, sign * form, mesh) < 1e-10


@pytest.mark.parametrize("dim", [2, 3])
def test_inv_star_is_inverse(dim):
    mesh = (
        Mesh(unit_square.GenerateMesh(maxh=0.3))
        if dim == 2
        else Mesh(unit_cube.GenerateMesh(maxh=0.35))
    )
    rm = dg.RiemannianManifold(Id(dim))

    if dim == 2:
        form = dg.OneForm(CF((1, 0)))
    else:
        form = dg.OneForm(CF((1, 0, 0)))

    back = rm.star(rm.inv_star(form))
    assert l2_error(back, form, mesh) < 1e-10


@pytest.mark.parametrize("dim", [2, 3])
def test_coderivative_degrees_and_zero(dim):
    mesh = (
        Mesh(unit_square.GenerateMesh(maxh=0.3))
        if dim == 2
        else Mesh(unit_cube.GenerateMesh(maxh=0.35))
    )
    rm = dg.RiemannianManifold(Id(dim))

    # δ on scalars returns formal zero of degree -1
    f = dg.ScalarField(CF(1), dim=dim)
    delta_f = rm.delta(f)
    assert isinstance(delta_f, dg.FormalZeroKForm)
    assert delta_f.degree == -1

    # δ on constant 1-forms is zero and drops degree
    if dim == 2:
        dx = dg.OneForm(CF((1, 0)))
    else:
        dx = dg.OneForm(CF((1, 0, 0)))
    delta_dx = dg.delta(dx, rm)
    assert delta_dx.degree == 0
    assert l2_norm(delta_dx, mesh) < 1e-12

    # δ on a constant top-form is zero and has degree k-1
    if dim == 2:
        top = dg.Wedge(dx, dg.OneForm(CF((0, 1))))
    else:
        dy = dg.OneForm(CF((0, 1, 0)))
        dz = dg.OneForm(CF((0, 0, 1)))
        top = dg.Wedge(dx, dg.Wedge(dy, dz))
    delta_top = rm.delta(top)
    assert delta_top.degree == top.degree - 1
    assert l2_norm(delta_top, mesh) < 1e-12


def test_hodge_star_bbnd_star_star_identity_3d():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.35))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    f = dg.ScalarField(1 + x + 2 * y - 0.5 * z, dim=dim)
    sf = dg.star(f, rm, vb=BBND)
    assert sf.degree == 1
    ssf = dg.star(sf, rm, vb=BBND)
    assert l2_error_bbnd(ssf, f, mesh) < 1e-10

    alpha = dg.OneForm(rm.tangent)
    sa = dg.star(alpha, rm, vb=BBND)
    assert sa.degree == 0
    ssa = dg.star(sa, rm, vb=BBND)
    assert l2_error_bbnd(ssa, alpha, mesh) < 1e-10

    back = dg.inv_star(sf, rm, vb=BBND)
    assert l2_error_bbnd(back, f, mesh) < 1e-10


def test_hodge_star_bbnd_doubleform_and_slots_3d():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.35))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(rm.tangent)
    df = dg.DoubleForm(Einsum("i,j->ij", alpha, alpha), p=1, q=1, dim=dim)

    star_df = dg.star(df, rm, vb=BBND)
    assert star_df.degree_left == 0
    assert star_df.degree_right == 0
    back_df = dg.inv_star(star_df, rm, vb=BBND)
    assert l2_error_bbnd(back_df, df, mesh) < 1e-10

    star_left = dg.star(df, rm, vb=BBND, slot="left")
    assert star_left.degree_left == 0
    assert star_left.degree_right == 1
    back_left = dg.inv_star(star_left, rm, vb=BBND, slot="left")
    assert l2_error_bbnd(back_left, df, mesh) < 1e-10

    star_right = dg.star(df, rm, vb=BBND, slot="right")
    assert star_right.degree_left == 1
    assert star_right.degree_right == 0
    back_right = dg.inv_star(star_right, rm, vb=BBND, slot="right")
    assert l2_error_bbnd(back_right, df, mesh) < 1e-10


@pytest.mark.parametrize("normal_sign", [-1, 1])
@pytest.mark.parametrize("non_diagonal", [False, True], ids=["euclidean", "non-diagonal"])
@pytest.mark.parametrize(
    "reverse_numbering", [False, True], ids=["ascending-ids", "descending-ids"]
)
def test_hodge_star_bbnd_on_numbered_tetrahedron_edge(
    normal_sign, non_diagonal, reverse_numbering
):
    coordinates = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1))
    numbering = (1, 0, 2, 3, 4) if reverse_numbering else (0, 1, 2, 3, 4)
    netgen_mesh = NetgenMesh(dim=3)
    vertices = {
        index: netgen_mesh.Add(MeshPoint(Pnt(*coordinates[index])))
        for index in numbering
    }
    for tetrahedron in ((0, 1, 2, 3), (0, 2, 1, 4)):
        netgen_mesh.Add(Element3D(1, [vertices[index] for index in tetrahedron]))
    mesh = Mesh(netgen_mesh)
    # The physical arrow from the origin to e_x has unit coordinate length.
    on_arrow = IfPos(1e-12 - y**2 - z**2, 1, 0)
    edge_measure = dx(element_vb=BBND)

    def edge_integrals(value):
        return tuple(
            Integrate(value * on_arrow * edge_measure, mesh, element_wise=True)
        )

    tangent_sign = -1 if reverse_numbering else 1
    assert edge_integrals(CF(1)) == pytest.approx((1, 1), abs=1e-12)
    native_tangent = specialcf.tangential(3, consistent=True)
    assert edge_integrals(native_tangent[0]) == pytest.approx(
        (tangent_sign, tangent_sign), abs=1e-12
    )

    if non_diagonal:
        metric = CF((3, 1, 0.5, 1, 4, 0.75, 0.5, 0.75, 5), dims=(3, 3))
        metric_column = (3, 1, 0.5)
    else:
        metric = Id(3)
        metric_column = (1, 0, 0)
    edge_length = sqrt(metric_column[0])
    manifold = dg.RiemannianManifold(metric, normal_sign=normal_sign)
    one = dg.ScalarField(1, dim=3)
    alpha = dg.OneForm(CF((1, 0, 0)))
    beta = dg.OneForm(CF((0, 1, 0)))

    # The ordered normal-conormal frame gives the negative sign relative
    # to the native tangent, which follows ascending endpoint IDs.
    expected_alpha = -tangent_sign / edge_length
    star_one = dg.star(one, manifold, vb=BBND)
    star_alpha = dg.star(alpha, manifold, vb=BBND)
    assert star_one.degree == 1
    assert star_alpha.degree == 0
    for axis, component in enumerate(metric_column):
        expected = expected_alpha * component
        assert edge_integrals(star_one.coef[axis]) == pytest.approx(
            (expected, expected), abs=1e-12
        )
    assert edge_integrals(star_alpha.coef) == pytest.approx(
        (expected_alpha, expected_alpha), abs=1e-12
    )

    for slot, left, right, degrees in (
        ("left", alpha, beta, (0, 1)),
        ("right", beta, alpha, (1, 0)),
    ):
        form = dg.DoubleForm(Einsum("i,j->ij", left, right), p=1, q=1, dim=3)
        result = dg.star(form, manifold, vb=BBND, slot=slot)
        assert (result.degree_left, result.degree_right) == degrees
        # The unstarred block still evaluates on the transverse vector e_y.
        assert edge_integrals(result.coef[1]) == pytest.approx(
            (expected_alpha, expected_alpha), abs=1e-12
        )

    form = dg.DoubleForm(Einsum("i,j->ij", alpha, alpha), p=1, q=1, dim=3)
    result = dg.star(form, manifold, vb=BBND)
    assert (result.degree_left, result.degree_right) == (0, 0)
    assert edge_integrals(result.coef) == pytest.approx(
        (expected_alpha**2, expected_alpha**2), abs=1e-12
    )


if __name__ == "__main__":
    pytest.main([__file__])
