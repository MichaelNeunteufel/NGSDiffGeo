import pytest
from netgen.libngpy._meshing import NgException
from netgen.occ import unit_square
from ngsolve import BBND, BND, CF, Id, InnerProduct, Integrate, Mesh, VOL, x, y

import ngsdiffgeo as dg
from tests._helpers import l2_error, l2_norm, l2_norm_bnd


def test_double_form_covariant_derivatives_constant_zero():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((1, 0)))
    beta = dg.OneForm(CF((0, 1)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=1, dim=dim)

    d1 = rm.d_cov(A, slot="left")
    d2 = rm.d_cov(A, slot="right")
    delta1 = rm.delta_cov(A, slot="left")
    delta2 = rm.delta_cov(A, slot="right")

    assert d1.degree_left == 2
    assert d1.degree_right == 1
    assert d2.degree_left == 1
    assert d2.degree_right == 2
    assert delta1.degree_left == 0
    assert delta1.degree_right == 1
    assert delta2.degree_left == 1
    assert delta2.degree_right == 0

    assert l2_norm(d1, mesh) < 1e-12
    assert l2_norm(d2, mesh) < 1e-12
    assert l2_norm(delta1, mesh) < 1e-12
    assert l2_norm(delta2, mesh) < 1e-12


def test_double_form_covariant_d1_matches_left_exterior_derivative():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((0, x)))
    beta = dg.OneForm(CF((1, 0)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=1, dim=dim)

    d1 = rm.d_cov(A, slot="left")
    expected = dg.DoubleForm(dg.TensorProduct(dg.d(alpha), beta), p=2, q=1, dim=dim)
    assert l2_error(d1, expected, mesh) < 1e-8


def test_double_form_covariant_d2_matches_right_exterior_derivative():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((1, 0)))
    beta = dg.OneForm(CF((0, x)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=1, dim=dim)

    d2 = rm.d_cov(A, slot="right")
    expected = dg.DoubleForm(dg.TensorProduct(alpha, dg.d(beta)), p=1, q=2, dim=dim)
    assert l2_error(d2, expected, mesh) < 1e-8


def test_double_form_covariant_codifferentials_divergence():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((x, 0)))
    beta = dg.OneForm(CF((0, y)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=1, dim=dim)

    delta1 = rm.delta_cov(A, slot="left")
    delta2 = rm.delta_cov(A, slot="right")

    expected_delta1 = dg.DoubleForm((-1.0) * beta, p=0, q=1, dim=dim)
    expected_delta2 = dg.DoubleForm((-1.0) * alpha, p=1, q=0, dim=dim)

    assert l2_error(delta1, expected_delta1, mesh) < 1e-8
    assert l2_error(delta2, expected_delta2, mesh) < 1e-8


def test_double_form_covariant_derivatives_boundary_constant_zero():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((1, 0)))
    beta = dg.OneForm(CF((0, 1)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=1, dim=dim)

    d1 = rm.d_cov(A, slot="left", vb=BND)
    d2 = rm.d_cov(A, slot="right", vb=BND)
    delta1 = rm.delta_cov(A, slot="left", vb=BND)
    delta2 = rm.delta_cov(A, slot="right", vb=BND)

    assert l2_norm_bnd(d1, mesh) < 1e-12
    assert l2_norm_bnd(d2, mesh) < 1e-12
    assert l2_norm_bnd(delta1, mesh) < 1e-12
    assert l2_norm_bnd(delta2, mesh) < 1e-12


def test_scalar_d_cov_promotes_to_double_form():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    f = dg.ScalarField(CF(x + y), dim=dim)
    d_left = rm.d_cov(f, slot="left")
    d_right = rm.d_cov(f, slot="right")

    expected_left = dg.DoubleForm(dg.d(f), p=1, q=0, dim=dim)
    expected_right = dg.DoubleForm(dg.d(f), p=0, q=1, dim=dim)

    assert d_left.degree_left == 1
    assert d_left.degree_right == 0
    assert d_right.degree_left == 0
    assert d_right.degree_right == 1
    assert l2_error(d_left, expected_left, mesh) < 1e-8
    assert l2_error(d_right, expected_right, mesh) < 1e-8


def test_double_form_covdiv_slot_degrees():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((x, y)))
    beta = dg.OneForm(CF((1 + x, 1 - y)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=1, dim=dim)

    div_left = rm.CovDiv(A, slot="left")
    div_right = rm.CovDiv(A, slot="right")
    div_left_int = rm.CovDiv(A, slot=0)
    div_right_int = rm.CovDiv(A, slot=1)

    assert div_left.degree_left == 0
    assert div_left.degree_right == 1
    assert div_right.degree_left == 1
    assert div_right.degree_right == 0
    # For A_ij = alpha_i beta_j, differentiate columns on the left
    # and rows on the right. The divergence of beta vanishes.
    point = mesh(0.2, 0.3)
    assert div_left(point) == pytest.approx((2.6, 1.1), abs=1e-10)
    assert div_right(point) == pytest.approx((1.2, 0.7), abs=1e-10)
    assert l2_error(div_left, div_left_int, mesh) < 1e-12
    assert l2_error(div_right, div_right_int, mesh) < 1e-12


def test_double_form_covdiv_slot_degree_zero_returns_formal_zero():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((x, y)))
    A01 = dg.DoubleForm(alpha, p=0, q=1, dim=dim)
    A10 = dg.DoubleForm(alpha, p=1, q=0, dim=dim)

    out_left = rm.CovDiv(A01, slot="left")
    out_right = rm.CovDiv(A10, slot="right")

    assert isinstance(out_left, dg.FormalZeroDoubleForm)
    assert out_left.degree_left == -1
    assert out_left.degree_right == 1
    assert isinstance(out_right, dg.FormalZeroDoubleForm)
    assert out_right.degree_left == 1
    assert out_right.degree_right == -1


def test_covdiv_tensor_backward_compatibility_positional_vb():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    X = dg.VectorField(CF((x + y, x - y)))
    div_positional = rm.CovDiv(X, VOL)
    div_keyword = rm.CovDiv(X, vb=VOL)

    assert l2_error(div_positional, div_keyword, mesh) < 1e-12


@pytest.mark.parametrize("curved", [False, True], ids=["flat", "warped"])
def test_covariant_exterior_derivative_order_on_a_one_form(curved, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.8)
    center = 0.25
    point = mesh(center, 0.32)
    warp = 1 + (x - center)**2 if curved else 1
    manifold = dg.RiemannianManifold(CF((1, 0, 0, warp), dims=(2, 2)))
    alpha = dg.DoubleForm(dg.OneForm((0, 1)), p=0, q=1, dim=2)

    d_left = manifold.d_cov(alpha, slot="left")
    d_right = manifold.d_cov(alpha, slot="right")
    left_right = manifold.d_cov(d_right, slot="left")
    right_left = manifold.d_cov(d_left, slot="right")
    left_left = manifold.d_cov(d_left, slot="left")

    # At x=center, Gamma vanishes and d_x Gamma^y_xy is 1 in the
    # warped metric. The ordinary exterior derivative of dy is zero.
    expected = -1 if curved else 0
    for result, degrees, index, component in (
        (left_right, (1, 2), (0, 0, 1), 0),
        (right_left, (1, 2), (0, 0, 1), expected),
        (left_left, (2, 1), (0, 1, 0), expected),
    ):
        assert (result.degree_left, result.degree_right) == degrees
        assert result.coef[index](point) == pytest.approx(component, rel=0, abs=1e-10)


@pytest.mark.parametrize("curved", [False, True], ids=["flat", "warped"])
def test_mixed_covariant_commutator_acts_on_both_blocks(curved, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    center = 0.25
    point = mesh(center, 0.32, 0.37)
    warp = 1 + (x - center)**2 if curved else 1
    metric = CF((1, 0, 0, 0, warp, 0, 0, 0, 1), dims=(3, 3))
    manifold = dg.RiemannianManifold(metric)
    dx = dg.OneForm((1, 0, 0))
    dy = dg.OneForm((0, 1, 0))
    dz = dg.OneForm((0, 0, 1))
    phi = dg.DoubleForm(
        dg.TensorProduct(dx, dz) + dg.TensorProduct(dz, dx), p=1, q=1, dim=3
    )
    beta = dg.DoubleForm(
        dg.TensorProduct(dg.Wedge(dy, dz), dz), p=2, q=1, dim=3
    )

    def mixed_commutator(form):
        d_left = manifold.d_cov(form, slot="left")
        d_right = manifold.d_cov(form, slot="right")
        left_right = manifold.d_cov(d_right, slot="left")
        right_left = manifold.d_cov(d_left, slot="right")
        return left_right - right_left

    mixed_phi = mixed_commutator(phi)
    mixed_beta = mixed_commutator(beta)
    assert (mixed_phi.degree_left, mixed_phi.degree_right) == (2, 2)
    assert (mixed_beta.degree_left, mixed_beta.degree_right) == (3, 2)

    # In the warped metric at the sample point, [nabla_x,nabla_y] sends
    # dx to dy and dy to -dx, and annihilates dz.
    expected = 1 if curved else 0
    assert mixed_phi.coef[0, 1, 1, 2](point) == pytest.approx(expected, rel=0, abs=1e-10)
    assert mixed_phi.coef[1, 2, 0, 1](point) == pytest.approx(-expected, rel=0, abs=1e-10)
    assert mixed_beta.coef[0, 1, 2, 0, 2](point) == pytest.approx(-expected, rel=0, abs=1e-10)


@pytest.mark.parametrize("rank", [0, 2], ids=["scalar", "mixed-tensor"])
def test_covariant_derivative_at_2d_vertices(rank, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    vertices = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(Id(2))
    if rank == 0:
        field = dg.ScalarField(x + 2 * y, dim=2)
        variance = "1"
    else:
        field = dg.TensorField(CF((x, y, x + y, x - y), dims=(2, 2)), "01")
        variance = "101"

    assert Integrate(CF(1), mesh, definedon=vertices) == pytest.approx(4)
    derivative = manifold.CovDerivative(field, vb=BBND)

    assert isinstance(derivative, dg.OneForm if rank == 0 else dg.TensorField)
    assert derivative.covariant_indices == variance
    assert tuple(derivative.dims) == (2,) * (rank + 1)
    squared_norm = InnerProduct(derivative.coef, derivative.coef)
    assert Integrate(squared_norm, mesh, definedon=vertices) == pytest.approx(0)


@pytest.mark.parametrize(
    "slot, degrees", [("left", (1, 0)), ("right", (0, 1))]
)
def test_exterior_covariant_derivative_at_2d_vertices(
    slot, degrees, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    vertices = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(Id(2))
    field = dg.ScalarField(x + 2 * y, dim=2)

    derivative = manifold.d_cov(field, slot=slot, vb=BBND)

    assert isinstance(derivative, dg.DoubleForm)
    assert (derivative.degree_left, derivative.degree_right) == degrees
    assert tuple(derivative.dims) == (2,)
    squared_norm = InnerProduct(derivative.coef, derivative.coef)
    assert Integrate(squared_norm, mesh, definedon=vertices) == pytest.approx(0)


@pytest.mark.parametrize(
    "slot, degrees, underflow",
    [("left", (1, 0), (-1, 0)), ("right", (0, 1), (0, -1))],
)
def test_covariant_codifferential_at_2d_vertices(
    slot, degrees, underflow, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    vertices = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(Id(2))
    scalar = dg.DoubleForm(dg.ScalarField(x + 2 * y, dim=2), p=0, q=0, dim=2)
    one_form = dg.DoubleForm(dg.OneForm((x, 2 * y)), p=degrees[0], q=degrees[1], dim=2)

    formal = manifold.delta_cov(scalar, slot=slot, vb=BBND)
    assert isinstance(formal, dg.FormalZeroDoubleForm)
    assert (formal.degree_left, formal.degree_right) == underflow

    result = manifold.delta_cov(one_form, slot=slot, vb=BBND)
    assert isinstance(result, dg.DoubleForm)
    assert (result.degree_left, result.degree_right) == (0, 0)
    assert tuple(result.dims) == ()
    assert Integrate(result.coef**2, mesh, definedon=vertices) == pytest.approx(0)

    divergence = manifold.CovDiv(one_form, slot=slot, vb=BBND)
    assert (divergence.degree_left, divergence.degree_right) == (0, 0)
    assert Integrate(divergence.coef**2, mesh, definedon=vertices) == pytest.approx(0)


def test_covariant_divergence_of_vector_at_2d_vertices(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    vertices = mesh.BBoundaries(".*")
    manifold = dg.RiemannianManifold(Id(2))

    divergence = manifold.CovDiv(dg.VectorField((x, y)), vb=BBND)

    assert isinstance(divergence, dg.ScalarField)
    assert Integrate(divergence.coef**2, mesh, definedon=vertices) == pytest.approx(0)


@pytest.mark.parametrize("kind", ["vector", "double_form"])
def test_covariant_divergence_rejects_3d_edges(rm_euclidean_3d, kind):
    if kind == "vector":
        field = dg.VectorField((x, y, 1))
    else:
        field = dg.DoubleForm(dg.OneForm((x, y, 1)), p=1, q=0, dim=3)

    with pytest.raises(NgException, match="CovDivergence: .*BBND vertices in 2D"):
        rm_euclidean_3d.CovDiv(field, vb=BBND)


def test_covariant_divergence_rejects_block_slot_on_vector(rm_euclidean_2d):
    with pytest.raises(ValueError, match="only supported for DoubleForm"):
        rm_euclidean_2d.CovDiv(dg.VectorField((x, y)), slot="right", vb=VOL)


if __name__ == "__main__":
    pytest.main([__file__])
