import pytest
from netgen.csg import unit_cube
from netgen.occ import unit_square
from ngsolve import BBND, BND, CF, Id, InnerProduct, Integrate, Mesh, dx, sqrt, x, y, z

import ngsdiffgeo as dg
from tests._helpers import l2_error, l2_error_bbnd, l2_error_bnd, l2_norm_bnd


def two_form_3d(a12, a13, a23):
    return dg.TwoForm(
        CF((0, a12, a13, -a12, 0, a23, -a13, -a23, 0), dims=(3, 3)),
        dim=3,
    )


@pytest.fixture
def oblique_projection_data(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    point = mesh(1, 0.36, VOL_or_BND=BND)
    manifold = dg.RiemannianManifold(CF((2, 1, 1, 1), dims=(2, 2)))
    data = CF((2, 3, -1, 5), dims=(2, 2))
    return point, manifold, data


@pytest.mark.parametrize(
    ("left", "right", "degrees", "expected"),
    [("n", "F", (0, 1), (-6, 0)), ("F", "n", (1, 0), (-2, 0))],
)
def test_double_form_custom_normal_and_tangent(
    oblique_projection_data, left, right, degrees, expected
):
    point, manifold, data = oblique_projection_data
    form = dg.DoubleForm(data, p=1, q=1, dim=2)
    normal = dg.VectorField(CF((0, 1)))

    # The supplied unit normal has metric dual (1, 1).
    # Insertion picks the second row or column, then (a, b) maps to (a-b, 0).
    projected = manifold.ProjectDoubleForm(form, left=left, right=right, normal=normal)

    assert (projected.degree_left, projected.degree_right) == degrees
    assert projected.covariant_indices == "1"
    assert projected(point) == pytest.approx(expected, rel=0, abs=1e-13)


@pytest.mark.parametrize(
    ("variance", "expected"),
    [("10", (0, 1)), ("11", (-2, -2)), ("00", (0, 5)), ("01", (3, 3))],
)
def test_tensor_normal_projection_respects_variance(
    oblique_projection_data, variance, expected
):
    point, manifold, data = oblique_projection_data
    tensor = dg.TensorField(data, variance)

    # At x=1 the unit normal is (1, -1) with metric dual (1, 0).
    # The tangent projector sends (a, b) to (0, a+b) on vectors and (b, b) on covectors.
    projected = manifold.ProjectTensor(tensor, mode="n")

    assert projected.covariant_indices == variance[1]
    assert projected(point) == pytest.approx(expected, rel=0, abs=1e-13)


def test_boundary_vector_derivative_projects_both_slots(oblique_projection_data):
    point, manifold, _ = oblique_projection_data
    field = dg.VectorField(CF((2 * x + 3 * y, -x + 5 * y)))
    result = manifold.CovDerivative(field, vb=BND)

    # At x=1 the projected dy is (1, 1) and the projected y derivative is (0, 8).
    assert result.covariant_indices == "10"
    assert tuple(result.dims) == (2, 2)
    assert result(point) == pytest.approx((0, 8, 0, 8), rel=0, abs=1e-10)


@pytest.fixture
def square_double_form(make_unit_square_mesh, rm_euclidean_2d):
    alpha = dg.OneForm(CF((x + 1, y + 2)))
    beta = dg.OneForm(CF((2 * x, 3 * y)))
    form = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=1, dim=2)
    return make_unit_square_mesh(), rm_euclidean_2d, form


@pytest.mark.parametrize("slot, axis", [("left", 0), ("right", 1)], ids=["left", "right"])
def test_double_form_tangent_projection_kills_normal(square_double_form, slot, axis):
    mesh, manifold, form = square_double_form
    modes = {"left": "none", "right": "none"}
    modes[slot] = "F"

    projected = manifold.ProjectDoubleForm(form, **modes)
    normal_component = manifold.Contraction(projected, manifold.normal, slot=axis)
    assert l2_norm_bnd(normal_component, mesh) < 1e-8


@pytest.mark.parametrize("slot, axis", [("left", 0), ("right", 1)], ids=["left", "right"])
def test_double_form_normal_projection_preserves_normal(square_double_form, slot, axis):
    mesh, manifold, form = square_double_form
    modes = {"left": "none", "right": "none"}
    modes[slot] = "n"
    p, q = (0, 1) if axis == 0 else (1, 0)

    projected = manifold.ProjectDoubleForm(form, **modes)
    expected = dg.DoubleForm(
        manifold.Contraction(form, manifold.normal, slot=axis), p=p, q=q, dim=2
    )
    assert (projected.degree_left, projected.degree_right) == (p, q)
    assert l2_error_bnd(projected, expected, mesh) < 1e-8


@pytest.mark.parametrize("slot, axis", [("left", 0), ("right", 1)], ids=["left", "right"])
def test_double_form_contract_slot_matches_tensor_contraction(square_double_form, slot, axis):
    mesh, manifold, form = square_double_form
    p, q = (0, 1) if axis == 0 else (1, 0)

    contracted = manifold.ContractSlot(form, manifold.normal, slot=slot)
    expected = dg.DoubleForm(
        manifold.Contraction(form, manifold.normal, slot=axis), p=p, q=q, dim=2
    )
    assert (contracted.degree_left, contracted.degree_right) == (p, q)
    assert l2_error_bnd(contracted, expected, mesh) < 1e-8


def test_project_doubleform_scalar_with_normal_returns_zero():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    v = dg.ScalarField(x + y, dim=dim)
    proj = rm.ProjectDoubleForm(v, left="n", right="F")
    assert l2_norm_bnd(proj, mesh) < 1e-10


def test_project_doubleform_00_with_normal_returns_zero():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))

    v00 = dg.DoubleForm(x + y, p=0, q=0, dim=dim)
    proj = rm.ProjectDoubleForm(v00, left="n", right="F")
    assert isinstance(proj, dg.FormalZeroDoubleForm)
    assert proj.degree_left == -1
    assert proj.degree_right == 0
    assert l2_norm_bnd(proj, mesh) < 1e-10


def test_double_form_normal_projection_is_pure_contraction_left():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.5))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    alpha = two_form_3d(x + y, y + z, z + x)
    beta = dg.OneForm(CF((1 + x, 2 + y, 3 + z)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=2, q=1, dim=dim)

    proj = rm.ProjectDoubleForm(A, left="n", right="none")
    expected = dg.DoubleForm(rm.Contraction(A, rm.normal, slot=0), p=1, q=1, dim=dim)

    assert proj.degree_left == 1
    assert l2_error_bnd(proj, expected, mesh) < 1e-8


def test_point_tensor_edge_projection(make_unit_square_mesh, rm_euclidean_2d):
    mesh = make_unit_square_mesh(maxh=0.5)
    manifold = rm_euclidean_2d
    tensor = dg.TensorField(CF((1, 2, 3, 4), dims=(2, 2)), "01")
    scalar = dg.ScalarField(2, dim=2)

    projected = manifold.ProjectTensor(tensor, mode="E")

    assert tuple(projected.dims) == (2, 2)
    assert projected.covariant_indices == "01"
    zero = CF((0, 0, 0, 0), dims=(2, 2))
    assert l2_error_bbnd(projected, zero, mesh) == pytest.approx(0)
    assert l2_error_bbnd(manifold.ProjectTensor(scalar, mode="E"), scalar, mesh) == pytest.approx(0)


@pytest.mark.parametrize("slot", ["left", "right"])
@pytest.mark.parametrize("selected_degree", [0, 2], ids=["empty", "positive"])
def test_point_doubleform_edge_projection(
    make_unit_square_mesh, rm_euclidean_2d, slot, selected_degree
):
    mesh = make_unit_square_mesh(maxh=0.5)
    manifold = rm_euclidean_2d
    dx_form = dg.DoubleForm(CF((1, 0)), p=0, q=1, dim=2)
    dy_form = dg.DoubleForm(CF((0, 1)), p=0, q=1, dim=2)
    form = dg.Wedge(dx_form, dy_form)
    if (slot == "left") == (selected_degree == 2):
        form = form.trans

    projected = manifold.ProjectDoubleForm(form, **{slot: "E"})

    assert isinstance(projected, dg.DoubleForm)
    assert (projected.degree_left, projected.degree_right) == (
        form.degree_left, form.degree_right
    )
    assert tuple(projected.dims) == (2, 2)
    assert projected.covariant_indices == "11"
    components = (0, 1, -1, 0) if selected_degree == 0 else (0, 0, 0, 0)
    expected = CF(components, dims=(2, 2))
    assert l2_error_bbnd(projected.coef, expected, mesh) == pytest.approx(0)


@pytest.mark.parametrize("project_remaining", [False, True], ids=["contract", "project"])
def test_point_doubleform_conormal_projection_remains_unavailable(
    rm_euclidean_2d, project_remaining
):
    form = dg.DoubleForm(CF((1, 0)), p=1, q=0, dim=2)
    conormal = dg.VectorField(CF((1, 0)))

    with pytest.raises(Exception, match="edge tangent projector not available|3D"):
        rm_euclidean_2d.ProjectDoubleForm(
            form, left="m", conormal=conormal, project_remaining=project_remaining
        )


@pytest.mark.parametrize(
    "project_remaining, expected",
    [(False, (-6, 0, 15)), (True, (-6, 0, 0))],
    ids=["contract", "project"],
)
def test_right_conormal_after_left_normal_insertion(
    make_unit_cube_mesh, rm_euclidean_3d, project_remaining, expected
):
    mesh = make_unit_cube_mesh(maxh=0.7)
    point = mesh(0.37, 0, 0, VOL_or_BND=BBND)
    alpha = dg.OneForm(CF((1, 2, 3)))
    beta = two_form_3d(2, 3, 5)
    form = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=1, q=2, dim=3)

    # alpha(e_z) beta(e_y, .) = 3 (-2 dx + 5 dz). Only dx survives on the edge.
    result = rm_euclidean_3d.ProjectDoubleForm(
        form,
        left="normal",
        right="conormal",
        normal=dg.VectorField(CF((0, 0, 1))),
        conormal=dg.VectorField(CF((0, 1, 0))),
        project_remaining=project_remaining,
    )

    assert (result.degree_left, result.degree_right) == (0, 1)
    assert result.covariant_indices == "1"
    assert result(point) == pytest.approx(expected, rel=0, abs=1e-12)


def test_double_form_conormal_projection_is_pure_contraction_left():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.5))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    alpha = two_form_3d(x + 2 * y, y + 3 * z, z + 4 * x)
    beta = dg.OneForm(CF((1 + 2 * x, 2 + 3 * y, 3 + 4 * z)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=2, q=1, dim=dim)

    proj = rm.ProjectDoubleForm(
        A,
        left="m",
        right="none",
        conormal=rm.edge_conormals[0],
        project_remaining=False,
    )
    expected = dg.DoubleForm(
        rm.Contraction(A, rm.edge_conormals[0], slot=0), p=1, q=1, dim=dim
    )

    assert proj.degree_left == 1
    assert l2_error_bbnd(proj, expected, mesh) < 1e-8


def test_double_form_conormal_projection_projects_remaining_indices_by_default():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.5))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    alpha = two_form_3d(x + 2 * y, y + 3 * z, z + 4 * x)
    beta = dg.OneForm(CF((1 + 2 * x, 2 + 3 * y, 3 + 4 * z)))
    A = dg.DoubleForm(dg.TensorProduct(alpha, beta), p=2, q=1, dim=dim)

    proj = rm.ProjectDoubleForm(
        A, left="m", right="none", conormal=rm.edge_conormals[0]
    )
    contracted = dg.DoubleForm(
        rm.Contraction(A, rm.edge_conormals[0], slot=0), p=1, q=1, dim=dim
    )
    expected = rm.ProjectDoubleForm(contracted, left="E", right="none")

    assert proj.degree_left == 1
    assert l2_error_bbnd(proj, expected, mesh) < 1e-8


def test_inner_product_forms_accepts_traced_zero_zero_doubleform():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.5))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((0.3 * x * y, z**2, -0.1 * x)))
    beta = dg.OneForm(CF((0.3 * z * y, x * z**2, y**2)))
    phi = dg.DoubleForm(dg.Einsum("i,j->ij", alpha, beta), p=1, q=1, dim=dim)
    psi = dg.DoubleForm(1.0 + x - 0.2 * y, p=0, q=0, dim=dim)

    traced = rm.Trace(rm.star(phi), l=dim - phi.degree_left - psi.degree_left)

    out = rm.InnerProduct(traced, psi, forms=True)
    expected = rm.InnerProduct(
        dg.DoubleForm(traced, p=0, q=0, dim=dim),
        psi,
        forms=True,
    )

    assert l2_error(out, expected, mesh) == pytest.approx(0)


def test_boundary_raise_lower_selected_axes(oblique_projection_data):
    point, manifold, data = oblique_projection_data
    covariant = dg.TensorField(data, "11")
    contravariant = dg.TensorField(data, "00")

    # At x=1 the face metric is the all-ones matrix. Its tangential
    # inverse in ambient coordinates is diag(0, 1).
    raised = manifold.Raise(covariant, [1], vb=BND)
    lowered = manifold.Lower(contravariant, [1], vb=BND)
    assert raised.covariant_indices == "10"
    assert lowered.covariant_indices == "01"
    assert raised(point) == pytest.approx((0, 3, 0, 5), abs=1e-12)
    assert lowered(point) == pytest.approx((5, 5, 4, 4), abs=1e-12)


if __name__ == "__main__":
    pytest.main([__file__])
