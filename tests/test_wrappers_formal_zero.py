import pickle

import pytest
from netgen.csg import unit_cube
from netgen.occ import unit_square
from ngsolve import BBND, BND, VOL, CF, Id, Integrate, Mesh, ZeroCF, x, y, z
from ngsolve.fem import Einsum

import ngsdiffgeo as dg
from tests._helpers import assert_l2_close, l2_norm


@pytest.mark.parametrize(
    "slot, degrees", [("left", (2, 2)), ("right", (0, 0)), ("both", (2, 0))]
)
def test_boundary_star_changes_only_selected_formal_degrees(
    rm_euclidean_3d, slot, degrees
):
    form = dg.FormalZeroDoubleForm(0, 2, 3)
    result = rm_euclidean_3d.star(form, vb=BND, slot=slot)

    assert isinstance(result, dg.FormalZeroDoubleForm)
    assert (result.degree_left, result.degree_right) == degrees
    assert result.dim_space == 3


@pytest.mark.parametrize("slot", ["middle", 2])
def test_star_rejects_unknown_slot_before_formal_zero(rm_euclidean_2d, slot):
    form = dg.FormalZeroDoubleForm(1, 0, 2)
    with pytest.raises(ValueError, match="slot must be"):
        rm_euclidean_2d.star(form, slot=slot)


@pytest.mark.parametrize("operation", ["ContractSlot", "d_cov", "delta_cov", "CovDiv"])
def test_single_slot_operations_reject_both_on_formal_zero(rm_euclidean_2d, operation):
    form = dg.FormalZeroDoubleForm(0, 1, 2)
    method = getattr(rm_euclidean_2d, operation)
    args = (rm_euclidean_2d.normal,) if operation == "ContractSlot" else ()

    with pytest.raises(ValueError, match=f"{operation}: slot must be 'left' or 'right'"):
        method(form, *args, slot="both")


def test_contract_slot_formal_preserves_negative_degree_propagation():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    phi = dg.DoubleForm(x + y, p=0, q=0, dim=dim)
    X = rm.normal

    out_left = rm.ContractSlot(phi, X, slot="left")
    out_both = rm.ContractSlot(out_left, X, slot="right")

    assert isinstance(out_left, dg.FormalZeroDoubleForm)
    assert out_left.degree_left == -1
    assert out_left.degree_right == 0
    assert isinstance(out_both, dg.FormalZeroDoubleForm)
    assert out_both.degree_left == -1
    assert out_both.degree_right == -1


def test_project_doubleform_formal_preserves_degree_effect_on_empty_slots():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    phi = dg.DoubleForm(x + y, p=0, q=0, dim=dim)

    out = rm.ProjectDoubleForm(phi, left="n", right="n")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == -1


def test_star_formal_recovers_nonnegative_degree_from_negative_formal_zero():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    phi = dg.FormalZeroDoubleForm(-1, -1, dim)

    out = dg.star(phi, rm, vb=BND, double=True)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 3
    assert out.degree_right == 3


def test_inv_star_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    phi = dg.FormalZeroDoubleForm(-1, -1, dim)

    out = dg.inv_star(phi, rm, vb=BND, double=True)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 3
    assert out.degree_right == 3


def test_star_dispatches_concrete_overdegree_doubleform_to_formal_zero():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    twoform_cf = CF(
        (
            0,
            -(1 + x),
            2 + y,
            1 + x,
            0,
            -(3 + z),
            -(2 + y),
            3 + z,
            0,
        ),
        dims=(3, 3),
    )
    phi = dg.DoubleForm(twoform_cf, p=0, q=2, dim=dim)

    out = dg.star(phi, rm, vb=BBND, double=True)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 1
    assert out.degree_right == -1


def test_inv_star_dispatches_concrete_overdegree_doubleform_to_formal_zero():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    twoform_cf = CF(
        (
            0,
            -(1 + x),
            2 + y,
            1 + x,
            0,
            -(3 + z),
            -(2 + y),
            3 + z,
            0,
        ),
        dims=(3, 3),
    )
    phi = dg.DoubleForm(twoform_cf, p=2, q=0, dim=dim)

    out = dg.inv_star(phi, rm, vb=BBND, double=True)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == 1


def test_materialize_zero_preserves_representable_type():
    dim = 2
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))

    zdf = dg.FormalZeroDoubleForm(1, 1, dim)
    mat = dg.materialize_zero(zdf)

    assert isinstance(mat, dg.DoubleForm)
    assert mat.degree_left == 1
    assert mat.degree_right == 1
    assert l2_norm(mat, mesh) < 1e-12


@pytest.mark.parametrize(
    "formal",
    [
        dg.FormalZeroKForm(0, 0),
        dg.FormalZeroKForm(2, 2),
        dg.FormalZeroKForm(3, 2),
        dg.FormalZeroDoubleForm(0, 0, 0),
        dg.FormalZeroDoubleForm(2, 2, 2),
    ],
)
def test_materialized_zero_keeps_shape_symbolics_and_archive(formal):
    concrete = dg.materialize_zero(formal)
    dims = tuple(concrete.dims)
    area = CF((0, 1, -1, 0), dims=(2, 2))
    if not dims:
        direction = CF(1)
    elif len(dims) == 2:
        direction = area
    elif len(dims) == 4:
        direction = Einsum("ij,kl->ijkl", area, area)
    else:
        direction = ZeroCF(dims)
    concrete, expression = pickle.loads(pickle.dumps((concrete, 2 * concrete)))
    assert concrete.dim_space == formal.dim_space
    assert tuple(concrete.dims) == dims
    if isinstance(formal, dg.FormalZeroKForm):
        assert concrete.degree == formal.degree
    else:
        assert (concrete.degree_left, concrete.degree_right) == (
            formal.degree_left, formal.degree_right
        )
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.7))
    assert l2_norm(concrete, mesh) < 1e-12
    assert l2_norm(concrete.Compile(realcompile=False), mesh) < 1e-12
    assert_l2_close(expression.Diff(concrete, direction), 2 * direction, mesh, tol=1e-12)
    assert_l2_close(expression.Replace({concrete: direction}), 2 * direction, mesh, tol=1e-12)


def test_materialized_zero_supports_maximum_concrete_shape():
    concrete = dg.materialize_zero(dg.FormalZeroDoubleForm(4, 4, 4))
    assert tuple(concrete.dims) == (4,) * 8
    assert concrete.dim == 4 ** 8
    assert concrete.is_zero


@pytest.mark.parametrize(
    "formal",
    [dg.FormalZeroKForm(-1, 2), dg.FormalZeroDoubleForm(-1, 1, 2)],
)
def test_formal_zero_division_preserves_degree_and_checks_scalar(formal):
    for divisor in (2, -0.5, 1 + 2j, CF(2), 1 + x, dg.ScalarField(2, dim=2)):
        assert formal / divisor is formal
    for divisor in (0, 0.0, 0j):
        with pytest.raises(ZeroDivisionError, match="divide"):
            formal / divisor
    with pytest.raises(TypeError, match="scalar operands"):
        formal / CF((1, 2))
    with pytest.raises(ValueError, match="dimension"):
        formal / dg.ScalarField(2, dim=3)


def test_scalar_codifferential_can_be_divided():
    manifold = dg.RiemannianManifold(Id(2))
    zero = dg.delta(dg.ScalarField(x), manifold) / 2
    assert isinstance(zero, dg.FormalZeroKForm)
    assert (zero.degree, zero.dim_space) == (-1, 0)


def test_materialize_zero_rejects_negative_degree():
    with pytest.raises(ValueError, match="negative degree"):
        dg.materialize_zero(dg.FormalZeroDoubleForm(-1, 0, 3))


def test_materialize_zero_rejects_unsupported_concrete_rank_before_allocation():
    with pytest.raises(ValueError, match="supported concrete rank 8"):
        dg.materialize_zero(dg.FormalZeroKForm(9, 4))

    with pytest.raises(ValueError, match="supported concrete rank 8"):
        dg.materialize_zero(dg.FormalZeroDoubleForm(5, 4, 4))

    with pytest.raises(ValueError, match="with dim 10000"):
        dg.materialize_zero(dg.FormalZeroKForm(8, 10000))


def test_wedge_formal_preserves_degree_sum():
    dim = 3
    alpha = dg.OneForm(CF((1 + x, 2 + y, 3 + z)))
    df = dg.DoubleForm(Einsum("i,j->ij", alpha, alpha), p=1, q=1, dim=dim)
    zdf = dg.FormalZeroDoubleForm(-1, 0, dim)

    out = dg.Wedge(zdf, df)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 1


def test_inner_product_formal_collapses_formal_zero_to_scalar_zero():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    alpha = dg.OneForm(CF((1 + x, 2 + y)))
    beta = dg.OneForm(CF((2 + x, 3 + y)))
    df = dg.DoubleForm(Einsum("i,j->ij", alpha, beta), p=1, q=1, dim=dim)
    zdf = dg.FormalZeroDoubleForm(1, 1, dim)

    out = rm.InnerProduct(zdf, df, forms=True)

    assert Integrate(out, mesh) == pytest.approx(0)


def test_formal_zero_doubleform_innerproduct_returns_scalar_cf():
    dim = 3
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)
    df = dg.DoubleForm(1 + x + y + z, p=0, q=0, dim=dim)

    out = zdf.InnerProduct(df)

    assert hasattr(out, "dim")
    assert out.dim == 1


def test_formal_zero_doubleform_innerproduct_rejects_degree_mismatch():
    dim = 3
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)
    alpha = dg.OneForm(CF((1 + x, 2 + y, 3 + z)))
    df = dg.DoubleForm(alpha, p=1, q=0, dim=dim)

    with pytest.raises(TypeError, match="matching double-form degrees"):
        zdf.InnerProduct(df)


def test_formal_zero_kform_innerproduct_rejects_degree_mismatch():
    dim = 3
    zkf = dg.FormalZeroKForm(1, dim)
    beta = dg.TwoForm(
        CF(
            (
                0,
                -(1 + x),
                2 + y,
                1 + x,
                0,
                -(3 + z),
                -(2 + y),
                3 + z,
                0,
            ),
            dims=(3, 3),
        ),
        dim=dim,
    )

    with pytest.raises(TypeError, match="matching form degrees"):
        zkf.InnerProduct(beta)


def test_slot_inner_product_dispatches_formal_zero_input():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.35))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(1, 1, dim)

    out = rm.SlotInnerProduct(zdf, vb=VOL, forms=True)

    assert Integrate(out, mesh) == pytest.approx(0)


def test_slot_inner_product_top_level_dispatches_formal_zero_input():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.35))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(1, 1, dim)

    out = dg.slot_inner_product(zdf, rm, vb=VOL, forms=True)

    assert Integrate(out, mesh) == pytest.approx(0)


def test_inner_product_formal_zero_preserves_rank_mismatch_error_for_kforms():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zkf = dg.FormalZeroKForm(1, dim)
    beta = dg.TwoForm(
        CF(
            (
                0,
                -(1 + x),
                2 + y,
                1 + x,
                0,
                -(3 + z),
                -(2 + y),
                3 + z,
                0,
            ),
            dims=(3, 3),
        ),
        dim=dim,
    )

    with pytest.raises(TypeError, match="matching form degrees"):
        rm.InnerProduct(zkf, beta)


def test_inner_product_formal_zero_preserves_rank_mismatch_error_for_doubleforms():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(1, 1, dim)
    alpha = dg.OneForm(CF((1 + x, 2 + y, 3 + z)))
    df = dg.DoubleForm(alpha, p=1, q=0, dim=dim)

    with pytest.raises(TypeError, match="matching double-form degrees"):
        rm.InnerProduct(zdf, df, forms=True)


def test_projectdoubleform_dispatches_formal_zero_input():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)

    out = rm.ProjectDoubleForm(zdf, left="n", right="n")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == -1


def test_project_doubleform_formal_keeps_concrete_00_under_noncontracting_projection():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    alpha = dg.OneForm(CF((1 + x, 2 + y, 3 + z)))
    beta = dg.OneForm(CF((2 + x, 3 + y, 4 + z)))
    df11 = dg.DoubleForm(Einsum("i,j->ij", alpha, beta), p=1, q=1, dim=dim)
    df00 = rm.ProjectDoubleForm(df11, left="n", right="m", conormal=rm.edge_conormals[0])

    out = rm.ProjectDoubleForm(df00, left="E", right="E")

    assert isinstance(df00, dg.DoubleForm)
    assert df00.degree_left == 0
    assert df00.degree_right == 0
    assert isinstance(out, dg.DoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 0
    assert out.coef.dim == 1


def test_contractslot_dispatches_formal_zero_input():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)

    out = rm.ContractSlot(zdf, rm.normal, slot="left")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == 0


def test_contraction_formal_preserves_kform_degree_drop():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zkf = dg.FormalZeroKForm(2, dim)

    out = rm.Contraction(zkf, rm.normal, slot=0)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == 1
    assert out.dim_space == dim


def test_contraction_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zkf = dg.FormalZeroKForm(1, dim)

    out = rm.Contraction(rm.normal, zkf, slot=0)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == 0
    assert out.dim_space == dim


def test_d_formal_preserves_kform_degree_propagation():
    dim = 3
    zkf = dg.FormalZeroKForm(-1, dim)

    out = dg.d(zkf)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == 0
    assert out.dim_space == dim


def test_d_dispatches_formal_zero_input():
    dim = 3
    zkf = dg.FormalZeroKForm(1, dim)

    out = dg.d(zkf)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == 2
    assert out.dim_space == dim


def test_delta_formal_preserves_kform_degree_propagation():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zkf = dg.FormalZeroKForm(0, dim)

    out = dg.delta(zkf, rm)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == -1
    assert out.dim_space == dim


def test_delta_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zkf = dg.FormalZeroKForm(2, dim)

    out = rm.delta(zkf)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == 1
    assert out.dim_space == dim


def test_delta_dispatches_concrete_scalar_to_formal_zero():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    f = dg.ScalarField(x + y, dim=dim)

    out = rm.delta(f)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == -1
    assert out.dim_space == dim


@pytest.mark.parametrize("operator", ["d_cov", "delta_cov"])
def test_covariant_form_derivative_rejects_formal_zero_kform(operator):
    manifold = dg.RiemannianManifold(Id(3))
    form = dg.FormalZeroKForm(1, 3)

    with pytest.raises(TypeError, match="expects a DoubleForm"):
        getattr(manifold, operator)(form)


@pytest.mark.parametrize("typed", [False, True], ids=["coefficient", "scalar-field"])
def test_covariant_form_derivatives_resolve_scalar_input_grade(typed):
    manifold = dg.RiemannianManifold(Id(3))
    scalar = dg.ScalarField(x, dim=3) if typed else x

    differential = manifold.d_cov(scalar, slot="right")
    codifferential = manifold.delta_cov(scalar)

    assert (differential.degree_left, differential.degree_right) == (0, 1)
    assert isinstance(codifferential, dg.FormalZeroDoubleForm)
    assert (codifferential.degree_left, codifferential.degree_right) == (-1, 0)
    assert codifferential.dim_space == manifold.dim


def test_d_cov_formal_preserves_degree_propagation():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(-1, 0, dim)

    out_left = rm.d_cov(zdf, slot="left")
    out_right = rm.d_cov(zdf, slot="right")

    assert isinstance(out_left, dg.FormalZeroDoubleForm)
    assert out_left.degree_left == 0
    assert out_left.degree_right == 0
    assert isinstance(out_right, dg.FormalZeroDoubleForm)
    assert out_right.degree_left == -1
    assert out_right.degree_right == 1


def test_delta_cov_formal_preserves_degree_propagation():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(-1, 0, dim)

    out_left = rm.delta_cov(zdf, slot="left")
    out_right = rm.delta_cov(zdf, slot="right")

    assert isinstance(out_left, dg.FormalZeroDoubleForm)
    assert out_left.degree_left == -2
    assert out_left.degree_right == 0
    assert isinstance(out_right, dg.FormalZeroDoubleForm)
    assert out_right.degree_left == -1
    assert out_right.degree_right == -1


def test_d_cov_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(-1, 0, dim)

    out = rm.d_cov(zdf, slot="left")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 0


def test_delta_cov_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(-1, 0, dim)

    out = rm.delta_cov(zdf, slot="right")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == -1


def test_delta_cov_dispatches_concrete_00_to_formal_zero():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    df = dg.DoubleForm(x + y + z, p=0, q=0, dim=dim)

    out = rm.delta_cov(df, slot="left")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == 0


def test_covdiv_formal_preserves_degree_propagation():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(0, 1, dim)

    out = rm.CovDiv(zdf, slot="right")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 0
    assert out.dim_space == dim


def test_covdiv_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)

    out = rm.CovDiv(zdf, slot="left")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == 0
    assert out.dim_space == dim


def test_covdivformal_method_preserves_degree_propagation():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(1, 0, dim)

    out = rm.CovDiv(zdf, slot="left")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 0
    assert out.dim_space == dim


def test_trace_formal_preserves_doubleform_degree_drop():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(1, 2, dim)

    out = rm.Trace(zdf, l=1)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 1
    assert out.dim_space == dim


def test_trace_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)

    out = rm.Trace(zdf)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == -1
    assert out.dim_space == dim


def test_traceformal_method_preserves_doubleform_degree_drop():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(2, 2, dim)

    out = rm.Trace(zdf, l=2)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 0
    assert out.dim_space == dim


def test_trace_sigma_formal_preserves_doubleform_degree_drop():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(1, 1, dim)

    out = rm.TraceSigma(zdf, rm.G)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 0
    assert out.dim_space == dim


def test_trace_sigma_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(0, 1, dim)

    out = rm.TraceSigma(zdf, rm.G)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == 0
    assert out.dim_space == dim


def test_trace_dispatches_concrete_overtrace_to_formal_zero():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    alpha = dg.TwoForm(CF((0, x, -x, 0), dims=(2, 2)), dim=dim)
    beta = dg.TwoForm(CF((0, 1 + y, -(1 + y), 0), dims=(2, 2)), dim=dim)
    df = dg.DoubleForm(Einsum("ij,kl->ijkl", alpha, beta), p=2, q=2, dim=dim)

    out = rm.Trace(df, l=3)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == -1


def test_trace_sigma_dispatches_concrete_00_to_formal_zero():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    df = dg.DoubleForm(x + y, p=0, q=0, dim=dim)

    out = rm.TraceSigma(df, rm.G)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == -1


def test_covdiv_dispatches_concrete_00_to_formal_zero():
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    df = dg.DoubleForm(x + y, p=0, q=0, dim=dim)

    out = rm.CovDiv(df, slot="left")

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == -1
    assert out.degree_right == 0


@pytest.mark.parametrize("vector_first", [False, True])
def test_contraction_dispatches_concrete_scalar_to_formal_zero(vector_first):
    dim = 2
    rm = dg.RiemannianManifold(Id(dim))
    f = dg.ScalarField(x + y, dim=dim)

    args = (rm.normal, f) if vector_first else (f, rm.normal)
    out = rm.Contraction(*args, slot=0)

    assert isinstance(out, dg.FormalZeroKForm)
    assert out.degree == -1
    assert out.dim_space == dim


def test_s_dispatches_concrete_overdegree_to_formal_zero():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    dx = dg.OneForm(CF((1, 0, 0)))
    dy = dg.OneForm(CF((0, 1, 0)))
    dz = dg.OneForm(CF((0, 0, 1)))
    vol = dg.Wedge(dx, dg.Wedge(dy, dz))
    df = dg.DoubleForm(Einsum("ijk,lmn->ijklmn", vol, vol), p=3, q=3, dim=dim)

    out = rm.s(df)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 4
    assert out.degree_right == 2
    assert out.dim_space == dim


def test_s_dispatches_formal_zero_input():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))
    zdf = dg.FormalZeroDoubleForm(2, 1, dim)

    out = rm.s(zdf)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 3
    assert out.degree_right == 0
    assert out.dim_space == dim


def test_formal_chain_matches_option_a_degree_recovery():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.35))
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    dx = dg.OneForm(CF((1, 0, 0)))
    dy = dg.OneForm(CF((0, 1, 0)))
    dz = dg.OneForm(CF((0, 0, 1)))
    vol = dg.Wedge(dx, dg.Wedge(dy, dz))
    phi = dg.DoubleForm(Einsum("ijk,lmn->ijklmn", vol, vol), p=3, q=3, dim=dim)

    tmp = dg.inv_star(phi, rm, vb=VOL, double=True)
    assert isinstance(tmp, dg.DoubleForm)
    assert tmp.degree_left == 0
    assert tmp.degree_right == 0

    tmp = rm.ProjectDoubleForm(tmp, left="n", right="n")
    assert isinstance(tmp, dg.FormalZeroDoubleForm)
    assert tmp.degree_left == -1
    assert tmp.degree_right == -1

    tmp = dg.star(tmp, rm, vb=BND, double=True)
    assert isinstance(tmp, dg.FormalZeroDoubleForm)
    assert tmp.degree_left == 3
    assert tmp.degree_right == 3


def test_formal_zero_adds_cleanly_to_concrete_doubleform():
    dim = 3
    rm = dg.RiemannianManifold(Id(dim))

    phi = dg.DoubleForm(x + y + z, p=0, q=0, dim=dim)
    alpha = dg.OneForm(CF((1 + x, 2 + y, 3 + z)))
    beta = dg.OneForm(CF((2 + x, 3 + y, 4 + z)))
    psi = dg.DoubleForm(Einsum("i,j->ij", alpha, beta), p=1, q=1, dim=dim)

    term1 = dg.Wedge(rm.ContractSlot(phi, rm.normal, slot="left"), psi)
    term2 = dg.Wedge(phi, rm.ContractSlot(psi, rm.normal, slot="left"))
    out = term1 + term2

    assert isinstance(term1, dg.FormalZeroDoubleForm)
    assert isinstance(term2, dg.DoubleForm)
    assert isinstance(out, dg.DoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 1


def test_scalarfield_add_formal_zero_doubleform_keeps_00_doubleform():
    dim = 3
    f = dg.ScalarField(x + y + z, dim=dim)
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)

    out = f + zdf

    assert isinstance(out, dg.DoubleForm)
    assert out.degree_left == 0
    assert out.degree_right == 0


def test_typed_kform_add_formal_zero_kform_keeps_type():
    dim = 2
    alpha = dg.OneForm(CF((1 + x, 2 + y)))
    zkf = dg.FormalZeroKForm(1, dim)

    out = alpha + zkf

    assert isinstance(out, dg.OneForm)
    assert out.degree == 1


@pytest.mark.parametrize("double", [False, True], ids=["kform", "doubleform"])
def test_formal_zero_arithmetic(make_unit_square_mesh, double):
    mesh = make_unit_square_mesh(maxh=0.7)
    point = mesh(0.31, 0.48)
    if double:
        zero = dg.FormalZeroDoubleForm(1, 1, 2)
        entries = (1, 2, -3, 5)
        form = dg.DoubleForm(CF(entries, dims=(2, 2)), p=1, q=1, dim=2)
    else:
        zero = dg.FormalZeroKForm(1, 2)
        entries = (3, -5)
        form = dg.OneForm(CF(entries))

    for result in (zero + zero, zero - zero, -zero, 3 * zero, zero * (1 + 2j)):
        assert isinstance(result, type(zero))
        assert result.dim_space == 2
        if double:
            assert (result.degree_left, result.degree_right) == (1, 1)
        else:
            assert result.degree == 1

    for result, sign in ((zero + form, 1), (zero - form, -1), (form - zero, 1)):
        assert tuple(result.dims) == tuple(form.dims)
        expected = tuple(sign * entry for entry in entries)
        assert result(point) == pytest.approx(expected, rel=0, abs=1e-14)

    assert zero.Norm()(point) == 0
    assert zero.InnerProduct(form)(point) == 0


@pytest.mark.parametrize(
    "other",
    [
        dg.FormalZeroKForm(2, 2),
        dg.TwoForm(CF((0, 1, -1, 0), dims=(2, 2)), dim=2),
    ],
    ids=["formal", "concrete"],
)
def test_formal_zero_kform_rejects_different_degree(other):
    zero = dg.FormalZeroKForm(1, 2)

    with pytest.raises(TypeError, match="k-forms of different degree"):
        zero + other
    with pytest.raises(TypeError, match="k-forms of different degree"):
        zero - other


def test_wedge_formal_zero_accepts_covariant_11_tensorfield():
    dim = 3
    zdf = dg.FormalZeroDoubleForm(0, 0, dim)
    metric_tf = dg.TensorField(CF((1, 0, 0, 0, 1, 0, 0, 0, 1), dims=(3, 3)), "11")

    out = dg.Wedge(zdf, metric_tf)

    assert isinstance(out, dg.FormalZeroDoubleForm)
    assert out.degree_left == 1
    assert out.degree_right == 1
