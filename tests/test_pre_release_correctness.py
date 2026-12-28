"""Regression oracles for complex and intrinsic manifold contractions."""

import numpy as np
import pytest
import ngsolve as ng

import ngsdiffgeo as dg


def _basis_tensor(rank, dim, entry, value=1):
    components = np.zeros((dim,) * rank, dtype=complex if isinstance(value, complex) else float)
    components[entry] = value
    return ng.CF(tuple(components.flat), dims=components.shape)


def _assert_constant_on_triangle_rule(coefficient, expected, mesh):
    # A mapped rule exercises the compiled evaluator behind the point interface.
    points = mesh.MapToAllElements(ng.IntegrationRule(ng.ET.TRIG, 1), ng.VOL)
    assert len(points) > 0
    reference = np.full((len(points), 1), expected)
    np.testing.assert_allclose(coefficient(points), reference, atol=1e-12, rtol=1e-12)


@pytest.mark.native_jit
@pytest.mark.parametrize("mask, expected_factor", [("00", 0.5), ("11", -0.5 / 5.75)])
def test_native_complex_trace(mask, expected_factor, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    metric = ng.CF((2, 0.5, 0.5, 3), dims=(2, 2))
    manifold = dg.RiemannianManifold(metric)
    field = dg.TensorField(_basis_tensor(2, 2, (0, 1), 2 + 3j), mask)
    trace = manifold.Trace(field).Compile(realcompile=True, wait=True, maxderiv=0)
    expected = expected_factor * (2 + 3j)
    assert trace(mesh(0.3, 0.4)) == pytest.approx(expected)
    _assert_constant_on_triangle_rule(trace, expected, mesh)


@pytest.mark.parametrize("mask", ["00", "11"])
@pytest.mark.parametrize("phase", [1, 1j], ids=["real", "complex"])
def test_trace_linearity_diff_and_replace(mask, phase, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.Id(2))
    t = ng.Parameter(2)
    field = dg.TensorField(t * _basis_tensor(2, 2, (0, 0), phase), mask)
    replacement = dg.TensorField(_basis_tensor(2, 2, (1, 1), 2 + 3j), mask)
    trace = manifold.Trace(field)
    point = mesh(0.3, 0.4)

    assert trace(point) == pytest.approx(2 * phase)
    assert trace.Diff(t, ng.CF(1))(point) == pytest.approx(phase)
    assert trace.Replace({field: replacement})(point) == pytest.approx(2 + 3j)
    assert trace.Compile()(point) == pytest.approx(2 * phase)


@pytest.mark.parametrize("phase", [1, 1j], ids=["real", "complex"])
def test_differential_traces_are_complex_linear(phase, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.Id(2))
    point = mesh(0.3, 0.4)
    one_form = dg.OneForm(phase * ng.CF((ng.x, 0)))
    scalar = dg.ScalarField(phase * ng.x**2, dim=2)
    hessian_test = dg.DoubleForm(
        phase * ng.x**2 * _basis_tensor(2, 2, (0, 0)), p=1, q=1, dim=2
    )
    assert manifold.CovDiv(one_form)(point) == pytest.approx(phase)
    assert manifold.CovLaplace(scalar)(point) == pytest.approx(2 * phase)
    assert manifold.MixedCovHessianAdjoint(hessian_test)(point) == pytest.approx(2 * phase)
    for slot, (p, q) in (("left", (1, 0)), ("right", (0, 1))):
        field = dg.DoubleForm(one_form, p=p, q=q, dim=2)
        assert manifold.delta_cov(field, slot=slot)(point) == pytest.approx(-phase)


@pytest.mark.parametrize("rank", range(5))
def test_hermitian_tensor_pairing_at_each_rank(rank, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(ng.Id(3))
    point = mesh(0.3, 0.4, 0.2)

    def field(value):
        if rank == 0:
            return dg.ScalarField(value, dim=3)
        return dg.TensorField(_basis_tensor(rank, 3, (0,) * rank, value), "1" * rank)

    left, right = field(1 + 2j), field(3 + 4j)
    expected = (1 + 2j) * (3 - 4j)
    assert manifold.InnerProduct(left, right)(point) == pytest.approx(expected)
    assert manifold.InnerProduct(right, left)(point) == pytest.approx(expected.conjugate())

    # The symbolic graph must still conjugate a right operand replaced by
    # complex data after the pairing was built with a real right operand.
    real_right = field(1)
    pairing = manifold.InnerProduct(left, real_right)
    assert pairing.Replace({real_right: right})(point) == pytest.approx(expected)


@pytest.mark.parametrize("double_form", [False, True], ids=["ordinary", "double"])
@pytest.mark.parametrize("mode", ["python", pytest.param("native", marks=pytest.mark.native_jit)])
def test_complex_form_pairing_normalization_and_representation(
    double_form, mode, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    metric = np.array([[2.0, 0.5], [0.5, 3.0]])
    manifold = dg.RiemannianManifold(ng.CF(tuple(metric.flat), dims=(2, 2)))
    point = mesh(0.3, 0.4)
    area = np.array([[0, 1], [-1, 0]])
    phase_left, phase_right = 1 + 2j, 3 + 4j
    if double_form:
        seed = dg.DoubleForm(ng.Id(2), p=1, q=1, dim=2)
        unit = 0.5 * dg.Wedge(seed, seed)
        components = np.multiply.outer(area, area)
        degree_factor = 4
        metric_factor = np.linalg.det(metric) ** -2
    else:
        unit = dg.KForm.from_independent((1,), k=2, dim=2)
        components = area
        degree_factor = 2
        metric_factor = np.linalg.det(metric) ** -1

    def dense(phase):
        cf = ng.CF(tuple((phase * components).flat), dims=components.shape)
        if double_form:
            return dg.DoubleForm(cf, p=2, q=2, dim=2)
        return dg.TwoForm(cf, dim=2)

    expected = phase_left * phase_right.conjugate() * metric_factor
    compact_left, compact_right = phase_left * unit, phase_right * unit
    compact_pairing = manifold.InnerProduct(compact_left, compact_right, forms=True)
    if mode == "native":
        compiled = compact_pairing.Compile(realcompile=True, wait=True, maxderiv=0)
        assert compiled(point) == pytest.approx(expected)
        _assert_constant_on_triangle_rule(compiled, expected, mesh)
    else:
        for left, right in (
            (compact_left, compact_right),
            (dense(phase_left), dense(phase_right)),
            (dense(phase_left), compact_right),
            (compact_left, dense(phase_right)),
        ):
            normalized = manifold.InnerProduct(left, right, forms=True)
            full = manifold.InnerProduct(left, right)
            assert normalized(point) == pytest.approx(expected)
            assert full(point) == pytest.approx(degree_factor * expected)
            assert normalized.Diff(right, dense(2j))(point) == pytest.approx(
                phase_left * (-2j) * metric_factor
            )

    assert compact_pairing.Replace({compact_right: dense(2j)})(point) == pytest.approx(
        phase_left * (-2j) * metric_factor
    )


def test_complex_hodge_identity_and_slot_contraction(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.Id(2))
    point = mesh(0.3, 0.4)
    unit = dg.OneForm(ng.CF((1, 0)))
    alpha, beta = (1 + 2j) * unit, (3 + 4j) * unit
    assert manifold.star(beta)(point) == pytest.approx((0, 3 + 4j))
    wedge = dg.Wedge(alpha, manifold.star((3 - 4j) * unit))
    assert wedge[0, 1](point) == pytest.approx(manifold.InnerProduct(alpha, beta, forms=True)(point))

    tensor = dg.DoubleForm(_basis_tensor(2, 2, (0, 0), 2j), p=1, q=1, dim=2)
    assert manifold.SlotInnerProduct(tensor)(point) == pytest.approx(2j)


def test_complex_formal_adjoints(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    manifold = dg.RiemannianManifold(ng.Id(3))
    x = ng.x
    dx = dg.OneForm(ng.CF((1, 0, 0)))
    dy = dg.OneForm(ng.CF((0, 1, 0)))
    dyz = dg.KForm.from_independent((0, 0, 1), k=2, dim=3)
    dxy = dg.KForm.from_independent((1, 0, 0), k=2, dim=3)

    def test_identity(derivative, adjoint, phi, psi, expected):
        left = manifold.InnerProduct(derivative(phi), psi, forms=True)
        right = manifold.InnerProduct(phi, adjoint(psi), forms=True)
        assert ng.Integrate(left, mesh, order=8) == pytest.approx(expected)
        assert ng.Integrate(right, mesh, order=8) == pytest.approx(expected)

    phi = dg.ScalarField(1j * x * (1 - x), dim=3)
    psi = 1j * (1 - 2 * x) * dx
    test_identity(dg.d, manifold.delta, phi, psi, 1 / 3)

    phi = dg.DoubleForm(1j * x * (1 - x) * dyz, p=0, q=2, dim=3)
    psi = dg.DoubleForm(1j * (1 - 2 * x) * dg.TensorProduct(dx, dyz), p=1, q=2, dim=3)
    test_identity(manifold.d_cov, manifold.delta_cov, phi, psi, 1 / 3)

    phi = dg.DoubleForm(1j * (x * (1 - x))**2 * dy, p=0, q=1, dim=3)
    psi = dg.DoubleForm(1j * x**2 * dg.TensorProduct(dx, dxy), p=1, q=2, dim=3)
    test_identity(manifold.MixedCovHessian, manifold.MixedCovHessianAdjoint, phi, psi, 1 / 15)


@pytest.mark.parametrize("forms", [False, True])
@pytest.mark.parametrize("simd", [False, True])
def test_complex_flux_form_assembly_conjugates_test_operand(forms, simd, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    space = ng.HDiv(mesh, order=1, complex=True)
    trial, test = space.TnT()
    manifold = dg.RiemannianManifold(ng.Id(3))
    trial_form, test_form = dg.TwoForm(trial), dg.TwoForm(test)
    pairing = manifold.InnerProduct(trial_form, 1j * test_form, forms=forms)
    actual = ng.BilinearForm(space)
    integrator = ng.SymbolicBFI(pairing, simd_evaluate=simd)
    actual += integrator
    reference = ng.BilinearForm(space)
    reference += ng.InnerProduct(trial, test) * ng.dx
    actual.Assemble()
    reference.Assemble()
    factor = 1 if forms else 2
    actual_data, actual_columns, actual_rows = actual.mat.CSR()
    ref_data, ref_columns, ref_rows = reference.mat.CSR()
    np.testing.assert_array_equal(actual_columns, ref_columns)
    np.testing.assert_array_equal(actual_rows, ref_rows)
    np.testing.assert_allclose(actual_data, -1j * factor * np.asarray(ref_data), atol=1e-12)
    assert integrator.simd_evaluate == simd


@pytest.mark.parametrize("vb", [ng.BND, ng.BBND])
def test_intrinsic_mixed_contractions(vb, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.CF((2, 0, 1, 0, 1, 0, 1, 0, 2), dims=(3, 3)))
    indicator = ng.IfPos(1e-12 - ng.z, 1, 0)
    if vb == ng.BND:
        measure = ng.ds
    else:
        indicator = ng.IfPos(1e-12 - ng.y**2 - ng.z**2, 1, 0)
        measure = ng.dx(element_vb=ng.BBND)
    weight = ng.Integrate(indicator * measure, mesh)
    assert weight > 0

    def average(cf):
        return ng.Integrate(cf * indicator * measure, mesh) / weight

    vector = dg.VectorField(ng.CF((0, 0, 1)))
    covector = dg.OneForm(ng.CF((1, 0, 0)))
    normal = dg.VectorField(ng.CF((-0.5, 0, 1)))
    assert average(manifold.InnerProduct(vector, covector, vb=vb)) == pytest.approx(0.5)
    assert average(manifold.InnerProduct(covector, vector, vb=vb)) == pytest.approx(0.5)
    assert average(manifold.InnerProduct(normal, covector, vb=vb)) == pytest.approx(0)

    for mask, entry in (("01", (2, 0)), ("10", (0, 2))):
        mixed = dg.TensorField(_basis_tensor(2, 3, entry), mask)
        for axes in ((0, 1), (1, 0)):
            assert average(manifold.Trace(mixed, vb=vb, index1=axes[0], index2=axes[1])) == pytest.approx(0.5)

    # The two uncontracted axes retain their order, variance and ambient data.
    field = dg.TensorField(_basis_tensor(4, 3, (0, 1, 2, 2), 3), "1010")
    result = manifold.Trace(field, vb=vb, index1=3, index2=0)
    assert result.covariant_indices == "01"
    assert tuple(result.dims) == (3, 3)
    assert average(result[1, 2]) == pytest.approx(1.5)
    assert average(result[2, 1]) == pytest.approx(0)

    for rank in (2, 3):
        left = dg.TensorField(_basis_tensor(rank, 3, (0, 2) + (0,) * (rank - 2)), "10" + "1" * (rank - 2))
        right = dg.TensorField(_basis_tensor(rank, 3, (0,) * rank), "1" * rank)
        expected = 0.5**rank
        assert average(manifold.InnerProduct(left, right, vb=vb)) == pytest.approx(expected)
        assert average(manifold.InnerProduct(right, left, vb=vb)) == pytest.approx(expected)


def test_complex_intrinsic_mixed_facet_pairing(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.7)
    metric = ng.CF((2, 0, 1, 0, 1, 0, 1, 0, 2), dims=(3, 3))
    manifold = dg.RiemannianManifold(metric)
    bottom = mesh.Boundaries("bottom")
    area = ng.Integrate(ng.CF(1), mesh, definedon=bottom)
    assert area > 0
    # At z=0 the metric projection sends e_z to e_x / 2.
    vector = (1 + 2j) * dg.VectorField(ng.CF((0, 0, 1)))
    real_covector = dg.OneForm(ng.CF((1, 0, 0)))
    covector = (3 + 4j) * real_covector

    def average(coefficient):
        return ng.Integrate(coefficient, mesh, definedon=bottom) / area

    expected = (1 + 2j) * (3 - 4j) / 2
    pairing = manifold.InnerProduct(vector, covector, vb=ng.BND)
    assert average(pairing) == pytest.approx(expected)
    assert average(manifold.InnerProduct(covector, vector, vb=ng.BND)) == pytest.approx(expected.conjugate())
    assert average(manifold.InnerProduct(vector, covector, vb=ng.VOL)) == pytest.approx(0)

    real_graph = manifold.InnerProduct(vector, real_covector, vb=ng.BND)
    imaginary_direction = 1j * real_covector
    assert average(real_graph.Diff(real_covector, real_covector)) == pytest.approx((1 + 2j) / 2)
    assert average(real_graph.Diff(real_covector, imaginary_direction)) == pytest.approx((2 - 1j) / 2)
    assert average(real_graph.Diff(vector, 1j * vector)) == pytest.approx((-2 + 1j) / 2)
    assert average(real_graph.Replace({real_covector: covector}).Compile()) == pytest.approx(expected)


@pytest.mark.parametrize(
    "vb, complex_side",
    [(ng.BND, None), (ng.BND, "right"), (ng.BBND, "left")],
)
def test_max_rank_structural_zero_pairing_type(vb, complex_side, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.Id(2))
    zero = ng.ZeroCF((2,) * 52)
    left = dg.TensorField(zero, "1" * 52)
    right = dg.TensorField(zero, "0" * 52)
    if complex_side == "left":
        left = 1j * left
    if complex_side == "right":
        right = 1j * right

    pair = manifold.InnerProduct(left, right, vb=vb)
    assert tuple(pair.dims) == ()
    assert pair.is_complex == (complex_side is not None)
    region = mesh.Boundaries(".*") if vb == ng.BND else mesh.BBoundaries(".*")
    assert ng.Integrate(pair, mesh, definedon=region) == 0


@pytest.mark.parametrize("rank", [27, 52])
def test_mixed_boundary_structural_zeros_fit_tensor_label_budget(rank, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.Id(2))
    zero = ng.ZeroCF((2,) * rank)
    left = 1j * dg.TensorField(zero, "1" * rank)
    right = dg.TensorField(zero, "0" * rank)
    pair = manifold.InnerProduct(left, right, vb=ng.BND)
    assert pair.is_complex
    assert ng.Integrate(pair, mesh, ng.BND) == 0

    mask = "10" + "0" * (rank - 2)
    trace = manifold.Trace(1j * dg.TensorField(zero, mask), vb=ng.BND)
    assert trace.is_complex
    assert trace.covariant_indices == mask[2:]
    assert tuple(trace.dims) == (2,) * (rank - 2)


@pytest.mark.parametrize("mask", ["0", "1", "01", "11"])
def test_point_pairing_zero_with_complex_left_operand(mask, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.Id(2))
    rank = len(mask)
    left = dg.TensorField(_basis_tensor(rank, 2, (0,) * rank, 1j), mask)
    right = dg.TensorField(_basis_tensor(rank, 2, (0,) * rank), mask)
    pair = manifold.InnerProduct(left, right, vb=ng.BBND)
    assert pair.is_complex
    assert ng.Integrate(pair, mesh, definedon=mesh.BBoundaries(".*")) == 0


@pytest.mark.parametrize("slot, derivative_grade, lower_grade", [("left", (1, 0), (-1, 0)), ("right", (0, 1), (0, -1))])
@pytest.mark.parametrize("vb", [ng.VOL, ng.BND, ng.BBND])
def test_scalar_block_derivative_coercion(slot, derivative_grade, lower_grade, vb):
    manifold = dg.RiemannianManifold(ng.Id(2))

    def grade(field):
        return field.degree_left, field.degree_right

    for dim in (0, 2):
        for scalar in (
            ng.x, 2, 2j,
            dg.ScalarField(ng.x, dim=dim),
            dg.DoubleForm(ng.x, p=0, q=0, dim=dim),
        ):
            derivative = manifold.d_cov(scalar, slot=slot, vb=vb)
            assert grade(derivative) == derivative_grade
            assert derivative.dim_space == 2

            underflow = manifold.delta_cov(scalar, slot=slot, vb=vb)
            assert isinstance(underflow, dg.FormalZeroDoubleForm)
            assert grade(underflow) == lower_grade
            assert underflow.dim_space == 2
            composition = manifold.d_cov(underflow, slot=slot, vb=vb)
            assert isinstance(composition, dg.FormalZeroDoubleForm)
            assert grade(composition) == (0, 0)

    for operation in (manifold.d_cov, manifold.delta_cov):
        for scalar in (
            dg.ScalarField(ng.x, dim=3),
            dg.DoubleForm(ng.x, p=0, q=0, dim=3),
        ):
            with pytest.raises(ValueError, match="dimension does not match"):
                operation(scalar, slot=slot, vb=vb)


@pytest.mark.parametrize("slot", ["left", "right"])
def test_scalar_block_derivative_distinguishes_formal_and_concrete_edges(slot):
    manifold = dg.RiemannianManifold(ng.Id(3))
    assert isinstance(manifold.delta_cov(ng.x, slot=slot, vb=ng.BBND), dg.FormalZeroDoubleForm)
    with pytest.raises(Exception, match="BBND vertices in 2D"):
        manifold.d_cov(ng.x, slot=slot, vb=ng.BBND)


@pytest.mark.parametrize("phase", [1, 1j], ids=["real", "complex"])
@pytest.mark.parametrize("slot", ["left", "right"])
def test_point_derivative_zero_preserves_scalar_type(phase, slot, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(ng.Id(2))
    vertices = mesh.BBoundaries(".*")
    scalar = dg.ScalarField(phase * ng.x, dim=2)
    one_form = dg.OneForm(phase * ng.CF((ng.x, ng.y)))
    field = dg.DoubleForm(
        phase * ng.x * _basis_tensor(2, 2, (0, 1)), p=1, q=1, dim=2
    )
    left = slot == "left"
    exterior = manifold.d_cov(field, slot=slot, vb=ng.BBND)
    codifferential = manifold.delta_cov(field, slot=slot, vb=ng.BBND)
    derivative = manifold.CovDerivative(scalar, vb=ng.BBND)
    divergence = manifold.CovDiv(one_form, vb=ng.BBND)

    assert derivative.covariant_indices == "1"
    assert divergence.covariant_indices == ""
    assert (exterior.degree_left, exterior.degree_right) == (1 + left, 2 - left)
    assert (codifferential.degree_left, codifferential.degree_right) == (1 - left, left)
    assert exterior.dim_space == codifferential.dim_space == divergence.dim_space == 2
    for zero, shape in ((derivative, (2,)), (divergence, ()), (exterior, (2, 2, 2)), (codifferential, (2,))):
        assert tuple(zero.dims) == shape
        assert zero.is_complex == isinstance(phase, complex)
        component = zero[0] if shape else zero
        if len(shape) == 3:
            component = zero[0, 0, 0]
        assert ng.Integrate(component, mesh, definedon=vertices) == pytest.approx(0)
