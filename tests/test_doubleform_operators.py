"""Independent component and adjoint checks for public double-form operators."""

import itertools
import math

import numpy as np
import pytest

import ngsdiffgeo as dg
from ngsolve import (
    BilinearForm,
    CF,
    GridFunction,
    H1,
    Id,
    Integrate,
    LinearForm,
    NumberSpace,
    SymbolicBFI,
    SymbolicLFI,
    ZeroCF,
    dx,
    ngsglobals,
    x,
    y,
    z,
)

from tests._doubleform_reference import (
    alternating_basis,
    coefficient_from_array,
    doubleform_trace_components,
    metric_components,
)
from tests._helpers import assert_l2_close


def _basis(dim, p, q):
    return [
        (
            left,
            right,
            np.multiply.outer(
                alternating_basis(dim, left), alternating_basis(dim, right)
            ),
        )
        for left in itertools.combinations(range(dim), p)
        for right in itertools.combinations(range(dim), q)
    ]


def _sample(dim, p, q, offset=1):
    values = sum(
        (offset + i) * component
        for i, (_, _, component) in enumerate(_basis(dim, p, q))
    )
    return dg.DoubleForm(coefficient_from_array(values), p=p, q=q, dim=dim), values


def _assert_grade(form, p, q, dim):
    assert (form.degree_left, form.degree_right, form.dim_space) == (p, q, dim)


def _point(mesh, dim):
    return mesh(*([0.21] * dim))


@pytest.fixture(params=[2, 3])
def geometry(request, make_unit_square_mesh, make_unit_cube_mesh):
    dim = request.param
    mesh = (
        make_unit_square_mesh(maxh=0.7) if dim == 2 else make_unit_cube_mesh(maxh=0.9)
    )
    metric = metric_components(dim)
    return dim, mesh, metric, dg.RiemannianManifold(coefficient_from_array(metric))


def _f_components(sigma, values, inverse_metric):
    action = sigma @ inverse_metric
    result = np.zeros_like(values)
    for indices in np.ndindex(values.shape):
        result[indices] = sum(
            action[indices[slot], j]
            * values[indices[:slot] + (j,) + indices[slot + 1 :]]
            for slot in range(values.ndim)
            for j in range(len(sigma))
        )
    return result


def test_f_action_all_grades_against_component_definition(geometry):
    dim, mesh, metric, manifold = geometry
    sigma = np.arange(1, dim * dim + 1).reshape(dim, dim) / 3
    for p in range(dim + 1):
        for q in range(dim + 1):
            phi, values = _sample(dim, p, q)
            result = manifold.FAction(coefficient_from_array(sigma), phi)
            _assert_grade(result, p, q, dim)
            expected = _f_components(sigma, values, np.linalg.inv(metric))
            np.testing.assert_allclose(
                np.asarray(result(_point(mesh, dim))).reshape(-1),
                expected.reshape(-1),
                atol=2e-12,
            )


def test_f_action_derivation_and_adjoint(geometry):
    dim, mesh, _, manifold = geometry
    sigma = dg.DoubleForm(
        coefficient_from_array(np.arange(1, dim * dim + 1).reshape(dim, dim)),
        p=1,
        q=1,
        dim=dim,
    )
    alpha, _ = _sample(dim, 1, 0, offset=2)
    beta, _ = _sample(dim, 0, 1, offset=4)
    left = manifold.FAction(sigma, dg.Wedge(alpha, beta))
    right = dg.Wedge(manifold.FAction(sigma, alpha), beta) + dg.Wedge(
        alpha, manifold.FAction(sigma, beta)
    )
    assert_l2_close(left, right, mesh, tol=1e-11)
    for p, q in [(1, 2), (2, 1), (1, 1)]:
        phi, _ = _sample(dim, p, q)
        psi, _ = _sample(dim, p, q, offset=3)
        left = manifold.InnerProduct(manifold.FAction(sigma, phi), psi, forms=True)
        right = manifold.InnerProduct(
            phi, manifold.FAction(sigma.trans, psi), forms=True
        )
        assert_l2_close(left, right, mesh, tol=1e-11)


@pytest.mark.parametrize("target", ["sigma", "phi"])
def test_f_action_preserves_zero_valued_symbolic_operands(
    target, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    direction = dg.DoubleForm(CF((1, 2, 3, 4), dims=(2, 2)), p=1, q=1, dim=2)
    zero = dg.DoubleForm(0 * Id(2), p=1, q=1, dim=2)
    sigma, phi = (zero, direction) if target == "sigma" else (direction, zero)
    value = manifold.FAction(sigma, phi)
    expected = manifold.FAction(direction, direction)
    assert_l2_close(value.Diff(zero, direction), expected, mesh, tol=1e-12)
    assert_l2_close(value.Replace({zero: direction}), expected, mesh, tol=1e-12)


@pytest.mark.parametrize(
    "name",
    [
        "FAction",
        "DividedTrace",
        "TraceFreeProjector",
        "BianchiAdjoint",
        "MixedCovHessian",
        "MixedCovHessianAdjoint",
    ],
)
def test_doubleform_operator_preserves_covariant_tensor_operand(
    name, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    tensor = dg.TensorField(ZeroCF((2, 2)), "11")
    direction = (x**2 + 2 * y**2) * CF((1, 2, 3, 4), dims=(2, 2))
    operation = getattr(manifold, name)
    if name == "FAction":
        operation = lambda phi: manifold.FAction(Id(2), phi)
    result = operation(tensor)
    expected = operation(dg.DoubleForm(direction, p=1, q=1, dim=2))
    assert_l2_close(result.Diff(tensor, direction), expected, mesh, tol=2e-6)
    assert_l2_close(result.Replace({tensor: direction}), expected, mesh, tol=2e-6)


def test_divided_metric_powers_are_metric_minors(geometry):
    dim, mesh, metric, manifold = geometry
    for k in range(dim + 1):
        result = manifold.DividedMetricPower(k)
        expected = np.zeros((dim,) * (2 * k))
        for indices in np.ndindex(expected.shape):
            expected[indices] = np.linalg.det(metric[np.ix_(indices[:k], indices[k:])])
        _assert_grade(result, k, k, dim)
        np.testing.assert_allclose(
            np.asarray(result(_point(mesh, dim))).reshape(-1),
            expected.reshape(-1),
            atol=1e-12,
        )
    overflow = manifold.DividedMetricPower(dim + 1)
    assert dg.is_formal_zero(overflow)
    _assert_grade(overflow, dim + 1, dim + 1, dim)


def test_divided_trace_against_repeated_component_contraction(geometry):
    dim, mesh, metric, manifold = geometry
    inverse = np.linalg.inv(metric)
    for p, q in [(0, 0), (1, 2), (2, 1), (dim, dim)]:
        phi, values = _sample(dim, p, q)
        expected = values
        for k in range(min(p, q) + 1):
            if k:
                expected = doubleform_trace_components(
                    expected, inverse, p - k + 1, q - k + 1
                )
            result = manifold.DividedTrace(phi, k)
            _assert_grade(result, p - k, q - k, dim)
            np.testing.assert_allclose(
                np.asarray(result(_point(mesh, dim))).reshape(-1),
                expected.reshape(-1) / math.factorial(k),
                atol=1e-12,
            )
        overflow = manifold.DividedTrace(phi, min(p, q) + 1)
        assert dg.is_formal_zero(overflow)
        _assert_grade(overflow, p - min(p, q) - 1, q - min(p, q) - 1, dim)


def _kernel_projection(dim, p, q, metric):
    """Weighted orthogonal projection from a dense trace matrix, without wedges."""
    basis = _basis(dim, p, q)
    if p == 0 or q == 0:
        return np.eye(len(basis))
    inverse = np.linalg.inv(metric)
    outputs = _basis(dim, p - 1, q - 1)
    contraction = np.array(
        [
            [
                doubleform_trace_components(values, inverse, p, q)[left + right]
                for _, _, values in basis
            ]
            for left, right, _ in outputs
        ]
    )
    gram = np.array(
        [
            [
                np.linalg.det(inverse[np.ix_(left, other_left)])
                * np.linalg.det(inverse[np.ix_(right, other_right)])
                for other_left, other_right, _ in basis
            ]
            for left, right, _ in basis
        ]
    )
    adjoint = np.linalg.solve(gram, contraction.T)
    return (
        np.eye(len(basis))
        - adjoint @ np.linalg.pinv(contraction @ adjoint) @ contraction
    )


def test_trace_free_projector_against_independent_kernel_projection(geometry):
    dim, mesh, metric, manifold = geometry
    for p in range(dim + 1):
        for q in range(dim + 1):
            phi, _ = _sample(dim, p, q)
            basis = _basis(dim, p, q)
            coefficients = _kernel_projection(dim, p, q, metric) @ np.arange(
                1, len(basis) + 1
            )
            expected = sum(c * values for c, (_, _, values) in zip(coefficients, basis))
            projected = manifold.TraceFreeProjector(phi)
            _assert_grade(projected, p, q, dim)
            np.testing.assert_allclose(
                np.asarray(projected(_point(mesh, dim))).reshape(-1),
                expected.reshape(-1),
                atol=2e-11,
            )
            assert_l2_close(
                manifold.TraceFreeProjector(projected), projected, mesh, tol=1e-11
            )
            if p and q:
                assert_l2_close(
                    manifold.Trace(projected),
                    CF(0)
                    if p + q == 2
                    else coefficient_from_array(np.zeros((dim,) * (p + q - 2))),
                    mesh,
                    tol=1e-11,
                )
            psi, _ = _sample(dim, p, q, offset=3)
            assert_l2_close(
                manifold.InnerProduct(projected, psi, forms=True),
                manifold.InnerProduct(
                    phi, manifold.TraceFreeProjector(psi), forms=True
                ),
                mesh,
                tol=1e-11,
            )


def test_bianchi_adjoint_in_normalized_metric_inner_product(geometry):
    dim, mesh, _, manifold = geometry
    for p in range(dim):
        for q in range(1, dim + 1):
            phi, _ = _sample(dim, p, q)
            psi, _ = _sample(dim, p + 1, q - 1, offset=3)
            adjoint = manifold.BianchiAdjoint(psi)
            _assert_grade(adjoint, p, q, dim)
            assert_l2_close(
                manifold.InnerProduct(manifold.s(phi), psi, forms=True),
                manifold.InnerProduct(phi, adjoint, forms=True),
                mesh,
                tol=1e-11,
            )
    for p, q in [(0, 0), (0, 1), (1, dim)]:
        phi, _ = _sample(dim, p, q)
        result = manifold.BianchiAdjoint(phi)
        assert dg.is_formal_zero(result)
        _assert_grade(result, p - 1, q + 1, dim)


def _mixed_hessian_components(values, hessian, p, q):
    dim = len(hessian)
    result = np.zeros((dim,) * (p + q + 2))
    for indices in np.ndindex(result.shape):
        left, right = indices[: p + 1], indices[p + 1 :]
        result[indices] = sum(
            (-1) ** (i + j)
            * hessian[left[i], right[j]]
            * values[left[:i] + left[i + 1 :] + right[:j] + right[j + 1 :]]
            for i in range(p + 1)
            for j in range(q + 1)
        )
    return result


def _mixed_adjoint_components(values, hessian, inverse_metric, p, q):
    dim = len(hessian)
    raised_hessian = inverse_metric @ hessian @ inverse_metric
    result = np.zeros((dim,) * (p + q - 2))
    for indices in np.ndindex(result.shape):
        left, right = indices[: p - 1], indices[p - 1 :]
        result[indices] = sum(
            raised_hessian[a, b] * values[(a,) + left + (b,) + right]
            for a in range(dim)
            for b in range(dim)
        )
    return result


def test_mixed_hessians_against_flat_component_derivatives(geometry):
    dim, mesh, metric, manifold = geometry
    polynomial = x * x + x * y + 2 * y * y
    if dim == 3:
        polynomial += x * z + 3 * z * z
    hessian = np.array([[2, 1, 1], [1, 4, 0], [1, 0, 6]])[:dim, :dim]
    for p, q in [(0, 0), (1, 0), (0, 1), (1, 1), (1, 2), (2, 1)]:
        phi, values = _sample(dim, p, q)
        # Two numerical derivatives use h=1e-4. Normalize the input so the
        # absolute tolerance bounds O(machine_epsilon/h**2) across ranks.
        scale = float(np.linalg.norm(values))
        phi, values = phi / scale, values / scale
        result = manifold.MixedCovHessian(polynomial * phi)
        _assert_grade(result, p + 1, q + 1, dim)
        if p < dim and q < dim:
            expected = _mixed_hessian_components(values, hessian, p, q)
            assert_l2_close(result, coefficient_from_array(expected), mesh, tol=2e-6)
        else:
            assert dg.is_formal_zero(result) or result.is_zero
        adjoint = manifold.MixedCovHessianAdjoint(polynomial * phi)
        _assert_grade(adjoint, p - 1, q - 1, dim)
        if p and q:
            expected = _mixed_adjoint_components(
                values, hessian, np.linalg.inv(metric), p, q
            )
            assert_l2_close(adjoint, coefficient_from_array(expected), mesh, tol=1e-7)
        else:
            assert dg.is_formal_zero(adjoint)


def test_mixed_hessians_against_analytic_conformal_metric(geometry):
    dim, mesh, _, _ = geometry
    manifold = dg.RiemannianManifold((1 + x) ** 2 * Id(dim))
    coordinates = (x, y, z)[:dim]
    polynomial = sum(coordinate**2 for coordinate in coordinates)
    scalar = dg.ScalarField(polynomial, dim=dim)
    expected = CF(
        tuple(
            2 * int(i == j)
            - (
                2 * coordinates[i] * int(j == 0)
                + 2 * coordinates[j] * int(i == 0)
                - 2 * x * int(i == j)
            )
            / (1 + x)
            for i in range(dim)
            for j in range(dim)
        ),
        dims=(dim, dim),
    )
    assert_l2_close(manifold.MixedCovHessian(scalar), expected, mesh, tol=5e-7)
    # H*(f g) = div(grad f), whose conformal-coordinate formula is explicit.
    tensor = dg.DoubleForm(polynomial * manifold.G, p=1, q=1, dim=dim)
    laplacian = (2 * dim + (dim - 2) * 2 * x / (1 + x)) / (1 + x) ** 2
    assert_l2_close(manifold.MixedCovHessianAdjoint(tensor), laplacian, mesh, tol=5e-7)


def test_mixed_hessian_formal_adjoint_with_vanishing_boundary_data(
    make_unit_square_mesh,
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    phi = dg.ScalarField(x**3 * (1 - x) ** 3 * y**3 * (1 - y) ** 3, dim=2)
    psi = dg.DoubleForm(
        CF((x**2, x * y, 2 * x * y, y**2), dims=(2, 2)), p=1, q=1, dim=2
    )
    left = manifold.InnerProduct(manifold.MixedCovHessian(phi), psi, forms=True)
    right = manifold.InnerProduct(
        dg.DoubleForm(phi, p=0, q=0, dim=2),
        manifold.MixedCovHessianAdjoint(psi),
        forms=True,
    )
    assert abs(Integrate((left - right) * dx(bonus_intorder=14), mesh)) < 1e-8


def test_mixed_hessian_green_identity_with_boundary_term(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    phi = dg.ScalarField(x**2 * y, dim=2)
    psi = dg.DoubleForm(CF((0, x * y, 0, 0), dims=(2, 2)), p=1, q=1, dim=2)
    left = manifold.InnerProduct(manifold.MixedCovHessian(phi), psi, forms=True)
    right = manifold.InnerProduct(
        dg.DoubleForm(phi, p=0, q=0, dim=2),
        manifold.MixedCovHessianAdjoint(psi),
        forms=True,
    )

    # Only A_xy contributes. Integrating first in x, then in y gives
    # [u_y A_xy] on the right edge minus [u (A_xy)_x] on the top edge.
    boundary = 1 / 2 - 1 / 3
    lhs = Integrate(left * dx(bonus_intorder=4), mesh)
    rhs = Integrate(right * dx(bonus_intorder=4), mesh)
    assert lhs == pytest.approx(1 / 3, abs=1e-7)
    assert rhs == pytest.approx(1 / 6, abs=1e-7)
    assert lhs - rhs == pytest.approx(boundary, abs=1e-7)


@pytest.mark.parametrize(
    "adjoint, degree",
    [(False, 0), (False, 1), (True, 1), (True, 2)],
    ids=["hessian-00", "hessian-11", "adjoint-11", "adjoint-22"],
)
@pytest.mark.parametrize(
    "simd_evaluate", [False, True], ids=["scalar", "simd-requested"]
)
@pytest.mark.parametrize(
    "symbolic_diff", [False, True], ids=["direct", "symbolic-diff"]
)
def test_mixed_covariant_hessian_assembles(
    make_unit_square_mesh, monkeypatch, adjoint, degree, simd_evaluate, symbolic_diff
):
    monkeypatch.setattr(ngsglobals, "symbolic_integrator_uses_diff", symbolic_diff)
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    trial_space = H1(mesh, order=2)
    test_space = NumberSpace(mesh)
    u = trial_space.TrialFunction()
    v = test_space.TestFunction()
    solution = GridFunction(trial_space)
    solution.Set(x**2)

    if degree == 0:
        phi = dg.ScalarField(u)
    elif degree == 1:
        entries = (1, 0, 0, 0) if adjoint else (0, 0, 0, 1)
        phi = dg.TensorField(u * CF(entries, dims=(2, 2)), "11")
    else:
        area = alternating_basis(2, (0, 1))
        phi = dg.DoubleForm(
            u * coefficient_from_array(np.multiply.outer(area, area)), p=2, q=2, dim=2
        )

    if adjoint:
        result = manifold.MixedCovHessianAdjoint(phi)
        value = result if degree == 1 else result[1, 1]
    else:
        result = manifold.MixedCovHessian(phi)
        value = result[0, 0] if degree == 0 else result[0, 1, 0, 1]

    form = BilinearForm(trialspace=trial_space, testspace=test_space)
    integrator = SymbolicBFI(value * v, simd_evaluate=simd_evaluate)
    form += integrator
    form.Assemble()
    assert (form.mat * solution.vec).Evaluate()[0] == pytest.approx(2)

    # Compare the selected backend with the native H1 Hessian on this build.
    hessian = u.Operator("hesse")[0, 0]
    reference_integrator = SymbolicBFI(hessian * v, simd_evaluate=simd_evaluate)
    reference_form = BilinearForm(trialspace=trial_space, testspace=test_space)
    reference_form += reference_integrator
    reference_form.Assemble()
    assert integrator.simd_evaluate is reference_integrator.simd_evaluate


@pytest.mark.parametrize("adjoint", [False, True], ids=["hessian", "adjoint"])
def test_mixed_covariant_hessian_assembles_coefficient_in_simd(
    adjoint, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.7)
    manifold = dg.RiemannianManifold(Id(2))
    if adjoint:
        tensor = dg.TensorField(x**2 * CF((1, 0, 0, 0), dims=(2, 2)), "11")
        value = manifold.MixedCovHessianAdjoint(tensor)
    else:
        value = manifold.MixedCovHessian(dg.ScalarField(x**2))[0, 0]

    space = NumberSpace(mesh)
    test = space.TestFunction()
    form = LinearForm(space)
    integrator = SymbolicLFI(value * test, simd_evaluate=True)
    form += integrator
    form.Assemble()

    assert integrator.simd_evaluate
    assert form.vec[0] == pytest.approx(2, abs=2e-7)


@pytest.mark.parametrize(
    "name",
    [
        "FAction",
        "MixedCovHessian",
        "MixedCovHessianAdjoint",
        "DividedTrace",
        "TraceFreeProjector",
        "BianchiAdjoint",
    ],
)
def test_doubleform_operators_validate_dimensions_and_grades(name):
    manifold = dg.RiemannianManifold(Id(3))
    operation = getattr(manifold, name)
    if name == "FAction":
        operation = lambda phi: manifold.FAction(Id(3), phi)
    with pytest.raises(ValueError, match="dimension"):
        operation(dg.ScalarField(1, dim=2))
    with pytest.raises(TypeError, match="expected"):
        operation(dg.OneForm(CF((1, 2, 3))))
    formal = operation(dg.FormalZeroDoubleForm(2, 1, 3))
    expected = {
        "FAction": (2, 1),
        "MixedCovHessian": (3, 2),
        "MixedCovHessianAdjoint": (1, 0),
        "DividedTrace": (1, 0),
        "TraceFreeProjector": (2, 1),
        "BianchiAdjoint": (1, 2),
    }
    assert dg.is_formal_zero(formal)
    _assert_grade(formal, *expected[name], 3)


@pytest.mark.parametrize("power", [-1, 0.5])
def test_divided_powers_reject_invalid_exponents(power):
    manifold = dg.RiemannianManifold(Id(2))
    error = ValueError if power == -1 else TypeError
    with pytest.raises(error):
        manifold.DividedMetricPower(power)
    with pytest.raises(error):
        manifold.DividedTrace(dg.ScalarField(1, dim=2), power)


def test_f_action_rejects_invalid_sigma():
    manifold = dg.RiemannianManifold(Id(2))
    phi = dg.DoubleForm(Id(2), p=1, q=1, dim=2)
    for sigma in (
        dg.TensorField(Id(2), covariant_indices="10"),
        dg.DoubleForm(Id(2), p=2, q=0, dim=2),
        CF((1, 2)),
    ):
        with pytest.raises((TypeError, ValueError), match="sigma"):
            manifold.FAction(sigma, phi)


@pytest.mark.parametrize("left", ["none", "F", "E", "n", "m"])
@pytest.mark.parametrize("right", ["none", "F", "E", "n", "m"])
def test_scalar_doubleform_projects_without_an_edge_tangent(
    left, right, make_unit_square_mesh
):
    manifold = dg.RiemannianManifold(Id(2))
    scalar = manifold.DividedMetricPower(0)
    result = manifold.ProjectDoubleForm(scalar, left=left, right=right)
    p = -int(left in ("n", "m"))
    q = -int(right in ("n", "m"))
    _assert_grade(result, p, q, 2)
    if p < 0 or q < 0:
        assert dg.is_formal_zero(result)
    else:
        mesh = make_unit_square_mesh(maxh=0.7)
        assert_l2_close(result, CF(1), mesh, tol=1e-13)


def test_scalar_doubleform_projection_still_validates_inputs():
    manifold = dg.RiemannianManifold(Id(2))
    scalar = manifold.DividedMetricPower(0)
    with pytest.raises(ValueError, match="mode"):
        manifold.ProjectDoubleForm(scalar, left="unknown")
    with pytest.raises(ValueError, match="dimension"):
        manifold.ProjectDoubleForm(scalar, normal=CF((1, 0, 0)))
    with pytest.raises(ValueError, match="dimension"):
        manifold.ProjectDoubleForm(dg.DoubleForm(CF(1), p=0, q=0, dim=3))


def test_mixed_hessians_distinguish_derivative_order(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.5, 0.37)
    manifold = dg.RiemannianManifold((1 + (x - 0.5)**2)**2 * Id(2))
    alpha = dg.DoubleForm(CF((1, 0)), p=1, q=0, dim=2)
    beta = dg.DoubleForm(
        CF((0, 0, 0, 1, 0, -1, 0, 0), dims=(2, 2, 2)), p=2, q=1, dim=2
    )

    # At x=1/2 the connection vanishes, but d_x Gamma^x_yy = -2
    # and d_x Gamma^y_xy = 2. On these constant inputs the two orders
    # give (2 beta, 0) for d and (0, 2 alpha) for delta.
    assert manifold.MixedCovHessian(alpha)(point) == pytest.approx(beta(point), abs=1e-8)
    assert manifold.MixedCovHessianAdjoint(beta)(point) == pytest.approx(
        alpha(point), abs=1e-8
    )
