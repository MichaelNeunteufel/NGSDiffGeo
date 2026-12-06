"""Checks for the Lie derivative of a one-form in volume coordinates."""

import pytest

import ngsdiffgeo as dg
from netgen.libngpy._meshing import NgException
from ngsolve import BilinearForm, CF, Grad, Id, InnerProduct, Norm, SymbolicBFI, VectorH1, x, y, z
from ngsolve.meshes import Make1DMesh

from tests._helpers import assert_l2_close


def _polynomial_fields(dim):
    form = (1 + x*x + 2*x*y, 2 + y*y + 3*x*y)
    vector = (1 + 2*y + x*x, 2 + x*y + y)
    if dim == 3:
        form = (form[0] + y*z, form[1] + x*z, 3 + z*z + x*y)
        vector = (vector[0] + z, vector[1] + z*z, 1 + x*z + 2*y)
    return dg.OneForm(CF(form)), dg.VectorField(CF(vector))


@pytest.mark.parametrize("dim", [2, 3])
def test_lie_derivative_matches_exact_polynomial_and_cartan_formula(
    dim, make_unit_square_mesh, make_unit_cube_mesh
):
    make_mesh = make_unit_square_mesh if dim == 2 else make_unit_cube_mesh
    mesh = make_mesh(maxh=0.6)
    form, vector = _polynomial_fields(dim)
    coordinates = (x, y, z)[:dim]

    # Coordinate CF differentiation is exact for these polynomial fields.
    exact = CF(tuple(
        sum(
            vector[j] * form[i].Diff(coordinates[j])
            + form[j] * vector[j].Diff(coordinates[i])
            for j in range(dim)
        )
        for i in range(dim)
    ))
    manifold = dg.RiemannianManifold(Id(dim))
    cartan = dg.d(manifold.Contraction(form, vector)) + manifold.Contraction(
        dg.d(form), vector
    )

    result = dg.LieDerivative(form, vector)
    assert isinstance(result, dg.OneForm)
    assert result.dim_space == dim
    assert_l2_close(result, exact, mesh, tol=1e-9)
    assert_l2_close(result.Compile(), cartan, mesh, tol=1e-9)


def test_lie_derivative_in_one_dimension():
    mesh = Make1DMesh(4)
    form = dg.OneForm(CF((1 + x*x,), dims=(1,)))
    vector = dg.VectorField(CF((2 + x,), dims=(1,)))
    expected = CF((1 + 4*x + 3*x*x,), dims=(1,))

    result = dg.LieDerivative(form, vector)
    assert isinstance(result, dg.OneForm)
    assert tuple(result.dims) == (1,)
    assert_l2_close(result, expected, mesh, tol=1e-9)


@pytest.mark.parametrize("operand", ["form", "vector"])
def test_lie_derivative_retains_semantic_operands(operand, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    form, vector = _polynomial_fields(2)
    target = form if operand == "form" else vector

    result = dg.LieDerivative(form, vector)
    assert_l2_close(result.Diff(target, target.coef), result, mesh, tol=1e-9)
    assert_l2_close(result.Replace({target: 2*target.coef}), 2*result, mesh, tol=1e-9)


def test_lie_derivative_with_vector_h1_proxy(make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    space = VectorH1(mesh, order=2)
    trial, test = space.TnT()
    vector = dg.VectorField(CF((1 + y, 2 + x*y)))

    result = dg.LieDerivative(dg.OneForm(trial), vector)
    derivative = Grad(trial)
    # The native proxy gradient lists the component axis first.
    expected = CF((
        (1 + y) * derivative[0, 0] + (2 + x*y) * derivative[0, 1] + y * trial[1],
        (1 + y) * derivative[1, 0] + (2 + x*y) * derivative[1, 1] + trial[0] + x * trial[1],
    ))
    difference = BilinearForm(space)
    difference += SymbolicBFI(InnerProduct(result - expected, test), simd_evaluate=False)
    difference.Assemble()

    assert Norm(difference.mat.AsVector()) < 2e-9


def test_lie_derivative_rejects_incompatible_dimensions_and_operand_types():
    form = dg.OneForm(CF((x, y)))
    vector = dg.VectorField(CF((x, y, z)))
    with pytest.raises(NgException, match="dimension"):
        dg.LieDerivative(form, vector)
    with pytest.raises(NgException, match="dimensions 1,2,3"):
        dg.LieDerivative(dg.OneForm(CF((1, 2, 3, 4))), dg.VectorField(CF((1, 2, 3, 4))))
    with pytest.raises((TypeError, NgException)):
        dg.LieDerivative(form, form)
    with pytest.raises((TypeError, NgException)):
        dg.LieDerivative(vector, vector)
