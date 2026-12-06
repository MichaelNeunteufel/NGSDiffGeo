"""Regression tests for the independent-component tuple syntax."""

from itertools import combinations, product
import pickle

import ngsolve as ng
import numpy as np
import ngsdiffgeo as dg
from netgen.libngpy._meshing import NgException
import pytest

from tests._helpers import assert_l2_close


@pytest.mark.parametrize(
    "constructor, degree, dim, explicit_dim",
    [
        (dg.OneForm, 1, 1, False),
        (dg.OneForm, 1, 3, False),
        (dg.TwoForm, 2, 2, False),
        (dg.TwoForm, 2, 3, True),
        (dg.TwoForm, 2, 4, False),
        (dg.ThreeForm, 3, 3, True),
        (dg.ThreeForm, 3, 4, False),
    ],
)
def test_tuple_form_components_in_lexicographic_order(
    constructor, degree, dim, explicit_dim, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.8)
    point = mesh(0.2, 0.3)
    independent = {
        indices: (-1)**number * (number + 1)
        for number, indices in enumerate(combinations(range(dim), degree))
    }
    kwargs = {"dim": dim} if explicit_dim else {}
    form = constructor(tuple(independent.values()), **kwargs)

    assert isinstance(form, constructor)
    assert form.degree == degree
    assert form.dim_space == dim
    assert tuple(form.dims) == (dim,)*degree

    expected = []
    for indices in product(range(dim), repeat=degree):
        if len(set(indices)) != degree:
            expected.append(0)
            continue
        inversions = sum(i > j for i, j in combinations(indices, 2))
        expected.append((-1)**inversions * independent[tuple(sorted(indices))])
    assert np.asarray(form.coef(point)).ravel() == pytest.approx(expected)


@pytest.mark.parametrize(
    "constructor, degree", [(dg.OneForm, 1), (dg.TwoForm, 2), (dg.ThreeForm, 3)]
)
def test_form_keeps_components_of_full_coefficient(constructor, degree, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.8)
    dim = 3
    entries = tuple(range(1, dim**degree + 1))
    form = constructor(ng.CF(entries, dims=(dim,)*degree))

    assert form.dim_space == dim
    assert tuple(form.coef(mesh(0.2, 0.3))) == pytest.approx(entries)


@pytest.mark.parametrize(
    "constructor, components",
    [
        (dg.OneForm, ()),
        (dg.TwoForm, ()),
        (dg.TwoForm, (1, 2)),
        (dg.ThreeForm, ()),
        (dg.ThreeForm, (1, 2, 3)),
    ],
)
def test_tuple_form_rejects_unrecognized_counts(constructor, components):
    with pytest.raises(ValueError):
        constructor(components)


@pytest.mark.parametrize(
    "constructor, components, dim",
    [
        (dg.TwoForm, (1, 2, 3), 4),
        (dg.ThreeForm, (1, 2, 3, 4), 3),
        (dg.ThreeForm, (1,), 2),
    ],
)
def test_tuple_form_checks_explicit_dimension_against_count(constructor, components, dim):
    with pytest.raises((ValueError, NgException)):
        constructor(components, dim=dim)


@pytest.mark.parametrize("constructor", [dg.TwoForm, dg.ThreeForm])
def test_tuple_form_rejects_nonintegral_dimension(constructor):
    with pytest.raises(TypeError, match="dim"):
        constructor((1,), dim=3.5)


@pytest.mark.parametrize(
    "constructor, components",
    [
        (dg.TwoForm, ((1, 2), 3, 4)),
        (dg.TwoForm, (ng.CF((1, 2)), 3, 4)),
        (dg.ThreeForm, ((1, 2),)),
        (dg.ThreeForm, (ng.CF((1, 2)),)),
    ],
)
def test_higher_form_tuple_requires_scalar_components(constructor, components):
    with pytest.raises(TypeError, match="scalar"):
        constructor(components, dim=3)


def test_one_form_tuple_still_flattens_vector_coefficient_entries(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    form = dg.OneForm((ng.CF((ng.x, ng.y)), ng.z))

    assert form.dim_space == 3
    assert_l2_close(form, ng.CF((ng.x, ng.y, ng.z)), mesh, tol=1e-12)


def test_tuple_two_form_preserves_codifferential_dispatch_and_symbolic_operations(make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.8)
    x, y, z = ng.x, ng.y, ng.z
    parameter = ng.Parameter(0.4)
    entries = parameter * (1 + x*y), 2 + x*z, 3 + y*z
    form = dg.TwoForm(entries, dim=3)
    reference = dg.KForm.from_independent(entries, k=2, dim=3)
    metric = ng.CF(
        (2 + x, 0.1, 0.2, 0.1, 3 + y, 0.1, 0.2, 0.1, 4 + z), dims=(3, 3)
    )
    manifold = dg.RiemannianManifold(metric)
    delta = manifold.delta(form)
    expected = manifold.delta(reference)

    assert any("CompactCoderivative" in kind for kind in dg.CFStats(delta)["types"])
    assert_l2_close(delta, expected, mesh, tol=2e-8)
    direction = ng.CF(tuple(range(1, 10)), dims=(3, 3))
    full_form = dg.TwoForm(direction, dim=3)
    assert_l2_close(delta.Diff(form, direction), manifold.delta(full_form), mesh, tol=2e-8)
    assert_l2_close(delta.Replace({form: direction}), manifold.delta(full_form), mesh, tol=2e-8)

    restored = pickle.loads(pickle.dumps(form))
    assert isinstance(restored, dg.TwoForm)
    restored_delta = manifold.delta(restored)
    assert any("CompactCoderivative" in kind for kind in dg.CFStats(restored_delta)["types"])
    assert_l2_close(restored_delta, expected, mesh, tol=2e-8)
