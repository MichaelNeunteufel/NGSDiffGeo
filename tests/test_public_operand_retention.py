"""Check semantic operands through manifold operations and implicit conversions."""

import pickle
from array import array

import ngsdiffgeo as dg
import ngsolve as ng
import numpy as np
import pytest
from netgen.libngpy._meshing import NgException

unit = ng.CF((1, 0))
area = ng.CF((0, 1, -1, 0), dims=(2, 2))
vector = dg.VectorField(unit)
one_form = dg.OneForm(unit)
identity = dg.DoubleForm(ng.Id(2), p=1, q=1, dim=2)


def operands(t):
    return {
        "scalar": (dg.ScalarField(ng.CF(t), dim=2), ng.CF(1), ()),
        "unknown": (dg.ScalarField(ng.CF(t)), ng.CF(1), ()),
        "t0": (dg.TensorField(ng.CF(t), ""), ng.CF(1), ()),
        "d00": (dg.DoubleForm(ng.CF(t), p=0, q=0, dim=2), ng.CF(1), ()),
        "d00unknown": (dg.DoubleForm(ng.CF(t), p=0, q=0, dim=0), ng.CF(1), ()),
        "one": (dg.OneForm(ng.CF(t) * unit), unit, (0,)),
        "t1": (dg.TensorField(ng.CF(t) * unit, "1"), unit, (0,)),
        "vector": (dg.VectorField(ng.CF(t) * unit), unit, (0,)),
        "tup": (dg.TensorField(ng.CF(t) * unit, "0"), unit, (0,)),
        "two": (dg.TwoForm((t,), dim=2), area, (0, 1)),
        "dense": (dg.TwoForm(ng.CF(t) * area, dim=2), area, (0, 1)),
        "t11": (dg.TensorField(ng.CF(t) * area, "11"), area, (0, 1)),
        "d11": (dg.DoubleForm(ng.CF(t) * area, p=1, q=1, dim=2), area, (0, 1)),
    }


def check(a, f, direction, index, t, point):
    def value(cf):
        return cf[index](point) if index else cf(point)

    jacobian = np.asarray(f.Diff(a)(point)).reshape(f.dim, a.dim)
    row = np.ravel_multi_index(index, tuple(f.dims)) if index else 0
    values = [
        value(f),
        value(f.Diff(a, direction)),
        jacobian[row] @ np.asarray(direction(point)).reshape(-1),
        value(f.Replace({a: 7 * direction})),
    ]
    np.testing.assert_allclose(values, [t, 1, 1, 7], rtol=0, atol=1e-12)


scalars = ["scalar", "unknown", "t0", "d00", "d00unknown"]
vectors = ["tup", "vector"]
tensors = ["t1", "one", "two", "dense", "t11", "d11"]
operand_kinds = [
    *scalars, *vectors, *tensors,
]
operations = {
    "trace": (lambda m, a: m.Trace(a, l=0), operand_kinds),
    "project": (lambda m, a: m.ProjectTensor(a), operand_kinds),
    "slot": (lambda m, a: m.SlotInnerProduct(a), scalars),
    "slot_tensor": (lambda m, a: m.SlotInnerProduct(a, forms=False), scalars),
    "slot_free": (lambda m, a: dg.slot_inner_product(a, m, forms=False), scalars),
    "slot_free_form": (lambda m, a: dg.slot_inner_product(a, m), scalars),
    "left": (lambda m, a: m.ContractSlot(identity, a, "left"), vectors),
    "right": (lambda m, a: m.ContractSlot(identity, a, "right"), vectors),
    "insert": (lambda m, a: m.Contraction(a, vector), tensors),
    "reverse": (lambda m, a: m.Contraction(vector, a), tensors),
    "as_vector": (lambda m, a: m.Contraction(one_form, a), vectors),
    "divided": (lambda m, a: m.DividedTrace(a, k=0), scalars + ["t11", "d11", "two"]),
    "project_double": (
        lambda m, a: m.ProjectDoubleForm(a),
        ["scalar", "unknown", "d00", "d00unknown", "d11"],
    ),
}
# Leave dimension-zero double forms on these two routes to a separate contract check.
cases = [
    (op, kind)
    for op, (_, kinds) in operations.items()
    for kind in kinds
    if not (kind == "d00unknown" and op in {"trace", "project"})
]


@pytest.mark.parametrize("scale", [0, 2, 1j])
@pytest.mark.parametrize("op, kind", cases)
def test_public_operations_preserve_operand(op, kind, scale, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.25, 0.41)
    manifold = dg.RiemannianManifold(ng.Id(2))
    field, direction, component = operands(scale)[kind]
    result = operations[op][0](manifold, field)
    if op in ("insert", "reverse", "as_vector"):
        component = component[1:]
    restored = pickle.loads(pickle.dumps((field, result)))
    for operand, expression in ((field, result), restored):
        check(operand, expression, direction, component, scale, point)


def test_trace_identity_rejects_conflicting_scalar_dimension():
    manifold = dg.RiemannianManifold(ng.Id(2))
    scalar = dg.ScalarField(ng.CF(2), dim=3)

    with pytest.raises(Exception, match="requested dim does not match wrapped dimension"):
        manifold.Trace(scalar, l=0)


@pytest.mark.parametrize("kind", ["compact", "dense", "double"])
@pytest.mark.parametrize("reverse", [False, True])
def test_contraction_preserves_rank_three_operand(kind, reverse, make_unit_cube_mesh):
    mesh = make_unit_cube_mesh(maxh=0.7)
    point = mesh(0.23, 0.44, 0.51)
    manifold = dg.RiemannianManifold(ng.Id(3))
    vector3 = dg.VectorField(ng.CF((1, 0, 0)))

    # Insertion of e_x into dx wedge dy wedge dz selects dy wedge dz.
    components = np.zeros((3, 3, 3))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        components[i, j, k] = 1
        components[i, k, j] = -1
    direction = ng.CF(tuple(components.ravel()), dims=(3, 3, 3))
    if kind == "compact":
        field = dg.ThreeForm((2,), dim=3)
    elif kind == "dense":
        field = dg.ThreeForm(2 * direction, dim=3)
    else:
        field = dg.DoubleForm(2 * direction, p=1, q=2, dim=3)

    result = manifold.Contraction(vector3, field) if reverse else manifold.Contraction(field, vector3)
    assert type(result) is dg.TensorField
    assert result.covariant_indices == "11"
    assert tuple(result.dims) == (3, 3)
    restored = pickle.loads(pickle.dumps((field, result)))
    for operand, expression in ((field, result), restored):
        check(operand, expression, direction, (1, 2), 2, point)

@pytest.mark.parametrize("operation", ["Raise", "Lower"])
@pytest.mark.parametrize(
    "indices",
    [[], (), range(0), array("i"), np.array([], dtype=np.int64)],
    ids=["list", "tuple", "range", "array", "numpy"],
)
@pytest.mark.parametrize("scale", [0, 2, 1j])
@pytest.mark.parametrize(
    "kind, expected_type, space_dim",
    [
        ("scalar", dg.ScalarField, 2),
        ("unknown", dg.ScalarField, 0),
        ("t0", dg.ScalarField, 0),
        ("d00", dg.ScalarField, 2),
        ("d00unknown", dg.ScalarField, 0),
        ("vector", dg.VectorField, None),
        ("tup", dg.VectorField, None),
        ("one", dg.OneForm, 2),
        ("t1", dg.OneForm, 2),
        ("two", dg.TensorField, None),
        ("dense", dg.TensorField, None),
        ("t11", dg.TensorField, None),
        ("d11", dg.TensorField, None),
    ],
)
def test_empty_musical_indices_preserve_operand(
    operation, indices, scale, kind, expected_type, space_dim, make_unit_square_mesh
):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.25, 0.41)
    metric = ng.CF((2, 1, 1, 3), dims=(2, 2))
    manifold = dg.RiemannianManifold(metric)
    field, direction, component = operands(scale)[kind]
    result = getattr(manifold, operation)(field, indices)
    restored = pickle.loads(pickle.dumps((field, result)))

    for operand, expression in ((field, result), restored):
        assert type(expression) is expected_type
        assert tuple(expression.dims) == tuple(field.dims)
        assert expression.covariant_indices == field.covariant_indices
        assert getattr(expression, "dim_space", None) == space_dim
        check(operand, expression, direction, component, scale, point)


@pytest.mark.parametrize("operation", ["Raise", "Lower"])
def test_empty_musical_indices_still_validate_tensor_dimension(operation):
    manifold = dg.RiemannianManifold(ng.Id(2))
    field = dg.TensorField(ng.Id(3), "11")

    with pytest.raises(NgException, match="tensor dimension does not match"):
        getattr(manifold, operation)(field, [])


@pytest.mark.parametrize("slot", ["left", "right"])
@pytest.mark.parametrize("kind", ["oneform", "tensor", "doubleform"])
@pytest.mark.parametrize("case", ["concrete", "empty-block", "formal-zero"])
def test_contract_slot_rejects_covectors(slot, kind, case):
    metric = ng.CF((2, 1, 1, 3), dims=(2, 2))
    manifold = dg.RiemannianManifold(metric)
    covector = {
        "oneform": dg.OneForm(unit),
        "tensor": dg.TensorField(unit, "1"),
        "doubleform": dg.DoubleForm(unit, p=1, q=0, dim=2),
    }[kind]
    if case == "formal-zero":
        field = dg.FormalZeroDoubleForm(1, 1, 2)
    elif case == "empty-block":
        p, q = (0, 1) if slot == "left" else (1, 0)
        field = dg.DoubleForm(unit, p=p, q=q, dim=2)
    else:
        field = dg.DoubleForm(ng.CF((2, 3, 5, 7), dims=(2, 2)), p=1, q=1, dim=2)

    with pytest.raises(TypeError, match="ContractSlot.*contravariant"):
        manifold.ContractSlot(field, covector, slot)


@pytest.mark.parametrize("slot", ["left", "right"])
def test_contract_slot_accepts_vectors_after_explicit_raising(slot, make_unit_square_mesh):
    mesh = make_unit_square_mesh(maxh=0.6)
    point = mesh(0.25, 0.41)
    metric = ng.CF((2, 1, 1, 3), dims=(2, 2))
    manifold = dg.RiemannianManifold(metric)
    field = dg.DoubleForm(ng.CF((2, 3, 5, 7), dims=(2, 2)), p=1, q=1, dim=2)

    # The metric dual of dx has components (3/5, -1/5).
    dual = ng.CF((3 / 5, -1 / 5))
    expected = (0.2, 0.4) if slot == "left" else (0.6, 1.6)
    for vector_arg in (dual, dg.TensorField(dual, "0"), manifold.Raise(dg.OneForm(unit))):
        result = manifold.ContractSlot(field, vector_arg, slot)
        assert result(point) == pytest.approx(expected)
