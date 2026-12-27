"""Regression tests for closed-form reference manifold data."""

import numpy as np
import pytest
from netgen.occ import unit_cube, unit_square
from ngsolve import Mesh

import ngsdiffgeo as dg


def _value(cf, point):
    return np.asarray(cf(point), dtype=float)


def test_hyperbolic_h2_first_kind_christoffel_formula():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.8))
    point = mesh(0.2, 0.3)
    reference = dg.RiemannianManifold(dg.HyperbolicH2().metric)

    assert np.allclose(
        _value(dg.HyperbolicH2().chr1, point),
        _value(reference.Christoffel(second_kind=False), point),
        rtol=1e-12,
        atol=1e-12,
    )


def test_hyperbolic_h3_riemann_formula():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.9))
    point = mesh(0.2, 0.3, 0.4)
    model = dg.HyperbolicH3()
    reference = dg.RiemannianManifold(model.metric)

    assert np.allclose(
        _value(model.Riemann, point),
        _value(reference.Riemann, point),
        rtol=2e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "model, dim, curvature",
    [("euclidean", 2, 0), ("euclidean", 3, 0), ("sphere", 3, 1), ("disk", 2, -1)],
    ids=["euclidean-2d", "euclidean-3d", "sphere-3d", "poincare-disk"],
)
def test_example_manifold_curvature(
    model, dim, curvature, make_unit_square_mesh, make_unit_cube_mesh
):
    coords = (0.32, 0.41, 0.23)[:dim]
    x, y = coords[:2]
    make_mesh = make_unit_square_mesh if dim == 2 else make_unit_cube_mesh
    point = make_mesh(maxh=0.6)(*coords)

    if model == "euclidean":
        manifold = dg.EuclideanMetric(dim)
        metric = np.eye(dim)
    elif model == "sphere":
        manifold = dg.Sphere3()
        metric = np.diag((1, np.sin(x) ** 2, (np.sin(x) * np.sin(y)) ** 2))
    else:
        manifold = dg.PoincareDisk()
        metric = 4 * np.eye(dim) / (1 - x**2 - y**2) ** 2

    # With the project's slot order, R(u,v,v,u) is positive on the sphere.
    riemann = curvature * (
        np.einsum("il,jk->ijkl", metric, metric)
        - np.einsum("ik,jl->ijkl", metric, metric)
    )
    for name, reference in (
        ("metric", metric),
        ("Ricci", (dim - 1) * curvature * metric),
        ("scalar", dim * (dim - 1) * curvature),
        ("Riemann", riemann),
    ):
        field = getattr(manifold, name)
        assert tuple(field.dims) == np.shape(reference), name
        np.testing.assert_allclose(
            np.asarray(field(point)).reshape(field.dims),
            reference, rtol=1e-12, atol=1e-13, err_msg=name,
        )
