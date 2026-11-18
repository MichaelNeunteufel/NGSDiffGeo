"""Independent component references for double-form tests."""

import itertools

import numpy as np
from ngsolve import CF


def alternating_basis(dim, axes):
    components = np.zeros((dim,) * len(axes))
    for permutation in itertools.permutations(axes):
        inversions = sum(
            permutation[i] > permutation[j]
            for i in range(len(axes))
            for j in range(i + 1, len(axes))
        )
        components[permutation] = (-1) ** inversions
    return components


def coefficient_from_array(values):
    values = np.asarray(values)
    if values.ndim == 0:
        return CF(float(values))
    return CF(tuple(float(value) for value in values.flat), dims=values.shape)


def doubleform_trace_components(values, inverse_metric, p, q):
    dim = len(inverse_metric)
    result = np.zeros((dim,) * (p + q - 2))
    for output in np.ndindex(result.shape):
        left, right = output[: p - 1], output[p - 1 :]
        result[output] = sum(
            inverse_metric[i, j] * values[(i,) + left + (j,) + right]
            for i in range(dim)
            for j in range(dim)
        )
    return result


def metric_components(dim):
    return np.diag(np.arange(2, dim + 2)) + 0.2 * np.ones((dim, dim))
