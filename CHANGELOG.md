# Changelog

## Unreleased

- Nested surface gradients of a scalar field retain both tangential
  projections when `Diff` or `Replace` supplies a plain coefficient.
- Fixed face metric algebra for Regge grid functions on true exterior boundary
  rules by using the ambient metric from the adjacent volume element.
- Ambient Regge algebra on 3D edges requires an element-edge rule when the
  calculation depends on a volume-side metric.
- Builds against the nanobind NGSolve/Netgen SDK. The configured wheel targets
  are CPython 3.12 and 3.13 on Linux x86-64 and macOS universal2.
  Linux wheels target `manylinux_2_28_x86_64` through auditwheel.
- Added double-form action, mixed covariant Hessian and formal adjoint,
  divided metric powers and traces, trace-free projection, and a one-form
  Lie derivative. K-forms and double forms can be built from independent
  alternating components.
- Ordinary exterior derivatives use the eligible native FE gradient, curl
  and divergence evaluators, including complex HCurl and HDiv proxies.
  Supported coordinate graphs use exact differentiation. The 3D edge
  covariant derivative acts on the intrinsic restriction on tetrahedral
  element edges.
- Corrected the mapped-facet second fundamental form, full 3D matrix
  incompatibility, and mixed vector/one-form cross products.
- The Lichnerowicz Laplacian annihilates the metric under both supported
  Riemann sign conventions. The Ricci and Einstein linearizations in tutorial
  12 use the corrected operator.
- Typed scalar multiplication and implicit conversion to double forms preserve
  symbolic operands for differentiation and replacement, including zero-valued
  operands.
- `TraceSigma` rejects typed sigma operands with covariance other than `"11"`.
  Lower contravariant axes explicitly with `M.Lower` before calling it.
  It preserves a `TwoForm` used as `sigma` for differentiation and replacement.
  Tensor scaling rejects conflicting ambient dimensions in both multiplication
  orders and in tensor division by a scalar.
- Contractions, identity traces and projections, scalar slot pairings, and
  `Raise` and `Lower` with no selected axes retain their typed inputs for
  differentiation and replacement when the operation converts them to another
  wrapper type.
- `ContractSlot` requires contravariant typed vectors. Use `M.Raise` to obtain
  the metric dual of a one-form before contracting.
- `InnerProduct` is linear in the first argument and conjugates the second
  for dense and compact fields. In a complex weak form use
  `M.InnerProduct(trial, test)`. To keep a bilinear one-form contraction,
  use `dg.Einsum("ij,i,j->", M.G_inv, alpha.coef, beta.coef)` in volume.
  `Trace`, `SlotInnerProduct` and the Hodge operators are complex-linear.
  Use `pairing.Diff(test, direction)` for the real-parameter variation.
- Opposite-variance trace and pairing on facets and edges use the intrinsic
  metric. Use `vb=VOL` at a valid boundary point for the ambient contraction.
  Trace retains the free axes in ambient components. In the double-form
  Green boundary term the undifferentiated block keeps the ambient metric.
- Scalar block derivatives enter at `(0,0)` and enforce known ambient
  dimensions. For `zero = M.delta_cov(ng.x, slot="right")`,
  inspect `(zero.degree_left, zero.degree_right, zero.dim_space)` for
  `(0, -1, M.dim)`. The result participates in formal form algebra.
  Concrete point derivative zeros retain scalar type.

Further examples are in the [migration guide](https://michaelneunteufel.github.io/NGSDiffGeo/dev/pairings_and_migration.html).

## 0.3.1 — 2026-10-23

- Restore pickling of form expression graphs with NGSolve 6.2.2608 by
  registering Python archive casters when the new API is available.
- Use native NGSolve declarations in generated code, fixing scalar tensor
  storage in tensor-based code generation and removing copied type logic.
- Simplify derivative-axis normalization and boundary-Hessian projection
  using native matrix operations while preserving differentiation and
  replacement.

The minimum NGSolve version remains `6.2.2607`.

## 0.3.0 — 2026-09-22

This release expands the differential-form and tensor APIs, improves symbolic
derivatives and evaluation, and substantially revises the documentation. It
requires NGSolve 6.2.2607 or newer.

### Highlights

- Added compact-backed operations for differential forms, including native
  exterior-algebra, Hodge, trace, and metric-dependent operations. The public
  `.coef` representation remains a full tensor.
- Improved coefficient gradients and Hessians, including proxy-function
  handling, symbolic differentiation, replacement, and optional compilation
  of inner covariant-derivative graphs.
- Strengthened tensor and form arithmetic contracts, with explicit checks of
  degrees, dimensions, and operand types. Added regression tests and
  reproducible benchmarks for these operations.
- Expanded the tutorials with exterior covariant derivatives of double forms
  and hypersurface geometry, and added a developer guide for the main
  implementation components.

### Upgrading from v0.2.0

- The minimum NGSolve version is now `6.2.2607`. Upgrade NGSolve when upgrading
  NGSDiffGeo.
- `mf.Curvature` now returns the normalized geometric curvature operator for
  Regge metrics as well as ordinary coefficient-function metrics. If your code
  divided this result by `Det(g)` for a Regge metric, remove that extra
  division. NGSolve's native `g.Operator("curvature")` remains unnormalized.
- Use `CovDerivative` and `CovHessian` in new code. `CovDeriv` and `CovHesse`
  remain compatibility aliases but emit `DeprecationWarning` through the Python
  wrapper.
- Form arithmetic now rejects incompatible degrees, dimensions, and operand
  types more consistently. In particular, use `Wedge(alpha, beta)` for the
  exterior product of positive-degree forms rather than `alpha * beta`. Use
  `.coef` for plain coefficient-function tensor arithmetic.

Install or upgrade with `python -m pip install --upgrade ngsdiffgeo`. See the
[documentation](https://michaelneunteufel.github.io/NGSDiffGeo/) for examples
and installation details.
