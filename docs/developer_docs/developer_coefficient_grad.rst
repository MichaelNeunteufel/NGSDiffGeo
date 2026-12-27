Spatial derivative developer guide
==================================

This page documents the implementation of ``GradCF`` and ``HesseCF``.


Dispatch and shape
------------------

``GradCF(cf, dim, surface=False)`` always puts the physical derivative axis
first. If ``cf.dims == (d0, ..., dk)``, the result dimensions are
``(dim, d0, ..., dk)``. Tensor-field code relies on this ordering when it adds
the derivative slot to a tensor signature.

The factory selects a derivative path from the input graph:

* a childless native zero produces a correctly shaped NGSolve ``ZeroCF``. Zero-valued wrappers and intermediate expressions retain their dependencies,
* an expression containing trial or test proxies uses NGSolve's symbolic gradient operators, with a chain-rule fallback for composite expressions,
* a verified real Cartesian coefficient graph uses exact coordinate partials for full ambient derivatives,
* other evaluable coefficient graphs use ``GradCoefficientFunction<dim>``.

Expressions containing both trial and test functions in one ``GradCF`` call
are rejected. Surface gradients of proxy expressions use NGSolve's
``Gradboundary`` operator. The symbolic path retains the surrounding value
graph and normalizes NGSolve's component-first proxy layout to the public
derivative-first convention. Direct scalar proxies retain the native
``GradProxy`` return type. Wrapped proxy expressions retain their original
operand alongside the native evaluator, so differentiation or replacement of
that wrapper commutes with the spatial derivative. Native ``ProxyFunction``
objects are not registered for archives in the supported NGSolve build, so
proxy-bearing expressions cannot be pickled. Replacing the semantic operand
with a pure coefficient rebuilds the derivative without the old proxy evaluator.
The rebuilt coefficient derivative can be archived.

Proxy discovery visits each node in the semantic DAG once. Spatial chain-rule
collection also visits shared nodes once and treats retained differential
expressions as complete operands rather than descending into their evaluators.
Construction-cost regressions use deterministic visit counts, not timing limits.


Exact coordinate derivatives
----------------------------

The exact path covers verified combinations of real coordinate variables,
constants, parameters, arithmetic, and tensor packing and component selection.
The dispatcher identifies supported types through NGSolve factory objects and
checks every input node. A successful call to native ``Diff`` alone is
insufficient because an unsupported spatial dependency can return a zero.
GridFunctions, complex coefficients, unknown nodes and tangential derivatives
retain their existing evaluation paths.

The exact evaluator keeps derivatives in physical coordinate order. It checks
the mapped-rule dimensions and requires an adjacent volume element for a full
gradient on a true boundary, including in compiled evaluation. Complex maps
use the numerical stencil. The symbolic result retains the original operand so
directional ``Diff`` and ``Replace`` rebuild the appropriate derivative
path. Nested derivatives of a proxy-free expression can differentiate
its evaluator again. For large expression trees the dispatcher uses one
Jacobian cache per coordinate direction when the native graph supports it.
This preserves shared subexpressions during differentiation. Large graphs
with ambiguous coordinate identities or unsupported Jacobians use the stencil.

Numerical evaluator
-------------------

``GradCoefficientFunction`` evaluates its child at the four reference-space
offsets ``-2h``, ``-h``, ``h``, and ``2h`` with ``h = 1e-4``. It uses the
fourth-order centered stencil

.. math::

 \partial_i f \approx
 \frac{f(x-2h e_i)-8f(x-h e_i)+8f(x+h e_i)-f(x+2h e_i)}{12h}.

Reference derivatives are mapped to physical coordinates by the inverse
Jacobian, so evaluation requires a mapped integration rule.

NGSolve may attach ``ProxyUserData`` containing values cached for the original
integration rule. Those values are invalid at the perturbed stencil points.
Every child evaluation therefore uses ``PushUserData`` to detach the original
cache for the lifetime of the perturbed rule. Omitting this guard can return a
plausible but incorrect zero gradient of a cached ``GridFunction``.


Surface rules
-------------

Surface evaluation supports both NGSolve boundary layouts:

* a boundary-element transformation has an intrinsic ``dim-1`` reference rule. Its mapped Jacobian inverse is the tangential pseudoinverse,
* element-boundary integration maps facet points into the volume reference element before coefficient evaluation. The implementation uses the retained facet number and the inverse reference-facet map to recover intrinsic facet coordinates, perturbs those coordinates, and maps each stencil point into the volume exactly once.

The result still has ``dim`` ambient components. ``surface=True`` changes the
derivative map, not the result shape.

For ``surface=False``, true boundary rules require an adjacent volume element.
The numerical evaluator delegates the mapping to NGSolve's
``BoundaryFromVolumeCF`` adapter, preserving facet
orientation and curved geometry. Its child evaluation context is volume with
an element-boundary rule. This retains normal derivatives, including those
needed by the second fundamental form and mean curvature. A surface-only
mesh without an adjacent volume element raises an explicit error.

This changes coefficient evaluation, not the integration domain: ``ds`` still
integrates the physical boundary, whereas ``dx(element_boundary=True)`` sums
all element sides. The two measures are not interchangeable.


NGSolve coefficient-function contract
--------------------------------------

The custom coefficient node follows the standard NGSolve graph interfaces:

* ``InputCoefficientFunctions`` exposes the child to NGSolve's traversal
  and pattern evaluation.
* ``UsesInputValues`` returns false: the evaluator samples its child at stencil
  points itself. NGSolve builds with this hook omit the otherwise unused child
  evaluation at the original rule when compiling the graph. The child remains
  visible to context checks, symbolic operations and nonzero-pattern analysis.
* ``RestrictsDefinition`` and ``LocallyDefinedOn`` propagate material
  restrictions through composed and compiled gradients. On a true boundary,
  the local check uses the neighboring volume elements.
* ``Transform`` preserves the surface flag and uses NGSolve's replacement
  cache.
* Directional ``Diff`` differentiates the child and reconstructs ``GradCF``.
* The three-argument ``NonZeroPattern`` receives the precomputed child pattern
  and copies each component's dependencies to all of its physical derivatives.
* ``GetCArgs`` contains the child and surface flag. The specializations for
  dimensions 1, 2, and 3 are registered for polymorphic archiving.

Graph transformation, pickling, and compilation retain the component shape,
complex-valued state, and surface mode. ``GradProxy`` is a Python alias for
NGSolve's native ``ProxyFunction``.


SIMD support
------------

Native SIMD evaluation covers real, non-surface ``GradCoefficientFunction``
objects on full-dimensional mapped rules, element-boundary rules, and true
boundary rules mapped through the adjacent volume element. SIMD and scalar
evaluation use the same stencil and physical derivative convention.

The following modes deliberately raise ``ExceptionNOSIMD`` so the enclosing
integrator can retry with scalar evaluation:

* surface gradients,
* complex and automatic-differentiation SIMD values,
* child coefficient graphs that do not support SIMD.

When diagnosing boundary performance, use a SIMD-capable integrator.
NGSolve's ``SymbolicLFI`` currently takes a scalar-only path for
``element_vb != VOL`` before evaluating the coefficient tree, whereas
``SymbolicBFI`` supports SIMD element-boundary rules. The benchmark reports
both requested and still-active SIMD state to distinguish these cases from a
coefficient fallback.


Hessian dispatch
----------------

``HesseCF`` prepends two physical derivative axes. Pure coefficient graphs may
have arbitrary component dimensions. It builds exact second partials for
verified ambient coordinate graphs and applies ``GradCF`` twice for the
other evaluable coefficients. Direct ``VectorH1`` and ``H1(dim=...)`` proxies are also
supported. ``VectorH1`` Hessians are reshaped and transposed from NGSolve's
component-first operator layout. ``H1(dim=...)`` proxies use an explicit block
Hessian operator because their native additional evaluator is scalar.
Direct H1 gradient proxies and their component expressions use the primary
proxy's native Hessian when differentiated again. Wrapped scalar trial functions
therefore support the Euclidean ``CovHesse`` path as well. Tensor proxy Hessians
continue to use the derivative-first layout described above.
Direct calls to ``HesseCF`` on composite proxy expressions require a native
Hessian operator for the complete expression. A nested volume gradient can
apply the chain rule using the individual proxies' Hessians. The primary
proxy and its gradient enter this chain rule as independent arguments.

Both ``HesseCF(f, dim)`` and ``GradCF(GradCF(f, dim), dim)`` retain zero-valued
semantic inputs. For example, differentiating either expression with respect to
a zero scalar wrapper in direction ``x*x + y*y`` gives ``2*Id(2)``. A zero value
is not sufficient evidence that an operand is independent of a symbolic target.

Boundary Hessians follow the same ambient-dimension restriction as surface
gradients and therefore require dimension two or three. Both derivative axes
are projected into the boundary tangent space. The remaining projection uses
native matrix multiplication, with reshapes and matrix transposes preserving
every value-component axis and both derivative slots.

For a proxy-free ``ScalarField``, two successive calls to
``GradCF(..., surface=True)`` retain both tangential projections when
``Diff`` or ``Replace`` supplies a plain coefficient for the field.
On a curved boundary this differs from differentiating the components
of a raw vector of first derivatives, which projects only the new slot.
Use ``HesseCF(f, dim, boundary=True)`` to request both projections
explicitly for a plain scalar coefficient.

Proxy axis normalization also uses reshapes and a native matrix transpose to
exchange the component and derivative axis groups, preserving the order within
each group. Use ``TransposeCF`` for these matrix transposes so the graph remains
reconstructible under ``Replace``. In NGSolve 6.2.2608, native tensor-subview
nodes produced by ``TensorTranspose`` lack ``Transform`` support. Substituting
them can preserve evaluated values while breaking later graph replacement.


Covariant inner-graph compilation
---------------------------------

``RiemannianManifold.CovDeriv``, ``d_cov``, and ``delta_cov`` accept the opt-in
mode ``compile_inner="graph"``. It compiles one shared copy of the input value
graph before constructing the gradient and connection terms. ``False`` and
``None`` retain the default uncompiled path. Trial/test proxy inputs are
rejected in graph mode because compiling them would erase the symbolic finite
element differentiation contract.

Measure the one-time construction cost and repeated assembly cost with::

 python benchmarks/benchmark_covariant_inner.py --depth 5 --iterations 9

The benchmark alternates the default and graph-compiled cases, validates their
assembled values, reports expression-graph statistics and SIMD state, and
estimates the number of repeated assemblies needed to amortize compilation.
It times the volume ``CovDeriv`` core used by ``d_cov`` and ``delta_cov``.
Their additional alternation or contraction is not included in the timing.
Timings are diagnostic and therefore have no fixed CI threshold. A lightweight
smoke test keeps the benchmark interface and correctness check operational.


Maintenance rules
-----------------

Keep the numerical and proxy paths consistent in these contracts:

* the derivative axis is first,
* the reference stencil and step size agree,
* reference derivatives are mapped to physical coordinates,
* scalar and complex mapped rules reject incompatible dimensions before a downcast,
* unsupported SIMD modes use ``ExceptionNOSIMD``, not a generic exception.

If the stencil or step size changes, rerun the polynomial, ``GridFunction``,
curved-mesh, boundary, complex, proxy, compilation, pickling, and SIMD tests.
Absolute performance thresholds do not belong in the correctness test suite.
Record comparative timing in a dedicated benchmark when performance changes.
Run the scalar/SIMD comparison from the repository root with::

 python benchmarks/benchmark_gradcf.py --dim 2 --iterations 10

Use ``--json`` for machine-readable output. The benchmark validates each
assembled value against an analytic-gradient baseline before reporting timing,
so it rejects a fast but incorrect path. Select ``--mode volume`` (the
default), ``--mode element-boundary``, or ``--mode surface-boundary`` to cover
the volume SIMD path, SIMD-capable element-boundary rules, and the expected
scalar fallback for surface gradients, respectively.


Verification
------------

After changing the coefficient implementation, build and install the extension
before running the focused tests::

 cmake --build build
 cmake --install build
 CCACHE_DISABLE=1 python -m pytest -q tests/test_coefficient_grad.py
 CCACHE_DISABLE=1 python -m pytest -q tests/test_symbolic_gradcf.py
 CCACHE_DISABLE=1 python -m pytest -q tests/test_cross_module_regressions.py
 CCACHE_DISABLE=1 python -m pytest -q tests/test_covariant_inner_compilation.py
 ctest --test-dir build --output-on-failure

Performance comparisons belong in ``benchmarks/benchmark_gradcf.py`` and are
not part of the correctness test suite.
