Riemannian manifolds
====================

This page documents ``src/riemannian_manifold.hpp`` and
``src/riemannian_manifold.cpp``. The component owns metric-dependent tensor
algebra, covariant differential operators, boundary projections, and curvature
dispatch. It builds on :doc:`developer_tensor_fields` for tensor metadata and
semantic expression nodes, on :doc:`developer_coefficient_grad` for physical
derivatives, and on :doc:`developer_kforms` for form representation.


Construction and metric sources
-------------------------------

A manifold is constructed from a non-null square metric of dimension two or
three. ``normal_sign`` must be exactly ``+1`` or ``-1``. Other magnitudes,
zero, and non-finite values are rejected instead of silently scaling or
invalidating the normal. Test-function metrics are rejected. The constructor distinguishes three
metric sources:

* an ordinary coefficient function uses the analytic derivative and curvature
  construction in this component,
* an ``HCurlCurlFESpace`` trial proxy uses the Regge additional proxies, and
* a grid function in ``HCurlCurlFESpace`` uses the corresponding additional
  evaluators.

A direct proxy or grid function from another finite-element space is rejected.
The metric, its inverse, determinant, normalized normals, tangents, conormals,
and projectors are initialized eagerly. Metric derivatives, Christoffel
symbols, curvature tensors, and the second fundamental form are initialized
on first access through ``EnsureCurvature``. Initialization is protected by
``std::call_once`` so concurrent first access constructs one shared cache and
publishes it atomically. Keep this dispatch centralized:
public curvature accessors must not independently reconstruct one of the three
source paths.

On exterior boundary rules, Regge grid-function metrics supply the full
one-sided metric from the adjacent volume element for face metric algebra,
the metric unit normal, and the face projector. The tensor or form operand
of a face operation is still evaluated on its original rule. The second
fundamental form, mean curvature, and geodesic curvature evaluate their
complete boundary expression through the adjacent volume element. This
avoids using a rank-deficient tangential metric trace where the full metric
inverse is needed. Element-boundary rules already have a volume element
context. Proxy boundary assembly retains NGSolve's native proxy semantics.

The constructor retains whether the metric graph contains a trial proxy in
``has_trial`` for future trial-dependent dispatch. It also retains ``det_g`` as
the unique determinant node used by the volume density and by any future
determinant consumers. Do not reconstruct ``DeterminantCF(g)`` independently.

The cached ``G``, ``G_inv``, ``G_F``, ``G_F_inv``, ``G_E``, and ``G_E_inv``
objects are typed views of the corresponding value graphs. ``normal_sign``
orients the Euclidean normal used during construction. ``change_riemann_sign``
selects the supported Riemann-tensor sign convention and is carried into the
lazy curvature construction.


Intrinsic strata
-----------------

The ``VorB`` argument selects metric data on an intrinsic stratum:

``VOL``
   The full metric ``g``, its inverse, and ``sqrt(det(g))``.

``BND``
   The face-tangential metric and inverse. Covariant derivatives are projected
   in every output slot after differentiation.

``BBND``
   The edge-tangential metric and inverse in 3D. The
   :ref:`edge Hodge orientation <bbnd-edge-hodge-orientation>` applies to
   tetrahedral element edges. On a true 3D geometric edge, a Regge metric
   supplies the tangential metric, so the edge density and tangential inverse
   are available. Ambient factors such as ``G_E``, lowering, the edge
   projector, mixed-variance pairings, and the side frames need the metric
   from a specific volume element. Evaluate these quantities with
   ``dx(element_vb=BBND)`` for Regge metrics.
   In 2D, a vertex has zero tangent space.
   ``G_E`` and ``G_E_inv`` represent its metric and tangential inverse as zero
   matrices of shape ``(2, 2)`` with variance ``"11"`` and
   ``"00"``, respectively. Raising, lowering, traces and pairings with a
   contracted tensor index use the point tangent space, including pairings
   of opposite variances. The vertex volume factor is one. Scalar products
   and the Hodge star on a selected degree-zero block use the ordinary
   zero-dimensional conventions. The covariant derivative at a vertex is
   zero with a prepended covariant axis.

``BBBND``
   Only the stored zero-dimensional volume factor is exposed.

Native tensor trace and the Python form dispatch check their supported
``VorB`` and dimensions before contracting. The Python scalar ``Trace`` and
``TraceSigma`` shortcuts return before native validation, and generic tensor
``Trace(..., l=0)`` is a wrapper-level identity. A successful shortcut
therefore gives no evidence that the corresponding contraction supports the
same arguments. ``GetVolumeForm`` checks all four array indices explicitly.


Tensor and form contracts
-------------------------

Inputs must be non-null and belong to the manifold dimension. Generic tensor
fields encode the dimension in each component axis. K-forms and double forms
also carry an explicit ambient dimension, which is authoritative for scalar
rank-zero values. A scalar K-form may use ambient dimension zero to mean
unknown. Supported scalar operations infer the current manifold dimension,
matching the form-component contract. Axis variance is read from ``TensorMeta``.
Operations must change values and metadata together.

``Raise`` and ``Lower`` act on one selected axis using the inverse metric or
metric for the selected stratum. Their vector and one-form specializations are
preserved. Rank-one and rank-two operations use reconstructible symbolic
matrix-product nodes. Higher ranks use reconstructible einsum nodes.
Multi-index overloads apply the same checked single-index operation in the
supplied order. For an empty index sequence, both operations preserve the
input as a differentiation and replacement target through the established
result wrapper conversion.
All metric-backed algebra selects the volume, boundary, or edge metric and its
inverse through the same internal selector. New overloads should use that
selector so validation and cached metric identity cannot drift between
``Raise``, ``Lower``, ``InnerProduct``, and ``Trace``.

Python addition and subtraction require identical axis variance for typed
tensor fields. In particular, a vector field cannot be added to a one-form.
Combining a k-form with a generic tensor of the same covariant shape returns a
generic tensor, because the operation cannot prove that alternation is retained.
Multiplication and division between typed tensor wrappers are scalar scaling,
except for rank-two matrix products whose contracted axes have opposite
variance. That contraction returns a typed rank-two tensor with the two free
axis variances. ``VectorField * VectorField`` is deliberately not an inner
product: the vector objects do not own a metric, so geometric contraction must
be written as ``M.InnerProduct(v, w)``. Multiplication by an explicitly untyped,
non-scalar NGSolve coefficient retains NGSolve's native matrix/vector-product
behavior and returns an untyped coefficient, since no output variance can be
inferred.

``Trace`` contracts two selected tensor axes and preserves the order,
variance, and ambient components of the free axes. Two covariant axes use
the selected inverse metric, and two contravariant axes use the selected
metric. Opposite-variance axes contract directly on ``VOL``. On ``BND``
and ``BBND``, they contract intrinsically with the metric tangent
projector :math:`P_D=g_D^{-1}g_D`. For an upper/lower slot pair this is
:math:`(P_D)^j{}_i A^i{}_j`. A double-form trace repeatedly contracts
the first left and right axes and returns a scalar once both degrees
reach zero. ``TraceSigma`` raises both axes of its ``(1,1)`` sigma operand
and contracts one left/right pair. A typed ``sigma`` must have covariance
mask ``"11"``, even when the first operand gives a scalar or formal-zero
shortcut. Use ``M.Lower(sigma, index)`` to lower each contravariant axis
before contracting. Raw rank-two coefficients are interpreted as covariant.
A ``TwoForm`` is read as a covariant, skew-symmetric tensor and remains a
valid target for differentiation and replacement.
``SlotInnerProduct`` is the complete
double-form trace, with factorial normalization when ``forms=True``.
Both ``Trace`` and ``SlotInnerProduct`` are complex-linear.

``Contraction`` removes one tensor axis by pairing it with a vector. A
contravariant tensor axis inserts the metric before contraction.
``ContractSlot`` maps the double-form left/right slot convention onto that
primitive. It accepts a typed contravariant vector (mask ``"0"``) or a raw
vector-valued coefficient. Convert a one-form to its metric dual with
``M.Raise`` before passing it. This check also applies to formal zeros and
empty blocks. ``Transpose`` permutes component axes and covariance metadata.

``InnerProduct(A, B)`` pairs every axis using the same intrinsic
contraction rule. With a real Riemannian metric the pairing is Hermitian,
linear in ``A`` and conjugate-linear in ``B``. The ``forms=True``
option divides by ``k!`` for k-forms or ``p! q!`` for double forms,
with identical semantics for dense and compact inputs. Pass the trial
quantity first and the test quantity second in a complex weak form. See
:doc:`../pairings_and_migration` for bilinear recipes, boundary contractions
and real directional differentiation.

The Hodge star is complex-linear. With the normalized ordinary form pairing,
:math:`\alpha\wedge\star\overline{\beta}
=\langle\alpha,\beta\rangle\,\omega_g`.
The corresponding real formula omits the conjugation.


Selected Python overloads
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Signature
     - Inputs and result
   * - ``Trace(tf, vb=None, index1=0, index2=1, l=None)``
     - Tensors of rank at least two contract two distinct, nonnegative
       in-range axes. Double forms use the default axis arguments and
       contract the first pair of block axes ``l`` times (default one).
       A trace through an empty block yields a formal zero. The default
       stratum is ``VOL``. Scalar and identity shortcuts are described above.
   * - ``CovDiv(tf, slot="left", vb=None)``
     - Double forms diverge in the left or right block. A generic tensor
       diverges in its first axis and accepts the legacy
       ``CovDiv(tf, vb_positional)``. The default stratum is ``VOL``.
       The 3D edge tensor derivative requires a proxy-free tetrahedral
       parent element. Concrete block derivatives on 3D edges are unsupported.
       On a double form, omitting the slot selects the left block even
       when it is empty. The Python wrapper returns a formal zero in
       that case. The native binding raises an exception for an empty
       selected block.
   * - ``S(tf, vb=None)`` and ``J(tf, vb=None)``
     - Both Python interfaces preserve the double-form type for bidegree
       ``(1,1)``. Inputs of bidegree ``(2,0)`` or ``(0,2)`` use the
       covariant rank-two tensor overload and return a tensor field.
   * - ``ProjectDoubleForm(tf, left="none", right="none", normal=None, conormal=None, project_remaining=True)``
     - Double forms, typed scalars and formal double-form zeros. Each
       block accepts ``none``, ``F`` (facet), ``n`` (normal insertion),
       ``E`` (edge), or ``m`` (conormal insertion). Insertion removes one
       axis. ``project_remaining`` controls projection of the surviving
       axes of a conormal-inserted block. Optional normal and conormal
       arguments supply vector fields.
   * - ``star(a, vb=VOL, double=False, slot="both")`` and ``inv_star``
     - The manifold methods take a k-form or double form. With
       ``double=True`` a scalar can be promoted to grade ``(0,0)``.
       The selected double-form blocks are ``left``, ``right`` or
       ``both``. Each selected degree is complemented in the intrinsic
       dimension. Uses the oriented volume, facet or tetrahedral edge
       metric and the degree-zero convention on 2D vertices.
   * - ``Cross(tf1, tf2)``
     - In 3D only, two typed rank-one fields (vectors, one-forms or a
       mixed pair) produce a vector field using the volume metric.
   * - ``CovDef(tf)``
     - Symmetric covariant derivative of a one-form, using the volume
       metric in 2D or 3D. The result is a covariant rank-two tensor.
   * - ``CovRot(tf)``
     - Uses the 2D volume metric. A typed scalar gives a vector. A
       vector or raised one-form gives a contravariant rank-two tensor.
   * - ``LichnerowiczLaplacian(tf)``
     - Uses the volume metric in 2D or 3D. The mathematical formula is
       for symmetric covariant rank-two tensors. The binding checks rank
       and variance. Symmetry is a precondition because the second
       Ricci-slot term is formed by transposing the first. With the default
       Riemann convention the operator is
       :math:`(\Delta_L h)_{ij}=(\Delta_g h)_{ij}-2R_{ikjl}h^{kl}-B_{ij}-B_{ji}`,
       where :math:`B_{ij}=\mathrm{Ric}_{ia}g^{ab}h_{bj}`. The operator
       annihilates the metric and gives the same result under either setting
       of ``change_riemann_sign``.

``LeviCivitaSymbol(covariant=False)`` returns the metric-scaled volume tensor
with all indices raised by default and all indices lowered when
``covariant=True``.


Semantic expression graphs
--------------------------

Public manifold algebra retains tensor and form wrappers as semantic operands.
This is essential even when an operand currently evaluates to zero. Native
NGSolve einsum, addition, or multiplication may simplify such an expression
and erase the wrapper. A later ``Replace`` or ``Diff`` targeting that wrapper
would then incorrectly remain zero.

Use ``SymbolicEinsumCF``, ``SymbolicSumCF``, ``ScaleCoefficientCF``, and
``PermuteTensorCF`` for public-operand algebra. These helpers keep semantic
operands for transformation and differentiation while delegating numerical
evaluation to efficient native coefficient functions. Do not pass
``GetFullCoefficient()`` to a new native algebra node merely as an
optimization: that accessor intentionally removes the wrapper identity.

``InputCoefficientFunctions`` exposes the numerical input graph used by
NGSolve for traversal, nonzero patterns, and generated code. Its input order
must match evaluation and code generation. Validation that inspects retained
semantic operands, such as rejecting a test proxy hidden by native zero
simplification, uses ``TraverseSemanticDAG``.

Low-rank metric products, inner products, traces, and matrix transposes use
specialized semantic nodes with native evaluators. Real rank-one and rank-two
products use the native fast path. For complex data the bilinear contraction
uses einsum, with an explicit symbolic conjugation on the second operand of
the Hermitian pairing. These paths preserve ``Diff`` and ``Replace``. Numerical evaluators may unwrap one
semantic layer, but recursive unwrapping during construction is forbidden: it
would repeatedly traverse shared descendants and turn linear DAG rebuilding
into quadratic work.

The contract covers musical maps, traces, tensor and slot inner products,
cross products, contractions, transposition, ``S``, ``J``, ``s``, and the
algebra used to assemble differential operators. Structural results that are
mathematically independent of the input, such as a degree-overflow form, may
still return a fresh zero. Identity operations such as ``Trace(l=0)`` and
``ProjectTensor(mode="none")`` retain the input dependency when the result
uses a different wrapper type. The same applies to vector arguments converted
for ``Contraction`` and ``ContractSlot`` and to scalar slot inner products.


Covariant differential operators
--------------------------------

``CovDerivative`` prepends a covariant derivative axis. On ``VOL`` and
``BND`` it differentiates the semantic input before adding one Christoffel
term per component axis. The term has a minus sign for a covariant axis and
plus for a contravariant axis. A zero-valued wrapper takes the same path.
``IsZeroCF`` alone does not establish independence from later
``Diff`` or ``Replace`` targets.

``CovDerivative`` and ``CovHessian`` are the canonical public Python names.
``CovDeriv`` and ``CovHesse`` remain compatibility aliases and issue
``DeprecationWarning``. Existing scripts continue to run, while new code and
maintained examples should use the canonical spellings.

For ``vb=BND``, all output axes are projected after the derivative and
connection terms are assembled. Composite operators reuse the checked
primitives and retain their intermediate semantic graphs.

In 3D, ``CovDerivative(..., vb=BBND)`` differentiates on each tetrahedral
parent element's edge rule, as used by ``dx(element_vb=BBND)``. Let
:math:`e` be the metric unit tangent and :math:`\theta=g(e,\cdot)` its dual.
Restrict the tensor to the edge by contracting each covariant axis with
:math:`e` and each contravariant axis with :math:`\theta`. This gives the
scalar component :math:`a` of the restricted tensor. The intrinsic connection
makes the unit frame parallel, so the derivative has component :math:`e(a)`
in the same frame and a first covariant axis :math:`\theta`. Reversing the
edge orientation leaves the resulting tensor invariant.

The fourth-order stencil differentiates :math:`a` along the mapped reference
edge. Near endpoints it uses one-sided differences so that every sample
remains on the same edge. The edge rule requires a proxy-free metric and input
field on the parent tetrahedron. NGSolve retries with scalar evaluation when
an integrator requests SIMD. Ordinary evaluation and ``compile_inner="graph"``
are supported. Native code generation with ``realcompile=True`` is unavailable
for the consistent tangent. The three-dimensional edge operation is exposed
through ``CovDerivative``. ``CovDiv``, ``d_cov``, and ``delta_cov`` also accept
``BBND`` in 2D and use the zero tangent space at a vertex. The
structural zeros retain the input scalar type and the resulting ambient
component shape, variance, and form degrees.

``d_cov`` and ``delta_cov`` treat a raw scalar coefficient, scalar
field, or scalar double form as grade ``(0,0)``. An unknown scalar ambient
dimension resolves to the manifold dimension. A known mismatch raises an
error. The exterior operation raises the selected block degree by one.
The codifferential of an empty block returns a formal zero whose selected
degree is ``-1``.

The Python options ``compile_inner=False`` and ``compile_inner=None`` preserve
the original semantic input throughout the derivative graph.
``compile_inner="graph"`` selects NGSolve graph compilation
(``realcompile=False``, ``maxderiv=0``) and maps to the C++ flag
``compile_inner=true``. On ``VOL`` and ``BND`` the gradient and connection
terms share one compiled graph of the unwrapped coefficient. On a 3D
``BBND`` edge the stencil evaluates the compiled scalar component.
Use the default when later ``Replace`` or ``Diff`` calls must target the
original tensor wrapper. Graph mode rejects inputs containing trial or test
proxies on ``VOL`` and ``BND`` to preserve NGSolve proxy assembly semantics.
At a 2D ``BBND`` vertex the derivative returns a shaped zero directly.
Passing ``compile_inner=True`` to the public Python methods raises ``ValueError``.

``CovCurl`` accepts a vector field, a one-form, or a covariant rank-two
tensor. It lowers vector inputs before taking the curl. In 2D the output is
a scalar for rank-one inputs and a one-form for rank-two inputs. In 3D the
output is a vector for rank-one inputs and a row-wise curl with variance
``"10"`` for rank-two inputs.

Exterior covariant derivatives and codifferentials of double forms first call
``CovDerivative``. They then permute, alternate, trace, scale, and optionally
project the result. Keep their scaling symbolic so a presently zero derivative
does not lose its source operand.

``CovInc`` requires exactly two covariant input axes. Its three-dimensional
matrix path dualizes the complete alternating Hessian with two contravariant
Levi-Civita tensors. Both output axes are contravariant; a single curl with
mixed variance is not an incompatibility operator. The two-dimensional
scalar curl-curl convention is retained. See :doc:`../double_form_operators`
for the normalization.

``CovDerivative`` and ``CovHessian`` are the canonical Python and C++ binding
names. ``CovDeriv`` and ``CovHesse`` remain compatibility aliases. The Python
wrapper emits ``DeprecationWarning`` when they are used. Existing programs
therefore continue to run, while new code and gradual migrations should use
the canonical spellings.


Performance evidence
--------------------

``benchmarks/benchmark_tensor_algebra.py`` checks values and records
construction time, assembly time, and coefficient-tree statistics for
``Raise``, ``Lower``, ``InnerProduct``, and ``Trace``. It also compares the
rank-one and rank-two ``Raise`` matrix-product implementations with the exact
reconstructible einsum alternatives in alternating order. Reports belong in
``benchmarks/results``. Correctness is smoke-tested in CI, but timing thresholds
are intentionally excluded because short assembly timings are host- and
load-sensitive.


Projection modes
----------------

Projection modes are validated before rank-zero or empty-slot shortcuts.
``ProjectTensor`` supports mode zero (identity), one (face tangent), two
(normal contraction of the first axis, with remaining axes face tangent), and
three (edge or vertex tangent). ``ProjectDoubleForm`` applies modes
independently to the left and right slots. Mode two inserts the normal.
Mode four inserts a supplied conormal. By default, remaining
indices in that slot are edge-projected before this contraction, and
``project_remaining=False`` suppresses that projection. On a 2D vertex,
mode ``"E"`` projects every selected tensor index to zero and acts as the
identity on a selected degree-zero block. Conormal mode on a nonempty
block requires a 3D edge and an explicit conormal. The public Python wrapper
returns a formal zero for contraction of an empty block.

Projectors are applied according to variance: covariant and contravariant axes
use transposed representations of the same geometric map. Projection nodes
retain their input tensor as a symbolic operand, as documented in
:doc:`developer_tensor_fields`.


Curvature conventions
---------------------

All curvature accessors trigger the same lazy initialization. For ordinary
coefficient-function metrics, curvature is derived from the physical metric
gradient and Christoffel symbols. Regge proxies and grid functions provide
native additional operators. The native Regge ``curvature`` output is divided
by ``det(g)`` so it agrees with the geometric curvature operator used here:
Gauss curvature in two dimensions and the contravariant curvature operator in
three dimensions.

``change_riemann_sign`` changes the Riemann convention consistently across the
ordinary and Regge paths. Tests compare normalized Regge, proxy, and analytic
results. Do not validate one curvature path only against another expression
that reuses the same convention code.


``SFF`` is the second fundamental form :math:`\mathrm{II}(X,Y)=g(n_g,\nabla_X Y)`
on mapped facets. For a facet parametrization :math:`F`, its chart components are

.. math::

   \mathrm{II}_{ab} = g(n_g,\partial_{ab}F)
      + \Gamma_{ijk}F_a^i F_b^j n_g^k.

The first term vanishes on affine facets. In ambient coordinates the code
uses NGSolve's Euclidean Weingarten tensor :math:`W=\nabla_\Gamma n_e` for the
unflipped Euclidean unit normal :math:`n_e`. It subtracts
:math:`s\,(w_{\mathrm{VOL}}/w_{\mathrm{BND}}) W` from the Christoffel contribution
and projects both slots with the metric facet projector. Here :math:`s` is
``normal_sign`` and :math:`w` is the corresponding ``VolumeForm`` density.

Evaluate ``SFF`` on true boundaries with ``ds`` or on element facets with
``dx(element_boundary=True)``. A Regge grid function uses the adjacent
volume facet for true-boundary evaluation, including the full metric and
connection. ``MeanCurvature`` takes the trace with the tangential metric
inverse. In 2D ``GeodesicCurvature`` evaluates the form on the metric-unit
boundary tangent in both slots. Reversing ``normal_sign`` reverses all three
quantities.


Validation and maintenance
--------------------------

Validate pointers, manifold dimensions, indices, modes, slots, and ``VorB``
values in new public contracts before applying shortcuts. The Python
trace shortcuts above describe existing compatibility behavior. New public tensor operations
should have regression coverage for a zero-valued semantic wrapper under both
directional ``Diff`` and ``Replace``.

Private state should represent persistent manifold state only. Temporary proxy
handles and constructor-only orientation arguments remain local. Remove
disabled experimental coefficient-function classes and branches rather than
keeping unreachable alternatives beside the active graph implementation.


Verification
------------

After configuring a developer build and making that extension available to
Python, run the focused C++ and Python contracts first::

   cmake --build build --target test_riemannian_manifold
   ctest --test-dir build -R '^riemannian_manifold$' --output-on-failure
   python -m pytest -q tests/test_riemannian_manifold_contracts.py

Then run the manifold core, covariant-operator, double-form, projection,
compiled-inner-graph, and cross-component regression files. Changes to the
shared symbolic algebra or derivative construction require the full C++ and
Python suites, following :doc:`index`.
