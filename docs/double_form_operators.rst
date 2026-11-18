Double-form operators
=====================

The following methods of ``RiemannianManifold`` compose the existing
double-form algebra and covariant derivatives. They use the volume metric
and preserve the output bigrade, including scalar and formal-zero results.
The manifold dimension must agree with the input dimension.

For example::

   import ngsolve as ng
   import ngsdiffgeo as dg

   manifold = dg.RiemannianManifold(ng.Id(3))
   sigma = dg.DoubleForm(ng.CF((ng.x, ng.y, 0,
                               0, ng.z, 0,
                               0, 0, 1), dims=(3, 3)),
                         p=1, q=1, dim=3)
   trace_free = manifold.TraceFreeProjector(sigma)
   mixed_hessian = manifold.MixedCovHessian(sigma)


Action on all slots
-------------------

``FAction(sigma, phi)`` raises the second index of the covariant rank-two
tensor ``sigma`` and applies the resulting endomorphism to every covariant
axis of ``phi``, summing the contributions. Symmetry of ``sigma`` is not
required. The result has the same bigrade as ``phi``; the action on a scalar
is zero. For example, ``FAction(manifold.G, phi)`` equals
``(phi.degree_left + phi.degree_right) * phi``.

This general action is different from a trace-commutator formula whose
equivalence requires symmetric ``sigma``.


Mixed covariant Hessian
-----------------------

``MixedCovHessian(phi)`` and ``MixedCovHessianAdjoint(phi)`` implement

.. math::

   H\phi = \tfrac12(d_\nabla d'_\nabla+d'_\nabla d_\nabla)\phi,
   \qquad
   H^*\phi = \tfrac12(\delta_\nabla\delta'_\nabla
                         +\delta'_\nabla\delta_\nabla)\phi.

Their output bigrades are respectively ``(p+1,q+1)`` and ``(p-1,q-1)``.
The adjoint is a formal differential adjoint: it does not choose boundary
conditions or include boundary terms in an assembled problem.

For a scalar, ``MixedCovHessian`` agrees in values with ``CovHessian``.
For higher grades, it alternates within the two form slots, whereas
``CovHessian`` returns the full second covariant derivative tensor.


Divided powers and trace-free projection
------------------------------------------

``DividedMetricPower(k)`` returns the metric wedge power divided by ``k!``.
``DividedTrace(phi, k=1)`` returns the repeated metric trace divided by
``k!``. Both require a nonnegative integer exponent. Exponent zero is the
scalar unit for the metric power and the identity operation for the trace.
Degree overflow or underflow retains the formal output bigrade.

These methods do not change the ordinary power conventions of ``**``,
``WedgePower`` or ``Trace(phi, l=k)``. Negative-power conventions used in
some algebraic formulas must be handled explicitly by the calling code.

``TraceFreeProjector(phi)`` is the orthogonal projection onto the kernel
of metric trace for the normalized double-form inner product
``InnerProduct(..., forms=True)``. It keeps the original bigrade. For
``p+q > manifold.dim``, this kernel is trivial and the result is zero.
As with other exterior-algebra identities, each form slot must be alternating;
the constructor does not impose alternation on arbitrary input arrays.


Adjoint Bianchi operator
-------------------------

``BianchiAdjoint(phi)`` implements ``s(phi.trans).trans``, with output
bigrade ``(p-1,q+1)``. It is the adjoint of ``s`` for the normalized
double-form metric inner product. Sign-adjusted conventions and sums of
different bigrades are separate operations.


Matrix incompatibility
----------------------

``CovInc(sigma, matrix=True)`` requires a covariant rank-two tensor. It
returns a scalar in two dimensions and a tensor with two contravariant
indices in three dimensions. If ``I = CovInc(sigma)`` is the full covariant
``(2,2)`` tensor, the three-dimensional matrix has components

.. math::

   I^{ij}_{\mathrm{matrix}} = -\varepsilon^{iab}\varepsilon^{jcd}I_{abcd}.

There is no additional factor of one quarter in this contraction: the full
tensor already contains the library's one-quarter normalization. In flat
Cartesian coordinates the matrix is the classical second-order
incompatibility operator; it vanishes on affine tensor fields.
