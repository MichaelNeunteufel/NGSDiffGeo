Pairings and migration
======================

Complex weak forms
------------------

For a real Riemannian metric, ``M.InnerProduct(A, B)`` is Hermitian and
linear in the first field. It conjugates the components of the second field
before contracting. Place the trial quantity first and the test quantity
second, for example ``M.InnerProduct(u, v) * ng.dx`` for a Euclidean
volume term. For geometric integration with a general metric, include the
appropriate density. For matching alternating forms, ``forms=True``
supplies the normalization by ``k!`` or ``p! q!``. Traces,
``SlotInnerProduct`` and the forward and inverse Hodge stars are
complex-linear operations on their field argument.

Use explicit contractions for a bilinear weak form. For two volume
one-forms, contract their coefficients with the inverse metric::

   bilinear = dg.Einsum("ij,i,j->", M.G_inv, alpha.coef, beta.coef)

For two covariant rank-two tensors, use
``dg.Einsum("ik,jl,ij,kl->", M.G_inv, M.G_inv, A.coef, B.coef)``.
For vector pairs use ``M.G``. In mixed-variance slots the ambient pairing
contracts directly. For alternating forms, divide the corresponding full
contraction by the factorial of each alternating degree. The bilinear
Hodge recipe is ``dg.Wedge(alpha, M.star(beta))``; its coefficient relative
to the metric volume form is the normalized bilinear pairing. The
Hermitian version uses the complex conjugate of beta before taking its
Hodge star.

Real directional differentiation
---------------------------------

For ``F = M.InnerProduct(A, B)``, ``F.Diff(B, K)`` differentiates
the variation ``B + t*K`` over real ``t``. At fixed metric it gives
``M.InnerProduct(A, K)``. An imaginary right direction changes it by
``-1j``, while an imaginary left direction changes the left derivative
by ``1j``. Varying both fields adds the two contributions. A varying
metric contributes through the coefficient graph for the metric as well.

For a complex direction use ``Diff(variable, direction)`` explicitly.
The semantic one-argument Jacobian uses real-unit component directions.
Use both real and imaginary unit directions to construct a real-linear
Jacobian for nonholomorphic expressions. Native proxy Jacobians delegate
to NGSolve's evaluator.

Intrinsic and ambient contractions
----------------------------------

``vb=BND`` and ``vb=BBND`` select the intrinsic facet and edge metrics.
An opposite-variance pair then contracts through the metric tangent
projector. ``Trace`` leaves uncontracted axes in ambient components.
For an ambient contraction evaluated at a valid facet or edge integration
point, select ``vb=VOL`` and choose the boundary measure separately.
For example, pair the covariant derivative of a scalar with the metric unit
normal using ``vb=VOL`` and integrate using the facet rule. An intrinsic
``vb=BND`` pairing projects the normal to zero.

In the double-form Green identity, project or insert the normal in the
differentiated block only. The other block is an ambient coefficient bundle.
Use ``M.InnerProduct(projected, inserted, vb=ng.VOL, forms=True)`` with the
induced density ``M.VolumeForm(ng.BND)`` in the boundary integral. Selecting
the intrinsic facet pairing also projects the coefficient block and can
change the result. The same rule applies with the right block differentiated.

Scalar block derivatives
------------------------

The Python ``d_cov`` and ``delta_cov`` accept numeric scalars, scalar
coefficients, typed scalars and double forms. Scalars enter at bigrade
``(0,0)``. A known dimension must match the manifold dimension. An
unknown scalar dimension is adopted from the manifold. For example::

   zero = M.delta_cov(ng.x, slot="right")
   assert isinstance(zero, dg.FormalZeroDoubleForm)
   assert (zero.degree_left, zero.degree_right) == (0, -1)
   assert zero.dim_space == M.dim

Use the formal zero's degree and dimension in subsequent form algebra.
The negative-degree result has no concrete coefficient to evaluate.
Raw native bindings accept scalar coefficient functions and have their
own concrete underflow fallback. In 3D, formal bookkeeping on ``BBND``
and concrete block differentiation have separate support boundaries.
