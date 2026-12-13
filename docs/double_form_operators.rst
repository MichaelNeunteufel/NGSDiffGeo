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
The adjoint is formal with respect to the form-normalized Hermitian pairing
for complex fields. Boundary terms and boundary conditions belong to the
assembled problem.

For a scalar, ``MixedCovHessian`` agrees in values with ``CovHessian``.
For higher grades, it alternates within the two form slots, whereas
``CovHessian`` returns the full second covariant derivative tensor.


Curvature and block order
~~~~~~~~~~~~~~~~~~~~~~~~~

On a volume chart with a smooth metric, write :math:`d_L` and :math:`d_R`
for ``d_cov`` on the left and right blocks. Each derivative alternates in
its own block. For a :math:`(p,q)` double form :math:`\phi`, let
:math:`I=(i_0,\ldots,i_p)` and :math:`J=(j_0,\ldots,j_q)`, and let
:math:`I_{\hat r}` and :math:`J_{\hat s}` omit the indicated indices.
For :math:`p+1,q+1\leq \dim M`, the ordinary commutator is

.. math::

   ((d_Ld_R-d_Rd_L)\phi)_{I;J}
   = \sum_{r=0}^{p}\sum_{s=0}^{q}(-1)^{r+s}
     (\mathcal R_{i_rj_s}\phi)_{I_{\hat r};J_{\hat s}}.

To obtain this formula, expand the two independent alternations in a
coordinate frame. The connection terms on the two derivative indices
cancel in the difference by symmetry of the Christoffel symbols. The
remaining commutator is the curvature action :math:`\mathcal R_{ij}` on
all retained covariant indices. Its contribution on each index :math:`k`
is minus the insertion of :math:`R(\partial_i,\partial_j)\partial_k` into
that slot. With the default ``Riemann`` convention the inserted vector
has components :math:`g^{m\ell}R_{ijk\ell}`. With
``change_riemann_sign=True`` use the negative of the reported components
in this formula.

For example, set :math:`g=dx^2+(1+(x-c)^2)dy^2` and take :math:`\alpha=dy`
as a :math:`(0,1)` double form. At :math:`x=c`, the Christoffel symbols
vanish and :math:`\partial_x\Gamma^y_{xy}=1`. The :math:`(x;xy)` component
of :math:`d_Ld_R\alpha` is zero and that of
:math:`d_Rd_L\alpha` is :math:`-1`. The symmetric average in
``MixedCovHessian`` therefore gives :math:`-1/2` in that component.
The :math:`(xy;x)` component of :math:`d_L^2\alpha` is also :math:`-1`.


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

The full tensor already contains the one-quarter normalization. In flat
Cartesian coordinates the matrix gives the classical second-order
incompatibility of symmetric fields and vanishes on affine tensor fields.

Write :math:`A` for the matrix after lowering both output indices and set
:math:`E_a{}^{ij}=g_{am}\varepsilon^{mij}`. With :math:`I` in its
:math:`(2,2)` block order, :math:`A=-4\star_L\star_R I`. In components,

.. math::

   A_{ab}=E_a{}^{ij}E_b{}^{kl}\nabla_i\nabla_k\sigma_{jl}.

The derivative indices of the covariant Hessian are ordered from outer to
inner. Let :math:`C(T)` denote the row-wise ``CovCurl`` of :math:`T`
with its second index lowered, and set :math:`D=C(C(\sigma)^\top)`.
The volume tensor is parallel, so

.. math::

   D_{ab}=E_a{}^{ij}E_b{}^{kl}\nabla_k\nabla_i\sigma_{lj}=A_{ba}.

For symmetric :math:`\sigma`, the difference is the curvature contraction

.. math::

   A_{ab}-D_{ab}=E_a{}^{ij}E_b{}^{kl}(\mathcal R_{ik}\sigma)_{jl}.

For symmetric fields in a flat metric, :math:`A=D`. For
:math:`g=dx^2+(1+(x-c)^2)dy^2+dz^2` and
:math:`\sigma=dy\otimes dz+dz\otimes dy`, at :math:`x=c` the two
covariant matrices represent :math:`A=dz\otimes dy` and
:math:`D=dy\otimes dz`.
