"""
Python-side wrappers for ngsdiffgeo pybind classes.
"""

from __future__ import annotations

import importlib
import math
import numbers
import warnings
import ngsolve

_cpp = importlib.import_module(".ngsdiffgeo", __package__)

# ---- references to the C++/pybind classes ----
_CPP_ScalarField = _cpp.ScalarField
_CPP_OneForm = _cpp.OneForm
_CPP_TwoForm = _cpp.TwoForm
_CPP_ThreeForm = _cpp.ThreeForm
_CPP_KForm = _cpp.KForm
_CPP_DoubleForm = _cpp.DoubleForm
_CPP_VectorField = _cpp.VectorField
_CPP_TensorField = _cpp.TensorField
_CPP_RiemannianManifold = _cpp.RiemannianManifold
_MAX_CONCRETE_FORM_RANK = int(_cpp._MAX_FORM_RANK)
_MAX_SPACE_DIM = int(_cpp._MAX_SPACE_DIM)


# ---------------- helpers ----------------


def _call_if_callable(x):
    return x() if callable(x) else x


def _unwrap_cf(obj):
    try:
        return obj.coef
    except Exception:
        return obj


def _infer_dim(obj):
    """Ambient dimension from semantic metadata or tensor axes, never flat size."""
    if isinstance(obj, (_CPP_KForm, _CPP_DoubleForm)):
        return int(obj.dim_space)
    if not isinstance(obj, ngsolve.CoefficientFunction) and hasattr(obj, "dim_space"):
        return int(_call_if_callable(obj.dim_space))
    dims = tuple(getattr(obj, "dims", ()))
    return int(dims[0]) if dims else None


def _integer(value, name):
    if not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _common_form_dimension(a, b):
    da, db = _infer_dim(a), _infer_dim(b)
    if da and db and da != db:
        raise ValueError("form dimensions must match")
    return da or db or 0


def _with_scalar_dimension(form, dim):
    """Resolve an unknown scalar dimension without losing its symbolic identity."""
    if not dim or _infer_dim(form) != 0:
        return form
    if isinstance(form, FormalZeroKForm) and form.degree == 0:
        return FormalZeroKForm(0, dim, reason=form.reason)
    if isinstance(form, FormalZeroDoubleForm) and (
        form.degree_left == 0 and form.degree_right == 0
    ):
        return FormalZeroDoubleForm(0, 0, dim, reason=form.reason)
    if not isinstance(
        form, (_CPP_KForm, _CPP_DoubleForm)
    ) or not _is_scalarfield_like(form):
        return form
    # Constructors unwrap an existing form's value. Keep the original form as
    # a semantic operand so Diff and Replace still see it after promotion.
    value = _cpp._ScaleCoefficient(form, ngsolve.CF(1))
    if isinstance(form, _CPP_DoubleForm):
        return as_doubleform(value, p=0, q=0, dim=dim)
    return as_scalarfield(value, dim=dim)


def _resolve_form_dimensions(left, right):
    dim = _common_form_dimension(left, right)
    return _with_scalar_dimension(left, dim), _with_scalar_dimension(right, dim)


def _scalar_as_doubleform(form, dim):
    """Change scalar metadata while keeping a wrapped scalar as an operand."""
    if isinstance(form, _CPP_DoubleForm):
        return form
    if isinstance(form, _CPP_TensorField):
        form = _cpp._ScaleCoefficient(form, ngsolve.CF(1))
    return DoubleForm(form, p=0, q=0, dim=dim)


def _validate_manifold_form(M, form, vb=ngsolve.VOL):
    if not isinstance(M, _CPP_RiemannianManifold):
        raise TypeError("expected a non-null RiemannianManifold")
    n = _vb_dimension(M, vb)
    if n < 0:
        raise ValueError("invalid manifold codimension")
    dim = _infer_dim(form)
    unknown_dimension = dim == 0 and (
        _is_scalarfield_like(form) or is_formal_zero(form)
    )
    if dim is not None and dim != M.dim and not unknown_dimension:
        raise ValueError("form dimension does not match manifold dimension")
    return n


def _tensorfield_covariance(tf):
    return getattr(tf, "covariant_indices", "")


def _is_doubleform_like(obj):
    if isinstance(obj, (DoubleForm, _CPP_DoubleForm)):
        return True
    if isinstance(obj, _CPP_KForm):
        return False
    if isinstance(obj, _CPP_TensorField):
        return _tensorfield_covariance(obj) == "11"
    return False


def _is_scalarfield_like(obj):
    return isinstance(obj, ngsolve.CoefficientFunction) and len(obj.dims) == 0


def _is_raw_scalar_coefficient(obj):
    return _is_scalarfield_like(obj) and not isinstance(obj, _CPP_TensorField)


def _require_scalar(other, name, op):
    if not (isinstance(other, numbers.Number) or _is_scalarfield_like(other)):
        raise TypeError(
            f"{name} '{op}' only supports scalar operands. "
            "Use dg.Wedge(...) for exterior products, or an explicit InnerProduct."
        )


def _scale_form(form, scalar, divide=False):
    _require_scalar(scalar, type(form).__name__, "/" if divide else "*")
    dim = (
        _common_form_dimension(form, scalar)
        if isinstance(scalar, (_CPP_KForm, _CPP_DoubleForm))
        else int(form.dim_space)
    )
    form = _with_scalar_dimension(form, dim)
    native_real = not divide and isinstance(scalar, numbers.Real)
    if native_real:
        result = (
            _cpp._ScaleDoubleFormConstant(form, float(scalar))
            if isinstance(form, _CPP_DoubleForm)
            else _cpp._ScaleKFormConstant(form, float(scalar))
        )
    else:
        factor = (
            scalar
            if isinstance(scalar, ngsolve.CoefficientFunction)
            else ngsolve.CF(scalar)
        )
        if divide:
            factor = 1 / factor
        result = (
            _cpp._ScaleDoubleForm(form, factor)
            if isinstance(form, _CPP_DoubleForm)
            else _cpp._ScaleKForm(form, factor)
        )
    if isinstance(form, _CPP_DoubleForm):
        return as_doubleform(result, p=form.degree_left, q=form.degree_right, dim=dim)
    if result.dim_space != dim:
        return as_kform(result, k=form.degree, dim=dim)
    return form._wrap(result)


def _as_doubleform_like(obj, *, dim=None):
    if isinstance(obj, (DoubleForm, _CPP_DoubleForm)):
        return obj
    if (
        isinstance(obj, _CPP_TensorField)
        and not isinstance(obj, _CPP_KForm)
        and _tensorfield_covariance(obj) == "11"
    ):
        inferred = _infer_dim(obj)
        if dim is None:
            dim = inferred
        elif inferred is not None and dim != inferred:
            raise ValueError(
                "Wedge: tensor dimension does not match requested dimension"
            )
        if dim is None:
            raise TypeError(
                "Wedge: dim must be provided or inferable for covariant (2,0) tensor"
            )
        return DoubleForm(obj, p=1, q=1, dim=dim)
    raise TypeError(
        "Wedge: expected DoubleForm or covariant (2,0) TensorField, but received type {}".format(
            type(obj)
        )
    )


def _doubleform_operand(M, phi, operation):
    """Resolve only unambiguous double-form grades at the public boundary."""
    _validate_manifold_form(M, phi)
    if isinstance(phi, FormalZeroDoubleForm):
        return _with_scalar_dimension(phi, M.dim)
    if isinstance(phi, _CPP_DoubleForm):
        return _with_scalar_dimension(phi, M.dim)
    if isinstance(phi, FormalZeroKForm) and phi.degree == 0:
        return FormalZeroDoubleForm(0, 0, M.dim, reason=operation)
    if _is_scalarfield_like(phi):
        return _scalar_as_doubleform(phi, M.dim)
    if isinstance(phi, _CPP_TensorField) and phi.covariant_indices == "11":
        value = _cpp._ScaleCoefficient(phi, ngsolve.CF(1))
        return as_doubleform(value, p=1, q=1, dim=M.dim)
    raise TypeError(
        f"{operation}: expected a DoubleForm, scalar coefficient, or covariant (1,1) tensor"
    )


def _vb_dimension(M, vb):
    if vb == ngsolve.VOL:
        return M.dim
    if vb == ngsolve.BND:
        return M.dim - 1
    if vb == ngsolve.BBND:
        return M.dim - 2
    raise ValueError("vb must be VOL, BND, or BBND")


def _parse_slot(slot):
    if isinstance(slot, str):
        s = slot.lower()
        if s == "left":
            return 0
        if s == "right":
            return 1
        if s in ("both", "-1"):
            return -1
    if isinstance(slot, numbers.Integral):
        val = int(slot)
        if val in (-1, 0, 1):
            return val
    raise ValueError("slot must be -1/0/1 or 'left'/'right'/'both'")


def _parse_proj_mode(mode):
    if isinstance(mode, str):
        s = mode.lower()
        if s in ("f", "tangent", "tan", "1"):
            return 1
        if s in ("n", "normal", "2"):
            return 2
        if s in ("e", "edge", "3"):
            return 3
        if s in ("m", "conormal", "4"):
            return 4
        if s in ("none", "0"):
            return 0
        raise ValueError(
            "ProjectDoubleForm: mode must be 'F'/'tangent', 'n'/'normal', 'E'/'edge', 'm'/'conormal', or 'none'"
        )
    if isinstance(mode, numbers.Integral):
        if int(mode) in (0, 1, 2, 3, 4):
            return int(mode)
        raise ValueError(
            "ProjectDoubleForm: mode must be 0 (none), 1 (F/tangent), 2 (n/normal), 3 (E/edge), or 4 (m/conormal)"
        )
    raise ValueError("ProjectDoubleForm: mode must be string or int")


def _projected_doubleform_degrees(p, q, left_mode, right_mode):
    p_out = int(p)
    q_out = int(q)
    if left_mode in (2, 4):
        p_out -= 1
    if right_mode in (2, 4):
        q_out -= 1
    return p_out, q_out


def _zero_tensor_cf(rank, dim):
    if rank < 0:
        raise ValueError("rank must be non-negative")
    if rank == 0:
        return 0
    dims = tuple(int(dim) for _ in range(rank))
    return ngsolve.ZeroCF(dims)


def _validate_materialized_zero_shape(rank, dim, name):
    if rank > _MAX_CONCRETE_FORM_RANK:
        raise ValueError(
            f"cannot materialize {name} above the supported concrete rank "
            f"{_MAX_CONCRETE_FORM_RANK}"
        )
    if not (1 <= dim <= _MAX_SPACE_DIM or (rank == 0 and dim == 0)):
        raise ValueError(f"cannot materialize {name} with dim {dim}")


def _star_requires_formal(a, n, slot_id, *, double=False):
    if isinstance(a, FormalZeroDoubleForm) or isinstance(a, FormalZeroKForm):
        return True

    if double or isinstance(a, (DoubleForm, _CPP_DoubleForm)):
        degs = _doubleform_degrees(a)
        if degs is None:
            return False
        p, q, _ = degs
        if slot_id == -1:
            return p > n or q > n
        if slot_id == 0:
            return p > n
        return q > n

    deg = _kform_degree(a)
    if deg is None:
        return False
    return deg[0] > n


def _doubleform_degrees(obj):
    if isinstance(obj, FormalZeroDoubleForm):
        return obj.degree_left, obj.degree_right, obj.dim_space
    if isinstance(obj, (DoubleForm, _CPP_DoubleForm)):
        return int(obj.degree_left), int(obj.degree_right), int(obj.dim_space)
    if _is_scalarfield_like(obj):
        dim = _infer_dim(obj)
        return 0, 0, int(dim or 0)
    return None


def _is_zero_doubleform_like(obj):
    if isinstance(obj, FormalZeroDoubleForm):
        return True
    if isinstance(obj, (DoubleForm, _CPP_DoubleForm)):
        return bool(getattr(obj, "is_zero", False))
    return False


def _raise_doubleform_degree_error(op):
    raise TypeError(
        f"cannot {op} double-forms of different left/right degree or dimension"
    )


def _zero_neutral_doubleform_result(left, right, op):
    _common_form_dimension(left, right)
    if _same_doubleform_degree(left, right):
        return None
    if not (_is_zero_doubleform_like(left) or _is_zero_doubleform_like(right)):
        _raise_doubleform_degree_error(op)

    if _is_zero_doubleform_like(left) and _is_zero_doubleform_like(right):
        return left
    if op == "add":
        return right if _is_zero_doubleform_like(left) else left
    if op == "subtract":
        return -right if _is_zero_doubleform_like(left) else left
    raise ValueError("unsupported double-form operation")


def _kform_degree(obj):
    if isinstance(obj, FormalZeroKForm):
        return int(obj.degree), int(obj.dim_space)
    if isinstance(
        obj, (ScalarField, OneForm, TwoForm, ThreeForm, GenericKForm, _CPP_KForm)
    ):
        return int(obj.degree), int(obj.dim_space)
    if _is_scalarfield_like(obj):
        dim = _infer_dim(obj)
        return 0, int(dim or 0)
    return None


def _same_kform_degree(a, b):
    da = _kform_degree(a)
    db = _kform_degree(b)
    if da is None or db is None:
        return False
    return da[0] == db[0] and da[1] == db[1]


def _same_doubleform_degree(a, b):
    da = _doubleform_degrees(a)
    db = _doubleform_degrees(b)
    if da is None or db is None:
        return False
    return da == db


def _can_preserve_11_doubleform_refinement(double_form, tensor):
    """A covariant matrix is intrinsically a (1,1) double form."""
    return (
        int(double_form.degree_left) == 1
        and int(double_form.degree_right) == 1
        and isinstance(tensor, _CPP_TensorField)
        and not isinstance(tensor, _CPP_KForm)
        and _tensorfield_covariance(tensor) == "11"
        and tuple(tensor.dims) == tuple(double_form.dims)
    )


# ---------------- KForm factory + isinstance ----------------


class _KFormMeta(type):
    def __instancecheck__(cls, obj):
        # All pybind forms (ScalarField/OneForm/...) are subclasses of _CPP_KForm.
        return isinstance(obj, _CPP_KForm)


class KForm(metaclass=_KFormMeta):
    """
    Public Python 'KForm' wrapper/factory.

    - `isinstance(x, dg.KForm)` is True for any pybind k-form (including wrappers).
    - Calling `dg.KForm(cf, k=..., dim=...)` returns a typed wrapper instance.
    """

    def __new__(cls, cf, k, dim=None):
        return as_kform(cf, k=k, dim=dim)

    @staticmethod
    def from_independent(components, *, k, dim):
        """Construct an alternating k-form from its independent components.

        Give the components in lexicographic order of increasing index
        tuples. For a 2-form in 3D, this is (01, 02, 12). A scalar is
        accepted when there is exactly one independent component.
        """
        k = _integer(k, "k")
        dim = _integer(dim, "dim")
        if isinstance(components, (tuple, list)):
            if not components:
                raise ValueError("independent form components must not be empty")
            if not all(
                isinstance(component, numbers.Number) or _is_scalarfield_like(component)
                for component in components
            ):
                raise TypeError("independent form components must be scalar")
            components = components[0] if len(components) == 1 else tuple(components)
        if not isinstance(components, ngsolve.CoefficientFunction):
            components = ngsolve.CF(components)
        return _cpp._KFormFromIndependent(components, k, dim)


def _sum_coefficients(left, right, subtract=False):
    left = left if isinstance(left, ngsolve.CoefficientFunction) else ngsolve.CF(left)
    right = (
        right if isinstance(right, ngsolve.CoefficientFunction) else ngsolve.CF(right)
    )
    if subtract:
        right = _cpp._ScaleCoefficient(right, ngsolve.CF(-1))
    return _cpp._SumCoefficients(left, right)


class _KFormOperations:
    """Shared arithmetic keeps the semantic operands in the value graph."""

    def _wrap(self, cf):
        result = (
            cf
            if (
                isinstance(cf, _CPP_KForm)
                and cf.degree == self.degree
                and cf.dim_space == self.dim_space
            )
            else as_kform(cf, k=self.degree, dim=self.dim_space)
        )
        if isinstance(self, _KFormOperations) and not isinstance(
            result, _KFormOperations
        ):
            if type(self) is ScalarField:
                return ScalarField(result, dim=self.dim_space)
            if type(self) is OneForm:
                return OneForm(result)
            if type(self) is TwoForm:
                return TwoForm(result, dim=self.dim_space)
            if type(self) is ThreeForm:
                return ThreeForm(result, dim=self.dim_space)
            if type(self) is GenericKForm:
                return GenericKForm(result, k=self.degree, dim=self.dim_space)
        return result

    def _add(self, other, subtract=False):
        self, other = _resolve_form_dimensions(self, other)
        if is_formal_zero_kform(other):
            if not _same_kform_degree(self, other):
                raise TypeError(
                    "cannot add/subtract k-forms of different degree/dimension"
                )
            return self
        if is_formal_zero_doubleform(other):
            if self.degree != 0 or not _same_doubleform_degree(self, other):
                raise TypeError(
                    "cannot add/subtract forms of different degree/dimension"
                )
            return _scalar_as_doubleform(self, self.dim_space)
        if self.degree == 0 and isinstance(other, _CPP_DoubleForm):
            neutral = _zero_neutral_doubleform_result(
                self, other, "subtract" if subtract else "add"
            )
            if neutral is not None:
                return neutral
            return as_doubleform(
                _sum_coefficients(self, other, subtract=subtract),
                p=0,
                q=0,
                dim=_common_form_dimension(self, other),
            )
        if isinstance(other, _CPP_TensorField) and not isinstance(other, _CPP_KForm):
            if _tensorfield_covariance(other) != _tensorfield_covariance(self) or tuple(
                other.dims
            ) != tuple(self.dims):
                raise TypeError(
                    "cannot add/subtract tensor fields with different variance or shape"
                )
            # Adding an arbitrary tensor loses the form's proven alternation.
            return as_tensorfield(
                _sum_coefficients(self, other, subtract=subtract),
                covariant_indices=_tensorfield_covariance(self),
            )
        if isinstance(other, _CPP_KForm) and self.degree != other.degree:
            raise TypeError("cannot add/subtract k-forms of different degree")
        if isinstance(other, _CPP_KForm):
            return self._wrap(_cpp._AddKForms(self, other, subtract=subtract))
        return self._wrap(_sum_coefficients(self, other, subtract=subtract))

    def __add__(self, other):
        return self._add(other)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self._add(other, subtract=True)

    def __rsub__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        left = (
            other
            if isinstance(other, ngsolve.CoefficientFunction)
            else ngsolve.CF(other)
        )
        return self._wrap(_sum_coefficients(left, self, subtract=True))

    def __neg__(self):
        return _scale_form(self, -1)

    def __mul__(self, other):
        return _scale_form(self, other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return _scale_form(self, other, divide=True)

    def wedge(self, other):
        return Wedge(self, other)

    def d(self):
        return d(self)

    def star(self, M, vb=ngsolve.VOL):
        return star(self, M, vb=vb)

    def inv_star(self, M, vb=ngsolve.VOL):
        return inv_star(self, M, vb=vb)


class _SpecializedKFormMeta(type(_CPP_KForm)):
    def __instancecheck__(cls, obj):
        return isinstance(obj, cls._native_kform_type)


class ScalarField(_KFormOperations, _CPP_ScalarField, metaclass=_SpecializedKFormMeta):
    _native_kform_type = _CPP_ScalarField

    def __init__(self, cf, *, dim=-1):
        _CPP_ScalarField.__init__(self, cf, dim=_integer(dim, "dim"))

    def __mul__(self, other):
        if not isinstance(other, (numbers.Number, ngsolve.CoefficientFunction)):
            return ngsolve.CoefficientFunction.__mul__(self, other)
        if isinstance(other, (_CPP_KForm, _CPP_DoubleForm)):
            return _scale_form(other, self)
        if isinstance(other, _CPP_TensorField):
            _common_form_dimension(self, other)
            result = ngsolve.CoefficientFunction.__mul__(self, other)
            return as_tensorfield(
                result.Reshape(tuple(other.dims)),
                covariant_indices=other.covariant_indices,
            )
        if isinstance(other, ngsolve.CoefficientFunction) and not _is_scalarfield_like(
            other
        ):
            return ngsolve.CoefficientFunction.__mul__(self, other)
        return _scale_form(self, other)


def _compact_coefficient_from_tuple(components, *, k, dim):
    if dim == -1:
        count = len(components)
        for ambient in range(k, _MAX_SPACE_DIM + 1):
            if math.comb(ambient, k) == count:
                dim = ambient
                break
        else:
            raise ValueError(f"cannot infer dim for a {k}-form with {count} components")
    return KForm.from_independent(components, k=k, dim=dim).coef


class OneForm(_KFormOperations, _CPP_OneForm, metaclass=_SpecializedKFormMeta):
    _native_kform_type = _CPP_OneForm

    def __init__(self, cf):
        if isinstance(cf, tuple):
            if not cf:
                raise ValueError("form component tuple must not be empty")
            cf = ngsolve.CF(cf)
            if not cf.dims:
                cf = cf.Reshape((1,))
        _CPP_OneForm.__init__(self, cf)


class TwoForm(_KFormOperations, _CPP_TwoForm, metaclass=_SpecializedKFormMeta):
    _native_kform_type = _CPP_TwoForm

    def __init__(self, cf, *, dim=-1):
        dim = _integer(dim, "dim")
        if isinstance(cf, tuple):
            cf = _compact_coefficient_from_tuple(cf, k=2, dim=dim)
        _CPP_TwoForm.__init__(self, cf, dim=dim)


class ThreeForm(_KFormOperations, _CPP_ThreeForm, metaclass=_SpecializedKFormMeta):
    _native_kform_type = _CPP_ThreeForm

    def __init__(self, cf, *, dim=-1):
        dim = _integer(dim, "dim")
        if isinstance(cf, tuple):
            cf = _compact_coefficient_from_tuple(cf, k=3, dim=dim)
        _CPP_ThreeForm.__init__(self, cf, dim=dim)


class GenericKForm(_KFormOperations, _CPP_KForm):
    def __init__(self, cf, *, k, dim):
        _CPP_KForm.__init__(self, cf, k=_integer(k, "k"), dim=_integer(dim, "dim"))


def _install_operation_surface(target, source, names):
    """Install one audited Python operation surface on a native pybind type."""
    for name in names:
        setattr(target, name, source.__dict__[name])


# Native C++ operations return one of the registered pybind K-form classes.
# Give those values the public arithmetic surface so valid results can cross
# the binding exactly once. Python wrapper receivers retain their historical
# exact result type through _KFormOperations._wrap.
_KFORM_OPERATION_SURFACE = (
    "_wrap",
    "_add",
    "__add__",
    "__radd__",
    "__sub__",
    "__rsub__",
    "__neg__",
    "__mul__",
    "__rmul__",
    "__truediv__",
    "wedge",
    "d",
    "star",
    "inv_star",
)
_install_operation_surface(_CPP_KForm, _KFormOperations, _KFORM_OPERATION_SURFACE)

# Degree-zero forms are also ordinary scalar coefficient functions. Preserve
# their generic multiplication with tensors and integration symbols while the
# shared reverse-multiplication method still routes real literals through the
# native constant-scaling fast path.
setattr(_CPP_ScalarField, "__mul__", ScalarField.__dict__["__mul__"])


class _DoubleFormMeta(type(_CPP_DoubleForm)):
    def __instancecheck__(cls, obj):
        return isinstance(obj, _CPP_DoubleForm)


class DoubleForm(_CPP_DoubleForm, metaclass=_DoubleFormMeta):
    def __init__(self, cf, *, p, q, dim):
        _CPP_DoubleForm.__init__(
            self, cf, p=_integer(p, "p"), q=_integer(q, "q"), dim=_integer(dim, "dim")
        )

    def _wrap(self, cf):
        result = as_doubleform(
            cf,
            p=self.degree_left,
            q=self.degree_right,
            dim=self.dim_space,
        )
        if type(self) is DoubleForm and type(result) is _CPP_DoubleForm:
            return DoubleForm(
                result,
                p=self.degree_left,
                q=self.degree_right,
                dim=self.dim_space,
            )
        return result

    def _is_overflow_zero_degree(self):
        return self.degree_left > self.dim_space or self.degree_right > self.dim_space

    def _formal_zero(self, *, reason):
        return FormalZeroDoubleForm(
            self.degree_left,
            self.degree_right,
            self.dim_space,
            reason=reason,
        )

    def _can_add_scalar(self, other):
        if isinstance(other, numbers.Number):
            return self.degree_left == 0 and self.degree_right == 0
        if not _is_scalarfield_like(other):
            return False
        if self.degree_left != 0 or self.degree_right != 0:
            return False
        if _is_raw_scalar_coefficient(other):
            return True
        other_dim = _infer_dim(other)
        return other_dim is None or other_dim == self.dim_space

    def _add(self, other, subtract=False):
        self, other = _resolve_form_dimensions(self, other)
        neutral_op = "subtract" if subtract else "add"
        reason = "sub" if subtract else "add"
        if is_formal_zero_doubleform(other):
            neutral = _zero_neutral_doubleform_result(self, other, neutral_op)
            if neutral is not None:
                return neutral
            return (
                self._formal_zero(reason=reason)
                if self._is_overflow_zero_degree()
                else self
            )
        if self._can_add_scalar(other):
            return self._wrap(_sum_coefficients(self, other, subtract=subtract))
        other_degrees = _doubleform_degrees(other)
        if other_degrees is not None:
            neutral = _zero_neutral_doubleform_result(self, other, neutral_op)
            if neutral is not None:
                return neutral
            if self._is_overflow_zero_degree():
                return self._formal_zero(reason=reason)
            if isinstance(other, _CPP_DoubleForm):
                return self._wrap(_cpp._AddDoubleForms(self, other, subtract=subtract))
            return self._wrap(_sum_coefficients(self, other, subtract=subtract))

        if isinstance(other, _CPP_TensorField):
            covariance = "1" * (self.degree_left + self.degree_right)
            if _tensorfield_covariance(other) != covariance:
                raise TypeError(
                    "cannot add/subtract double forms and tensor fields "
                    "with different variance"
                )
            if tuple(other.dims) != tuple(self.dims):
                raise TypeError("tensor field shapes must match")

            if _can_preserve_11_doubleform_refinement(self, other):
                return self._wrap(_sum_coefficients(self, other, subtract=subtract))

            # An arbitrary typed tensor does not carry a proof of separate
            # alternation in the two double-form blocks. Keep the sum typed,
            # but deliberately discard the stronger DoubleForm refinement.
            return as_tensorfield(
                _sum_coefficients(self, other, subtract=subtract),
                covariant_indices=covariance,
            )

        if isinstance(other, numbers.Number) or _is_scalarfield_like(other):
            raise TypeError("cannot add/subtract a scalar and a non-scalar double form")

        if isinstance(other, ngsolve.CoefficientFunction):
            if tuple(other.dims) != tuple(self.dims):
                raise TypeError("double-form coefficient shapes must match")
            # Raw coefficient functions intentionally remain the untyped
            # compatibility escape hatch and inherit this double-form's
            # semantic metadata.
            return self._wrap(_sum_coefficients(self, other, subtract=subtract))

        raise TypeError(f"unsupported double-form operand {type(other)!r}")

    def __add__(self, other):
        return self._add(other)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self._add(other, subtract=True)

    def __rsub__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        if self._can_add_scalar(other):
            return self._wrap(_sum_coefficients(other, self, subtract=True))
        return NotImplemented

    def __neg__(self):
        if self._is_overflow_zero_degree():
            return self._formal_zero(reason="neg")
        return _scale_form(self, -1)

    def __mul__(self, other):
        return _scale_form(self, other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return _scale_form(self, other, divide=True)

    def wedge(self, other):
        return Wedge(self, other)

    def star(self, M, vb=ngsolve.VOL, slot="both"):
        return star(self, M, vb=vb, slot=slot)

    def inv_star(self, M, vb=ngsolve.VOL, slot="both"):
        return inv_star(self, M, vb=vb, slot=slot)

    @property
    def trans(self):
        out = _CPP_DoubleForm.trans.__get__(self)
        return as_doubleform(out)

    def __pow__(self, power):
        return WedgePower(self, power)


# Native C++ operations return the registered pybind base type, not the Python
# subclass above. Give those values the same public operation surface so they
# can be returned directly without an otherwise redundant native re-wrapper.
_DOUBLE_FORM_OPERATION_SURFACE = (
    "_wrap",
    "_is_overflow_zero_degree",
    "_formal_zero",
    "_can_add_scalar",
    "_add",
    "__add__",
    "__radd__",
    "__sub__",
    "__rsub__",
    "__neg__",
    "__mul__",
    "__rmul__",
    "__truediv__",
    "wedge",
    "star",
    "inv_star",
    "__pow__",
)
_install_operation_surface(_CPP_DoubleForm, DoubleForm, _DOUBLE_FORM_OPERATION_SURFACE)


class FormalZeroBase:
    is_formal_zero = True

    def __init__(self, *, reason=None):
        self.reason = reason

    def __truediv__(self, other):
        _require_scalar(other, type(self).__name__, "/")
        _common_form_dimension(self, other)
        if isinstance(other, numbers.Number) and other == 0:
            raise ZeroDivisionError("cannot divide a formal zero by zero")
        return self

    def __repr__(self):
        attrs = []
        for key in ("degree", "degree_left", "degree_right", "dim_space", "reason"):
            if hasattr(self, key):
                attrs.append(f"{key}={getattr(self, key)!r}")
        return f"{self.__class__.__name__}({', '.join(attrs)})"


class FormalZeroKForm(FormalZeroBase):
    def __init__(self, k, dim, *, reason=None):
        super().__init__(reason=reason)
        self.degree = _integer(k, "k")
        self.dim_space = _integer(dim, "dim")

    def __add__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        if is_formal_zero_kform(other):
            if not _same_kform_degree(self, other):
                raise TypeError("cannot add k-forms of different degree/dimension")
            return self
        if _kform_degree(other) is not None:
            if not _same_kform_degree(self, other):
                raise TypeError("cannot add k-forms of different degree/dimension")
            return other
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        if is_formal_zero_kform(other):
            if not _same_kform_degree(self, other):
                raise TypeError("cannot subtract k-forms of different degree/dimension")
            return self
        if _kform_degree(other) is not None:
            if not _same_kform_degree(self, other):
                raise TypeError("cannot subtract k-forms of different degree/dimension")
            return (-1) * other
        return NotImplemented

    def __rsub__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        if _kform_degree(other) is not None:
            if not _same_kform_degree(self, other):
                raise TypeError("cannot subtract k-forms of different degree/dimension")
            return other
        return NotImplemented

    def __mul__(self, other):
        _require_scalar(other, type(self).__name__, "*")
        _common_form_dimension(self, other)
        return self

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return self

    def InnerProduct(self, other):
        _validate_inner_product_compatibility(self, other, forms=False)
        return ngsolve.CF(0)

    def Norm(self):
        return ngsolve.CF(0)


class FormalZeroDoubleForm(FormalZeroBase):
    def __init__(self, p, q, dim, *, reason=None):
        super().__init__(reason=reason)
        self.degree_left = _integer(p, "p")
        self.degree_right = _integer(q, "q")
        self.dim_space = _integer(dim, "dim")

    def __add__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        if is_formal_zero_doubleform(other):
            neutral = _zero_neutral_doubleform_result(self, other, "add")
            if neutral is not None:
                return neutral
            return self
        if _doubleform_degrees(other) is not None:
            neutral = _zero_neutral_doubleform_result(self, other, "add")
            if neutral is not None:
                return neutral
            return other
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        if is_formal_zero_doubleform(other):
            neutral = _zero_neutral_doubleform_result(self, other, "subtract")
            if neutral is not None:
                return neutral
            return self
        if _doubleform_degrees(other) is not None:
            neutral = _zero_neutral_doubleform_result(self, other, "subtract")
            if neutral is not None:
                return neutral
            return (-1) * other
        return NotImplemented

    def __rsub__(self, other):
        self, other = _resolve_form_dimensions(self, other)
        if _doubleform_degrees(other) is not None:
            neutral = _zero_neutral_doubleform_result(other, self, "subtract")
            if neutral is not None:
                return neutral
            return other
        return NotImplemented

    def __mul__(self, other):
        _require_scalar(other, type(self).__name__, "*")
        _common_form_dimension(self, other)
        return self

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return self

    def InnerProduct(self, other):
        _validate_inner_product_compatibility(self, other, forms=True)
        return ngsolve.CF(0)

    def Norm(self):
        return ngsolve.CF(0)

    @property
    def trans(self):
        return FormalZeroDoubleForm(
            self.degree_right,
            self.degree_left,
            self.dim_space,
            reason="trans",
        )


# ---------------- as_* functions ----------------


def as_scalarfield(cf, *, dim=-1):
    if dim is None or dim == -1:
        dim = _infer_dim(cf) or 0
    return as_kform(cf, k=0, dim=dim)


def as_oneform(cf):
    return as_kform(cf, k=1)


def as_twoform(cf, *, dim):
    return as_kform(cf, k=2, dim=dim)


def as_threeform(cf, *, dim):
    return as_kform(cf, k=3, dim=dim)


def as_kform(cf, *, k, dim=None):
    k = _integer(k, "k")
    if isinstance(cf, tuple):
        cf = ngsolve.CF(cf)
        if k == 1 and not cf.dims:
            cf = cf.Reshape((1,))
    if dim is None or dim == -1:
        dim = _infer_dim(cf)
    if dim is None:
        if k != 0:
            raise TypeError("as_kform: dim must be provided or inferable")
        dim = 0
    dim = _integer(dim, "dim")
    if isinstance(cf, _CPP_KForm) and cf.degree == k and cf.dim_space == dim:
        return cf
    if k == 0:
        return ScalarField(cf, dim=dim)
    if k == 1:
        out = OneForm(cf)
        if out.dim_space != dim:
            # Preserve the authoritative native mismatch diagnostic on the
            # exceptional path without double-wrapping valid one-forms.
            _CPP_KForm(cf, k=k, dim=dim)
        return out
    if k == 2:
        return TwoForm(cf, dim=dim)
    if k == 3:
        return ThreeForm(cf, dim=dim)
    return GenericKForm(cf, k=k, dim=dim)


def as_doubleform(cf, *, p=None, q=None, dim=None):
    if p is None:
        p = getattr(cf, "degree_left", None)
    if q is None:
        q = getattr(cf, "degree_right", None)
    if p is None or q is None:
        raise TypeError("as_doubleform: p and q must be provided or inferable")
    p, q = _integer(p, "p"), _integer(q, "q")
    if dim is None:
        dim = _infer_dim(cf)
    if dim is None:
        raise TypeError("as_doubleform: dim must be provided or inferable")
    dim = _integer(dim, "dim")
    if (
        isinstance(cf, _CPP_DoubleForm)
        and cf.degree_left == p
        and cf.degree_right == q
        and cf.dim_space == dim
    ):
        return cf
    return DoubleForm(cf, p=p, q=q, dim=dim)


def is_formal_zero(obj):
    return bool(getattr(obj, "is_formal_zero", False))


def is_formal_zero_kform(obj):
    return isinstance(obj, FormalZeroKForm)


def is_formal_zero_doubleform(obj):
    return isinstance(obj, FormalZeroDoubleForm)


def materialize_zero(obj):
    if isinstance(obj, FormalZeroKForm):
        if obj.degree < 0:
            raise ValueError("cannot materialize FormalZeroKForm with negative degree")
        _validate_materialized_zero_shape(obj.degree, obj.dim_space, "FormalZeroKForm")
        return as_kform(
            _zero_tensor_cf(obj.degree, obj.dim_space), k=obj.degree, dim=obj.dim_space
        )
    if isinstance(obj, FormalZeroDoubleForm):
        if obj.degree_left < 0 or obj.degree_right < 0:
            raise ValueError(
                "cannot materialize FormalZeroDoubleForm with negative degree"
            )
        rank = obj.degree_left + obj.degree_right
        _validate_materialized_zero_shape(rank, obj.dim_space, "FormalZeroDoubleForm")
        return as_doubleform(
            _zero_tensor_cf(rank, obj.dim_space),
            p=obj.degree_left,
            q=obj.degree_right,
            dim=obj.dim_space,
        )
    return obj


def _contract_slot_formal(M, tf, vf, slot="left"):
    _validate_manifold_form(M, tf)
    vf = as_vectorfield(vf)
    _validate_manifold_form(M, vf)
    slot_id = _parse_slot(slot)
    if slot_id not in (0, 1):
        raise ValueError("ContractSlot: slot must be 'left' or 'right'")

    if isinstance(tf, FormalZeroDoubleForm):
        p = tf.degree_left - (1 if slot_id == 0 else 0)
        q = tf.degree_right - (1 if slot_id == 1 else 0)
        return FormalZeroDoubleForm(p, q, tf.dim_space, reason="ContractSlot")

    if not isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        raise TypeError(
            "ContractSlot expects a DoubleForm, but received type {}".format(type(tf))
        )

    if (slot_id == 0 and tf.degree_left == 0) or (
        slot_id == 1 and tf.degree_right == 0
    ):
        return FormalZeroDoubleForm(
            tf.degree_left - (1 if slot_id == 0 else 0),
            tf.degree_right - (1 if slot_id == 1 else 0),
            tf.dim_space,
            reason="ContractSlot",
        )

    vf_wrapped = as_vectorfield(vf)
    out = _CPP_RiemannianManifold.ContractSlot(M, tf, vf_wrapped, slot_id)
    return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)


def _project_doubleform_formal(
    M,
    tf,
    left="none",
    right="none",
    normal=None,
    conormal=None,
    project_remaining=True,
):
    _validate_manifold_form(M, tf)
    for vector in (normal, conormal):
        if vector is not None:
            _validate_manifold_form(M, as_vectorfield(vector))
    left_mode = _parse_proj_mode(left)
    right_mode = _parse_proj_mode(right)

    if isinstance(tf, FormalZeroDoubleForm):
        p_out, q_out = _projected_doubleform_degrees(
            tf.degree_left, tf.degree_right, left_mode, right_mode
        )
        return FormalZeroDoubleForm(
            p_out, q_out, tf.dim_space, reason="ProjectDoubleForm"
        )

    if isinstance(tf, (ScalarField, _CPP_ScalarField)):
        p_out, q_out = _projected_doubleform_degrees(0, 0, left_mode, right_mode)
        if left_mode in (2, 4) or right_mode in (2, 4):
            return FormalZeroDoubleForm(p_out, q_out, M.dim, reason="ProjectDoubleForm")
        return as_scalarfield(tf, dim=M.dim)

    if not isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        raise TypeError(
            "ProjectDoubleForm expects a DoubleForm, but received type {}".format(
                type(tf)
            )
        )

    p_out, q_out = _projected_doubleform_degrees(
        tf.degree_left, tf.degree_right, left_mode, right_mode
    )
    if (left_mode in (2, 4) and tf.degree_left == 0) or (
        right_mode in (2, 4) and tf.degree_right == 0
    ):
        return FormalZeroDoubleForm(
            p_out, q_out, tf.dim_space, reason="ProjectDoubleForm"
        )

    if tf.degree_left == 0 and tf.degree_right == 0:
        # Tangential projection has no indices to act on. In particular,
        # a scalar at a 2D corner needs no edge-tangent projector.
        return _with_scalar_dimension(tf, M.dim)

    out = _CPP_RiemannianManifold.ProjectDoubleForm(
        M, tf, left, right, normal, conormal, project_remaining
    )
    return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)


def _hodge_formal(a, M, vb, double, slot, *, inverse):
    slot_id = _parse_slot(slot)
    n = _validate_manifold_form(M, a, vb)
    a = _with_scalar_dimension(a, M.dim)
    reason = "inv_star" if inverse else "star"
    if is_formal_zero(a) or _star_requires_formal(a, n, slot_id, double=double):
        if isinstance(a, (FormalZeroDoubleForm, _CPP_DoubleForm)) or double:
            degrees = _doubleform_degrees(a)
            if degrees is not None:
                p, q, dim = degrees
                return FormalZeroDoubleForm(
                    p if slot_id == 1 else n - p,
                    q if slot_id == 0 else n - q,
                    dim,
                    reason=reason,
                )
        degrees = _kform_degree(a)
        if degrees is not None:
            k, dim = degrees
            return FormalZeroKForm(n - k, dim, reason=reason)
    operation = inv_star if inverse else star
    return operation(a, M, vb=vb, double=double, slot=slot)


def _star_formal(a, M, vb=ngsolve.VOL, double=False, slot="both"):
    return _hodge_formal(a, M, vb, double, slot, inverse=False)


def _inv_star_formal(a, M, vb=ngsolve.VOL, double=False, slot="both"):
    return _hodge_formal(a, M, vb, double, slot, inverse=True)


def _wedge_formal(a, b):
    dim = _infer_dim(a) or _infer_dim(b)

    if _doubleform_degrees(a) is None and _is_doubleform_like(a):
        a = _as_doubleform_like(a, dim=dim)
    if _doubleform_degrees(b) is None and _is_doubleform_like(b):
        b = _as_doubleform_like(b, dim=dim)

    da = _doubleform_degrees(a)
    db = _doubleform_degrees(b)
    if da is not None and db is not None:
        p1, q1, dim1 = da
        p2, q2, dim2 = db
        dim = _common_form_dimension(a, b)
        if is_formal_zero(a) or is_formal_zero(b):
            return FormalZeroDoubleForm(p1 + p2, q1 + q2, dim, reason="Wedge")
        return Wedge(a, b)

    ka = _kform_degree(a)
    kb = _kform_degree(b)
    if ka is not None and kb is not None:
        k1, dim1 = ka
        k2, dim2 = kb
        dim = _common_form_dimension(a, b)
        if is_formal_zero(a) or is_formal_zero(b):
            return FormalZeroKForm(k1 + k2, dim, reason="Wedge")
        return Wedge(a, b)

    raise TypeError(
        "Wedge expects k-form-like or double-form-like operands, but received {} and {}".format(
            type(a), type(b)
        )
    )


def compare_formal_zero(a, b):
    return is_formal_zero(a) and is_formal_zero(b)


def _inner_product_mode(a, b, forms):
    if not forms:
        return "kform"

    a_df = isinstance(a, (FormalZeroDoubleForm, DoubleForm, _CPP_DoubleForm))
    b_df = isinstance(b, (FormalZeroDoubleForm, DoubleForm, _CPP_DoubleForm))
    a_sf = _is_scalarfield_like(a)
    b_sf = _is_scalarfield_like(b)
    if a_df or b_df or (a_sf and b_sf):
        return "doubleform"
    return "kform"


def _validate_inner_product_compatibility(a, b, *, forms=False):
    mode = _inner_product_mode(a, b, forms)
    if mode == "doubleform":
        da = _doubleform_degrees(a)
        db = _doubleform_degrees(b)
        if da is None or db is None:
            raise TypeError(
                "InnerProduct expects double-form compatible operands when forms=True, but received {} and {}".format(
                    type(a), type(b)
                )
            )
        if da != db:
            raise TypeError(
                "InnerProduct requires matching double-form degrees and dimension, but received {} and {}".format(
                    da, db
                )
            )
        return

    ka = _kform_degree(a)
    kb = _kform_degree(b)
    if ka is None or kb is None:
        if is_formal_zero(a) or is_formal_zero(b):
            raise TypeError(
                "InnerProduct expects form-compatible operands with formal zero input, but received {} and {}".format(
                    type(a), type(b)
                )
            )
        return
    if ka != kb:
        raise TypeError(
            "InnerProduct requires matching form degrees and dimension, but received {} and {}".format(
                ka, kb
            )
        )


def _prepare_inner_product_operands(a, b, *, dim, forms=False):
    a = _with_scalar_dimension(a, dim)
    b = _with_scalar_dimension(b, dim)
    _validate_inner_product_compatibility(a, b, forms=forms)
    if forms and _inner_product_mode(a, b, forms) == "doubleform":
        if _is_scalarfield_like(a):
            a = _scalar_as_doubleform(a, dim)
        if _is_scalarfield_like(b):
            b = _scalar_as_doubleform(b, dim)
    return a, b


def _normalize_trace_sigma_sigma(sigma, *, dim):
    try:
        return _as_doubleform_like(sigma, dim=dim)
    except TypeError:
        return DoubleForm(sigma, p=1, q=1, dim=dim)


def _d_formal(a):
    if isinstance(a, FormalZeroKForm):
        return FormalZeroKForm(a.degree + 1, a.dim_space, reason="d")
    raise TypeError("d expects a FormalZeroKForm, but received type {}".format(type(a)))


def _delta_formal(a, M):
    _validate_manifold_form(M, a)
    if isinstance(a, FormalZeroKForm):
        return FormalZeroKForm(a.degree - 1, a.dim_space, reason="delta")
    raise TypeError(
        "delta expects a FormalZeroKForm, but received type {}".format(type(a))
    )


def _parse_compile_inner(compile_inner):
    if compile_inner is None or compile_inner is False:
        return False
    if isinstance(compile_inner, str) and compile_inner == "graph":
        return True
    raise ValueError("compile_inner must be False, None, or 'graph'")


def _block_derivative_operand(M, tf, vb, operation):
    _validate_manifold_form(M, tf, vb)
    if isinstance(tf, (_CPP_DoubleForm, FormalZeroDoubleForm)):
        return _with_scalar_dimension(tf, M.dim)
    if isinstance(tf, numbers.Number):
        tf = ngsolve.CF(tf)
    if _is_scalarfield_like(tf):
        return _scalar_as_doubleform(tf, M.dim)
    raise TypeError(f"{operation} expects a DoubleForm or scalar coefficient")


def _d_cov_formal(M, tf, slot="left", vb=ngsolve.VOL, *, compile_inner_graph=False):
    _validate_manifold_form(M, tf, vb)
    slot_id = _parse_slot(slot)
    if slot_id not in (0, 1):
        raise ValueError("d_cov: slot must be 'left' or 'right'")

    if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        out = _CPP_RiemannianManifold.d_cov(M, tf, slot, vb, compile_inner_graph)
        return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)

    if isinstance(tf, FormalZeroDoubleForm):
        return FormalZeroDoubleForm(
            tf.degree_left + (1 if slot_id == 0 else 0),
            tf.degree_right + (1 if slot_id == 1 else 0),
            tf.dim_space,
            reason="d_cov",
        )

    raise TypeError("d_cov expects a DoubleForm")


def _delta_cov_formal(M, tf, slot="left", vb=ngsolve.VOL, *, compile_inner_graph=False):
    _validate_manifold_form(M, tf, vb)
    slot_id = _parse_slot(slot)
    if slot_id not in (0, 1):
        raise ValueError("delta_cov: slot must be 'left' or 'right'")

    if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        if (slot_id == 0 and tf.degree_left == 0) or (
            slot_id == 1 and tf.degree_right == 0
        ):
            return FormalZeroDoubleForm(
                tf.degree_left - (1 if slot_id == 0 else 0),
                tf.degree_right - (1 if slot_id == 1 else 0),
                tf.dim_space,
                reason="delta_cov",
            )
        out = _CPP_RiemannianManifold.delta_cov(M, tf, slot, vb, compile_inner_graph)
        return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)

    if isinstance(tf, FormalZeroDoubleForm):
        return FormalZeroDoubleForm(
            tf.degree_left - (1 if slot_id == 0 else 0),
            tf.degree_right - (1 if slot_id == 1 else 0),
            tf.dim_space,
            reason="delta_cov",
        )

    raise TypeError("delta_cov expects a DoubleForm")


def _covdiv_formal(M, tf, slot="left", vb=ngsolve.VOL):
    _validate_manifold_form(M, tf, vb)
    slot_id = _parse_slot(slot)
    if slot_id not in (0, 1):
        raise ValueError("CovDiv: slot must be 'left' or 'right'")

    if isinstance(tf, FormalZeroDoubleForm):
        return _delta_cov_formal(M, tf, slot=slot, vb=vb)
    if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        if (slot_id == 0 and tf.degree_left == 0) or (
            slot_id == 1 and tf.degree_right == 0
        ):
            return FormalZeroDoubleForm(
                tf.degree_left - (1 if slot_id == 0 else 0),
                tf.degree_right - (1 if slot_id == 1 else 0),
                tf.dim_space,
                reason="CovDiv",
            )
        out = _CPP_RiemannianManifold.CovDiv(M, tf, slot, vb)
        return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)
    raise TypeError(
        "CovDiv expects a DoubleForm, but received type {}".format(type(tf))
    )


def _trace_formal(M, tf, vb=None, index1=0, index2=1, l=None):
    _validate_manifold_form(M, tf, ngsolve.VOL if vb is None else vb)
    if l is not None:
        l = _integer(l, "Trace: l")
        if l < 0:
            raise ValueError("Trace: l must be non-negative")
    if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        if index1 != 0 or index2 != 1:
            raise ValueError(
                "Trace only supports the double-form trace convention. Use l for repeated traces"
            )
        if l is None:
            l = 1
        if not isinstance(l, numbers.Integral):
            raise TypeError("Trace: l must be an integer")
        l = int(l)
        p_out = tf.degree_left - l
        q_out = tf.degree_right - l
        if p_out < 0 or q_out < 0:
            return FormalZeroDoubleForm(p_out, q_out, tf.dim_space, reason="Trace")
        if vb is None:
            out = _CPP_RiemannianManifold.Trace(M, tf, l)
        else:
            out = _CPP_RiemannianManifold.Trace(M, tf, l, vb)
        if isinstance(out, _CPP_DoubleForm):
            return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)
        return as_scalarfield(out, dim=M.dim)

    if isinstance(tf, FormalZeroDoubleForm):
        if index1 != 0 or index2 != 1:
            raise ValueError(
                "Trace only supports the double-form trace convention. Use l for repeated traces"
            )
        if l is None:
            l = 1
        if not isinstance(l, numbers.Integral):
            raise TypeError("Trace: l must be an integer")
        l = int(l)
        return FormalZeroDoubleForm(
            tf.degree_left - l,
            tf.degree_right - l,
            tf.dim_space,
            reason="Trace",
        )

    if isinstance(tf, FormalZeroKForm):
        raise TypeError("Trace does not support FormalZeroKForm inputs")

    raise TypeError(
        "Trace expects a FormalZeroDoubleForm, but received type {}".format(type(tf))
    )


def _trace_sigma_formal(M, tf, sigma, vb=ngsolve.VOL):
    _validate_manifold_form(M, tf, vb)
    _validate_manifold_form(M, sigma, vb)
    sigma_df = _normalize_trace_sigma_sigma(sigma, dim=M.dim)

    if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        if tf.degree_left == 0 or tf.degree_right == 0:
            return FormalZeroDoubleForm(
                tf.degree_left - 1,
                tf.degree_right - 1,
                tf.dim_space,
                reason="TraceSigma",
            )
        out = _CPP_RiemannianManifold.TraceSigma(M, tf, sigma_df, vb)
        if isinstance(out, _CPP_DoubleForm):
            return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)
        return as_scalarfield(out, dim=M.dim)

    if isinstance(tf, FormalZeroDoubleForm):
        return FormalZeroDoubleForm(
            tf.degree_left - 1,
            tf.degree_right - 1,
            tf.dim_space,
            reason="TraceSigma",
        )
    raise TypeError(
        "TraceSigma expects a FormalZeroDoubleForm, but received type {}".format(
            type(tf)
        )
    )


def _s_formal(M, tf, vb=None):
    _validate_manifold_form(M, tf, ngsolve.VOL if vb is None else vb)
    if vb is None:
        vb = ngsolve.VOL

    if vb not in (ngsolve.VOL, ngsolve.BND):
        raise ValueError("s: vb must be VOL or BND")

    if isinstance(tf, FormalZeroDoubleForm):
        return FormalZeroDoubleForm(
            tf.degree_left + 1,
            tf.degree_right - 1,
            tf.dim_space,
            reason="s",
        )

    if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
        n = _vb_dimension(M, vb)
        p_out = tf.degree_left + 1
        q_out = tf.degree_right - 1
        if q_out < 0 or p_out > n or q_out > n:
            return FormalZeroDoubleForm(p_out, q_out, tf.dim_space, reason="s")
        out = _CPP_RiemannianManifold.s(M, tf, vb)
        return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)

    raise TypeError(
        "s expects a DoubleForm or FormalZeroDoubleForm, but received type {}".format(
            type(tf)
        )
    )


def _contraction_formal(M, tf, vf, slot=0):
    _validate_manifold_form(M, tf)
    _validate_manifold_form(M, vf)
    if slot is None:
        slot = 0

    tf_is_vector = isinstance(tf, VectorField)
    vf_is_vector = isinstance(vf, VectorField)
    tf_is_zero_kform = isinstance(tf, FormalZeroKForm)
    vf_is_zero_kform = isinstance(vf, FormalZeroKForm)

    if tf_is_vector and isinstance(
        vf, (ScalarField, OneForm, TwoForm, ThreeForm, GenericKForm)
    ):
        k = int(vf.degree)
        if k == 0:
            return FormalZeroKForm(-1, _infer_dim(vf), reason="Contraction")
    if vf_is_vector and isinstance(
        tf, (ScalarField, OneForm, TwoForm, ThreeForm, GenericKForm)
    ):
        k = int(tf.degree)
        if k == 0:
            return FormalZeroKForm(-1, _infer_dim(tf), reason="Contraction")

    if tf_is_vector and vf_is_zero_kform:
        return FormalZeroKForm(vf.degree - 1, vf.dim_space, reason="Contraction")
    if vf_is_vector and tf_is_zero_kform:
        return FormalZeroKForm(tf.degree - 1, tf.dim_space, reason="Contraction")

    raise TypeError(
        "Contraction expects exactly one VectorField and one FormalZeroKForm, but received {} and {}".format(
            type(tf), type(vf)
        )
    )


# ---------------- VectorField / TensorField ----------------


class _TensorFieldOperations:
    """Arithmetic shared by typed non-form tensor fields."""

    def _validate_addend(self, other):
        if isinstance(other, _CPP_TensorField):
            if _tensorfield_covariance(other) != self.covariant_indices:
                raise TypeError(
                    "cannot add/subtract tensor fields with different variance"
                )
            return
        if isinstance(other, numbers.Number) or _is_scalarfield_like(other):
            raise TypeError(
                "cannot add/subtract a scalar and a non-scalar tensor field"
            )
        if isinstance(other, ngsolve.CoefficientFunction):
            if tuple(other.dims) != tuple(self.dims):
                raise TypeError("tensor field shapes must match")
            return
        raise TypeError(f"unsupported tensor-field operand {type(other)!r}")

    def _add(self, other, subtract=False):
        self._validate_addend(other)
        result = _sum_coefficients(self, other, subtract=subtract)
        if isinstance(other, _CPP_DoubleForm) and (
            _can_preserve_11_doubleform_refinement(other, self)
        ):
            return as_doubleform(
                result,
                p=other.degree_left,
                q=other.degree_right,
                dim=other.dim_space,
            )
        return self._wrap(result)

    def __add__(self, other):
        return self._add(other)

    def __radd__(self, other):
        return self._add(other)

    def __sub__(self, other):
        return self._add(other, subtract=True)

    def __rsub__(self, other):
        self._validate_addend(other)
        return self._wrap(_sum_coefficients(other, self, subtract=True))

    def __neg__(self):
        return self._wrap(_cpp._ScaleCoefficient(self, ngsolve.CF(-1)))

    def _scale(self, other, divide=False):
        _require_scalar(other, type(self).__name__, "/" if divide else "*")
        factor = (
            other
            if isinstance(other, ngsolve.CoefficientFunction)
            else ngsolve.CF(other)
        )
        if divide:
            factor = 1 / factor
        return self._wrap(_cpp._ScaleCoefficient(self, factor))

    def __mul__(self, other):
        if isinstance(other, numbers.Number) or _is_scalarfield_like(other):
            return self._scale(other)
        if isinstance(other, _CPP_TensorField):
            left_covariance = self.covariant_indices
            right_covariance = _tensorfield_covariance(other)
            if (
                len(self.dims) == 2
                and len(other.dims) == 2
                and self.dims[1] == other.dims[0]
                and left_covariance[1] != right_covariance[0]
            ):
                result = _cpp._EinsumCoefficient("ab,bc->ac", [self, other])
                return as_tensorfield(
                    result,
                    covariant_indices=left_covariance[0] + right_covariance[1],
                )
            raise TypeError(
                "typed tensor '*' only supports scalar operands or a rank-two "
                "contraction over opposite-variance axes. Use M.InnerProduct(...) "
                "for a metric inner product"
            )
        # Preserve NGSolve's matrix/vector product for explicitly untyped raw
        # coefficients. Its result is intentionally raw because no variance
        # metadata can be inferred. Typed tensor operands remain forbidden.
        if (
            isinstance(other, ngsolve.CoefficientFunction)
            and not isinstance(other, _CPP_TensorField)
            and not _is_scalarfield_like(other)
        ):
            return self.coef * other
        return self._scale(other)

    def __rmul__(self, other):
        if (
            isinstance(other, ngsolve.CoefficientFunction)
            and not isinstance(other, _CPP_TensorField)
            and not _is_scalarfield_like(other)
        ):
            return other * self.coef
        return self._scale(other)

    def __truediv__(self, other):
        return self._scale(other, divide=True)


class VectorField(_TensorFieldOperations, _CPP_VectorField):
    def __init__(self, cf):
        _CPP_VectorField.__init__(self, cf)

    def _wrap(self, cf):
        return as_vectorfield(cf)


def as_vectorfield(cf):
    if isinstance(cf, VectorField):
        return cf
    if isinstance(cf, _CPP_VectorField):
        return VectorField(cf)
    return VectorField(cf)


class TensorField(_TensorFieldOperations, _CPP_TensorField):
    def __init__(self, cf, covariant_indices):
        _CPP_TensorField.__init__(self, cf, covariant_indices=covariant_indices)

    def _wrap(self, cf):
        return as_tensorfield(cf, covariant_indices=self.covariant_indices)

    def __pow__(self, power):
        if self.covariant_indices != "11":
            return NotImplemented
        return WedgePower(self, power)


def as_tensorfield(cf, *, covariant_indices=None, dim=-1):
    if isinstance(cf, TensorField) and (
        covariant_indices is None or covariant_indices == cf.covariant_indices
    ):
        return cf
    if covariant_indices is None:
        try:
            covariant_indices = cf.covariant_indices
        except Exception:
            covariant_indices = ""
    # if isinstance(cf, _CPP_TensorField):
    #     return TensorField(cf, covariant_indices=covariant_indices)
    # return TensorField(cf, covariant_indices=covariant_indices)
    if covariant_indices == "":
        if dim is None or dim < 1:
            dim = _infer_dim(cf)
        if dim is None:
            dim = 0
        return ScalarField(cf, dim=dim)
    elif covariant_indices == "0":
        return VectorField(cf)
    elif covariant_indices == "1":
        return OneForm(cf)
    return TensorField(cf, covariant_indices=covariant_indices)


# ---------------- wrapping of exported C++ functions ----------------


def _wedge_typed_doubleforms(a, b):
    dim = _common_form_dimension(a, b)
    if a.dim_space != b.dim_space:
        a = _with_scalar_dimension(a, dim)
        b = _with_scalar_dimension(b, dim)
    if a.degree_left + b.degree_left > dim or a.degree_right + b.degree_right > dim:
        return FormalZeroDoubleForm(
            a.degree_left + b.degree_left,
            a.degree_right + b.degree_right,
            dim,
            reason="Wedge",
        )
    return _cpp.Wedge(a, b)


def _wedge_typed_kforms(a, b):
    dim_a = int(a.dim_space)
    dim_b = int(b.dim_space)
    if dim_a != dim_b:
        raise ValueError("form dimensions must match")
    return _cpp.Wedge(a, b)


def Wedge(a, b):
    if isinstance(a, _CPP_DoubleForm) and isinstance(b, _CPP_DoubleForm):
        return _wedge_typed_doubleforms(a, b)
    if (
        isinstance(a, _CPP_KForm)
        and isinstance(b, _CPP_KForm)
        and a.degree > 0
        and b.degree > 0
    ):
        return _wedge_typed_kforms(a, b)
    _common_form_dimension(a, b)
    if is_formal_zero(a) or is_formal_zero(b):
        return _wedge_formal(a, b)
    if _is_scalarfield_like(a) and _is_scalarfield_like(b):
        product = _cpp._ScaleCoefficient(a, b)
        dim = _common_form_dimension(a, b)
        if isinstance(a, _CPP_DoubleForm) or isinstance(b, _CPP_DoubleForm):
            return as_doubleform(product, p=0, q=0, dim=dim)
        return as_scalarfield(product, dim=dim)
    if _is_scalarfield_like(a) and _is_doubleform_like(b):
        db = _as_doubleform_like(b, dim=_infer_dim(b))
        return as_doubleform(
            _scale_form(db, a), p=db.degree_left, q=db.degree_right, dim=db.dim_space
        )
    if _is_scalarfield_like(b) and _is_doubleform_like(a):
        da = _as_doubleform_like(a, dim=_infer_dim(a))
        return as_doubleform(
            _scale_form(da, b), p=da.degree_left, q=da.degree_right, dim=da.dim_space
        )
    if _is_scalarfield_like(a):
        if not isinstance(b, _CPP_KForm):
            raise TypeError("Wedge: expected a KForm operand")
        return _scale_form(b, a)
    if _is_scalarfield_like(b):
        if not isinstance(a, _CPP_KForm):
            raise TypeError("Wedge: expected a KForm operand")
        return _scale_form(a, b)
    if _is_doubleform_like(a) or _is_doubleform_like(b):
        dim = _infer_dim(a) or _infer_dim(b)
        da = _as_doubleform_like(a, dim=dim)
        db = _as_doubleform_like(b, dim=dim)
        return _wedge_typed_doubleforms(da, db)
    out = _cpp.Wedge(a, b)
    if isinstance(out, _CPP_DoubleForm):
        return as_doubleform(
            out, p=out.degree_left, q=out.degree_right, dim=out.dim_space
        )
    return as_kform(out, k=out.degree, dim=out.dim_space)


def WedgePower(df, l):
    if not isinstance(l, numbers.Integral):
        raise TypeError("WedgePower: l must be a non-negative integer")
    if l < 0:
        raise ValueError("WedgePower: l must be non-negative")

    dim = _infer_dim(df)
    if l == 0:
        if dim is None:
            raise TypeError("WedgePower: dim must be provided or inferable for l=0")
        return as_scalarfield(1, dim=dim)

    df = _as_doubleform_like(df, dim=dim)
    if df.degree_left != 1 or df.degree_right != 1:
        raise ValueError("WedgePower: expected a (1,1) double form")

    out = df
    for _ in range(1, int(l)):
        out = Wedge(out, df)
    return out


def Sym(a):
    df = _as_doubleform_like(a, dim=_infer_dim(a))
    if df.degree_left != df.degree_right:
        raise ValueError("Sym: expected a (k,k) double form")

    tr = df.trans
    out = _cpp._ScaleCoefficient(_sum_coefficients(df, tr), ngsolve.CF(0.5))
    return as_doubleform(out, p=df.degree_left, q=df.degree_right, dim=df.dim_space)


def d(a):
    if is_formal_zero(a):
        return _d_formal(a)
    return _cpp.d(a)


def _hodge(a, M, vb, double, slot, *, inverse):
    operation = _cpp.inv_star if inverse else _cpp.star
    formal_operation = _inv_star_formal if inverse else _star_formal
    slot_id = _parse_slot(slot)
    n = _validate_manifold_form(M, a, vb)
    if is_formal_zero(a) or _star_requires_formal(a, n, slot_id, double=double):
        return formal_operation(a, M, vb=vb, double=double, slot=slot)
    a = _with_scalar_dimension(a, M.dim)
    if double or isinstance(a, (DoubleForm, _CPP_DoubleForm)):
        a = _scalar_as_doubleform(a, M.dim)
        out = operation(a, M, vb, {0: "left", 1: "right", -1: "both"}[slot_id])
        return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)
    out = operation(a, M, vb)
    if isinstance(out, _CPP_DoubleForm):
        return as_doubleform(out, p=out.degree_left, q=out.degree_right, dim=M.dim)
    return as_kform(out, k=out.degree, dim=M.dim)


def star(a, M, vb=ngsolve.VOL, double=False, slot="both"):
    return _hodge(a, M, vb, double, slot, inverse=False)


def inv_star(a, M, vb=ngsolve.VOL, double=False, slot="both"):
    return _hodge(a, M, vb, double, slot, inverse=True)


def slot_inner_product(a, M, vb=ngsolve.VOL, forms=True):
    _validate_manifold_form(M, a, vb)
    if is_formal_zero(a):
        if forms:
            _validate_inner_product_compatibility(a, a, forms=True)
        return as_scalarfield(0, dim=M.dim)
    a = _with_scalar_dimension(a, M.dim)
    if _is_scalarfield_like(a):
        return as_scalarfield(a, dim=M.dim)
    out = _cpp.slot_inner_product(a, M, vb, forms)
    return as_scalarfield(out, dim=M.dim)


def delta(a, M):
    _validate_manifold_form(M, a)
    if is_formal_zero(a):
        return _delta_formal(a, M)
    deg = _kform_degree(a)
    if deg is not None and deg[0] == 0:
        return FormalZeroKForm(-1, deg[1], reason="delta")
    out = _cpp.delta(a, M)
    return as_kform(out, k=out.degree, dim=M.dim)


# ---------------- RiemannianManifold wrapper ----------------


class RiemannianManifold(_CPP_RiemannianManifold):
    def __init__(self, metric, normal_sign=1.0, change_riemann_sign=False):
        super().__init__(metric, normal_sign, change_riemann_sign)
        self._property_cache = {}

    def _cached_property(self, name, factory):
        cache = self._property_cache
        if name not in cache:
            cache[name] = factory()
        return cache[name]

    # properties
    @property
    def G(self):
        return self._cached_property(
            "G",
            lambda: as_tensorfield(_CPP_RiemannianManifold.G.__get__(self)),
        )

    @property
    def G_F(self):
        return self._cached_property(
            "G_F",
            lambda: as_tensorfield(_CPP_RiemannianManifold.G_F.__get__(self)),
        )

    @property
    def G_F_inv(self):
        return self._cached_property(
            "G_F_inv",
            lambda: as_tensorfield(_CPP_RiemannianManifold.G_F_inv.__get__(self)),
        )

    @property
    def G_E(self):
        return self._cached_property(
            "G_E",
            lambda: as_tensorfield(_CPP_RiemannianManifold.G_E.__get__(self)),
        )

    @property
    def G_E_inv(self):
        return self._cached_property(
            "G_E_inv",
            lambda: as_tensorfield(_CPP_RiemannianManifold.G_E_inv.__get__(self)),
        )

    @property
    def G_inv(self):
        return self._cached_property(
            "G_inv",
            lambda: as_tensorfield(_CPP_RiemannianManifold.G_inv.__get__(self)),
        )

    @property
    def normal(self):
        return self._cached_property(
            "normal",
            lambda: as_vectorfield(_CPP_RiemannianManifold.normal.__get__(self)),
        )

    @property
    def tangent(self):
        return self._cached_property(
            "tangent",
            lambda: as_tensorfield(_CPP_RiemannianManifold.tangent.__get__(self)),
        )

    def edge_conormal(self, i):
        return self._cached_property(
            f"edge_conormal_{i}",
            lambda: as_vectorfield(_CPP_RiemannianManifold.EdgeConormal(self, i)),
        )

    def edge_normal(self, i):
        return self._cached_property(
            f"edge_normal_{i}",
            lambda: as_vectorfield(_CPP_RiemannianManifold.EdgeNormal(self, i)),
        )

    @property
    def edge_conormals(self):
        return self._cached_property(
            "edge_conormals",
            lambda: [self.edge_conormal(0), self.edge_conormal(1)],
        )

    @property
    def edge_normals(self):
        return self._cached_property(
            "edge_normals",
            lambda: [self.edge_normal(0), self.edge_normal(1)],
        )

    @property
    def G_deriv(self):
        return self._cached_property(
            "G_deriv",
            lambda: _CPP_RiemannianManifold.G_deriv.__get__(self),
        )

    @property
    def Riemann(self):
        return self._cached_property(
            "Riemann",
            lambda: as_doubleform(
                _CPP_RiemannianManifold.Riemann.__get__(self),
                p=2,
                q=2,
                dim=self.dim,
            ),
        )

    @property
    def Curvature(self):
        """Normalized geometric curvature: Gauss curvature in 2D, contravariant Q in 3D.

        In 3D, Einstein = -g Q g. For Regge metrics this is the native
        ``Operator("curvature")`` divided by ``Det(g)``.
        """
        return self._cached_property(
            "Curvature",
            lambda: as_tensorfield(
                _CPP_RiemannianManifold.Curvature.__get__(self),
                dim=self.dim,
            ),
        )

    @property
    def Gauss(self):
        return self._cached_property(
            "Gauss",
            lambda: as_scalarfield(
                _CPP_RiemannianManifold.Gauss.__get__(self),
                dim=self.dim,
            ),
        )

    @property
    def Ricci(self):
        return self._cached_property(
            "Ricci",
            lambda: as_doubleform(
                _CPP_RiemannianManifold.Ricci.__get__(self),
                p=1,
                q=1,
                dim=self.dim,
            ),
        )

    @property
    def Einstein(self):
        return self._cached_property(
            "Einstein",
            lambda: as_doubleform(
                _CPP_RiemannianManifold.Einstein.__get__(self),
                p=1,
                q=1,
                dim=self.dim,
            ),
        )

    @property
    def Scalar(self):
        return self._cached_property(
            "Scalar",
            lambda: as_scalarfield(
                _CPP_RiemannianManifold.Scalar.__get__(self),
                dim=self.dim,
            ),
        )

    @property
    def SFF(self):
        return self._cached_property(
            "SFF",
            lambda: as_doubleform(
                _CPP_RiemannianManifold.SFF.__get__(self),
                p=1,
                q=1,
                dim=self.dim,
            ),
        )

    def Raise(self, tf, index=0, vb=ngsolve.VOL):
        if isinstance(index, (list, tuple)):
            out = _CPP_RiemannianManifold.Raise(self, tf, list(index), vb)
        else:
            out = _CPP_RiemannianManifold.Raise(self, tf, index, vb)
        return as_tensorfield(out)

    def Lower(self, tf, index=0, vb=ngsolve.VOL):
        if isinstance(index, (list, tuple)):
            out = _CPP_RiemannianManifold.Lower(self, tf, list(index), vb)
        else:
            out = _CPP_RiemannianManifold.Lower(self, tf, index, vb)
        return as_tensorfield(out)

    @property
    def GeodesicCurvature(self):
        return self._cached_property(
            "GeodesicCurvature",
            lambda: as_scalarfield(
                _CPP_RiemannianManifold.GeodesicCurvature.__get__(self),
                dim=self.dim,
            ),
        )

    @property
    def MeanCurvature(self):
        return self._cached_property(
            "MeanCurvature",
            lambda: as_scalarfield(
                _CPP_RiemannianManifold.MeanCurvature.__get__(self),
                dim=self.dim,
            ),
        )

    @property
    def AngleDefect(self):
        return self._cached_property(
            "AngleDefect",
            lambda: as_scalarfield(
                _CPP_RiemannianManifold.AngleDefect.__get__(self),
                dim=self.dim,
            ),
        )

    def KForm(self, cf, k):
        out = _CPP_RiemannianManifold.KForm(self, cf, k)
        return as_kform(out, k=k, dim=self.dim)

    def star(self, a, vb=ngsolve.VOL, double=False, slot="both"):
        return star(a, self, vb=vb, double=double, slot=slot)

    def inv_star(self, a, vb=ngsolve.VOL, double=False, slot="both"):
        return inv_star(a, self, vb=vb, double=double, slot=slot)

    def delta(self, a):
        return delta(a, self)

    def d_cov(self, tf, slot="left", vb=ngsolve.VOL, compile_inner=False):
        """Apply the exterior covariant derivative in one double-form slot.

        ``compile_inner="graph"`` compiles the input expression graph shared by
        the gradient and connection terms. The default keeps the original path.
        """
        tf = _block_derivative_operand(self, tf, vb, "d_cov")
        return _d_cov_formal(
            self,
            tf,
            slot=slot,
            vb=vb,
            compile_inner_graph=_parse_compile_inner(compile_inner),
        )

    def delta_cov(self, tf, slot="left", vb=ngsolve.VOL, compile_inner=False):
        """Apply the covariant codifferential in one double-form slot.

        ``compile_inner`` has the same opt-in graph mode as :meth:`d_cov`.
        """
        tf = _block_derivative_operand(self, tf, vb, "delta_cov")
        return _delta_cov_formal(
            self,
            tf,
            slot=slot,
            vb=vb,
            compile_inner_graph=_parse_compile_inner(compile_inner),
        )

    def ProjectDoubleForm(
        self,
        tf,
        left="none",
        right="none",
        normal=None,
        conormal=None,
        project_remaining=True,
    ):
        if is_formal_zero(tf) or isinstance(
            tf, (ScalarField, _CPP_ScalarField, DoubleForm, _CPP_DoubleForm)
        ):
            return _project_doubleform_formal(
                self,
                tf,
                left=left,
                right=right,
                normal=normal,
                conormal=conormal,
                project_remaining=project_remaining,
            )

        raise TypeError(
            "ProjectDoubleForm expects a DoubleForm, but received type {}".format(
                type(tf)
            )
        )

    def ProjectTensor(self, tf, mode="none"):
        tf_wrapped = as_tensorfield(tf, dim=self.dim)
        out = _CPP_RiemannianManifold.ProjectTensor(self, tf_wrapped, mode)
        mode_str = str(mode).lower()

        if isinstance(
            tf,
            (
                ScalarField,
                OneForm,
                TwoForm,
                ThreeForm,
                GenericKForm,
                _CPP_ScalarField,
                _CPP_OneForm,
                _CPP_TwoForm,
                _CPP_ThreeForm,
                _CPP_KForm,
            ),
        ):
            k_in = getattr(tf, "degree", None)
            if k_in is None:
                return as_tensorfield(out, dim=self.dim)
            k_out = k_in - 1 if mode_str in ("n", "normal", "2") else k_in
            return as_kform(out, k=k_out, dim=self.dim)

        if isinstance(tf, (VectorField, _CPP_VectorField)):
            if mode_str in ("n", "normal", "2"):
                return as_scalarfield(out, dim=self.dim)
            return as_vectorfield(out)

        if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            p_in = getattr(tf, "degree_left", None)
            q_in = getattr(tf, "degree_right", None)
            if p_in is None or q_in is None:
                return as_tensorfield(out, dim=self.dim)
            if mode_str in ("n", "normal", "2"):
                p_out, q_out = p_in, q_in
                if p_in > 0:
                    p_out = p_in - 1
                elif q_in > 0:
                    q_out = q_in - 1
                return as_doubleform(out, p=p_out, q=q_out, dim=self.dim)
            return as_doubleform(out, p=p_in, q=q_in, dim=self.dim)

        return as_tensorfield(out, dim=self.dim)

    def ContractSlot(self, tf, vf, slot="left"):
        if is_formal_zero(tf) or isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            return _contract_slot_formal(self, tf, vf, slot=slot)
        raise TypeError(
            "ContractSlot expects a DoubleForm, but received type {}".format(type(tf))
        )

    def InnerProduct(self, tf1, tf2, vb=None, forms=False):
        """Pair all slots with the selected metric, conjugating the second field.

        The default selector is volume. Facet and edge selectors use intrinsic
        contractions. For matching forms, ``forms=True`` divides by the
        factorial of each alternating block degree.
        """
        for operand in (tf1, tf2):
            _validate_manifold_form(self, operand, ngsolve.VOL if vb is None else vb)
        tf1, tf2 = _prepare_inner_product_operands(tf1, tf2, dim=self.dim, forms=forms)
        if is_formal_zero(tf1) or is_formal_zero(tf2):
            return as_scalarfield(0, dim=self.dim)

        if vb is None:
            out = _CPP_RiemannianManifold.InnerProduct(self, tf1, tf2, forms=forms)
        else:
            out = _CPP_RiemannianManifold.InnerProduct(self, tf1, tf2, vb, forms)
        return as_scalarfield(out, dim=self.dim)

    def Cross(self, tf1, tf2):
        out = _CPP_RiemannianManifold.Cross(self, tf1, tf2)
        return as_vectorfield(out)

    def CovDerivative(self, tf, vb=None, compile_inner=False):
        """Apply the covariant derivative to a tensor field.

        On ``BBND``, the derivative is zero at 2D vertices. In 3D, it
        differentiates the intrinsic restriction on each tetrahedron edge.
        Use ``dx(element_vb=BBND)`` with a metric and field free of proxies.

        Use ``compile_inner="graph"`` to opt into NGSolve graph compilation of
        the input used by the gradient and connection terms.
        """
        compile_inner_graph = _parse_compile_inner(compile_inner)
        vb = ngsolve.VOL if vb is None else vb
        out = _CPP_RiemannianManifold.CovDerivative(self, tf, vb, compile_inner_graph)
        return as_tensorfield(out)

    def CovDeriv(self, tf, vb=None, compile_inner=False):
        warnings.warn(
            "CovDeriv is deprecated. Use CovDerivative instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.CovDerivative(tf, vb=vb, compile_inner=compile_inner)

    def CovHessian(self, tf):
        out = _CPP_RiemannianManifold.CovHessian(self, tf)
        return as_tensorfield(out)

    def MixedCovHessian(self, phi):
        """Return (d_left d_right + d_right d_left)/2, of grade (p+1,q+1).

        This is the covariant Hessian on scalars and its double-form
        generalization on higher grades. It differs from ``CovHessian``,
        which takes two full covariant derivatives of a tensor.
        """
        phi = _doubleform_operand(self, phi, "MixedCovHessian")
        return 0.5 * (
            self.d_cov(self.d_cov(phi, slot="right"), slot="left")
            + self.d_cov(self.d_cov(phi, slot="left"), slot="right")
        )

    def MixedCovHessianAdjoint(self, phi):
        """Return the formal adjoint, of grade (p-1,q-1).

        The operator is (delta_left delta_right + delta_right delta_left)/2.
        Boundary terms and boundary conditions are not included.
        """
        phi = _doubleform_operand(self, phi, "MixedCovHessianAdjoint")
        return 0.5 * (
            self.delta_cov(self.delta_cov(phi, slot="right"), slot="left")
            + self.delta_cov(self.delta_cov(phi, slot="left"), slot="right")
        )

    def CovHesse(self, tf):
        warnings.warn(
            "CovHesse is deprecated. Use CovHessian instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.CovHessian(tf)

    def CovCurl(self, tf):
        """Apply the covariant curl in 2D or 3D.

        The curl of a vector (lowered first) or one-form returns a scalar in
        2D and a vector in 3D. The row-wise curl of a covariant rank-two
        tensor returns a one-form in 2D and a mixed tensor in 3D with the
        first index covariant and the second contravariant.
        """
        out = _CPP_RiemannianManifold.CovCurl(self, tf)
        return as_tensorfield(out, dim=self.dim)

    def CovInc(self, tf, matrix=False):
        out = _CPP_RiemannianManifold.CovInc(self, tf, matrix)
        return as_tensorfield(out, dim=self.dim)

    def CovEin(self, tf):
        out = _CPP_RiemannianManifold.CovEin(self, tf)
        return as_tensorfield(out)

    def CovLaplace(self, tf):
        out = _CPP_RiemannianManifold.CovLaplace(self, tf)
        return as_tensorfield(out, dim=self.dim)

    def LichnerowiczLaplacian(self, tf):
        """Apply the volume Lichnerowicz Laplacian to a symmetric covariant rank-two tensor."""
        out = _CPP_RiemannianManifold.LichnerowiczLaplacian(self, tf)
        return as_tensorfield(out, dim=self.dim)

    def CovDef(self, tf):
        out = _CPP_RiemannianManifold.CovDef(self, tf)
        return as_tensorfield(out)

    def CovRot(self, tf):
        out = _CPP_RiemannianManifold.CovRot(self, tf)
        return as_tensorfield(out)

    def CovDiv(self, tf, slot="left", vb=None):
        if is_formal_zero(tf) or isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            effective_vb = ngsolve.VOL if vb is None else vb
            return _covdiv_formal(self, tf, slot=slot, vb=effective_vb)

        # Backward compatibility for tensors: CovDiv(tf, vb=...) and CovDiv(tf, vb_positional)
        if vb is None:
            if slot != "left":
                vb = slot
            else:
                vb = ngsolve.VOL
        elif slot != "left":
            raise ValueError("CovDiv: 'slot' is only supported for DoubleForm inputs")

        out = _CPP_RiemannianManifold.CovDiv(self, tf, vb)
        return as_tensorfield(out, dim=self.dim)

    def Trace(self, tf, vb=None, index1=0, index2=1, l=None):
        """Contract the selected pair complex-linearly and retain the ambient free slots."""
        if is_formal_zero(tf) or isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            return _trace_formal(self, tf, vb=vb, index1=index1, index2=index2, l=l)

        if _is_scalarfield_like(tf):
            if l is not None:
                if l == 0:
                    return as_scalarfield(tf, dim=self.dim)
                raise ValueError(
                    "Trace: l is only supported for double-forms. Use index1/index2 for tensor fields"
                )
            return as_scalarfield(0, dim=self.dim)

        if l is not None:
            if l == 0:
                return as_tensorfield(tf, dim=self.dim)
            raise ValueError(
                "Trace: l is only supported for double-forms. Use index1/index2 for tensor fields"
            )

        if vb is None:
            out = _CPP_RiemannianManifold.Trace(self, tf, index1=index1, index2=index2)
        else:
            out = _CPP_RiemannianManifold.Trace(self, tf, vb, index1, index2)
        return as_tensorfield(out, dim=self.dim)

    def TraceSigma(self, tf, sigma, vb=ngsolve.VOL):
        if is_formal_zero(tf) or isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            return _trace_sigma_formal(self, tf, sigma, vb=vb)
        if _is_scalarfield_like(tf):
            return as_scalarfield(0, dim=self.dim)
        raise TypeError(
            "TraceSigma expects a DoubleForm or ScalarField, but received type {}".format(
                type(tf)
            )
        )

    def FAction(self, sigma, phi):
        """Act with sigma_i^j on every covariant slot of a double form.

        The second index of the covariant (1,1) tensor ``sigma`` is raised
        with the inverse metric. Symmetry of sigma is not required. The
        result has the same grade as phi; on scalars the action is zero.
        """
        phi = _doubleform_operand(self, phi, "FAction")
        _validate_manifold_form(self, sigma)
        if isinstance(sigma, _CPP_TensorField) and sigma.covariant_indices != "11":
            raise TypeError("FAction: sigma must be a covariant (1,1) tensor")
        if isinstance(sigma, (FormalZeroDoubleForm, _CPP_DoubleForm)) and (
            sigma.degree_left != 1 or sigma.degree_right != 1
        ):
            raise ValueError("FAction: sigma must have double-form grade (1,1)")
        if is_formal_zero(sigma):
            if not isinstance(sigma, FormalZeroDoubleForm):
                raise TypeError("FAction: sigma must be a covariant (1,1) tensor")
            return 0 * phi
        if not isinstance(sigma, ngsolve.CoefficientFunction) or tuple(sigma.dims) != (
            self.dim,
            self.dim,
        ):
            raise ValueError("FAction: sigma must have shape (dim,dim)")
        rank = phi.degree_left + phi.degree_right
        if is_formal_zero(phi) or rank == 0:
            return 0 * phi
        indices = "abcdefgh"[:rank]
        raised = _cpp._EinsumCoefficient("ij,jk->ik", [sigma, self.G_inv])
        terms = []
        for axis, index in enumerate(indices):
            contracted = indices[:axis] + "z" + indices[axis + 1 :]
            terms.append(
                _cpp._EinsumCoefficient(
                    f"{index}z,{contracted}->{indices}", [raised, phi]
                )
            )
        result = terms[0]
        for term in terms[1:]:
            result = _sum_coefficients(result, term)
        return as_doubleform(
            result, p=phi.degree_left, q=phi.degree_right, dim=self.dim
        )

    def DividedMetricPower(self, k):
        """Return g wedge ... wedge g / k!, of grade (k,k), for k >= 0."""
        k = _integer(k, "DividedMetricPower: k")
        if k < 0:
            raise ValueError("DividedMetricPower: k must be non-negative")
        if k > self.dim:
            return FormalZeroDoubleForm(k, k, self.dim, reason="DividedMetricPower")
        if k == 0:
            return DoubleForm(ngsolve.CF(1), p=0, q=0, dim=self.dim)
        return WedgePower(self.G, k) / math.factorial(k)

    def DividedTrace(self, phi, k=1):
        """Return Trace**k(phi) / k!, preserving the output double-form grade."""
        k = _integer(k, "DividedTrace: k")
        if k < 0:
            raise ValueError("DividedTrace: k must be non-negative")
        phi = _doubleform_operand(self, phi, "DividedTrace")
        if k == 0:
            return phi
        result = self.Trace(phi, l=k)
        if is_formal_zero(result):
            return result
        return as_doubleform(
            result / math.factorial(k),
            p=phi.degree_left - k,
            q=phi.degree_right - k,
            dim=self.dim,
        )

    def TraceFreeProjector(self, phi):
        """Orthogonally project a double form onto the kernel of metric trace.

        The original grade is retained, including the zero projection when
        p+q > dim. The inner product is the normalized double-form metric
        inner product (``InnerProduct(..., forms=True)``).
        """
        phi = _doubleform_operand(self, phi, "TraceFreeProjector")
        if is_formal_zero(phi):
            return phi
        p, q = phi.degree_left, phi.degree_right
        if p + q > self.dim:
            return 0 * phi
        result = phi
        traced = phi
        for k in range(1, min(p, q) + 1):
            traced = self.DividedTrace(traced) / k
            coefficient = (-1) ** k / math.comb(self.dim - p - q + k + 1, k)
            result = result + coefficient * Wedge(self.DividedMetricPower(k), traced)
        return result

    def BianchiAdjoint(self, phi):
        """Return trans(s(trans(phi))), of grade (p-1,q+1).

        This is the adjoint of ``s`` for the normalized double-form metric
        inner product (``InnerProduct(..., forms=True)``).
        """
        phi = _doubleform_operand(self, phi, "BianchiAdjoint")
        return self.s(phi.trans).trans

    def SlotInnerProduct(self, tf, vb=ngsolve.VOL, forms=True):
        _validate_manifold_form(self, tf, vb)
        if is_formal_zero(tf):
            return as_scalarfield(0, dim=self.dim)
        tf = _with_scalar_dimension(tf, self.dim)
        if _is_scalarfield_like(tf):
            return as_scalarfield(tf, dim=self.dim)
        out = _CPP_RiemannianManifold.SlotInnerProduct(self, tf, vb, forms)
        return as_scalarfield(out, dim=self.dim)

    def Contraction(self, tf, vf, slot=0):
        if is_formal_zero(tf) or is_formal_zero(vf):
            return _contraction_formal(self, tf, vf, slot=slot)

        tf_wrapped = as_tensorfield(tf)
        vf_wrapped = as_tensorfield(vf)
        if (
            isinstance(tf_wrapped, VectorField)
            and isinstance(
                vf_wrapped, (ScalarField, OneForm, TwoForm, ThreeForm, GenericKForm)
            )
            and int(vf_wrapped.degree) == 0
        ) or (
            isinstance(vf_wrapped, VectorField)
            and isinstance(
                tf_wrapped, (ScalarField, OneForm, TwoForm, ThreeForm, GenericKForm)
            )
            and int(tf_wrapped.degree) == 0
        ):
            return _contraction_formal(self, tf, vf, slot=slot)

        # Accept inputs where exactly one argument is a vector field. The other can be any tensor (including k-forms).

        if isinstance(tf_wrapped, VectorField) and not isinstance(
            vf_wrapped, VectorField
        ):
            tensor_arg, vector_arg = vf_wrapped, tf_wrapped
        elif isinstance(vf_wrapped, VectorField) and not isinstance(
            tf_wrapped, VectorField
        ):
            tensor_arg, vector_arg = tf_wrapped, vf_wrapped
        else:
            raise TypeError(
                f"Contraction expects exactly one vector field and one tensor field, but received {type(tf)} and {type(vf)}"
            )

        out = _CPP_RiemannianManifold.Contraction(self, tensor_arg, vector_arg, slot)

        # Preserve k-form typing/dimension when the tensor argument was a form.
        if isinstance(
            tensor_arg, (ScalarField, OneForm, TwoForm, ThreeForm, GenericKForm)
        ):
            k_in = getattr(tensor_arg, "degree", None)
            if k_in is not None and k_in > 0:
                return as_kform(out, k=k_in - 1, dim=self.dim)
        return as_tensorfield(out, dim=self.dim)

    def Transpose(self, tf, index1=0, index2=1):
        out = _CPP_RiemannianManifold.Transpose(self, tf, index1, index2)
        return as_tensorfield(out)

    def S(self, tf, vb=None):
        if vb is None:
            out = _CPP_RiemannianManifold.S(self, tf)
        else:
            out = _CPP_RiemannianManifold.S(self, tf, vb)
        if isinstance(out, _CPP_DoubleForm):
            return as_doubleform(
                out, p=out.degree_left, q=out.degree_right, dim=self.dim
            )
        if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            if tf.degree_left == 1 and tf.degree_right == 1:
                return as_doubleform(out, p=1, q=1, dim=self.dim)
        return as_tensorfield(out)

    def s(self, tf, vb=None):
        if is_formal_zero(tf) or isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            return _s_formal(self, tf, vb=vb)
        raise TypeError(
            "s expects a DoubleForm or FormalZeroDoubleForm, but received type {}".format(
                type(tf)
            )
        )

    def J(self, tf, vb=None):
        if vb is None:
            out = _CPP_RiemannianManifold.J(self, tf)
        else:
            out = _CPP_RiemannianManifold.J(self, tf, vb)
        if isinstance(out, _CPP_DoubleForm):
            return as_doubleform(
                out, p=out.degree_left, q=out.degree_right, dim=self.dim
            )
        if isinstance(tf, (DoubleForm, _CPP_DoubleForm)):
            if tf.degree_left == 1 and tf.degree_right == 1:
                return as_doubleform(out, p=1, q=1, dim=self.dim)
        return as_tensorfield(out)


__all__ = [
    "KForm",
    "GenericKForm",
    "DoubleForm",
    "FormalZeroBase",
    "FormalZeroKForm",
    "FormalZeroDoubleForm",
    "ScalarField",
    "OneForm",
    "TwoForm",
    "ThreeForm",
    "as_scalarfield",
    "as_oneform",
    "as_twoform",
    "as_threeform",
    "as_kform",
    "as_doubleform",
    "is_formal_zero",
    "is_formal_zero_kform",
    "is_formal_zero_doubleform",
    "materialize_zero",
    "VectorField",
    "TensorField",
    "as_vectorfield",
    "as_tensorfield",
    "Wedge",
    "WedgePower",
    "Sym",
    "d",
    "star",
    "inv_star",
    "slot_inner_product",
    "delta",
    "compare_formal_zero",
    "RiemannianManifold",
]
