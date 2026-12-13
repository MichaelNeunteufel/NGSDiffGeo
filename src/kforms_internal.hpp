#ifndef NGSDIFFGEO_KFORMS_INTERNAL_HPP
#define NGSDIFFGEO_KFORMS_INTERNAL_HPP

#include "kforms.hpp"

// Narrow cross-module interface used by the Riemannian-manifold
// implementation. Private compact-form machinery belongs in kforms_detail.hpp
namespace ngfem::kforms_internal
{
    shared_ptr<DoubleFormCoefficientFunction> ZeroDoubleFormWithScalarType(
        int p, int q, int dim, bool is_complex);

    /// Return a normalized form inner product using independent components,
    /// or nullptr when either operand is not proven compact
    shared_ptr<CoefficientFunction> CompactKFormInnerProduct(
        shared_ptr<KFormCoefficientFunction> left,
        shared_ptr<KFormCoefficientFunction> right,
        shared_ptr<CoefficientFunction> inverse_metric);

    /// Compact codifferential for stored alternating 3D two-forms and
    /// exterior derivatives with verified exact coordinate Hessians.
    /// Return nullptr when the existing Hodge evaluation is required.
    shared_ptr<KFormCoefficientFunction> TryCompactCoderivative3D(
        const shared_ptr<KFormCoefficientFunction> &form,
        const shared_ptr<CoefficientFunction> &metric,
        const shared_ptr<CoefficientFunction> &inverse_metric,
        const shared_ptr<CoefficientFunction> &volume,
        const shared_ptr<KFormCoefficientFunction> &hodge_result);

    /// Double-form analogue with factored induced metrics for both slots
    shared_ptr<CoefficientFunction> CompactDoubleFormInnerProduct(
        shared_ptr<DoubleFormCoefficientFunction> left,
        shared_ptr<DoubleFormCoefficientFunction> right,
        shared_ptr<CoefficientFunction> inverse_metric);

    /// Contract the first axis of each alternating block against a supplied
    /// inverse metric. Proven compact inputs retain independent-component
    /// storage. Other inputs use the exact full-tensor fallback
    shared_ptr<DoubleFormCoefficientFunction> TraceDoubleFormWithMetric(
        shared_ptr<DoubleFormCoefficientFunction> form,
        shared_ptr<CoefficientFunction> inverse_metric);

}

#endif
