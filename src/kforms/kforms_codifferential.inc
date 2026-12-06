// Implementation fragment included only by ../kforms.cpp.

namespace kforms_internal
{
    class CompactCoderivativeCoefficientFunction
        : public SymbolicExpressionCoefficientFunction
    {
        shared_ptr<CoefficientFunction> Rebuild(
            const Array<shared_ptr<CoefficientFunction>> &inputs) const override
        {
            // Replacement can make the form nonalternating or change the
            // Hodge inverse and volume independently.
            return inputs[0];
        }

    public:
        CompactCoderivativeCoefficientFunction(
            shared_ptr<CoefficientFunction> hodge,
            shared_ptr<CoefficientFunction> anumerical)
            : SymbolicExpressionCoefficientFunction(
                  {hodge}, Compile(anumerical, false, 0), anumerical)
        {
        }

        auto GetCArgs() const { return tuple{operands[0], evaluation_child}; }

        string GetDescription() const override { return "CompactCoderivativeCF"; }

        shared_ptr<CoefficientFunction> Diff(
            const CoefficientFunction *var,
            shared_ptr<CoefficientFunction> dir) const override
        {
            if (this == var)
                return dir;
            return operands[0]->Diff(var, std::move(dir));
        }

        shared_ptr<CoefficientFunction> DiffJacobi(
            const CoefficientFunction *var, T_DJC &cache) const override
        {
            if (this == var)
                return IdentityCF(Dimensions());
            return operands[0]->DiffJacobi(var, cache);
        }
    };

    template <typename Partial>
    static shared_ptr<CoefficientFunction> CurlFromPartials(const Partial &partial)
    {
        // Derivative direction is the first index.
        return MakeVectorialCoefficientFunction(
            {partial(1, 2) - partial(2, 1),
             partial(2, 0) - partial(0, 2),
             partial(0, 1) - partial(1, 0)});
    }

    static shared_ptr<CoefficientFunction> ExteriorDualGradient(
        const shared_ptr<CoefficientFunction> &hessian)
    {
        // The dual of d(alpha) has the public components curl(alpha).
        // The first Hessian index is the direction of the new derivative.
        Array<shared_ptr<CoefficientFunction>> rows(3);
        for (int axis = 0; axis < 3; ++axis)
        {
            auto partial = [&](int direction, int component)
            {
                return MakeComponentCoefficientFunction(
                    hessian, 9*axis + 3*direction + component);
            };
            rows[axis] = CurlFromPartials(partial);
        }
        return MakeVectorialCoefficientFunction(std::move(rows))
            ->Reshape(Array<int>{3, 3});
    }

    shared_ptr<KFormCoefficientFunction> TryCompactCoderivative3D(
        const shared_ptr<KFormCoefficientFunction> &form,
        const shared_ptr<CoefficientFunction> &metric,
        const shared_ptr<CoefficientFunction> &inverse_metric,
        const shared_ptr<CoefficientFunction> &volume,
        const shared_ptr<KFormCoefficientFunction> &hodge_result)
    {
        const bool identity_metric =
            metric->GetDescription() == "Identity matrix" && !metric->IsVariable();
        if (form->IsZeroCF() || form->IsComplex() ||
            metric->IsComplex() || identity_metric || metric->ElementwiseConstant())
            return nullptr;

        const auto full = form->GetFullCoefficient();
        const auto facade = GetAlternatingForm(full);
        shared_ptr<CoefficientFunction> independent, grad_metric, grad_dual;
        if (facade)
        {
            independent = facade->IndependentValue();
            bool has_finite_element_operand = false;
            auto inspect = [&](CoefficientFunction &node)
            {
                has_finite_element_operand |=
                    dynamic_cast<ProxyFunction *>(&node) != nullptr ||
                    dynamic_cast<ngcomp::GridFunctionCoefficientFunction *>(&node) != nullptr;
            };
            TraverseSemanticDAG(independent, inspect);
            TraverseSemanticDAG(metric, inspect);
            if (has_finite_element_operand)
                return nullptr;
        }
        else
        {
            const auto exterior = GetCompactKFormOperation(full);
            auto source = exterior ? exterior->ExteriorDerivativeOperand() : nullptr;
            if (!source)
                return nullptr;
            auto input = TryGetProvenCompactInput(source);
            if (!input)
                return nullptr;

            using coefficient_grad_internal::TryExactCoordinateDerivative;
            auto hessian = TryExactCoordinateDerivative(input->independent, 3, 2);
            if (!hessian)
                return nullptr;
            grad_metric = TryExactCoordinateDerivative(metric, 3, 1);
            if (!grad_metric)
                return nullptr;
            independent = exterior->IndependentValue();
            grad_dual = ExteriorDualGradient(hessian);
        }

        // The Cartesian dual is (mu12, -mu02, mu01) in public tensor order.
        auto dual = PermuteFluxTwoFormComponents(independent);
        if (facade)
        {
            auto packed = MakeVectorialCoefficientFunction(
                {metric->Reshape(Array<int>{9}), dual});
            auto derivative = GradCF(packed, 3);
            grad_metric = MakeSubTensorCoefficientFunction(
                              derivative, 0, {3, 9}, {12, 1})
                              ->Reshape(Array<int>{3, 3, 3});
            grad_dual = MakeSubTensorCoefficientFunction(
                derivative, 9, {3, 3}, {12, 1});
        }

        // With s = g^T dual / volume, the two Hodge stars give
        // delta(mu) = g^T curl(s) / volume. Expand the derivative
        // to reuse the metric and dual gradients.
        auto numerator = EinsumCF("kj,k->j", {metric, dual});
        auto grad_numerator = EinsumCF("ikj,k->ij", {grad_metric, dual}) +
                              EinsumCF("kj,ik->ij", {metric, grad_dual});
        auto grad_log_volume =
            0.5 * EinsumCF("jk,ikj->i", {inverse_metric, grad_metric});
        auto scaled_gradient =
            grad_numerator - EinsumCF("i,j->ij", {grad_log_volume, numerator});
        auto partial = [&](int i, int j)
        {
            return MakeComponentCoefficientFunction(scaled_gradient, 3*i + j);
        };
        auto curl = CurlFromPartials(partial);
        auto numerical = EinsumCF("kj,k->j", {metric, curl}) / (volume * volume);
        return OneFormCF(make_shared<CompactCoderivativeCoefficientFunction>(
            hodge_result->GetFullCoefficient(), std::move(numerical)));
    }

    static ngcore::RegisterClassForArchive<CompactCoderivativeCoefficientFunction,
                                          CoefficientFunction>
        reg_compact_coderivative;
}
