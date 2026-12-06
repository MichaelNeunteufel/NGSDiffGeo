#include "coefficient_grad_stencil.hpp"
#include "tensor_fields.hpp"
#include "symbolic_expression.hpp"
#include <core/register_archive.hpp>
#include <set>

namespace ngfem
{

    using namespace ngcomp;

    class SymbolicDerivativeCoefficientFunction : public SymbolicExpressionCoefficientFunction
    {
        int dim, order;
        bool surface;
        shared_ptr<CoefficientFunction> Rebuild(
            const Array<shared_ptr<CoefficientFunction>> &inputs) const override
        {
            return order == 1 ? GradCF(inputs[0], dim, surface)
                              : HesseCF(inputs[0], dim, surface);
        }

    public:
        SymbolicDerivativeCoefficientFunction(shared_ptr<CoefficientFunction> input,
                                              int adim, int aorder, bool asurface, shared_ptr<CoefficientFunction> value)
            : SymbolicExpressionCoefficientFunction({input}, value, true),
              dim(adim), order(aorder), surface(asurface) {}
        auto GetCArgs() const { return tuple{operands[0], dim, order, surface, evaluator}; }
        string GetDescription() const override
        {
            return "SymbolicDerivativeCF<" + ToString(dim) + "," + ToString(order) + "," + ToString(surface) + ">";
        }
        shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                             shared_ptr<CoefficientFunction> dir) const override
        {
            if (this == var)
                return dir;
            // When native assembly differentiates with respect to a
            // gradient or Hessian proxy in the evaluator, that proxy is
            // an independent variable for the partial derivative.
            if (auto proxy = dynamic_cast<const ProxyFunction *>(var);
                proxy && proxy->Primary())
            {
                bool in_evaluator = false;
                evaluator->TraverseDAG([&](const CoefficientFunction &node)
                                       { in_evaluator |= &node == var; });
                if (in_evaluator)
                    return evaluator->Diff(var, dir);
            }
            return Rebuild({operands[0]->Diff(var, dir)});
        }
        shared_ptr<CoefficientFunction> NestedGradient(int next_dim, bool next_surface) const;
    };

    static ngcore::RegisterClassForArchive<SymbolicDerivativeCoefficientFunction,
                                           CoefficientFunction>
        reg_symbolic_derivative;

    struct ProxyInfo
    {
        bool has_trial = false;
        bool has_test = false;
    };

    ProxyInfo GetProxyInfo(const shared_ptr<CoefficientFunction> &cf)
    {
        ProxyInfo info;
        TraverseSemanticDAG(cf, [&](CoefficientFunction &nodecf)
                            {
          if (auto proxy = dynamic_cast<ProxyFunction*> (&nodecf))
            {
              if (proxy->IsTestFunction())
                  info.has_test = true;
              else
                  info.has_trial = true;
            } });
        return info;
    }

    bool SameDimensions(FlatArray<int> a, FlatArray<int> b)
    {
        if (a.Size() != b.Size())
            return false;
        for (size_t i = 0; i < a.Size(); i++)
            if (a[i] != b[i])
                return false;
        return true;
    }

    Array<int> DerivativeFirstDimensions(const shared_ptr<CoefficientFunction> &cf,
                                         size_t dim,
                                         size_t difforder)
    {
        Array<int> dims;
        for (size_t i = 0; i < difforder; i++)
            dims.Append(int(dim));
        dims += cf->Dimensions();
        return dims;
    }

    Array<int> DerivativeLastDimensions(const shared_ptr<CoefficientFunction> &cf,
                                        size_t dim,
                                        size_t difforder)
    {
        Array<int> dims;
        dims += cf->Dimensions();
        for (size_t i = 0; i < difforder; i++)
            dims.Append(int(dim));
        return dims;
    }

    shared_ptr<CoefficientFunction> NormalizeDerivativeSlots(shared_ptr<CoefficientFunction> result,
                                                             const shared_ptr<CoefficientFunction> &cf,
                                                             size_t dim,
                                                             size_t difforder,
                                                             bool derivatives_are_last = false)
    {
        if (!result)
            throw Exception("derivative operator returned nullptr");

        auto first = DerivativeFirstDimensions(cf, dim, difforder);
        auto last = DerivativeLastDimensions(cf, dim, difforder);
        auto move_last_to_first = [&]()
        {
            const size_t cfdim = cf->Dimensions().Size();
            if (cfdim == 0 || difforder == 0)
                return result;
            int derivative_dimension = 1;
            for (size_t deriv = 0; deriv < difforder; deriv++)
                derivative_dimension *= int(dim);
            // Treat value and derivative axes as two matrix indices. Matrix
            // transpose supports graph replacement, unlike tensor-subviews.
            return TransposeCF(result->Reshape(
                                   Array<int>{int(cf->Dimension()), derivative_dimension}))
                ->Reshape(first);
        };

        if (derivatives_are_last && SameDimensions(result->Dimensions(), last))
            return move_last_to_first();

        if (SameDimensions(result->Dimensions(), first))
            return result;

        if (SameDimensions(result->Dimensions(), last))
            return move_last_to_first();

        size_t expected_dim = 1;
        for (int d : first)
            expected_dim *= d;
        if (result->Dimension() == expected_dim)
        {
            result = result->Reshape(
                derivatives_are_last ? last : first);
            return derivatives_are_last ? move_last_to_first() : result;
        }

        throw Exception(
            "derivative operator returned dimensions " + ToString(result->Dimensions()) + ", expected " + ToString(first));
    }

    shared_ptr<CoefficientFunction> ProxyDirection(ProxyFunction &proxy, const string &opname)
    {
        auto op = proxy.Operator(opname);
        if (!op)
            throw Exception(string("operator \"") + opname + string("\" returned nullptr"));
        return op;
    }

    shared_ptr<CoefficientFunction> DerivativeOfVariable(const shared_ptr<CoefficientFunction> &var,
                                                         size_t dim,
                                                         bool surface)
    {
        if (auto proxy = dynamic_pointer_cast<ProxyFunction>(var))
        {
            // A native gradient proxy is an independent leaf of this spatial
            // chain rule. Its spatial derivative is the primary proxy's Hessian.
            if (auto primary = dynamic_pointer_cast<ProxyFunction>(proxy->Primary()))
            {
                auto gradient = dynamic_pointer_cast<ProxyFunction>(
                    ProxyDirection(*primary, surface ? "Gradboundary" : "Grad"));
                if (gradient &&
                    (gradient->Evaluator() == proxy->Evaluator() ||
                     *gradient->Evaluator() == *proxy->Evaluator()))
                {
                    auto hessian = HesseCF(primary, dim, surface);
                    // Hessian: (new derivative, old derivative, components).
                    // Native Grad proxy: (components, old derivative).
                    if (primary->Dimensions().Size() == 0)
                        return hessian;
                    auto blocks = hessian->Reshape(
                        Array<int>{int(dim), int(dim), int(primary->Dimension())});
                    Array<int> dimensions{int(dim)};
                    dimensions += proxy->Dimensions();
                    return SymbolicEinsumCF("abc->acb", {blocks})
                        ->Reshape(dimensions);
                }
            }
            return NormalizeDerivativeSlots(
                ProxyDirection(*proxy, surface ? "Gradboundary" : "Grad"),
                var,
                dim,
                1,
                true);
        }
        return GradCF(var, dim, surface);
    }

    shared_ptr<CoefficientFunction> DerivativeDirection(
        const shared_ptr<CoefficientFunction> &var,
        const shared_ptr<CoefficientFunction> &derivative,
        size_t direction)
    {
        if (var->Dimensions().Size() == 0)
            return MakeComponentCoefficientFunction(derivative, int(direction));

        Array<shared_ptr<CoefficientFunction>> components(var->Dimension());
        for (size_t component = 0; component < var->Dimension(); component++)
            components[component] = MakeComponentCoefficientFunction(
                derivative,
                int(direction * var->Dimension() + component));
        return MakeVectorialCoefficientFunction(std::move(components))
            ->Reshape(var->Dimensions());
    }

    class ChainRuleVariable : public CoefficientFunctionNoDerivative
    {
    public:
        explicit ChainRuleVariable(const CoefficientFunction &value)
            : CoefficientFunctionNoDerivative(value.Dimension(), value.IsComplex())
        {
            SetDimensions(value.Dimensions());
        }

        using CoefficientFunctionNoDerivative::Evaluate;

        double Evaluate(const BaseMappedIntegrationPoint &) const override
        {
            throw Exception("GradCF: a temporary chain-rule variable reached evaluation");
        }
    };

    shared_ptr<CoefficientFunction> SymbolicGradByChainRule(const shared_ptr<CoefficientFunction> &cf,
                                                            size_t dim,
                                                            bool surface)
    {
        Array<shared_ptr<CoefficientFunction>> vars;
        set<const CoefficientFunction *> seen;

        // A retained differential expression is itself a spatial-chain-rule
        // variable. Descending into its evaluator would lose that identity and
        // differentiate a different graph. Visit every shared node only once.
        function<void(shared_ptr<CoefficientFunction>)> collect = [&](auto node)
        {
            if (!node || !seen.insert(node.get()).second)
                return;
            auto symbolic = dynamic_pointer_cast<SymbolicExpressionCoefficientFunction>(node);
            auto inputs = symbolic ? Array<shared_ptr<CoefficientFunction>>(symbolic->SemanticOperands())
                                   : node->InputCoefficientFunctions();
            if (dynamic_pointer_cast<SymbolicDerivativeCoefficientFunction>(node) || inputs.Size() == 0)
                vars.Append(node);
            else
                for (auto input : inputs)
                    collect(input);
        };
        collect(cf);

        // Each leaf has its own derivative in the spatial chain rule.
        // Mask derivative leaves that would also respond to Diff on their
        // input, then restore their values in the resulting graph.
        Array<shared_ptr<CoefficientFunction>> arguments(vars);
        CoefficientFunction::T_Transform detach, restore;
        for (size_t i = 0; i < vars.Size(); ++i)
        {
            auto var = vars[i];
            bool dependent_leaf = false;
            if (auto derivative = dynamic_pointer_cast<SymbolicDerivativeCoefficientFunction>(var))
                TraverseSemanticDAG(derivative->SemanticOperands()[0],
                    [&](CoefficientFunction &input) { dependent_leaf |= seen.count(&input) != 0; });
            else if (auto proxy = dynamic_pointer_cast<ProxyFunction>(var))
                for (auto primary = proxy->Primary(); primary; primary = primary->Primary())
                    dependent_leaf |= seen.count(primary.get()) != 0;
            if (dependent_leaf)
            {
                auto independent = make_shared<ChainRuleVariable>(*var);
                arguments[i] = independent;
                detach.replace.emplace(var, independent);
                restore.replace.emplace(independent, var);
            }
        }
        auto expression = detach.replace.empty() ? cf : cf->Transform(detach);

        Array<shared_ptr<CoefficientFunction>> derivatives;
        for (auto var : vars)
            derivatives.Append(DerivativeOfVariable(var, dim, surface));

        Array<shared_ptr<CoefficientFunction>> comps(dim);
        for (size_t d = 0; d < dim; d++)
        {
            comps[d] = ZeroCF(cf->Dimensions());
            for (size_t i = 0; i < vars.Size(); ++i)
            {
                auto direction = DerivativeDirection(vars[i], derivatives[i], d);
                comps[d] = comps[d] + expression->Diff(arguments[i].get(), direction);
            }
        }

        auto result = MakeVectorialCoefficientFunction(std::move(comps));
        if (!restore.replace.empty())
            result = result->Transform(restore);
        return result->Reshape(DerivativeFirstDimensions(cf, dim, 1));
    }

    shared_ptr<CoefficientFunction>
    SymbolicDerivativeCoefficientFunction::NestedGradient(
        int next_dim, bool next_surface) const
    {
        if (order != 1 || dim != next_dim || surface != next_surface)
            throw Exception("GradCF: this nested symbolic derivative requires a higher native operator");

        try
        {
            return HesseCF(operands[0], dim, surface);
        }
        catch (const Exception &)
        {
            const auto proxies = GetProxyInfo(operands[0]);
            if (surface || proxies.has_trial == proxies.has_test)
                throw;
        }

        // Differentiate the first volume-gradient evaluator when NGSolve
        // supplies Hessians for its proxies but not for the full expression.
        // Keep the first gradient as an operand for Diff and Replace.
        auto value = SymbolicGradByChainRule(NativeCoefficientValue(evaluator),
                                             dim, false);
        auto gradient = std::const_pointer_cast<CoefficientFunction>(shared_from_this());
        return make_shared<SymbolicDerivativeCoefficientFunction>(
            gradient, dim, 1, false, value);
    }

    shared_ptr<CoefficientFunction> ProjectSecondDerivativeSlotToBoundary(
        const shared_ptr<CoefficientFunction> &hessian,
        const shared_ptr<CoefficientFunction> &cf,
        size_t dim)
    {
        auto normal = NormalVectorCF(int(dim));
        auto normal_column = normal->Reshape(Array<int>{int(dim), 1});
        auto projection = IdentityCF(int(dim)) - normal_column * TransposeCF(normal_column);
        const int value_dimension = cf->Dimension();
        // Move value components before both derivative slots, then use the
        // second derivative as the matrix column. Matrix transposes preserve
        // graph replacement, which native tensor-subviews do not implement.
        auto rows = TransposeCF(hessian->Reshape(
                                   Array<int>{int(dim * dim), value_dimension}))
                        ->Reshape(Array<int>{value_dimension * int(dim), int(dim)});
        auto projected = rows * projection;
        return TransposeCF(projected->Reshape(
                               Array<int>{value_dimension, int(dim * dim)}))
            ->Reshape(DerivativeFirstDimensions(cf, dim, 2));
    }

    shared_ptr<CoefficientFunction> GradCF(
        const shared_ptr<CoefficientFunction> &cf,
        int dim,
        bool surface)
    {
        if (!cf)
            throw Exception("GradCF: input coefficient is null");
        if (dim < 1 || dim > 3)
            throw Exception("GradCF: only dimensions 1,2,3 supported");
        if (surface && dim < 2)
            throw Exception("GradCF(surface): only dimensions 2,3 supported");

        if (auto derivative = dynamic_pointer_cast<SymbolicDerivativeCoefficientFunction>(cf))
            return derivative->NestedGradient(dim, surface);

        // Keep zero-valued expressions with semantic dependencies.
        if (IsConstantZero(cf))
        {
            Array<int> resultdims = {int(dim)};
            resultdims += cf->Dimensions();
            return ZeroCF(resultdims);
        }

        // Keep the semantic expression as the differentiation operand, but
        // build the numerical derivative from its already optimized evaluator.
        auto native_cf = NativeCoefficientValue(cf);
        auto proxy_info = GetProxyInfo(native_cf);
        if (native_cf != cf && !proxy_info.has_trial && !proxy_info.has_test)
            return make_shared<SymbolicDerivativeCoefficientFunction>(
                cf, dim, 1, surface, GradCF(native_cf, dim, surface));

        if (proxy_info.has_trial && proxy_info.has_test)
            throw Exception("GradCF: expressions containing trial and test functions in the same GradCF are not supported yet");

        if (proxy_info.has_trial || proxy_info.has_test)
        {
            auto expression = cf;
            while (auto tensor = dynamic_pointer_cast<TensorFieldCoefficientFunction>(expression))
                expression = tensor->GetFullCoefficient();
            try
            {
                expression->SetSpaceDim(int(dim));
                auto value = NormalizeDerivativeSlots(expression->Operator(surface ? "Gradboundary" : "Grad"),
                                                      cf, dim, 1, true);
                // Keep the public GradProxy alias for direct native proxies.
                if (dynamic_pointer_cast<ProxyFunction>(cf))
                    return value;
                return make_shared<SymbolicDerivativeCoefficientFunction>(cf, dim, 1, surface, value);
            }
            catch (const Exception &)
            {
                // Fall back when this proxy type has no native operator.
            }
            auto value = NormalizeDerivativeSlots(SymbolicGradByChainRule(expression, dim, surface), cf, dim, 1);
            return make_shared<SymbolicDerivativeCoefficientFunction>(cf, dim, 1, surface, value);
        }
        else
            switch (dim)
            {
            case 1:
                return make_shared<GradCoefficientFunction<1>>(cf, surface);
            case 2:
                return make_shared<GradCoefficientFunction<2>>(cf, surface);
            default:
                return make_shared<GradCoefficientFunction<3>>(cf, surface);
            }
    }

    shared_ptr<CoefficientFunction> HesseCF(const shared_ptr<CoefficientFunction> &cf, size_t dim, bool boundary)
    {
        if (!cf)
            throw Exception("HesseCF: input coefficient is null");
        if (dim < 1 || dim > 3)
            throw Exception("HesseCF: only dimensions 1,2,3 supported");
        if (boundary && dim < 2)
            throw Exception("HesseCF(boundary): only dimensions 2,3 supported");

        if (IsConstantZero(cf))
        {
            Array<int> resultdims = {int(dim), int(dim)};
            resultdims += cf->Dimensions();
            return ZeroCF(resultdims);
        }

        auto native_cf = NativeCoefficientValue(cf);
        if (native_cf != cf)
            return make_shared<SymbolicDerivativeCoefficientFunction>(
                cf, int(dim), 2, boundary, HesseCF(native_cf, dim, boundary));

        auto proxy_info = GetProxyInfo(cf);

        if (proxy_info.has_trial && proxy_info.has_test)
            throw Exception("HesseCF: expressions containing trial and test functions in the same HesseCF are not supported yet");

        if (proxy_info.has_trial || proxy_info.has_test)
        {
            string opname = boundary ? "hesseboundary" : "hesse";
            auto native_input = cf;
            while (auto tensor = dynamic_pointer_cast<TensorFieldCoefficientFunction>(native_input))
                native_input = tensor->GetFullCoefficient();
            auto wrap = [&](shared_ptr<CoefficientFunction> value) -> shared_ptr<CoefficientFunction>
            {
                if (dynamic_pointer_cast<ProxyFunction>(cf))
                    return value;
                return make_shared<SymbolicDerivativeCoefficientFunction>(cf, dim, 2, boundary, value);
            };
            try
            {
                native_input->SetSpaceDim(int(dim));
                return wrap(NormalizeDerivativeSlots(
                    native_input->Operator(opname), cf, dim, 2, true));
            }
            catch (const Exception &e)
            {
                // H1(dim=...) exposes a scalar Hessian evaluator even though
                // its identity and gradient evaluators are block-valued.
                // Rebuild that direct proxy operator with one scalar Hessian
                // block per component. BlockDifferentialOperator stores the
                // differential-operator slots before the component slot.
                if (auto proxy = dynamic_pointer_cast<ProxyFunction>(native_input))
                {
                    auto evaluator = proxy->GetAdditionalEvaluator(opname);
                    if (evaluator && evaluator->Dim() == dim * dim && cf->Dimension() > 1)
                    {
                        auto block_evaluator =
                            make_shared<BlockDifferentialOperator>(
                                evaluator, cf->Dimension());
                        return wrap(NormalizeDerivativeSlots(
                            proxy->Operator(block_evaluator),
                            cf,
                            dim,
                            2,
                            false));
                    }
                }
                throw Exception(string("HesseCF: symbolic proxy Hessian requires Operator(\"") +
                                opname + string("\") support for the full expression. Original error: ") +
                                e.What());
            }
        }

        auto hessian = NormalizeDerivativeSlots(
            GradCF(GradCF(cf, dim, boundary), dim, boundary),
            cf,
            dim,
            2);
        return boundary
                   ? ProjectSecondDerivativeSlotToBoundary(hessian, cf, dim)
                   : hessian;
    }

    static ngcore::RegisterClassForArchive<
        GradCoefficientFunction<1>, CoefficientFunction>
        reg_grad_cf_1;
    static ngcore::RegisterClassForArchive<
        GradCoefficientFunction<2>, CoefficientFunction>
        reg_grad_cf_2;
    static ngcore::RegisterClassForArchive<
        GradCoefficientFunction<3>, CoefficientFunction>
        reg_grad_cf_3;

}

void ExportGradCF(py::module m)
{
    using namespace ngfem;

    m.attr("GradProxy") =
        py::module_::import("ngsolve.comp").attr("ProxyFunction");
    m.def(
        "GradCF",
        [](shared_ptr<CoefficientFunction> cf, int dim, bool surface)
        {
            return GradCF(cf, dim, surface);
        },
        R"doc(
Differentiate a coefficient function in physical coordinates.

The derivative direction is the first result axis, so the output dimensions
are ``(dim, *cf.dims)``. Proxy expressions use NGSolve's symbolic gradient
operators. Pure coefficient graphs use fourth-order numerical differentiation.
On a true boundary (``ds``), full numerical gradients are evaluated from the
adjacent volume element, retaining normal derivatives. At material interfaces,
the first adjacent element on which the input is defined is used, following
NGSolve's ``BoundaryFromVolumeCF`` convention.
With ``surface=True``, the result is the tangential surface gradient in ambient
coordinates.
)doc",
        py::arg("cf"),
        py::arg("dim"),
        py::arg("surface") = false);
    m.def(
        "HesseCF",
        [](shared_ptr<CoefficientFunction> cf, int dim, bool boundary)
        {
            return HesseCF(cf, dim, boundary);
        },
        R"doc(
Return the physical Hessian with derivative axes first.

Pure coefficient graphs and direct ``VectorH1`` or ``H1(dim=...)`` proxies are
supported. Composite proxy expressions require NGSolve to provide the
corresponding native Hessian operator. With ``boundary=True``, return the
tangential boundary Hessian in ambient coordinates.
)doc",
        py::arg("cf"),
        py::arg("dim"),
        py::arg("boundary") = false);
}
