#include "coefficient_grad_stencil.hpp"
#include "tensor_fields.hpp"
#include "symbolic_expression.hpp"
#include <core/register_archive.hpp>
#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <set>
#include <typeindex>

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
            if (order != 1)
                return HesseCF(inputs[0], dim, surface);

            auto value = GradCF(inputs[0], dim, surface);
            // A raw direction or replacement may reduce a symbolic surface
            // gradient to a stencil. Keep its operand so NestedGradient still
            // projects the older derivative slot on curved boundaries.
            if (surface && (dynamic_cast<GradCoefficientFunction<2> *>(value.get()) ||
                            dynamic_cast<GradCoefficientFunction<3> *>(value.get())))
                return make_shared<SymbolicDerivativeCoefficientFunction>(
                    inputs[0], dim, order, surface, value);
            return value;
        }

    public:
        SymbolicDerivativeCoefficientFunction(shared_ptr<CoefficientFunction> input,
                                              int adim, int aorder, bool asurface, shared_ptr<CoefficientFunction> value)
            : SymbolicExpressionCoefficientFunction({input}, value, value),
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
            if (IsEvaluatorDerivedProxy(var))
                return evaluator->Diff(var, dir);
            return Rebuild({operands[0]->Diff(var, dir)});
        }
        bool IsSurfaceGradient(int space_dim) const
        {
            return order == 1 && surface && dim == space_dim;
        }
        shared_ptr<CoefficientFunction> NestedGradient(int next_dim, bool next_surface) const;
    };

    static ngcore::RegisterClassForArchive<SymbolicDerivativeCoefficientFunction,
                                           CoefficientFunction>
        reg_symbolic_derivative;

    // The projected evaluator contains a mesh normal that NGSolve cannot
    // archive. Reconstruct it from the inner gradient on deserialization.
    class NestedSurfaceGradientCF final : public SymbolicDerivativeCoefficientFunction
    {
        static shared_ptr<CoefficientFunction> MakeEvaluator(
            const shared_ptr<CoefficientFunction> &gradient, int dim)
        {
            auto first = dynamic_pointer_cast<SymbolicDerivativeCoefficientFunction>(gradient);
            if (!first || !first->IsSurfaceGradient(dim))
                throw Exception("NestedSurfaceGradientCF: expected a surface gradient");
            return HesseCF(first->SemanticOperands()[0], dim, true);
        }

    public:
        NestedSurfaceGradientCF(shared_ptr<CoefficientFunction> gradient, int dim)
            : SymbolicDerivativeCoefficientFunction(gradient, dim, 1, true,
                                                    MakeEvaluator(gradient, dim)) {}
        auto GetCArgs() const { return tuple{operands[0], Dimensions()[0]}; }
    };

    static ngcore::RegisterClassForArchive<NestedSurfaceGradientCF, CoefficientFunction>
        reg_nested_surface_gradient;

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
        auto gradient = std::const_pointer_cast<CoefficientFunction>(shared_from_this());
        const auto proxies = GetProxyInfo(operands[0]);
        if (!proxies.has_trial && !proxies.has_test)
        {
            // Keep the derivative as a symbolic operand. Its numerical value
            // can be differentiated again without a higher-order FE operator.
            if (next_surface && IsSurfaceGradient(next_dim))
                return make_shared<NestedSurfaceGradientCF>(gradient, dim);
            return make_shared<SymbolicDerivativeCoefficientFunction>(
                gradient, next_dim, 1, next_surface, GradCF(evaluator, next_dim, next_surface));
        }
        if (order != 1 || dim != next_dim || surface != next_surface)
            throw Exception("GradCF: this nested symbolic derivative requires a higher native operator");

        try
        {
            return HesseCF(operands[0], dim, surface);
        }
        catch (const Exception &)
        {
            if (surface || proxies.has_trial == proxies.has_test)
                throw;
        }

        // Differentiate the first volume-gradient evaluator when NGSolve
        // supplies Hessians for its proxies but not for the full expression.
        // Keep the first gradient as an operand for Diff and Replace.
        auto value = SymbolicGradByChainRule(NativeCoefficientValue(evaluator),
                                             dim, false);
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

    static shared_ptr<CoefficientFunction> StencilGrad(
        const shared_ptr<CoefficientFunction> &cf, int dim, bool surface = false)
    {
        switch (dim)
        {
        case 1: return make_shared<GradCoefficientFunction<1>>(cf, surface);
        case 2: return make_shared<GradCoefficientFunction<2>>(cf, surface);
        default: return make_shared<GradCoefficientFunction<3>>(cf, surface);
        }
    }

    namespace coefficient_grad_internal
    {
        class TetrahedronEdgeGradientCF
            : public T_CoefficientFunction<TetrahedronEdgeGradientCF, CoefficientFunctionNoDerivative>
        {
            using BASE = T_CoefficientFunction<TetrahedronEdgeGradientCF, CoefficientFunctionNoDerivative>;
            shared_ptr<CoefficientFunction> scalar;

            static bool IsComplexScalar(const shared_ptr<CoefficientFunction> &value)
            {
                if (!value || value->Dimensions().Size() != 0)
                    throw Exception("CovDerivative(BBND): expected a scalar edge component");
                const auto proxies = GetProxyInfo(value);
                if (proxies.has_trial || proxies.has_test)
                    throw Exception("CovDerivative(BBND): trial and test proxies are not supported");
                return value->IsComplex();
            }

            template <typename T, ORDERING ORD>
            void EvaluateEdge(const BaseMappedIntegrationRule &bmir,
                              BareSliceMatrix<T, ORD> values) const
            {
                const auto &trafo = bmir.GetTransformation();
                if (bmir.DimSpace() != 3 || bmir.DimElement() != 3 ||
                    trafo.GetElementType() != ET_TET || bmir.IsComplex())
                    throw Exception("CovDerivative(BBND): expected a real tetrahedral element edge rule");

                const auto &mir = static_cast<const MappedIntegrationRule<3, 3> &>(bmir);
                auto &lh = TLHeap();
                HeapReset reset(lh);
                const auto edges = ElementTopology::GetEdges(ET_TET);
                const auto vertices = ElementTopology::GetVertices<3>(ET_TET);
                constexpr double step = GradCoefficientFunction<3>::eps();
                constexpr size_t stencil_size = 5;
                IntegrationRule stencil(stencil_size * mir.Size(), lh);
                FlatVector<Vec<3>> tangential_inverse(mir.Size(), lh);
                FlatVector<int> side(mir.Size(), lh);

                for (size_t i = 0; i < mir.Size(); ++i)
                {
                    const auto &point = mir[i].IP();
                    const int edge = point.FacetNr();
                    if (point.VB() != BBND || edge < 0 || size_t(edge) >= edges.Size())
                        throw Exception("CovDerivative(BBND): use dx(element_vb=BBND) on tetrahedral elements");

                    const Vec<3> origin = vertices(edges[edge][0]);
                    const Vec<3> direction = vertices(edges[edge][1]) - origin;
                    const Vec<3> offset = point.Point() - origin;
                    const double s = std::clamp(InnerProduct(offset, direction) /
                                                    InnerProduct(direction, direction),
                                                0.0, 1.0);
                    const Vec<3> tangent = mir[i].GetJacobian() * direction;
                    tangential_inverse(i) = (1.0 / InnerProduct(tangent, tangent)) * tangent;

                    // At endpoints use a fourth-order one-sided stencil.
                    side(i) = s < 2 * step ? 1 : (s > 1 - 2 * step ? -1 : 0);
                    for (size_t j = 0; j < stencil_size; ++j)
                    {
                        const int delta = side(i) ? side(i) * int(j) : int(j) - 2;
                        auto &sample = stencil[stencil_size * i + j];
                        sample = point;
                        sample.Point() = origin + (s + delta * step) * direction;
                    }
                }

                MappedIntegrationRule<3, 3> mapped(stencil, trafo, lh);
                FlatMatrix<T, ORD> samples(1, stencil.Size(), lh);
                {
                    auto reset_userdata = trafo.PushUserData();
                    scalar->Evaluate(mapped, samples);
                }
                for (size_t i = 0; i < mir.Size(); ++i)
                {
                    const size_t j = stencil_size * i;
                    T derivative;
                    if (side(i))
                    {
                        const T base = samples(0, j);
                        derivative = double(side(i)) *
                            (48.0 * (samples(0, j + 1) - base) -
                             36.0 * (samples(0, j + 2) - base) +
                             16.0 * (samples(0, j + 3) - base) -
                              3.0 * (samples(0, j + 4) - base));
                    }
                    else
                        derivative = 8.0 * (samples(0, j + 3) - samples(0, j + 1)) -
                                     (samples(0, j + 4) - samples(0, j));
                    derivative /= 12 * step;
                    for (int axis = 0; axis < 3; ++axis)
                        values(axis, i) = derivative * tangential_inverse(i)(axis);
                }
            }

        public:
            explicit TetrahedronEdgeGradientCF(shared_ptr<CoefficientFunction> value)
                : BASE(3, IsComplexScalar(value)), scalar(std::move(value))
            {
                SetDimensions(Array<int>{3});
            }

            string GetDescription() const override { return "TetrahedronEdgeGradientCF"; }
            auto GetCArgs() const { return tuple{scalar}; }
            Array<shared_ptr<CoefficientFunction>> InputCoefficientFunctions() const override
            {
                return {scalar};
            }
            bool UsesInputValues() const override { return false; }
            bool RestrictsDefinition() const override { return scalar->DefinitionRestricted(); }
            bool LocallyDefinedOn(const ElementTransformation &trafo) const override
            {
                return scalar->DefinedOn(trafo);
            }
            bool DefinedOn(const ElementTransformation &trafo) override
            {
                return LocallyDefinedOn(trafo);
            }

            shared_ptr<CoefficientFunction> Transform(T_Transform &transformation) const override
            {
                auto self = std::const_pointer_cast<CoefficientFunction>(shared_from_this());
                if (transformation.cache.count(self))
                    return transformation.cache[self];
                if (transformation.replace.count(self))
                    return transformation.replace[self];
                auto transformed = TetrahedronEdgeGradient(scalar->Transform(transformation));
                return transformation.cache[self] = transformed;
            }

            shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                                 shared_ptr<CoefficientFunction> dir) const override
            {
                if (this == var)
                    return dir;
                return TetrahedronEdgeGradient(scalar->Diff(var, std::move(dir)));
            }

            using BASE::Evaluate;
            template <typename MIR, typename T, ORDERING ORD>
            void T_Evaluate(const MIR &mir, BareSliceMatrix<T, ORD> values) const
            {
                if constexpr (std::is_same_v<MIR, SIMD_BaseMappedIntegrationRule>)
                    throw ExceptionNOSIMD("CovDerivative(BBND) uses a scalar edge stencil");
                else if constexpr (std::is_same_v<T, double> || std::is_same_v<T, Complex>)
                    EvaluateEdge(mir, values);
                // The input is proxy-free. Assembly may still differentiate
                // other factors in the integrand with respect to its proxies.
                else if constexpr (ORD == ColMajor)
                    CoefficientFunctionNoDerivative::Evaluate(mir, Trans(values));
                else
                    CoefficientFunctionNoDerivative::Evaluate(mir, values);
            }

            template <typename MIR, typename T, ORDERING ORD>
            void T_Evaluate(const MIR &mir, FlatArray<BareSliceMatrix<T, ORD>>,
                            BareSliceMatrix<T, ORD> values) const
            {
                T_Evaluate(mir, values);
            }
        };

        static ngcore::RegisterClassForArchive<TetrahedronEdgeGradientCF, CoefficientFunction>
            reg_tetrahedron_edge_gradient;

        shared_ptr<CoefficientFunction> TetrahedronEdgeGradient(shared_ptr<CoefficientFunction> scalar)
        {
            return make_shared<TetrahedronEdgeGradientCF>(std::move(scalar));
        }
    }

    static const std::set<std::type_index> &CoordinateAlgebraTypes()
    {
        static const auto types = [] {
            auto x = MakeCoordinateCoefficientFunction(0);
            auto y = MakeCoordinateCoefficientFunction(1);
            auto two = make_shared<ConstantCoefficientFunction>(2.0);
            auto v = MakeVectorialCoefficientFunction({x, y});
            auto w = MakeVectorialCoefficientFunction({y, x});
            auto matrix = v->Reshape(Array<int>{1, 2});
            auto parameter = make_shared<ParameterCoefficientFunction<double>>(2.0);
            // Discover the native types through public factories. Each of
            // these algebra operations implements the spatial chain rule.
            // An opaque node can return a shaped zero from Diff, so checking
            // the leaves or whether Diff throws would be insufficient.
            Array<shared_ptr<CoefficientFunction>> examples{
                x, two, parameter, ZeroCF(Array<int>{}), IdentityCF(2),
                x+y, x-y, x*y, x/y, two*x, -x,
                v, matrix, v+w, v-w, two*v, -v, x*v, v*x, v/x,
                MakeComponentCoefficientFunction(x*v, 0),
                MakeSubTensorCoefficientFunction(matrix, 0, {2}, {1})};
            std::set<std::type_index> result;
            for (const auto &example : examples)
            {
                const auto *node = example.get();
                result.emplace(typeid(*node));
            }
            return result;
        }();
        return types;
    }

    // Directional Diff unfolds shared inputs. For larger expression trees
    // use one native Jacobian cache per physical direction instead.
    static constexpr size_t coordinate_tree_limit = 256;

    struct CoordinateDiffGraph
    {
        std::map<const CoefficientFunction *, size_t> tree_sizes;
        std::array<const CoefficientFunction *, 3> variables{};
        bool can_cache = true;
    };

    static size_t CoordinateTreeSize(
        const shared_ptr<CoefficientFunction> &cf,
        const Array<shared_ptr<CoefficientFunction>> &coordinates,
        const shared_ptr<CoefficientFunction> &one, int dim,
        CoordinateDiffGraph &graph)
    {
        if (!cf || cf->IsComplex())
            return 0;
        const auto *node = cf.get();
        if (auto it = graph.tree_sizes.find(node); it != graph.tree_sizes.end())
            return it->second;
        const auto &type = typeid(*node);
        if (!CoordinateAlgebraTypes().count(type))
            return 0;
        const auto *coordinate = coordinates[0].get();
        if (type == typeid(*coordinate))
            for (int axis = 0; axis < coordinates.Size(); ++axis)
                if (!cf->Diff(coordinates[axis].get(), one)->IsZeroCF())
                {
                    if (axis >= dim)
                        return 0;
                    // Native DiffJacobi identifies a coordinate by address,
                    // while directional Diff identifies its physical axis.
                    auto &variable = graph.variables[axis];
                    if (variable && variable != node)
                        graph.can_cache = false;
                    variable = node;
                    break;
                }
        if (cf->Dimensions().Size() > 0)
        {
            // Native componentwise vector products and quotients implement
            // their Jacobian via uncached directional Diff.
            static const auto product = coordinates[0] * coordinates[1];
            static const auto quotient = coordinates[0] / coordinates[1];
            const auto *mul = product.get(), *div = quotient.get();
            if (type == typeid(*mul) || type == typeid(*div))
                graph.can_cache = false;
        }
        size_t tree_size = 1;
        for (const auto &input : cf->InputCoefficientFunctions())
        {
            auto child_size = CoordinateTreeSize(input, coordinates, one, dim, graph);
            if (!child_size)
                return 0;
            tree_size = std::min(coordinate_tree_limit, tree_size + child_size);
        }
        return graph.tree_sizes[node] = tree_size;
    }

    static void CheckCoordinateDerivativeRule(
        const ElementTransformation &trafo, int space_dim, int element_dim,
        int dim)
    {
        if (space_dim != dim || (element_dim != dim && element_dim != dim - 1))
            throw Exception("GradCF: mapped integration rule has incompatible dimensions");
        if (element_dim != dim)
            RequireAdjacentGradientVolume(trafo);
        if (trafo.IsComplex())
            throw Exception("GradCF: complex mapped integration rule requires complex output");
    }

    class CoordinateDerivativeValue : public T_CoefficientFunction<CoordinateDerivativeValue>
    {
        using BASE = T_CoefficientFunction<CoordinateDerivativeValue>;
        shared_ptr<CoefficientFunction> exact, stencil;
        int dim;

    public:
        CoordinateDerivativeValue(shared_ptr<CoefficientFunction> aexact,
                                  shared_ptr<CoefficientFunction> astencil, int adim)
            : BASE(aexact->Dimension()), exact(std::move(aexact)),
              stencil(std::move(astencil)), dim(adim)
        {
            SetDimensions(exact->Dimensions());
        }

        auto GetCArgs() const { return tuple{exact, stencil, dim}; }
        string GetDescription() const override { return "CoordinateDerivativeValue"; }
        int AmbientDimension() const { return dim; }
        shared_ptr<CoefficientFunction> ExactValue() const { return exact; }
        Array<shared_ptr<CoefficientFunction>> InputCoefficientFunctions() const override
        {
            return {exact};
        }

        shared_ptr<CoefficientFunction> DiffJacobi(const CoefficientFunction *var,
                                                    T_DJC &cache) const override
        {
            // The exact coordinate graph contains no finite-element proxies.
            if (dynamic_cast<const ProxyFunction *>(var))
            {
                Array<int> shape(Dimensions());
                shape.Append(var->Dimensions());
                return ZeroCF(shape);
            }
            return CoefficientFunction::DiffJacobi(var, cache);
        }

        using BASE::Evaluate;
        double Evaluate(const BaseMappedIntegrationPoint &) const override
        {
            throw Exception("GradCF: scalar evaluation is not supported");
        }

        template <typename MIR, typename T, ORDERING ORD>
        void T_Evaluate(const MIR &mir, BareSliceMatrix<T, ORD> values) const
        {
            if (mir.IsComplex())
                return stencil->Evaluate(mir, values);
            CheckCoordinateDerivativeRule(mir.GetTransformation(), mir.DimSpace(),
                                          mir.DimElement(), dim);
            exact->Evaluate(mir, values);
        }

        template <typename MIR, typename T, ORDERING ORD>
        void T_Evaluate(const MIR &mir, FlatArray<BareSliceMatrix<T, ORD>> inputs,
                        BareSliceMatrix<T, ORD> values) const
        {
            if (mir.IsComplex())
                return T_Evaluate(mir, values);
            CheckCoordinateDerivativeRule(mir.GetTransformation(), mir.DimSpace(),
                                          mir.DimElement(), dim);
            for (size_t ip = 0; ip < mir.Size(); ++ip)
                for (int i = 0; i < Dimension(); ++i)
                    values(i, ip) = inputs[0](i, ip);
        }

        using BASE::NonZeroPattern;
        void NonZeroPattern(const ProxyUserData &,
                            FlatArray<FlatVector<AutoDiffDiff<1, NonZero>>> inputs,
                            FlatVector<AutoDiffDiff<1, NonZero>> values) const override
        {
            values = inputs[0];
        }

        void GenerateCode(Code &code, FlatArray<int> inputs, int index) const override
        {
            // Complex code can be evaluated on a complex mapping, where the
            // stencil retains the existing coefficient and map semantics.
            if (code.res_type == code.GetType(true))
                return CoefficientFunction::GenerateCode(code, inputs, index);

            auto check = code.AddPointer(
                reinterpret_cast<const void *>(&CheckCoordinateDerivativeRule));
            const auto dimension = ToString(dim);
            const auto check_rule =
                "if (mir.IsComplex() || mir.DimSpace() != " + dimension +
                " || mir.DimElement() != " + dimension + ") "
                "reinterpret_cast<void(*)(const ElementTransformation&,int,int,int)>(" +
                check + ")(mir.GetTransformation(), mir.DimSpace(), mir.DimElement()," +
                dimension + ");\n";
            // Check once per rule before reading coordinates, or inside the
            // branch if NGSolve evaluates a domain-wise child conditionally.
            if (code.in_branch)
                code.body += "if (i == 0) " + check_rule;
            else
                code.header += check_rule;
            code.Declare(index, Dimensions(), IsComplex());
            for (int i = 0; i < Dimension(); ++i)
                code.body += Var(index, i, Dimensions()).Assign(
                    Var(inputs[0], i, Dimensions()), false);
        }
    };

    class ExactSpatialDerivativeCF : public SymbolicExpressionCoefficientFunction
    {
        int dim, order;

        shared_ptr<CoefficientFunction> Rebuild(
            const Array<shared_ptr<CoefficientFunction>> &inputs) const override
        {
            return order == 1 ? GradCF(inputs[0], dim) : HesseCF(inputs[0], dim);
        }

    public:
        ExactSpatialDerivativeCF(shared_ptr<CoefficientFunction> input,
                                 int adim, int aorder,
                                 shared_ptr<CoefficientFunction> value)
            : SymbolicExpressionCoefficientFunction({input}, value, value),
              dim(adim), order(aorder)
        {}

        auto GetCArgs() const { return tuple{operands[0], dim, order, evaluator}; }
        string GetDescription() const override
        {
            return "ExactSpatialDerivativeCF<" + ToString(dim) + "," + ToString(order) + ">";
        }

        shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                            shared_ptr<CoefficientFunction> dir) const override
        {
            return this == var ? dir : Rebuild({operands[0]->Diff(var, dir)});
        }
    };

    static ngcore::RegisterClassForArchive<CoordinateDerivativeValue, CoefficientFunction>
        reg_coordinate_derivative_value;
    static ngcore::RegisterClassForArchive<ExactSpatialDerivativeCF, CoefficientFunction>
        reg_exact_spatial_derivative;

    shared_ptr<CoefficientFunction>
    coefficient_grad_internal::TryExactCoordinateDerivative(
        const shared_ptr<CoefficientFunction> &cf, int dim, int order)
    {
        static const Array<shared_ptr<CoefficientFunction>> coordinates{
            MakeCoordinateCoefficientFunction(0),
            MakeCoordinateCoefficientFunction(1),
            MakeCoordinateCoefficientFunction(2)};
        static const auto one = make_shared<ConstantCoefficientFunction>(1.0);
        auto input = cf;
        if (auto derivative = dynamic_pointer_cast<ExactSpatialDerivativeCF>(input))
            input = derivative->NativeEvaluator();
        if (auto coordinate = dynamic_pointer_cast<CoordinateDerivativeValue>(input))
        {
            if (coordinate->AmbientDimension() != dim)
                return nullptr;
            // Differentiate the exact evaluator, but keep its mapping guard
            // as the operand of the numerical fallback.
            input = coordinate->ExactValue();
        }
        CoordinateDiffGraph graph;
        shared_ptr<CoefficientFunction> value;
        try
        {
            auto tree_size = CoordinateTreeSize(input, coordinates, one, dim, graph);
            bool use_cache = tree_size == coordinate_tree_limit;
            if (!tree_size || (use_cache && !graph.can_cache))
                return nullptr;

            std::array<CoefficientFunction::T_DJC, 3> caches;
            auto partial = [&](const shared_ptr<CoefficientFunction> &coefficient, int axis)
            {
                if (!use_cache)
                    return coefficient->Diff(coordinates[axis].get(), one);
                if (const auto *variable = graph.variables[axis])
                    return coefficient->DiffJacobi(variable, caches[axis]);
                return ZeroCF(coefficient->Dimensions());
            };
            Array<shared_ptr<CoefficientFunction>> partials(dim);
            for (int i = 0; i < dim; ++i)
                partials[i] = partial(input, i);

            if (order == 2)
            {
                Array<shared_ptr<CoefficientFunction>> second_partials(dim * dim);
                for (int i = 0; i < dim; ++i)
                    for (int j = i; j < dim; ++j)
                        second_partials[i * dim + j] = second_partials[j * dim + i] =
                            partial(partials[j], i);
                partials = std::move(second_partials);
            }
            value = MakeVectorialCoefficientFunction(std::move(partials))
                        ->Reshape(DerivativeFirstDimensions(cf, dim, order));
        }
        catch (const Exception &)
        {
            return nullptr;
        }

        auto stencil = StencilGrad(cf, dim);
        if (order == 2)
            stencil = StencilGrad(stencil, dim);
        return make_shared<ExactSpatialDerivativeCF>(
            cf, dim, order, make_shared<CoordinateDerivativeValue>(
                std::move(value), std::move(stencil), dim));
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
            return ZeroCF(DerivativeFirstDimensions(cf, dim, 1));

        // Keep the semantic expression as the differentiation operand, but
        // build the derivative from its already optimized evaluator.
        auto native_cf = NativeCoefficientValue(cf);
        auto proxy_info = GetProxyInfo(native_cf);
        if (native_cf != cf && !proxy_info.has_trial && !proxy_info.has_test &&
            !dynamic_pointer_cast<ExactSpatialDerivativeCF>(cf))
            return make_shared<SymbolicDerivativeCoefficientFunction>(
                cf, dim, 1, surface, GradCF(native_cf, dim, surface));

        if (proxy_info.has_trial && proxy_info.has_test)
            throw Exception("GradCF: expressions containing trial and test functions in the same GradCF are not supported yet");

        if (proxy_info.has_trial || proxy_info.has_test)
        {
            auto expression = StripTensorMetadata(cf);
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
        if (!surface)
            if (auto exact = coefficient_grad_internal::TryExactCoordinateDerivative(
                    cf, dim, 1))
                return exact;
        return StencilGrad(cf, dim, surface);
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
            return ZeroCF(DerivativeFirstDimensions(cf, dim, 2));

        auto native_cf = NativeCoefficientValue(cf);
        if (native_cf != cf && !dynamic_pointer_cast<ExactSpatialDerivativeCF>(cf))
            return make_shared<SymbolicDerivativeCoefficientFunction>(
                cf, int(dim), 2, boundary, HesseCF(native_cf, dim, boundary));

        auto proxy_info = GetProxyInfo(cf);

        if (proxy_info.has_trial && proxy_info.has_test)
            throw Exception("HesseCF: expressions containing trial and test functions in the same HesseCF are not supported yet");

        if (proxy_info.has_trial || proxy_info.has_test)
        {
            string opname = boundary ? "hesseboundary" : "hesse";
            auto native_input = StripTensorMetadata(cf);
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

        if (!boundary)
            if (auto exact = coefficient_grad_internal::TryExactCoordinateDerivative(
                    cf, int(dim), 2))
                return exact;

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

void ExportGradCF(py::module_ m)
{
    using namespace ngfem;

    m.attr("GradProxy") =
        py::module_::import_("ngsolve.comp").attr("ProxyFunction");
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
operators. Supported real coordinate expressions use exact partial
derivatives when ``surface=False``. Other non-proxy coefficients use
fourth-order numerical differentiation.

Full gradients on a true boundary (``ds``) require an adjacent volume element
and retain normal derivatives. At material interfaces, the numerical stencil
uses the first adjacent element on which the input is defined, following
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
