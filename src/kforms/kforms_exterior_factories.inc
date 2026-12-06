// Implementation fragment included only by ../kforms.cpp.
// Compact and dense exterior-derivative factories.

namespace kforms_internal
{
    // Exterior-derivative factories and the exact dense fallback.
    shared_ptr<CoefficientFunction> CompactExteriorIndependentValue(
        const CompactKFormView &input)
    {
        auto gradient = GradCF(input.independent, input.dim);
        auto table = GetCompactExteriorDerivativeTable(
            input.dim, input.degree);
        return make_shared<
            CompactExteriorDerivativeIndependentCoefficientFunction>(
            std::move(gradient), input.degree, input.dim,
            std::move(table));
    }

    static shared_ptr<ngcomp::FESpace> PrimaryVolumeFESpace(
        const shared_ptr<CoefficientFunction> &field)
    {
        shared_ptr<ngcomp::FESpace> space;
        shared_ptr<DifferentialOperator> value;
        if (auto proxy = dynamic_pointer_cast<ProxyFunction>(field))
        {
            if (proxy->Primary() || proxy->IsOther() || proxy->OrderDt() != 0)
                return nullptr;
            space = proxy->GetFESpace();
            value = proxy->Evaluator();
        }
        else if (auto gf = dynamic_pointer_cast<ngcomp::GridFunction>(field))
        {
            space = gf->GetFESpace();
            value = gf->GetDifferentialOperator(VOL);
        }
        if (!space || !value || value != space->GetEvaluator(VOL))
            return nullptr;
        return space;
    }

    static bool IsVolumeSpace(const shared_ptr<ngcomp::FESpace> &space,
                              const std::type_info &type, int dim)
    {
        const auto *native = space.get();
        return native && typeid(*native) == type &&
               native->GetMeshAccess()->GetDimension() == dim;
    }

    static bool HasNativeFEExteriorDerivative(
        const shared_ptr<CoefficientFunction> &field,
        const std::type_info &space_type, int degree, int dim)
    {
        if (field->Dimensions() != (degree == 0 ? Array<int>{} : Array<int>{dim}))
            return false;
        auto space = PrimaryVolumeFESpace(field);
        if (!IsVolumeSpace(space, space_type, dim))
            return false;
        auto derivative = space->GetFluxEvaluator(VOL);
        const int count = int(GetFormBasis(dim, degree + 1)->IndependentSize());
        if (!derivative || derivative->VB() != VOL || derivative->Dim() != count)
            return false;
        auto proxy = dynamic_pointer_cast<ProxyFunction>(field);
        return !proxy || proxy->DerivEvaluator() == derivative;
    }

    // Convert between a Cartesian flux vector and compact two-form
    // components. The internal first-index-fast order maps (v_x,v_y,v_z)
    // to (-v_z,v_y,-v_x), so the same permutation converts back.
    static shared_ptr<CoefficientFunction> PermuteFluxTwoFormComponents(
        const shared_ptr<CoefficientFunction> &components)
    {
        if (components->Dimensions() != Array<int>{3})
            throw Exception("TwoForm: a 3D flux field must have three components");
        return MakeVectorialCoefficientFunction(
            {-MakeComponentCoefficientFunction(components, 2),
              MakeComponentCoefficientFunction(components, 1),
             -MakeComponentCoefficientFunction(components, 0)});
    }

    class HDivFluxComponentsCoefficientFunction
        : public SymbolicExpressionCoefficientFunction
    {
        shared_ptr<CoefficientFunction> Rebuild(
            const Array<shared_ptr<CoefficientFunction>> &inputs) const override
        {
            return make_shared<HDivFluxComponentsCoefficientFunction>(inputs[0]);
        }

    public:
        explicit HDivFluxComponentsCoefficientFunction(shared_ptr<CoefficientFunction> vector)
            : SymbolicExpressionCoefficientFunction(
                  {vector}, PermuteFluxTwoFormComponents(vector))
        {}

        auto GetCArgs() const { return tuple{operands[0]}; }
        string GetDescription() const override { return "HDivFluxComponentsCF"; }
        const shared_ptr<CoefficientFunction> &VectorField() const { return operands[0]; }

        shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                            shared_ptr<CoefficientFunction> dir) const override
        {
            if (this == var)
                return dir;
            auto variation = operands[0].get() == var
                                 ? std::move(dir) : operands[0]->Diff(var, std::move(dir));
            return Rebuild({variation});
        }
    };

    static ngcore::RegisterClassForArchive<HDivFluxComponentsCoefficientFunction,
                                           CoefficientFunction>
        reg_hdiv_flux_components;

    static shared_ptr<CoefficientFunction> TryHDivFluxTwoForm(
        const shared_ptr<CoefficientFunction> &cf, int dim)
    {
        if ((dim != -1 && dim != 3) || cf->Dimensions() != Array<int>{3} ||
            !IsVolumeSpace(PrimaryVolumeFESpace(cf),
                           typeid(ngcomp::HDivHighOrderFESpace), 3))
            return nullptr;
        auto independent = make_shared<HDivFluxComponentsCoefficientFunction>(cf);
        return KFormFromIndependentCF(independent, 2, 3)->GetFullCoefficient();
    }

    // A GridFunction's trace evaluator can return tangential or normal
    // values on a true boundary. Keep the existing full ambient derivative
    // there, and use the native derivative on its volume rules.
    class NativeFEExteriorDerivativeValue
        : public T_CoefficientFunction<NativeFEExteriorDerivativeValue,
                                       CoefficientFunctionNoDerivative>
    {
        using BASE = T_CoefficientFunction<NativeFEExteriorDerivativeValue,
                                           CoefficientFunctionNoDerivative>;
        shared_ptr<CoefficientFunction> native, fallback;
        shared_ptr<ngcomp::GridFunction> field;
        int dim;

    public:
        NativeFEExteriorDerivativeValue(shared_ptr<CoefficientFunction> anative,
                                       shared_ptr<CoefficientFunction> afallback,
                                       shared_ptr<ngcomp::GridFunction> afield, int adim)
            : BASE(afallback->Dimension(), afallback->IsComplex()),
              native(std::move(anative)), fallback(std::move(afallback)),
              field(std::move(afield)), dim(adim)
        {
            SetDimensions(fallback->Dimensions());
        }

        auto GetCArgs() const { return tuple{native, fallback, field, dim}; }
        string GetDescription() const override { return "NativeFEExteriorDerivativeValue"; }
        Array<shared_ptr<CoefficientFunction>> InputCoefficientFunctions() const override
        {
            // The original path owns the definition and context checks.
            return {fallback};
        }
        bool UsesInputValues() const override { return false; }
        bool RestrictsDefinition() const override { return fallback->DefinitionRestricted(); }
        bool LocallyDefinedOn(const ElementTransformation &trafo) const override
        {
            return fallback->DefinedOn(trafo);
        }
        using BASE::Evaluate;
        double Evaluate(const BaseMappedIntegrationPoint &ip) const override
        {
            if (Dimension() != 1)
                throw Exception("NativeFEExteriorDerivative: scalar evaluation requires one component");
            double result;
            Evaluate(ip, FlatVector<double>(1, &result));
            return result;
        }

        template <typename MIR, typename T, ORDERING ORD>
        void T_Evaluate(const MIR &rule, BareSliceMatrix<T, ORD> values) const
        {
            if constexpr (std::is_same_v<T, double> || std::is_same_v<T, Complex> ||
                          std::is_same_v<T, SIMD<double>> || std::is_same_v<T, SIMD<Complex>>)
            {
                const bool volume = !rule.IsComplex() && rule.DimSpace() == dim &&
                                    rule.DimElement() == dim &&
                                    rule.GetTransformation().GetMesh() ==
                                        field->GetFESpace()->GetMeshAccess().get();
                (volume ? native : fallback)->Evaluate(rule, values);
            }
            // This GridFunction is fixed during assembly. Lift its spatial
            // derivative into AD with zero variations in the trial function.
            else if constexpr (ORD == ColMajor)
                CoefficientFunctionNoDerivative::Evaluate(rule, Trans(values));
            else
                CoefficientFunctionNoDerivative::Evaluate(rule, values);
        }

        template <typename MIR, typename T, ORDERING ORD>
        void T_Evaluate(const MIR &rule, FlatArray<BareSliceMatrix<T, ORD>>,
                        BareSliceMatrix<T, ORD> values) const
        {
            T_Evaluate(rule, values);
        }
    };

    static ngcore::RegisterClassForArchive<NativeFEExteriorDerivativeValue,
                                           CoefficientFunction>
        reg_native_fe_exterior_derivative_value;

    static shared_ptr<CoefficientFunction> TryNativeFEExteriorDerivative(
        const shared_ptr<KFormCoefficientFunction> &form, const CompactKFormView &input)
    {
        const int dim = input.dim;
        const int degree = input.degree;
        if (dim < 1 || dim > 3)
            return nullptr;

        auto field = form->GetFullCoefficient();
        const auto *space_type = &typeid(ngcomp::H1HighOrderFESpace);
        if (degree == 1)
            space_type = &typeid(ngcomp::HCurlHighOrderFESpace);
        else if (degree == 2)
        {
            auto flux = dynamic_pointer_cast<HDivFluxComponentsCoefficientFunction>(
                input.independent);
            if (!flux || dim != 3)
                return nullptr;
            field = flux->VectorField();
            space_type = &typeid(ngcomp::HDivHighOrderFESpace);
        }
        else if (degree != 0)
            return nullptr;

        auto proxy = dynamic_pointer_cast<ProxyFunction>(field);
        if ((form->IsComplex() && (!proxy || degree == 0)) ||
            !HasNativeFEExteriorDerivative(field, *space_type, degree, dim))
            return nullptr;

        auto gf = dynamic_pointer_cast<ngcomp::GridFunction>(field);
        shared_ptr<CoefficientFunction> native;
        if (proxy)
            native = proxy->Deriv();
        else
            native = gf->Deriv();

        if (degree == 1 && dim == 3)
            native = PermuteFluxTwoFormComponents(native);
        else if (degree > 0)
            native = -native; // One independent component, with odd slot reversal.

        if (proxy)
            return native;
        auto fallback = CompactExteriorIndependentValue(input);
        if (native->Dimensions() != fallback->Dimensions())
            native = native->Reshape(fallback->Dimensions());
        return make_shared<NativeFEExteriorDerivativeValue>(
            std::move(native), std::move(fallback), std::move(gf), dim);
    }

    static shared_ptr<CoefficientFunction> TryNativeHCurlExteriorDerivativeSquared(
        const shared_ptr<KFormCoefficientFunction> &form, const CompactKFormView &input)
    {
        if (input.degree != 2 || input.dim != 3)
            return nullptr;
        auto exterior = GetCompactKFormOperation(form);
        auto source = exterior ? exterior->ExteriorDerivativeOperand() : nullptr;
        if (!source)
            return nullptr;
        auto proxy = dynamic_pointer_cast<ProxyFunction>(source->GetFullCoefficient());
        if (!proxy || !HasNativeFEExteriorDerivative(
                          proxy, typeid(ngcomp::HCurlHighOrderFESpace), 1, input.dim))
            return nullptr;

        // The native curl has zero divergence on the volume. Keep the
        // intermediate form in the outer operation so replacement rebuilds it.
        return form->IsComplex() ? MakeConstantCoefficientFunction(Complex(0.0))
                                 : ZeroCF(Array<int>{1});
    }

    shared_ptr<KFormCoefficientFunction>
    ExteriorDerivativeCompactKFormWithView(
        shared_ptr<KFormCoefficientFunction> form,
        CompactKFormView input)
    {
        const int dim = input.dim;
        const int output_degree = input.degree + 1;
        auto independent = TryNativeHCurlExteriorDerivativeSquared(form, input);
        if (!independent)
            independent = TryNativeFEExteriorDerivative(form, input);
        if (!independent)
            independent = IsConstantZero(input.independent)
                              ? ZeroCF(Array<int>{int(
                                    GetFormBasis(dim, output_degree)
                                        ->IndependentSize())})
                              : CompactExteriorIndependentValue(input);
        auto facade = make_shared<CompactKFormOperationCoefficientFunction>(
            int(CompactKFormOperation::ExteriorDerivative),
            Array<shared_ptr<CoefficientFunction>>{form},
            std::move(independent), output_degree, dim);
        return KFormCF(facade, output_degree, dim);
    }

    shared_ptr<KFormCoefficientFunction> ExteriorDerivativeDenseKForm(
        shared_ptr<KFormCoefficientFunction> form)
    {
        form = RequireCompactNonNull(std::move(form));
        const int dim = form->DimensionOfSpace();
        const int degree = form->Degree();
        if (degree + 1 > dim)
            return ZeroKForm(degree + 1, dim);
        auto gradient = GradCF(form, dim);
        auto alternating = AlternationCF(gradient, degree + 1, dim);
        auto scaled = ScaleCoefficientCF(
            alternating, ConstantCF(1.0 / double(Factorial(degree))));
        return KFormCF(scaled, degree + 1, dim);
    }

    size_t CompactExteriorDerivativeTableStorageBytesLowerBound(
        int dim, int degree)
    {
        return GetCompactExteriorDerivativeTable(dim, degree)
            ->OwnedStorageBytesLowerBound();
    }

} // namespace kforms_internal
