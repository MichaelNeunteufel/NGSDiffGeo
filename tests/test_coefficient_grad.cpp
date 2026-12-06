#include "coefficient_grad_stencil.hpp"

#include <elementtransformation.hpp>

#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace
{
    class DummyElementTransformation : public ngfem::ElementTransformation
    {
    public:
        DummyElementTransformation()
            : ngfem::ElementTransformation(
                  ngfem::ET_POINT, ngfem::VOL, 0, 0)
        {
        }

        void CalcJacobian(
            const ngfem::IntegrationPoint &,
            ngbla::FlatMatrix<double>) const override
        {
        }

        void CalcPoint(
            const ngfem::IntegrationPoint &,
            ngbla::FlatVector<double>) const override
        {
        }

        void CalcPointJacobian(
            const ngfem::IntegrationPoint &,
            ngbla::FlatVector<double>,
            ngbla::FlatMatrix<double>) const override
        {
        }

        void CalcMultiPointJacobian(
            const ngfem::IntegrationRule &,
            ngfem::BaseMappedIntegrationRule &) const override
        {
        }

        int SpaceDim() const override { return 0; }
        ngfem::VorB VB() const override { return ngfem::VOL; }

        ngfem::BaseMappedIntegrationPoint &operator()(
            const ngfem::IntegrationPoint &,
            ngcore::Allocator &) const override
        {
            throw ngstd::Exception("dummy transformation cannot map points");
        }

        ngfem::BaseMappedIntegrationRule &operator()(
            const ngfem::IntegrationRule &,
            ngcore::Allocator &) const override
        {
            throw ngstd::Exception("dummy transformation cannot map rules");
        }
    };

    class RestrictedConstantCoefficientFunction
        : public ngfem::CoefficientFunction
    {
    public:
        RestrictedConstantCoefficientFunction()
            : ngfem::CoefficientFunction(1)
        {
            elementwise_constant = true;
        }

        double Evaluate(
            const ngfem::BaseMappedIntegrationPoint &) const override
        {
            return 1.0;
        }

        bool DefinedOn(
            const ngfem::ElementTransformation &) override
        {
            return false;
        }

        void CalcEquivalenceKey() override
        {
            equivalence_key = "restricted-constant";
        }
    };

    void Require(bool condition)
    {
        if (!condition)
            throw std::runtime_error(
                "coefficient-gradient unit-test assertion failed");
    }

    void ExpectException(const std::function<void()> &function)
    {
        bool threw = false;
        try
        {
            function();
        }
        catch (const ngstd::Exception &)
        {
            threw = true;
        }
        Require(threw);
    }

    class CountingCoordinate
        : public ngfem::T_CoefficientFunction<CountingCoordinate>
    {
        std::shared_ptr<ngfem::CoefficientFunction> coordinate =
            ngfem::MakeCoordinateCoefficientFunction(0);

    public:
        mutable size_t calls = 0;

        CountingCoordinate() : T_CoefficientFunction(1) {}

        using T_CoefficientFunction::Evaluate;
        double Evaluate(const ngfem::BaseMappedIntegrationPoint &ip) const override
        {
            ++calls;
            return coordinate->Evaluate(ip);
        }

        template <typename MIR, typename T, ngbla::ORDERING ORD>
        void T_Evaluate(const MIR &ir, ngbla::BareSliceMatrix<T, ORD> values) const
        {
            ++calls;
            coordinate->Evaluate(ir, values);
        }

        template <typename MIR, typename T, ngbla::ORDERING ORD>
        void T_Evaluate(const MIR &ir,
                        ngcore::FlatArray<ngbla::BareSliceMatrix<T, ORD>>,
                        ngbla::BareSliceMatrix<T, ORD> values) const
        {
            T_Evaluate(ir, values);
        }
    };

    template <typename MIR, typename T>
    void CheckCompiledStencil(const MIR &rule, ngcore::LocalHeap &heap)
    {
        const auto coordinate = std::make_shared<CountingCoordinate>();
        const auto gradient = ngfem::GradCF(coordinate, 2);
        Require(!gradient->UsesInputValues());
        constexpr auto ordering = std::is_same_v<T, double>
                                      ? ngbla::ColMajor : ngbla::RowMajor;
        ngbla::FlatMatrix<T, ordering> direct(2, rule.Size(), heap);
        ngbla::FlatMatrix<T, ordering> compiled(2, rule.Size(), heap);
        gradient->Evaluate(rule, direct);
        const auto direct_calls = coordinate->calls;
        Require(direct_calls > 0);

        coordinate->calls = 0;
        ngfem::Compile(gradient)->Evaluate(rule, compiled);
        const auto error = ngbla::L2Norm(compiled - direct);
        if constexpr (std::is_same_v<T, double>)
            Require(error < 1e-12);
        else
            Require(ngcore::HSum(error * error) < 1e-24);
        // A compiled gradient needs only the stencil samples used by the
        // direct evaluator, never an additional sample at the original rule.
        if (coordinate->calls != direct_calls)
            throw std::runtime_error(
                "compiled gradient sampled its child " +
                std::to_string(coordinate->calls) + " times instead of " +
                std::to_string(direct_calls));
    }

    void TestCompiledStencil()
    {
        ngcore::LocalHeapMem<100000> heap("gradcf-compiled-stencil");
        ngfem::FE_ElementTransformation<2, 2> transformation(ngfem::ET_TRIG);
        ngfem::IntegrationRule scalar_rule(ngfem::ET_TRIG, 4);
        ngfem::MappedIntegrationRule<2, 2> scalar_mapped(
            scalar_rule, transformation, heap);
        CheckCompiledStencil<ngfem::BaseMappedIntegrationRule, double>(
            scalar_mapped, heap);

        ngfem::SIMD_IntegrationRule simd_rule(ngfem::ET_TRIG, 4);
        ngfem::SIMD_MappedIntegrationRule<2, 2> simd_mapped(
            simd_rule, transformation, heap);
        CheckCompiledStencil<ngfem::SIMD_BaseMappedIntegrationRule,
                             ngcore::SIMD<double>>(simd_mapped, heap);
    }

    void TestSIMDVolumeGradient()
    {
        ngcore::LocalHeapMem<100000> heap("gradcf-simd-test");
        ngfem::FE_ElementTransformation<2, 2> transformation(
            ngfem::ET_TRIG);
        ngfem::SIMD_IntegrationRule rule(ngfem::ET_TRIG, 4);
        ngfem::SIMD_MappedIntegrationRule<2, 2> mapped_rule(
            rule,
            transformation,
            heap);

        const auto coordinate =
            ngfem::MakeCoordinateCoefficientFunction(0);
        const auto gradient = ngfem::GradCF(coordinate, 2);
        ngbla::FlatMatrix<ngcore::SIMD<double>> values(
            2,
            mapped_rule.Size(),
            heap);
        gradient->Evaluate(mapped_rule, values);

        for (size_t i = 0; i < mapped_rule.Size(); ++i)
        {
            const auto error_x =
                values(0, i) - ngcore::SIMD<double>(1.0);
            const auto error_y = values(1, i);
            Require(ngcore::HSum(error_x * error_x) < 1e-20);
            Require(ngcore::HSum(error_y * error_y) < 1e-20);
        }

        const auto scalar_only =
            std::make_shared<RestrictedConstantCoefficientFunction>();
        const auto fallback_gradient = ngfem::GradCF(scalar_only, 2);
        ExpectException([&]() {
            fallback_gradient->Evaluate(mapped_rule, values);
        });
    }
}

int main()
{
    TestSIMDVolumeGradient();
    TestCompiledStencil();

    DummyElementTransformation transformation;
    const auto restricted =
        std::make_shared<RestrictedConstantCoefficientFunction>();
    const auto first = ngfem::GradCF(restricted, 1);
    const auto second = ngfem::GradCF(restricted, 1);

    Require(!first->DefinedOn(transformation));
    Require(first->ElementwiseConstant());
    Require(first->EquivalenceKey() == second->EquivalenceKey());

    ExpectException([]() {
        ngfem::GradCF(nullptr, 2);
    });
    ngcore::Array<int> dimensions = {3};
    const auto vector_zero = ngfem::GradCF(ngfem::ZeroCF(dimensions), 2);
    Require(vector_zero->Dimensions().Size() == 2);
    Require(vector_zero->Dimensions()[0] == 2);
    Require(vector_zero->Dimensions()[1] == 3);
    ExpectException([]() {
        (void)std::make_shared<ngfem::GradCoefficientFunction<2>>(
            nullptr, false);
    });
}
