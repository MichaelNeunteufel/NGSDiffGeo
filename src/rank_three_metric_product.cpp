#include "tensor_fields.hpp"
#include "symbolic_expression.hpp"

#include <core/register_archive.hpp>
#include <symbolicintegrator.hpp>

#include <array>

namespace ngfem
{
  namespace
  {
    constexpr std::array slot_raises{"ia,abc->ibc", "jb,ibc->ijc", "kc,ijc->ijk"};
    constexpr auto tensor_contraction = "ijk,ijk->";

    shared_ptr<CoefficientFunction> StagedRankThreeMetricProduct(
        const shared_ptr<CoefficientFunction> &left,
        const shared_ptr<CoefficientFunction> &right,
        const shared_ptr<CoefficientFunction> &inverse)
    {
      // Stage the slot raises to keep the contraction O(d^4).
      auto raised = right;
      for (auto signature : slot_raises)
        raised = SymbolicEinsumCF(signature, {inverse, raised});
      return SymbolicEinsumCF(tensor_contraction, {left, raised});
    }

    class RankThreeMetricProductValue
        : public T_CoefficientFunction<RankThreeMetricProductValue>
    {
      using BASE = T_CoefficientFunction<RankThreeMetricProductValue>;
      enum Input { Left, Right, Inverse };
      Array<shared_ptr<CoefficientFunction>> values;

      template <typename T>
      static void AddProduct(T &sum, T left, T right)
      {
        sum += left * right;
      }

      static void AddProduct(CodeExpr &sum, CodeExpr left, CodeExpr right)
      {
        // An empty expression represents a structurally zero component.
        if (left.code.empty() || right.code.empty())
          return;
        auto term = left * std::move(right);
        if (sum.code.empty())
          sum = std::move(term);
        else
          sum += std::move(term);
      }

      template <typename T, typename Read, typename Store>
      static T Contract(T zero, Read read, Store store)
      {
        // Row-major tensor components (i,j,k) occupy 9*i + 3*j + k.
        // Raise one axis at a time and contract the last axis directly
        // with the left tensor. All products are bilinear over C.
        std::array<T, 27> first, second;
        for (int i = 0; i < 3; ++i)
          for (int bc = 0; bc < 9; ++bc)
          {
            T raised = zero;
            for (int a = 0; a < 3; ++a)
              AddProduct(raised, read(Inverse, 3 * i + a), read(Right, 9 * a + bc));
            first[9 * i + bc] = store("first", 9 * i + bc, raised);
          }
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            for (int c = 0; c < 3; ++c)
            {
              T raised = zero;
              for (int b = 0; b < 3; ++b)
                AddProduct(raised, read(Inverse, 3 * j + b), first[9 * i + 3 * b + c]);
              second[9 * i + 3 * j + c] = store("second", 9 * i + 3 * j + c, raised);
            }
        T result = zero;
        for (int ij = 0; ij < 9; ++ij)
          for (int k = 0; k < 3; ++k)
          {
            T raised = zero;
            for (int c = 0; c < 3; ++c)
              AddProduct(raised, read(Inverse, 3 * k + c), second[3 * ij + c]);
            AddProduct(result, read(Left, 3 * ij + k), raised);
          }
        return result;
      }

      shared_ptr<CoefficientFunction> SymbolicReference() const
      {
        return StagedRankThreeMetricProduct(values[Left], values[Right], values[Inverse]);
      }

    public:
      RankThreeMetricProductValue(
          shared_ptr<CoefficientFunction> left,
          shared_ptr<CoefficientFunction> right,
          shared_ptr<CoefficientFunction> inverse)
          : BASE(1),
            values{StripTensorMetadata(std::move(left)),
                   StripTensorMetadata(std::move(right)),
                   StripTensorMetadata(std::move(inverse))}
      {
        const Array<int> tensor_shape{3, 3, 3};
        const Array<int> metric_shape{3, 3};
        if (!values[Left] || !values[Right] || !values[Inverse] ||
            values[Left]->Dimensions() != tensor_shape ||
            values[Right]->Dimensions() != tensor_shape ||
            values[Inverse]->Dimensions() != metric_shape)
          throw Exception("RankThreeMetricProductValue: invalid operand shape");

        elementwise_constant = true;
        for (auto &value : values)
        {
          is_complex |= value->IsComplex();
          elementwise_constant &= value->ElementwiseConstant();
        }
      }

      auto GetCArgs() const { return tuple{values[Left], values[Right], values[Inverse]}; }
      string GetDescription() const override { return "RankThreeMetricProductValue"; }
      void DoArchive(Archive &) override {}
      Array<shared_ptr<CoefficientFunction>> InputCoefficientFunctions() const override
      {
        return Array<shared_ptr<CoefficientFunction>>(values);
      }
      void CalcEquivalenceKey() override
      {
        equivalence_key = GetDescription() + "(";
        for (auto &value : values)
          equivalence_key += value->EquivalenceKey() + ",";
        equivalence_key += ")";
      }
      bool IsZeroCF() const override
      {
        return values[Left]->IsZeroCF() || values[Right]->IsZeroCF() ||
               values[Inverse]->IsZeroCF();
      }

      using BASE::Evaluate;
      Complex EvaluateComplex(const BaseMappedIntegrationPoint &ip) const override
      {
        Complex result;
        Evaluate(ip, FlatVector<Complex>(1, &result));
        return result;
      }

      template <typename MIR, typename T, ORDERING ORD>
      void T_Evaluate(const MIR &mir, BareSliceMatrix<T, ORD> result) const
      {
        auto &heap = TLHeap();
        HeapReset reset(heap);
        FlatMatrix<T, ORD> buffer(63, mir.Size(), heap);
        BareSliceMatrix<T, ORD> inputs[3] = {
          buffer.Rows(0, 27), buffer.Rows(27, 54), buffer.Rows(54, 63)};
        for (int i = 0; i < 3; ++i)
          values[i]->Evaluate(mir, inputs[i]);
        T_Evaluate(mir, FlatArray<BareSliceMatrix<T, ORD>>(3, inputs), result);
      }
      template <typename MIR, typename T, ORDERING ORD>
      void T_Evaluate(const MIR &mir, FlatArray<BareSliceMatrix<T, ORD>> inputs,
                      BareSliceMatrix<T, ORD> result) const
      {
        for (size_t ip = 0; ip < mir.Size(); ++ip)
          result(0, ip) = Contract(
            T(0.0),
            [&](Input operand, int component) { return inputs[operand](component, ip); },
            [](const char *, int, T value) { return value; });
      }

      void GenerateCode(Code &code, FlatArray<int> inputs, int index) const override
      {
        ProxyUserData ud;
        DummyFE<ET_TRIG> dummy_fe;
        ud.fel = &dummy_fe;
        ud.eval_deriv = 1;

        using Pattern = AutoDiffDiff<1, NonZero>;
        std::array<Vector<Pattern>, 3> patterns;
        for (auto operand : Range(values))
        {
          auto &value = values[operand];
          auto &pattern = patterns[operand];
          pattern.SetSize(value->Dimension());
          bool has_test = false;
          value->TraverseDAG([&](CoefficientFunction &node)
          {
            if (auto proxy = dynamic_cast<ProxyFunction *>(&node))
              has_test |= proxy->IsTestFunction();
          });
          // All trial components are active in this mode. For test-dependent
          // operands keep every component, since code is shared across tests.
          if (has_test)
            pattern = NonZero(true);
          else
            NonZeroPatternDAG(*value).Evaluate(ud, pattern);
        }

        const auto prefix = "rankthree_" + ToString(index) + "_";
        auto result = Contract(
          CodeExpr(),
          [&](Input operand, int component)
          {
            const auto &pattern = patterns[operand](component);
            if (pattern.Value() || pattern.DValue(0) || pattern.DDValue(0))
              return Var(inputs[operand], component, values[operand]->Dimensions());
            return CodeExpr();
          },
          [&](const char *name, int component, CodeExpr value)
          {
            if (value.code.empty())
              return value;
            CodeExpr local(prefix + name + "_" + ToString(component));
            code.body += local.Assign(std::move(value));
            return local;
          });
        code.Declare(index, Dimensions(), IsComplex());
        code.body += Var(index).Assign(result.code.empty() ? Var(0.0) : std::move(result), false);
      }

      using BASE::NonZeroPattern;
      void NonZeroPattern(const ProxyUserData &,
                          FlatArray<FlatVector<AutoDiffDiff<1, NonZero>>> inputs,
                          FlatVector<AutoDiffDiff<1, NonZero>> result) const override
      {
        using Pattern = AutoDiffDiff<1, NonZero>;
        result(0) = Contract(
          Pattern(false),
          [&](Input operand, int component) { return inputs[operand](component); },
          [](const char *, int, Pattern value) { return value; });
      }

      shared_ptr<CoefficientFunction> Diff(
        const CoefficientFunction *var, shared_ptr<CoefficientFunction> dir) const override
      {
        if (this == var)
          return dir;
        return SymbolicReference()->Diff(var, std::move(dir));
      }
      shared_ptr<CoefficientFunction> DiffJacobi(
        const CoefficientFunction *var, T_DJC &cache) const override
      {
        if (this == var)
          return IdentityCF(Dimensions());
        auto self = const_pointer_cast<CoefficientFunction>(shared_from_this());
        if (auto found = cache.find(self); found != cache.end())
          return found->second;
        return cache[self] = SymbolicReference()->DiffJacobi(var, cache);
      }
      shared_ptr<CoefficientFunction> Transform(T_Transform &transformation) const override
      {
        auto self = const_pointer_cast<CoefficientFunction>(shared_from_this());
        if (auto found = transformation.cache.find(self); found != transformation.cache.end())
          return found->second;
        if (auto found = transformation.replace.find(self); found != transformation.replace.end())
          return transformation.cache[self] = found->second;
        auto reference = SymbolicReference();
        auto result = reference->Transform(transformation);
        return transformation.cache[self] = (result == reference ? self : result);
      }
    };

    // The staged expression preserves the original symbolic operations. The
    // evaluation graph exposes the two tensors and inverse metric directly.
    class RankThreeMetricProduct
        : public SymbolicExpressionCoefficientFunction
    {
      shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
      {
        // A replacement may target an intermediate contraction directly. Fuse
        // the transformed expression only if all three raises still use one metric.
        const auto &staged = inputs[0];
        auto product = TrySymbolicEinsumInputs(staged, tensor_contraction);
        if (!product || staged->IsZeroCF())
          return staged;
        const auto &left = (*product)[0];
        auto right = (*product)[1];
        shared_ptr<CoefficientFunction> inverse;
        for (auto stage = slot_raises.rbegin(); stage != slot_raises.rend(); ++stage)
        {
          auto raise = TrySymbolicEinsumInputs(right, *stage);
          if (!raise || (inverse && (*raise)[0] != inverse))
            return staged;
          inverse = (*raise)[0];
          right = (*raise)[1];
        }
        if (left->Dimensions()[0] != 3 || right->Dimensions()[0] != 3)
          return staged;
        return make_shared<RankThreeMetricProduct>(
            staged, make_shared<RankThreeMetricProductValue>(left, right, inverse));
      }

    public:
      RankThreeMetricProduct(
          shared_ptr<CoefficientFunction> symbolic,
          shared_ptr<CoefficientFunction> value)
          : SymbolicExpressionCoefficientFunction({symbolic}, std::move(value)) {}

      auto GetCArgs() const { return tuple{operands[0], evaluator}; }
      string GetDescription() const override { return "RankThreeMetricProductCF"; }
      Complex EvaluateComplex(const BaseMappedIntegrationPoint &ip) const override
      {
        return evaluator->EvaluateComplex(ip);
      }
      shared_ptr<CoefficientFunction> Diff(
        const CoefficientFunction *var, shared_ptr<CoefficientFunction> dir) const override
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

    static ngcore::RegisterClassForArchive<RankThreeMetricProductValue, CoefficientFunction>
        reg_rank_three_metric_product_value;
    static ngcore::RegisterClassForArchive<RankThreeMetricProduct, CoefficientFunction>
        reg_rank_three_metric_product;
  } // namespace

  shared_ptr<CoefficientFunction> SymbolicCovariantRankThreeInnerProductCF(
      const shared_ptr<CoefficientFunction> &left,
      const shared_ptr<CoefficientFunction> &right,
      const shared_ptr<CoefficientFunction> &inverse)
  {
    auto staged = StagedRankThreeMetricProduct(left, right, inverse);
    if (left->Dimensions()[0] != 3 || staged->IsZeroCF())
      return staged;
    return make_shared<RankThreeMetricProduct>(
        std::move(staged), make_shared<RankThreeMetricProductValue>(left, right, inverse));
  }
}
