#ifndef NGSDIFFGEO_SYMBOLIC_EXPRESSION_HPP
#define NGSDIFFGEO_SYMBOLIC_EXPRESSION_HPP

#include <coefficient.hpp>

namespace ngfem
{
  // Native evaluation may simplify zeros and identities. Symbolic operations
  // retain their original operands for differentiation and reconstruction.
  class SymbolicExpressionCoefficientFunction
      : public T_CoefficientFunction<SymbolicExpressionCoefficientFunction>
  {
    using BASE = T_CoefficientFunction<SymbolicExpressionCoefficientFunction>;

  protected:
    Array<shared_ptr<CoefficientFunction>> operands;
    shared_ptr<CoefficientFunction> evaluator;
    // Direct evaluation uses evaluator. A parent supplies either the
    // evaluator's precomputed inputs or the result of one explicit child.
    // The explicit child may be the evaluator itself or its uncompiled value.
    shared_ptr<CoefficientFunction> evaluation_child;
    bool IsEvaluatorDerivedProxy(const CoefficientFunction *var) const;
    virtual shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const = 0;

  private:
    static shared_ptr<CoefficientFunction> TransformOperand(
        const shared_ptr<CoefficientFunction> &operand, T_Transform &transformation);

  public:
    SymbolicExpressionCoefficientFunction(
        const Array<shared_ptr<CoefficientFunction>> &aoperands,
        shared_ptr<CoefficientFunction> aevaluator,
        shared_ptr<CoefficientFunction> aevaluation_child = nullptr);

    /// Native value graph used for numerical evaluation. Semantic callers
    /// must retain this node itself as an operand and use this accessor only
    /// while constructing an evaluator.
    shared_ptr<CoefficientFunction> NativeEvaluator() const { return evaluator; }

    /// Operands retained for symbolic differentiation and transformation.
    /// These may differ from InputCoefficientFunctions(), which exposes the
    /// graph layout required by native evaluation and code generation.
    const Array<shared_ptr<CoefficientFunction>> &SemanticOperands() const
    {
      return operands;
    }

    void DoArchive(Archive &) override;
    bool IsZeroCF() const override;
    bool DefinedOn(const ElementTransformation &trafo) override;
    void CalcEquivalenceKey() override;
    Array<shared_ptr<CoefficientFunction>> InputCoefficientFunctions() const override;
    using BASE::Evaluate;
    double Evaluate(const BaseMappedIntegrationPoint &ip) const override;
    template <typename MIR, typename T, ORDERING ORD>
    void T_Evaluate(const MIR &ir, BareSliceMatrix<T, ORD> values) const
    {
      evaluator->Evaluate(ir, values);
    }
    template <typename MIR, typename T, ORDERING ORD>
    void T_Evaluate(const MIR &ir, FlatArray<BareSliceMatrix<T, ORD>> inputs,
                    BareSliceMatrix<T, ORD> values) const
    {
      if (!evaluation_child)
        evaluator->Evaluate(ir, inputs, values);
      else
        for (size_t ip = 0; ip < ir.Size(); ++ip)
          for (int i = 0; i < Dimension(); ++i)
            values(i, ip) = inputs[0](i, ip);
    }
    void GenerateCode(Code &code, FlatArray<int> inputs, int index) const override;
    using BASE::NonZeroPattern;
    void NonZeroPattern(const ProxyUserData &ud,
                        FlatArray<FlatVector<AutoDiffDiff<1, NonZero>>> inputs,
                        FlatVector<AutoDiffDiff<1, NonZero>> values) const override;
    shared_ptr<CoefficientFunction> Transform(T_Transform &transformation) const override;
    shared_ptr<CoefficientFunction> DiffJacobi(const CoefficientFunction *var,
                                               T_DJC &cache) const override;
  };

  // Only a childless native zero is safe to discard as a symbolic operand.
  bool IsConstantZero(const shared_ptr<CoefficientFunction> &cf);

  /// Peel tensor metadata while retaining any semantic operation nodes.
  shared_ptr<CoefficientFunction> StripTensorMetadata(
      shared_ptr<CoefficientFunction> cf);

  /// Remove metadata and one semantic wrapper layer from an evaluator input.
  /// The owning symbolic operation remains responsible for retaining the
  /// original operand for Diff and Transform.
  shared_ptr<CoefficientFunction> NativeCoefficientValue(
      shared_ptr<CoefficientFunction> cf);

  /// Traverse each semantic dependency once. Symbolic expression nodes expose
  /// retained operands; ordinary coefficient functions expose native inputs.
  void TraverseSemanticDAG(
      const shared_ptr<CoefficientFunction> &cf,
      const function<void(CoefficientFunction &)> &func);
}
#endif
