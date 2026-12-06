#include "symbolic_expression.hpp"
#include "tensor_fields.hpp"

#include <core/register_archive.hpp>
#include <symbolicintegrator.hpp>
#include <set>

namespace ngfem
{
  shared_ptr<CoefficientFunction> SymbolicExpressionCoefficientFunction::TransformOperand(
      const shared_ptr<CoefficientFunction> &operand, T_Transform &transformation)
  {
    if (auto it = transformation.cache.find(operand); it != transformation.cache.end())
      return it->second;
    if (auto it = transformation.replace.find(operand); it != transformation.replace.end())
      return transformation.cache[operand] = it->second;

    // Inspect semantic dependencies before asking native nodes to transform.
    // Cache unchanged nodes too: shared subgraphs must only be inspected once.
    auto symbolic = dynamic_pointer_cast<SymbolicExpressionCoefficientFunction>(operand);
    auto children = symbolic ? Array<shared_ptr<CoefficientFunction>>(symbolic->operands)
                             : operand->InputCoefficientFunctions();
    bool changed = false;
    for (auto child : children)
      if (child)
        changed |= TransformOperand(child, transformation) != child;

    // Untouched native auxiliary nodes (e.g. inverse metrics) need no Transform.
    auto result = changed ? operand->Transform(transformation) : operand;
    transformation.cache[operand] = result;
    return result;
  }

  SymbolicExpressionCoefficientFunction::SymbolicExpressionCoefficientFunction(
      const Array<shared_ptr<CoefficientFunction>> &aoperands,
      shared_ptr<CoefficientFunction> aevaluator,
      shared_ptr<CoefficientFunction> aevaluation_child)
      : BASE(1), operands(aoperands), evaluator(std::move(aevaluator)),
        evaluation_child(std::move(aevaluation_child))
  {
    for (auto operand : operands)
      if (!operand)
        throw Exception("SymbolicExpressionCF: null operand");
    SetDimensions(evaluator->Dimensions());
    is_complex = evaluator->IsComplex();
    elementwise_constant = true;
    for (auto operand : operands)
      elementwise_constant &= operand->ElementwiseConstant();
  }

  void SymbolicExpressionCoefficientFunction::DoArchive(Archive &)
  {
  }

  bool SymbolicExpressionCoefficientFunction::IsZeroCF() const
  {
    return evaluator->IsZeroCF();
  }

  bool SymbolicExpressionCoefficientFunction::DefinedOn(const ElementTransformation &trafo)
  {
    for (auto operand : operands)
      if (!operand->DefinedOn(trafo))
        return false;
    return true;
  }

  void SymbolicExpressionCoefficientFunction::CalcEquivalenceKey()
  {
    equivalence_key = GetDescription() + "(";
    for (auto operand : operands)
      equivalence_key += operand->EquivalenceKey() + ",";
    equivalence_key += ")";
  }

  Array<shared_ptr<CoefficientFunction>> SymbolicExpressionCoefficientFunction::InputCoefficientFunctions() const
  {
    return evaluation_child ? Array<shared_ptr<CoefficientFunction>>{evaluation_child}
                            : evaluator->InputCoefficientFunctions();
  }

  double SymbolicExpressionCoefficientFunction::Evaluate(const BaseMappedIntegrationPoint &ip) const
  {
    return evaluator->Evaluate(ip);
  }

  void SymbolicExpressionCoefficientFunction::GenerateCode(Code &code, FlatArray<int> inputs, int index) const
  {
    if (!evaluation_child)
    {
      evaluator->GenerateCode(code, inputs, index);
      return;
    }
    code.Declare(index, Dimensions(), IsComplex());
    for (int i = 0; i < Dimension(); ++i)
      code.body += Var(index, i, Dimensions()).Assign(Var(inputs[0], i, Dimensions()), false);
  }

  void SymbolicExpressionCoefficientFunction::NonZeroPattern(const ProxyUserData &ud,
                                                             FlatArray<FlatVector<AutoDiffDiff<1, NonZero>>> inputs,
                                                             FlatVector<AutoDiffDiff<1, NonZero>> values) const
  {
    if (evaluation_child)
      values = inputs[0];
    else
      evaluator->NonZeroPattern(ud, inputs, values);
  }

  shared_ptr<CoefficientFunction> SymbolicExpressionCoefficientFunction::Transform(T_Transform &transformation) const
  {
    auto self = const_pointer_cast<CoefficientFunction>(shared_from_this());
    if (transformation.cache.count(self))
      return transformation.cache[self];
    if (transformation.replace.count(self))
      return transformation.replace[self];
    Array<shared_ptr<CoefficientFunction>> transformed;
    bool changed = false;
    for (auto operand : operands)
    {
      auto result = TransformOperand(operand, transformation);
      changed |= result != operand;
      transformed.Append(result);
    }
    auto result = changed ? Rebuild(transformed) : self;
    transformation.cache[self] = result;
    return result;
  }

  bool SymbolicExpressionCoefficientFunction::IsEvaluatorDerivedProxy(
      const CoefficientFunction *var) const
  {
    auto proxy = dynamic_cast<const ProxyFunction *>(var);
    if (!proxy || !proxy->Primary())
      return false;
    bool found = false;
    evaluator->TraverseDAG([&](const CoefficientFunction &node)
                           { found |= &node == var; });
    return found;
  }

  bool IsConstantZero(const shared_ptr<CoefficientFunction> &cf)
  {
    return cf->IsZeroCF() && cf->InputCoefficientFunctions().Size() == 0 && !dynamic_pointer_cast<SymbolicExpressionCoefficientFunction>(cf);
  }

  shared_ptr<CoefficientFunction> StripTensorMetadata(
      shared_ptr<CoefficientFunction> cf)
  {
    while (auto tensor = dynamic_pointer_cast<TensorFieldCoefficientFunction>(cf))
      cf = tensor->GetFullCoefficient();
    return cf;
  }

  shared_ptr<CoefficientFunction> NativeCoefficientValue(
      shared_ptr<CoefficientFunction> cf)
  {
    if (!cf)
      throw Exception("NativeCoefficientValue: input is null");
    cf = StripTensorMetadata(std::move(cf));

    // Unwrap one semantic layer only. Recursively flattening a shared chain
    // here would revisit every descendant whenever a parent is rebuilt and
    // turn linear DAG construction into quadratic work.
    if (auto symbolic = dynamic_pointer_cast<SymbolicExpressionCoefficientFunction>(cf))
      cf = symbolic->NativeEvaluator();

    return StripTensorMetadata(std::move(cf));
  }

  void TraverseSemanticDAG(
      const shared_ptr<CoefficientFunction> &cf,
      const function<void(CoefficientFunction &)> &func)
  {
    std::set<const CoefficientFunction *> seen;
    function<void(const shared_ptr<CoefficientFunction> &)> visit =
        [&](const shared_ptr<CoefficientFunction> &node)
    {
      if (!node || !seen.insert(node.get()).second)
        return;
      if (auto symbolic =
              dynamic_pointer_cast<SymbolicExpressionCoefficientFunction>(node))
      {
        for (auto operand : symbolic->SemanticOperands())
          visit(operand);
      }
      else
      {
        for (auto input : node->InputCoefficientFunctions())
          visit(input);
      }
      func(*node);
    };
    visit(cf);
  }

  // Retain Jacobian columns even when their current evaluations are all zero.
  class SymbolicJacobianCoefficientFunction : public SymbolicExpressionCoefficientFunction
  {
    Array<int> dimensions;
    static shared_ptr<CoefficientFunction> MakeEvaluator(
        const Array<shared_ptr<CoefficientFunction>> &columns, const Array<int> &dims)
    {
      return MakeVectorialCoefficientFunction(Array<shared_ptr<CoefficientFunction>>(columns))
          ->Reshape(columns.Size(), columns[0]->Dimension())
          ->Transpose()
          ->Reshape(dims);
    }
    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return make_shared<SymbolicJacobianCoefficientFunction>(inputs, dimensions);
    }

  public:
    SymbolicJacobianCoefficientFunction(
        const Array<shared_ptr<CoefficientFunction>> &columns, const Array<int> &dims)
        : SymbolicExpressionCoefficientFunction(columns, MakeEvaluator(columns, dims)), dimensions(dims) {}
    auto GetCArgs() const { return tuple{Array<shared_ptr<CoefficientFunction>>(operands), Array<int>(dimensions)}; }
    string GetDescription() const override { return "SymbolicJacobianCF " + ToString(dimensions); }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      Array<shared_ptr<CoefficientFunction>> columns;
      for (auto operand : operands)
        columns.Append(operand->Diff(var, dir));
      return Rebuild(columns);
    }
  };

  shared_ptr<CoefficientFunction> SymbolicExpressionCoefficientFunction::DiffJacobi(
      const CoefficientFunction *var, T_DJC &cache) const
  {
    auto self = const_pointer_cast<CoefficientFunction>(shared_from_this());
    if (auto it = cache.find(self); it != cache.end())
      return it->second;
    if (this == var)
      return IdentityCF(Dimensions());
    if (evaluation_child && var == evaluator.get())
      return cache[self] = IdentityCF(Dimensions());
    // Native assembly takes partial derivatives with respect to independent
    // evaluator proxies, including gradient and Hessian leaves.
    if (dynamic_cast<const ProxyFunction *>(var))
      return cache[self] = evaluator->DiffJacobi(var, cache);
    Array<shared_ptr<CoefficientFunction>> columns(var->Dimension());
    for (size_t i : Range(columns))
      columns[i] = Diff(var, UnitVectorCF(var->Dimension(), int(i))->Reshape(var->Dimensions()));
    Array<int> dims(Dimensions());
    dims.Append(var->Dimensions());
    return cache[self] = make_shared<SymbolicJacobianCoefficientFunction>(columns, dims);
  }

  static ngcore::RegisterClassForArchive<SymbolicJacobianCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_jacobian;

}
