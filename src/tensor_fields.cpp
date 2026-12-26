#include "tensor_fields.hpp"
#include "symbolic_expression.hpp"

#include <core/register_archive.hpp>
#include <tensorcoefficient.hpp>

namespace ngfem
{
  namespace
  {
    template <typename T>
    shared_ptr<T> RequireNonNull(shared_ptr<T> ptr, const char *name)
    {
      if (!ptr)
        throw Exception(std::string(name) + ": input coefficient is null");
      return ptr;
    }

    std::string MakeTensorProductSignature(size_t r1, size_t r2)
    {
      if (r1 > MAX_SIGNATURE_LABELS || r2 > MAX_SIGNATURE_LABELS - r1)
        throw Exception("TensorProduct: combined tensor rank exceeds " +
                        ToString(MAX_SIGNATURE_LABELS));
      const std::string sig1 = SIGNATURE.substr(0, r1);
      const std::string sig2 = SIGNATURE.substr(r1, r2);
      const std::string sigout = SIGNATURE.substr(0, r1 + r2);
      return sig1 + "," + sig2 + "->" + sigout;
    }
  } // namespace

  class SymbolicEinsumCoefficientFunction : public SymbolicExpressionCoefficientFunction
  {
    std::string signature;

    static shared_ptr<CoefficientFunction> MakeEvaluator(
        const std::string &signature, const Array<shared_ptr<CoefficientFunction>> &inputs)
    {
      Array<shared_ptr<CoefficientFunction>> values;
      for (auto input : inputs)
      {
        RequireNonNull(input, "SymbolicEinsumCF");
        // Remove metadata wrappers, but retain nested semantic nodes here.
        // NGSolve evaluates their nonzero patterns along the shared DAG.
        values.Append(StripTensorMetadata(std::move(input)));
      }
      return EinsumCF(signature, values);
    }
    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return SymbolicEinsumCF(signature, inputs);
    }

  public:
    SymbolicEinsumCoefficientFunction(
        std::string asig, const Array<shared_ptr<CoefficientFunction>> &inputs)
        : SymbolicExpressionCoefficientFunction(inputs, MakeEvaluator(asig, inputs)),
          signature(std::move(asig)) {}
    auto GetCArgs() const { return tuple{signature, Array<shared_ptr<CoefficientFunction>>(operands)}; }
    std::string_view Signature() const { return signature; }
    string GetDescription() const override { return "SymbolicEinsumCF " + signature; }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      shared_ptr<CoefficientFunction> result;
      for (size_t i : Range(operands))
      {
        auto differentiated = operands[i]->Diff(var, dir);
        // A childless native zero has no symbolic dependencies. A zero-valued
        // operation can still depend on other variables (e.g. a mixed Hessian).
        if (IsConstantZero(differentiated))
          continue;
        Array<shared_ptr<CoefficientFunction>> inputs(operands);
        inputs[i] = differentiated;
        auto term = SymbolicEinsumCF(signature, inputs);
        result = result ? SymbolicSumCF(result, term) : term;
      }
      return result ? result : ZeroCF(Dimensions());
    }
  };

  class SymbolicSumCoefficientFunction : public SymbolicExpressionCoefficientFunction
  {
    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return SymbolicSumCF(inputs[0], inputs[1]);
    }

  public:
    SymbolicSumCoefficientFunction(shared_ptr<CoefficientFunction> a,
                                   shared_ptr<CoefficientFunction> b)
        : SymbolicExpressionCoefficientFunction(
              {a, b}, NativeCoefficientValue(a) + NativeCoefficientValue(b)) {}
    auto GetCArgs() const { return tuple{operands[0], operands[1]}; }
    string GetDescription() const override { return "SymbolicSumCF"; }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      return SymbolicSumCF(operands[0]->Diff(var, dir), operands[1]->Diff(var, dir));
    }
  };

  shared_ptr<CoefficientFunction> SymbolicEinsumCF(
      const std::string &signature,
      const Array<shared_ptr<CoefficientFunction>> &inputs)
  {
    return make_shared<SymbolicEinsumCoefficientFunction>(signature, inputs);
  }

  const Array<shared_ptr<CoefficientFunction>> *TrySymbolicEinsumInputs(
      const shared_ptr<CoefficientFunction> &node, std::string_view signature)
  {
    auto einsum = dynamic_cast<const SymbolicEinsumCoefficientFunction *>(node.get());
    return einsum && einsum->Signature() == signature ? &einsum->SemanticOperands() : nullptr;
  }

  static ngcore::RegisterClassForArchive<SymbolicEinsumCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_einsum;

  shared_ptr<CoefficientFunction> SymbolicSumCF(
      shared_ptr<CoefficientFunction> a, shared_ptr<CoefficientFunction> b)
  {
    RequireNonNull(a, "SymbolicSumCF");
    RequireNonNull(b, "SymbolicSumCF");
    if (a->Dimensions() != b->Dimensions())
      throw Exception("SymbolicSumCF: operand shapes must match");
    return make_shared<SymbolicSumCoefficientFunction>(a, b);
  }

  shared_ptr<CoefficientFunction> ScaleCoefficientCF(
      shared_ptr<CoefficientFunction> value, shared_ptr<CoefficientFunction> scalar)
  {
    RequireNonNull(value, "ScaleCoefficientCF");
    RequireNonNull(scalar, "ScaleCoefficientCF");
    if (scalar->Dimensions().Size() != 0)
      throw Exception("ScaleCoefficientCF: scalar factor must have scalar shape");
    if (value->Dimensions().Size() > MAX_SIGNATURE_LABELS)
      throw Exception("ScaleCoefficientCF: tensor rank exceeds signature limit");
    auto sig = SIGNATURE.substr(0, value->Dimensions().Size());
    return SymbolicEinsumCF(sig + ",->" + sig, {value, scalar});
  }

  shared_ptr<CoefficientFunction> ZeroWithScalarType(FlatArray<int> shape, bool is_complex)
  {
    // Scaling preserves complex metadata on NGSolve's real shaped zero.
    auto zero = ZeroCF(shape);
    return is_complex ? ScaleCoefficientCF(zero, MakeConstantCoefficientFunction(Complex(1.0)))
                      : zero;
  }

  static ngcore::RegisterClassForArchive<SymbolicSumCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_sum;

  class SymbolicMatrixProductCoefficientFunction
      : public SymbolicExpressionCoefficientFunction
  {
    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return SymbolicMatrixProductCF(inputs[0], inputs[1]);
    }

  public:
    SymbolicMatrixProductCoefficientFunction(shared_ptr<CoefficientFunction> a,
                                             shared_ptr<CoefficientFunction> b)
        : SymbolicExpressionCoefficientFunction(
              {a, b}, NativeCoefficientValue(a) * NativeCoefficientValue(b)) {}
    auto GetCArgs() const { return tuple{operands[0], operands[1]}; }
    string GetDescription() const override { return "SymbolicMatrixProductCF"; }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      auto da = operands[0]->Diff(var, dir);
      auto db = operands[1]->Diff(var, dir);
      shared_ptr<CoefficientFunction> result;
      if (!IsConstantZero(da))
        result = SymbolicMatrixProductCF(da, operands[1]);
      if (!IsConstantZero(db))
      {
        auto term = SymbolicMatrixProductCF(operands[0], db);
        result = result ? SymbolicSumCF(result, term) : term;
      }
      return result ? result : ZeroCF(Dimensions());
    }
  };

  class SymbolicConjugateCoefficientFunction
      : public SymbolicExpressionCoefficientFunction
  {
    SymbolicConjugateCoefficientFunction(shared_ptr<CoefficientFunction> input,
                                         shared_ptr<CoefficientFunction> value)
        : SymbolicExpressionCoefficientFunction(
              {input}, value->IsComplex() ? ConjCF(value) : value,
              value->IsComplex() && !value->IsZeroCF() ? nullptr : value) {}

    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return SymbolicConjugateCF(inputs[0]);
    }

  public:
    explicit SymbolicConjugateCoefficientFunction(shared_ptr<CoefficientFunction> input)
        : SymbolicConjugateCoefficientFunction(input, NativeCoefficientValue(input)) {}

    auto GetCArgs() const { return tuple{operands[0]}; }
    string GetDescription() const override { return "SymbolicConjugateCF"; }
    void GenerateCode(Code &code, FlatArray<int> inputs, int index) const override
    {
      if (evaluation_child)
      {
        SymbolicExpressionCoefficientFunction::GenerateCode(code, inputs, index);
        return;
      }
      // The native node emits std::conj, which has no NGSolve SIMD overload.
      code.Declare(index, Dimensions(), IsComplex());
      for (int i = 0; i < Dimension(); ++i)
      {
        auto value = Var(inputs[0], i, Dimensions());
        code.body += Var(index, i, Dimensions()).Assign(value.Func("Conj"), false);
      }
    }
    Complex EvaluateComplex(const BaseMappedIntegrationPoint &ip) const override
    {
      return evaluator->EvaluateComplex(ip);
    }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      auto differentiated = operands[0]->Diff(var, dir);
      return IsConstantZero(differentiated)
                 ? differentiated
                 : SymbolicConjugateCF(differentiated);
    }
  };

  shared_ptr<CoefficientFunction> SymbolicConjugateCF(
      shared_ptr<CoefficientFunction> input)
  {
    RequireNonNull(input, "SymbolicConjugateCF");
    return make_shared<SymbolicConjugateCoefficientFunction>(input);
  }

  static ngcore::RegisterClassForArchive<SymbolicConjugateCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_conjugate;

  // Use the native fast path for real data and a bilinear einsum for complex data.
  static shared_ptr<CoefficientFunction> BilinearContraction(
      shared_ptr<CoefficientFunction> a, shared_ptr<CoefficientFunction> b)
  {
    if (!b->IsComplex())
      return InnerProduct(a, b);
    const auto sig = SIGNATURE.substr(0, a->Dimensions().Size());
    return EinsumCF(sig + "," + sig + "->", {a, b});
  }

  // Retain the archive type name used by existing rank-two trace graphs.
  class SymbolicInnerProductCoefficientFunction
      : public SymbolicExpressionCoefficientFunction
  {
    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return SymbolicBilinearContractionCF(inputs[0], inputs[1]);
    }

  public:
    SymbolicInnerProductCoefficientFunction(shared_ptr<CoefficientFunction> a,
                                            shared_ptr<CoefficientFunction> b)
        : SymbolicExpressionCoefficientFunction(
              {a, b}, BilinearContraction(NativeCoefficientValue(a),
                                          NativeCoefficientValue(b))) {}
    auto GetCArgs() const { return tuple{operands[0], operands[1]}; }
    string GetDescription() const override { return "SymbolicBilinearContractionCF"; }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      auto da = operands[0]->Diff(var, dir);
      auto db = operands[1]->Diff(var, dir);
      shared_ptr<CoefficientFunction> result;
      if (!IsConstantZero(da))
        result = SymbolicBilinearContractionCF(da, operands[1]);
      if (!IsConstantZero(db))
      {
        auto term = SymbolicBilinearContractionCF(operands[0], db);
        result = result ? SymbolicSumCF(result, term) : term;
      }
      if (!result)
        return ZeroWithScalarType(Dimensions(), IsComplex());
      // An SDK evaluator may simplify a zero to real while its operands
      // still carry symbolic dependencies for subsequent differentiation.
      if (IsComplex() && !result->IsComplex() && result->IsZeroCF())
        return ScaleCoefficientCF(result, MakeConstantCoefficientFunction(Complex(1.0)));
      return result;
    }
  };

  class SymbolicTraceCoefficientFunction
      : public SymbolicExpressionCoefficientFunction
  {
    static shared_ptr<CoefficientFunction> MakeEvaluator(
        const shared_ptr<CoefficientFunction> &value)
    {
      return EinsumCF("ii->", {NativeCoefficientValue(value)});
    }
    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return SymbolicTraceCF(inputs[0]);
    }

  public:
    SymbolicTraceCoefficientFunction(shared_ptr<CoefficientFunction> value)
        : SymbolicExpressionCoefficientFunction({value}, MakeEvaluator(value)) {}
    auto GetCArgs() const { return tuple{operands[0]}; }
    string GetDescription() const override { return "SymbolicTraceCF"; }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      auto differentiated = operands[0]->Diff(var, dir);
      return IsConstantZero(differentiated)
                 ? ZeroCF(Dimensions())
                 : SymbolicTraceCF(differentiated);
    }
  };

  class SymbolicMetricInnerProductCoefficientFunction
      : public SymbolicExpressionCoefficientFunction
  {
    Array<int> metric_axes;

    static shared_ptr<CoefficientFunction> MakeEvaluator(
        const Array<shared_ptr<CoefficientFunction>> &inputs,
        const Array<int> &axes)
    {
      auto left = NativeCoefficientValue(inputs[0]);
      auto right = NativeCoefficientValue(inputs[1]);
      for (size_t i : Range(axes))
      {
        auto metric = NativeCoefficientValue(inputs[i + 2]);
        if (axes[i] == 0)
          left = metric * left;
        else if (axes[i] == 1)
          left = left * metric;
        else
          throw Exception("SymbolicMetricInnerProductCF: metric axis must be 0 or 1");
      }
      auto product = BilinearContraction(
          left, right->IsComplex() ? SymbolicConjugateCF(inputs[1]) : right);
      if (product->IsZeroCF() && !product->IsComplex() &&
          (inputs[0]->IsComplex() || inputs[1]->IsComplex()))
        return ZeroWithScalarType(Array<int>{}, true);
      return product;
    }

    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      Array<shared_ptr<CoefficientFunction>> metrics;
      for (size_t i = 2; i < inputs.Size(); ++i)
        metrics.Append(inputs[i]);
      return SymbolicMetricInnerProductCF(
          inputs[0], inputs[1], metrics, metric_axes);
    }

  public:
    SymbolicMetricInnerProductCoefficientFunction(
        const Array<shared_ptr<CoefficientFunction>> &inputs,
        const Array<int> &axes)
        : SymbolicExpressionCoefficientFunction(
              inputs, MakeEvaluator(inputs, axes)),
          metric_axes(axes)
    {
      if (inputs.Size() != axes.Size() + 2)
        throw Exception("SymbolicMetricInnerProductCF: metric/axis count mismatch");
    }

    auto GetCArgs() const
    {
      return tuple{Array<shared_ptr<CoefficientFunction>>(operands),
                   Array<int>(metric_axes)};
    }
    string GetDescription() const override
    {
      return "SymbolicMetricInnerProductCF";
    }

    shared_ptr<CoefficientFunction> Diff(
        const CoefficientFunction *var,
        shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      shared_ptr<CoefficientFunction> result;
      for (size_t i : Range(operands))
      {
        auto differentiated = operands[i]->Diff(var, dir);
        if (IsConstantZero(differentiated))
          continue;
        Array<shared_ptr<CoefficientFunction>> inputs(operands);
        inputs[i] = differentiated;
        auto term = Rebuild(inputs);
        result = result ? SymbolicSumCF(result, term) : term;
      }
      return result ? result : ZeroCF(Dimensions());
    }
  };

  class SymbolicTransposeCoefficientFunction
      : public SymbolicExpressionCoefficientFunction
  {
    shared_ptr<CoefficientFunction> Rebuild(
        const Array<shared_ptr<CoefficientFunction>> &inputs) const override
    {
      return SymbolicTransposeCF(inputs[0]);
    }

  public:
    SymbolicTransposeCoefficientFunction(shared_ptr<CoefficientFunction> value)
        : SymbolicExpressionCoefficientFunction(
              {value}, TransposeCF(NativeCoefficientValue(value))) {}
    auto GetCArgs() const { return tuple{operands[0]}; }
    string GetDescription() const override { return "SymbolicTransposeCF"; }
    shared_ptr<CoefficientFunction> Diff(const CoefficientFunction *var,
                                         shared_ptr<CoefficientFunction> dir) const override
    {
      if (this == var)
        return dir;
      auto differentiated = operands[0]->Diff(var, dir);
      return IsConstantZero(differentiated)
                 ? ZeroCF(Dimensions())
                 : SymbolicTransposeCF(differentiated);
    }
  };

  shared_ptr<CoefficientFunction> SymbolicMatrixProductCF(
      shared_ptr<CoefficientFunction> a, shared_ptr<CoefficientFunction> b)
  {
    RequireNonNull(a, "SymbolicMatrixProductCF");
    RequireNonNull(b, "SymbolicMatrixProductCF");
    return make_shared<SymbolicMatrixProductCoefficientFunction>(a, b);
  }

  shared_ptr<CoefficientFunction> SymbolicBilinearContractionCF(
      shared_ptr<CoefficientFunction> a, shared_ptr<CoefficientFunction> b)
  {
    RequireNonNull(a, "SymbolicBilinearContractionCF");
    RequireNonNull(b, "SymbolicBilinearContractionCF");
    return make_shared<SymbolicInnerProductCoefficientFunction>(a, b);
  }

  shared_ptr<CoefficientFunction> SymbolicMetricInnerProductCF(
      shared_ptr<CoefficientFunction> a,
      shared_ptr<CoefficientFunction> b,
      const Array<shared_ptr<CoefficientFunction>> &metrics,
      const Array<int> &metric_axes)
  {
    RequireNonNull(a, "SymbolicMetricInnerProductCF");
    RequireNonNull(b, "SymbolicMetricInnerProductCF");
    for (auto metric : metrics)
      RequireNonNull(metric, "SymbolicMetricInnerProductCF");
    if (metrics.Size() != metric_axes.Size())
      throw Exception("SymbolicMetricInnerProductCF: metric/axis count mismatch");
    Array<shared_ptr<CoefficientFunction>> inputs = {a, b};
    inputs += metrics;
    return make_shared<SymbolicMetricInnerProductCoefficientFunction>(
        inputs, metric_axes);
  }

  shared_ptr<CoefficientFunction> SymbolicTraceCF(
      shared_ptr<CoefficientFunction> value)
  {
    RequireNonNull(value, "SymbolicTraceCF");
    if (value->Dimensions().Size() != 2 || value->Dimensions()[0] != value->Dimensions()[1])
      throw Exception("SymbolicTraceCF: input must be a square matrix");
    return make_shared<SymbolicTraceCoefficientFunction>(value);
  }

  shared_ptr<CoefficientFunction> SymbolicTransposeCF(
      shared_ptr<CoefficientFunction> value)
  {
    RequireNonNull(value, "SymbolicTransposeCF");
    if (value->Dimensions().Size() != 2)
      throw Exception("SymbolicTransposeCF: input must be a matrix");
    return make_shared<SymbolicTransposeCoefficientFunction>(value);
  }

  static ngcore::RegisterClassForArchive<SymbolicMatrixProductCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_matrix_product;
  static ngcore::RegisterClassForArchive<SymbolicInnerProductCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_inner_product;
  static ngcore::RegisterClassForArchive<SymbolicMetricInnerProductCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_metric_inner_product;
  static ngcore::RegisterClassForArchive<SymbolicTraceCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_trace;
  static ngcore::RegisterClassForArchive<SymbolicTransposeCoefficientFunction,
                                         CoefficientFunction>
      reg_symbolic_transpose;

  bool IsVectorField(const TensorFieldCoefficientFunction &t)
  {
    auto m = t.Meta();
    return m.Rank() == 1 && m.CovarianceMask() == 0;
  }

  bool IsOneForm(const TensorFieldCoefficientFunction &t)
  {
    auto m = t.Meta();
    return m.Rank() == 1 && m.CovarianceMask() == 1;
  }

  shared_ptr<TensorFieldCoefficientFunction> TensorFieldCF(const shared_ptr<CoefficientFunction> &cf,
                                                           const string &covariant_indices)
  {
    auto checked_cf = RequireNonNull(cf, "TensorFieldCF");
    auto meta = TensorMeta::FromCovString(covariant_indices);
    return TensorFieldCF(checked_cf, meta);
  }

  shared_ptr<TensorFieldCoefficientFunction> TensorFieldCF(const shared_ptr<CoefficientFunction> &cf,
                                                           const TensorMeta &meta)
  {
    auto checked_cf = RequireNonNull(cf, "TensorFieldCF");
    // Tensor wrappers do not alter values. Remove incompatible metadata layers
    // instead of retaining a wrapper-only chain in the expression graph.
    while (auto tf = dynamic_pointer_cast<TensorFieldCoefficientFunction>(checked_cf))
    {
      if (tf->Meta() == meta)
        return tf;
      checked_cf = tf->GetFullCoefficient();
    }
    return make_shared<TensorFieldCoefficientFunction>(checked_cf, meta);
  }

  shared_ptr<VectorFieldCoefficientFunction> VectorFieldCF(const shared_ptr<CoefficientFunction> &cf)
  {
    auto checked_cf = RequireNonNull(cf, "VectorFieldCF");
    while (auto tf = dynamic_pointer_cast<TensorFieldCoefficientFunction>(checked_cf))
    {
      if (auto vf = dynamic_pointer_cast<VectorFieldCoefficientFunction>(tf))
        return vf;
      checked_cf = tf->GetFullCoefficient();
    }
    if (checked_cf->Dimensions().Size() != 1)
      throw Exception("VectorFieldCF: input must be a vector-valued CoefficientFunction");
    return make_shared<VectorFieldCoefficientFunction>(checked_cf);
  }

  shared_ptr<TensorFieldCoefficientFunction> PermuteTensorCF(shared_ptr<TensorFieldCoefficientFunction> tf,
                                                             const std::vector<int> &order)
  {
    tf = RequireNonNull(std::move(tf), "PermuteTensorCF");
    int rank = int(order.size());
    if (int(tf->Dimensions().Size()) != rank)
      throw Exception("PermuteTensorCF: rank mismatch");

    std::vector<char> seen(size_t(rank), 0);

    std::string sig = tf->GetSignature();
    std::string cov = tf->GetCovariantIndices();
    std::string out_sig(size_t(rank), 'a');
    std::string out_cov(size_t(rank), '1');

    for (int i = 0; i < rank; ++i)
    {
      int oi = order[size_t(i)];
      if (oi < 0 || oi >= rank)
        throw Exception("PermuteTensorCF: permutation index out of range");
      if (seen[size_t(oi)])
        throw Exception("PermuteTensorCF: order must be a permutation");
      seen[size_t(oi)] = 1;
      out_sig[size_t(i)] = sig[size_t(oi)];
      out_cov[size_t(i)] = cov[size_t(oi)];
    }

    auto out_cf = SymbolicEinsumCF(sig + "->" + out_sig, {tf});
    return TensorFieldCF(out_cf, out_cov);
  }

  shared_ptr<TensorFieldCoefficientFunction> TensorProduct(shared_ptr<TensorFieldCoefficientFunction> c1, shared_ptr<TensorFieldCoefficientFunction> c2)
  {
    c1 = RequireNonNull(std::move(c1), "TensorProduct");
    c2 = RequireNonNull(std::move(c2), "TensorProduct");

    auto m1 = c1->Meta();
    auto m2 = c2->Meta();
    auto mout = m1.Concatenated(m2);

    const auto eins = MakeTensorProductSignature(m1.Rank(), m2.Rank());

    auto out_cf = SymbolicEinsumCF(eins, {c1, c2});
    return TensorFieldCF(out_cf, mout);
  }

  shared_ptr<TensorFieldCoefficientFunction> ApplyProjectorToIndex(shared_ptr<TensorFieldCoefficientFunction> tf,
                                                                   shared_ptr<CoefficientFunction> proj,
                                                                   size_t index)
  {
    if (!tf || !proj)
      throw Exception("ApplyProjectorToIndex: inputs must be non-null");
    std::string sig = tf->GetSignature();
    if (index >= sig.size())
      throw Exception("ApplyProjectorToIndex: index out of range");

    char old_label = sig[index];
    char new_label = tf->Meta().FreshLabel();
    std::string sigmod = sig;
    sigmod[index] = new_label;

    // Contract one projector axis with the selected tensor axis while retaining
    // the original label and slot order in the output.
    std::string eins = ToString(new_label) + old_label + "," + sigmod + "->" + sig;

    auto result = SymbolicEinsumCF(eins, {proj, tf});
    return TensorFieldCF(result, tf->GetCovariantIndices());
  }

  static ngcore::RegisterClassForArchive<TensorFieldCoefficientFunction, CoefficientFunction>
      reg_tensor_field_cf;
  static ngcore::RegisterClassForArchive<VectorFieldCoefficientFunction, TensorFieldCoefficientFunction>
      reg_vector_field_cf;
}

void ExportTensorFields(py::module_ m)
{
  using namespace ngfem;
  using std::shared_ptr;
  using std::string;

  auto warn_deprecated = [](const char *old_name, const char *replacement)
  {
    const std::string message = std::string(old_name) +
                                " is deprecated. Use " + replacement;
    if (PyErr_WarnEx(PyExc_DeprecationWarning, message.c_str(), 2) < 0)
      throw py::python_error();
  };

  // TensorField
  py::class_<TensorFieldCoefficientFunction,
             CoefficientFunction>(
      m, "TensorField",
      "Coefficient-function wrapper carrying tensor-axis variance metadata.")
      .def(py::new_([](shared_ptr<CoefficientFunction> cf, string cov_indices)
                    {
                      auto field = TensorFieldCF(cf, cov_indices);
                      // Explicit TensorField construction discards a form or
                      // vector's Python dispatch while retaining all values.
                      if (typeid(*field) != typeid(TensorFieldCoefficientFunction))
                        return make_shared<TensorFieldCoefficientFunction>(
                            field->GetFullCoefficient(), field->Meta());
                      return field;
                    }),
           py::arg("cf"), py::arg("covariant_indices"),
           "Wrap cf as a tensor field. Use '1' for covariant and '0' for contravariant axes.")

      .def_prop_ro("covariant_indices",
                             &TensorFieldCoefficientFunction::GetCovariantIndices,
                             "Variance string with one '0' or '1' per tensor axis.")
      .def_prop_ro("coef",
                             &TensorFieldCoefficientFunction::GetFullCoefficient,
                             "The wrapped full-shaped NGSolve coefficient function.")

      .def_static("from_cf", [warn_deprecated](shared_ptr<CoefficientFunction> cf, string cov_indices)
                  {
      warn_deprecated("TensorField.from_cf", "TensorField(cf, covariant_indices=...)");
      return TensorFieldCF(cf, cov_indices); }, py::arg("cf"), py::arg("covariant_indices"), "Deprecated: construct TensorField(cf, covariant_indices=...) directly.")
      .def(NGSPickle<TensorFieldCoefficientFunction>());

  // VectorField
  py::class_<VectorFieldCoefficientFunction,
             TensorFieldCoefficientFunction>(
      m, "VectorField", "Contravariant rank-one tensor field.")
      .def(py::new_([](shared_ptr<CoefficientFunction> cf)
                    { return VectorFieldCF(cf); }),
           py::arg("cf"), "Wrap a vector-valued coefficient function as a VectorField.")
      .def_static("from_cf", [warn_deprecated](shared_ptr<CoefficientFunction> cf)
                  {
      warn_deprecated("VectorField.from_cf", "VectorField(cf)");
      return VectorFieldCF(cf); }, py::arg("cf"), "Deprecated: construct VectorField(cf) directly.")
      .def(NGSPickle<VectorFieldCoefficientFunction>());

  m.def("MakeTensorField", [warn_deprecated](shared_ptr<CoefficientFunction> cf, string cov_indices)
        {
        warn_deprecated("MakeTensorField", "TensorField(cf, covariant_indices=...)");
        return TensorFieldCF(cf, cov_indices); }, py::arg("cf"), py::arg("covariant_indices"), "Deprecated: construct TensorField(cf, covariant_indices=...) directly.");

  m.def("MakeVectorField", [warn_deprecated](shared_ptr<CoefficientFunction> cf)
        {
        warn_deprecated("MakeVectorField", "VectorField(cf)");
        return VectorFieldCF(cf); }, py::arg("cf"), "Deprecated: construct VectorField(cf) directly.");

  m.def("TensorProduct", [](shared_ptr<TensorFieldCoefficientFunction> a, shared_ptr<TensorFieldCoefficientFunction> b)
        { return TensorProduct(a, b); }, py::arg("a"), py::arg("b"), "Return the tensor product, with axes and variance metadata of a followed by those of b.");
  m.def("_ScaleCoefficient", &ScaleCoefficientCF);
  m.def("_SumCoefficients", &SymbolicSumCF);
  m.def("_EinsumCoefficient", &SymbolicEinsumCF,
        py::arg("signature"), py::arg("inputs"),
        "Internal bridge used by typed tensor operations and benchmarks to "
        "construct a reconstructible symbolic einsum.");
}
