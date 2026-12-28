#include "riemannian_manifold.hpp"
#include "tensor_fields.hpp"
#include "coefficient_grad.hpp"
#include "kforms.hpp"
#include "kforms_internal.hpp"
#include "symbolic_expression.hpp"

#include <coefficient_stdmath.hpp>
#include <core/register_archive.hpp>
#include <python_comp.hpp>
#include <algorithm>
#include <cctype>
#include <vector>

namespace ngfem
{
    namespace
    {
        // A unit factor on element rules. As a coefficient node it also
        // checks the domain when its containing expression is evaluated later.
        class ReggeEdgeVolumeSideCF
            : public T_CoefficientFunction<ReggeEdgeVolumeSideCF, CoefficientFunctionNoDerivative>
        {
            static void Check(VorB vb)
            {
                if (vb == BBND)
                    throw Exception(
                        "Regge edge algebra requires an adjacent volume element for "
                        "ambient metric factors. Use an element-edge rule such as "
                        "dx(element_vb=BBND).");
            }

        public:
            ReggeEdgeVolumeSideCF() : T_CoefficientFunction(1, false) {}

            string GetDescription() const override { return "ReggeEdgeVolumeSide"; }

            void CheckContext(const CFContext &context) const override
            {
                Check(context.EvalVB());
            }

            template <typename MIR, typename T, ORDERING ORD>
            void T_Evaluate(const MIR &rule, BareSliceMatrix<T, ORD> values) const
            {
                Check(rule.GetTransformation().VB());
                values.AddSize(1, rule.Size()) = T(1.0);
            }

            using CoefficientFunction::NonZeroPattern;
            void NonZeroPattern(const ProxyUserData &,
                                FlatArray<FlatVector<AutoDiffDiff<1, NonZero>>>,
                                FlatVector<AutoDiffDiff<1, NonZero>> values) const override
            {
                values = AutoDiffDiff<1, NonZero>(true);
            }
        };

        ngcore::RegisterClassForArchive<ReggeEdgeVolumeSideCF, CoefficientFunction>
            register_regge_edge_volume_side;

        inline int DeltaSign(int n, int k)
        {
            int exponent = n * (k + 1) + 1;
            return (exponent % 2 == 0) ? 1 : -1;
        }

        char FreshLabel(std::string_view used)
        {
            for (char c : SIGNATURE)
                if (used.find(c) == std::string_view::npos)
                    return c;
            throw Exception("s_op (double-form): not enough signature labels available");
        }

        bool ContainsProxy(const shared_ptr<CoefficientFunction> &cf)
        {
            bool contains_proxy = false;
            cf->TraverseDAG([&](CoefficientFunction &node)
                             { contains_proxy = contains_proxy || dynamic_cast<ProxyFunction *>(&node); });
            return contains_proxy;
        }

        void ValidateTensorInput(const shared_ptr<TensorFieldCoefficientFunction> &tf,
                                 int dim, const char *name)
        {
            if (!tf)
                throw Exception(std::string(name) + ": input must be non-null");
            if (auto form = dynamic_pointer_cast<KFormCoefficientFunction>(tf))
            {
                int form_dim = form->DimensionOfSpace();
                bool unknown_scalar_dimension = form_dim == 0 && form->Meta().Rank() == 0;
                if (form_dim != dim && !unknown_scalar_dimension)
                    throw Exception(std::string(name) + ": tensor dimension does not match manifold dimension");
                return;
            }
            for (int axis_dim : tf->Dimensions())
                if (axis_dim != dim)
                    throw Exception(std::string(name) + ": tensor dimension does not match manifold dimension");
        }

        void ValidateMetricVorB(VorB vb, const char *name)
        {
            if (vb != VOL && vb != BND && vb != BBND)
                throw Exception(std::string(name) + ": VorB must be VOL, BND, or BBND");
        }

        void ValidateProjectionMode(int mode, int maximum, const char *name)
        {
            if (mode < 0 || mode > maximum)
                throw Exception(std::string(name) + ": mode must be between 0 and " + ToString(maximum));
        }

        shared_ptr<CoefficientFunction> ApplyMetricToAxis(
            const shared_ptr<TensorFieldCoefficientFunction> &tf,
            const shared_ptr<CoefficientFunction> &metric, size_t axis)
        {
            const auto &meta = tf->Meta();
            if (meta.Rank() <= 2)
            {
                if (axis == 0)
                    return SymbolicMatrixProductCF(metric, tf);
                return SymbolicMatrixProductCF(tf, metric);
            }

            const auto signature = meta.Sig();
            const char output_label = signature[axis];
            const char input_label = meta.FreshLabel();
            auto input_signature = signature;
            input_signature[axis] = input_label;
            return SymbolicEinsumCF(
                input_signature + "," + output_label + input_label + "->" + signature,
                {tf, metric});
        }

        struct CurvatureSources
        {
            shared_ptr<CoefficientFunction> g_deriv;
            shared_ptr<CoefficientFunction> chr1;
            shared_ptr<CoefficientFunction> chr2;
            shared_ptr<DoubleFormCoefficientFunction> Riemann;
            shared_ptr<TensorFieldCoefficientFunction> Curvature;
            shared_ptr<DoubleFormCoefficientFunction> Ricci;
            shared_ptr<DoubleFormCoefficientFunction> Einstein;
            shared_ptr<ScalarFieldCoefficientFunction> Scalar;
        };

        // Native Regge operators omit the determinant normalization used by
        // the geometric curvature operator (Gauss curvature in dimension two).
        shared_ptr<TensorFieldCoefficientFunction> NormalizeReggeCurvature(
            shared_ptr<CoefficientFunction> raw, shared_ptr<CoefficientFunction> determinant, int dim)
        {
            auto normalized = ScaleCoefficientCF(raw, 1 / determinant);
            if (dim == 2)
                return ScalarFieldCF(normalized, dim);
            return TensorFieldCF(normalized, "00");
        }

        CurvatureSources FromProxy(shared_ptr<ProxyFunction> g_proxy,
                                   shared_ptr<CoefficientFunction> determinant,
                                   int dim, bool change_riemann_sign = false)
        {
            CurvatureSources src;
            src.g_deriv = g_proxy->GetAdditionalProxy("grad");
            src.chr1 = g_proxy->GetAdditionalProxy("christoffel");
            src.chr2 = g_proxy->GetAdditionalProxy("christoffel2");
            if (change_riemann_sign)
                src.Riemann = DoubleFormCF(EinsumCF("ijkl->ijlk", {g_proxy->GetAdditionalProxy("Riemann")}), 2, 2, dim);
            else
                src.Riemann = DoubleFormCF(g_proxy->GetAdditionalProxy("Riemann"), 2, 2, dim);
            src.Curvature = NormalizeReggeCurvature(
                g_proxy->GetAdditionalProxy("curvature"), determinant, dim);
            src.Ricci = DoubleFormCF(g_proxy->GetAdditionalProxy("Ricci"), 1, 1, dim);
            src.Einstein = DoubleFormCF(g_proxy->GetAdditionalProxy("Einstein"), 1, 1, dim);
            src.Scalar = ScalarFieldCF(g_proxy->GetAdditionalProxy("scalar"), dim);
            if (!src.g_deriv || !src.chr1 || !src.chr2 || !src.Riemann || !src.Curvature || !src.Ricci || !src.Einstein || !src.Scalar)
                throw Exception("In RMF: Could not load all additional proxy functions");
            return src;
        }

        CurvatureSources FromRegge(shared_ptr<ngcomp::GridFunction> gf,
                                   shared_ptr<ngcomp::FESpace> regge_space,
                                   shared_ptr<CoefficientFunction> determinant,
                                   int dim, bool change_riemann_sign = false)
        {
            CurvatureSources src;
            auto diffop_grad = regge_space->GetAdditionalEvaluators()["grad"];
            auto diffop_chr1 = regge_space->GetAdditionalEvaluators()["christoffel"];
            auto diffop_chr2 = regge_space->GetAdditionalEvaluators()["christoffel2"];
            auto diffop_Riemann = regge_space->GetAdditionalEvaluators()["Riemann"];
            auto diffop_curvature = regge_space->GetAdditionalEvaluators()["curvature"];
            auto diffop_Ricci = regge_space->GetAdditionalEvaluators()["Ricci"];
            auto diffop_Einstein = regge_space->GetAdditionalEvaluators()["Einstein"];
            auto diffop_scalar = regge_space->GetAdditionalEvaluators()["scalar"];

            if (!diffop_grad || !diffop_chr1 || !diffop_chr2 || !diffop_Riemann || !diffop_curvature || !diffop_Ricci || !diffop_Einstein || !diffop_scalar || !gf)
                throw Exception("In RMF: Could not load all additional evaluators");

            src.g_deriv = make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_grad);
            src.g_deriv->SetDimensions(diffop_grad->Dimensions());

            src.chr1 = make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_chr1);
            src.chr1->SetDimensions(diffop_chr1->Dimensions());

            src.chr2 = make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_chr2);
            src.chr2->SetDimensions(diffop_chr2->Dimensions());

            auto Riemann_gf = make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_Riemann);
            Riemann_gf->SetDimensions(diffop_Riemann->Dimensions());
            if (change_riemann_sign)
                src.Riemann = DoubleFormCF(EinsumCF("ijkl->ijlk", {Riemann_gf}), 2, 2, dim);
            else
                src.Riemann = DoubleFormCF(Riemann_gf, 2, 2, dim);

            auto Curvature_gf = make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_curvature);
            Curvature_gf->SetDimensions(diffop_curvature->Dimensions());
            src.Curvature = NormalizeReggeCurvature(Curvature_gf, determinant, dim);

            auto Ricci_gf = make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_Ricci);
            Ricci_gf->SetDimensions(diffop_Ricci->Dimensions());
            src.Ricci = DoubleFormCF(Ricci_gf, 1, 1, dim);

            auto Einstein_gf = make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_Einstein);
            Einstein_gf->SetDimensions(diffop_Einstein->Dimensions());
            src.Einstein = DoubleFormCF(Einstein_gf, 1, 1, dim);

            src.Scalar = ScalarFieldCF(make_shared<ngcomp::GridFunctionCoefficientFunction>(gf, diffop_scalar), dim);
            return src;
        }

        CurvatureSources FromCF(const RiemannianManifold &M, shared_ptr<CoefficientFunction> g, shared_ptr<CoefficientFunction> g_inv, bool change_riemann_sign = false)
        {
            CurvatureSources src;
            int dim = M.Dimension();

            if (g->GetDescription() == "Identity matrix" && !g->IsVariable())
            {
                Array<int> dims3({dim, dim, dim});
                src.g_deriv = ZeroCF(dims3);
                src.chr1 = ZeroCF(dims3);
                src.chr2 = ZeroCF(dims3);
                src.Riemann = ZeroDoubleForm(2, 2, dim);
                if (dim == 2)
                    src.Curvature = ScalarFieldCF(make_shared<ConstantCoefficientFunction>(0.0), dim);
                else
                    src.Curvature = TensorFieldCF(ZeroCF(Array<int>({dim, dim})), "00");
                src.Ricci = ZeroDoubleForm(1, 1, dim);
                src.Scalar = ScalarFieldCF(make_shared<ConstantCoefficientFunction>(0.0), dim);
                src.Einstein = ZeroDoubleForm(1, 1, dim);
                return src;
            }

            src.g_deriv = GradCF(g, dim);
            Array<shared_ptr<CoefficientFunction>> values(dim * dim * dim);

            for (auto i : Range(dim))
                for (auto j : Range(dim))
                    for (auto k : Range(dim))
                    {
                        values[i * dim * dim + j * dim + k] = 0.5 * (MakeComponentCoefficientFunction(src.g_deriv, i * dim * dim + j + dim * k) + MakeComponentCoefficientFunction(src.g_deriv, j * dim * dim + i + dim * k) - MakeComponentCoefficientFunction(src.g_deriv, k * dim * dim + i + dim * j));
                    }
            auto tmp = MakeVectorialCoefficientFunction(std::move(values));
            src.chr1 = tmp->Reshape(Array<int>({dim, dim, dim}));
            src.chr2 = EinsumCF("ijl,lk->ijk", {src.chr1, g_inv});

            auto chr1_grad = GradCF(src.chr1, dim);
            auto lin_part = chr1_grad - EinsumCF("ijkl->jikl", {chr1_grad});
            auto non_lin_part = EinsumCF("jlm,ikm->ijkl", {src.chr1, src.chr2}) - EinsumCF("ilm,jkm->ijkl", {src.chr2, src.chr1});
            if (change_riemann_sign)
                src.Riemann = DoubleFormCF(EinsumCF("ijkl->ijlk", {lin_part + non_lin_part}), 2, 2, dim);
            else
                src.Riemann = DoubleFormCF(lin_part + non_lin_part, 2, 2, dim);
            auto LeviCivita = M.GetLeviCivitaSymbol(false);
            string signature = SIGNATURE.substr(0, 4) + "," + SIGNATURE.substr(4, dim - 2) + SIGNATURE.substr(0, 2) + "," + SIGNATURE.substr(2 + dim, dim - 2) + SIGNATURE.substr(2, 2) + "->" + SIGNATURE.substr(4, dim - 2) + SIGNATURE.substr(2 + dim, dim - 2);
            double sign = change_riemann_sign ? -1.0 : 1.0;
            if (dim == 2)
                src.Curvature = ScalarFieldCF(-sign * 0.25 * EinsumCF(signature, {src.Riemann, LeviCivita, LeviCivita}), dim);
            else
                src.Curvature = TensorFieldCF(-sign * 0.25 * EinsumCF(signature, {src.Riemann, LeviCivita, LeviCivita}), "00");
            src.Ricci = change_riemann_sign ? DoubleFormCF(M.Trace(src.Riemann, 0, 2), 1, 1, dim)
                                            : DoubleFormCF(M.Trace(src.Riemann, 0, 3), 1, 1, dim);
            src.Scalar = dynamic_pointer_cast<ScalarFieldCoefficientFunction>(M.Trace(src.Ricci, 0, 1));
            src.Einstein = DoubleFormCF(src.Ricci - 0.5 * src.Scalar * g, 1, 1, dim);
            return src;
        }

        shared_ptr<DoubleFormCoefficientFunction> BlockDerivativeOperand(
            const shared_ptr<CoefficientFunction> &field, int dim, const char *name)
        {
            if (auto form = dynamic_pointer_cast<DoubleFormCoefficientFunction>(field))
                if (form->DimensionOfSpace() != 0)
                    return form;
            if (!field || field->Dimensions().Size() != 0)
                throw Exception(string(name) + ": expected DoubleForm or scalar field");
            if (auto tensor = dynamic_pointer_cast<TensorFieldCoefficientFunction>(field))
            {
                ValidateTensorInput(tensor, dim, name);
                // Keep scalar forms as semantic operands after changing metadata.
                return DoubleFormCF(
                    ScaleCoefficientCF(field, MakeConstantCoefficientFunction(1.0)), 0, 0, dim);
            }
            return DoubleFormCF(field, 0, 0, dim);
        }

        enum class BlockSide { Left, Right };

        enum class CovOp
        {
            Exterior,
            Codifferential
        };

        shared_ptr<DoubleFormCoefficientFunction> CovExteriorOrCodiff(const RiemannianManifold &M,
                                                                      shared_ptr<DoubleFormCoefficientFunction> tf,
                                                                      BlockSide side,
                                                                      CovOp op,
                                                                      VorB vb,
                                                                      bool compile_inner)
        {
            const char *name = nullptr;
            if (op == CovOp::Exterior)
                name = (side == BlockSide::Left) ? "CovExteriorDerivative1" : "CovExteriorDerivative2";
            else
                name = (side == BlockSide::Left) ? "CovCodifferential1" : "CovCodifferential2";

            if (!tf)
                throw Exception(string(name) + ": input must be non-null");
            if (vb != VOL && vb != BND && !(vb == BBND && M.Dimension() == 2))
                throw Exception(string(name) + ": supported on VOL, BND, and BBND vertices in 2D");
            if (tf->DimensionOfSpace() != M.Dimension())
                throw Exception(string(name) + ": double-form dimension does not match manifold dimension");

            int p = tf->LeftDegree();
            int q = tf->RightDegree();
            int dim = M.Dimension();
            int intrinsic_dim = dim - int(vb);

            const int degree = side == BlockSide::Left ? p : q;
            const bool is_complex = tf->IsComplex();
            if (op == CovOp::Exterior && degree + 1 > intrinsic_dim)
                return kforms_internal::ZeroDoubleFormWithScalarType(
                    p + (side == BlockSide::Left), q + (side == BlockSide::Right), dim, is_complex);
            if (op == CovOp::Codifferential)
            {
                if (degree == 0)
                    return kforms_internal::ZeroDoubleFormWithScalarType(p, q, dim, is_complex);
                if (intrinsic_dim == 0)
                    return kforms_internal::ZeroDoubleFormWithScalarType(
                        p - (side == BlockSide::Left), q - (side == BlockSide::Right), dim, is_complex);
            }

            auto cov_der = M.CovDerivative(tf, vb, compile_inner);

            auto project_if_needed = [&](shared_ptr<DoubleFormCoefficientFunction> df)
            {
                if (vb != BND || df->Meta().Rank() == 0)
                    return df;
                auto projected = M.ProjectTensorToEuclideanTangent(static_pointer_cast<TensorFieldCoefficientFunction>(df));
                return DoubleFormCF(projected, df->LeftDegree(), df->RightDegree(), dim);
            };

            if (op == CovOp::Exterior)
            {
                int total = p + q + 1;

                if (side == BlockSide::Left)
                {
                    auto alt = BlockAlternationByPermutationCF(cov_der, total, 0, p + 1);
                    double scale = 1.0 / double(Factorial(p));
                    auto out = ScaleCoefficientCF(
                        alt, make_shared<ConstantCoefficientFunction>(scale));
                    return project_if_needed(DoubleFormCF(out, p + 1, q, dim));
                }

                std::vector<int> order;
                order.reserve(size_t(total));
                for (int i = 0; i < p; ++i)
                    order.push_back(1 + i);
                order.push_back(0);
                for (int i = 0; i < q; ++i)
                    order.push_back(1 + p + i);

                auto reordered = PermuteTensorCF(cov_der, order);
                auto alt = BlockAlternationByPermutationCF(reordered, total, p, q + 1);
                double scale = 1.0 / double(Factorial(q));
                auto out = ScaleCoefficientCF(
                    alt, make_shared<ConstantCoefficientFunction>(scale));
                return project_if_needed(DoubleFormCF(out, p, q + 1, dim));
            }

            if (side == BlockSide::Left)
            {
                auto traced = M.Trace(cov_der, 0, 1, vb);
                auto out = ScaleCoefficientCF(
                    traced, make_shared<ConstantCoefficientFunction>(-1.0));
                return project_if_needed(DoubleFormCF(out, p - 1, q, dim));
            }

            auto traced = M.Trace(cov_der, 0, size_t(p + 1), vb);
            auto out = ScaleCoefficientCF(
                traced, make_shared<ConstantCoefficientFunction>(-1.0));
            return project_if_needed(DoubleFormCF(out, p, q - 1, dim));
        }

    } // namespace

    using namespace std;
    RiemannianManifold::RiemannianManifold(shared_ptr<CoefficientFunction> _g, double normal_sign_, bool change_riemann_sign_)
        : has_trial(false), is_regge(false), is_proxy(false), change_riemann_sign(change_riemann_sign_),
          normal_sign(normal_sign_), regge_space(nullptr), g(_g)
    {
        if (!_g)
            throw Exception("In RMF: metric must be non-null");
        if (_g->Dimensions().Size() != 2 || _g->Dimensions()[0] != _g->Dimensions()[1])
            throw Exception("In RMF: input must be a square matrix");
        if (normal_sign != 1.0 && normal_sign != -1.0)
            throw Exception("In RMF: normal_sign must be +1 or -1");

        // check if _g involves a trial function
        TraverseSemanticDAG(_g, [&](CoefficientFunction &nodecf)
                            {
          if (auto proxy = dynamic_cast<ProxyFunction*> (&nodecf))
            {
              if (proxy->IsTestFunction())
                  throw Exception("In RMF: test function not allowed");
              else
                  has_trial = true;
            } });

        // check if _g itself is a Regge trial function
        if (dynamic_pointer_cast<ProxyFunction>(g))
        {
            auto regge_proxy = dynamic_pointer_cast<ProxyFunction>(g);
            is_proxy = true;
            is_regge = true;
            if (regge_proxy->GetFESpace()->GetClassName().find(string("HCurlCurlFESpace")) == string::npos)
                throw Exception("In RMF: ProxyFunction must be from HCurlCurlFESpace");
            regge_space = regge_proxy->GetFESpace();
        }
        else if (auto gf = dynamic_pointer_cast<ngcomp::GridFunction>(g))
        {
            is_regge = true;
            if (gf->GetFESpace()->GetClassName().find(string("HCurlCurlFESpace")) == string::npos)
                throw Exception("In RMF: GridFunction must be from HCurlCurlFESpace");
            regge_space = gf->GetFESpace();
        }

        dim = g->Dimensions()[0];

        if (dim != 2 && dim != 3)
            throw Exception("In RMF: only 2D and 3D manifolds are supported");

        g_inv = InverseCF(g);

        // Volume forms on VOL, BND, BBND, and BBBND
        det_g = DeterminantCF(g);
        vol[VOL] = sqrt(det_g);
        auto one_cf = make_shared<ConstantCoefficientFunction>(1.0);
        tv = TangentialVectorCF(dim, false);
        nv = normal_sign * NormalVectorCF(dim);

        vol[BND] = one_cf;
        vol[BBND] = one_cf;
        vol[BBBND] = one_cf;

        if (dim == 2)
        {
            auto g_tv_norm = InnerProduct(g * tv, tv);
            vol[BND] = sqrt(g_tv_norm);
            g_tv = VectorFieldCF(1 / vol[BND] * tv);

            // A vertex has zero tangent space. Its volume factor is still one.
            const Array<int> point_matrix_dims{dim, dim};
            g_E = ZeroCF(point_matrix_dims);
            g_E_inv = ZeroCF(point_matrix_dims);
            P_E_g = ZeroCF(point_matrix_dims);
            P_E_g_T = P_E_g;

            // dim 2,2
            auto v_tang_vec = VertexTangentialVectorsCF(2);
            cnv[0] = MakeSubTensorCoefficientFunction(v_tang_vec, 0, {2}, {2});
            cnv[1] = MakeSubTensorCoefficientFunction(v_tang_vec, 1, {2}, {2});
            g_cnv[0] = VectorFieldCF(1 / sqrt(InnerProduct(g * cnv[0], cnv[0])) * cnv[0]);
            g_cnv[1] = VectorFieldCF(1 / sqrt(InnerProduct(g * cnv[1], cnv[1])) * cnv[1]);
            // Element-local reference angle minus the metric angle at a vertex.
            AngleDefect = ScalarFieldCF(
                acos(InnerProduct(cnv[0], cnv[1])) - acos(InnerProduct(g * g_cnv[0], g_cnv[1])),
                dim);
        }
        else if (dim == 3)
        {
            vol[BND] = sqrt(InnerProduct(CofactorCF(g) * nv, nv));
            auto g_tv_norm = InnerProduct(g * tv, tv);
            vol[BBND] = sqrt(g_tv_norm);

            g_tv = VectorFieldCF(1 / vol[BBND] * tv);

            // The tangent length is intrinsic. Its lowered covector and
            // the two side frames also use the ambient volume metric.
            const auto volume_side = is_regge ? make_shared<ReggeEdgeVolumeSideCF>() : nullptr;
            const auto edge_ambient_inv = volume_side
                ? ScaleCoefficientCF(g_inv, volume_side)
                : g_inv;

            auto ef_tang_vec = EdgeFaceTangentialVectorsCF(3);
            cnv[0] = MakeSubTensorCoefficientFunction(ef_tang_vec, 0, {3}, {2});
            cnv[1] = MakeSubTensorCoefficientFunction(ef_tang_vec, 1, {3}, {2});

            for (int i = 0; i < 2; ++i)
            {
                auto n_euc = CrossProduct(TangentialVectorCF(dim, true), cnv[i]);
                auto dual_normal = edge_ambient_inv * n_euc;
                auto g_n = VectorFieldCF(1 / sqrt(InnerProduct(dual_normal, n_euc)) * dual_normal);
                g_nv_BBND[i] = g_n;

                auto proj_tv = InnerProduct(g * g_tv, cnv[i]);
                auto proj_n = InnerProduct(g * g_n, cnv[i]);
                auto cnv_g = cnv[i] - g_tv * proj_tv - g_n * proj_n;
                auto cnv_g_norm = sqrt(InnerProduct(g * cnv_g, cnv_g));
                g_cnv[i] = VectorFieldCF(1 / cnv_g_norm * cnv_g);
            }

            auto n_euc_0 = CrossProduct(TangentialVectorCF(dim, true), cnv[0]);
            auto n_euc_1 = CrossProduct(TangentialVectorCF(dim, true), cnv[1]);
            AngleDefect = ScalarFieldCF(
                acos(InnerProduct(n_euc_0, n_euc_1)) - acos(InnerProduct(g * g_nv_BBND[0], g_nv_BBND[1])),
                dim);

            const auto edge_covector = g * g_tv;
            const auto g_tv_lower = OneFormCF(volume_side
                ? ScaleCoefficientCF(edge_covector, volume_side)
                : edge_covector);
            g_E = TensorProduct(g_tv_lower, g_tv_lower);
            g_E_inv = TensorProduct(g_tv, g_tv);
            P_E_g = TensorProduct(g_tv, g_tv_lower);
            P_E_g_T = TransposeCF(P_E_g);
        }

        // A Regge grid function on a boundary rule exposes only its
        // tangential trace. The face algebra needs the full one-sided metric.
        // Lift the metric alone so the field acted on keeps its boundary rule.
        const bool lift_face_metric = is_regge && !is_proxy;
        const auto face_ambient = lift_face_metric
            ? ngcomp::MakeBoundaryFromVolumeCoefficientFunction(g)
            : g;
        const auto face_ambient_inv = lift_face_metric ? InverseCF(face_ambient) : g_inv;
        const auto normal_scale = lift_face_metric
            ? 1 / sqrt(InnerProduct(face_ambient_inv * nv, nv))
            : vol[VOL] / vol[BND];
        const auto normal_covector = OneFormCF(normal_scale * nv);
        g_nv = VectorFieldCF(SymbolicMatrixProductCF(face_ambient_inv, normal_covector));

        g_F = face_ambient - TensorProduct(normal_covector, normal_covector);
        g_F_inv = face_ambient_inv - TensorProduct(g_nv, g_nv);
        P_F_g = IdentityCF(dim) - TensorProduct(g_nv, normal_covector);
        P_F_g_T = TransposeCF(P_F_g);
    }

    void RiemannianManifold::EnsureCurvature() const
    {
        std::call_once(curvature_once, [this]
        {
            CurvatureSources sources;
            if (is_regge)
            {
                if (is_proxy)
                {
                    auto g_proxy = dynamic_pointer_cast<ProxyFunction>(g);
                    sources = FromProxy(
                        g_proxy, det_g, dim, change_riemann_sign);
                }
                else
                {
                    auto gf = dynamic_pointer_cast<ngcomp::GridFunction>(g);
                    sources = FromRegge(
                        gf, regge_space, det_g, dim, change_riemann_sign);
                }
            }
            else
            {
                sources = FromCF(*this, g, g_inv, change_riemann_sign);
            }

            g_deriv = sources.g_deriv;
            chr1 = sources.chr1;
            chr2 = sources.chr2;
            Riemann = sources.Riemann;
            Curvature = sources.Curvature;
            Ricci = sources.Ricci;
            Einstein = sources.Einstein;
            Scalar = sources.Scalar;
            auto connection = EinsumCF("ijk,k->ij",
                {chr1->Reshape(Array<int>{dim, dim, dim}), g_nv});
            // NGSolve's Weingarten tensor differentiates the unflipped
            // Euclidean normal. With II(X,Y) = g(n_g, nabla_X Y), the
            // mapped facet contribution is its negative scaled by g(n_g, n_e).
            auto geometry = (-normal_sign * vol[VOL] / vol[BND]) * WeingartenCF(dim);
            auto projected = EinsumCF("ia,ij,jb->ab", {P_F_g, connection + geometry, P_F_g});
            SFF = DoubleFormCF(projected, 1, 1, dim);
        });
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetMetric() const
    {
        if (!g_typed)
            g_typed = DoubleFormCF(g, 1, 1, dim);
        return g_typed;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetMetricF() const
    {
        if (!g_F_typed)
            g_F_typed = DoubleFormCF(g_F, 1, 1, dim);
        return g_F_typed;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetMetricFInverse() const
    {
        if (!g_F_inv_typed)
            g_F_inv_typed = TensorFieldCF(g_F_inv, "00");
        return g_F_inv_typed;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetMetricE() const
    {
        if (!g_E_typed)
            g_E_typed = DoubleFormCF(g_E, 1, 1, dim);
        return g_E_typed;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetMetricEInverse() const
    {
        if (!g_E_inv_typed)
            g_E_inv_typed = TensorFieldCF(g_E_inv, "00");
        return g_E_inv_typed;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetMetricInverse() const
    {
        if (!g_inv_typed)
            g_inv_typed = TensorFieldCF(g_inv, "00");
        return g_inv_typed;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetVolumeForm(VorB vb) const
    {
        if (vb != VOL && vb != BND && vb != BBND && vb != BBBND)
            throw Exception("GetVolumeForm: VorB must be VOL, BND, BBND, or BBBND");
        return vol[int(vb)];
    }

    RiemannianManifold::MetricPair
    RiemannianManifold::SelectMetricPair(VorB vb, const char *error) const
    {
        switch (vb)
        {
        case VOL:
            return {g, g_inv};
        case BND:
            return {g_F, g_F_inv};
        case BBND:
            return {g_E, g_E_inv};
        default:
            throw Exception(error);
        }
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::ContractionMatrix(
        const MetricPair &metrics, VorB vb, bool first_covariant, bool second_covariant) const
    {
        if (first_covariant == second_covariant)
            return first_covariant ? metrics.inverse : metrics.metric;
        if (vb == VOL)
            return nullptr;

        // Columns pair with the first slot and rows with the second.
        // Project a vector by P and a covector by its transpose.
        if (vb == BND)
            return first_covariant ? P_F_g_T : P_F_g;
        return first_covariant ? P_E_g_T : P_E_g;
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Raise(shared_ptr<TensorFieldCoefficientFunction> tf, size_t index, VorB vb) const
    {
        ValidateTensorInput(tf, dim, "Raise");
        if (tf->Dimensions().Size() <= index)
            throw Exception(ToString("Raise: Dimension of tf = ") + ToString(tf->Dimensions().Size()) + "<= index = " + ToString(index));

        const auto &metric_inv = SelectMetricPair(
            vb, "Raise: only implemented for VOL, BND, and BBND").inverse;

        auto m = tf->Meta();
        if (!m.Covariant(index))
            throw Exception("Raise: index is already contravariant");

        auto mout = m.WithCovariant(index, false);
        auto out_cf = ApplyMetricToAxis(tf, metric_inv, index);
        if (m.Rank() == 1 && dynamic_pointer_cast<OneFormCoefficientFunction>(tf))
            return VectorFieldCF(out_cf);

        return TensorFieldCF(out_cf, mout);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Raise(shared_ptr<TensorFieldCoefficientFunction> tf, const std::vector<size_t> &indices, VorB vb) const
    {
        ValidateTensorInput(tf, dim, "Raise");
        if (indices.size() > tf->Dimensions().Size())
            throw Exception(ToString("Raise: number of indices = ") + ToString(indices.size()) + " exceeds tensor dimension = " + ToString(tf->Dimensions().Size()));

        shared_ptr<TensorFieldCoefficientFunction> out = tf;
        for (auto index : indices)
            out = Raise(out, index, vb);
        return out;
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Lower(shared_ptr<TensorFieldCoefficientFunction> tf, size_t index, VorB vb) const
    {
        ValidateTensorInput(tf, dim, "Lower");
        if (tf->Dimensions().Size() <= index)
            throw Exception(ToString("Lower: Dimension of tf = ") + ToString(tf->Dimensions().Size()) + "<= index = " + ToString(index));

        const auto &metric = SelectMetricPair(
            vb, "Lower: only implemented for VOL, BND, and BBND").metric;

        auto m = tf->Meta();
        if (index >= m.Rank())
            throw Exception("Lower: index out of range");
        if (m.Covariant(index))
            throw Exception("Lower: index is already covariant");

        auto mout = m.WithCovariant(index, true);
        auto out_cf = ApplyMetricToAxis(tf, metric, index);
        if (m.Rank() == 1 && dynamic_pointer_cast<VectorFieldCoefficientFunction>(tf))
            return OneFormCF(out_cf);

        return TensorFieldCF(out_cf, mout);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Lower(shared_ptr<TensorFieldCoefficientFunction> tf, const std::vector<size_t> &indices, VorB vb) const
    {
        ValidateTensorInput(tf, dim, "Lower");
        if (indices.size() > tf->Dimensions().Size())
            throw Exception(ToString("Lower: number of indices = ") + ToString(indices.size()) + " exceeds tensor dimension = " + ToString(tf->Dimensions().Size()));

        shared_ptr<TensorFieldCoefficientFunction> out = tf;
        for (auto index : indices)
            out = Lower(out, index, vb);
        return out;
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::GetLeviCivitaSymbol(bool covariant) const
    {
        if (covariant)
        {
            if (!levi_civita_cov)
            {
                auto levi_civita_symbol = LeviCivitaCF(dim);
                levi_civita_cov = TensorFieldCF(GetVolumeForm(VOL) * levi_civita_symbol, string(dim, '1'));
            }
            return levi_civita_cov;
        }

        if (!levi_civita_contra)
        {
            auto levi_civita_symbol = LeviCivitaCF(dim);
            levi_civita_contra = TensorFieldCF(make_shared<ConstantCoefficientFunction>(1.0) / GetVolumeForm(VOL) * levi_civita_symbol, string(dim, '0'));
        }
        return levi_civita_contra;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetMetricDerivative() const
    {
        EnsureCurvature();
        return g_deriv;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::GetChristoffelSymbol(bool second_kind) const
    {
        EnsureCurvature();
        return second_kind ? chr2 : chr1;
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::GetRiemannCurvatureTensor() const
    {
        EnsureCurvature();
        return Riemann;
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::GetCurvatureOperator() const
    {
        EnsureCurvature();
        return Curvature;
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::GetRicciTensor() const
    {
        EnsureCurvature();
        return Ricci;
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::GetEinsteinTensor() const
    {
        EnsureCurvature();
        return Einstein;
    }

    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::GetScalarCurvature() const
    {
        EnsureCurvature();
        return ScalarFieldCF(Scalar, dim);
    }

    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::GetGaussCurvature() const
    {
        if (dim != 2)
            throw Exception("In RMF: Gauss curvature only available in 2D");
        EnsureCurvature();
        return dynamic_pointer_cast<ScalarFieldCoefficientFunction>(Curvature);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::GetSecondFundamentalForm() const
    {
        EnsureCurvature();
        // A Regge boundary trace contains only the tangential-tangential
        // metric. The normal and connection need the full volume metric, so
        // evaluate the complete expression on the adjacent volume facet.
        if (is_regge && !is_proxy)
            return DoubleFormCF(
                ngcomp::MakeBoundaryFromVolumeCoefficientFunction(SFF), 1, 1, dim);
        return SFF;
    }
    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::GetGeodesicCurvature() const
    {
        if (dim != 2)
            throw Exception("In RMF: Geodesic curvature only available in 2D");
        EnsureCurvature();
        auto curvature = InnerProduct(SFF * g_tv, g_tv);
        if (is_regge && !is_proxy)
            curvature = ngcomp::MakeBoundaryFromVolumeCoefficientFunction(curvature);
        return ScalarFieldCF(curvature, dim);
    }

    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::GetMeanCurvature() const
    {
        EnsureCurvature();
        // Wrap the complete contraction once; its inverse metric must use the
        // same volume trace as the second fundamental form.
        auto curvature = this->Trace(SFF, 0, 1, BND);
        if (is_regge && !is_proxy)
            return ScalarFieldCF(
                ngcomp::MakeBoundaryFromVolumeCoefficientFunction(curvature), dim);
        return dynamic_pointer_cast<ScalarFieldCoefficientFunction>(curvature);
    }

    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::GetAngleDefect() const
    {
        if (!AngleDefect)
            throw Exception("In RMF: Angle defect not available");
        return AngleDefect;
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::ProjectTensorToEuclideanTangent(shared_ptr<TensorFieldCoefficientFunction> tf) const
    {
        ValidateTensorInput(tf, dim, "ProjectTensorToEuclideanTangent");
        auto m = tf->Meta();
        if (m.Rank() == 0)
            return tf;

        auto current = tf;
        const auto &cov_ind = tf->GetCovariantIndices();
        for (size_t i = 0; i < m.Rank(); ++i)
        {
            auto proj = (cov_ind[i] == '1') ? P_F_g : P_F_g_T;
            current = ApplyProjectorToIndex(current, proj, i);
        }
        return current;
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::ProjectTensor(shared_ptr<TensorFieldCoefficientFunction> tf, int mode) const
    {
        ValidateTensorInput(tf, dim, "ProjectTensor");
        ValidateProjectionMode(mode, 3, "ProjectTensor");
        auto m = tf->Meta();
        if (m.Rank() == 0)
        {
            if (mode == 2)
                throw Exception("ProjectTensor: cannot take normal component of rank-0 tensor");
            return tf;
        }

        if (mode == 0)
            return tf;

        auto current = tf;
        const auto &cov_ind = tf->GetCovariantIndices();
        auto edge_proj = P_E_g;

        if (mode == 1)
        {
            for (size_t i = 0; i < m.Rank(); ++i)
            {
                auto proj = (cov_ind[i] == '1') ? P_F_g : P_F_g_T;
                current = ApplyProjectorToIndex(current, proj, i);
            }
            return current;
        }

        if (mode == 2)
        {
            for (size_t i = 1; i < m.Rank(); ++i)
            {
                auto proj = (cov_ind[i] == '1') ? P_F_g : P_F_g_T;
                current = ApplyProjectorToIndex(current, proj, i);
            }
            return Contraction(current, g_nv, 0);
        }

        if (mode == 3)
        {
            if (!edge_proj)
                throw Exception("ProjectTensor: edge projector not available");
            for (size_t i = 0; i < m.Rank(); ++i)
            {
                auto proj = (cov_ind[i] == '1') ? edge_proj : P_E_g_T;
                current = ApplyProjectorToIndex(current, proj, i);
            }
            return current;
        }

        throw Exception("ProjectTensor: unreachable projection mode");
    }

    shared_ptr<VectorFieldCoefficientFunction> RiemannianManifold::GetNV() const
    {
        return g_nv;
    }

    shared_ptr<VectorFieldCoefficientFunction> RiemannianManifold::GetEdgeTangent() const
    {
        return g_tv;
    }

    shared_ptr<VectorFieldCoefficientFunction> RiemannianManifold::GetEdgeNormal(int i) const
    {
        if (i < 0 || i > 1)
            throw Exception("GetEdgeNormal: index must be 0 or 1");
        if (!g_nv_BBND[i])
            throw Exception("GetEdgeNormal: normal not available");
        return g_nv_BBND[i];
    }

    shared_ptr<VectorFieldCoefficientFunction> RiemannianManifold::GetEdgeConormal(int i) const
    {
        if (i < 0 || i > 1)
            throw Exception("GetEdgeConormal: index must be 0 or 1");
        if (!g_cnv[i])
            throw Exception("GetEdgeConormal: conormal not available");
        return g_cnv[i];
    }

    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::IP(shared_ptr<TensorFieldCoefficientFunction> c1, shared_ptr<TensorFieldCoefficientFunction> c2, VorB vb, bool forms) const
    {
        ValidateTensorInput(c1, dim, "IP");
        ValidateTensorInput(c2, dim, "IP");
        string cov_ind1 = c1->GetCovariantIndices();
        string cov_ind2 = c2->GetCovariantIndices();

        if (cov_ind1.size() != cov_ind2.size())
            throw Exception("IP: size of c1 and c2 must match");
        if (c1->Dimensions().Size() && c1->Dimensions()[0] != c2->Dimensions()[0])
            throw Exception("IP: dimensions of c1 and c2 must match");

        if (c1->Dimensions().Size() && c1->Dimensions()[0] != dim)
            throw Exception(ToString("IP: dimensions of c1 and c2 must be ") + ToString(dim) + ". Received " + ToString(c1->Dimensions()[0]));

        const auto metrics = SelectMetricPair(
            vb, "IP: VorB must be VOL, BND, or BBND");
        const auto &metric_inv = metrics.inverse;
        const bool point_stratum = dim == 2 && vb == BBND;
        auto pairing_matrix = [&](size_t axis, bool transpose = false) -> shared_ptr<CoefficientFunction>
        {
            // One zero factor annihilates the entire point pairing. Keep
            // direct contractions on the other axes to spare index labels.
            if (point_stratum && axis != 0)
                return nullptr;
            const bool left_covariant = cov_ind1[axis] == '1';
            const bool right_covariant = cov_ind2[axis] == '1';
            return transpose
                       ? ContractionMatrix(metrics, vb, right_covariant, left_covariant)
                       : ContractionMatrix(metrics, vb, left_covariant, right_covariant);
        };

        auto apply_form_scaling = [&](shared_ptr<ScalarFieldCoefficientFunction> result)
        {
            if (!forms)
                return result;

            auto k1 = dynamic_pointer_cast<KFormCoefficientFunction>(c1);
            auto k2 = dynamic_pointer_cast<KFormCoefficientFunction>(c2);
            if (!k1 || !k2)
                throw Exception("IP: forms=true requires k-forms or double-forms");
            if (k1->Degree() != k2->Degree())
                throw Exception("IP: form degrees must match");

            double scale = 1.0 / double(Factorial(k1->Degree()));
            return ScalarFieldCF(
                ScaleCoefficientCF(result, make_shared<ConstantCoefficientFunction>(scale)), dim);
        };

        // At the maximum rank even one point metric needs an extra label.
        if (point_stratum && cov_ind1.size() == MAX_SIGNATURE_LABELS)
            return apply_form_scaling(ScalarFieldCF(
                ZeroWithScalarType(Array<int>{}, c1->IsComplex() || c2->IsComplex()), dim));

        if (forms)
        {
            auto k1 = dynamic_pointer_cast<KFormCoefficientFunction>(c1);
            auto k2 = dynamic_pointer_cast<KFormCoefficientFunction>(c2);
            if (k1 && k2 && k1->Degree() == k2->Degree())
                if (auto compact = kforms_internal::CompactKFormInnerProduct(
                        k1, k2, metric_inv))
                    return ScalarFieldCF(std::move(compact), dim);
        }

        if (cov_ind1.size() == 1 || cov_ind1.size() == 2)
        {
            Array<shared_ptr<CoefficientFunction>> metrics;
            Array<int> axes;
            for (size_t axis = 0; axis < cov_ind1.size(); ++axis)
                if (auto matrix = pairing_matrix(axis, axis == 1))
                {
                    metrics.Append(std::move(matrix));
                    axes.Append(int(axis));
                }
            return apply_form_scaling(
                ScalarFieldCF(SymbolicMetricInnerProductCF(c1, c2, metrics, axes), dim));
        }

        auto conjugated_c2 = SymbolicConjugateCF(c2);
        if (vb == VOL && cov_ind1 == "111" && cov_ind2 == "111")
            return apply_form_scaling(ScalarFieldCF(
                SymbolicCovariantRankThreeInnerProductCF(c1, conjugated_c2, metric_inv), dim));

        auto meta = c1->Meta();
        string signature_c1 = meta.Sig();
        string signature_c2 = signature_c1;
        string metric_signatures;
        Array<shared_ptr<CoefficientFunction>> cfs;
        cfs.Append(c1);
        cfs.Append(conjugated_c2);

        auto left = c1;
        size_t fresh_count = 0;
        for (size_t i = 0; i < cov_ind1.size(); ++i)
        {
            auto matrix = pairing_matrix(i);
            if (!matrix)
                continue;
            if (meta.Rank() + fresh_count == MAX_SIGNATURE_LABELS)
            {
                if (meta.Rank() == MAX_SIGNATURE_LABELS &&
                    (c1->IsZeroCF() || c2->IsZeroCF()))
                    return apply_form_scaling(ScalarFieldCF(
                        ZeroWithScalarType(Array<int>{}, c1->IsComplex() || c2->IsComplex()), dim));

                // Stage additional metric factors to keep each einsum within
                // the label budget while retaining the original left operand.
                left = TensorFieldCF(ApplyMetricToAxis(left, matrix, i), meta);
                continue;
            }
            char fresh = meta.FreshLabel(fresh_count++);
            signature_c2[i] = fresh;
            metric_signatures += "," + string(1, fresh) + string(1, signature_c1[i]);
            cfs.Append(std::move(matrix));
        }

        cfs[0] = left;
        auto result = ScalarFieldCF(
            SymbolicEinsumCF(signature_c1 + "," + signature_c2 + metric_signatures + "->", cfs),
            dim);
        return apply_form_scaling(result);
    }

    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::IP(shared_ptr<DoubleFormCoefficientFunction> c1, shared_ptr<DoubleFormCoefficientFunction> c2, VorB vb, bool forms) const
    {
        if (!c1 || !c2)
            throw Exception("IP: inputs must be non-null");
        if (c1->DimensionOfSpace() != dim || c2->DimensionOfSpace() != dim)
            throw Exception("IP: double-form dimension does not match manifold dimension");
        if (c1->LeftDegree() != c2->LeftDegree() || c1->RightDegree() != c2->RightDegree())
            throw Exception("IP: double-form degrees must match");

        if (forms)
        {
            const auto &metric_inv = SelectMetricPair(
                vb, "IP: VorB must be VOL, BND, or BBND").inverse;
            if (auto compact =
                    kforms_internal::CompactDoubleFormInnerProduct(
                        c1, c2, metric_inv))
                return ScalarFieldCF(std::move(compact), dim);
        }

        auto tf1 = static_pointer_cast<TensorFieldCoefficientFunction>(c1);
        auto tf2 = static_pointer_cast<TensorFieldCoefficientFunction>(c2);
        auto result = IP(tf1, tf2, vb, false);
        if (!forms)
            return result;

        double scale = 1.0 / double(Factorial(c1->LeftDegree()) * Factorial(c1->RightDegree()));
        return ScalarFieldCF(
            ScaleCoefficientCF(result, make_shared<ConstantCoefficientFunction>(scale)), dim);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Cross(shared_ptr<TensorFieldCoefficientFunction> c1, shared_ptr<TensorFieldCoefficientFunction> c2) const
    {
        ValidateTensorInput(c1, dim, "Cross");
        ValidateTensorInput(c2, dim, "Cross");
        string cov_ind1 = c1->GetCovariantIndices();
        string cov_ind2 = c2->GetCovariantIndices();
        if (cov_ind1.size() != 1 || cov_ind2.size() != 1)
            throw Exception("Cross: only available for vector fields and 1-forms yet.");
        if (c1->Dimensions()[0] != 3 || c2->Dimensions()[0] != 3)
        {
            throw Exception("Cross: only available for 3D yet.");
        }

        if (cov_ind1 == cov_ind2)
        {
            if (cov_ind1[0] == '1')
            {
                // both 1-forms
                return VectorFieldCF(SymbolicEinsumCF("ijk,j,k->i", {GetLeviCivitaSymbol(false), c1, c2}));
            }
            else
            {
                // both vector-fields
                return VectorFieldCF(SymbolicEinsumCF("ai,ijk,j,k->a", {g_inv, GetLeviCivitaSymbol(true), c1, c2}));
            }
        }
        if (cov_ind1[0] == '1')
        {
            // c1 1-form, c2 vector field
            return VectorFieldCF(SymbolicEinsumCF("ijk,j,kl,l->i", {GetLeviCivitaSymbol(false), c1, g, c2}));
        }
        else
        {
            // c1 vector field, c2 1-form
            return VectorFieldCF(SymbolicEinsumCF("ijk,jl,l,k->i", {GetLeviCivitaSymbol(false), g, c1, c2}));
        }
    }

    shared_ptr<KFormCoefficientFunction> RiemannianManifold::MakeKForm(shared_ptr<CoefficientFunction> cf, int k) const
    {
        return KFormCF(cf, k, dim);
    }

    shared_ptr<KFormCoefficientFunction> RiemannianManifold::Star(shared_ptr<KFormCoefficientFunction> a, VorB vb) const
    {
        return HodgeStar(a, *this, vb);
    }

    shared_ptr<KFormCoefficientFunction> RiemannianManifold::InvStar(shared_ptr<KFormCoefficientFunction> a, VorB vb) const
    {
        return InverseHodgeStar(a, *this, vb);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::InvStar(shared_ptr<DoubleFormCoefficientFunction> a, VorB vb) const
    {
        return InverseHodgeStar(a, *this, vb);
    }

    shared_ptr<KFormCoefficientFunction> RiemannianManifold::Coderivative(shared_ptr<KFormCoefficientFunction> a) const
    {
        if (!a)
            throw Exception("Coderivative: input must be non-null");
        if (a->DimensionOfSpace() != dim)
            throw Exception("Coderivative: form dimension does not match manifold dimension");

        int k = a->Degree();
        if (k == 0)
            return ZeroKForm(0, dim);

        auto first_star = Star(a);
        auto d_first_star = ExteriorDerivative(first_star);
        auto second_star = Star(d_first_star);
        if (dim == 3 && k == 2 && !is_regge && !has_trial)
            if (auto compact = kforms_internal::TryCompactCoderivative3D(
                    a, g, g_inv, vol[VOL], second_star))
                return compact;

        int sign = DeltaSign(dim, k);
        if (sign == 1)
            return second_star;

        auto signed_cf = ScaleCoefficientCF(second_star, make_shared<ConstantCoefficientFunction>(-1.0));
        return KFormCF(signed_cf, k - 1, dim);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::CovExteriorDerivative1(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb, bool compile_inner) const
    {
        return CovExteriorOrCodiff(*this, tf, BlockSide::Left, CovOp::Exterior, vb, compile_inner);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::CovExteriorDerivative2(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb, bool compile_inner) const
    {
        return CovExteriorOrCodiff(*this, tf, BlockSide::Right, CovOp::Exterior, vb, compile_inner);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::CovCodifferential1(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb, bool compile_inner) const
    {
        return CovExteriorOrCodiff(*this, tf, BlockSide::Left, CovOp::Codifferential, vb, compile_inner);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::CovCodifferential2(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb, bool compile_inner) const
    {
        return CovExteriorOrCodiff(*this, tf, BlockSide::Right, CovOp::Codifferential, vb, compile_inner);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovDerivative(shared_ptr<TensorFieldCoefficientFunction> c1, VorB vb, bool compile_inner) const
    {
        ValidateTensorInput(c1, dim, "CovDerivative");
        ValidateMetricVorB(vb, "CovDerivative");
        if (vb == BBND)
        {
            const auto &meta = c1->Meta();
            if (dim == 2)
            {
                // The derivative has a covariant slot in the zero tangent space.
                Array<int> shape{dim};
                shape += c1->Dimensions();
                auto zero = ZeroWithScalarType(shape, c1->IsComplex());
                if (meta.Rank() == 0)
                    return OneFormCF(zero);
                return TensorFieldCF(zero, meta.Prepended(true));
            }

            bool has_proxy = has_trial;
            TraverseSemanticDAG(c1, [&](const CoefficientFunction &node)
                                { has_proxy |= dynamic_cast<const ProxyFunction *>(&node) != nullptr; });
            if (has_proxy)
                throw Exception("CovDerivative(BBND): trial and test proxies are not supported");

            auto tangent = TangentialVectorCF(dim, true);
            auto unit = VectorFieldCF(tangent / sqrt(InnerProduct(g * tangent, tangent)));
            auto unit_covector = Lower(unit);
            const auto signature = c1->GetSignature();
            const auto variance = c1->GetCovariantIndices();
            shared_ptr<CoefficientFunction> component = c1;
            if (meta.Rank())
            {
                string contraction = signature;
                Array<shared_ptr<CoefficientFunction>> operands{c1};
                for (size_t i = 0; i < variance.size(); ++i)
                {
                    contraction += ',';
                    contraction += signature[i];
                    operands.Append(variance[i] == '1' ? unit : unit_covector);
                }
                component = SymbolicEinsumCF(contraction + "->", operands);
            }
            if (compile_inner)
                component = Compile(component, false, 0);

            // In one dimension the metric unit frame is parallel. Only the
            // scalar component of the restricted tensor needs differentiation.
            auto gradient = coefficient_grad_internal::TetrahedronEdgeGradient(component);
            auto along_edge = InnerProduct(gradient, unit);
            shared_ptr<TensorFieldCoefficientFunction> derivative =
                OneFormCF(ScaleCoefficientCF(unit_covector, along_edge));
            for (char axis : variance)
                derivative = TensorProduct(derivative, axis == '1' ? unit_covector : unit);
            return derivative;
        }
        EnsureCurvature();

        shared_ptr<TensorFieldCoefficientFunction> result;
        bool zero_connection = chr2->IsZeroCF();
        auto connection = vb == BND && is_regge && !is_proxy && c1->Dimensions().Size() > 0
            ? ngcomp::MakeBoundaryFromVolumeCoefficientFunction(chr2)
            : chr2;

        shared_ptr<CoefficientFunction> input_cf = compile_inner
                                                       ? c1->GetFullCoefficient()
                                                       : static_pointer_cast<CoefficientFunction>(c1);
        if (!input_cf)
            throw Exception("CovDerivative: input coefficient must be non-null");
        if (compile_inner)
        {
            if (ContainsProxy(input_cf))
                throw Exception("CovDerivative: inner graph compilation is not supported for trial/test functions");
            // Share one compiled graph between the gradient and all connection terms.
            input_cf = Compile(input_cf, false, 0);
        }

        // scalar field
        if (c1->Dimensions().Size() == 0)
        {
            result = OneFormCF(GradCF(input_cf, dim));
        }

        // vector field
        else if (dynamic_pointer_cast<VectorFieldCoefficientFunction>(c1))
        {
            auto result_cf = GradCF(input_cf, dim);
            if (!zero_connection)
                result_cf = SymbolicSumCF(
                    result_cf, SymbolicEinsumCF("ikj,k->ij", {connection, input_cf}));
            result = TensorFieldCF(result_cf, "10");
        }

        // one-form field
        else if (dynamic_pointer_cast<OneFormCoefficientFunction>(c1))
        {
            auto result_cf = GradCF(input_cf, dim);
            if (!zero_connection)
                result_cf = SymbolicSumCF(
                    result_cf,
                    ScaleCoefficientCF(
                        SymbolicEinsumCF("ijk,k->ij", {connection, input_cf}),
                        make_shared<ConstantCoefficientFunction>(-1.0)));
            result = TensorFieldCF(result_cf, "11");
        }

        // General tensor field
        else
        {
            string signature = c1->GetSignature();
            string tmp_signature = signature;
            string cov_ind = c1->GetCovariantIndices();
            char new_char = FreshLabel(signature);

            auto result_cf = GradCF(input_cf, dim);
            if (!zero_connection)
            {
                for (size_t i = 0; i < signature.size(); i++)
                {
                    tmp_signature = signature;
                    tmp_signature[i] = FreshLabel(signature + std::string(1, new_char));
                    if (cov_ind[i] == '1')
                    {
                        // covariant
                        string einsum_signature = ToString(new_char) + signature[i] + tmp_signature[i] + "," + tmp_signature + "->" + new_char + signature;
                        auto term = SymbolicEinsumCF(einsum_signature, {connection, input_cf});
                        result_cf = SymbolicSumCF(
                            result_cf,
                            ScaleCoefficientCF(term, make_shared<ConstantCoefficientFunction>(-1.0)));
                    }
                    else
                    {
                        // contravariant
                        string einsum_signature = ToString(new_char) + tmp_signature[i] + signature[i] + "," + tmp_signature + "->" + new_char + signature;
                        result_cf = SymbolicSumCF(
                            result_cf, SymbolicEinsumCF(einsum_signature, {connection, input_cf}));
                    }
                }
            }
            result = TensorFieldCF(result_cf, "1" + cov_ind);
        }

        if (vb == BND)
        {
            const auto &cov_ind = result->GetCovariantIndices();
            for (size_t i = 0; i < cov_ind.size(); ++i)
            {
                if (cov_ind[i] == '1')
                    result = ApplyProjectorToIndex(result, P_F_g, i);
                else
                    result = ApplyProjectorToIndex(result, P_F_g_T, i);
            }
        }

        return result;
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovHessian(shared_ptr<TensorFieldCoefficientFunction> c1) const
    {
        ValidateTensorInput(c1, dim, "CovHessian");
        if (auto sf = dynamic_pointer_cast<ScalarFieldCoefficientFunction>(c1))
            return CovDerivative(OneFormCF(GradCF(sf, dim)));
        else
            return CovDerivative(CovDerivative(c1));
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovDivergence(shared_ptr<TensorFieldCoefficientFunction> c1, VorB vb) const
    {
        ValidateTensorInput(c1, dim, "CovDivergence");
        if (c1->Dimensions().Size() == 0)
            throw Exception("CovDivergence: TensorField must have at least one index");
        if (vb == BBND && dim == 3)
            throw Exception("CovDivergence: supported on VOL, BND, and BBND vertices in 2D");

        return this->Trace(this->CovDerivative(c1, vb), 0, 1, vb);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::CovDivergence(shared_ptr<DoubleFormCoefficientFunction> c1, int slot, VorB vb) const
    {
        if (!c1)
            throw Exception("CovDivergence: input must be non-null");
        if (c1->DimensionOfSpace() != dim)
            throw Exception("CovDivergence: double-form dimension does not match manifold dimension");
        if (slot != 0 && slot != 1)
            throw Exception("CovDivergence: slot must be 0/1 or 'left'/'right'");

        int p = c1->LeftDegree();
        int q = c1->RightDegree();
        if (slot == 0 && p == 0)
            throw Exception("CovDivergence: left slot degree is zero");
        if (slot == 1 && q == 0)
            throw Exception("CovDivergence: right slot degree is zero");
        if (vb == BBND && dim == 3)
            throw Exception("CovDivergence: supported on VOL, BND, and BBND vertices in 2D");

        auto cov = CovDerivative(static_pointer_cast<TensorFieldCoefficientFunction>(c1), vb);
        size_t trace_idx = (slot == 0) ? 1 : size_t(p + 1);
        auto tr = Trace(cov, 0, trace_idx, vb);

        int out_p = (slot == 0) ? p - 1 : p;
        int out_q = (slot == 1) ? q - 1 : q;
        return DoubleFormCF(tr->GetFullCoefficient(), out_p, out_q, dim);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovCurl(shared_ptr<TensorFieldCoefficientFunction> c1) const
    {
        ValidateTensorInput(c1, dim, "CovCurl");
        if (c1->Dimensions().Size() == 0)
            throw Exception("CovCurl: called with scalar field");
        EnsureCurvature();

        if (dim == 3)
        {
            if (auto of = dynamic_pointer_cast<OneFormCoefficientFunction>(c1))
            {
                return VectorFieldCF(SymbolicEinsumCF("ijk,jk->i", {GetLeviCivitaSymbol(false), GradCF(c1, dim)}));
            }
            else if (auto vf = dynamic_pointer_cast<VectorFieldCoefficientFunction>(c1))
            {
                return VectorFieldCF(SymbolicEinsumCF("ijk,jk->i", {GetLeviCivitaSymbol(false), GradCF(Lower(c1), dim)}));
            }
            else if (c1->Dimensions().Size() == 2 && c1->GetCovariantIndices() == "11")
            {
                // Row-wise curl for covariant (2,0)-tensors:
                // (Curl T)_{i}^p = eps^{pab} \nabla_a T_{ib}
                auto cov_der = CovDerivative(c1);
                return TensorFieldCF(SymbolicEinsumCF("pab,aib->ip", {GetLeviCivitaSymbol(false), cov_der}), "10");
            }
            else
                throw Exception("CovCurl: only available for vector fields, 1-forms, and covariant (2,0)-tensors yet. Invoked with signature " + c1->GetSignature() + " and covariant indices " + c1->GetCovariantIndices());
        }
        else if (dim == 2)
        {
            if (auto of = dynamic_pointer_cast<OneFormCoefficientFunction>(c1))
            {
                return ScalarFieldCF(SymbolicEinsumCF("ij,ij->", {GetLeviCivitaSymbol(false), GradCF(c1, dim)}), dim);
            }
            else if (auto vf = dynamic_pointer_cast<VectorFieldCoefficientFunction>(c1))
            {
                return ScalarFieldCF(SymbolicEinsumCF("ij,ij->", {GetLeviCivitaSymbol(false), GradCF(Lower(c1), dim)}), dim);
            }
            else if (c1->Dimensions().Size() == 2 && c1->GetCovariantIndices() == "11")
            {
                auto connection = SymbolicEinsumCF("jim,mk->jik", {chr2, c1});
                auto covariant_part = SymbolicSumCF(
                    GradCF(c1, dim),
                    ScaleCoefficientCF(connection, make_shared<ConstantCoefficientFunction>(-1.0)));
                return OneFormCF(SymbolicEinsumCF("jk,jik->i", {GetLeviCivitaSymbol(false), covariant_part}));
            }
            else
                throw Exception("CovCurl: only available for vector fields, 1-forms, and (2,0)-tensors yet. Invoked with signature " + c1->GetSignature() + " and covariant indices " + c1->GetCovariantIndices());
        }
        else
            throw Exception("CovCurl: only available in 2D and 3D yet");
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovInc(shared_ptr<TensorFieldCoefficientFunction> c1, bool matrix) const
    {
        ValidateTensorInput(c1, dim, "CovInc");
        if (c1->Dimensions().Size() != 2 || c1->GetCovariantIndices() != "11")
            throw Exception("CovInc: expected a covariant rank-two tensor");
        if (matrix)
        {
            if (dim == 3)
            {
                // Dualize the full alternating Hessian. Both free indices
                // are contravariant; the unnormalized Levi-Civita contraction
                // restores the factor four in the usual matrix inc operator.
                auto full = CovInc(c1, false);
                auto epsilon = GetLeviCivitaSymbol(false);
                return TensorFieldCF(
                    ScaleCoefficientCF(
                        SymbolicEinsumCF("iab,jcd,abcd->ij", {epsilon, epsilon, full}),
                        make_shared<ConstantCoefficientFunction>(-1.0)),
                    "00");
            }
            else if (dim == 2)
            {
                return CovCurl(CovCurl(c1));
            }
            else
                throw Exception("CovInc: not implemented for dim = " + ToString(dim) + " yet");
        }
        shared_ptr<CoefficientFunction> cov_hesse = CovHessian(c1);
        auto neg_kjil = ScaleCoefficientCF(
            SymbolicEinsumCF("ijkl->kjil", {cov_hesse}),
            make_shared<ConstantCoefficientFunction>(-1.0));
        auto neg_ilkj = ScaleCoefficientCF(
            SymbolicEinsumCF("ijkl->ilkj", {cov_hesse}),
            make_shared<ConstantCoefficientFunction>(-1.0));
        auto klij = SymbolicEinsumCF("ijkl->klij", {cov_hesse});
        auto alternating = SymbolicSumCF(
            SymbolicSumCF(SymbolicSumCF(cov_hesse, neg_kjil), neg_ilkj), klij);
        auto p_cov_hesse = ScaleCoefficientCF(
            alternating, make_shared<ConstantCoefficientFunction>(0.25));
        auto permuted = SymbolicEinsumCF("ijkl->ikjl", {p_cov_hesse});
        return TensorFieldCF(
            ScaleCoefficientCF(permuted, make_shared<ConstantCoefficientFunction>(-1.0)),
            "1111");
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovEin(shared_ptr<TensorFieldCoefficientFunction> c1) const
    {
        ValidateTensorInput(c1, dim, "CovEin");
        auto J_c1 = J_op(c1);
        auto lap_term = CovLaplace(J_c1);
        auto def_term = CovDef(CovDivergence(J_c1));

        return TensorFieldCF(
            SymbolicSumCF(
                J_op(def_term),
                ScaleCoefficientCF(lap_term, make_shared<ConstantCoefficientFunction>(-0.5))),
            "11");
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovLaplace(shared_ptr<TensorFieldCoefficientFunction> c1) const
    {
        ValidateTensorInput(c1, dim, "CovLaplace");
        return CovDivergence(CovDerivative(c1));
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovDef(shared_ptr<TensorFieldCoefficientFunction> c1) const
    {
        ValidateTensorInput(c1, dim, "CovDef");
        if (c1->GetCovariantIndices().size() != 1 || c1->GetCovariantIndices()[0] != '1')
            throw Exception("CovDef: Only implemented for 1-forms");
        auto cov_der = CovDerivative(c1);
        return TensorFieldCF(
            ScaleCoefficientCF(
                SymbolicSumCF(Transpose(cov_der, 0, 1), cov_der),
                make_shared<ConstantCoefficientFunction>(0.5)),
            "11");
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::CovRot(shared_ptr<TensorFieldCoefficientFunction> c1) const
    {
        ValidateTensorInput(c1, dim, "CovRot");
        if (dim != 2)
            throw Exception("CovRot: only available in 2D");
        EnsureCurvature();

        if (auto sf = dynamic_pointer_cast<ScalarFieldCoefficientFunction>(c1))
        {
            return VectorFieldCF(SymbolicEinsumCF("ij,j->i", {GetLeviCivitaSymbol(false), GradCF(sf, dim)}));
        }
        else if (auto vf = dynamic_pointer_cast<VectorFieldCoefficientFunction>(c1))
        {
            auto gradient = SymbolicEinsumCF("jk,ki->ij", {GetLeviCivitaSymbol(false), GradCF(vf, dim)});
            auto connection = SymbolicEinsumCF("jq,qki,k->ij", {GetLeviCivitaSymbol(false), chr2, vf});
            return TensorFieldCF(SymbolicSumCF(gradient, connection), "00");
        }
        else if (auto of = dynamic_pointer_cast<OneFormCoefficientFunction>(c1))
        {
            return CovRot(VectorFieldCF(Raise(of)));
        }
        else
            throw Exception("CovRot: only available for scalar or vector fields. Invoked with signature " + c1->GetSignature() + " and covariant indices " + c1->GetCovariantIndices());
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::LichnerowiczLaplacian(shared_ptr<TensorFieldCoefficientFunction> c1) const
    {
        ValidateTensorInput(c1, dim, "LichnerowiczLaplacian");
        if (c1->Meta().Rank() != 2 || c1->GetCovariantIndices() != "11")
            throw Exception("LichnerowiczLaplacian: only implemented for covariant 2-tensors");

        auto laplace = CovLaplace(c1);
        auto raised = Raise(c1, std::vector<size_t>{0, 1});
        // Normalize the stored Riemann tensor to the default sign for this contraction.
        const double curvature_factor = change_riemann_sign ? 2.0 : -2.0;
        auto curvature = ScaleCoefficientCF(
            SymbolicEinsumCF("ikjl,kl->ij", {GetRiemannCurvatureTensor(), raised}),
            make_shared<ConstantCoefficientFunction>(curvature_factor));
        auto ricci_action_cf = SymbolicEinsumCF(
            "ik,kl,lj->ij", {GetRicciTensor(), g_inv, c1});
        auto ricci_action = TensorFieldCF(ricci_action_cf, "11");
        auto negative_ricci = ScaleCoefficientCF(
            ricci_action, make_shared<ConstantCoefficientFunction>(-1.0));
        auto negative_ricci_transpose = ScaleCoefficientCF(
            Transpose(ricci_action), make_shared<ConstantCoefficientFunction>(-1.0));
        return TensorFieldCF(
            SymbolicSumCF(
                SymbolicSumCF(laplace, curvature),
                SymbolicSumCF(negative_ricci, negative_ricci_transpose)),
            "11");
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Trace(shared_ptr<TensorFieldCoefficientFunction> tf, size_t index1, size_t index2, VorB vb) const
    {
        ValidateTensorInput(tf, dim, "Trace");
        if (index1 == index2)
            throw Exception("Trace: indices must be different");

        const auto metrics = SelectMetricPair(
            vb, "Trace: VorB must be VOL, BND, or BBND");

        auto m = tf->Meta();
        if (std::max(index1, index2) >= m.Rank())
            throw Exception("Trace: index out of range");

        auto mout = m.Erased2(index1, index2);
        auto trace_matrix = ContractionMatrix(metrics, vb, m.Covariant(index1), m.Covariant(index2));
        if (m.Rank() == MAX_SIGNATURE_LABELS && trace_matrix &&
            ((dim == 2 && vb == BBND) || (vb != VOL && tf->IsZeroCF())))
        {
            Array<int> shape(mout.Rank());
            shape = dim;
            return TensorFieldCF(ZeroWithScalarType(shape, tf->IsComplex()), mout);
        }

        std::string sig = tf->GetSignature();
        std::string sigout = Erase2Labels(sig, index1, index2);

        shared_ptr<CoefficientFunction> result;

        if (m.Rank() == 2)
        {
            auto component_matrix = ContractionMatrix(metrics, vb, m.Covariant(1), m.Covariant(0));
            auto native_trace = component_matrix
                                    ? SymbolicBilinearContractionCF(component_matrix, tf)
                                    : SymbolicTraceCF(tf);
            return ScalarFieldCF(native_trace, dim);
        }

        if (!trace_matrix)
        {
            std::string sigmod = sig;
            sigmod[index2] = sigmod[index1];

            std::string eins = sigmod + "->" + sigout;
            result = SymbolicEinsumCF(eins, {tf});
        }
        else
        {
            char fresh = m.FreshLabel();
            std::string sigmod = sig;
            sigmod[index2] = fresh;

            std::string metric_idx;
            metric_idx.reserve(2);
            metric_idx.push_back(fresh);
            metric_idx.push_back(sig[index1]);

            std::string eins = sigmod + "," + metric_idx + "->" + sigout;
            result = SymbolicEinsumCF(eins, {tf, trace_matrix});
        }

        return mout.Rank() ? TensorFieldCF(result, mout.CovString())
                           : ScalarFieldCF(result, dim);
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::Trace(shared_ptr<DoubleFormCoefficientFunction> tf, size_t l, VorB vb) const
    {
        if (!tf)
            throw Exception("Trace: input must be non-null");
        if (tf->DimensionOfSpace() != dim)
            throw Exception("Trace: double-form dimension does not match manifold dimension");
        ValidateMetricVorB(vb, "Trace");

        int p = tf->LeftDegree();
        int q = tf->RightDegree();
        if (l == 0)
            return tf;

        if (l > size_t(p) || l > size_t(q))
        {
            Array<int> dims;
            auto zero_cf = ZeroCF(dims);
            return ScalarFieldCF(zero_cf, dim);
        }

        const auto &metric_inv = SelectMetricPair(
            vb, "Trace: VorB must be VOL, BND, or BBND").inverse;

        auto current = tf;
        for (size_t i = 0; i < l; ++i)
            current = kforms_internal::TraceDoubleFormWithMetric(
                current, metric_inv);

        if (current->LeftDegree() == 0 && current->RightDegree() == 0)
            return ScalarFieldCF(current->GetFullCoefficient(), dim);

        return current;
    }

    shared_ptr<CoefficientFunction> RiemannianManifold::TraceSigma(shared_ptr<DoubleFormCoefficientFunction> tf, shared_ptr<DoubleFormCoefficientFunction> sigma, VorB vb) const
    {
        if (!tf || !sigma)
            throw Exception("TraceSigma: inputs must be non-null");
        if (tf->DimensionOfSpace() != dim)
            throw Exception("TraceSigma: double-form dimension does not match manifold dimension");
        if (sigma->DimensionOfSpace() != dim)
            throw Exception("TraceSigma: sigma dimension does not match manifold dimension");
        ValidateMetricVorB(vb, "TraceSigma");

        if (sigma->LeftDegree() != 1 || sigma->RightDegree() != 1)
            throw Exception("TraceSigma: sigma must be a (1,1) double form");

        int p = tf->LeftDegree();
        int q = tf->RightDegree();
        if (p == 0 || q == 0)
        {
            Array<int> dims;
            auto zero_cf = ZeroCF(dims);
            return ScalarFieldCF(zero_cf, dim);
        }

        auto sigma_tf = static_pointer_cast<TensorFieldCoefficientFunction>(sigma);
        auto sigma_raised = Raise(sigma_tf, std::vector<size_t>{0, 1}, vb);

        std::string sig = tf->GetSignature();
        std::string sig_out = Erase2Labels(sig, 0, size_t(p));

        std::string sigma_sig;
        sigma_sig.push_back(sig[0]);
        sigma_sig.push_back(sig[size_t(p)]);

        std::string eins = sig + "," + sigma_sig + "->" + sig_out;
        auto out_cf = SymbolicEinsumCF(eins, {tf, sigma_raised});

        if (sig_out.empty())
            return ScalarFieldCF(out_cf, dim);
        return DoubleFormCF(out_cf, p - 1, q - 1, dim);
    }

    shared_ptr<ScalarFieldCoefficientFunction> RiemannianManifold::SlotInnerProduct(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb, bool forms) const
    {
        if (!tf)
            throw Exception("SlotInnerProduct: input must be non-null");
        if (tf->DimensionOfSpace() != dim)
            throw Exception("SlotInnerProduct: double-form dimension does not match manifold dimension");
        ValidateMetricVorB(vb, "SlotInnerProduct");

        int p = tf->LeftDegree();
        int q = tf->RightDegree();
        if (p != q)
            throw Exception("SlotInnerProduct: double-form degrees must match");

        if (p == 0)
            return ScalarFieldCF(
                ScaleCoefficientCF(tf, make_shared<ConstantCoefficientFunction>(1.0)), dim);

        // Tracing both blocks to degree zero always yields a scalar field.
        auto out = dynamic_pointer_cast<ScalarFieldCoefficientFunction>(Trace(tf, size_t(p), vb));
        if (!out)
            throw Exception("SlotInnerProduct: expected a scalar after full trace");
        if (!forms)
            return out;
        double scale = 1.0 / double(Factorial(p));
        return ScalarFieldCF(
            ScaleCoefficientCF(out, make_shared<ConstantCoefficientFunction>(scale)), dim);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::ProjectDoubleForm(shared_ptr<DoubleFormCoefficientFunction> tf, int left_mode, int right_mode,
                                                                                    shared_ptr<VectorFieldCoefficientFunction> normal,
                                                                                    shared_ptr<VectorFieldCoefficientFunction> conormal,
                                                                                    bool project_remaining) const
    {
        if (!tf)
            throw Exception("ProjectDoubleForm: input must be non-null");
        if (tf->DimensionOfSpace() != dim)
            throw Exception("ProjectDoubleForm: double-form dimension does not match manifold dimension");
        ValidateProjectionMode(left_mode, 4, "ProjectDoubleForm");
        ValidateProjectionMode(right_mode, 4, "ProjectDoubleForm");
        if (normal && normal->Dimensions().Size() && normal->Dimensions()[0] != dim)
            throw Exception("ProjectDoubleForm: normal dimension does not match manifold dimension");
        if (conormal && conormal->Dimensions().Size() && conormal->Dimensions()[0] != dim)
            throw Exception("ProjectDoubleForm: conormal dimension does not match manifold dimension");

        int p = tf->LeftDegree();
        int q = tf->RightDegree();

        auto current = static_pointer_cast<TensorFieldCoefficientFunction>(tf);
        auto proj = P_F_g;
        auto n = g_nv;
        auto edge_proj = P_E_g;

        if (normal)
        {
            n = normal;
            proj = IdentityCF(dim) - TensorProduct(n, Lower(n));
        }

        bool needs_edge = (left_mode == 3 || left_mode == 4 || right_mode == 3 || right_mode == 4);
        if (needs_edge && !edge_proj)
            throw Exception("ProjectDoubleForm: edge tangent projector not available");

        bool needs_conormal = (left_mode == 4 || right_mode == 4);
        if (needs_conormal && dim == 2)
            throw Exception("ProjectDoubleForm: conormal mode requires a 3D edge");
        if (needs_conormal && !conormal)
            throw Exception("ProjectDoubleForm: conormal must be provided for mode 'm'");

        auto apply_slot = [&](int slot, int mode)
        {
            if (mode == 0)
                return;

            int &degree = (slot == 0) ? p : q;
            // Left insertion changes the starting index of the right block.
            const size_t start = (slot == 0) ? 0 : size_t(p);
            const size_t end = start + size_t(degree);
            if (mode == 1 || mode == 3)
            {
                const auto &projector = (mode == 1) ? proj : edge_proj;
                for (size_t i = start; i < end; ++i)
                    current = ApplyProjectorToIndex(current, projector, i);
                return;
            }

            // The remaining validated modes insert a normal (2) or conormal (4).
            if (degree == 0)
                throw Exception("ProjectDoubleForm: cannot contract empty slot");
            if (mode == 4 && project_remaining)
                for (size_t i = start + 1; i < end; ++i)
                    current = ApplyProjectorToIndex(current, edge_proj, i);
            current = Contraction(current, mode == 2 ? n : conormal, start);
            --degree;
        };

        apply_slot(0, left_mode);
        apply_slot(1, right_mode);

        return DoubleFormCF(current, p, q, dim);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::ContractSlot(shared_ptr<DoubleFormCoefficientFunction> tf, shared_ptr<VectorFieldCoefficientFunction> vf, int slot) const
    {
        if (!tf || !vf)
            throw Exception("ContractSlot: inputs must be non-null");
        if (tf->DimensionOfSpace() != dim)
            throw Exception("ContractSlot: double-form dimension does not match manifold dimension");
        ValidateTensorInput(vf, dim, "ContractSlot");

        int p = tf->LeftDegree();
        int q = tf->RightDegree();
        size_t index = 0;

        if (slot == 0)
        {
            if (p == 0)
                throw Exception("ContractSlot: left slot degree is zero");
            index = 0;
        }
        else if (slot == 1)
        {
            if (q == 0)
                throw Exception("ContractSlot: right slot degree is zero");
            index = size_t(p);
        }
        else
        {
            throw Exception("ContractSlot: slot must be 0/1 or 'left'/'right'");
        }

        auto out = Contraction(static_pointer_cast<TensorFieldCoefficientFunction>(tf), vf, index);
        return DoubleFormCF(out, slot == 0 ? p - 1 : p, slot == 1 ? q - 1 : q, dim);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Contraction(shared_ptr<TensorFieldCoefficientFunction> tf, shared_ptr<VectorFieldCoefficientFunction> vf, size_t slot) const
    {
        ValidateTensorInput(tf, dim, "Contraction");
        ValidateTensorInput(vf, dim, "Contraction");
        auto m = tf->Meta();
        if (slot >= m.Rank())
            throw Exception("Contraction: slot out of range");

        char a = m.Label(slot);
        std::string sig = tf->GetSignature();
        std::string sig_out = EraseLabel(sig, slot);

        shared_ptr<CoefficientFunction> out_cf;

        if (m.Covariant(slot))
        {
            std::string eins = sig + "," + std::string(1, a) + "->" + sig_out;
            out_cf = SymbolicEinsumCF(eins, {static_pointer_cast<CoefficientFunction>(tf), static_pointer_cast<CoefficientFunction>(vf)});
        }
        else
        {
            char b = m.FreshLabel();
            std::string eins = sig + "," + std::string(1, a) + std::string(1, b) + "," + std::string(1, b) + "->" + sig_out;
            out_cf = SymbolicEinsumCF(eins, {static_pointer_cast<CoefficientFunction>(tf), g, static_pointer_cast<CoefficientFunction>(vf)});
        }

        return m.Erased(slot).Rank() ? TensorFieldCF(out_cf, m.Erased(slot).CovString()) : ScalarFieldCF(out_cf, dim);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::Transpose(shared_ptr<TensorFieldCoefficientFunction> tf, size_t index1, size_t index2) const
    {
        ValidateTensorInput(tf, dim, "Transpose");
        if (index1 == index2)
            throw Exception("Transpose: indices must be different");
        if (tf->Dimensions().Size() <= max(index1, index2))
            throw Exception("Transpose: index out of range");

        if (tf->Meta().Rank() == 2 && index1 + index2 == 1)
        {
            auto cov_ind = tf->GetCovariantIndices();
            swap(cov_ind[index1], cov_ind[index2]);
            return TensorFieldCF(SymbolicTransposeCF(tf), cov_ind);
        }

        std::vector<int> order(tf->Meta().Rank());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = int(i);
        swap(order[index1], order[index2]);
        return PermuteTensorCF(tf, order);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::S_op(shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb) const
    {
        ValidateTensorInput(tf, dim, "S_op");
        if (tf->Dimensions().Size() != 2 || tf->Dimensions()[0] != tf->Dimensions()[1])
            throw Exception("S_op: only available for 2-tensors");
        if (tf->GetCovariantIndices() != "11")
            throw Exception("S_op: only implemented for covariant 2-tensors");
        switch (vb)
        {
        case VOL:
        {
            auto negative_trace = ScaleCoefficientCF(
                this->Trace(tf, 0, 1, VOL),
                make_shared<ConstantCoefficientFunction>(-1.0));
            auto trace_metric = ScaleCoefficientCF(g, negative_trace);
            return TensorFieldCF(SymbolicSumCF(Transpose(tf), trace_metric), "11");
        }
        case BND:
        {
            auto tangential = ApplyProjectorToIndex(Transpose(tf), P_F_g, 0);
            tangential = ApplyProjectorToIndex(tangential, P_F_g, 1);
            auto negative_trace = ScaleCoefficientCF(
                this->Trace(tf, 0, 1, BND),
                make_shared<ConstantCoefficientFunction>(-1.0));
            auto trace_metric = ScaleCoefficientCF(g_F, negative_trace);
            return TensorFieldCF(SymbolicSumCF(tangential, trace_metric), "11");
        }
        default:
            throw Exception("S_op: Only implemented for VOL and BND");
        }
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::S_op(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb) const
    {
        if (!tf)
            throw Exception("S_op: input must be non-null");
        if (tf->LeftDegree() != 1 || tf->RightDegree() != 1)
            throw Exception("S_op: DoubleForm input must be a (1,1) double form");

        auto out = S_op(static_pointer_cast<TensorFieldCoefficientFunction>(tf), vb);
        return DoubleFormCF(out->GetFullCoefficient(), 1, 1, dim);
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::s_op(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb) const
    {
        if (!tf)
            throw Exception("s_op: input must be non-null");
        if (tf->DimensionOfSpace() != dim)
            throw Exception("s_op: double-form dimension does not match manifold dimension");

        int p = tf->LeftDegree();
        int q = tf->RightDegree();
        if (q < 1)
            throw Exception("s_op: q must be at least 1");

        shared_ptr<CoefficientFunction> mix;
        switch (vb)
        {
        case VOL:
            mix = IdentityCF(dim);
            break;
        case BND:
            mix = P_F_g_T;
            break;
        default:
            throw Exception("s_op: only implemented for VOL and BND");
        }

        std::string sig = tf->GetSignature();
        std::string left_sig = sig.substr(0, size_t(p));
        std::string right_sig = sig.substr(size_t(p), size_t(q));
        char new_left = FreshLabel(sig);

        std::string out_sig;
        out_sig.reserve(size_t(p + q));
        out_sig.push_back(new_left);
        out_sig += left_sig;
        if (q > 1)
            out_sig += right_sig.substr(1);

        std::string gsig;
        gsig.reserve(2);
        gsig.push_back(new_left);
        gsig.push_back(right_sig[0]);

        std::string eins = gsig + "," + sig + "->" + out_sig;
        auto contracted = SymbolicEinsumCF(eins, {mix, tf});
        auto alt = BlockAlternationByPermutationCF(contracted, p + q, 0, p + 1);

        double scale = 1.0 / double(Factorial(p));
        auto out = ScaleCoefficientCF(alt, make_shared<ConstantCoefficientFunction>(scale));
        return DoubleFormCF(out, p + 1, q - 1, dim);
    }

    shared_ptr<TensorFieldCoefficientFunction> RiemannianManifold::J_op(shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb) const
    {
        ValidateTensorInput(tf, dim, "J_op");
        if (tf->Dimensions().Size() != 2 || tf->Dimensions()[0] != tf->Dimensions()[1])
            throw Exception("J_op: only available for 2-tensors");
        if (tf->GetCovariantIndices() != "11")
            throw Exception("J_op: only implemented for covariant 2-tensors");
        switch (vb)
        {
        case VOL:
        {
            auto negative_half_trace = ScaleCoefficientCF(
                this->Trace(tf, 0, 1, VOL),
                make_shared<ConstantCoefficientFunction>(-0.5));
            auto trace_metric = ScaleCoefficientCF(g, negative_half_trace);
            return TensorFieldCF(SymbolicSumCF(Transpose(tf), trace_metric), "11");
        }
        case BND:
        {
            auto tangential = ApplyProjectorToIndex(Transpose(tf), P_F_g, 0);
            tangential = ApplyProjectorToIndex(tangential, P_F_g, 1);
            auto negative_half_trace = ScaleCoefficientCF(
                this->Trace(tf, 0, 1, BND),
                make_shared<ConstantCoefficientFunction>(-0.5));
            auto trace_metric = ScaleCoefficientCF(g_F, negative_half_trace);
            return TensorFieldCF(SymbolicSumCF(tangential, trace_metric), "11");
        }
        default:
            throw Exception("J_op: Only implemented for VOL and BND");
        }
    }

    shared_ptr<DoubleFormCoefficientFunction> RiemannianManifold::J_op(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb) const
    {
        if (!tf)
            throw Exception("J_op: input must be non-null");
        if (tf->LeftDegree() != 1 || tf->RightDegree() != 1)
            throw Exception("J_op: DoubleForm input must be a (1,1) double form");

        auto out = J_op(static_pointer_cast<TensorFieldCoefficientFunction>(tf), vb);
        return DoubleFormCF(out->GetFullCoefficient(), 1, 1, dim);
    }

}

void ExportRiemannianManifold(py::module_ m)
{
    using namespace ngfem;

    auto parse_slot = [](py::object slot, const std::string &name) -> int
    {
        if (py::isinstance<py::str>(slot))
        {
            std::string s = py::cast<std::string>(slot);
            if (s == "left" || s == "0")
                return 0;
            if (s == "right" || s == "1")
                return 1;
            throw Exception(name + ": slot must be 'left'/'right' or 0/1");
        }
        if (py::isinstance<py::int_>(slot))
            return py::cast<int>(slot);
        throw Exception(name + ": slot must be 'left'/'right' or 0/1");
    };

    auto parse_proj = [](py::object mode, const std::string &name) -> int
    {
        if (py::isinstance<py::str>(mode))
        {
            std::string s = py::cast<std::string>(mode);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c)
                           { return static_cast<char>(std::tolower(c)); });
            if (s == "f" || s == "tangent" || s == "tan" || s == "1")
                return 1;
            if (s == "n" || s == "normal" || s == "2")
                return 2;
            if (s == "e" || s == "edge" || s == "3")
                return 3;
            if (s == "m" || s == "conormal" || s == "4")
                return 4;
            if (s == "none" || s == "0")
                return 0;
            throw Exception(name + ": mode must be 'F'/'tangent', 'n'/'normal', 'E'/'edge', 'm'/'conormal', or 'none'");
        }
        if (py::isinstance<py::int_>(mode))
            return py::cast<int>(mode);
        throw Exception(name + ": mode must be string or int");
    };

    py::class_<RiemannianManifold>(m, "RiemannianManifold")
        .def(py::init<shared_ptr<CoefficientFunction>, double, bool>(), "constructor", py::arg("metric"), py::arg("normal_sign") = 1.0, py::arg("change_riemann_sign") = false)
        .def("VolumeForm", &RiemannianManifold::GetVolumeForm, "return the volume form of given dimension", py::arg("vb"))
        .def_prop_ro("dim", &RiemannianManifold::GetDimension, "return the manifold dimension")
        .def_prop_ro("G", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetMetric(); }, "return the metric tensor")
        .def_prop_ro("G_F", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetMetricF(); }, "return the metric tensor g_F")
        .def_prop_ro("G_F_inv", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetMetricFInverse(); }, "return the inverse of the metric tensor g_F")
        .def_prop_ro("G_E", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetMetricE(); }, "Return the induced metric on the edge or vertex in ambient coordinates.")
        .def_prop_ro("G_E_inv", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetMetricEInverse(); }, "Return the tangential metric inverse on the edge or vertex in ambient coordinates.")
        .def_prop_ro("G_inv", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetMetricInverse(); }, "return the inverse of the metric tensor")
        .def_prop_ro("normal", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetNV(); }, "return the normal vector")
        .def_prop_ro("tangent", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetEdgeTangent(); }, "return the tangent vector")
        .def("EdgeNormal", [](shared_ptr<RiemannianManifold> self, int i)
             { return self->GetEdgeNormal(i); }, "return the edge normal (i=0 or 1)", py::arg("i"))
        .def("EdgeConormal", [](shared_ptr<RiemannianManifold> self, int i)
             { return self->GetEdgeConormal(i); }, "return the edge conormal (i=0 or 1)", py::arg("i"))
        .def_prop_ro("G_deriv", [](shared_ptr<RiemannianManifold> self)
                               { return self->GetMetricDerivative(); }, "return the derivative of the metric tensor")
        .def("Christoffel", [](shared_ptr<RiemannianManifold> self, bool second_kind)
             { return self->GetChristoffelSymbol(second_kind); }, "return the Christoffel symbol of the first or second kind", py::arg("second_kind") = false)
        .def("LeviCivitaSymbol", [](shared_ptr<RiemannianManifold> self, bool covariant)
             { return self->GetLeviCivitaSymbol(covariant); }, "Return the contravariant or covariant metric volume tensor", py::arg("covariant") = false)
        .def("Raise", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, size_t index, VorB vb)
             { return self->Raise(tf, index, vb); }, "Raise a tensor index using the manifold metric", py::arg("tf"), py::arg("index") = 0, py::arg("vb") = VOL)
        .def("Raise", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, const std::vector<size_t> &indices, VorB vb)
             { return self->Raise(tf, indices, vb); }, "Raise tensor indices using the manifold metric", py::arg("tf"), py::arg("indices"), py::arg("vb") = VOL)
        .def("Lower", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, size_t index, VorB vb)
             { return self->Lower(tf, index, vb); }, "Lower a tensor index using the manifold metric", py::arg("tf"), py::arg("index") = 0, py::arg("vb") = VOL)
        .def("Lower", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, const std::vector<size_t> &indices, VorB vb)
             { return self->Lower(tf, indices, vb); }, "Lower tensor indices using the manifold metric", py::arg("tf"), py::arg("indices"), py::arg("vb") = VOL)
        .def_prop_ro("Riemann", &RiemannianManifold::GetRiemannCurvatureTensor, "return the Riemann curvature tensor")
        .def_prop_ro("Curvature", &RiemannianManifold::GetCurvatureOperator, "Normalized geometric curvature operator: Gauss curvature in 2D, contravariant Q with Einstein = -g Q g in 3D. Equals the native Regge curvature operator divided by det(g).")
        .def_prop_ro("Gauss", &RiemannianManifold::GetGaussCurvature, "return the Gauss curvature in 2D")
        .def_prop_ro("Ricci", &RiemannianManifold::GetRicciTensor, "return the Ricci tensor")
        .def_prop_ro("Einstein", &RiemannianManifold::GetEinsteinTensor, "return the Einstein tensor")
        .def_prop_ro("Scalar", &RiemannianManifold::GetScalarCurvature, "return the scalar curvature")
        .def_prop_ro("SFF", &RiemannianManifold::GetSecondFundamentalForm, "return the second fundamental form")
        .def_prop_ro("GeodesicCurvature", &RiemannianManifold::GetGeodesicCurvature, "return the geodesic curvature")
        .def_prop_ro("MeanCurvature", &RiemannianManifold::GetMeanCurvature, "return the mean curvature")
        .def_prop_ro("AngleDefect", &RiemannianManifold::GetAngleDefect, "Element-local Euclidean reference angle minus metric angle: at vertices in 2D and edges in 3D. Evaluate with dx(element_vb=BBND).")
        .def("KForm", [](shared_ptr<RiemannianManifold> self, shared_ptr<CoefficientFunction> cf, int k)
             { return self->MakeKForm(cf, k); }, "Wrap a CoefficientFunction as a k-form using the manifold dimension", py::arg("cf"), py::arg("k"))
        .def("star", [](shared_ptr<RiemannianManifold> self, shared_ptr<KFormCoefficientFunction> a, VorB vb)
             { return self->Star(a, vb); }, "Hodge star of a k-form using the manifold metric", py::arg("a"), py::arg("vb") = VOL)
        .def("inv_star", [](shared_ptr<RiemannianManifold> self, shared_ptr<KFormCoefficientFunction> a, VorB vb)
             { return self->InvStar(a, vb); }, "Inverse Hodge star of a k-form using the manifold metric", py::arg("a"), py::arg("vb") = VOL)
        .def("inv_star", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> a, VorB vb)
             { return self->InvStar(a, vb); }, "Inverse Hodge star of a double-form using the manifold metric", py::arg("a"), py::arg("vb") = VOL)
        .def("delta", [](shared_ptr<RiemannianManifold> self, shared_ptr<KFormCoefficientFunction> a)
             { return self->Coderivative(a); }, "Exterior coderivative of a k-form using the manifold metric", py::arg("a"))
        .def("d_cov", [parse_slot](shared_ptr<RiemannianManifold> self, shared_ptr<CoefficientFunction> tf, py::object slot, VorB vb, bool compile_inner)
             {
                 auto df = BlockDerivativeOperand(tf, self->Dimension(), "d_cov");
                 int slot_id = parse_slot(slot, "d_cov");
                 if (slot_id == 0)
                     return self->CovExteriorDerivative1(df, vb, compile_inner);
                 if (slot_id == 1)
                     return self->CovExteriorDerivative2(df, vb, compile_inner);
                 throw Exception("d_cov: slot must be 0/1 or 'left'/'right'"); }, "Exterior covariant derivative of a double-form", py::arg("tf"), py::arg("slot") = "left", py::arg("vb") = VOL, py::arg("compile_inner") = false)
        .def("delta_cov", [parse_slot](shared_ptr<RiemannianManifold> self, shared_ptr<CoefficientFunction> tf, py::object slot, VorB vb, bool compile_inner)
             {
                 auto df = BlockDerivativeOperand(tf, self->Dimension(), "delta_cov");
                 int slot_id = parse_slot(slot, "delta_cov");
                 if (slot_id == 0)
                     return self->CovCodifferential1(df, vb, compile_inner);
                 if (slot_id == 1)
                     return self->CovCodifferential2(df, vb, compile_inner);
                 throw Exception("delta_cov: slot must be 0/1 or 'left'/'right'"); }, "Exterior covariant codifferential of a double-form", py::arg("tf"), py::arg("slot") = "left", py::arg("vb") = VOL, py::arg("compile_inner") = false)
        .def("ProjectDoubleForm", [parse_proj](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, py::object left, py::object right, py::object normal, py::object conormal, bool project_remaining)
             {
                 int left_mode = parse_proj(left, "ProjectDoubleForm");
                 int right_mode = parse_proj(right, "ProjectDoubleForm");
                 shared_ptr<VectorFieldCoefficientFunction> n = nullptr;
                 shared_ptr<VectorFieldCoefficientFunction> cn = nullptr;
                 if (!normal.is_none())
                     n = py::cast<shared_ptr<VectorFieldCoefficientFunction>>(normal);
                 if (!conormal.is_none())
                     cn = py::cast<shared_ptr<VectorFieldCoefficientFunction>>(conormal);
                 return self->ProjectDoubleForm(tf, left_mode, right_mode, n, cn, project_remaining); }, "Project a double form independently in its left and right slots. Normal and conormal modes reduce the selected degree by one. project_remaining controls edge projection of the indices remaining after conormal contraction.", py::arg("tf"), py::arg("left") = "none", py::arg("right") = "none", py::arg("normal") = py::none(), py::arg("conormal") = py::none(), py::arg("project_remaining") = true)
        .def("ProjectTensor", [parse_proj](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, py::object mode)
             {
                 int proj_mode = parse_proj(mode, "ProjectTensor");
                 return self->ProjectTensor(tf, proj_mode); }, "Project a tensor field onto tangent or normal components (normal contracts the first index)", py::arg("tf"), py::arg("mode") = "none")
        .def("ContractSlot", [parse_slot](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, shared_ptr<VectorFieldCoefficientFunction> vf, py::object slot)
             {
                 int slot_id = parse_slot(slot, "ContractSlot");
                 return self->ContractSlot(tf, vf, slot_id); }, "Contract a double-form with a vector in the left or right slot, reducing the corresponding degree", py::arg("tf"), py::arg("vf"), py::arg("slot") = "left")
        .def("InnerProduct", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf1, shared_ptr<DoubleFormCoefficientFunction> tf2, VorB vb, bool forms)
             { return self->IP(tf1, tf2, vb, forms); }, "InnerProduct of two DoubleForms", py::arg("tf1"), py::arg("tf2"), py::arg("vb") = VOL, py::arg("forms") = false)
        .def("InnerProduct", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf1, shared_ptr<TensorFieldCoefficientFunction> tf2, VorB vb, bool forms)
             { return self->IP(tf1, tf2, vb, forms); }, "InnerProduct of two TensorFields", py::arg("tf1"), py::arg("tf2"), py::arg("vb") = VOL, py::arg("forms") = false)
        .def("Cross", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf1, shared_ptr<TensorFieldCoefficientFunction> tf2)
             { return self->Cross(tf1, tf2); }, "Cross product in 3D of two vector fields, 1-forms, or both mixed. Returns the resulting vector-field.", py::arg("tf1"), py::arg("tf2"))
        .def("CovDerivative", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb, bool compile_inner)
             { return self->CovDerivative(tf, vb, compile_inner); },
             "Covariant derivative of a TensorField. BBND gives a shaped zero on 2D vertices "
             "and differentiates the intrinsic restriction on proxy-free tetrahedral element edges. "
             "compile_inner uses graph compilation on the unwrapped coefficient.",
             py::arg("tf"), py::arg("vb") = VOL, py::arg("compile_inner") = false)
        .def("CovDeriv", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb, bool compile_inner)
             { return self->CovDerivative(tf, vb, compile_inner); }, "Deprecated alias for CovDerivative.", py::arg("tf"), py::arg("vb") = VOL, py::arg("compile_inner") = false)
        .def("CovHessian", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->CovHessian(tf); }, "Covariant Hessian of a TensorField.", py::arg("tf"))
        .def("CovHesse", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->CovHessian(tf); }, "Deprecated alias for CovHessian.", py::arg("tf"))
        .def("CovCurl", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->CovCurl(tf); },
             "Covariant curl in 2D or 3D. A one-form or vector field gives a scalar "
             "in 2D and a vector field in 3D. The row-wise curl of a covariant rank-two "
             "tensor gives a one-form in 2D and a mixed tensor (lower, upper) in 3D.",
             py::arg("tf"))
        .def("CovInc", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, bool matrix = false)
             { return self->CovInc(tf, matrix); },
             "Covariant inc of a covariant rank-two tensor. The default returns the "
             "covariant (2,2) tensor with the library's factor 1/4. If matrix=True, "
             "return the unnormalized scalar curl-curl in 2D or its contravariant "
             "matrix representation in 3D: -epsilon^{iab} epsilon^{jcd} inc_{abcd}.",
             py::arg("tf"), py::arg("matrix") = false)
        .def("CovEin", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->CovEin(tf); }, "Covariant ein of a TensorField in 2D or 3D", py::arg("tf"))
        .def("CovLaplace", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->CovLaplace(tf); }, "Covariant Laplace of a TensorField ", py::arg("tf"))
        .def("LichnerowiczLaplacian", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->LichnerowiczLaplacian(tf); }, "Volume Lichnerowicz Laplacian for a symmetric covariant rank-two TensorField", py::arg("tf"))
        .def("CovDef", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->CovDef(tf); }, "Covariant Def (symmetric derivative) of a 1-form", py::arg("tf"))
        .def("CovRot", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf)
             { return self->CovRot(tf); }, "Covariant rot of a TensorField of maximal order 1 in 2D. Returns a contravariant tensor field.", py::arg("tf"))
        // A DoubleForm is also a TensorField. Resolve it first, including
        // the positional region overload before the generic slot argument.
        .def("CovDiv", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb)
             { return self->CovDivergence(tf, 0, vb); }, "Covariant divergence in the left block", py::arg("tf"), py::arg("vb"))
        .def("CovDiv", [parse_slot](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, py::object slot, VorB vb)
             {
                 int slot_id = parse_slot(slot, "CovDiv");
                 if (slot_id != 0 && slot_id != 1)
                     throw Exception("CovDiv: slot must be 0/1 or 'left'/'right'");
                 return self->CovDivergence(tf, slot_id, vb); }, "Covariant divergence of a DoubleForm in a selected slot", py::arg("tf"), py::arg("slot") = "left", py::arg("vb") = VOL)
        .def("CovDiv", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb)
             { return self->CovDivergence(tf, vb); }, "Covariant divergence of a TensorField", py::arg("tf"), py::arg("vb") = VOL)
        .def("Trace", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, size_t l, VorB vb)
             { return self->Trace(tf, l, vb); }, "Trace of DoubleForm: contract first l left/right slots (l=0 returns input).", py::arg("tf"), py::arg("l") = 1, py::arg("vb") = VOL)
        .def("TraceSigma", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, shared_ptr<DoubleFormCoefficientFunction> sigma, VorB vb)
             { return self->TraceSigma(tf, sigma, vb); }, "Trace of DoubleForm contracting first left/right slots with (1,1) sigma.", py::arg("tf"), py::arg("sigma"), py::arg("vb") = VOL)
        .def("SlotInnerProduct", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb, bool forms)
             { return self->SlotInnerProduct(tf, vb, forms); }, "Inner product of left/right slots for (p,p) DoubleForm", py::arg("tf"), py::arg("vb") = VOL, py::arg("forms") = true)
        .def("Trace", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb, size_t index1, size_t index2)
             { return self->Trace(tf, index1, index2, vb); }, "Trace of TensorField in two indices (l is only supported for DoubleForm).", py::arg("tf"), py::arg("vb") = VOL, py::arg("index1") = 0, py::arg("index2") = 1)
        .def("Contraction", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, shared_ptr<VectorFieldCoefficientFunction> vf, size_t slot)
             { return self->Contraction(tf, vf, slot); }, "Contraction of TensorField with a VectorField at given slot. Default slot is the first.", py::arg("tf"), py::arg("vf"), py::arg("slot") = 0)
        .def("Transpose", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, size_t index1, size_t index2)
             { return self->Transpose(tf, index1, index2); }, "Transpose of TensorField for given indices. Default indices are first and second.", py::arg("tf"), py::arg("index1") = 0, py::arg("index2") = 1)
        .def("S", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb)
             {
                 // Other bidegrees retain the rank-two tensor interpretation.
                 if (tf && (tf->LeftDegree() != 1 || tf->RightDegree() != 1))
                     throw py::next_overload();
                 return self->S_op(tf, vb);
             }, "S operator on (1,1) double forms preserving the double-form type.", py::arg("tf"), py::arg("vb") = VOL)
        .def("S", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb)
             { return self->S_op(tf, vb); }, "S operator subtracting the trace.", py::arg("tf"), py::arg("vb") = VOL)
        .def("s", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb)
             { return self->s_op(tf, vb); }, "s operator for double forms: (p,q) -> (p+1,q-1)", py::arg("tf"), py::arg("vb") = VOL)
        .def("J", [](shared_ptr<RiemannianManifold> self, shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb)
             {
                 // Other bidegrees retain the rank-two tensor interpretation.
                 if (tf && (tf->LeftDegree() != 1 || tf->RightDegree() != 1))
                     throw py::next_overload();
                 return self->J_op(tf, vb);
             }, "J operator on (1,1) double forms preserving the double-form type.", py::arg("tf"), py::arg("vb") = VOL)
        .def("J", [](shared_ptr<RiemannianManifold> self, shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb)
             { return self->J_op(tf, vb); }, "J operator subtracting half the trace.", py::arg("tf"), py::arg("vb") = VOL);
}
