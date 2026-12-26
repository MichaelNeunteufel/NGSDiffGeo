#ifndef NGSDIFFGEO_RIEMANNIAN_MANIFOLD_HPP
#define NGSDIFFGEO_RIEMANNIAN_MANIFOLD_HPP

#include <coefficient.hpp>
#include <fespace.hpp>
#include <mutex>
#include <symbolicintegrator.hpp>
#include <vector>

namespace ngfem
{

    class TensorFieldCoefficientFunction;
    class VectorFieldCoefficientFunction;
    class ScalarFieldCoefficientFunction;
    class KFormCoefficientFunction;
    class DoubleFormCoefficientFunction;

    /**
     * Metric-dependent tensor algebra and differential geometry in dimension 2 or 3.
     *
     * The metric may be an ordinary CoefficientFunction or a Regge trial/grid
     * function. Curvature data is initialized lazily. Public operations validate
     * tensor dimensions and retain semantic wrapper operands so later Diff and
     * Replace transformations remain valid for zero-valued inputs.
     */
    class RiemannianManifold
    {
        // Dimension of the manifold
        int dim;
        // Retained for future trial-dependent dispatch and policy checks.
        bool has_trial;
        bool is_regge;
        bool is_proxy;
        bool change_riemann_sign;
        const double normal_sign;
        shared_ptr<ngcomp::FESpace> regge_space;

        // metric tensor, its inverse, derivative, and volume forms
        shared_ptr<CoefficientFunction> g;
        shared_ptr<CoefficientFunction> g_inv;
        // Share the determinant node between all present and future consumers.
        shared_ptr<CoefficientFunction> det_g;
        shared_ptr<CoefficientFunction> g_F;
        shared_ptr<CoefficientFunction> g_F_inv;
        shared_ptr<CoefficientFunction> g_E;
        shared_ptr<CoefficientFunction> g_E_inv;
        mutable shared_ptr<CoefficientFunction> g_typed;
        mutable shared_ptr<CoefficientFunction> g_inv_typed;
        mutable shared_ptr<CoefficientFunction> g_F_typed;
        mutable shared_ptr<CoefficientFunction> g_F_inv_typed;
        mutable shared_ptr<CoefficientFunction> g_E_typed;
        mutable shared_ptr<CoefficientFunction> g_E_inv_typed;
        mutable std::once_flag curvature_once;
        mutable shared_ptr<CoefficientFunction> g_deriv;
        shared_ptr<CoefficientFunction> vol[4];

        // Christoffel symbols of first and second kind
        mutable shared_ptr<CoefficientFunction> chr1;
        mutable shared_ptr<CoefficientFunction> chr2;

        // curvature quantities
        mutable shared_ptr<DoubleFormCoefficientFunction> Riemann;
        mutable shared_ptr<TensorFieldCoefficientFunction> Curvature;
        mutable shared_ptr<DoubleFormCoefficientFunction> Ricci;
        mutable shared_ptr<DoubleFormCoefficientFunction> Einstein;
        mutable shared_ptr<TensorFieldCoefficientFunction> Scalar;

        mutable shared_ptr<DoubleFormCoefficientFunction> SFF;
        shared_ptr<ScalarFieldCoefficientFunction> AngleDefect;

        // Euclidean and g-normalized normal and tangent vectors
        shared_ptr<CoefficientFunction> nv;
        shared_ptr<CoefficientFunction> tv;
        shared_ptr<CoefficientFunction> cnv[2];
        shared_ptr<VectorFieldCoefficientFunction> g_nv;
        shared_ptr<VectorFieldCoefficientFunction> g_tv;
        shared_ptr<VectorFieldCoefficientFunction> g_nv_BBND[2];
        shared_ptr<VectorFieldCoefficientFunction> g_cnv[2];

        shared_ptr<CoefficientFunction> P_F_g;
        shared_ptr<CoefficientFunction> P_E_g;
        shared_ptr<CoefficientFunction> P_F_g_T;
        shared_ptr<CoefficientFunction> P_E_g_T;

        mutable shared_ptr<TensorFieldCoefficientFunction> levi_civita_cov;
        mutable shared_ptr<TensorFieldCoefficientFunction> levi_civita_contra;

        struct MetricPair
        {
            const shared_ptr<CoefficientFunction> &metric;
            const shared_ptr<CoefficientFunction> &inverse;
        };

        MetricPair SelectMetricPair(VorB vb, const char *error) const;
        shared_ptr<CoefficientFunction> ContractionMatrix(
            const MetricPair &metrics, VorB vb, bool first_covariant, bool second_covariant) const;
        void EnsureCurvature() const;

    public:
        /// Construct from a non-null square metric in dimension 2 or 3.
        /// normal_sign selects orientation. Change_riemann_sign selects the
        /// alternate supported curvature convention.
        RiemannianManifold(shared_ptr<CoefficientFunction> _g, double normal_sign = 1.0, bool change_riemann_sign = false);

        int GetDimension() const { return dim; }

        // ------- Metric tensor and related quantities --------
        shared_ptr<CoefficientFunction> GetMetric() const;
        shared_ptr<CoefficientFunction> GetMetricF() const;
        shared_ptr<CoefficientFunction> GetMetricFInverse() const;
        shared_ptr<CoefficientFunction> GetMetricE() const;
        shared_ptr<CoefficientFunction> GetMetricEInverse() const;

        shared_ptr<CoefficientFunction> GetMetricInverse() const;

        /// Return the stored volume density for VOL, BND, BBND, or BBBND.
        shared_ptr<CoefficientFunction> GetVolumeForm(VorB vb) const;
        int Dimension() const { return dim; }

        // ------- musical isomorphisms -------
        /// Raise one or more covariant axes using the metric selected by vb.
        shared_ptr<TensorFieldCoefficientFunction> Raise(shared_ptr<TensorFieldCoefficientFunction> c1, size_t index = 0, VorB vb = VOL) const;
        shared_ptr<TensorFieldCoefficientFunction> Raise(shared_ptr<TensorFieldCoefficientFunction> c1, const std::vector<size_t> &indices, VorB vb = VOL) const;

        /// Lower one or more contravariant axes using the metric selected by vb.
        shared_ptr<TensorFieldCoefficientFunction> Lower(shared_ptr<TensorFieldCoefficientFunction> c1, size_t index = 0, VorB vb = VOL) const;
        shared_ptr<TensorFieldCoefficientFunction> Lower(shared_ptr<TensorFieldCoefficientFunction> c1, const std::vector<size_t> &indices, VorB vb = VOL) const;

        shared_ptr<TensorFieldCoefficientFunction> GetLeviCivitaSymbol(bool covariant) const;

        shared_ptr<CoefficientFunction> GetMetricDerivative() const;

        shared_ptr<CoefficientFunction> GetChristoffelSymbol(bool second_kind) const;

        // Full 4th order Riemann curvature tensor
        shared_ptr<DoubleFormCoefficientFunction> GetRiemannCurvatureTensor() const;

        // Ricci tensor, symmetric dim x dim matrix
        shared_ptr<DoubleFormCoefficientFunction> GetRicciTensor() const;

        // Einstein tensor, 0 for dim < 3, otherwise symmetric dim x dim matrix
        shared_ptr<DoubleFormCoefficientFunction> GetEinsteinTensor() const;

        // Scalar curvature (twice contracted Riemann tensor; trace of Ricci tensor)
        shared_ptr<ScalarFieldCoefficientFunction> GetScalarCurvature() const;

        // Gauss curvature in 2D
        shared_ptr<ScalarFieldCoefficientFunction> GetGaussCurvature() const;

        // Normalized geometric curvature: K in 2D, contravariant Q in 3D.
        // 2D -> scalar Gauss curvature, 3D -> 3x3 symmetric curvature operator
        shared_ptr<TensorFieldCoefficientFunction> GetCurvatureOperator() const;

        // ------- second fundamental form --------
        shared_ptr<DoubleFormCoefficientFunction> GetSecondFundamentalForm() const;
        shared_ptr<ScalarFieldCoefficientFunction> GetGeodesicCurvature() const;
        shared_ptr<ScalarFieldCoefficientFunction> GetMeanCurvature() const;
        shared_ptr<ScalarFieldCoefficientFunction> GetAngleDefect() const;

        shared_ptr<TensorFieldCoefficientFunction> ProjectTensorToEuclideanTangent(shared_ptr<TensorFieldCoefficientFunction> tf) const;
        /// Project with mode 0=identity, 1=face tangent, 2=normal, or 3=edge tangent.
        shared_ptr<TensorFieldCoefficientFunction> ProjectTensor(shared_ptr<TensorFieldCoefficientFunction> tf, int mode) const;

        // ------- Normal and tangent vectors --------
        shared_ptr<VectorFieldCoefficientFunction> GetNV() const;
        shared_ptr<VectorFieldCoefficientFunction> GetEdgeTangent() const;
        shared_ptr<VectorFieldCoefficientFunction> GetEdgeNormal(int i) const;
        shared_ptr<VectorFieldCoefficientFunction> GetEdgeConormal(int i) const;

        // ------- Tensor operations --------
        shared_ptr<ScalarFieldCoefficientFunction> IP(shared_ptr<TensorFieldCoefficientFunction> c1, shared_ptr<TensorFieldCoefficientFunction> c2, VorB vb = VOL, bool forms = false) const;
        shared_ptr<ScalarFieldCoefficientFunction> IP(shared_ptr<DoubleFormCoefficientFunction> c1, shared_ptr<DoubleFormCoefficientFunction> c2, VorB vb = VOL, bool forms = false) const;

        shared_ptr<TensorFieldCoefficientFunction> Cross(shared_ptr<TensorFieldCoefficientFunction> c1, shared_ptr<TensorFieldCoefficientFunction> c2) const;

        // ------- Forms --------
        shared_ptr<KFormCoefficientFunction> MakeKForm(shared_ptr<CoefficientFunction> cf, int k) const;
        shared_ptr<KFormCoefficientFunction> Star(shared_ptr<KFormCoefficientFunction> a, VorB vb = VOL) const;
        shared_ptr<KFormCoefficientFunction> InvStar(shared_ptr<KFormCoefficientFunction> a, VorB vb = VOL) const;
        shared_ptr<DoubleFormCoefficientFunction> InvStar(shared_ptr<DoubleFormCoefficientFunction> a, VorB vb = VOL) const;
        shared_ptr<KFormCoefficientFunction> Coderivative(shared_ptr<KFormCoefficientFunction> a) const;
        shared_ptr<DoubleFormCoefficientFunction> CovExteriorDerivative1(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb = VOL, bool compile_inner = false) const;
        shared_ptr<DoubleFormCoefficientFunction> CovExteriorDerivative2(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb = VOL, bool compile_inner = false) const;
        shared_ptr<DoubleFormCoefficientFunction> CovCodifferential1(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb = VOL, bool compile_inner = false) const;
        shared_ptr<DoubleFormCoefficientFunction> CovCodifferential2(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb = VOL, bool compile_inner = false) const;

        // ------- Covariant differential operators --------
        /// Prepend a covariant derivative axis. Only VOL and BND are supported.
        /// compile_inner compiles the native value graph and therefore does not
        /// retain wrapper-target transformations across that compiled boundary.
        shared_ptr<TensorFieldCoefficientFunction> CovDerivative(shared_ptr<TensorFieldCoefficientFunction> c1, VorB vb = VOL, bool compile_inner = false) const;

        shared_ptr<TensorFieldCoefficientFunction> CovHessian(shared_ptr<TensorFieldCoefficientFunction> c1) const;

        shared_ptr<TensorFieldCoefficientFunction> CovDivergence(shared_ptr<TensorFieldCoefficientFunction> c1, VorB vb = VOL) const;
        shared_ptr<DoubleFormCoefficientFunction> CovDivergence(shared_ptr<DoubleFormCoefficientFunction> c1, int slot = 0, VorB vb = VOL) const;

        shared_ptr<TensorFieldCoefficientFunction> CovCurl(shared_ptr<TensorFieldCoefficientFunction> c1) const;

        shared_ptr<TensorFieldCoefficientFunction> CovInc(shared_ptr<TensorFieldCoefficientFunction> c1, bool matrix = false) const;

        shared_ptr<TensorFieldCoefficientFunction> CovEin(shared_ptr<TensorFieldCoefficientFunction> c1) const;

        shared_ptr<TensorFieldCoefficientFunction> CovLaplace(shared_ptr<TensorFieldCoefficientFunction> c1) const;
        shared_ptr<TensorFieldCoefficientFunction> CovDef(shared_ptr<TensorFieldCoefficientFunction> c1) const;

        shared_ptr<TensorFieldCoefficientFunction> CovRot(shared_ptr<TensorFieldCoefficientFunction> c1) const;

        shared_ptr<TensorFieldCoefficientFunction> LichnerowiczLaplacian(shared_ptr<TensorFieldCoefficientFunction> c1) const;

        // ------- Algebraic operations --------
        /// Contract two tensor axes, inserting a metric for equal variance.
        shared_ptr<TensorFieldCoefficientFunction> Trace(shared_ptr<TensorFieldCoefficientFunction> c1, size_t index1 = 0, size_t index2 = 1, VorB vb = VOL) const;
        shared_ptr<CoefficientFunction> Trace(shared_ptr<DoubleFormCoefficientFunction> c1, size_t l = 1, VorB vb = VOL) const;
        shared_ptr<CoefficientFunction> TraceSigma(shared_ptr<DoubleFormCoefficientFunction> c1, shared_ptr<DoubleFormCoefficientFunction> sigma, VorB vb = VOL) const;
        shared_ptr<ScalarFieldCoefficientFunction> SlotInnerProduct(shared_ptr<DoubleFormCoefficientFunction> c1, VorB vb = VOL, bool forms = true) const;

        shared_ptr<TensorFieldCoefficientFunction> Contraction(shared_ptr<TensorFieldCoefficientFunction> tf, shared_ptr<VectorFieldCoefficientFunction> vf, size_t slot = 0) const;

        shared_ptr<TensorFieldCoefficientFunction> Transpose(shared_ptr<TensorFieldCoefficientFunction> tf, size_t index1 = 0, size_t index2 = 1) const;

        shared_ptr<TensorFieldCoefficientFunction> S_op(shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb = VOL) const;
        shared_ptr<DoubleFormCoefficientFunction> S_op(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb = VOL) const;
        shared_ptr<DoubleFormCoefficientFunction> s_op(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb = VOL) const;
        /// Apply slot modes 0=identity, 1=face tangent, 2=normal contraction,
        /// 3=edge tangent, or 4=conormal contraction.
        shared_ptr<DoubleFormCoefficientFunction> ProjectDoubleForm(shared_ptr<DoubleFormCoefficientFunction> tf, int left_mode, int right_mode,
                                                                    shared_ptr<VectorFieldCoefficientFunction> normal = nullptr,
                                                                    shared_ptr<VectorFieldCoefficientFunction> conormal = nullptr,
                                                                    bool project_remaining = true) const;
        shared_ptr<DoubleFormCoefficientFunction> ContractSlot(shared_ptr<DoubleFormCoefficientFunction> tf, shared_ptr<VectorFieldCoefficientFunction> vf, int slot) const;
        shared_ptr<TensorFieldCoefficientFunction> J_op(shared_ptr<TensorFieldCoefficientFunction> tf, VorB vb = VOL) const;
        shared_ptr<DoubleFormCoefficientFunction> J_op(shared_ptr<DoubleFormCoefficientFunction> tf, VorB vb = VOL) const;
    };
}

#include <python_ngstd.hpp>
void ExportRiemannianManifold(py::module_ m);

#endif // NGSDIFFGEO_RIEMANNIAN_MANIFOLD_HPP
