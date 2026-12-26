#ifndef NGSDIFFGEO_COEFFICIENT_GRAD_HPP
#define NGSDIFFGEO_COEFFICIENT_GRAD_HPP

#include <coefficient.hpp>
#include <python_ngstd.hpp>

#include <memory>

/**
 * @file coefficient_grad.hpp
 * @brief Spatial derivatives for coefficient functions and proxies.
 */

namespace ngfem
{
    /**
     * Differentiate a coefficient function with respect to physical coordinates.
     *
     * The result dimensions are ``(dim, *cf->Dimensions())``: the derivative
     * direction is always the first component axis. Proxy expressions use
     * NGSolve's symbolic operator path. Verified real coordinate graphs
     * use exact partials. Other coefficients use a numerical stencil.
     */
    std::shared_ptr<CoefficientFunction> GradCF(
        const std::shared_ptr<CoefficientFunction> &cf,
        int dim,
        bool surface = false);

    /**
     * Return the physical Hessian with two derivative axes prepended.
     *
     * Pure coefficient graphs may be tensor valued. Direct VectorH1 and
     * H1(dim=...) proxies are supported. Composite proxy expressions require
     * a native NGSolve Hessian operator for the complete expression.
     */
    std::shared_ptr<CoefficientFunction> HesseCF(
        const std::shared_ptr<CoefficientFunction> &cf,
        size_t dim,
        bool boundary = false);

    namespace coefficient_grad_internal
    {
        // Euclidean tangential gradient of a scalar restricted to a parent
        // tetrahedron edge, with all stencil points on that same edge.
        std::shared_ptr<CoefficientFunction> TetrahedronEdgeGradient(
            std::shared_ptr<CoefficientFunction> scalar);

        // Return a guarded exact coordinate derivative of order 1 or 2,
        // or nullptr when the coefficient graph cannot be differentiated exactly.
        std::shared_ptr<CoefficientFunction> TryExactCoordinateDerivative(
            const std::shared_ptr<CoefficientFunction> &cf, int dim, int order);
    }
}

void ExportGradCF(py::module_ m);

#endif // NGSDIFFGEO_COEFFICIENT_GRAD_HPP
