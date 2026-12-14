#include <comp.hpp>
#include <core/python_ngcore.hpp>

#include <algorithm>

namespace py = pybind11;

PYBIND11_MODULE(blocked_gradient_probe, module)
{
  module.def("element_matrix",
    [](const std::shared_ptr<ngcomp::FESpace> & space,
       const std::shared_ptr<ngfem::BilinearFormIntegrator> & integrator,
       double scratch_value)
    {
      using namespace ngfem;
      ngcore::LocalHeap geometry_heap(1 << 20, "mixed gradient geometry");
      ngcore::LocalHeap integration_heap(1 << 20, "mixed gradient assembly");
      const ngcomp::ElementId element(VOL, 0);
      const auto & fe = space->GetFE(element, geometry_heap);
      const auto & trafo = space->GetMeshAccess()->GetTrafo(element, geometry_heap);
      const int width = fe.GetNDof() * space->GetDimension();
      {
        ngcore::HeapReset reset(integration_heap);
        constexpr size_t entries = 1 << 16;
        auto * scratch = integration_heap.Alloc<double>(entries);
        std::fill_n(scratch, entries, scratch_value);
      }
      ngbla::Matrix<> matrix(width, width);
      matrix = 0.0;
      integrator->CalcElementMatrix(fe, trafo, matrix, integration_heap);
      py::list result;
      for (int i = 0; i < width; ++i)
        {
          py::list row;
          for (int j = 0; j < width; ++j)
            row.append(matrix(i, j));
          result.append(row);
        }
      return result;
    });
}
