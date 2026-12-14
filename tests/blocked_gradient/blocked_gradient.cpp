#include <catch2/catch_test_macros.hpp>
#include <comp.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

using namespace ngcomp;
using namespace ngfem;

namespace
{
  constexpr int components = 4;
  constexpr double finite_sentinel = 17.625;

  shared_ptr<FESpace> MakeH1(const shared_ptr<MeshAccess> & mesh, int dimension)
  {
    Flags flags;
    flags.SetFlag("order", 2);
    flags.SetFlag("dim", dimension);
    auto space = CreateFESpace("h1ho", mesh, flags);
    space->Update();
    space->FinalizeUpdate();
    return space;
  }

  Matrix<> AssembleElement(const FESpace & space, shared_ptr<CoefficientFunction> integrand,
                           double scratch_value)
  {
    LocalHeap geometry_heap(1 << 20, "gradient test geometry");
    LocalHeap integration_heap(1 << 20, "gradient test scalar assembly");
    const ElementId element(VOL, 0);
    const auto & fe = space.GetFE(element, geometry_heap);
    const auto & trafo = space.GetMeshAccess()->GetTrafo(element, geometry_heap);
    SymbolicBilinearFormIntegrator integrator(integrand, VOL, VOL);
    integrator.SetSimdEvaluate(false);
    integrator.SetBonusIntegrationOrder(3);

    // Rewind the heap so the scalar assembly temporaries reuse the seeded memory.
    {
      HeapReset reset(integration_heap);
      constexpr size_t entries = 1 << 16;
      auto * scratch = integration_heap.Alloc<double>(entries);
      std::fill_n(scratch, entries, scratch_value);
    }

    const int width = fe.GetNDof() * space.GetDimension();
    Matrix<> element_matrix(width, width);
    integrator.CalcElementMatrix(fe, trafo, element_matrix, integration_heap);
    return element_matrix;
  }
}

TEST_CASE("Transposed blocked gradient initializes every matrix entry", "[blocked_gradient]")
{
  auto mesh = make_shared<MeshAccess>("square.vol");
  auto space = MakeH1(mesh, components);
  auto trial = space->GetTrialFunction();
  auto gradient = dynamic_pointer_cast<ProxyFunction>(trial->Operator("Grad"));
  REQUIRE(gradient);
  auto blocked = dynamic_pointer_cast<BlockDifferentialOperatorTrans>(gradient->Evaluator());
  REQUIRE(blocked);

  LocalHeap heap(1 << 20, "gradient test mapping");
  const ElementId element(VOL, 0);
  const auto & fe = space->GetFE(element, heap);
  const auto & trafo = mesh->GetTrafo(element, heap);
  const IntegrationPoint ip(0.2, 0.3);
  const auto & mip = trafo(ip, heap);
  const int ndof = fe.GetNDof();
  auto scalar = blocked->BaseDiffOp();
  const int derivatives = scalar->Dim();
  REQUIRE(derivatives == 2);
  REQUIRE(blocked->UsedDofs(fe).Size() == components * ndof);
  Matrix<double, ColMajor> scalar_matrix(derivatives, ndof);
  scalar_matrix = std::numeric_limits<double>::quiet_NaN();
  scalar->CalcMatrix(fe, mip, scalar_matrix, heap);

  int nonzero_scalar_entries = 0;
  for (int i = 0; i < derivatives; ++i)
    for (int j = 0; j < ndof; ++j)
      {
        REQUIRE(std::isfinite(scalar_matrix(i, j)));
        nonzero_scalar_entries += scalar_matrix(i, j) != 0.0;
      }
  REQUIRE(nonzero_scalar_entries > 0);

  constexpr int selected_component = 2;
  BlockDifferentialOperatorTrans selected(scalar, components, selected_component);
  for (const double sentinel : {std::numeric_limits<double>::quiet_NaN(), finite_sentinel})
    for (const auto * evaluator : {blocked.get(), &selected})
      {
        const bool all_components = evaluator == blocked.get();
        CAPTURE(sentinel, all_components);
        Matrix<double, ColMajor> matrix(derivatives * components, ndof * components);
        matrix = sentinel;
        evaluator->CalcMatrix(fe, mip, matrix, heap);

        int wrong_diagonal_entries = 0;
        int nonzero_inactive_entries = 0;
        for (int c = 0; c < components; ++c)
          for (int i = 0; i < derivatives; ++i)
            for (int j = 0; j < ndof; ++j)
              for (int k = 0; k < components; ++k)
                {
                  const double actual = matrix(c * derivatives + i, j * components + k);
                  if (c == k && (all_components || c == selected_component))
                    wrong_diagonal_entries += actual != scalar_matrix(i, j);
                  else
                    nonzero_inactive_entries += actual != 0.0;
                }
        CHECK(wrong_diagonal_entries == 0);
        CHECK(nonzero_inactive_entries == 0);
      }
}

TEST_CASE("Scalar assembly of a native transposed blocked gradient", "[blocked_gradient]")
{
  auto mesh = make_shared<MeshAccess>("square.vol");
  auto scalar_space = MakeH1(mesh, 1);
  auto blocked_space = MakeH1(mesh, components);
  auto scalar_gradient = scalar_space->GetTrialFunction()->Operator("Grad");
  auto blocked_gradient = blocked_space->GetTrialFunction()->Operator("Grad");
  auto scalar_test = *scalar_space->GetTestFunction();
  auto blocked_test = *blocked_space->GetTestFunction();

  for (int direction = 0; direction < 2; ++direction)
    {
      auto reference = AssembleElement(*scalar_space,
          MakeComponentCoefficientFunction(scalar_gradient, direction) * scalar_test, 0.0);
      REQUIRE(L2Norm(reference.AsVector()) > 0.0);
      for (int component = 0; component < components; ++component)
        {
          auto native = MakeComponentCoefficientFunction(blocked_gradient, 2 * component + direction);
          auto test = MakeComponentCoefficientFunction(blocked_test, component);
          for (const double sentinel : {std::numeric_limits<double>::quiet_NaN(), finite_sentinel})
            {
              CAPTURE(direction, component, sentinel);
              auto actual = AssembleElement(*blocked_space, native * test, sentinel);
              int incorrect_active_entries = 0;
              int nonzero_inactive_entries = 0;
              for (int i = 0; i < actual.Height(); ++i)
                for (int j = 0; j < actual.Width(); ++j)
                  if (i % components == component && j % components == component)
                    {
                      const double expected = reference(i / components, j / components);
                      const double entry = actual(i, j);
                      incorrect_active_entries +=
                        !(std::abs(entry - expected) <= 1e-13 * (1.0 + std::abs(expected)));
                    }
                  else
                    nonzero_inactive_entries += actual(i, j) != 0.0;
              CHECK(incorrect_active_entries == 0);
              CHECK(nonzero_inactive_entries == 0);
            }
        }
    }
}
