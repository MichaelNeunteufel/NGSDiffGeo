## Test Layout

- `conftest.py` contains shared mesh and manifold fixtures.
- `_helpers.py` contains shared numeric assertions and reference differential operators.
- `_doubleform_reference.py` contains independent component formulas for double-form tests.
- `_kforms_support.py` contains common imports and quadrature-tuned helpers for k-form tests.

## Naming

- Use snake_case for helper and test names.
- Use `2d` and `3d` for dimension-specific names.

## Structure

- Keep API and wrapper-behavior tests separate from geometry/operator identity tests.
- Prefer focused files over broad mixed-responsibility files.
- Use fixtures for common meshes, metrics, and Euclidean manifolds.

## Numeric Checks

- Prefer `l2_error`, `l2_norm`, `assert_l2_close`, and `assert_l2_zero` from `_helpers.py`.
- Only inline `Integrate(...)` expressions when the integral itself is the behavior under test.
- The `_bnd` and `_bbnd` helpers integrate with
  `dx(element_boundary=True)` and `dx(element_vb=BBND)`, respectively.
  Use `ds` for true boundary facets and `definedon=mesh.BBoundaries(...)`
  for marked geometric edges in 3D or vertices in 2D. An operator's
  `vb` selects its stratum. The integration rule supplies the evaluation context.

## Running Tests

The full Python suite runs with `python -m pytest -q tests`. The faster local
run excludes native C++ compilation, benchmark commands, and costly
integration or assembly cases.

```sh
python -m pytest -q tests -m 'not native_jit and not benchmark_smoke and not slow_integration'
```

Apply `native_jit` to native compilation and checks that use its result.
For mixed families, keep direct, graph, Pickle, Diff, and Replace checks
in the faster selection where they can run independently. Use
`-m 'native_jit or benchmark_smoke or slow_integration'` to run the cases
omitted above.

## Coverage

Use Clang and its matching LLVM tools to collect coverage for the NGSDiffGeo
extension separately under Python and CTest. Install `pytest-cov` in the same
Python environment as NGSolve. Run from the repository root with the
NGSolve runtime environment used for the regular test suite. The coverage
commands use one NGSolve thread so concurrent counter updates do not skew
the reports.

```sh
coverage_dir=$(mktemp -d)
cmake -S . -B "$coverage_dir/build" -DCMAKE_CXX_COMPILER=clang++ \
  -DNGSDIFFGEO_COVERAGE=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$coverage_dir/build" --target ngsdiffgeo cpp_tests
mkdir -p "$coverage_dir/site/ngsdiffgeo" "$coverage_dir/pytest" "$coverage_dir/ctest"
cp "$coverage_dir/build/ngsdiffgeo.so" src/__init__.py src/manifolds.py src/wrappers.py \
  "$coverage_dir/site/ngsdiffgeo/"
printf '[html]\nshow_contexts = true\n' > "$coverage_dir/coveragerc"

NGS_NUM_THREADS=1 \
  LLVM_PROFILE_FILE="$coverage_dir/pytest/%m-%p.profraw" \
  COVERAGE_FILE="$coverage_dir/.coverage" \
  PYTHONPATH="$coverage_dir/site${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q tests --cov=ngsdiffgeo --cov-branch --cov-context=test \
    --cov-config="$coverage_dir/coveragerc" --cov-report="html:$coverage_dir/python-html"
NGS_NUM_THREADS=1 \
  LLVM_PROFILE_FILE="$coverage_dir/ctest/%m-%p.profraw" \
  ctest --test-dir "$coverage_dir/build" --output-on-failure

for suite in pytest ctest; do
  llvm-profdata merge -sparse "$coverage_dir/$suite/"*.profraw \
    -o "$coverage_dir/$suite.profdata"
  llvm-cov report "$coverage_dir/build/ngsdiffgeo.so" \
    -instr-profile="$coverage_dir/$suite.profdata" --sources "$PWD/src"
done
```

On macOS, use `xcrun llvm-profdata` and `xcrun llvm-cov` when the tools are
outside the shell search path. Use `llvm-cov show` with
`-show-line-counts-or-regions -show-branches=count` to inspect the counts in
binding functions. Importing the module alone executes the registration
regions. The native figures describe code in the extension, including C++
reached by Python. The Python HTML report shows the test contexts for each line.
