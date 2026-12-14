Installation
------------

Published releases are available on `PyPI <https://pypi.org/project/ngsdiffgeo/>`_.
Build this development checkout from source with CMake. Package publication
is paused pending qualification with corrected official upstream wheels.

The binary build and runtime requirements in ``pyproject.toml`` still declare
NGSolve 6.2.2608.post471.dev0 and Netgen 6.2.2608.post129.dev0. That pair has a
known blocked-gradient initialization defect. The CMake source build uses the
merged fix and its matching pybind11-based Netgen revision listed below.
For NGSolve 6.2.2607 or the stable 6.2.2608 release, use NGSDiffGeo v0.3.1.

For NGSolve installation options and supported platforms, see
`the official NGSolve installation guide <https://ngsolve.org/installation.html>`_.


Release wheel targets
~~~~~~~~~~~~~~~~~~~~~

Package metadata requires Python 3.10 or later. This release's configured
binary targets are listed below. Native qualification runs on each listed
architecture in CI before release.

.. list-table::
   :header-rows: 1

   * - CPython
     - Platform
     - Wheel target
   * - 3.11, 3.12, 3.13
     - Linux x86-64
     - ``manylinux_2_28_x86_64``, with separately installed NGSolve and Netgen
   * - 3.11, 3.12, 3.13
     - macOS Intel and Apple silicon
     - ``macosx_10_15_universal2``, with macOS 10.15 for Intel and 11.0 for Apple silicon

Release CI audits the Linux wheels and executes them in a glibc 2.28
build image. The macOS versions in the table are the deployment targets of
the NGSDiffGeo extension. Python and its dependencies can impose higher OS
requirements. Python versions and platforms outside the table require a
source build and a compatible upstream installation. The Windows commands
below are source-build examples.


Install a published release from PyPI
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install NGSDiffGeo into a dedicated virtual environment:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate  # Linux/macOS
   # .\.venv\Scripts\Activate.ps1 # Windows (PowerShell)

   python -m pip install --upgrade pip
   python -m pip install ngsdiffgeo

Build the development checkout from source
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Source CI uses `NGSolve commit 16f8670dc
<https://github.com/NGSolve/ngsolve/commit/16f8670dcb8d939f86f58c1a4916d8e5248c2abc>`_
with its `Netgen submodule at 2f90bfc9
<https://github.com/NGSolve/netgen/commit/2f90bfc917815100eb8974a57cabe2a904a7582e>`_.
Check out that NGSolve revision, initialize its submodules recursively and
follow the NGSolve installation guide to build it with Python enabled.
Then build NGSDiffGeo with CMake in the same environment.

The build uses the NGSolve installation visible to its Python interpreter.
Build and run NGSDiffGeo in the same environment. Reconfigure and rebuild
NGSDiffGeo after changing the NGSolve version or installation.

Prerequisites
^^^^^^^^^^^^^

1. A compatible NGSolve installation that can be imported by the Python
   interpreter used for the build.
2. A C++ toolchain and CMake (Linux/macOS: GCC/Clang; Windows: Visual Studio).
3. Python build tools for the chosen installation method. The pip build
   requirements are listed in ``[build-system].requires`` in ``pyproject.toml``;
   the CMake installation also uses ``pybind11_stubgen`` to generate type stubs.

Clone the repository:

.. code-block:: bash

   git clone https://github.com/MichaelNeunteufel/NGSDiffGeo.git
   cd NGSDiffGeo


Build with CMake
^^^^^^^^^^^^^^^^

.. code-block:: bash

   mkdir -p build
   cd build
   cmake ..
   make install # Linux/macOS
   # cmake --build . --config Release --target install # Windows

To select a specific Python installation, configure CMake with
``cmake .. -DPython3_EXECUTABLE=/path/to/python``. That interpreter must be
able to import NGSolve.


Binary packaging with pip
^^^^^^^^^^^^^^^^^^^^^^^^^

Use CMake for the current development checkout. The pip commands below
document the binary packaging path for use after corrected official wheels
have been qualified and the pins in ``pyproject.toml`` have been updated.

.. code-block:: bash

   python -m pip install --upgrade pip
   python -m pip install .

For an editable development install, first install the exact upstream pair and
the other build requirements listed in ``[build-system].requires`` into the
active environment.

.. code-block:: bash

   python -m pip install --no-build-isolation -e .

Development snapshots (TestPyPI)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Automatic TestPyPI publication is paused during source-only development.
Previously published snapshots remain available.

To install from TestPyPI (while still resolving dependencies from PyPI):

.. code-block:: bash

   python -m pip install -i https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple \
     ngsdiffgeo
