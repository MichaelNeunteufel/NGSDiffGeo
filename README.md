# NGSDiffGeo
This is an add-on package to NGSolve for differential geometry support. We focus on Riemannian manifolds. Examples and tutorials can be found in the [documentation](https://michaelneunteufel.github.io/NGSDiffGeo/).

Build this development checkout with CMake against the
[pinned NGSolve source revision](https://github.com/NGSolve/ngsolve/commit/489e8f16b8f1feeaa16f5b1aa1fa7800a79ed089)
and its [pinned Netgen submodule](https://github.com/NGSolve/netgen/commit/7ce8fc16e1ed0a7fae6f750fab12b71f7caee283).
This nanobind SDK includes the blocked-gradient initialization fix. Package
publication is paused pending qualification with an installable official SDK
pair. See the [installation instructions](docs/install.rst). For NGSolve
6.2.2607 or stable 6.2.2608, use NGSDiffGeo v0.3.1.

We gratefully acknowledge support by the Austrian Science Foundation [FWF][1] within project grant [J4824 Numerical analysis of curvatures from Regge finite elements][2].


[1]: https://www.fwf.ac.at "FWF"
[2]: https://www.fwf.ac.at/en/research-radar/10.55776/J4824 "J4824"
