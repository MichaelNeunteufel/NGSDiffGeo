# NGSDiffGeo
This is an add-on package to NGSolve for differential geometry support. We focus on Riemannian manifolds. Examples and tutorials can be found in the [documentation](https://michaelneunteufel.github.io/NGSDiffGeo/).

Build this development checkout with CMake against the
[pinned NGSolve source revision](https://github.com/NGSolve/ngsolve/commit/16f8670dcb8d939f86f58c1a4916d8e5248c2abc)
and its [pinned Netgen submodule](https://github.com/NGSolve/netgen/commit/2f90bfc917815100eb8974a57cabe2a904a7582e).
This pair includes the blocked-gradient initialization fix. Package publication is
paused while corrected official wheels are unavailable. The binary requirements
in `pyproject.toml` still declare NGSolve 6.2.2608.post471.dev0 and Netgen
6.2.2608.post129.dev0, the pair used for the previous wheel builds. See the
[installation instructions](docs/install.rst). For NGSolve 6.2.2607 or stable
6.2.2608, use NGSDiffGeo v0.3.1.

We gratefully acknowledge support by the Austrian Science Foundation [FWF][1] within project grant [J4824 Numerical analysis of curvatures from Regge finite elements][2].


[1]: https://www.fwf.ac.at "FWF"
[2]: https://www.fwf.ac.at/en/research-radar/10.55776/J4824 "J4824"
