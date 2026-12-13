# NGSDiffGeo
This is an add-on package to NGSolve for differential geometry support. We focus on Riemannian manifolds. Examples and tutorials can be found in the [documentation](https://michaelneunteufel.github.io/NGSDiffGeo/).

The Python package pins NGSolve 6.2.2608.post471.dev0 and Netgen 6.2.2608.post129.dev0
for binary compatibility. The standalone CMake build also supports the
[pinned NGSolve source revision](https://github.com/NGSolve/ngsolve/commit/94201db545c9d7c4740bd54044c84df2dc3d8992)
(6.2.2608.post412.dev0) with its Netgen submodule. See the [installation instructions](docs/install.rst)
for build options. For NGSolve 6.2.2607 or stable 6.2.2608, use NGSDiffGeo v0.3.1.

We gratefully acknowledge support by the Austrian Science Foundation [FWF][1] within project grant [J4824 Numerical analysis of curvatures from Regge finite elements][2].


[1]: https://www.fwf.ac.at "FWF"
[2]: https://www.fwf.ac.at/en/research-radar/10.55776/J4824 "J4824"
