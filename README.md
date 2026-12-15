fake[OWL](https://github.com/NVIDIA/OWL)
===========

A CPU implementation of OWL. Very experimental :-)

CPU intersections are computed using the [Visionaray](https://github.com/szellmann/visionaray) submodule, but honestly, intersections make up for less than 1% of this library. We could probably use Embree here w/o much effort, but I'm using Visionaray b/c it comes with a nice texture abstraction layer, and I'm also more familiar with Visionaray than with Embree, so I never bothered to replace it so far.

Porting existing OWL code
-------------------------

I'm currently only supporting a subset of OWL and adding features only as needed for my own projects. Also note that OWL CPU programs are pretty slow due to certain conceptual limitations (mostly function call overhead and costly access to TLS). So it's mostly useful for debugging and similar.

At least the following changes are required to port an existing code base:

Buffers are host memory: `owlDeviceBufferCreate()`, `owlHostPinnedBufferCreate()`, `owlManagedMemoryBufferCreate()` and `owlBufferCreateEXT()` from [owl_ext.h](/include/owl/owl_ext.h) all use malloc/free, and so do the stand-ins for `cudaMalloc()` et al.

The device code _should_ mostly just work. See the comments on CUDA below, and it _might_ be necessary to shuffle some headers around in case that declarations are slightly different than in _real_ OptiX.
In your "device code":

CMake is a bit different of course. You have to link with libfakeOwl.{a|dylib} and you want to check out the macro `fake_owl_compile_and_embed` in [cmake/configure_fake_owl.cmake](/cmake/configure_fake_owl.cmake). With my cmake version (3.19.1) that macro would fail if being passed `.cu` files, therefore I'm renaming the files where the optix device programs would usually go to `.cpp` (alternative, one could use symlinks, or compile with option `-xc++`).

Projects that are set up for NVIDIA's OWL (using OWL's `embed_ptx()` and the `owl::owl` or `owl::owl_static` targets) can often be built unchanged with the shim [cmake/nvidia_owl_compat.cmake](/cmake/nvidia_owl_compat.cmake), which gets installed next to fakeOwl's package config (CMake 3.24 or newer):

```
cmake -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<fakeOwl install>/lib/cmake/owl/nvidia_owl_compat.cmake ...
```

It provides the OWL targets (so that projects skip adding their OWL submodule), an `embed_ptx()` with OWL's signature, and removes CUDA from the `project()` languages so that `.cu` files are compiled as C++. Kernel launches in host code (`kernel<<<grid, block>>>(args)`) are rewritten into C++ and run on the CPU, on the backend's threads like ray generation programs; as kernel threads run independently of each other, kernels that use `__syncthreads()`, `__shared__` memory or warp functions are not supported.

That's mostly it. _Some_ platform-specific CUDA stuff works, but most of it (obviously) doesn't. Have a look at the [fake/cuda.h](/include/owl/fakeOwl/fake/cuda.h) and [fakeOwl/optix.h](/include/owl/fakeOwl/fake/optix.h) files. The OptiX functions should _eventually_ be ported in their entirety but the CUDA stuff is only there for convenience. BTW, there is a `clock64()` implementation in `fake/cuda.h` that you should use instead of `clock()` on x86, as the latter will perform syscalls and is awfully slow (some of the owl samples use `clock()`).

OWL compatibility
-----------------

fakeOwl tracks stable OWL releases; the basis for new fakeOwl versions form the public header files under [include/owl/](https://github.com/NVIDIA/OWL/tree/main/include/owl). The current fakeOwl version is based on the commit `a701aecccfb6a6081f3b114bcabb1640b6d39ab0` (OWL main as of Thu Nov 12 08:50:50 2026 -0700). See [fake/version.h](/include/owl/fakeOwl/fake/version.h) for details.

License
-------

Apache 2 if not noted otherwise. I'm including lot's of code that was directly copied from OWL, whose license is also Apache 2.

