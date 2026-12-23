// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The WebGPU backend (Emscripten builds): device code runs on the GPU.
// Modules are WGSL that fake_owl_compile_and_embed builds (device code
// compiled to wasm32 with FAKE_OWL_DEVICE_IR, converted with
// fake_owl_wgsl); ray gen launches are WebGPU compute dispatches.

#include <cstdint>
#include <string>

namespace fake
{
    class Module;
    class Params;
    class RayGen;

    namespace webgpu
    {
        // wgsl: the module's text (the embedded "ptx" of the device code);
        // returns nullptr if WebGPU or the module isn't usable
        void* loadModule(const char* wgsl);
        void releaseModule(void* handle);

        // Id of a program, as fake_owl_wgsl assigns them (FNV-1a of the
        // qualified name, e.g. __miss__miss)
        inline uint32_t programId(const std::string& name)
        {
            uint32_t h = 2166136261u;
            for (char c : name)
                h = (h ^ uint8_t(c)) * 16777619u;
            return h;
        }

        // Runs a kernel (KernelModules.cpp) of a kernel module: its WGSL, and
        // the kernel's entry point in it, as fake_owl_wgsl names them
        void launchKernel(const char* wgsl, const char* symbol, const unsigned* grid, const unsigned* block,
                          const void* args, unsigned size);

        void launch(Module* module, RayGen* rayGen, int w, int h, Params* params);
    } // webgpu
} // fake
