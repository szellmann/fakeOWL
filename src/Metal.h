// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Metal backend: device code runs on the GPU. Modules are metallibs
// that fake_owl_compile_and_embed builds (device code compiled with
// FAKE_OWL_DEVICE_IR, converted with fake_owl_air and linked with
// MetalRuntime.metal); ray gen launches are Metal dispatches.

#include <cstdint>
#include <string>

namespace fake
{
    class Module;
    class Params;
    class RayGen;

    namespace metal
    {
        // Returns nullptr if the metallib can't be loaded
        void* loadModule(const char* path);
        void releaseModule(void* handle);

        // Id of a program, as fake_owl_air assigns them (FNV-1a of the
        // qualified name, e.g. __miss__miss)
        inline uint32_t programId(const std::string& name)
        {
            uint32_t h = 2166136261u;
            for (char c : name)
                h = (h ^ uint8_t(c)) * 16777619u;
            return h;
        }

        void launch(Module* module, RayGen* rayGen, int w, int h, Params* params);

        // Runs a kernel (symbol: of its entry point, see fake::KernelEntry)
        // of the metallib at path; args: as laid out by fake::KernelArgs
        void launchKernel(const char* path, const char* symbol, const unsigned* grid, const unsigned* block,
                          const void* args, unsigned size);
    } // metal
} // fake
