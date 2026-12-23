// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>

namespace air
{
    // Metal's address spaces, as AIR numbers them
    enum Space : unsigned
    {
        SpaceThread = 0,
        SpaceDevice = 1,
        SpaceConstant = 2,
        SpaceThreadgroup = 3,
        SpaceUnknown = ~0u,
    };

    const char* spaceName(unsigned space);

    // A function to keep (not inline) and convert, with the address spaces
    // of its pointer parameters (SpaceDevice where not given)
    struct Entry
    {
        std::string name;
        std::vector<unsigned> paramSpaces;
    };

    struct Options
    {
        std::vector<Entry> entries;
        // OptiX programs: every entry gets a first parameter, a thread
        // pointer to the runtime's per-thread state, which every call to a
        // runtime function (named <runtimePrefix>...) gets as first argument
        bool passState = false;
        std::string runtimePrefix = "fakeOwl";
        // Integers converted to pointers (pointers to per-ray data in
        // payload registers) are device pointers: ray generation programs
        // may pass pointers to rays in buffers. Stack variables whose
        // pointers are converted to integers are moved to device memory
        // (see moveEscapingAllocas() in Prepare.cpp). All modules of a
        // launch must agree. Unset: they point to ray generation's stack,
        // which is faster
        bool devicePayload = false;
        // OptiX programs: each also gets a visible function, named
        // fakeOwlVisible_<moduleTag>_<frame size>_<program> (frame: see
        // moveEscapingAllocas() in Prepare.cpp), that launches whose
        // programs come from several modules call through a visible
        // function table (the tag keeps the names of different modules
        // apart: Metal links functions of one name only once)
        std::string moduleTag;
    };

    // Function attribute of the functions that are not inlined into the
    // entries (Prepare.cpp: keptFunctions()); they get the state as first
    // parameter as well, and a version per combination of address spaces
    // of their pointer parameters (AddressSpaces.cpp)
    inline constexpr const char* KeptAttribute = "fake-owl-kept";

    // Id of an OptiX program (FNV-1a of its name, e.g. __miss__miss); the
    // runtime calls programs by id through fakeOwlCall<Kind>(state, id)
    // (Kind: RayGen, ClosestHit, AnyHit, Intersection, Miss), and bounds
    // programs through fakeOwlCallBounds(state, id, geomData, bounds,
    // primID), which --optix defines. fakeOwl's Metal backend
    // computes the same ids.
    inline uint32_t programId(llvm::StringRef name)
    {
        uint32_t h = 2166136261u;
        for (char c : name)
            h = (h ^ uint8_t(c)) * 16777619u;
        return h;
    }

    // The OptiX programs defined in the module (__raygen__..., etc.)
    std::vector<Entry> optixPrograms(llvm::Module& module);

    // CUDA kernels: their entry points (fake::KernelEntry, see fake/cuda.h),
    // (const void* args), called by id through fakeOwlCallKernel(state, id,
    // args); by name
    inline constexpr const char* KernelEntryName = "18fakeOwlKernelEntry";
    bool isKernel(llvm::StringRef name);
    std::vector<std::string> kernels(const llvm::Module& module);

    // Errors are collected, not thrown: the tool reports all of them
    struct Diagnostics
    {
        std::vector<std::string> errors;
        void error(const std::string& msg) { errors.push_back(msg); }
        bool ok() const { return errors.empty(); }
    };

    // Inlines everything into the entries, expands constant expressions
    // used by instructions, drops what AIR does not need
    void prepare(llvm::Module& module, const Options& options, Diagnostics& diag);

    // The Metal address space of every pointer value in the entries
    using SpaceMap = llvm::DenseMap<const llvm::Value*, unsigned>;
    SpaceMap inferAddressSpaces(llvm::Module& module, const Options& options, Diagnostics& diag);

    // Writes the module as AIR text with typed pointers: pointer values are
    // i8 pointers in their address space, cast to the pointee type a use
    // needs (as LLVM did before opaque pointers)
    void writeAir(llvm::Module& module, const SpaceMap& spaces, const Options& options,
                  llvm::raw_ostream& out, Diagnostics& diag);
} // air
