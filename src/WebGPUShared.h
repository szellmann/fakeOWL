// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the WebGPU backend's host side (WebGPU.cpp) builds for its device
// runtime (WebGPUDevice.cpp). Both are compiled for wasm32 from this
// header, so the layouts agree, and pointers are device addresses as they
// are: the GPU heap mirrors the host's memory (see tools/fake_owl_wgsl).
// Everything here lives in the host's memory.

#include <cstdint>

#include <visionaray/math/aabb.h>
#include <visionaray/math/forward.h>
#include <visionaray/math/matrix.h>
#include <visionaray/math/primitive.h>
#include <visionaray/math/triangle.h>
#include <visionaray/bvh.h>

// Triangles' BVHs: Visionaray's compressed wide BVHs (1), or binary ones
// (0), traversed with the short stack
#ifndef FAKE_OWL_WEBGPU_CWBVH
#define FAKE_OWL_WEBGPU_CWBVH 1
#endif

namespace fake
{
    namespace webgpu
    {
        // Leaf primitives of the BVHs, which are Visionaray's (built on
        // the host, traversed by Visionaray on the device): binary BVHs
        // (bvh_node), and for triangles compressed wide ones
        // (cwbvh_node). geom_id is the geometry's
        // index in its group (its SBT GAS index), prim_id the primitive's
        // index in its geometry.
        typedef visionaray::basic_triangle<3, float> TrianglePrim;
#if FAKE_OWL_WEBGPU_CWBVH
        typedef visionaray::cwbvh_node TriangleNode;
#else
        typedef visionaray::bvh_node TriangleNode;
#endif

        struct UserPrim : visionaray::primitive<unsigned>
        {
        };

        struct Group;

        // An instance of a group of geometries. Nested instance groups are
        // flattened on the host into one level of instances (transforms
        // composed through all levels, the IDs of the innermost instance):
        // GPU compilers inline the whole call graph, so traversing nested
        // levels would copy the geometry traversals once per level.
        struct Instance
        {
            const Group* group; // of geometries
            unsigned instID;    // ~0u: none (a group of geometries traced directly)
            unsigned instIndex;
            // 3x4, column-major (as OptiX' transform queries)
            visionaray::mat4x3 objectToWorld;
            visionaray::mat4x3 worldToObject;
        };

        // Leaves of instance BVHs: Visionaray's traversal copies leaf
        // primitives, so they are small, and refer to their Instance
        // (prim_id: index into Group::instanceData)
        struct InstancePrim : visionaray::primitive<unsigned>
        {
            visionaray::aabb bounds; // world space
        };

        // A program and its SBT data
        struct Record
        {
            const void* sbtData;
            uint32_t programId; // 0: none
        };

        // The programs and SBT data of a geometry for one ray type
        struct HitRecord
        {
            const void* sbtData;
            uint32_t closestHit; // program ids, 0: none
            uint32_t anyHit;
            uint32_t intersection;
        };

        enum GroupKind : uint32_t { GkNone, GkTriangles, GkUser, GkInstances };

        // Groups of more instances have a BVH over them (Group::instances),
        // traces loop over fewer
        enum { MaxLinearInstances = 4 };

        // A group's acceleration structure (a fake::Accel's), the
        // traversable of OptiX. Traces start at its instances: those of an
        // instance group (flattened), or one instance of the group itself
        // for a group of geometries.
        struct Group
        {
            uint32_t kind = GkNone;
            uint32_t numGeoms = 0;
            // Per geometry and ray type (numGeoms * numRayTypes); refreshed
            // for each launch, as programs may change after the build
            const HitRecord* hit = nullptr;
            uint32_t anyHit = 0; // some geometry has any-hit programs
            visionaray::aabb bounds;
            visionaray::bvh_ref_t<TrianglePrim, TriangleNode> triangles{};
            visionaray::bvh_ref_t<UserPrim> user{};
            visionaray::bvh_ref_t<InstancePrim> instances{}; // (none: up to MaxLinearInstances)
            const Instance* instanceData = nullptr;
            uint32_t numInstances = 0;
            // Instance groups of only triangle groups may have one BVH over
            // the triangles of all instances, in world space, which traces
            // traverse instead of the instances' BVHs (see WebGPU.cpp). Its
            // triangles' geom_id: the instance's index (into instanceData)
            // << FlatInstanceShift, and the geometry's index in its group
            visionaray::bvh_ref_t<TrianglePrim, TriangleNode> flat{};
        };

        enum { FlatInstanceShift = 16 };

        // Texels as the device samples them
        enum TexelFormat : uint32_t { TfRGBA8, TfRGBA32F, TfR8, TfR32F, TfFloat };

        // A texture: what the texture registry's accessors point to
        struct TextureDesc
        {
            uint32_t format;   // TexelFormat
            uint32_t channels; // TfFloat: 1 to 4 floats
            uint32_t dims;     // 1, 2 or 3
            uint32_t size[3];
            uint32_t rowPitch; // in bytes
            uint32_t linear;   // filter mode
            uint32_t normalized;
            uint32_t srgb;
            uint32_t addressMode[3]; // cudaTextureAddressMode
            const uint8_t* texels;
        };

        // fake::Texture::Reference, the texture registry's entry, which
        // texture handles point to
        struct TextureRef
        {
            uint32_t texelFormat;
            const TextureDesc* accessor;
        };

        enum LaunchKind : uint32_t { LkRays, LkBounds };

        // What one launch (a dispatch) of a module works on
        struct Launch
        {
            uint32_t kind = LkRays;
            Record rayGen = {};
            const Record* miss = nullptr; // per ray type
            uint32_t numMiss = 0;
            const Group* const* traversables = nullptr; // by traversable index
            uint32_t numTraversables = 0;
            uint32_t numRayTypes = 1;

            // Bounds programs (LkBounds): boundsOut[i] for primitive i
            uint32_t boundsProgram = 0;
            const void* boundsData = nullptr;
            float* boundsOut = nullptr; // 6 floats per primitive (lower, upper)
            uint32_t boundsCount = 0;
        };
    } // webgpu
} // fake
