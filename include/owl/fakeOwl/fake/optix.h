// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#include <owl/common/math/vec.h>

#include "cuda.h"
#include "owl.h"

typedef fake::TraversableHandle OptixTraversableHandle;
typedef uint32_t OptixVisibilityMask;

struct OptixDeviceContext_t;
typedef struct OptixDeviceContext_t* OptixDeviceContext;

typedef enum {
    OPTIX_SUCCESS,
    OPTIX_ERROR_INVALID_VALUE,
    OPTIX_CUDA_ERROR,
    OPTIX_INTERNAL_ERROR,
    OPTIX_ERROR_UNKNOWN,
} OptixResult;

typedef enum {
    OPTIX_PRIMITIVE_TYPE_CUSTOM,
    OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE,
    OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE,
    OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR,
    OPTIX_PRIMITIVE_TYPE_TRIANGLE,
} OptixPrimitiveType;

typedef enum {
    OPTIX_RAY_FLAG_NONE = 0u,
    OPTIX_RAY_FLAG_DISABLE_ANYHIT = 1u << 0,
    OPTIX_RAY_FLAG_ENFORCE_ANYHIT = 1u << 1,
    OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT = 1u << 2,
    OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT = 1u << 3,
    OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES = 1u << 4,
    OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES = 1u << 5,
    OPTIX_RAY_FLAG_CULL_DISABLED_ANYHIT = 1u << 6,
    OPTIX_RAY_FLAG_CULL_ENFORCED_ANYHIT = 1u << 7,
} OptixRayFlags;

typedef enum {
    OPTIX_BUILD_FLAG_NONE = 0u,
    OPTIX_BUILD_FLAG_ALLOW_UPDATE = 1u << 0,
    OPTIX_BUILD_FLAG_ALLOW_COMPACTION = 1u << 1,
    OPTIX_BUILD_FLAG_PREFER_FAST_TRACE = 1u << 2,
    OPTIX_BUILD_FLAG_PREFER_FAST_BUILD = 1u << 3,
    OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS = 1u << 4,
} OptixBuildFlags;

namespace fake
{
    // A uint3 that OWL's getLaunchIndex() and getLaunchDims() can convert
    // to vec2i, also if vec.h was first included as host code (and has no
    // conversions from CUDA's types)
    struct LaunchIndex : uint3
    {
        LaunchIndex(unsigned x, unsigned y, unsigned z) : uint3{ x, y, z } {}

        operator owl::common::vec_t<int, 2>() const
        {
            return owl::common::vec_t<int, 2>(int(x), int(y));
        }
    };
}

typedef void(*OptixLogCallback)(unsigned level,
                                const char* tag,
                                const char* message,
                                void* cbdata);

OptixResult optixDeviceContextSetLogCallback(OptixDeviceContext context,
                                             OptixLogCallback   callbackFunction,
                                             void*              callbackData,
                                             unsigned           callbackLevel);

// There always is a device, whatever the backend
inline OptixResult optixInit() { return OPTIX_SUCCESS; }

typedef struct OptixDeviceContextOptions OptixDeviceContextOptions;

inline OptixResult optixDeviceContextCreate(void*, const OptixDeviceContextOptions*, OptixDeviceContext* context)
{
    *context = {};
    return OPTIX_SUCCESS;
}

inline OptixResult optixDeviceContextDestroy(OptixDeviceContext) { return OPTIX_SUCCESS; }

inline const char* optixGetErrorName(OptixResult result)
{
    return result == OPTIX_SUCCESS ? "OPTIX_SUCCESS" : "OPTIX_ERROR_UNKNOWN";
}

fake::LaunchIndex optixGetLaunchIndex();
fake::LaunchIndex optixGetLaunchDimensions();
unsigned optixGetPrimitiveIndex();
owl::vec2f optixGetTriangleBarycentrics();
owl::vec3f optixTransformNormalFromObjectToWorldSpace(owl::vec3f normal);
owl::vec3f optixTransformNormalFromWorldToObjectSpace(owl::vec3f normal);
owl::vec3f optixGetWorldRayOrigin();
owl::vec3f optixGetWorldRayDirection();
owl::vec3f optixGetObjectRayOrigin();
owl::vec3f optixGetObjectRayDirection();
float optixGetRayTmin();
float optixGetRayTmax();
const void* optixGetSbtDataPointer();
unsigned optixGetPayload_0();
unsigned optixGetPayload_1();
void optixIgnoreIntersection();
void optixTerminateRay();

void optixTrace(OptixTraversableHandle handle,
                float3 rayOrigin,
                float3 rayDirection,
                float tmin,
                float tmax,
                float rayTime,
                OptixVisibilityMask visibilityMask,
                unsigned int rayFlags,
                unsigned int SBToffset,
                unsigned int SBTstride,
                unsigned int missSBTIndex,
                unsigned int & p0,
                unsigned int & p1);
