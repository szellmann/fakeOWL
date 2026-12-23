// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if !defined(__aarch64__) && !defined(__EMSCRIPTEN__)
#ifdef _MSC_VER
# include <intrin.h>
#else
# include <x86intrin.h>
#endif
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__CUDACC__) && !defined(CUDARTAPI)

#define __CUDACC__ 1

#define __global__
#define __constant__
#define __host__
#define __device__

#define __inline__ inline

// WebGPU device code: __noinline__ functions are kept out of line, and their
// names carry a marker (the ABI tag) from which fake_owl_wgsl outlines them
// (writes them once, into the kernel's state machine, see --help)
#if defined(FAKE_OWL_DEVICE_IR) && defined(__wasm32__) && !defined(__noinline__)
# define __noinline__ __attribute__((noinline, abi_tag("fakeOwlOutline")))
#endif

#ifdef _MSC_VER
# define __forceinline__ __forceinline
#else
# define __forceinline__ __attribute__((always_inline))
#endif

// enums
typedef enum cudaError {
  cudaSuccess                =  0,
  cudaErrorInvalidValue      =  1,
  cudaErrorMemoryAllocation  =  2,
  cudaErrorInvalidPitchValue = 12,
} cudaError_t;

enum cudaChannelFormatKind
{
    cudaChannelFormatKindSigned   = 0,
    cudaChannelFormatKindUnsigned = 1,
    cudaChannelFormatKindFloat    = 2,
    cudaChannelFormatKindNone     = 3,
    // The rest is not supported, so for the moment
    // let's just catch that at compile time..
};

enum cudaMemcpyKind
{
    cudaMemcpyHostToHost     = 0,
    cudaMemcpyHostToDevice   = 1,
    cudaMemcpyDeviceToHost   = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault        = 4,
};

enum cudaResourceType {
    cudaResourceTypeArray          = 0x00,
    cudaResourceTypeMipmappedArray = 0x01,
    cudaResourceTypeLinear         = 0x02,
    cudaResourceTypePitch2D        = 0x03,
};

enum cudaResourceViewFormat {
    cudaResViewFormatNone          = 0x00,
    cudaResViewFormatUnsignedChar1 = 0x01,
    cudaResViewFormatUnsignedChar2 = 0x02,
    cudaResViewFormatUnsignedChar4 = 0x03,
    //...
    cudaResViewFormatFloat1        = 0x16,
    cudaResViewFormatFloat2        = 0x17,
    cudaResViewFormatFloat4        = 0x18,
    //...
};

enum cudaTextureAddressMode {
    cudaAddressModeWrap   = 0,
    cudaAddressModeClamp  = 1,
    cudaAddressModeMirror = 2,
    cudaAddressModeBorder = 3,
};

enum cudaTextureFilterMode {
    cudaFilterModePoint  = 0,
    cudaFilterModeLinear = 1,
};

enum cudaTextureReadMode {
    cudaReadModeElementType    = 0,
    cudaReadModeNormaizedFloat = 1,
};

#ifdef FAKE_OWL_DEVICE_IR
// device code compiled to IR for a GPU backend: from its runtime
extern "C" uint64_t fakeOwlClock();

inline uint64_t clock64()
{
    return fakeOwlClock();
}
#else
inline uint64_t clock64()
{
#if defined(__EMSCRIPTEN__)
    return uint64_t(__builtin_readcyclecounter());
#elif defined(__aarch64__)
    uint64_t cnt;
    asm volatile("mrs %0, cntvct_el0" : "=r" (cnt));
    return cnt;
#else
#ifdef _MSC_VER
    return __rdtsc();
#else
    unsigned int lo,hi;
    __asm__ __volatile__ ("rdtsc" : "=a" (lo), "=d" (hi));
    return ((uint64_t)hi << 32) | lo;
#endif
#endif
}
#endif // FAKE_OWL_DEVICE_IR

inline float __saturatef(const float &f)
{
    auto min = [](float x, float y) { return x < y ? x : y; };
    auto max = [](float x, float y) { return x < y ? y : x; };
    return min(1.f,max(0.f,f));
}

#ifdef __CUDA_ARCH__
// Device code: CUDA's global min() and max() overloads
#define FAKE_CUDA_MINMAX(T1, T2, R)                                       \
    inline R min(T1 a, T2 b) { return (R)a < (R)b ? (R)a : (R)b; }        \
    inline R max(T1 a, T2 b) { return (R)a < (R)b ? (R)b : (R)a; }
FAKE_CUDA_MINMAX(int, int, int)
FAKE_CUDA_MINMAX(unsigned int, unsigned int, unsigned int)
FAKE_CUDA_MINMAX(int, unsigned int, unsigned int)
FAKE_CUDA_MINMAX(unsigned int, int, unsigned int)
FAKE_CUDA_MINMAX(long, long, long)
FAKE_CUDA_MINMAX(unsigned long, unsigned long, unsigned long)
FAKE_CUDA_MINMAX(long long, long long, long long)
FAKE_CUDA_MINMAX(unsigned long long, unsigned long long, unsigned long long)
FAKE_CUDA_MINMAX(float, float, float)
FAKE_CUDA_MINMAX(double, double, double)
FAKE_CUDA_MINMAX(float, double, double)
FAKE_CUDA_MINMAX(double, float, double)
#undef FAKE_CUDA_MINMAX
#endif

inline float saturate(const float &f) { return __saturatef(f); }

namespace fake
{
    static thread_local cudaError_t lastCudaError = cudaSuccess;
}

__host__
static cudaError_t cudaGetLastError(void)
{
    return fake::lastCudaError;
}

__host__
static const char* cudaGetErrorString(cudaError_t err)
{
    if (err == cudaSuccess) {
        return "success";
    } else if (err == cudaErrorInvalidValue) {
        return "invalid value";
    } else if (err == cudaErrorMemoryAllocation) {
        return "memory allocation";
    } else if (err == cudaErrorInvalidPitchValue) {
        return "invalid pitch value";
    }

    return "unknown error";
}

__host__ __device__
static cudaError_t cudaDeviceSynchronize(void)
{
    // TODO
    return cudaSuccess;
}

// Memory: "device", host-pinned and managed memory are all host memory.
// Backends that keep a copy of it for the device (WebGPU) are told what
// the device may use, and what cudaMemcpy() and cudaMemset() change; the
// host may write pinned and managed memory without saying.

enum { cudaMemAttachGlobal = 0x01, cudaMemAttachHost = 0x02 };

extern "C"
{
    void fakeOwlMemoryAllocated(const void* p, size_t n, int hostWritable);
    void fakeOwlMemoryReleased(const void* p);
    void fakeOwlMemoryChanged(const void* p, size_t n);
}

__host__
static cudaError_t cudaMalloc(void** devPtr, size_t size)
{
    *devPtr = malloc(size);
    fake::lastCudaError = (*devPtr || size == 0) ? cudaSuccess : cudaErrorMemoryAllocation;
    fakeOwlMemoryAllocated(*devPtr, size, 0);
    return fake::lastCudaError;
}

__host__
static cudaError_t cudaMallocHost(void** ptr, size_t size)
{
    cudaError_t result = cudaMalloc(ptr, size);
    fakeOwlMemoryAllocated(*ptr, size, 1);
    return result;
}

__host__
static cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned flags = cudaMemAttachGlobal)
{
    (void)flags;
    return cudaMallocHost(devPtr, size);
}

__host__
static cudaError_t cudaFree(void* devPtr)
{
    fakeOwlMemoryReleased(devPtr);
    free(devPtr);
    return cudaSuccess;
}

__host__
static cudaError_t cudaFreeHost(void* ptr)
{
    return cudaFree(ptr);
}

__host__
static cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
{
    (void)kind;
    memcpy(dst, src, count);
    fakeOwlMemoryChanged(dst, count);
    return cudaSuccess;
}

__host__
static cudaError_t cudaMemset(void* devPtr, int value, size_t count)
{
    memset(devPtr, value, count);
    fakeOwlMemoryChanged(devPtr, count);
    return cudaSuccess;
}

template <typename T>
__host__
static cudaError_t cudaMalloc(T** devPtr, size_t size)
{
    return cudaMalloc((void**)devPtr, size);
}

template <typename T>
__host__
static cudaError_t cudaMallocHost(T** ptr, size_t size)
{
    return cudaMallocHost((void**)ptr, size);
}

template <typename T>
__host__
static cudaError_t cudaMallocManaged(T** devPtr, size_t size, unsigned flags = cudaMemAttachGlobal)
{
    return cudaMallocManaged((void**)devPtr, size, flags);
}

typedef struct {
    char x;
} char1;

typedef struct {
    char x, y;
} char2;

typedef struct {
    char x, y, z;
} char3;

typedef struct {
    char x, y, z, w;
} char4;

typedef struct {
    short x;
} short1;

typedef struct {
    short x, y;
} short2;

typedef struct {
    short x, y, z;
} short3;

typedef struct {
    short x, y, z, w;
} short4;

typedef struct {
    int x;
} int1;

typedef struct {
    int x, y;
} int2;

typedef struct {
    int x, y, z;
} int3;

typedef struct {
    int x, y, z, w;
} int4;

typedef struct {
    long x;
} long1;

typedef struct {
    long x, y;
} long2;

typedef struct {
    long x, y, z;
} long3;

typedef struct {
    long x, y, z, w;
} long4;

typedef struct {
    long long x;
} longlong1;

typedef struct {
    long long x, y;
} longlong2;

typedef struct {
    long long x, y, z;
} longlong3;

typedef struct {
    long long x, y, z, w;
} longlong4;

typedef struct {
    unsigned char x;
} uchar1;

typedef struct {
    unsigned char x, y;
} uchar2;

typedef struct {
    unsigned char x, y, z;
} uchar3;

typedef struct {
    unsigned char x, y, z, w;
} uchar4;

typedef struct {
    unsigned short x;
} ushort1;

typedef struct {
    unsigned short x, y;
} ushort2;

typedef struct {
    unsigned short x, y, z;
} ushort3;

typedef struct {
    unsigned short x, y, z, w;
} ushort4;

typedef struct {
    unsigned x;
} uint1;

typedef struct {
    unsigned x, y;
} uint2;

typedef struct {
    unsigned x, y, z;
} uint3;

typedef struct {
    unsigned x, y, z, w;
} uint4;

typedef struct {
    unsigned long x;
} ulong1;

typedef struct {
    unsigned long x, y;
} ulong2;

typedef struct {
    unsigned long x, y, z;
} ulong3;

typedef struct {
    unsigned long x, y, z, w;
} ulong4;

typedef struct {
    unsigned long long x;
} ulonglong1;

typedef struct {
    unsigned long long x, y;
} ulonglong2;

typedef struct {
    unsigned long long x, y, z;
} ulonglong3;

typedef struct {
    unsigned long long x, y, z, w;
} ulonglong4;

typedef struct {
    float x;
} float1;

typedef struct {
    float x, y;
} float2;

typedef struct {
    float x, y, z;
} float3;

typedef struct {
    float x, y, z, w;
} float4;

typedef struct {
    double x;
} double1;

typedef struct {
    double x, y;
} double2;

typedef struct {
    double x, y, z;
} double3;

typedef struct {
    double x, y, z, w;
} double4;

struct dim3 {
#if defined(__cplusplus)
    dim3() = default;
    dim3(unsigned x) : x(x), y(1), z(1) {}
    dim3(unsigned x, unsigned y) : x(x), y(y), z(1) {}
    dim3(unsigned x, unsigned y, unsigned z) : x(x), y(y), z(z) {}
    dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    operator uint3() const { return { x, y, z }; }
#endif
    unsigned x, y, z;
};

namespace fake
{
    // CUDA's built-in variables, of the kernel thread a thread runs
    struct KernelBuiltins
    {
        uint3 threadIdx;
        uint3 blockIdx;
        dim3 blockDim;
        dim3 gridDim;
    };

    // In libowl, one per thread: shared by all modules, so that a kernel
    // can be launched from another file (or library) than its own
    KernelBuiltins& kernelBuiltins();
}

static thread_local const uint3& threadIdx = fake::kernelBuiltins().threadIdx;
static thread_local const uint3& blockIdx = fake::kernelBuiltins().blockIdx;
static thread_local const dim3& blockDim = fake::kernelBuiltins().blockDim;
static thread_local const dim3& gridDim = fake::kernelBuiltins().gridDim;

/* Driver API typedefs */
struct CUarray_st;
typedef CUarray_st* CUarray;

struct CUctx_st;
typedef CUctx_st* CUcontext;

typedef int CUdevice_v1;
typedef CUdevice_v1 CUdevice;

typedef unsigned CUdeviceptr_v2;
typedef CUdeviceptr_v2 CUdeviceptr;

struct CUstream_st;
typedef CUstream_st* CUstream;

struct CUevent_st;
typedef CUevent_st* CUevent;

/* runtime API typedefs */
struct cudaGraphicsResource;
typedef cudaGraphicsResource* cudaGraphicsResource_t;

namespace fake
{
    typedef unsigned long long TextureHandle;
}

typedef struct {
} cudaStream_t;

typedef fake::TextureHandle cudaTextureObject_t;
typedef fake::TextureHandle CUtexObject;

typedef struct cudaArray *cudaArray_t;
typedef const struct cudaArray *cudaArray_const_t;

typedef struct {
} cudaMipmappedArray_t;

struct cudaChannelFormatDesc {
    int x, y, z, w;
    enum cudaChannelFormatKind f;
};

struct cudaResourceDesc {
    enum cudaResourceType resType;
    union {
        struct {
            cudaArray_t array;
        } array;
        struct {
            cudaMipmappedArray_t mipmap;
        } mipmap;
        struct {
            void *devPtr;
            struct cudaChannelFormatDesc desc;
            size_t sizeInBytes;
        } linear;
        struct {
            void *devPtr;
            struct cudaChannelFormatDesc desc;
            size_t width;
            size_t height;
            size_t pitchInBytes;
        } pitch2D;
    } res;
};

struct cudaResourceViewDesc {
    enum cudaResourceViewFormat format;
    size_t                      width;
    size_t                      height;
    size_t                      depth;
    unsigned int                firstMipmapLevel;
    unsigned int                lastMipmapLevel;
    unsigned int                firstLayer;
    unsigned int                lastLayer;
};

struct cudaTextureDesc {
    enum cudaTextureAddressMode addressMode[3];
    enum cudaTextureFilterMode  filterMode;
    enum cudaTextureReadMode    readMode;
    int                         sRGB;
    float                       borderColor[4];
    int                         normalizedCoords;
    unsigned                    maxAnisotropy;
    enum cudaTextureFilterMode  mipmapFilterMode;
    float                       mipmapLevelBias;
    float                       minMipmapLevelClamp;
    float                       maxMipmapLevelClamp;
};

inline uchar1 make_uchar1(unsigned char x)
{
    uchar1 u1;
    u1.x = x;
    return u1;
}

inline uchar2 make_uchar2(unsigned char x, unsigned char y)
{
    uchar2 u2;
    u2.x = x;
    u2.y = y;
    return u2;
}

inline uchar3 make_uchar3(unsigned char x, unsigned char y, unsigned char z)
{
    uchar3 u3;
    u3.x = x;
    u3.y = y;
    u3.z = z;
    return u3;
}

inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w)
{
    uchar4 u4;
    u4.x = x;
    u4.y = y;
    u4.z = z;
    u4.w = w;
    return u4;
}

inline float1 make_float1(float x)
{
    float1 f1;
    f1.x = x;
    return f1;
}

inline float2 make_float2(float x, float y)
{
    float2 f2;
    f2.x = x;
    f2.y = y;
    return f2;
}

inline float3 make_float3(float x, float y, float z)
{
    float3 f3;
    f3.x = x;
    f3.y = y;
    f3.z = z;
    return f3;
}

inline float4 make_float4(float x, float y, float z, float w)
{
    float4 f4;
    f4.x = x;
    f4.y = y;
    f4.z = z;
    f4.w = w;
    return f4;
}

#include "cuda_intrinsics.h"

inline int atomicAdd(int* addr, int val)
{
#ifdef _MSC_VER
    return _InterlockedExchangeAdd((volatile long*)addr, val);
#else
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
#endif
}

namespace fake
{
    // Atomically replaces *addr with op(*addr, val); returns the old value
    template <typename T, typename Op>
    inline T atomicUpdate(T* addr, T val, Op op)
    {
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "32 or 64 bit types only");
#ifdef _MSC_VER
        if constexpr (sizeof(T) == 4)
        {
            long old = *(volatile long*)addr;
            for (;;)
            {
                long prev = _InterlockedCompareExchange((volatile long*)addr, (long)op((T)old, val), old);
                if (prev == old)
                    return (T)old;
                old = prev;
            }
        }
        else
        {
            __int64 old = *(volatile __int64*)addr;
            for (;;)
            {
                __int64 prev = _InterlockedCompareExchange64((volatile __int64*)addr, (__int64)op((T)old, val), old);
                if (prev == old)
                    return (T)old;
                old = prev;
            }
        }
#else
        T old = __atomic_load_n(addr, __ATOMIC_RELAXED);
        while (!__atomic_compare_exchange_n(addr, &old, op(old, val), true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        {
        }
        return old;
#endif
    }
}

#define FAKE_CUDA_ATOMIC_MINMAX(T)                                                        \
    inline T atomicMin(T* addr, T val)                                                    \
    { return fake::atomicUpdate(addr, val, [](T a, T b) { return b < a ? b : a; }); }     \
    inline T atomicMax(T* addr, T val)                                                    \
    { return fake::atomicUpdate(addr, val, [](T a, T b) { return a < b ? b : a; }); }
FAKE_CUDA_ATOMIC_MINMAX(int)
FAKE_CUDA_ATOMIC_MINMAX(unsigned int)
FAKE_CUDA_ATOMIC_MINMAX(long long)
FAKE_CUDA_ATOMIC_MINMAX(unsigned long long)
#undef FAKE_CUDA_ATOMIC_MINMAX

#define FAKE_CUDA_ATOMIC_INT(T)                                                            \
    inline T atomicCAS(T* addr, T compare, T val)                                         \
    { return fake::atomicUpdate(addr, val, [compare](T a, T b) { return a == compare ? b : a; }); } \
    inline T atomicExch(T* addr, T val)                                                   \
    { return fake::atomicUpdate(addr, val, [](T, T b) { return b; }); }                   \
    inline T atomicSub(T* addr, T val)                                                    \
    { return fake::atomicUpdate(addr, val, [](T a, T b) { return static_cast<T>(a - b); }); } \
    inline T atomicAnd(T* addr, T val)                                                    \
    { return fake::atomicUpdate(addr, val, [](T a, T b) { return static_cast<T>(a & b); }); } \
    inline T atomicOr(T* addr, T val)                                                     \
    { return fake::atomicUpdate(addr, val, [](T a, T b) { return static_cast<T>(a | b); }); } \
    inline T atomicXor(T* addr, T val)                                                    \
    { return fake::atomicUpdate(addr, val, [](T a, T b) { return static_cast<T>(a ^ b); }); }
FAKE_CUDA_ATOMIC_INT(int)
FAKE_CUDA_ATOMIC_INT(unsigned int)
FAKE_CUDA_ATOMIC_INT(unsigned long long)
#undef FAKE_CUDA_ATOMIC_INT

inline unsigned int atomicAdd(unsigned int* addr, unsigned int val)
{
    return fake::atomicUpdate(addr, val, [](unsigned int a, unsigned int b) { return a + b; });
}

inline unsigned long long atomicAdd(unsigned long long* addr, unsigned long long val)
{
    return fake::atomicUpdate(addr, val, [](unsigned long long a, unsigned long long b) { return a + b; });
}

// Float atomics: on the bits (atomicUpdate converts values)
inline float atomicExch(float* addr, float val)
{
    unsigned int old = atomicExch((unsigned int*)addr, __float_as_uint(val));
    return __uint_as_float(old);
}

inline float atomicAdd(float* addr, float val)
{
#if defined(FAKE_OWL_DEVICE_IR)
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
#else
    unsigned int* bits = (unsigned int*)addr;
    unsigned int old = *(volatile unsigned int*)bits;
    for (;;)
    {
        unsigned int prev = atomicCAS(bits, old, __float_as_uint(__uint_as_float(old) + val));
        if (prev == old)
            return __uint_as_float(old);
        old = prev;
    }
#endif
}

// ------------------------------------------------------------------
// Kernel launches: fakeOwl's CMake code rewrites kernel<<<config>>>(args)
// into fake::launchKernel(fake::LaunchConfig(config), <calls kernel>, args)
// ------------------------------------------------------------------

namespace fake
{
    struct LaunchConfig
    {
        // Shared memory size and stream are ignored: there is no __shared__
        // memory, and launches are synchronous
        template <typename... Ignored>
        LaunchConfig(dim3 grid, dim3 block, const Ignored&...)
            : grid(grid), block(block)
        {
        }

        dim3 grid, block;
    };

    // In libowl: calls func(data, i) for i in [0, n), in parallel on the
    // backend's threads (as ray gen launches)
    void parallelFor(size_t n, void (*func)(void* data, size_t i), void* data);

    // Runs one kernel thread per index, as a ray gen launch runs one program
    // per pixel. Kernel threads run independently of each other, so
    // kernels that synchronize the threads of a block, or share memory
    // between them, cannot run.
    // The arguments are copied once, for all threads, as by CUDA.
    template <typename Kernel, typename... Args>
    void launchKernel(const LaunchConfig& config, Kernel kernel, Args... args)
    {
        const dim3 grid = config.grid;
        const dim3 block = config.block;
        const size_t threadsPerBlock = size_t(block.x) * block.y * block.z;
        const size_t numThreads = size_t(grid.x) * grid.y * grid.z * threadsPerBlock;

        auto runThread = [&](size_t index)
        {
            size_t b = index / threadsPerBlock;
            size_t t = index % threadsPerBlock;

            KernelBuiltins& builtins = kernelBuiltins();
            builtins.gridDim = grid;
            builtins.blockDim = block;
            builtins.blockIdx = { unsigned(b % grid.x),
                                  unsigned(b / grid.x % grid.y),
                                  unsigned(b / (size_t(grid.x) * grid.y)) };
            builtins.threadIdx = { unsigned(t % block.x),
                                   unsigned(t / block.x % block.y),
                                   unsigned(t / (size_t(block.x) * block.y)) };
            kernel(args...);
        };

        parallelFor(numThreads,
                    [](void* data, size_t index) { (*(decltype(runThread)*)data)(index); },
                    &runThread);
    }
}

// Kernel threads run independently of each other (see above)
inline void __syncthreads()
{
    fprintf(stderr, "fakeOwl: __syncthreads() is not supported in kernels\n");
    abort();
}

// ------------------------------------------------------------------
// CUDA texture functions
// ------------------------------------------------------------------

namespace fake
{
    template <typename T>
    struct ChannelFormatDesc {};

    template <> struct ChannelFormatDesc<char1> { 
        static cudaChannelFormatDesc get() { return {8,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<char2> { 
        static cudaChannelFormatDesc get() { return {8,8,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<char3> { 
        static cudaChannelFormatDesc get() { return {8,8,8,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<char4> { 
        static cudaChannelFormatDesc get() { return {8,8,8,8,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<uchar1> { 
        static cudaChannelFormatDesc get() { return {8,0,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<uchar2> { 
        static cudaChannelFormatDesc get() { return {8,8,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<uchar3> { 
        static cudaChannelFormatDesc get() { return {8,8,8,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<uchar4> { 
        static cudaChannelFormatDesc get() { return {8,8,8,8,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<short1> { 
        static cudaChannelFormatDesc get() { return {16,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<short2> { 
        static cudaChannelFormatDesc get() { return {16,16,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<short3> { 
        static cudaChannelFormatDesc get() { return {16,16,16,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<short4> { 
        static cudaChannelFormatDesc get() { return {16,16,16,16,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<ushort1> { 
        static cudaChannelFormatDesc get() { return {16,0,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<ushort2> { 
        static cudaChannelFormatDesc get() { return {16,16,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<ushort3> { 
        static cudaChannelFormatDesc get() { return {16,16,16,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<ushort4> { 
        static cudaChannelFormatDesc get() { return {16,16,16,16,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<int1> { 
        static cudaChannelFormatDesc get() { return {32,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<int2> { 
        static cudaChannelFormatDesc get() { return {32,32,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<int3> { 
        static cudaChannelFormatDesc get() { return {32,32,32,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<int4> { 
        static cudaChannelFormatDesc get() { return {32,32,32,32,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<uint1> { 
        static cudaChannelFormatDesc get() { return {32,0,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<uint2> { 
        static cudaChannelFormatDesc get() { return {32,32,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<uint3> { 
        static cudaChannelFormatDesc get() { return {32,32,32,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<uint4> { 
        static cudaChannelFormatDesc get() { return {32,32,32,32,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<long> { 
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<long1> { 
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<long2> { 
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<long3> { 
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<long4> { 
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindSigned}; }
    };

    template <> struct ChannelFormatDesc<ulong1> {
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<ulong2> {
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<ulong3> {
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<ulong4> {
        static cudaChannelFormatDesc get() { return {0,0,0,0,cudaChannelFormatKindUnsigned}; }
    };

    template <> struct ChannelFormatDesc<float1> { 
        static cudaChannelFormatDesc get() { return {32,0,0,0,cudaChannelFormatKindFloat}; }
    };

    template <> struct ChannelFormatDesc<float2> { 
        static cudaChannelFormatDesc get() { return {32,32,0,0,cudaChannelFormatKindFloat}; }
    };

    template <> struct ChannelFormatDesc<float3> { 
        static cudaChannelFormatDesc get() { return {32,32,32,0,cudaChannelFormatKindFloat}; }
    };

    template <> struct ChannelFormatDesc<float4> { 
        static cudaChannelFormatDesc get() { return {32,32,32,32,cudaChannelFormatKindFloat}; }
    };

#ifdef FAKE_OWL_DEVICE_IR
} // fake

// device code compiled to IR for a GPU backend: from its runtime (result:
// 4 floats)
extern "C" void fakeOwlSampleTexture(fake::TextureHandle obj, unsigned dims,
                                     float tcx, float tcy, float tcz, float* result);

namespace fake
{
    inline void sampleTexture1D(float4& result, TextureHandle obj, float tcx)
    {
        float r[4];
        fakeOwlSampleTexture(obj, 1, tcx, 0.f, 0.f, r);
        result = { r[0], r[1], r[2], r[3] };
    }

    inline void sampleTexture2D(float4& result, TextureHandle obj, float tcx, float tcy)
    {
        float r[4];
        fakeOwlSampleTexture(obj, 2, tcx, tcy, 0.f, r);
        result = { r[0], r[1], r[2], r[3] };
    }

    inline void sampleTexture3D(float& result, TextureHandle obj, float tcx, float tcy, float tcz)
    {
        float r[4];
        fakeOwlSampleTexture(obj, 3, tcx, tcy, tcz, r);
        result = r[0];
    }

    inline void sampleTexture3D(float4& result, TextureHandle obj, float tcx, float tcy, float tcz)
    {
        float r[4];
        fakeOwlSampleTexture(obj, 3, tcx, tcy, tcz, r);
        result = { r[0], r[1], r[2], r[3] };
    }
#else
    void sampleTexture1D(float4& result, TextureHandle obj, float tcx);

    void sampleTexture2D(float4& result, TextureHandle obj, float tcx, float tcy);

    void sampleTexture3D(float& result, TextureHandle obj, float tcx, float tcy, float tcz);
    void sampleTexture3D(float4& result, TextureHandle obj, float tcx, float tcy, float tcz);
#endif
} // fake

template <typename T>
cudaChannelFormatDesc cudaCreateChannelDesc()
{
    return fake::ChannelFormatDesc<T>::get();
}

cudaError_t cudaDestroyTextureObject(cudaTextureObject_t texObject);

cudaError_t cudaMallocArray(cudaArray_t* array,
                            const cudaChannelFormatDesc* desc,
                            size_t width,
                            size_t height = 0,
                            unsigned flags = 0);

cudaError_t cudaMemcpy2DToArray(cudaArray_t dst,
                                size_t wOffset,
                                size_t hOffset,
                                const void* src,
                                size_t spitch,
                                size_t width,
                                size_t height,
                                cudaMemcpyKind kind);

cudaError_t cudaCreateTextureObject(cudaTextureObject_t* pTexObject,
                                    const cudaResourceDesc* pResDesc,
                                    const cudaTextureDesc* pTexDesc,
                                    const cudaResourceViewDesc* pResViewDesc);

template <typename T>
inline T tex1D(cudaTextureObject_t obj, float tcx)
{
    T res;
    fake::sampleTexture1D(res, obj, tcx);
    return res;
}

template <typename T>
inline void tex1D(T* res, cudaTextureObject_t obj, float tcx)
{
    fake::sampleTexture1D(*res, obj, tcx);
}

template <typename T>
inline T tex2D(cudaTextureObject_t obj, float tcx, float tcy)
{
    T res;
    fake::sampleTexture2D(res, obj, tcx, tcy);
    return res;
}

template <typename T>
inline void tex2D(T* res, cudaTextureObject_t obj, float tcx, float tcy)
{
    fake::sampleTexture2D(*res, obj, tcx, tcy);
}

template <typename T>
inline T tex3D(cudaTextureObject_t obj, float tcx, float tcy, float tcz)
{
    T res;
    fake::sampleTexture3D(res, obj, tcx, tcy, tcz);
    return res;
}

#else
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#endif


