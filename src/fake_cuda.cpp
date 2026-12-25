// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include <fake/cuda.h>

#include "Memory.h"
#include "Texture.h"
#include "TextureBackend.h"
#include "TextureSampler.h"

// Bytes per texel of an array, 0: not supported (channels of 8, 16 or 32
// bits, all of the same size)
static size_t bytesPerTexel(const cudaChannelFormatDesc& d)
{
    const int bits[4] = { d.x, d.y, d.z, d.w };
    if (d.x != 8 && d.x != 16 && d.x != 32)
        return 0;
    size_t n = 0;
    for (int i = 0; i < 4; ++i)
    {
        if (bits[i] == 0)
            continue;
        if (bits[i] != d.x || (i > 0 && bits[i - 1] == 0))
            return 0;
        ++n;
    }
    return n * size_t(d.x) / 8;
}

struct cudaArray
{
    cudaArray(const cudaChannelFormatDesc& desc, size_t w, size_t h, size_t d)
        : width(w)
        , height(h > 0 ? h : 1)
        , depth(d > 0 ? d : 1)
        , texelSize(bytesPerTexel(desc))
    {
        if (texelSize != 0 && w != 0)
            storage = fake::createArrayStorage(desc, w, h, d);
    }

    char* data()
    {
        return storage ? storage->data() : nullptr;
    }

    size_t width;
    size_t height;
    size_t depth;
    size_t texelSize;
    std::unique_ptr<fake::ArrayStorage> storage;
};

// API

cudaError_t cudaDestroyTextureObject(cudaTextureObject_t texObject)
{
    fake::unregisterTexture(texObject);
    return cudaSuccess;
}

cudaError_t cudaMalloc3DArray(cudaArray_t* array,
                              const cudaChannelFormatDesc* desc,
                              cudaExtent extent,
                              unsigned flags)
{
    (void)flags;

    *array = new cudaArray(*desc, extent.width, extent.height, extent.depth);

    if ((*array)->storage == nullptr)
    {
        delete *array;
        *array = nullptr;
        return cudaErrorInvalidValue;
    }

    return cudaSuccess;
}

cudaError_t cudaMallocArray(cudaArray_t* array,
                            const cudaChannelFormatDesc* desc,
                            size_t width,
                            size_t height,
                            unsigned flags)
{
    return cudaMalloc3DArray(array, desc, { width, height, 0 }, flags);
}

cudaError_t cudaFreeArray(cudaArray_t array)
{
    delete array;
    return cudaSuccess;
}

cudaError_t cudaMemcpy2DToArray(cudaArray_t dst,
                                size_t wOffset, /* in bytes */
                                size_t hOffset, /* in rows */
                                const void* src,
                                size_t spitch,
                                size_t width,   /* in bytes */
                                size_t height,  /* in rows */
                                cudaMemcpyKind kind)
{
    (void)kind;

    if (width > spitch)
        return cudaErrorInvalidPitchValue;

    const size_t rowSize = dst->width * dst->texelSize;

    if (wOffset + width > rowSize || hOffset + height > dst->height)
        return cudaErrorInvalidValue;

    // TODO: invalid copy direction..

    if (width == 0 || height == 0)
        return cudaSuccess;

    fakeOwlMemoryRead(src, (height - 1) * spitch + width);
    for (size_t row = 0; row != height; ++row) {
        char* to = dst->data() + (hOffset + row) * rowSize + wOffset;
        memcpy(to, (const char*)src + row * spitch, width);
        fakeOwlMemoryChanged(to, width);
    }

    return cudaSuccess;
}

cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p)
{
    // Extents and positions are in texels
    cudaArray* dst = p->dstArray;
    if (dst == nullptr || p->srcPtr.ptr == nullptr || p->srcArray != nullptr)
        return cudaErrorInvalidValue;

    const cudaExtent& e = p->extent;
    if (p->dstPos.x + e.width > dst->width || p->dstPos.y + e.height > dst->height
     || p->dstPos.z + e.depth > dst->depth)
        return cudaErrorInvalidValue;
    if (e.width == 0 || e.height == 0 || e.depth == 0)
        return cudaSuccess;

    const size_t rowSize = dst->width * dst->texelSize;
    const size_t width = e.width * dst->texelSize;
    const size_t slicePitch = p->srcPtr.pitch * p->srcPtr.ysize;
    const char* src = (const char*)p->srcPtr.ptr + p->srcPos.z * slicePitch
            + p->srcPos.y * p->srcPtr.pitch + p->srcPos.x * dst->texelSize;

    fakeOwlMemoryRead(src, (e.depth - 1) * slicePitch + (e.height - 1) * p->srcPtr.pitch + width);
    for (size_t z = 0; z != e.depth; ++z) {
        for (size_t y = 0; y != e.height; ++y) {
            char* to = dst->data() + ((p->dstPos.z + z) * dst->height + p->dstPos.y + y) * rowSize
                    + p->dstPos.x * dst->texelSize;
            memcpy(to, src + z * slicePitch + y * p->srcPtr.pitch, width);
            fakeOwlMemoryChanged(to, width);
        }
    }

    return cudaSuccess;
}

cudaError_t cudaCreateTextureObject(cudaTextureObject_t* pTexObject,
                                    const cudaResourceDesc* pResDesc,
                                    const cudaTextureDesc* pTexDesc,
                                    const cudaResourceViewDesc* pResViewDesc)
{
    (void)pResViewDesc;

    if (pResDesc->resType != cudaResourceTypeArray)
        return cudaErrorInvalidValue;

    cudaArray* arr = pResDesc->res.array.array;

    const void* accessor = arr->storage->createAccessor(*pTexDesc);

    fake::Texture::Reference ref = { OWLTexelFormat(fake::TexelFormatArray), accessor };

    *pTexObject = registerTexture(ref);

    return cudaSuccess;
}


// Array storage and sampling with TextureSampler.h

namespace fake
{
    namespace
    {
        class SampledArrayStorage : public ArrayStorage
        {
        public:
            SampledArrayStorage(const cudaChannelFormatDesc& format, size_t width, size_t height, size_t depth)
                : texels(bytesPerTexel(format) * width * std::max<size_t>(height, 1) * std::max<size_t>(depth, 1))
            {
                bool isSigned = format.f == cudaChannelFormatKindSigned;
                desc.format = format.x == 8 ? (isSigned ? TfSnorm8 : TfUnorm8)
                        : format.x == 32 ? TfFloat
                        : format.f == cudaChannelFormatKindFloat ? TfHalf
                        : isSigned ? TfSnorm16 : TfUnorm16;
                desc.channels = uint32_t(bytesPerTexel(format) * 8 / format.x);
                desc.dims = depth > 0 ? 3 : height > 1 ? 2 : 1;
                desc.size[0] = uint32_t(width);
                desc.size[1] = uint32_t(std::max<size_t>(height, 1));
                desc.size[2] = uint32_t(std::max<size_t>(depth, 1));
                desc.rowPitch = uint32_t(width * bytesPerTexel(format));
                desc.texels = texels.data();
                fakeOwlMemoryChanged(texels.data(), texels.size());
            }

            char* data() override
            {
                return (char*)texels.data();
            }

            const void* createAccessor(const cudaTextureDesc& cd) override
            {
                accessors.emplace_back(new TextureDesc(desc));
                TextureDesc& t = *accessors.back();
                t.linear = cd.filterMode == cudaFilterModeLinear;
                t.normalized = cd.normalizedCoords != 0;
                t.srgb = cd.sRGB != 0;
                for (int i = 0; i < 3; ++i)
                    t.addressMode[i] = uint32_t(cd.addressMode[i]);
                for (int i = 0; i < 4; ++i)
                    t.borderColor[i] = cd.borderColor[i];
                fakeOwlMemoryChanged(&t, sizeof(t));
                return &t;
            }

        private:
            TextureDesc desc = {};
            std::vector<uint8_t> texels;
            std::vector<std::unique_ptr<TextureDesc>> accessors;
        };
    }

    std::unique_ptr<ArrayStorage> createSampledArrayStorage(
            const cudaChannelFormatDesc& format, size_t width, size_t height, size_t depth)
    {
        // (32 bit integers cannot be read as normalized floats)
        if (bytesPerTexel(format) == 0 || (format.x == 32 && format.f != cudaChannelFormatKindFloat)
         || (format.x == 8 && format.f == cudaChannelFormatKindFloat))
            return nullptr;
        return std::make_unique<SampledArrayStorage>(format, width, height, depth);
    }

    bool sampleArrayTexture(float4& result, cudaTextureObject_t obj, float tcx, float tcy, float tcz)
    {
        const Texture::Reference* ref = (const Texture::Reference*)obj;
        if (ref == nullptr || int(ref->texelFormat) != TexelFormatArray)
            return false;
        float r[4];
        sampleTexture((const TextureDesc*)ref->accessor, tcx, tcy, tcz, r);
        result = { r[0], r[1], r[2], r[3] };
        return true;
    }
} // fake


// Kernel launches (fake::parallelFor is in KernelLaunch.cpp)

namespace fake
{
    KernelBuiltins& kernelBuiltins()
    {
        static thread_local KernelBuiltins builtins = {};
        return builtins;
    }
} // fake


// Memory the device may use (see Memory.h)

#ifdef FAKE_OWL_BACKEND_WEBGPU
namespace fake
{
    namespace webgpu
    {
        void memoryAllocated(const void* p, size_t n, bool hostWritable);
        void memoryReleased(const void* p);
        void memoryChanged(const void* p, size_t n);
        void memoryRead(const void* p, size_t n);
    }
}
#endif

extern "C" void fakeOwlMemoryAllocated(const void* p, size_t n, int hostWritable)
{
#ifdef FAKE_OWL_BACKEND_WEBGPU
    fake::webgpu::memoryAllocated(p, n, hostWritable != 0);
#else
    (void)p; (void)n; (void)hostWritable;
#endif
}

#ifndef FAKE_OWL_BACKEND_METAL // (Metal.mm has its own)
extern "C" void* fakeOwlDeviceAlloc(size_t n)
{
#ifdef _MSC_VER
    return malloc(n);
#else
    // (CUDA's memory is aligned to 256 bytes, malloc()'s to 8 or 16)
    void* p = nullptr;
    return posix_memalign(&p, 256, n) == 0 ? p : nullptr;
#endif
}

extern "C" void fakeOwlDeviceFree(void* p)
{
    free(p);
}
#endif

extern "C" void fakeOwlMemoryReleased(const void* p)
{
#ifdef FAKE_OWL_BACKEND_WEBGPU
    fake::webgpu::memoryReleased(p);
#else
    (void)p;
#endif
}

extern "C" void fakeOwlMemoryChanged(const void* p, size_t n)
{
#ifdef FAKE_OWL_BACKEND_WEBGPU
    fake::webgpu::memoryChanged(p, n);
#else
    (void)p; (void)n;
#endif
}

extern "C" void fakeOwlMemoryRead(const void* p, size_t n)
{
#ifdef FAKE_OWL_BACKEND_WEBGPU
    fake::webgpu::memoryRead(p, n);
#else
    (void)p; (void)n;
#endif
}
