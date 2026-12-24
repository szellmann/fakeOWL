// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <owl/owl_host.h>
#include <fake/cuda.h>

// Interface between the backend-neutral texture code (Texture.cpp,
// fake_cuda.cpp) and the backend that stores and samples texels.
//
// The backend implements the create* functions below and also
// fake::sampleTexture1D/2D/3D() (declared in fake/cuda.h). Those receive
// a Texture::Reference whose accessor is the one the backend handed out
// here, so only the backend ever interprets an accessor.

namespace fake
{
    // Texel storage behind an OWL texture
    class TextureStorage
    {
    public:
        virtual ~TextureStorage() = default;

        // What the backend's sampleTexture*D() read; nullptr if the
        // texel format is not supported
        virtual const void* accessor() const = 0;
    };

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat         texelFormat,
            uint32_t               size_x,
            uint32_t               size_y,
            const void            *texels,
            OWLTextureFilterMode   filterMode,
            OWLTextureAddressMode  addressMode_x,
            OWLTextureAddressMode  addressMode_y,
            OWLTextureColorSpace   colorSpace,
            uint32_t               linePitchInBytes);

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat         texelFormat,
            uint32_t               size_x,
            uint32_t               size_y,
            uint32_t               size_z,
            const void            *texels,
            OWLTextureFilterMode   filterMode,
            OWLTextureAddressMode  addressMode,
            OWLTextureColorSpace   colorSpace,
            uint32_t               linePitchInBytes);

    // Storage behind a cudaArray
    class ArrayStorage
    {
    public:
        virtual ~ArrayStorage() = default;

        // Texel memory that cudaMemcpy2DToArray() and cudaMemcpy3D() copy into
        virtual char* data() = 0;

        // Creates an accessor for a texture object with the given
        // sampling state; owned by this storage. Texture objects created
        // from it are registered with the format TexelFormatArray.
        virtual const void* createAccessor(const cudaTextureDesc& desc) = 0;
    };

    // Texture::Reference::texelFormat of textures of CUDA arrays
    enum : int { TexelFormatArray = 1000 };

    // The format's channels all have the same size; height and depth are 0
    // for arrays that lack these dimensions. Returns nullptr if not supported.
    std::unique_ptr<ArrayStorage> createArrayStorage(
            const cudaChannelFormatDesc& format,
            size_t                       width,
            size_t                       height,
            size_t                       depth);

    // Implementation of createArrayStorage() for backends that sample with
    // TextureSampler.h: accessors are TextureDescs
    std::unique_ptr<ArrayStorage> createSampledArrayStorage(
            const cudaChannelFormatDesc& format,
            size_t                       width,
            size_t                       height,
            size_t                       depth);

    // CPU backends: samples a texture of a CUDA array; false if the texture
    // is another one
    bool sampleArrayTexture(float4& result, cudaTextureObject_t obj, float tcx, float tcy, float tcz);
} // fake
