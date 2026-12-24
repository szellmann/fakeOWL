// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <owl/owl_host.h>
#include <fake/cuda.h>

#include "Resource.h"
#include "TextureBackend.h"

namespace fake
{
    struct Texture : ContextResource
    {
        struct Reference
        {
            OWLTexelFormat texelFormat;
            const void* accessor;
        };

        Texture() = default;

        Texture(OWLTexelFormat         texelFormat,
                uint32_t               size_x,
                uint32_t               size_y,
                const void            *texels,
                OWLTextureFilterMode   filterMode,
                OWLTextureAddressMode  addressMode_x,
                OWLTextureAddressMode  addressMode_y,
                OWLTextureColorSpace   colorSpace,
                uint32_t               linePitchInBytes);

        Texture(OWLTexelFormat         texelFormat,
                uint32_t               size_x,
                uint32_t               size_y,
                uint32_t               size_z,
                const void            *texels,
                OWLTextureFilterMode   filterMode,
                OWLTextureAddressMode  addressMode,
                OWLTextureColorSpace   colorSpace,
                uint32_t               linePitchInBytes);

       ~Texture();

        Reference ref();

        TextureHandle textureHandle = 0;
        const void* accessor;

    private:
        std::shared_ptr<TextureStorage> storage;
        OWLTexelFormat texelFormat;
    };
} // fake


namespace fake
{
    TextureHandle registerTexture(Texture::Reference tex);

    // The handle may be reused by textures created later
    void unregisterTexture(TextureHandle handle);

    Texture::Reference& getTexture(TextureHandle handle);

    Texture::Reference* getTextureList();

    std::size_t getNumTextures();

} // fake
