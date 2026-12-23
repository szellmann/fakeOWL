// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>

#include "Memory.h"
#include "Texture.h"

namespace fake
{
    Texture::Texture(OWLTexelFormat         texelFormat,
                     uint32_t               size_x,
                     uint32_t               size_y,
                     const void            *texels,
                     OWLTextureFilterMode   filterMode,
                     OWLTextureAddressMode  addressMode,
                     OWLTextureColorSpace   colorSpace,
                     uint32_t               linePitchInBytes)
        : storage(createTextureStorage(texelFormat, size_x, size_y, texels,
                                       filterMode, addressMode, colorSpace,
                                       linePitchInBytes))
        , texelFormat(texelFormat)
    {
        accessor = storage->accessor();

        textureHandle = registerTexture(ref());
    }

    Texture::Texture(OWLTexelFormat         texelFormat,
                     uint32_t               size_x,
                     uint32_t               size_y,
                     uint32_t               size_z,
                     const void            *texels,
                     OWLTextureFilterMode   filterMode,
                     OWLTextureAddressMode  addressMode,
                     OWLTextureColorSpace   colorSpace,
                     uint32_t               linePitchInBytes)
        : storage(createTextureStorage(texelFormat, size_x, size_y, size_z,
                                       texels, filterMode, addressMode,
                                       colorSpace, linePitchInBytes))
        , texelFormat(texelFormat)
    {
        accessor = storage->accessor();

        textureHandle = registerTexture(ref());
    }

    Texture::~Texture()
    {
    }

    Texture::Reference Texture::ref()
    {
        return { texelFormat, accessor };
    }
} // fake


namespace fake
{
    static Texture::Reference textures[1<<16];
    static std::size_t numTextures = 0;

    TextureHandle registerTexture(Texture::Reference tex)
    {
        std::size_t i = numTextures++;
        textures[i] = tex;
        fakeOwlMemoryChanged(&textures[i], sizeof(textures[i]));
        // Reinterpret pointer as handle
        return (TextureHandle)&textures[i];
    }

    Texture::Reference* getTextureList()
    {
        return &textures[0];
    }

    std::size_t getNumTextures()
    {
        return numTextures;
    }
} // fake
