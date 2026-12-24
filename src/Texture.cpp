// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <vector>

#include "Logging.h"
#include "Memory.h"
#include "Texture.h"

namespace fake
{
    Texture::Texture(OWLTexelFormat         texelFormat,
                     uint32_t               size_x,
                     uint32_t               size_y,
                     const void            *texels,
                     OWLTextureFilterMode   filterMode,
                     OWLTextureAddressMode  addressMode_x,
                     OWLTextureAddressMode  addressMode_y,
                     OWLTextureColorSpace   colorSpace,
                     uint32_t               linePitchInBytes)
        : storage(createTextureStorage(texelFormat, size_x, size_y, texels,
                                       filterMode, addressMode_x, addressMode_y,
                                       colorSpace, linePitchInBytes))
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
        unregisterTexture(textureHandle);
    }

    Texture::Reference Texture::ref()
    {
        return { texelFormat, accessor };
    }
} // fake


namespace fake
{
    static constexpr std::size_t MaxTextures = 1 << 16;
    static Texture::Reference textures[MaxTextures];
    static std::size_t numTextures = 0;
    // Entries of destroyed textures, for reuse
    static std::vector<std::size_t> freeTextures;

    TextureHandle registerTexture(Texture::Reference tex)
    {
        std::size_t i;
        if (!freeTextures.empty())
        {
            i = freeTextures.back();
            freeTextures.pop_back();
        }
        else if (numTextures < MaxTextures)
        {
            i = numTextures++;
        }
        else
        {
            FAKE_LOG(fake::logging::Level::Error) << "Too many textures (more than " << MaxTextures << ")";
            return 0;
        }

        textures[i] = tex;
        fakeOwlMemoryChanged(&textures[i], sizeof(textures[i]));
        // Reinterpret pointer as handle
        return (TextureHandle)&textures[i];
    }

    void unregisterTexture(TextureHandle handle)
    {
        if (handle == 0)
            return;

        Texture::Reference* tex = (Texture::Reference*)handle;
        tex->accessor = nullptr;
        fakeOwlMemoryChanged(tex, sizeof(*tex));
        freeTextures.push_back(tex - textures);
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
