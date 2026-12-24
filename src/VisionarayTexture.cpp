// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "VisionarayTexture.h" // keep on top!

#include <memory>

#include <owl/owl_host.h>
#include <fake/cuda.h>

#include "Texture.h"
#include "TextureBackend.h"

namespace visionaray
{

    tex_filter_mode cast(OWLTextureFilterMode mode)
    {
        return mode == OWL_TEXTURE_NEAREST ? Nearest : Linear;
    }

    tex_address_mode cast(OWLTextureAddressMode mode)
    {
        if (mode == OWL_TEXTURE_WRAP)
            return Wrap;
        else if (mode == OWL_TEXTURE_CLAMP)
            return Clamp;
        else if (mode == OWL_TEXTURE_BORDER)
            return Border;
        else
            return Mirror;
    }

    tex_color_space cast(OWLTextureColorSpace colorSpace)
    {
        if (colorSpace == OWL_COLOR_SPACE_LINEAR)
            return RGB;
        else
            return sRGB;
    }

    Texture::Texture()
    {
    }

    Texture::Texture(OWLTexelFormat         texelFormat,
                     uint32_t               size_x,
                     uint32_t               size_y,
                     const void            *texels,
                     OWLTextureFilterMode   filterMode,
                     OWLTextureAddressMode  addressMode_x,
                     OWLTextureAddressMode  addressMode_y,
                     OWLTextureColorSpace   colorSpace,
                     uint32_t               linePitchInBytes)
    {
        reset(texelFormat, size_x, size_y, texels,
              filterMode, addressMode_x, addressMode_y,
              colorSpace, linePitchInBytes);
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
    {
        reset(texelFormat, size_x, size_y, size_z, texels,
              filterMode, addressMode, colorSpace,
              linePitchInBytes);
    }

    Texture::~Texture()
    {
    }

    void Texture::reset(OWLTexelFormat         texelFormat,
                        uint32_t               size_x,
                        uint32_t               size_y,
                        const void            *texels,
                        OWLTextureFilterMode   filterMode,
                        OWLTextureAddressMode  addressMode_x,
                        OWLTextureAddressMode  addressMode_y,
                        OWLTextureColorSpace   colorSpace,
                        uint32_t               linePitchInBytes) // TODO: mind this!!
    {
        if (texelFormat == OWL_TEXEL_FORMAT_RGBA8)
        {
            asRGBA8_2D.data = std::make_shared<texture<vector<4, unorm<8>>, 2>>(size_x, size_y);
            asRGBA8_2D.data->set_address_mode(0, cast(addressMode_x));
            asRGBA8_2D.data->set_address_mode(1, cast(addressMode_y));
            asRGBA8_2D.data->set_filter_mode(cast(filterMode));
            asRGBA8_2D.data->set_color_space(cast(colorSpace));
            asRGBA8_2D.data->reset((const vector<4, unorm<8>>*)texels);
            asRGBA8_2D.accessor = texture_ref<vector<4, unorm<8>>, 2>(*asRGBA8_2D.data);
        }
        else if (texelFormat == OWL_TEXEL_FORMAT_RGBA32F)
        {
            asRGBA32F_2D.data = std::make_shared<texture<vector<4, float>, 2>>(size_x, size_y);
            asRGBA32F_2D.data->set_address_mode(0, cast(addressMode_x));
            asRGBA32F_2D.data->set_address_mode(1, cast(addressMode_y));
            asRGBA32F_2D.data->set_filter_mode(cast(filterMode));
            asRGBA32F_2D.data->set_color_space(cast(colorSpace));
            asRGBA32F_2D.data->reset((const vector<4, float>*)texels);
            asRGBA32F_2D.accessor = texture_ref<vector<4, float>, 2>(*asRGBA32F_2D.data);
        }
    }

    void Texture::reset(OWLTexelFormat         texelFormat,
                        uint32_t               size_x,
                        uint32_t               size_y,
                        uint32_t               size_z,
                        const void            *texels,
                        OWLTextureFilterMode   filterMode,
                        OWLTextureAddressMode  addressMode,
                        OWLTextureColorSpace   colorSpace,
                        uint32_t               linePitchInBytes) // TODO: mind this!!
    {
        if (texelFormat == OWL_TEXEL_FORMAT_R8)
        {
            asR8_3D.data = std::make_shared<texture<unorm<8>, 3>>(size_x, size_y, size_z);
            asR8_3D.data->set_address_mode(cast(addressMode));
            asR8_3D.data->set_filter_mode(cast(filterMode));
            asR8_3D.data->set_color_space(cast(colorSpace));
            asR8_3D.data->reset((const unorm<8>*)texels);
            asR8_3D.accessor = texture_ref<unorm<8>, 3>(*asR8_3D.data);
        }
        else if (texelFormat == OWL_TEXEL_FORMAT_R32F)
        {
            asR32F_3D.data = std::make_shared<texture<float, 3>>(size_x, size_y, size_z);
            asR32F_3D.data->set_address_mode(cast(addressMode));
            asR32F_3D.data->set_filter_mode(cast(filterMode));
            asR32F_3D.data->set_color_space(cast(colorSpace));
            asR32F_3D.data->reset((const float*)texels);
            asR32F_3D.accessor = texture_ref<float, 3>(*asR32F_3D.data);
        }
    }
} // visionaray


//-------------------------------------------------------------------------------------------------
// Backend implementation of the texture interface (TextureBackend.h)
//

namespace visionaray
{
    class TextureStorage : public fake::TextureStorage
    {
    public:
        const void* accessor() const override
        {
            return acc;
        }

        Texture tex;
        const void* acc = nullptr;
    };

} // visionaray

namespace fake
{
    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat         texelFormat,
            uint32_t               size_x,
            uint32_t               size_y,
            const void            *texels,
            OWLTextureFilterMode   filterMode,
            OWLTextureAddressMode  addressMode_x,
            OWLTextureAddressMode  addressMode_y,
            OWLTextureColorSpace   colorSpace,
            uint32_t               linePitchInBytes)
    {
        auto storage = std::make_shared<visionaray::TextureStorage>();

        visionaray::Texture& vtex = storage->tex;

        vtex.reset(texelFormat, size_x, size_y, texels,
                   filterMode, addressMode_x, addressMode_y,
                   colorSpace, linePitchInBytes);

        if (vtex.asRGBA8_2D.data != nullptr)
        {
            storage->acc = &vtex.asRGBA8_2D.accessor;
        }
        else if (vtex.asRGBA32F_2D.data != nullptr)
        {
            storage->acc = &vtex.asRGBA32F_2D.accessor;
        }

        return storage;
    }

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat         texelFormat,
            uint32_t               size_x,
            uint32_t               size_y,
            uint32_t               size_z,
            const void            *texels,
            OWLTextureFilterMode   filterMode,
            OWLTextureAddressMode  addressMode,
            OWLTextureColorSpace   colorSpace,
            uint32_t               linePitchInBytes)
    {
        auto storage = std::make_shared<visionaray::TextureStorage>();

        visionaray::Texture& vtex = storage->tex;

        vtex.reset(texelFormat, size_x, size_y, size_z, texels,
                   filterMode, addressMode, colorSpace,
                   linePitchInBytes);

        if (vtex.asR8_3D.data != nullptr)
        {
            storage->acc = &vtex.asR8_3D.accessor;
        }
        else if (vtex.asR32F_3D.data != nullptr)
        {
            storage->acc = &vtex.asR32F_3D.accessor;
        }

        return storage;
    }

    std::unique_ptr<ArrayStorage> createArrayStorage(const cudaChannelFormatDesc& format, size_t width,
                                                     size_t height, size_t depth)
    {
        return createSampledArrayStorage(format, width, height, depth);
    }

    //--- CUDA texture interface --------------------------

    void sampleTexture1D(float4& result, cudaTextureObject_t obj, float tcx)
    {
        if (sampleArrayTexture(result, obj, tcx, 0.f, 0.f))
            return;

        Texture::Reference* texture = (Texture::Reference*)obj;

        if (texture == nullptr)
        {
            result = { 0.f, 0.f, 0.f, 0.f };
            return;
        }

        if (texture->texelFormat == OWL_TEXEL_FORMAT_RGBA8)
        {
            using Reference = visionaray::texture_ref<visionaray::vector<4, visionaray::unorm<8>>, 1>;

            Reference ref = *(Reference*)texture->accessor;

            visionaray::vec4 tx = visionaray::tex1D(ref, tcx);

            result = { tx.x, tx.y, tx.z, tx.w };
        }
        else if (texture->texelFormat == OWL_TEXEL_FORMAT_RGBA32F)
        {
            using Reference = visionaray::texture_ref<visionaray::vector<4, float>, 1>;

            Reference ref = *(Reference*)texture->accessor;

            visionaray::vec4 tx = visionaray::tex1D(ref, tcx);

            result = { tx.x, tx.y, tx.z, tx.w };
        }
    }

    void sampleTexture2D(float4& result, cudaTextureObject_t obj, float tcx, float tcy)
    {
        if (sampleArrayTexture(result, obj, tcx, tcy, 0.f))
            return;

        Texture::Reference* texture = (Texture::Reference*)obj;

        if (texture == nullptr)
        {
            result = { 0.f, 0.f, 0.f, 0.f };
            return;
        }

        if (texture->texelFormat == OWL_TEXEL_FORMAT_RGBA8)
        {
            using Reference = visionaray::texture_ref<visionaray::vector<4, visionaray::unorm<8>>, 2>;

            Reference ref = *(Reference*)texture->accessor;

            visionaray::vec4 tx = visionaray::tex2D(ref, visionaray::vec2(tcx, tcy));

            result = { tx.x, tx.y, tx.z, tx.w };
        }
        else if (texture->texelFormat == OWL_TEXEL_FORMAT_RGBA32F)
        {
            using Reference = visionaray::texture_ref<visionaray::vector<4, float>, 2>;

            Reference ref = *(Reference*)texture->accessor;

            visionaray::vec4 tx = visionaray::tex2D(ref, visionaray::vec2(tcx, tcy));

            result = { tx.x, tx.y, tx.z, tx.w };
        }
    }

    void sampleTexture3D(float& result, cudaTextureObject_t obj, float tcx, float tcy, float tcz)
    {
        float4 v;
        if (sampleArrayTexture(v, obj, tcx, tcy, tcz))
        {
            result = v.x;
            return;
        }

        Texture::Reference* texture = (Texture::Reference*)obj;

        if (texture == nullptr)
        {
            result = 0.f;
            return;
        }

        if (texture->texelFormat == OWL_TEXEL_FORMAT_R8)
        {
            using Reference = visionaray::texture_ref<visionaray::unorm<8>, 3>;

            Reference ref = *(Reference*)texture->accessor;

            result = visionaray::tex3D(ref, visionaray::vec3(tcx, tcy, tcz));
        }
        else if (texture->texelFormat == OWL_TEXEL_FORMAT_R32F)
        {
            using Reference = visionaray::texture_ref<float, 3>;

            Reference ref = *(Reference*)texture->accessor;

            result = visionaray::tex3D(ref, visionaray::vec3(tcx, tcy, tcz));
        }
    }

    void sampleTexture3D(float4& result, cudaTextureObject_t obj, float tcx, float tcy, float tcz)
    {
        if (sampleArrayTexture(result, obj, tcx, tcy, tcz))
            return;

        // (OWL's 3D textures have one channel here)
        result = { 0.f, 0.f, 0.f, 1.f };
        sampleTexture3D(result.x, obj, tcx, tcy, tcz);
    }

} // fake
