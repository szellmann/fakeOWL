// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Embree backend textures: a small CPU sampler with no dependencies. It
// follows the Visionaray backend's sampling exactly (address modes,
// texel positions, 8-bit rounding, sRGB), so both backends return the
// same values:
//
// - Coordinates are always normalized.
// - Wrap, mirror and clamp address modes; border behaves like clamp.
// - Nearest and linear filtering.
// - 8-bit textures are filtered on their 0..255 values, truncated back to
//   8 bits, then normalized.
// - sRGB: pow(x, 2.2) on the RGB channels of 4-channel textures.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include <fake/cuda.h>

#include "Logging.h"
#include "Texture.h"
#include "TextureBackend.h"

namespace fake
{
    namespace embree
    {
        enum class AddressMode { Wrap, Mirror, Clamp };

        enum class TexelType { RGBA8, RGBA32F, R8, R32F };

        // What a Texture::Reference's accessor points to
        struct Accessor
        {
            TexelType type = TexelType::RGBA32F;
            const void* texels = nullptr;
            int size[3] = { 1, 1, 1 };
            bool linear = false;
            AddressMode addressMode = AddressMode::Clamp;
            bool sRGB = false;
            bool valid = false;
        };

        static AddressMode toAddressMode(OWLTextureAddressMode mode)
        {
            if (mode == OWL_TEXTURE_WRAP)
                return AddressMode::Wrap;
            else if (mode == OWL_TEXTURE_CLAMP || mode == OWL_TEXTURE_BORDER)
                return AddressMode::Clamp;
            else
                return AddressMode::Mirror;
        }

        static AddressMode toAddressMode(cudaTextureAddressMode mode)
        {
            if (mode == cudaAddressModeWrap)
                return AddressMode::Wrap;
            else if (mode == cudaAddressModeMirror)
                return AddressMode::Mirror;
            else
                return AddressMode::Clamp; // clamp and border
        }

        //--- Sampling ------------------------------------

        inline float remap(float coord, int N, AddressMode mode)
        {
            switch (mode)
            {
            case AddressMode::Mirror:
            {
                float f = std::floor(coord);
                bool odd = ((int)f & 1) == 1;
                return odd ? (float)(N - 1) / (float)N - (coord - f) : coord - f;
            }

            case AddressMode::Wrap:
                return coord - std::floor(coord);

            case AddressMode::Clamp:
            default:
                return std::min(std::max(coord, 0.f), 1.f - 1.f / (float)N);
            }
        }

        // Visionaray filters with scalar math for 1-channel textures and
        // 1D weights, and with vector operators otherwise. With FP
        // contraction on (clang's default), only the scalar form becomes a
        // fused multiply-add; the vector operators do not. To return the
        // same values, the two forms are written out as such below.

        // Scalar: one expression, contracted like Visionaray's
        inline float lerpScalar(float a, float b, float x)
        {
            return (1.f - x) * a + x * b;
        }

        // Vector operators: separate statements, not contracted
        inline float lerpVector(float a, float b, float x)
        {
            float p = (1.f - x) * a;
            float q = x * b;
            return p + q;
        }

        inline float weightScalar(float c, float N, int lo)
        {
            return c * N - (float)lo;
        }

        inline float weightVector(float c, float N, int lo)
        {
            float p = c * N;
            return p - (float)lo;
        }

        template <int C>
        struct Texel
        {
            float v[C];
        };

        template <int C>
        inline Texel<C> lerp(const Texel<C>& a, const Texel<C>& b, float x)
        {
            Texel<C> r;
            for (int c = 0; c < C; ++c)
                r.v[c] = C == 1 ? lerpScalar(a.v[c], b.v[c], x) : lerpVector(a.v[c], b.v[c], x);
            return r;
        }

        // Raw texel values: 0..255 for 8-bit types
        template <typename T, int C>
        inline Texel<C> fetch(const Accessor& acc, std::size_t index)
        {
            const T* t = (const T*)acc.texels + index * C;
            Texel<C> r;
            for (int c = 0; c < C; ++c)
                r.v[c] = (float)t[c];
            return r;
        }

        // Filtered raw texel at normalized coordinates, Dim = 1, 2 or 3
        template <typename T, int C, int Dim>
        inline Texel<C> filter(const Accessor& acc, const float* coord)
        {
            int N[3] = { acc.size[0], Dim > 1 ? acc.size[1] : 1, Dim > 2 ? acc.size[2] : 1 };
            float Nf[3] = { (float)N[0], (float)N[1], (float)N[2] };

            auto index = [&](int x, int y, int z)
            {
                return (std::size_t)z * N[0] * N[1] + (std::size_t)y * N[0] + x;
            };

            if (!acc.linear)
            {
                int lo[3] = { 0, 0, 0 };
                for (int d = 0; d < Dim; ++d)
                    lo[d] = (int)(remap(coord[d], N[d], acc.addressMode) * Nf[d]);

                return fetch<T, C>(acc, index(lo[0], lo[1], lo[2]));
            }

            int lo[3] = { 0, 0, 0 }, hi[3] = { 0, 0, 0 };
            float w[3] = { 0.f, 0.f, 0.f };
            for (int d = 0; d < Dim; ++d)
            {
                float c1 = remap(coord[d] - 0.5f / Nf[d], N[d], acc.addressMode);
                float c2 = remap(coord[d] + 0.5f / Nf[d], N[d], acc.addressMode);
                lo[d] = std::min((int)(c1 * Nf[d]), N[d] - 1);
                hi[d] = std::min((int)(c2 * Nf[d]), N[d] - 1);
                w[d] = Dim == 1 ? weightScalar(c1, Nf[d], lo[d]) : weightVector(c1, Nf[d], lo[d]);
            }

            if (Dim == 1)
            {
                return lerp(fetch<T, C>(acc, index(lo[0], 0, 0)),
                            fetch<T, C>(acc, index(hi[0], 0, 0)), w[0]);
            }
            else if (Dim == 2)
            {
                Texel<C> p1 = lerp(fetch<T, C>(acc, index(lo[0], lo[1], 0)),
                                   fetch<T, C>(acc, index(hi[0], lo[1], 0)), w[0]);
                Texel<C> p2 = lerp(fetch<T, C>(acc, index(lo[0], hi[1], 0)),
                                   fetch<T, C>(acc, index(hi[0], hi[1], 0)), w[0]);
                return lerp(p1, p2, w[1]);
            }
            else
            {
                Texel<C> p1 = lerp(fetch<T, C>(acc, index(lo[0], lo[1], lo[2])),
                                   fetch<T, C>(acc, index(hi[0], lo[1], lo[2])), w[0]);
                Texel<C> p2 = lerp(fetch<T, C>(acc, index(lo[0], hi[1], lo[2])),
                                   fetch<T, C>(acc, index(hi[0], hi[1], lo[2])), w[0]);
                Texel<C> p3 = lerp(fetch<T, C>(acc, index(lo[0], lo[1], hi[2])),
                                   fetch<T, C>(acc, index(hi[0], lo[1], hi[2])), w[0]);
                Texel<C> p4 = lerp(fetch<T, C>(acc, index(lo[0], hi[1], hi[2])),
                                   fetch<T, C>(acc, index(hi[0], hi[1], hi[2])), w[0]);
                Texel<C> p12 = lerp(p1, p2, w[1]);
                Texel<C> p34 = lerp(p3, p4, w[1]);
                return lerp(p12, p34, w[2]);
            }
        }

        // Normalizes 8-bit values (after truncating filtered values back to
        // 8 bits) and applies the color space
        template <typename T, int C>
        inline Texel<C> finish(const Accessor& acc, Texel<C> t)
        {
            if (std::is_same<T, uint8_t>::value)
            {
                for (int c = 0; c < C; ++c)
                {
                    uint8_t u = (uint8_t)t.v[c];
                    t.v[c] = (float)((double)(float)u / 255.0);
                }
            }

            if (C == 4 && acc.sRGB)
            {
                for (int c = 0; c < 3; ++c)
                    t.v[c] = std::pow(t.v[c], 2.2f);
            }

            return t;
        }

        template <typename T, int C, int Dim>
        inline Texel<C> sample(const Accessor& acc, const float* coord)
        {
            return finish<T, C>(acc, filter<T, C, Dim>(acc, coord));
        }

        template <int Dim>
        inline void sample4(float4& result, const Accessor& acc, const float* coord)
        {
            Texel<4> t;
            if (acc.type == TexelType::RGBA8)
                t = sample<uint8_t, 4, Dim>(acc, coord);
            else
                t = sample<float, 4, Dim>(acc, coord);
            result = { t.v[0], t.v[1], t.v[2], t.v[3] };
        }

        //--- Storage -------------------------------------

        class TextureStorage : public fake::TextureStorage
        {
        public:
            const void* accessor() const override
            {
                return acc.valid ? &acc : nullptr;
            }

            std::vector<uint8_t> texels;
            Accessor acc;
        };

        static std::shared_ptr<TextureStorage> createStorage(
                OWLTexelFormat texelFormat, int dims, const uint32_t* size,
                const void* texels, OWLTextureFilterMode filterMode,
                OWLTextureAddressMode addressMode, OWLTextureColorSpace colorSpace)
        {
            auto storage = std::make_shared<TextureStorage>();
            Accessor& acc = storage->acc;

            std::size_t bytesPerTexel = 0;
            if (dims == 2 && texelFormat == OWL_TEXEL_FORMAT_RGBA8)
            {
                acc.type = TexelType::RGBA8;
                bytesPerTexel = 4;
            }
            else if (dims == 2 && texelFormat == OWL_TEXEL_FORMAT_RGBA32F)
            {
                acc.type = TexelType::RGBA32F;
                bytesPerTexel = 16;
            }
            else if (dims == 3 && texelFormat == OWL_TEXEL_FORMAT_R8)
            {
                acc.type = TexelType::R8;
                bytesPerTexel = 1;
            }
            else if (dims == 3 && texelFormat == OWL_TEXEL_FORMAT_R32F)
            {
                acc.type = TexelType::R32F;
                bytesPerTexel = 4;
            }
            else
            {
                return storage; // unsupported format, like the Visionaray backend
            }

            std::size_t numTexels = 1;
            for (int d = 0; d < dims; ++d)
            {
                acc.size[d] = (int)size[d];
                numTexels *= size[d];
            }

            // Like the Visionaray backend, assumes tightly packed texels
            // (the line pitch is ignored)
            storage->texels.resize(numTexels * bytesPerTexel);
            std::memcpy(storage->texels.data(), texels, storage->texels.size());

            acc.texels = storage->texels.data();
            acc.linear = filterMode != OWL_TEXTURE_NEAREST;
            acc.addressMode = toAddressMode(addressMode);
            acc.sRGB = colorSpace != OWL_COLOR_SPACE_LINEAR;
            acc.valid = true;

            return storage;
        }

        class ArrayStorage : public fake::ArrayStorage
        {
        public:
            ArrayStorage(unsigned numFloatChannels, size_t width, size_t height)
                : numChannels(numFloatChannels)
                , width(width)
                , texels(numFloatChannels * width * std::max<size_t>(height, 1))
            {
            }

            char* data() override
            {
                return (char*)texels.data();
            }

            const void* createAccessor(const cudaTextureDesc& desc) override
            {
                accessors.emplace_back(new Accessor);
                Accessor& acc = *accessors.back();

                if (numChannels != 4)
                {
                    FAKE_LOG(fake::logging::Level::Error)
                            << "Embree backend: texture objects only support float4 arrays, "
                            << "this one samples as 0";
                    return &acc; // not valid: samples as 0
                }

                // Like the Visionaray backend: viewed as a 1D float4 texture,
                // coordinates are always normalized
                acc.type = TexelType::RGBA32F;
                acc.texels = texels.data();
                acc.size[0] = (int)width;
                acc.linear = desc.filterMode != cudaFilterModePoint;
                acc.addressMode = toAddressMode(desc.addressMode[0]);
                acc.sRGB = desc.sRGB != 0;
                acc.valid = true;

                return &acc;
            }

        private:
            unsigned numChannels;
            size_t width;
            std::vector<float> texels;
            std::vector<std::unique_ptr<Accessor>> accessors;
        };

        // The accessor of a texture object, nullptr if it cannot be sampled
        inline const Accessor* getAccessor(cudaTextureObject_t obj)
        {
            const Texture::Reference* texture = (const Texture::Reference*)obj;

            if (texture == nullptr || texture->accessor == nullptr)
                return nullptr;

            const Accessor* acc = (const Accessor*)texture->accessor;
            return acc->valid ? acc : nullptr;
        }
    } // embree

    //--- Backend interface (TextureBackend.h) ------------

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat         texelFormat,
            uint32_t               size_x,
            uint32_t               size_y,
            const void            *texels,
            OWLTextureFilterMode   filterMode,
            OWLTextureAddressMode  addressMode,
            OWLTextureColorSpace   colorSpace,
            uint32_t               /*linePitchInBytes*/)
    {
        uint32_t size[2] = { size_x, size_y };
        return embree::createStorage(texelFormat, 2, size, texels,
                                     filterMode, addressMode, colorSpace);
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
            uint32_t               /*linePitchInBytes*/)
    {
        uint32_t size[3] = { size_x, size_y, size_z };
        return embree::createStorage(texelFormat, 3, size, texels,
                                     filterMode, addressMode, colorSpace);
    }

    std::unique_ptr<ArrayStorage> createArrayStorage(
            unsigned numFloatChannels,
            size_t   width,
            size_t   height)
    {
        if (numFloatChannels < 1 || numFloatChannels > 4)
            return nullptr;

        return std::make_unique<embree::ArrayStorage>(numFloatChannels, width, height);
    }

    void sampleTexture1D(float4& result, cudaTextureObject_t obj, float tcx)
    {
        const embree::Accessor* acc = embree::getAccessor(obj);

        if (acc == nullptr || (acc->type != embree::TexelType::RGBA8 && acc->type != embree::TexelType::RGBA32F))
        {
            result = { 0.f, 0.f, 0.f, 0.f };
            return;
        }

        float coord[1] = { tcx };
        embree::sample4<1>(result, *acc, coord);
    }

    void sampleTexture2D(float4& result, cudaTextureObject_t obj, float tcx, float tcy)
    {
        const embree::Accessor* acc = embree::getAccessor(obj);

        if (acc == nullptr || (acc->type != embree::TexelType::RGBA8 && acc->type != embree::TexelType::RGBA32F))
        {
            result = { 0.f, 0.f, 0.f, 0.f };
            return;
        }

        float coord[2] = { tcx, tcy };
        embree::sample4<2>(result, *acc, coord);
    }

    void sampleTexture3D(float& result, cudaTextureObject_t obj, float tcx, float tcy, float tcz)
    {
        const embree::Accessor* acc = embree::getAccessor(obj);

        float coord[3] = { tcx, tcy, tcz };

        if (acc != nullptr && acc->type == embree::TexelType::R8)
            result = embree::sample<uint8_t, 1, 3>(*acc, coord).v[0];
        else if (acc != nullptr && acc->type == embree::TexelType::R32F)
            result = embree::sample<float, 1, 3>(*acc, coord).v[0];
        else
            result = 0.f;
    }

} // fake
