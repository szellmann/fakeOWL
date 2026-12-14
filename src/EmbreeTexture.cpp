// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Embree backend textures: placeholder until the backend has its own
// sampler. Textures can be created but sample as 0.

#include <memory>

#include <fake/cuda.h>

#include "Logging.h"
#include "Texture.h"
#include "TextureBackend.h"

namespace fake
{
    namespace embree
    {
        class TextureStorage : public fake::TextureStorage
        {
        public:
            const void* accessor() const override
            {
                return nullptr;
            }
        };

        static void reportNotSupported()
        {
            static bool reported = false;
            if (!reported)
            {
                FAKE_LOG(fake::logging::Level::Error)
                        << "Embree backend: textures not supported yet, they sample as 0";
                reported = true;
            }
        }
    } // embree

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat, uint32_t, uint32_t, const void*,
            OWLTextureFilterMode, OWLTextureAddressMode, OWLTextureColorSpace,
            uint32_t)
    {
        embree::reportNotSupported();
        return std::make_shared<embree::TextureStorage>();
    }

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat, uint32_t, uint32_t, uint32_t, const void*,
            OWLTextureFilterMode, OWLTextureAddressMode, OWLTextureColorSpace,
            uint32_t)
    {
        embree::reportNotSupported();
        return std::make_shared<embree::TextureStorage>();
    }

    std::unique_ptr<ArrayStorage> createArrayStorage(unsigned, size_t, size_t)
    {
        embree::reportNotSupported();
        return nullptr; // cudaMallocArray() reports cudaErrorInvalidValue
    }

    void sampleTexture1D(float4& result, cudaTextureObject_t, float)
    {
        result = { 0.f, 0.f, 0.f, 0.f };
    }

    void sampleTexture2D(float4& result, cudaTextureObject_t, float, float)
    {
        result = { 0.f, 0.f, 0.f, 0.f };
    }

    void sampleTexture3D(float& result, cudaTextureObject_t, float, float, float)
    {
        result = 0.f;
    }

} // fake
