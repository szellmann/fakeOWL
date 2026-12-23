// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A texture in memory and its sampling, as CUDA defines it: textures of CUDA
// arrays on the CPU backends, and all textures of the WebGPU backend, whose
// device runtime samples them (WebGPUDevice.cpp).

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace fake
{
    // Texel channels: normalized integers, and floats
    enum TexelFormat : uint32_t { TfUnorm8, TfSnorm8, TfUnorm16, TfSnorm16, TfHalf, TfFloat };

    inline unsigned texelFormatSize(uint32_t format)
    {
        return format <= TfSnorm8 ? 1 : format <= TfHalf ? 2 : 4;
    }

    // What the texture registry's accessors point to
    struct TextureDesc
    {
        uint32_t format;   // TexelFormat
        uint32_t channels; // 1 to 4
        uint32_t dims;     // 1, 2 or 3
        uint32_t size[3];
        uint32_t rowPitch; // in bytes
        uint32_t linear;   // filter mode
        uint32_t normalized;
        uint32_t srgb;     // (of 8 bit texels)
        uint32_t addressMode[3]; // cudaTextureAddressMode
        float borderColor[4];
        const uint8_t* texels;
    };

    namespace sampler
    {
        // cudaTextureAddressMode
        enum { AddressWrap = 0, AddressClamp = 1, AddressMirror = 2, AddressBorder = 3 };

        inline float srgbToLinear(float c)
        {
            return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
        }

        inline float halfToFloat(uint32_t h)
        {
            uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
            float f;
            if (exp == 0)
            {
                f = float(man) * (1.f / 16777216.f);
                return sign != 0 ? -f : f;
            }
            uint32_t bits = sign | ((exp == 0x1f ? 0xffu : exp + 112) << 23) | (man << 13);
            memcpy(&f, &bits, sizeof(f));
            return f;
        }

        // Texel i of a dimension of n texels; -1: border
        inline int texelIndex(int i, int n, unsigned mode, bool normalized)
        {
            if (!normalized && mode != AddressBorder)
                mode = AddressClamp;
            switch (mode)
            {
            case AddressWrap:
                i %= n;
                return i < 0 ? i + n : i;
            case AddressMirror:
            {
                int p = i % (2 * n);
                if (p < 0)
                    p += 2 * n;
                return p < n ? p : 2 * n - 1 - p;
            }
            case AddressBorder:
                return i < 0 || i >= n ? -1 : i;
            default:
                return i < 0 ? 0 : i >= n ? n - 1 : i;
            }
        }

        // c += w * texel
        inline void addTexel(const TextureDesc& t, int x, int y, int z, float w, float* c)
        {
            if (x < 0 || y < 0 || z < 0)
            {
                for (int i = 0; i < 4; ++i)
                    c[i] += w * t.borderColor[i];
                return;
            }
            const uint8_t* p = t.texels + (size_t(z) * t.size[1] + size_t(y)) * t.rowPitch;
            const uint32_t n = t.channels;
            const uint32_t format = t.format;
            float v[4] = { 0.f, 0.f, 0.f, 1.f };
            for (uint32_t i = 0; i < 4 && i < n; ++i)
            {
                size_t j = size_t(x) * n + i;
                if (format == TfFloat)
                    v[i] = ((const float*)p)[j];
                else if (format == TfUnorm8)
                {
                    v[i] = float(p[j]) / 255.f;
                    if (t.srgb != 0 && i < 3)
                        v[i] = srgbToLinear(v[i]);
                }
                else if (format == TfUnorm16)
                    v[i] = float(((const uint16_t*)p)[j]) / 65535.f;
                else if (format == TfHalf)
                    v[i] = halfToFloat(((const uint16_t*)p)[j]);
                else
                {
                    float f = format == TfSnorm8 ? float(((const int8_t*)p)[j]) / 127.f
                                                 : float(((const int16_t*)p)[j]) / 32767.f;
                    v[i] = f < -1.f ? -1.f : f;
                }
            }
            for (int i = 0; i < 4; ++i)
                c[i] += w * v[i];
        }
    } // sampler

    // result: 4 floats
    inline void sampleTexture(const TextureDesc* t, float tcx, float tcy, float tcz, float* result)
    {
        float v[4] = { 0.f, 0.f, 0.f, 0.f };
        if (t != nullptr && t->texels != nullptr)
        {
            float tc[3] = { tcx, t->dims >= 2 ? tcy : 0.5f, t->dims >= 3 ? tcz : 0.5f };
            bool normalized = t->normalized != 0;
            int i0[3], i1[3];
            float f[3];
            for (int d = 0; d < 3; ++d)
            {
                int n = int(t->size[d] > 0 ? t->size[d] : 1);
                float x = normalized ? tc[d] * float(n) : tc[d];
                if (t->linear && d < int(t->dims))
                {
                    x -= 0.5f;
                    float fl = floorf(x);
                    f[d] = x - fl;
                    i0[d] = sampler::texelIndex(int(fl), n, t->addressMode[d], normalized);
                    i1[d] = sampler::texelIndex(int(fl) + 1, n, t->addressMode[d], normalized);
                }
                else
                {
                    f[d] = 0.f;
                    i0[d] = i1[d] = d < int(t->dims)
                            ? sampler::texelIndex(int(floorf(x)), n, t->addressMode[d], normalized) : 0;
                }
            }
            if (!t->linear)
                sampler::addTexel(*t, i0[0], i0[1], i0[2], 1.f, v);
            else
            {
                for (int k = 0; k < 8; ++k)
                {
                    float w = 1.f;
                    int idx[3];
                    for (int d = 0; d < 3; ++d)
                    {
                        bool hi = (k >> d) & 1;
                        w *= hi ? f[d] : 1.f - f[d];
                        idx[d] = hi ? i1[d] : i0[d];
                    }
                    if (w != 0.f)
                        sampler::addTexel(*t, idx[0], idx[1], idx[2], w, v);
                }
            }
        }
        for (int i = 0; i < 4; ++i)
            result[i] = v[i];
    }
} // fake
