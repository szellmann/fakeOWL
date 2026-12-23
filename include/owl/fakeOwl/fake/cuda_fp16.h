// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// CUDA's 16 bit floats, for storage: arithmetic converts to float

#pragma once

#include <string.h>

#include "cuda.h"

namespace fake
{
#if defined(FAKE_OWL_DEVICE_IR) && !defined(__wasm32__)
    // Metal: the GPU's (the code below makes programs with many
    // conversions take the shader compiler very long)
    inline float halfBitsToFloat(unsigned short h)
    {
        _Float16 f;
        memcpy(&f, &h, sizeof(f));
        return f;
    }

    inline unsigned short floatToHalfBits(float f)
    {
        _Float16 h = _Float16(f);
        unsigned short bits;
        memcpy(&bits, &h, sizeof(bits));
        return bits;
    }
#else
    __host__ __device__
    inline float halfBitsToFloat(unsigned short h)
    {
        unsigned sign = unsigned(h & 0x8000) << 16;
        unsigned exp = (h >> 10) & 0x1f;
        unsigned man = h & 0x3ff;
        unsigned bits;
        if (exp == 0x1f)
            bits = sign | 0x7f800000 | (man << 13); // infinity, NaN
        else if (exp != 0)
            bits = sign | ((exp + 112) << 23) | (man << 13);
        else
        {
            float f = float(man) * (1.f / 16777216.f); // zero, denormal: man * 2^-24
            memcpy(&bits, &f, sizeof(bits));
            bits |= sign;
        }
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }

    // Rounds to nearest, ties to even
    __host__ __device__
    inline unsigned short floatToHalfBits(float f)
    {
        unsigned bits;
        memcpy(&bits, &f, sizeof(bits));
        unsigned sign = (bits >> 16) & 0x8000;
        unsigned mag = bits & 0x7fffffff;
        if (mag > 0x7f800000)
            return (unsigned short)(sign | 0x7e00); // NaN
        if (mag >= 0x477ff000)
            return (unsigned short)(sign | 0x7c00); // rounds to infinity
        unsigned man, shift;
        if (mag >= 0x38800000)
        {
            man = mag - 0x38000000; // (exponent rebased, carries into it)
            shift = 13;
        }
        else
        {
            // Denormal: man * 2^-24
            if (mag < 0x33000000)
                return (unsigned short)sign;
            man = (mag & 0x7fffff) | 0x800000;
            shift = 126 - (mag >> 23);
        }
        unsigned h = man >> shift;
        unsigned rest = man & ((1u << shift) - 1);
        unsigned half = 1u << (shift - 1);
        if (rest > half || (rest == half && (h & 1)))
            ++h;
        return (unsigned short)(sign | h);
    }
#endif
}

struct __half
{
    unsigned short __x;

    __half() = default;
    __host__ __device__ __half(float f) : __x(fake::floatToHalfBits(f)) {}
    __host__ __device__ __half(double d) : __x(fake::floatToHalfBits(float(d))) {}
    __host__ __device__ __half(int i) : __x(fake::floatToHalfBits(float(i))) {}
    __host__ __device__ operator float() const { return fake::halfBitsToFloat(__x); }
    __host__ __device__ __half& operator=(float f) { __x = fake::floatToHalfBits(f); return *this; }
};

typedef __half half;

struct __half2
{
    __half x, y;
};

typedef __half2 half2;

__host__ __device__ inline float __half2float(__half h) { return h; }
__host__ __device__ inline __half __float2half(float f) { return __half(f); }
