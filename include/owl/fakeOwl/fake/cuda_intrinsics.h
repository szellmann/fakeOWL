// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string.h>

__device__
inline float __int_as_float(int i)
{
    float f;
    memcpy(&f, &i, sizeof(f));
    return f;
}

__device__
inline int __float_as_int(float f)
{
    int i;
    memcpy(&i, &f, sizeof(i));
    return i;
}

__device__
inline float __uint_as_float(unsigned int u)
{
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__device__
inline unsigned int __float_as_uint(float f)
{
    unsigned int u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

__device__
inline long long __double_as_longlong(double d)
{
    long long ll;
    memcpy(&ll, &d, sizeof(ll));
    return ll;
}

__device__
inline double __longlong_as_double(long long ll)
{
    double d;
    memcpy(&d, &ll, sizeof(d));
    return d;
}

// Conversions with a rounding mode (rd: down, ru: up, rz: to zero, rn: nearest)

namespace fake
{
    // The float next to f, towards +infinity (up) or -infinity
    __device__
    inline float nextFloat(float f, bool up)
    {
        int i = __float_as_int(f);
        if (f != f || i == (up ? 0x7f800000 : int(0xff800000)))
            return f;
        if (f == 0.f)
            return __int_as_float(up ? 1 : int(0x80000001));
        return __int_as_float((f > 0.f) == up ? i + 1 : i - 1);
    }

    template <typename T>
    __device__
    inline float toFloatDown(T v)
    {
        float f = (float)v;
        return (double)f > (double)v ? nextFloat(f, false) : f;
    }

    template <typename T>
    __device__
    inline float toFloatUp(T v)
    {
        float f = (float)v;
        return (double)f < (double)v ? nextFloat(f, true) : f;
    }
}

#define FAKE_CUDA_CONVERT(name, T)                                                                  \
    __device__ inline float __##name##2float_rd(T v) { return fake::toFloatDown(v); }               \
    __device__ inline float __##name##2float_ru(T v) { return fake::toFloatUp(v); }                 \
    __device__ inline float __##name##2float_rz(T v) { return v < 0 ? fake::toFloatUp(v) : fake::toFloatDown(v); } \
    __device__ inline float __##name##2float_rn(T v) { return (float)v; }
FAKE_CUDA_CONVERT(int, int)
FAKE_CUDA_CONVERT(uint, unsigned int)
FAKE_CUDA_CONVERT(ll, long long)
FAKE_CUDA_CONVERT(ull, unsigned long long)
FAKE_CUDA_CONVERT(double, double)
#undef FAKE_CUDA_CONVERT
