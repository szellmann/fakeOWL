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


