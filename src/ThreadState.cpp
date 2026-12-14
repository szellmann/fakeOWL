// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <fake/owl.h>

namespace fake
{
#ifdef _WIN32
    static thread_local ThreadState threadStateStorage = {};

    ThreadState* getThreadState()
    {
        return &threadStateStorage;
    }
#else
    __thread ThreadState threadStateStorage = {};
#endif
} // fake
