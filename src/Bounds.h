// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <owl/common/math/box.h>

#include "Program.h"

namespace fake
{
    class Bounds : public Program
    {
    public:
        std::string entryPointPrefix();

        // OWL's name for the kernel that calls the bounds program for all
        // primitives: device code with an own macro for bounds programs may
        // only export this one
        static constexpr const char* KernelPrefix = "__boundsFuncKernel__";

        // CPU backends: calls the program (or its kernel, for one primitive)
        void call(const void* geomData, owl::common::box3f& bounds, int primID) const;

        bool isKernel = false;
    };
} // fake
