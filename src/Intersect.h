// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Program.h"

namespace fake
{
    class Intersect : public Program
    {
    public:
        std::string entryPointPrefix();

        int rayType = 0;

        // Symbo to obtain result from intersection program call
    };
} // fake
