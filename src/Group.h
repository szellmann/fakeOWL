// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <fake/owl.h>

#include "Accel.h"
#include "Resource.h"

namespace fake
{
    struct Group : ContextResource
    {
        virtual ~Group();

        virtual void buildAccel() = 0;
        virtual void refitAccel() = 0;

        virtual Accel::SP getAccel() = 0;

        TraversableHandle traversableHandle = { nullptr, nullptr, uint64_t(-1) };

        std::vector<Group*> parents;
    };

} // fake
