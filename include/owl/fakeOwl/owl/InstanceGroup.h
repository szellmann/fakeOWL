// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Stands in for OWL's internal owl/InstanceGroup.h, which some OWL
// applications include for its default build flags

#pragma once

#include <optix.h>
#include <owl/owl_host.h>

namespace owl
{
    struct InstanceGroup
    {
        // (fakeOwl ignores build flags)
        constexpr static unsigned int defaultBuildFlags
            = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    };
}
