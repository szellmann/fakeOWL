// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include <owl/owl.h>
#include <fake/owl.h>

namespace fake
{
    struct Module;

    //--- Traversable -------------------------------------

    struct Traversable
    {
        TraversableHandle handle;
        const void* accessor = nullptr;
    };

    TraversableHandle registerTraversable(Traversable traversable);

    Traversable& getTraversable(TraversableHandle handle);

    void traversablesSetCurrentModule(Module* module);

    Traversable* getTraversableList();

    std::size_t getNumTraversables();

} // fake
