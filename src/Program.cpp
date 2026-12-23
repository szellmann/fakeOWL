// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <sstream>

#ifdef _MSC_VER
#include "dlfcn_win32_compat.h"
#else
#include <dlfcn.h>
#endif

#include "Bounds.h"
#include "Logging.h"
#ifdef FAKE_OWL_BACKEND_METAL
#include "Metal.h"
#endif
#ifdef FAKE_OWL_BACKEND_WEBGPU
#include "WebGPU.h"
#endif
#include "Module.h"
#include "Program.h"

namespace fake
{
    Program::~Program()
    {
    }

    void Program::build()
    {
        FAKE_LOG_DBG << "Building program: " << name;
        std::stringstream str;
        str << entryPointPrefix() << name;
        std::string s = str.str();
        FAKE_LOG_DBG << "Qualified name of program: " << s;

#ifdef FAKE_OWL_BACKEND_METAL
        // Programs are called by id on the GPU (a module without the
        // program ignores the id)
        entryPointSym = module->handle != nullptr ? (void*)uintptr_t(metal::programId(s)) : nullptr;
#elif defined(FAKE_OWL_BACKEND_WEBGPU)
        // Programs are called by id on the GPU, as with Metal
        entryPointSym = module->handle != nullptr ? (void*)uintptr_t(webgpu::programId(s)) : nullptr;
#else
        entryPointSym = dlsym(module->handle, s.c_str());
        if (entryPointSym == nullptr && type == PtBounds)
        {
            entryPointSym = dlsym(module->handle, (Bounds::KernelPrefix + name).c_str());
            ((Bounds*)this)->isKernel = entryPointSym != nullptr;
        }
#endif

        if (entryPointSym != nullptr)
            FAKE_LOG_DBG << "Success!";
        else
            FAKE_LOG(fake::logging::Level::Error) << "Could not create program: " << s;
    }

    bool Program::isValid() const
    {
        return entryPointSym != nullptr;
    }
} // fake
