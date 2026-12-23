// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Device kernels: modules made of .cu files' device code, and launches of
// kernels by name (see launchDeviceKernel() in fake/cuda.h)

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include "dlfcn_win32_compat.h"
#else
#include <cxxabi.h>
#include <dlfcn.h>
#endif

#include <fake/cuda.h>

#include "Logging.h"
#ifdef FAKE_OWL_BACKEND_METAL
#include "Metal.h"
#endif
#ifdef FAKE_OWL_BACKEND_WEBGPU
#include "WebGPU.h"
#endif

namespace fake
{
    namespace
    {
        struct KernelModule
        {
            const FakeOwlKernelModule* desc;
            void* handle = nullptr; // the shared library, once a kernel is looked up
        };

        struct Kernel
        {
            const FakeOwlKernelModule* module;
            const char* symbol;
            void* function = nullptr; // CPU backends (GPU backends: null)
        };

        struct Registry
        {
            std::mutex mutex;
            std::vector<KernelModule> modules;
            std::vector<std::unique_ptr<Kernel>> kernels;
        };

        // (host code registers its modules during static initialization)
        Registry& registry()
        {
            static Registry r;
            return r;
        }

        // The name of the type fake::KernelTag<&kernel>, demangled:
        // "fake::KernelTag<&(void ns::kernel<int>(int))>" -> "void ns::kernel<int>(int)"
        std::string kernelName(const char* typeName)
        {
#ifdef _MSC_VER
            std::string s(typeName); // (MSVC's are not mangled)
#else
            int status = 0;
            char* demangled = abi::__cxa_demangle(typeName, nullptr, nullptr, &status);
            std::string s(demangled != nullptr ? demangled : typeName);
            free(demangled);
#endif

            size_t first = s.find("<&");
            size_t last = s.rfind('>');
            if (first == std::string::npos || last == std::string::npos || last < first)
                return s;
            s = s.substr(first + 2, last - first - 2);
            while (!s.empty() && s.back() == ' ')
                s.pop_back();
            if (s.size() > 2 && s.front() == '(' && s.back() == ')')
                s = s.substr(1, s.size() - 2);
            return s;
        }

        // Compares names regardless of spaces, in which demanglers differ
        // ("> >", "float const*"). GPU backends' kernels are named by their
        // entry points, void fake::KernelEntry<&kernel, ...>::...
        bool matches(const char* demangled, const std::string& name)
        {
            const char* a = demangled;
            const char* b = name.c_str();
            if (const char* entry = strstr(a, "KernelEntry<&"))
            {
                a = entry + strlen("KernelEntry<&");
                if (*a == '(')
                    ++a;
                while (*b != '\0')
                {
                    while (*a == ' ') ++a;
                    while (*b == ' ') ++b;
                    if (*a != *b)
                        return false;
                    if (*b != '\0')
                    {
                        ++a;
                        ++b;
                    }
                }
                while (*a == ' ') ++a;
                return *a == ')' || *a == ',' || *a == '>';
            }
            while (true)
            {
                while (*a == ' ') ++a;
                while (*b == ' ') ++b;
                if (*a != *b)
                    return false;
                if (*a == '\0')
                    return true;
                ++a;
                ++b;
            }
        }
    }
} // fake

using namespace fake;

extern "C" int fakeOwlRegisterKernels(const FakeOwlKernelModule* module)
{
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.modules.push_back({ module });
    return 1;
}

extern "C" const void* fakeOwlFindKernel(const char* typeName)
{
    std::string name = kernelName(typeName);

    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    for (KernelModule& m : r.modules)
    {
        for (int i = 0; i < m.desc->numKernels; ++i)
        {
            const FakeOwlKernelName& k = m.desc->kernels[i];
            if (!matches(k.demangled, name))
                continue;

            auto kernel = std::make_unique<Kernel>();
            kernel->module = m.desc;
            kernel->symbol = k.symbol;
#if !defined(FAKE_OWL_BACKEND_WEBGPU) && !defined(FAKE_OWL_BACKEND_METAL)
            if (m.handle == nullptr)
                m.handle = dlopen(m.desc->code, RTLD_LAZY | RTLD_LOCAL);
            if (m.handle != nullptr)
                kernel->function = dlsym(m.handle, k.symbol);
            if (kernel->function == nullptr)
            {
                FAKE_LOG(fake::logging::Level::Error) << "Could not load kernel " << name << ": " << dlerror();
                return nullptr;
            }
#endif
            FAKE_LOG_DBG << "Found kernel " << name;
            r.kernels.push_back(std::move(kernel));
            return r.kernels.back().get();
        }
    }

    FAKE_LOG(fake::logging::Level::Error) << "No device code for kernel " << name;
    return nullptr;
}

extern "C" const void* fakeOwlKernelFunction(const void* kernel)
{
    return ((const Kernel*)kernel)->function;
}

extern "C" void fakeOwlLaunchKernel(const void* kernel, const unsigned* grid, const unsigned* block,
                                    const void* args, unsigned size)
{
#if defined(FAKE_OWL_BACKEND_METAL)
    const Kernel* k = (const Kernel*)kernel;
    metal::launchKernel(k->module->code, k->symbol, grid, block, args, size);
#elif defined(FAKE_OWL_BACKEND_WEBGPU)
    const Kernel* k = (const Kernel*)kernel;
    webgpu::launchKernel(k->module->code, k->symbol, grid, block, args, size);
#else
    (void)kernel; (void)grid; (void)block; (void)args; (void)size;
#endif
}
