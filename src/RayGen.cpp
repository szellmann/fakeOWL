// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "BackendParallel.h" // keep on top!

#include <cstring>

#include "Context.h"
#include "Logging.h"
#ifdef FAKE_OWL_BACKEND_METAL
#include "Metal.h"
#endif
#ifdef FAKE_OWL_BACKEND_WEBGPU
#include "WebGPU.h"
#endif
#include "Module.h"
#include "Params.h"
#include "ProgramCalls.h"
#include "RayGen.h"
#include "Trace.h"

void* optixLaunchParams;

namespace fake
{
    RayGen::RayGen(std::size_t sizeOfVarStruct, const OWLVarDecl* vars, int numVars)
        : VarDecl(sizeOfVarStruct, vars, numVars)
    {
    }

    void RayGen::launch(int dims, Params* params)
    {
        FAKE_LOG_DBG << "Launching ray gen program with params: " << name << " (dims=" << dims << ')';

        if (module == nullptr || module->handle == nullptr)
        {
            FAKE_LOG(fake::logging::Level::Error) << "Cannot launch ray gen program: " << name
                                                  << " - its module could not be loaded (see the errors above)";
            return;
        }
        if (!isValid())
        {
            FAKE_LOG(fake::logging::Level::Error) << "Cannot launch ray gen program: " << name << " - forgot to call buildPrograms()?!";;
            return;
        }

#ifdef FAKE_OWL_BACKEND_METAL
        metal::launch(module, this, dims, 1, params);
        return;
#endif
#ifdef FAKE_OWL_BACKEND_WEBGPU
        webgpu::launch(module, this, dims, 1, params);
        return;
#endif

        if (params != nullptr)
        {
            void* optixLaunchParams;
            optixLaunchParams = (void*)module->optixLaunchParamsSym;
            std::memcpy(optixLaunchParams, params->dataPtr, params->sizeOfVarStruct);
        }

        // Update all traversables to have a pointer to the current module!
        traversablesSetCurrentModule(module);

        context->executor->for_each(0, dims,
            [=](int i)
            {
                void (*entryPoint)();
                entryPoint = (void (*)())entryPointSym;

                fake::ThreadState& ts = fake::threadState();

                fake::ProgramState* state
                        = fake::detail::pushProgramState(ts, fake::PtRayGen);
                state->sbtPointer = this->dataPtr;

                ts.launchDims[0] = dims;
                ts.launchDims[1] = 1;
                ts.launchDims[2] = 1;

                ts.launchIndex[0] = i;
                ts.launchIndex[1] = 0;
                ts.launchIndex[2] = 0;

                entryPoint();

                fake::detail::popProgramState(ts);
            }
            );

        FAKE_LOG_DBG << "Success!";
    }

    void RayGen::launch(int w, int h, Params* params)
    {
        FAKE_LOG_DBG << "Launching ray gen program with params: " << name << " (w=" << w << ",h=" << h << ')';

        if (module == nullptr || module->handle == nullptr)
        {
            FAKE_LOG(fake::logging::Level::Error) << "Cannot launch ray gen program: " << name
                                                  << " - its module could not be loaded (see the errors above)";
            return;
        }
        if (!isValid())
        {
            FAKE_LOG(fake::logging::Level::Error) << "Cannot launch ray gen program: " << name << " - forgot to call buildPrograms()?!";;
            return;
        }

#ifdef FAKE_OWL_BACKEND_METAL
        metal::launch(module, this, w, h, params);
        return;
#endif
#ifdef FAKE_OWL_BACKEND_WEBGPU
        webgpu::launch(module, this, w, h, params);
        return;
#endif

        if (params != nullptr)
        {
            //void* optixLaunchParams;
            optixLaunchParams = (void*)module->optixLaunchParamsSym;
            std::memcpy(optixLaunchParams, params->dataPtr, params->sizeOfVarStruct);
        }

        // Update all traversables to have a pointer to the current module!
        traversablesSetCurrentModule(module);

        context->executor->for_each(0, w, 0, h,
            [=](int x, int y)
            {
                void (*entryPoint)();
                entryPoint = (void (*)())entryPointSym;

                fake::ThreadState& ts = fake::threadState();

                fake::ProgramState* state
                        = fake::detail::pushProgramState(ts, fake::PtRayGen);
                state->sbtPointer = this->dataPtr;

                ts.launchDims[0] = w;
                ts.launchDims[1] = h;
                ts.launchDims[2] = 1;

                ts.launchIndex[0] = x;
                ts.launchIndex[1] = y;
                ts.launchIndex[2] = 0;

                entryPoint();

                fake::detail::popProgramState(ts);
            }
            );

        FAKE_LOG_DBG << "Success!";
    }

    std::string RayGen::entryPointPrefix()
    {
        return "__raygen__";
    }
} // fake
