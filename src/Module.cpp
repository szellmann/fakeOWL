// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#ifdef _MSC_VER
#include "dlfcn_win32_compat.h"
#else
#include <dlfcn.h>
#endif

#include "AnyHit.h"
#include "Bounds.h"
#include "ClosestHit.h"
#include "Intersect.h"
#include "Logging.h"
#ifdef FAKE_OWL_BACKEND_METAL
#include "Metal.h"
#endif
#ifdef FAKE_OWL_BACKEND_WEBGPU
#include "WebGPU.h"
#endif
#include "Miss.h"
#include "Module.h"
#include "RayGen.h"

namespace fake
{
    Module::Module(const char* lib)
    {
        FAKE_LOG_DBG << "Creating module from library: " << lib;
#ifdef FAKE_OWL_BACKEND_METAL
        handle = metal::loadModule(lib);
        return;
#endif
#ifdef FAKE_OWL_BACKEND_WEBGPU
        // lib: the module's WGSL (see fake_owl_compile_and_embed)
        handle = webgpu::loadModule(lib);
        return;
#endif
        handle = dlopen(lib, RTLD_NOW);
        if (handle != nullptr)
            FAKE_LOG_DBG << "Success!";
        else
        {
            FAKE_LOG(fake::logging::Level::Error) << "Could not create module from library: " << lib;
            return;
        }

        using get_optixLaunchParams_t = void* (*)();
        get_optixLaunchParams_t get_optixLaunchParams = (get_optixLaunchParams_t)dlsym(handle, "get_optixLaunchParams");
        if (get_optixLaunchParams)
        {
            optixLaunchParamsSym = get_optixLaunchParams();
        }
        else
        {
            optixLaunchParamsSym = dlsym(handle, "optixLaunchParams");
        }

        if (optixLaunchParamsSym != nullptr)
        {
            FAKE_LOG_DBG << "Module has optixLaunchParams";
        }
    }

    Module::~Module()
    {
        FAKE_LOG_DBG << "Releasing module";

        // Destroy all programs associated with this module
        for (size_t i = 0; i < programEntries.size(); ++i)
        {
            Program* program = (Program*)GetManagedResource(programEntries[i].handle);
            FAKE_LOG_DBG << "Releasing program (type " << program->type << "): " << program->name;
            delete program;
            UnregisterManagedResource(programEntries[i].handle);
        }

#if defined(FAKE_OWL_BACKEND_METAL)
        metal::releaseModule(handle);
#elif defined(FAKE_OWL_BACKEND_WEBGPU)
        webgpu::releaseModule(handle);
#else
        dlclose(handle);
#endif
    }

    void Module::buildPrograms()
    {
        for (size_t i = 0; i < programEntries.size(); ++i)
        {
            Program* program = (Program*)GetManagedResource(programEntries[i].handle);
            FAKE_LOG_DBG << "Building program (type " << program->type << "): " << program->name;
            program->build();
        }
    }

    Program* Module::createProgram(Program::Type pt, const char* name,
                                   std::size_t sizeOfVarStruct,
                                   const OWLVarDecl* vars,
                                   int numVars)
    {
        FAKE_LOG_DBG << "Creating program (type " << pt << "): " << name;

        Program* program = nullptr;

        if (pt == Program::PtBounds)
            program = new Bounds;
        if (pt == Program::PtAnyHit)
        {
            program = new AnyHit;
        }
        else if (pt == Program::PtClosestHit)
        {
            program = new ClosestHit;
        }
        else if (pt == Program::PtMiss)
        {
            program = new Miss(sizeOfVarStruct, vars, numVars);
            Miss* missProg = (Miss*)program;

            // This is rayType order
            miss.push_back(missProg);
        }
        else if (pt == Program::PtIntersect)
        {
            program = new Intersect;
        }
        else if (pt == Program::PtRayGen)
        {
            program = new RayGen(sizeOfVarStruct, vars, numVars);
        }

        if (program != nullptr)
        {
            program->resourceHandle = RegisterManagedResource((ManagedResource)program);
            program->setContext(context);
            program->module = this;
            program->type = pt;
            program->name = name;
            programEntries.push_back({pt, program->resourceHandle});

            FAKE_LOG_DBG << "Success!";
        }
        else
            FAKE_LOG(fake::logging::Level::Error) << "Unsuccessful!";

        return program;
    }

    void Module::releaseProgram(Program* program)
    {
        FAKE_LOG_DBG << "Releasing program (type " << program->type << "): " << program->name;

        programEntries.erase(std::remove_if(programEntries.begin(),
                                            programEntries.end(),
                                            [program](ProgramEntry ent)
                                            { return ent.type == program->type
                                                  && ent.handle == program->resourceHandle; }),
                             programEntries.end());
        UnregisterManagedResource(program->resourceHandle);
        delete program;
    }

    void Module::setMissProg(int rayType, Miss* missProg)
    {
        if (rayType >= miss.size())
        {
            // As miss progs are set in some of the original examples
            // before the ray type count was set (if ever), be
            // robust towards that (but issue a warning)
            FAKE_LOG(fake::logging::Level::Warning) << "rayType " << rayType
                                                    << " exceeds rayType count:"
                                                    << miss.size()
                                                    << " -- setting rayType count to "
                                                    << rayType+1;
            miss.resize(rayType+1);
        }

        miss[rayType] = missProg;
    }

    bool Module::haveMissProg(int rayType)
    {
        return rayType >= 0 && rayType < miss.size();
    }

    Miss* Module::getMissProg(int rayType)
    {
        if (rayType >= miss.size())
        {
            FAKE_LOG(fake::logging::Level::Error) << "rayType " << rayType
                                                  << " exceeds rayType count:"
                                                  << miss.size();
            return nullptr;
        }

        return miss[rayType];
    }
} // fake
