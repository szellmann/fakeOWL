// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// fake_owl_air <input.ll|.bc> -o <output.ll> (--optix | --entry <name>[:<space>,...] ...)
//
// Converts device code IR into AIR text (typed pointers) for Apple's metal
// compiler (xcrun metal -c <output.ll>).
//   --optix  converts the module's OptiX programs, each with a first
//            parameter for the runtime's per-thread state (see Air.h)
//   --entry  converts the given function; <space> is the Metal address space
//            of a pointer parameter: thread, device or constant (default:
//            device)

#include <cstdio>
#include <cstring>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/SourceMgr.h>

#include "Air.h"

static int usage()
{
    llvm::errs() << "usage: fake_owl_air <input.ll|.bc> -o <output.ll> (--optix | --entry <name>[:<space>,...] ...)\n"
                 << "  <space>: thread, device or constant\n";
    return 2;
}

static bool parseSpace(llvm::StringRef name, unsigned& space)
{
    if (name == "thread") { space = air::SpaceThread; return true; }
    if (name == "device") { space = air::SpaceDevice; return true; }
    if (name == "constant") { space = air::SpaceConstant; return true; }
    return false;
}

int main(int argc, char** argv)
{
    std::string input, output;
    air::Options options;
    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "-o") && i + 1 < argc)
            output = argv[++i];
        else if (!strcmp(argv[i], "--optix"))
            options.passState = true;
        else if (!strcmp(argv[i], "--entry") && i + 1 < argc)
        {
            llvm::StringRef spec(argv[++i]);
            auto [name, spaces] = spec.split(':');
            air::Entry entry{ name.str(), {} };
            while (!spaces.empty())
            {
                auto [first, rest] = spaces.split(',');
                unsigned space;
                if (!parseSpace(first, space))
                {
                    llvm::errs() << "fake_owl_air: unknown address space '" << first << "'\n";
                    return usage();
                }
                entry.paramSpaces.push_back(space);
                spaces = rest;
            }
            options.entries.push_back(entry);
        }
        else if (argv[i][0] != '-' && input.empty())
            input = argv[i];
        else
            return usage();
    }
    if (input.empty() || output.empty() || options.entries.empty() == !options.passState)
        return usage();

    llvm::LLVMContext context;
    llvm::SMDiagnostic parseError;
    std::unique_ptr<llvm::Module> module = llvm::parseIRFile(input, parseError, context);
    if (!module)
    {
        parseError.print("fake_owl_air", llvm::errs());
        return 1;
    }

    air::Diagnostics diag;
    if (options.passState)
    {
        // The tag of the visible functions: a hash of the input, which
        // differs between modules (and is the same for the same module)
        auto buffer = llvm::MemoryBuffer::getFile(input);
        uint64_t h = 14695981039346656037ull;
        if (buffer)
            for (char c : (*buffer)->getBuffer())
                h = (h ^ uint8_t(c)) * 1099511628211ull;
        char tag[17];
        snprintf(tag, sizeof(tag), "%016llx", (unsigned long long)h);
        options.moduleTag = tag;

        options.entries = air::optixPrograms(*module);
        if (options.entries.empty())
            diag.error("no OptiX programs in the module");
    }
    if (diag.ok())
        air::prepare(*module, options, diag);
    air::SpaceMap spaces;
    if (diag.ok())
        spaces = air::inferAddressSpaces(*module, options, diag);

    std::string text;
    llvm::raw_string_ostream textStream(text);
    if (diag.ok())
        air::writeAir(*module, spaces, options, textStream, diag);

    if (!diag.ok())
    {
        for (const std::string& e : diag.errors)
            llvm::errs() << input << ": error: " << e << "\n";
        return 1;
    }

    std::error_code ec;
    llvm::raw_fd_ostream out(output, ec, llvm::sys::fs::OF_Text);
    if (ec)
    {
        llvm::errs() << "fake_owl_air: cannot write " << output << ": " << ec.message() << "\n";
        return 1;
    }
    out << textStream.str();
    return 0;
}
