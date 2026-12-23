// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// fake_owl_air <input.ll|.bc> -o <output.ll> (--optix | --entry <name>[:<space>,...] ...)
//
// Converts device code IR into AIR text (typed pointers) for Apple's metal
// compiler (xcrun metal -c <output.ll>).
//   --optix  converts the module's OptiX programs, each with a first
//            parameter for the runtime's per-thread state (see Air.h)
//   --device-payload  pointers in payload registers are device pointers
//            (see Air.h)
//   --entry  converts the given function; <space> is the Metal address space
//            of a pointer parameter: thread, device or constant (default:
//            device)
//   --kernels  (with --optix) also writes a C file with the module's CUDA
//            kernels: a FakeOwlKernelModule (see fake/cuda.h) <symbol>, for
//            the metallib that is made of the output

#include <cstdio>
#include <cstring>

#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/SourceMgr.h>

#include "Air.h"

static int usage()
{
    llvm::errs() << "usage: fake_owl_air <input.ll|.bc> -o <output.ll> (--optix [--device-payload] [--kernels <file.c> <symbol> <metallib>] | --entry <name>[:<space>,...] ...)\n"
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
    std::string input, output, kernelsFile, kernelsSymbol, metallib;
    air::Options options;
    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "-o") && i + 1 < argc)
            output = argv[++i];
        else if (!strcmp(argv[i], "--optix"))
            options.passState = true;
        else if (!strcmp(argv[i], "--device-payload"))
            options.devicePayload = true;
        else if (!strcmp(argv[i], "--kernels") && i + 3 < argc)
        {
            kernelsFile = argv[++i];
            kernelsSymbol = argv[++i];
            metallib = argv[++i];
        }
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
        if (options.entries.empty() && kernelsFile.empty())
            diag.error("no OptiX programs in the module");
    }
    // (their frames are known after conversion)
    std::vector<std::string> kernels = air::kernels(*module);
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

    if (!kernelsFile.empty())
    {
        llvm::raw_fd_ostream c(kernelsFile, ec, llvm::sys::fs::OF_Text);
        if (ec)
        {
            llvm::errs() << "fake_owl_air: cannot write " << kernelsFile << ": " << ec.message() << "\n";
            return 1;
        }
        c << "#include <stddef.h>\n\n"
             "typedef struct { const char* demangled; const char* symbol; } FakeOwlKernelName;\n"
             "typedef struct { const char* code; const FakeOwlKernelName* kernels; int numKernels; } FakeOwlKernelModule;\n\n"
             "static const FakeOwlKernelName kernels[] = {\n";
        for (const std::string& k : kernels)
        {
            // <frame size>_<entry point>, as the visible functions' names
            std::string frame = "0";
            if (llvm::Function* f = module->getFunction(k); f && f->hasFnAttribute("fake-owl-frame"))
                frame = f->getFnAttribute("fake-owl-frame").getValueAsString().str();
            c << "    { \"" << llvm::demangle(k) << "\", \"" << frame << "_" << k << "\" },\n";
        }
        c << "    { NULL, NULL }\n};\n\nconst FakeOwlKernelModule " << kernelsSymbol << " = { \"" << metallib
          << "\", kernels, " << kernels.size() << " };\n";
    }
    return 0;
}
