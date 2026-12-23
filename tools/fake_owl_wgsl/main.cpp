// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// fake_owl_wgsl: converts device code, compiled to a WebAssembly module
// (FAKE_OWL_DEVICE_IR, wasm32), to a WGSL module for the WebGPU backend.
//
// WebAssembly already has what WGSL wants: structured control flow, and
// memory as one linear array that pointers are offsets into. The host of
// the WebGPU backend is wasm32 as well, so pointers in the host's memory
// (OWL buffers, SBT data) are valid device addresses as they are: the GPU
// heap buffer mirrors the host's memory. Device addresses:
//
//   [0, DataBase)          the host's memory (storage buffer "heap")
//   [DataBase, StackBase)  the module's own data (storage buffer "ddata";
//                          link with --global-base=DataBase)
//   [StackBase, ...)       the thread's stack (a private array)
//
// The output is the runtime (WebGPURuntime.wgsl, which implements the
// fakeOwl* functions and the memory accesses), the module's functions, and
// the program dispatch functions and launch entry point. The module's data
// is appended as comments (//@ddata) that the host loads into "ddata".
//
// Types: i32 is u32, i64 is vec2u (lo, hi), f32 is f32, and f64 is f32 as
// well (computed in single precision; f64 in memory is converted on load
// and store).

#include <algorithm>
#include <functional>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <cxxabi.h>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    enum VT : uint8_t
    {
        I32 = 0x7f,
        I64 = 0x7e,
        F32 = 0x7d,
        F64 = 0x7c,
        V128 = 0x7b,
        NONE = 0x40,
    };

    [[noreturn]] void fail(const std::string& msg)
    {
        std::cerr << "fake_owl_wgsl: " << msg << '\n';
        std::exit(1);
    }

    std::string hex(uint64_t v)
    {
        char buf[32];
        snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)v);
        return buf;
    }

    // ------------------------------------------------------------------
    // Reading the module
    // ------------------------------------------------------------------

    struct Reader
    {
        const uint8_t* p;
        const uint8_t* end;

        bool done() const { return p >= end; }

        uint8_t byte()
        {
            if (p >= end)
                fail("unexpected end of module");
            return *p++;
        }

        uint64_t uleb()
        {
            uint64_t result = 0;
            int shift = 0;
            for (;;)
            {
                uint8_t b = byte();
                result |= uint64_t(b & 0x7f) << shift;
                shift += 7;
                if ((b & 0x80) == 0)
                    break;
            }
            return result;
        }

        int64_t sleb()
        {
            int64_t result = 0;
            int shift = 0;
            uint8_t b;
            do
            {
                b = byte();
                result |= int64_t(b & 0x7f) << shift;
                shift += 7;
            } while (b & 0x80);
            if (shift < 64 && (b & 0x40))
                result |= -(int64_t(1) << shift);
            return result;
        }

        std::string name()
        {
            uint64_t n = uleb();
            if (uint64_t(end - p) < n)
                fail("bad name");
            std::string s((const char*)p, n);
            p += n;
            return s;
        }

        template <typename T>
        T raw()
        {
            T v;
            if (uint64_t(end - p) < sizeof(T))
                fail("unexpected end of module");
            std::memcpy(&v, p, sizeof(T));
            p += sizeof(T);
            return v;
        }
    };

    struct FuncType
    {
        std::vector<VT> params, results;
    };

    struct Instr
    {
        uint16_t op = 0;  // 0xfcNN for the 0xfc prefix
        int64_t imm = 0;  // index, constant, block type, memarg offset
        uint32_t align = 0;
        double fimm = 0.0;
        std::vector<uint32_t> table; // br_table (default last)
    };

    struct Func
    {
        uint32_t type = 0;
        std::vector<VT> locals; // without the params
        std::vector<Instr> code;
        std::string name;
        bool imported = false;
        std::string importName;
        // why it cannot be converted (only an error if the GPU runs it:
        // modules of .cu files hold host code, too)
        std::string error;
        bool live = false; // called from an entry point (see markLive)
    };

    // A program of a kind (see programKinds), by its name
    struct Program
    {
        size_t kind;
        std::string name;
        uint32_t func;
        // a bounds program that only is there inlined into the kernel OWL
        // makes of it (func): run as the thread of its primitive
        bool ofKernel = false;
    };

    // A kernel's entry point (fake::KernelEntry, see fake/cuda.h)
    struct Kernel
    {
        uint32_t func;
        std::string demangled;
        bool atomics = false; // needs the heap's words to be atomic
    };

    struct ProgramKind
    {
        const char* kind;
        const char* prefix;
    };

    // Kinds of programs, dispatched by imp_fakeOwlCall<Kind>(id, args)
    const std::vector<ProgramKind>& programKinds()
    {
        static const std::vector<ProgramKind> kinds = {
            { "RayGen", "__raygen__" },
            { "ClosestHit", "__closesthit__" },
            { "AnyHit", "__anyhit__" },
            { "UserAnyHit", "__anyhit__" }, // (called by intersection programs)
            { "Intersection", "__intersection__" },
            { "Miss", "__miss__" },
            { "Bounds", "__boundsFunc__" },
        };
        return kinds;
    }

    struct Global
    {
        VT type = I32;
        bool mut = false;
        int64_t ival = 0;
        double fval = 0.0;
        std::string name;
    };

    struct DataSegment
    {
        uint32_t offset = 0;
        std::vector<uint8_t> bytes;
    };

    struct Module
    {
        std::vector<FuncType> types;
        std::vector<Func> funcs; // imports first
        std::vector<Global> globals;
        std::vector<DataSegment> data;
        std::map<std::string, uint32_t> funcExports;
        std::map<std::string, uint32_t> globalExports;
        std::vector<Program> programs; // by kind, then name
        std::vector<Kernel> kernels;   // (modules of kernels have no programs)
        uint32_t numImportedFuncs = 0;
    };

    // (what it cannot convert: f.error, and no code)
    void readCode(Reader& r, Func& f)
    {
        auto fail = [&f](const std::string& msg) {
            f.error = msg;
            f.code.clear();
        };
        uint64_t numGroups = r.uleb();
        for (uint64_t g = 0; g < numGroups; ++g)
        {
            uint64_t n = r.uleb();
            VT t = VT(r.byte());
            for (uint64_t i = 0; i < n; ++i)
                f.locals.push_back(t);
        }
        int depth = 1;
        while (depth > 0)
        {
            Instr in;
            uint8_t op = r.byte();
            in.op = op;
            switch (op)
            {
            case 0x02: case 0x03: case 0x04: // block, loop, if
            {
                // block type: 0x40, a value type, or a type index (s33)
                uint8_t b = *r.p;
                if (b == 0x40 || b == I32 || b == I64 || b == F32 || b == F64 || b == V128)
                {
                    r.byte();
                    in.imm = b;
                }
                else
                {
                    int64_t t = r.sleb();
                    in.imm = 0x1000 + t; // type index
                }
                ++depth;
                break;
            }
            case 0x0b: --depth; break;
            case 0x0c: case 0x0d: in.imm = int64_t(r.uleb()); break;
            case 0x0e:
            {
                uint64_t n = r.uleb();
                for (uint64_t i = 0; i <= n; ++i)
                    in.table.push_back(uint32_t(r.uleb()));
                break;
            }
            case 0x10: in.imm = int64_t(r.uleb()); break;
            case 0x11: return fail("indirect calls are not supported (function pointers or virtual functions in device code)");
            case 0x1c:
            {
                uint64_t n = r.uleb();
                for (uint64_t i = 0; i < n; ++i)
                    r.byte();
                break;
            }
            case 0x20: case 0x21: case 0x22: case 0x23: case 0x24:
                in.imm = int64_t(r.uleb());
                break;
            case 0x3f: case 0x40: r.byte(); break;
            case 0x41: in.imm = r.sleb(); break;
            case 0x42: in.imm = r.sleb(); break;
            case 0x43: in.fimm = r.raw<float>(); break;
            case 0x44: in.fimm = r.raw<double>(); break;
            case 0xfc:
            {
                uint32_t sub = uint32_t(r.uleb());
                in.op = uint16_t(0xfc00 | sub);
                if (sub <= 7)
                    break;
                if (sub == 10) { r.byte(); r.byte(); break; }
                if (sub == 11) { r.byte(); break; }
                return fail("unsupported 0xfc instruction " + std::to_string(sub));
            }
            default:
                if (op >= 0x28 && op <= 0x3e) // loads, stores: memarg
                {
                    in.align = uint32_t(r.uleb());
                    in.imm = int64_t(r.uleb());
                    if (in.align & 0x40)
                        return fail("multiple memories are not supported");
                }
                else if (op == 0xfd)
                    return fail("SIMD instructions are not supported (compile without -msimd128)");
                else if (op == 0xfe)
                    return fail("atomics are not supported yet");
                else if (op == 0x06 || op == 0x07 || op == 0x08 || op == 0x09 || op == 0x18 || op == 0x19)
                    return fail("exceptions are not supported (compile with -fno-exceptions)");
                else if (op > 0xc4 && op != 0xfc)
                    return fail("unsupported instruction " + hex(op));
                break;
            }
            f.code.push_back(in);
        }
    }

    int64_t readConstExpr(Reader& r, double* fval = nullptr)
    {
        int64_t v = 0;
        for (;;)
        {
            uint8_t op = r.byte();
            if (op == 0x0b)
                break;
            switch (op)
            {
            case 0x41: case 0x42: v = r.sleb(); break;
            case 0x43: { float f = r.raw<float>(); if (fval) *fval = f; break; }
            case 0x44: { double d = r.raw<double>(); if (fval) *fval = d; break; }
            case 0x23: r.uleb(); break; // global.get: not needed
            default: fail("unsupported constant expression " + hex(op));
            }
        }
        return v;
    }

    Module readModule(const std::vector<uint8_t>& bytes)
    {
        Module m;
        Reader r{ bytes.data(), bytes.data() + bytes.size() };
        if (bytes.size() < 8 || std::memcmp(bytes.data(), "\0asm", 4) != 0)
            fail("not a WebAssembly module");
        r.p += 8;
        std::vector<uint32_t> funcTypes;
        while (!r.done())
        {
            uint8_t id = r.byte();
            uint64_t size = r.uleb();
            Reader s{ r.p, r.p + size };
            r.p += size;
            switch (id)
            {
            case 0: // custom
            {
                std::string name = s.name();
                if (name != "name")
                    break;
                while (!s.done())
                {
                    uint8_t sub = s.byte();
                    uint64_t n = s.uleb();
                    Reader ss{ s.p, s.p + n };
                    s.p += n;
                    if (sub != 1 && sub != 7)
                        continue;
                    uint64_t count = ss.uleb();
                    for (uint64_t i = 0; i < count; ++i)
                    {
                        uint32_t idx = uint32_t(ss.uleb());
                        std::string nm = ss.name();
                        if (sub == 1 && idx < m.funcs.size())
                            m.funcs[idx].name = nm;
                        else if (sub == 7 && idx < m.globals.size())
                            m.globals[idx].name = nm;
                    }
                }
                break;
            }
            case 1: // type
            {
                uint64_t n = s.uleb();
                for (uint64_t i = 0; i < n; ++i)
                {
                    if (s.byte() != 0x60)
                        fail("unsupported type");
                    FuncType t;
                    uint64_t np = s.uleb();
                    for (uint64_t k = 0; k < np; ++k)
                        t.params.push_back(VT(s.byte()));
                    uint64_t nr = s.uleb();
                    for (uint64_t k = 0; k < nr; ++k)
                        t.results.push_back(VT(s.byte()));
                    if (t.results.size() > 1)
                        fail("functions with several results are not supported");
                    m.types.push_back(t);
                }
                break;
            }
            case 2: // import
            {
                uint64_t n = s.uleb();
                for (uint64_t i = 0; i < n; ++i)
                {
                    std::string mod = s.name();
                    std::string nm = s.name();
                    uint8_t kind = s.byte();
                    if (kind == 0)
                    {
                        Func f;
                        f.type = uint32_t(s.uleb());
                        f.imported = true;
                        f.importName = nm;
                        f.name = nm;
                        m.funcs.push_back(f);
                        ++m.numImportedFuncs;
                    }
                    else if (kind == 2)
                    {
                        uint8_t flags = s.byte();
                        s.uleb();
                        if (flags & 1)
                            s.uleb();
                    }
                    else
                        fail("unsupported import " + mod + "." + nm + " (link without -sIMPORTED_MEMORY, tables or globals)");
                }
                break;
            }
            case 3: // function
            {
                uint64_t n = s.uleb();
                for (uint64_t i = 0; i < n; ++i)
                {
                    Func f;
                    f.type = uint32_t(s.uleb());
                    m.funcs.push_back(f);
                }
                break;
            }
            case 6: // global
            {
                uint64_t n = s.uleb();
                for (uint64_t i = 0; i < n; ++i)
                {
                    Global g;
                    g.type = VT(s.byte());
                    g.mut = s.byte() != 0;
                    g.ival = readConstExpr(s, &g.fval);
                    m.globals.push_back(g);
                }
                break;
            }
            case 7: // export
            {
                uint64_t n = s.uleb();
                for (uint64_t i = 0; i < n; ++i)
                {
                    std::string nm = s.name();
                    uint8_t kind = s.byte();
                    uint32_t idx = uint32_t(s.uleb());
                    if (kind == 0)
                        m.funcExports[nm] = idx;
                    else if (kind == 3)
                        m.globalExports[nm] = idx;
                }
                break;
            }
            case 10: // code
            {
                uint64_t n = s.uleb();
                for (uint64_t i = 0; i < n; ++i)
                {
                    uint64_t sz = s.uleb();
                    Reader body{ s.p, s.p + sz };
                    s.p += sz;
                    readCode(body, m.funcs[m.numImportedFuncs + i]);
                }
                break;
            }
            case 11: // data
            {
                uint64_t n = s.uleb();
                for (uint64_t i = 0; i < n; ++i)
                {
                    uint64_t mode = s.uleb();
                    if (mode == 1)
                        fail("passive data segments are not supported");
                    if (mode == 2)
                        s.uleb();
                    DataSegment d;
                    d.offset = uint32_t(readConstExpr(s));
                    uint64_t len = s.uleb();
                    d.bytes.assign(s.p, s.p + len);
                    s.p += len;
                    m.data.push_back(d);
                }
                break;
            }
            default:
                break; // table, memory, start, element, data count: not needed
            }
        }
        return m;
    }

    std::string demangle(const std::string& name)
    {
        int status = 0;
        char* d = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
        std::string s(d != nullptr ? d : name.c_str());
        std::free(d);
        return s;
    }

    // Finds the module's programs and kernels, and the functions they call:
    // others are not converted
    void markLive(Module& m)
    {
        for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
            // (wasm-ld demangles names)
            if (m.funcs[i].name.find("18fakeOwlKernelEntry") != std::string::npos
                || m.funcs[i].name.find("::fakeOwlKernelEntry(") != std::string::npos)
                m.kernels.push_back({ uint32_t(i), demangle(m.funcs[i].name) });

        for (size_t k = 0; k < programKinds().size() && m.kernels.empty(); ++k)
        {
            const std::string prefix = programKinds()[k].prefix;
            std::map<std::string, Program> found;
            for (auto& [name, idx] : m.funcExports)
                if (name.rfind(prefix, 0) == 0)
                    found[name] = { k, name, idx };
            if (prefix == "__boundsFunc__")
            {
                // OWL's bounds programs are C++ functions (in the program's
                // namespace, if any), and may be inlined into their kernels
                const std::string kernel = "__boundsFuncKernel__";
                for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
                {
                    std::string d = m.funcs[i].name;
                    if (d.rfind("_Z", 0) == 0)
                        d = demangle(d);
                    d = d.substr(0, d.find('('));
                    size_t p = d.rfind("::");
                    if (p != std::string::npos)
                        d = d.substr(p + 2);
                    if (d.rfind(prefix, 0) == 0)
                        found[d] = { k, d, uint32_t(i) };
                    else if (d.rfind(kernel, 0) == 0)
                        found.emplace(prefix + d.substr(kernel.size()),
                                      Program{ k, prefix + d.substr(kernel.size()), uint32_t(i), true });
                }
            }
            for (auto& [name, prog] : found)
                m.programs.push_back(prog);
        }

        std::vector<uint32_t> todo;
        for (const Kernel& k : m.kernels)
            todo.push_back(k.func);
        for (const Program& p : m.programs)
            todo.push_back(p.func);
        if (m.kernels.empty())
            for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
                if (m.funcs[i].name.rfind("fakeOwlDevice", 0) == 0)
                    todo.push_back(uint32_t(i));
        while (!todo.empty())
        {
            Func& f = m.funcs[todo.back()];
            todo.pop_back();
            if (f.live)
                continue;
            f.live = true;
            if (!f.error.empty())
                fail(f.error + ", in " + demangle(f.name));
            for (const Instr& in : f.code)
                if (in.op == 0x10)
                    todo.push_back(uint32_t(in.imm));
        }
        for (Func& f : m.funcs)
            if (!f.live)
                f.code.clear();
    }

    // ------------------------------------------------------------------
    // Writing WGSL
    // ------------------------------------------------------------------

    const char* wgslType(VT t)
    {
        switch (t)
        {
        case I32: return "u32";
        case I64: return "vec2u";
        case F32: case F64: return "f32";
        default: fail("unsupported value type");
        }
    }

    const char* zero(VT t)
    {
        switch (t)
        {
        case I32: return "0u";
        case I64: return "vec2u(0u)";
        case F32: case F64: return "0.0f";
        default: fail("unsupported value type");
        }
    }

    std::string floatLiteral(double d)
    {
        float f = float(d);
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        // Infinities and NaNs through a function: WGSL rejects them as
        // values of constant expressions
        if (!std::isfinite(f))
            return "f32FromBits(" + hex(bits) + "u)";
        if ((bits & 0x7f800000u) == 0) // denormals and zero
            return "bitcast<f32>(" + hex(bits) + "u)";
        // 9 digits round trip, but may be above the largest f32 as a
        // decimal, which WGSL rejects: the exact value then
        char buf[64];
        snprintf(buf, sizeof(buf), "%.9g", double(f));
        if (std::fabs(std::strtod(buf, nullptr)) > double(FLT_MAX))
            snprintf(buf, sizeof(buf), "%.17g", double(f));
        std::strcat(buf, "f");
        std::string s = buf;
        if (s.find_first_of(".e") == std::string::npos)
            s.insert(s.size() - 1, ".0");
        return s;
    }

    std::string identifier(const std::string& name)
    {
        std::string s;
        for (char c : name)
            s += (std::isalnum((unsigned char)c) || c == '_') ? c : '_';
        // WGSL reserves identifiers that start with two underscores
        while (s.size() >= 2 && s[0] == '_' && s[1] == '_')
            s.erase(0, 1);
        if (s.size() > 80)
            s.resize(80);
        return s;
    }

    uint32_t programId(const std::string& name)
    {
        uint32_t h = 2166136261u;
        for (char c : name)
            h = (h ^ uint8_t(c)) * 16777619u;
        return h;
    }

    // ------------------------------------------------------------------
    // Address spaces
    // ------------------------------------------------------------------

    // Which of the three buffers (WebGPURuntime.wgsl: the heap buffer, the
    // module's data buffer, the thread's stack) the address of each word
    // access can be in, so the access can skip the generic access's tests.
    //
    // A whole module analysis. A value gets the set of what it may point
    // into: the heap (H), the data (D), the stack's call frames (S), the
    // device runtime's State (T: constant addresses on the stack, see
    // WebGPUDevice.cpp), or Num, a value made with no pointer (numbers; as
    // an address, into the heap). Pointers come from constants, the stack
    // pointer and the launch data; arithmetic keeps the pointers of its
    // operands (pointer plus offset), and a value read from memory is
    // anything stored where it is read: the State word by word, as its
    // fields hold pointers into the heap and onto the stack, the rest by
    // buffer. Locals, globals, parameters and results gather all their
    // values; everything only grows, until nothing changes. Locals are not
    // read before they are written (as for the stack locals of the writer).
    // An instruction it does not know makes it give up: every access is
    // generic then.
    struct Spaces
    {
        enum : uint8_t { H = 1, D = 2, S = 4, N = 8, T = 16, All = H | D | S | N | T };

        struct V
        {
            uint8_t c = 0;    // the class (0: not known yet)
            bool k = false;   // a constant
            uint32_t v = 0;
        };

        const Module& m;
        bool ok = true;
        std::vector<std::vector<uint8_t>> locals; // params first
        std::vector<std::vector<uint8_t>> localK; // 0: no value yet, 1: the constant localV, 2: other
        std::vector<std::vector<uint32_t>> localV;
        std::vector<std::vector<uint8_t>> results;
        std::vector<uint8_t> globals;
        // what each buffer holds: the host's pointers into the heap, too,
        // in the heap and in the data (launch parameters: optixLaunchParams)
        uint8_t memH = H | N, memD = H | D | N, memS = N, memT = 0;
        std::map<uint32_t, uint8_t> cells; // the State's words (others: Num)
        std::vector<std::vector<uint8_t>> sites; // address class per instruction
        bool changed = false;

        size_t curF = 0, curI = 0;
        bool debug = std::getenv("FAKE_OWL_SPACES_DEBUG") != nullptr;

        explicit Spaces(const Module& mod) : m(mod)
        {
            if (const char* e = std::getenv("FAKE_OWL_SPACES"); e && std::atoi(e) == 0)
            {
                ok = false;
                return;
            }
            size_t n = m.funcs.size();
            locals.resize(n);
            localK.resize(n);
            localV.resize(n);
            results.resize(n);
            sites.resize(n);
            for (size_t i = 0; i < n; ++i)
            {
                const Func& f = m.funcs[i];
                const FuncType& t = m.types[f.type];
                size_t nl = t.params.size() + f.locals.size();
                locals[i].assign(nl, 0);
                localK[i].assign(nl, 0);
                localV[i].assign(nl, 0);
                for (size_t p = 0; p < t.params.size(); ++p)
                    localK[i][p] = 2;
                results[i].assign(t.results.size(), 0);
                sites[i].assign(f.code.size(), 0);
            }
            // (the WGSL runtime calls the fakeOwlDevice functions with
            // launch indices; programs get the arguments of the
            // fakeOwlCall<Kind> imports that call them, see pass)
            for (auto& [name, idx] : m.funcExports)
                if (name.rfind("fakeOwlDevice", 0) == 0)
                    for (size_t p = 0; p < m.types[m.funcs[idx].type].params.size(); ++p)
                        locals[idx][p] = N;
            // (kernels' arguments are in the heap)
            for (const Kernel& k : m.kernels)
                locals[k.func][0] = H;
            // Modules with programs that others' traces call: their payloads
            // are pointers into the heap or the stack, where the callers
            // may have stored either
            bool rayGen = false;
            for (const Program& p : m.programs)
                rayGen = rayGen || programKinds()[p.kind].kind == std::string("RayGen");
            if (!m.programs.empty() && !rayGen)
            {
                for (size_t i = m.numImportedFuncs; i < n; ++i)
                    if (m.funcs[i].name == "fakeOwlPayload" && !results[i].empty())
                        results[i][0] = H | S | N;
                memS = H | S | N;
            }
            for (const Global& g : m.globals)
                globals.push_back(g.name == "__stack_pointer" ? uint8_t(S) : classOf(uint64_t(g.ival)));
            for (int iter = 0; ok; ++iter)
            {
                changed = false;
                for (size_t i = m.numImportedFuncs; i < n && ok; ++i)
                    pass(i);
                if (!changed)
                    break;
                if (iter > 1000)
                    ok = false;
            }
            // FAKE_OWL_SPACES_DUMP=<part of a function's name>: what the
            // analysis knows at each of its instructions
            if (const char* d = std::getenv("FAKE_OWL_SPACES_DUMP"); d && ok)
                for (size_t i = m.numImportedFuncs; i < n; ++i)
                    if (m.funcs[i].name.find(d) != std::string::npos)
                    {
                        std::cerr << "spaces of " << m.funcs[i].name << ":\n";
                        dump = true;
                        pass(i);
                        dump = false;
                    }
        }
        bool dump = false;

        static uint8_t classOf(uint64_t c)
        {
            uint32_t v = uint32_t(c);
            return v >= 0xF0000000u ? T : v >= 0xE0000000u ? D : N;
        }

        // the buffers an address of class c can be in (S, T: the stack)
        static uint8_t spacesOf(uint8_t c)
        {
            return uint8_t(((c & (H | N)) ? H : 0) | (c & D) | ((c & (S | T)) ? S : 0));
        }

        void join(uint8_t& into, uint8_t c)
        {
            if ((into | c) != into)
            {
                into |= c;
                changed = true;
            }
        }

        uint8_t cell(uint32_t w) const
        {
            auto it = cells.find(w);
            return it != cells.end() ? it->second : uint8_t(N);
        }

        // the State's words an access may touch: all, unless at a constant
        bool constT(const V& a) const { return a.k && a.c == T; }

        uint8_t load(const V& a, uint32_t off, uint32_t bytes) const
        {
            uint8_t r = 0;
            if (a.c & (H | N)) r |= memH;
            if (a.c & D) r |= memD;
            if (a.c & S) r |= memS;
            if (a.c & T)
            {
                r |= memT;
                if (constT(a))
                    for (uint32_t w = (a.v + off) >> 2; w <= (a.v + off + bytes - 1) >> 2; ++w)
                        r |= cell(w);
                else
                {
                    r |= N;
                    for (auto& [w, c] : cells)
                        r |= c;
                }
            }
            return r;
        }

        void store(const V& a, uint32_t off, uint32_t bytes, uint8_t v)
        {
            if (debug)
            {
                auto note = [&](const char* what, uint8_t had) {
                    if ((had | v) != had)
                        std::cerr << "spaces: " << m.funcs[curF].name << " @" << curI << " stores " << int(v)
                                  << " at " << int(a.c) << ": the " << what << " now holds " << int(had | v) << '\n';
                };
                if (a.c & (H | N)) note("heap", memH);
                if (a.c & D) note("data", memD);
                if (a.c & S) note("frames", memS);
            }
            if (a.c & (H | N)) join(memH, v);
            if (a.c & D) join(memD, v);
            if (a.c & S) join(memS, v);
            if (a.c & T)
            {
                if (constT(a))
                    for (uint32_t w = (a.v + off) >> 2; w <= (a.v + off + bytes - 1) >> 2; ++w)
                    {
                        uint8_t& c = cells.emplace(w, uint8_t(N)).first->second;
                        join(c, v);
                    }
                else
                {
                    if (debug && (memT | v) != memT)
                        std::cerr << "spaces: " << m.funcs[curF].name << " @" << curI << " stores " << int(v)
                                  << " at " << int(a.c) << " (no constant): the State now holds " << int(memT | v) << '\n';
                    join(memT, v);
                }
            }
        }

        // arithmetic: the operands' pointers, or a number (operands not
        // known yet make a result not known yet)
        static uint8_t arith(uint8_t a, uint8_t b = 0)
        {
            if ((a | b) == 0)
                return 0;
            uint8_t p = uint8_t((a | b) & (H | D | S | T));
            return p ? p : uint8_t(N);
        }

        struct Ctl
        {
            uint8_t op;      // 0x02 block, 0x03 loop, 0x04 if, 0 the function
            bool result;
            size_t height;
            uint8_t acc = 0; // the result's class, from the branches to the end
            bool dead = false;
        };

        bool hasResult(int64_t bt) const
        {
            if (bt == NONE)
                return false;
            if (bt >= 0x1000)
                return !m.types[size_t(bt - 0x1000)].results.empty();
            return true;
        }

        void setLocal(size_t fi, size_t li, const V& v)
        {
            join(locals[fi][li], v.c);
            uint8_t& k = localK[fi][li];
            if (k == 0 && v.k)
            {
                k = 1;
                localV[fi][li] = v.v;
                changed = true;
            }
            else if (k != 2 && (!v.k || (k == 1 && localV[fi][li] != v.v)))
            {
                k = 2;
                changed = true;
            }
        }

        // The address of an access: its operand plus its offset, which can
        // be the pointer, too (wasm-ld folds constant addresses into
        // offsets: i32.const 0, i32.load offset=<address>); off: what is
        // left of the offset
        static V effective(const V& a, uint32_t imm, uint32_t& off)
        {
            off = imm;
            if (a.k)
            {
                off = 0;
                uint32_t v = a.v + imm;
                return V{ classOf(v), true, v };
            }
            if (a.c == 0 || imm < 0xE0000000u)
                return a;
            uint8_t c = uint8_t((a.c & (H | D | S | T)) | classOf(imm));
            return V{ c };
        }

        static uint32_t accessBytes(uint16_t op)
        {
            switch (op)
            {
            case 0x29: case 0x2b: case 0x37: case 0x39: return 8;
            case 0x2c: case 0x2d: case 0x30: case 0x31: case 0x3a: case 0x3c: return 1;
            case 0x2e: case 0x2f: case 0x32: case 0x33: case 0x3b: case 0x3d: return 2;
            default: return 4;
            }
        }

        void pass(size_t fi)
        {
            const Func& f = m.funcs[fi];
            if (!f.live)
                return;
            const FuncType& ft = m.types[f.type];
            std::vector<V> st;
            std::vector<Ctl> ctls;
            ctls.push_back({ 0, !ft.results.empty(), 0 });
            auto pop = [&]() -> V {
                if (st.size() <= ctls.back().height)
                    return V{ All };
                V v = st.back();
                st.pop_back();
                return v;
            };
            auto top = [&]() -> uint8_t { return st.size() > ctls.back().height ? st.back().c : uint8_t(All); };
            auto push = [&](uint8_t c) { st.push_back(V{ c }); };
            auto branch = [&](uint32_t depth) {
                if (depth >= ctls.size())
                {
                    ok = false;
                    return;
                }
                Ctl& t = ctls[ctls.size() - 1 - depth];
                if (t.op == 0)
                {
                    if (!results[fi].empty())
                        join(results[fi][0], top());
                }
                else if (t.op != 0x03 && t.result)
                    t.acc |= top();
            };
            for (size_t ii = 0; ii < f.code.size() && ok; ++ii)
            {
                const Instr& in = f.code[ii];
                uint16_t op = in.op;
                curF = fi;
                curI = ii;
                if (dump)
                {
                    std::cerr << "  " << ii << ": " << hex(op) << " " << in.imm << (ctls.back().dead ? " (dead)" : "") << " |";
                    for (size_t k = st.size() > 4 ? st.size() - 4 : 0; k < st.size(); ++k)
                        std::cerr << ' ' << int(st[k].c) << (st[k].k ? "=" + hex(st[k].v) : "");
                    std::cerr << '\n';
                }
                if (ctls.back().dead && op != 0x02 && op != 0x03 && op != 0x04 && op != 0x05 && op != 0x0b)
                {
                    if (op >= 0x28 && op <= 0x3e)
                        sites[fi][ii] = All;
                    continue;
                }
                switch (op)
                {
                case 0x00: ctls.back().dead = true; break;
                case 0x01: break;
                case 0x02: case 0x03: case 0x04:
                {
                    bool deadNow = ctls.back().dead;
                    if (op == 0x04 && !deadNow)
                        pop();
                    Ctl c{ uint8_t(op), hasResult(in.imm), st.size() };
                    c.dead = deadNow;
                    ctls.push_back(c);
                    break;
                }
                case 0x05:
                {
                    Ctl& c = ctls.back();
                    if (!c.dead && c.result)
                        c.acc |= top();
                    st.resize(c.height);
                    c.dead = false;
                    break;
                }
                case 0x0b:
                {
                    Ctl c = ctls.back();
                    if (!c.dead && c.result)
                        c.acc |= top();
                    if (c.op == 0)
                    {
                        if (!results[fi].empty())
                            join(results[fi][0], c.acc);
                        ctls.pop_back();
                        break;
                    }
                    st.resize(c.height);
                    ctls.pop_back();
                    if (c.result)
                        push(c.acc);
                    break;
                }
                case 0x0c: branch(uint32_t(in.imm)); ctls.back().dead = true; break;
                case 0x0d: pop(); branch(uint32_t(in.imm)); break;
                case 0x0e: pop(); for (uint32_t d : in.table) branch(d); ctls.back().dead = true; break;
                case 0x0f: branch(uint32_t(ctls.size() - 1)); ctls.back().dead = true; break;
                case 0x10:
                {
                    size_t c = size_t(in.imm);
                    const Func& g = m.funcs[c];
                    const FuncType& t = m.types[g.type];
                    std::vector<V> args(t.params.size());
                    for (size_t a = t.params.size(); a-- > 0;)
                        args[a] = pop();
                    uint8_t r = N;
                    if (g.imported)
                    {
                        const std::string& nm = g.importName;
                        if (nm == "fakeOwlLaunchData")
                            r = H;
                        else if (nm == "fakeOwlHeapWord")
                            r = memH; // (a word of the heap)
                        else if (nm == "memcpy" || nm == "memmove")
                        {
                            V dst = args[0];
                            uint8_t v = load(V{ args[1].c }, 0, 4); // (all it may read)
                            if (constT(dst) && args[2].k && args[2].v > 0)
                                store(dst, 0, args[2].v, v);
                            else
                                store(V{ dst.c }, 0, 4, v);
                            r = args[0].c;
                        }
                        else if (nm == "memset")
                        {
                            if (constT(args[0]) && args[2].k && args[2].v > 0)
                                store(args[0], 0, args[2].v, N);
                            else
                                store(V{ args[0].c }, 0, 4, N);
                            r = args[0].c;
                        }
                        else if (nm.rfind("fakeOwlAtomic", 0) == 0)
                        {
                            r = load(args[0], 0, 4);
                            store(args[0], 0, 4, args.back().c);
                        }
                        else if (nm.rfind("fakeOwlCall", 0) == 0)
                        {
                            // program dispatch (by id, the first argument):
                            // the programs of the kind get the others
                            size_t kind = 0;
                            while (kind < programKinds().size()
                                   && nm != std::string("fakeOwlCall") + programKinds()[kind].kind)
                                ++kind;
                            if (kind == programKinds().size())
                            {
                                ok = false;
                                break;
                            }
                            for (const Program& p : m.programs)
                                if (p.kind == kind)
                                    for (size_t a = 1; a < args.size() && a - 1 < m.types[m.funcs[p.func].type].params.size(); ++a)
                                        setLocal(p.func, a - 1, V{ args[a].c });
                            r = N;
                        }
                        else if (nm.rfind("fakeOwl", 0) == 0 && nm != "fakeOwlLaunchIndex"
                                 && nm != "fakeOwlLaunchDims" && nm != "fakeOwlClock"
                                 && nm != "fakeOwlThreadIdx" && nm != "fakeOwlBlockIdx"
                                 && nm != "fakeOwlBlockDim" && nm != "fakeOwlGridDim")
                        {
                            ok = false; // (a runtime function it does not know)
                            break;
                        }
                        // (libm and the launch queries: numbers)
                    }
                    else
                    {
                        for (size_t a = 0; a < args.size(); ++a)
                            setLocal(c, a, V{ args[a].c }); // (parameters: no constants)
                    }
                    for (size_t k = 0; k < t.results.size(); ++k)
                        push(g.imported ? r : results[c][k]);
                    break;
                }
                case 0x1a: pop(); break;
                case 0x1b: case 0x1c: { pop(); V b = pop(), a = pop(); push(uint8_t(a.c | b.c)); break; }
                case 0x20:
                {
                    size_t li = size_t(in.imm);
                    st.push_back(V{ locals[fi][li], localK[fi][li] == 1, localV[fi][li] });
                    break;
                }
                case 0x21: setLocal(fi, size_t(in.imm), pop()); break;
                case 0x22:
                {
                    V v = st.size() > ctls.back().height ? st.back() : V{ All };
                    setLocal(fi, size_t(in.imm), v);
                    break;
                }
                case 0x23: push(globals[size_t(in.imm)]); break;
                case 0x24: join(globals[size_t(in.imm)], pop().c); break;
                case 0x3f: push(N); break;
                case 0x40: pop(); push(N); break;
                case 0x41: st.push_back(V{ classOf(uint64_t(in.imm)), true, uint32_t(in.imm) }); break;
                case 0x42: case 0x43: case 0x44: push(N); break;
                case 0xfc0a:
                {
                    V n = pop(), src = pop(), dst = pop();
                    uint8_t v = load(V{ src.c }, 0, 4);
                    if (constT(dst) && n.k && n.v > 0)
                        store(dst, 0, n.v, v);
                    else
                        store(V{ dst.c }, 0, 4, v);
                    break;
                }
                case 0xfc0b:
                {
                    V n = pop(), v = pop(), dst = pop();
                    if (constT(dst) && n.k && n.v > 0)
                        store(dst, 0, n.v, v.c);
                    else
                        store(V{ dst.c }, 0, 4, v.c);
                    break;
                }
                case 0x6a: case 0x6b: case 0x71:
                {
                    V b = pop(), a = pop();
                    V r{ arith(a.c, b.c) };
                    if (a.k && b.k)
                    {
                        r.k = true;
                        r.v = op == 0x6a ? a.v + b.v : op == 0x6b ? a.v - b.v : a.v & b.v;
                    }
                    st.push_back(r);
                    break;
                }
                default:
                    if (op >= 0x28 && op <= 0x35) // loads (any width: bytes of pointers, too)
                    {
                        uint32_t off;
                        V a = effective(pop(), uint32_t(in.imm), off);
                        sites[fi][ii] |= a.c;
                        push(load(a, off, accessBytes(op)));
                    }
                    else if (op >= 0x36 && op <= 0x3e) // stores
                    {
                        V v = pop();
                        uint32_t off;
                        V a = effective(pop(), uint32_t(in.imm), off);
                        sites[fi][ii] |= a.c;
                        store(a, off, accessBytes(op), v.c);
                    }
                    else if (op == 0x45 || op == 0x50 || (op >= 0x67 && op <= 0x69) || (op >= 0x79 && op <= 0x7b)
                             || (op >= 0x8b && op <= 0x91) || (op >= 0x99 && op <= 0x9f)
                             || (op >= 0xa8 && op <= 0xab) || (op >= 0xae && op <= 0xbb)
                             || (op >= 0xfc00 && op <= 0xfc07))
                    {
                        pop(); // tests, counts, float math and conversions: numbers
                        push(N);
                    }
                    else if ((op >= 0x46 && op <= 0x4f) || (op >= 0x51 && op <= 0x66)
                             || (op >= 0x92 && op <= 0x98) || (op >= 0xa0 && op <= 0xa6))
                    {
                        pop(); pop(); // comparisons, float math
                        push(N);
                    }
                    else if ((op >= 0x6a && op <= 0x78) || (op >= 0x7c && op <= 0x8a))
                    {
                        V b = pop(), a = pop(); // integer arithmetic
                        push(arith(a.c, b.c));
                    }
                    else if (op == 0xa7 || op == 0xac || op == 0xad || (op >= 0xbc && op <= 0xc4))
                        push(arith(pop().c)); // wrap, extend, reinterpret: the bits
                    else
                        ok = false;
                    break;
                }
            }
        }

        // the address class of the access at instruction ii of function fi
        // (0: unknown)
        uint8_t site(size_t fi, size_t ii) const
        {
            return ok ? sites[fi][ii] : 0;
        }
    };

    // Frames: frame slots that can be WGSL variables. A function's frame
    // objects (LLVM's stack frame layout: offsets from the stack pointer
    // at entry, and sizes, from the compile's record, see --frame-layout)
    // are words of the stack array, which the GPU's compiler cannot keep
    // in registers (it is indexed at run time). An object that only its
    // function accesses, at constant offsets from the frame, can be
    // variables instead: one per word. Addresses derived from
    // __stack_pointer are tracked through the function (flow sensitive:
    // locals are values at each point, joined where control flow meets);
    // an object escapes when an address in it goes anywhere but into an
    // access at a constant offset (a call, memory, a dynamic offset, an
    // access through a local of different addresses on different paths).
    struct Frames
    {
        enum Kind : uint8_t { Num, Const, Fp, FpDyn, Conf };
        struct V
        {
            Kind kind = Num;
            int64_t v = 0;            // Const: the value; Fp: the offset; FpDyn: the offset it came from
            std::vector<int64_t> offs; // Conf: offsets of the objects it may point into
            bool operator==(const V& o) const { return kind == o.kind && v == o.v && offs == o.offs; }
        };
        typedef std::vector<V> Env;

        struct Slot { int64_t off, size; };
        struct Result
        {
            bool ok = true;
            std::string why;
            int64_t base = 0;                         // the frame (prologue: sp - N)
            std::map<int64_t, std::string> escapes;   // offset -> why
            std::vector<std::pair<int64_t, uint32_t>> accesses; // by instruction: offset, bytes (bytes 0: none)
            std::set<size_t> promoted;                // slots (indices into the layout)
            std::vector<int64_t> words;               // words of promoted slots (offset / 4)
        };

        const Module& m;
        std::map<std::string, std::vector<Slot>> layouts; // by function name
        std::vector<Result> results;
        explicit Frames(const Module& mod) : m(mod) { results.resize(m.funcs.size()); }

        static std::string demangle(const std::string& n)
        {
            int status = 0;
            char* d = abi::__cxa_demangle(n.c_str(), nullptr, nullptr, &status);
            if (status != 0 || d == nullptr)
                return n;
            std::string r = d;
            std::free(d);
            return r;
        }

        // An optimization record of LLVM's stack-frame-layout analysis
        void readLayout(const std::string& path)
        {
            std::ifstream in(path);
            if (!in)
                fail("cannot read the frame layout " + path);
            std::string line, fn;
            std::vector<Slot> slots;
            int64_t off = 0;
            bool haveOff = false;
            std::set<std::string> conflicting;
            auto flush = [&]() {
                if (fn.empty())
                    return;
                std::string name = demangle(fn);
                auto it = layouts.find(name);
                if (it == layouts.end())
                    layouts.emplace(name, slots);
                else if (it->second.size() != slots.size()
                         || !std::equal(slots.begin(), slots.end(), it->second.begin(),
                                        [](const Slot& a, const Slot& b) { return a.off == b.off && a.size == b.size; }))
                    conflicting.insert(name); // (an inline function compiled differently in two units)
                fn.clear();
                slots.clear();
            };
            auto value = [](const std::string& l) {
                size_t q = l.find('\'');
                return std::stoll(q != std::string::npos ? l.substr(q + 1) : l.substr(l.find(':') + 1));
            };
            while (std::getline(in, line))
            {
                if (line.rfind("--- ", 0) == 0)
                    flush();
                else if (line.rfind("Function:", 0) == 0)
                {
                    fn = line.substr(9);
                    fn.erase(0, fn.find_first_not_of(' '));
                    if (fn.size() >= 2 && (fn[0] == '\'' || fn[0] == '"'))
                        fn = fn.substr(1, fn.size() - 2);
                }
                else if (line.find("- Offset:") != std::string::npos)
                {
                    off = value(line);
                    haveOff = true;
                }
                else if (line.find("- Size:") != std::string::npos && haveOff)
                {
                    slots.push_back({ off, value(line) });
                    haveOff = false;
                }
            }
            flush();
            for (const std::string& n : conflicting)
                layouts.erase(n);
        }

        static uint32_t accessBytes(uint16_t op) { return Spaces::accessBytes(op); }

        bool hasResult(int64_t bt) const
        {
            if (bt == NONE)
                return false;
            if (bt >= 0x1000)
                return !m.types[size_t(bt - 0x1000)].results.empty();
            return true;
        }

        static void addOffs(std::vector<int64_t>& to, const V& v)
        {
            if (v.kind == Fp || v.kind == FpDyn)
                to.push_back(v.v);
            else if (v.kind == Conf)
                to.insert(to.end(), v.offs.begin(), v.offs.end());
        }

        static V join(const V& a, const V& b)
        {
            if (a == b)
                return a;
            bool af = a.kind == Fp || a.kind == FpDyn || a.kind == Conf;
            bool bf = b.kind == Fp || b.kind == FpDyn || b.kind == Conf;
            if (!af && !bf)
                return V{};
            V r{ Conf };
            addOffs(r.offs, a);
            addOffs(r.offs, b);
            std::sort(r.offs.begin(), r.offs.end());
            r.offs.erase(std::unique(r.offs.begin(), r.offs.end()), r.offs.end());
            return r;
        }

        static bool joinEnv(Env& into, const Env& e)
        {
            bool changed = false;
            for (size_t i = 0; i < into.size(); ++i)
            {
                V j = join(into[i], e[i]);
                if (!(j == into[i]))
                {
                    into[i] = j;
                    changed = true;
                }
            }
            return changed;
        }

        void analyze(size_t fi)
        {
            const Func& f = m.funcs[fi];
            Result& r = results[fi];
            std::map<size_t, Env> heads; // loops' envs at their heads
            for (int iter = 0;; ++iter)
            {
                r = Result{};
                r.accesses.assign(f.code.size(), { 0, 0 });
                bool changed = false;
                pass(fi, heads, r, changed);
                if (!r.ok || !changed)
                    break;
                if (iter > 200)
                {
                    r.ok = false;
                    r.why = "no fixed point";
                    break;
                }
            }
            if (!r.ok)
                return;
            // the slots: promoted if accessed, all accesses in them at
            // constant offsets (aligned), and nothing escapes from them
            auto it = layouts.find(f.name);
            bool anyAccess = false;
            for (auto& a : r.accesses)
                anyAccess |= a.second != 0;
            if (!anyAccess)
                return;
            if (it == layouts.end())
            {
                r.ok = false;
                r.why = "no frame layout";
                return;
            }
            const std::vector<Slot>& slots = it->second;
            auto slotOf = [&](int64_t o, int64_t bytes) -> int {
                for (size_t i = 0; i < slots.size(); ++i)
                    if (o >= slots[i].off && o + bytes <= slots[i].off + slots[i].size)
                        return int(i);
                return -1;
            };
            std::vector<bool> poisoned(slots.size(), false), used(slots.size(), false);
            for (auto& [o, why] : r.escapes)
            {
                bool found = false;
                for (size_t i = 0; i < slots.size(); ++i)
                    if (o >= slots[i].off && o <= slots[i].off + slots[i].size)
                    {
                        poisoned[i] = true;
                        found = true;
                    }
                if (!found)
                {
                    r.ok = false;
                    r.why = "an escape outside of the frame's objects";
                    return;
                }
            }
            for (auto& [o, bytes] : r.accesses)
            {
                if (bytes == 0)
                    continue;
                int sl = slotOf(o, bytes);
                if (sl < 0)
                {
                    r.ok = false;
                    r.why = "an access outside of the frame's objects";
                    return;
                }
                used[size_t(sl)] = true;
                bool aligned = bytes == 8 ? (o & 3) == 0 : (o & 3) + int64_t(bytes) <= 4;
                if (!aligned)
                    poisoned[size_t(sl)] = true;
            }
            for (size_t i = 0; i < slots.size(); ++i)
                if (used[i] && !poisoned[i])
                {
                    r.promoted.insert(i);
                    for (int64_t w = slots[i].off >> 2; w <= (slots[i].off + slots[i].size - 1) >> 2; ++w)
                        r.words.push_back(w);
                }
            // (accesses into other slots stay in memory)
            for (auto& a : r.accesses)
                if (a.second != 0)
                {
                    int sl = slotOf(a.first, a.second);
                    if (!r.promoted.count(size_t(sl)))
                        a.second = 0;
                }
        }

        void pass(size_t fi, std::map<size_t, Env>& heads, Result& r, bool& changed)
        {
            const Func& f = m.funcs[fi];
            const FuncType& ft = m.types[f.type];
            size_t nl = ft.params.size() + f.locals.size();
            struct Ctl
            {
                uint16_t op;
                bool result;
                size_t height;
                bool dead;
                size_t ip;
                Env ifEnv;          // if: the env at the if (the else branch's)
                Env endEnv;         // the envs of branches to the end, joined
                bool haveEnd = false;
                V res;              // the result, from the branches to the end
                bool haveRes = false;
            };
            Env env(nl);
            std::vector<V> st;
            std::vector<Ctl> ctls;
            ctls.push_back({ 0, !ft.results.empty(), 0, false, 0 });
            bool spSet = false;
            uint32_t spIndex = ~0u;
            for (size_t g = 0; g < m.globals.size(); ++g)
                if (m.globals[g].name == "__stack_pointer")
                    spIndex = uint32_t(g);
            auto escape = [&](const V& v, const std::string& why) {
                std::vector<int64_t> o;
                addOffs(o, v);
                for (int64_t x : o)
                    r.escapes.emplace(x, why);
            };
            auto pop = [&]() -> V {
                if (st.size() <= ctls.back().height)
                    return V{};
                V v = st.back();
                st.pop_back();
                return v;
            };
            auto top = [&]() -> V { return st.size() > ctls.back().height ? st.back() : V{}; };
            auto push = [&](V v) { st.push_back(std::move(v)); };
            auto num = [&]() { push(V{}); };
            auto access = [&](size_t ii, const V& a, uint32_t imm, uint32_t bytes) {
                if (a.kind == FpDyn)
                    r.escapes.emplace(a.v, "a dynamic offset");
                else if (a.kind == Conf)
                    escape(a, "an address of several objects");
                else if (a.kind == Fp)
                    r.accesses[ii] = { a.v + int64_t(imm), bytes };
            };
            auto toEnd = [&](Ctl& t, const Env& e, const V* res) {
                if (t.op == 0x03)
                {
                    Env& h = heads[t.ip];
                    if (joinEnv(h, e))
                        changed = true;
                    return;
                }
                if (!t.haveEnd) { t.endEnv = e; t.haveEnd = true; }
                else joinEnv(t.endEnv, e);
                if (t.result && res)
                {
                    if (!t.haveRes) { t.res = *res; t.haveRes = true; }
                    else t.res = join(t.res, *res);
                }
            };
            auto branch = [&](uint32_t depth) {
                if (depth >= ctls.size())
                    return;
                Ctl& t = ctls[ctls.size() - 1 - depth];
                V v = top();
                if (t.op == 0)
                {
                    if (t.result)
                        escape(v, "returned");
                    return;
                }
                toEnd(t, env, &v);
            };
            for (size_t ii = 0; ii < f.code.size() && r.ok; ++ii)
            {
                const Instr& in = f.code[ii];
                uint16_t op = in.op;
                if (ctls.back().dead && op != 0x02 && op != 0x03 && op != 0x04 && op != 0x05 && op != 0x0b)
                    continue;
                switch (op)
                {
                case 0x00: ctls.back().dead = true; break;
                case 0x01: break;
                case 0x02: case 0x03: case 0x04:
                {
                    bool d = ctls.back().dead;
                    if (op == 0x04 && !d)
                        pop();
                    Ctl c{ op, hasResult(in.imm), st.size(), d, ii };
                    if (op == 0x04)
                        c.ifEnv = env;
                    if (op == 0x03 && !d)
                    {
                        auto h = heads.find(ii);
                        if (h == heads.end())
                            heads.emplace(ii, env);
                        else if (joinEnv(h->second, env))
                            changed = true;
                        env = heads[ii];
                    }
                    ctls.push_back(std::move(c));
                    break;
                }
                case 0x05:
                {
                    Ctl& c = ctls.back();
                    if (!c.dead)
                    {
                        V v = top();
                        toEnd(c, env, &v);
                    }
                    st.resize(c.height);
                    env = c.ifEnv;
                    c.op = 0x02; // (the else branch: its end is the if's)
                    c.ifEnv.clear();
                    c.dead = ctls.size() >= 2 && ctls[ctls.size() - 2].dead;
                    break;
                }
                case 0x0b:
                {
                    Ctl c = std::move(ctls.back());
                    if (c.op == 0)
                    {
                        if (!c.dead && c.result)
                            escape(top(), "returned");
                        ctls.pop_back();
                        break;
                    }
                    V res;
                    bool any = false;
                    if (!c.dead)
                    {
                        if (c.result)
                            res = top();
                        any = true;
                    }
                    if (c.op == 0x04)
                    {
                        // (no else: the condition's false path ends here)
                        if (!c.dead) joinEnv(env, c.ifEnv);
                        else { env = c.ifEnv; any = true; }
                    }
                    if (c.op != 0x03 && c.haveEnd)
                    {
                        if (any) joinEnv(env, c.endEnv);
                        else env = c.endEnv;
                        if (c.result && c.haveRes)
                            res = any ? join(res, c.res) : c.res;
                        any = true;
                    }
                    st.resize(c.height);
                    ctls.pop_back();
                    if (c.result)
                        push(res);
                    break;
                }
                case 0x0c: branch(uint32_t(in.imm)); ctls.back().dead = true; break;
                case 0x0d: pop(); branch(uint32_t(in.imm)); break;
                case 0x0e: pop(); for (uint32_t d : in.table) branch(d); ctls.back().dead = true; break;
                case 0x0f: if (!ft.results.empty()) escape(top(), "returned"); ctls.back().dead = true; break;
                case 0x10:
                {
                    const Func& g = m.funcs[size_t(in.imm)];
                    const FuncType& t = m.types[g.type];
                    std::vector<V> args(t.params.size());
                    for (size_t a = t.params.size(); a-- > 0;) args[a] = pop();
                    const std::string& nm = g.imported ? g.importName : g.name;
                    for (const V& a : args) escape(a, "passed to " + nm);
                    for (size_t k = 0; k < t.results.size(); ++k) num();
                    break;
                }
                case 0x1a: pop(); break;
                case 0x1b: case 0x1c:
                {
                    V c = pop(), b = pop(), a = pop();
                    (void)c;
                    push(join(a, b)); // (an address of either object)
                    break;
                }
                case 0x20: push(env[size_t(in.imm)]); break;
                case 0x21: env[size_t(in.imm)] = pop(); break;
                case 0x22: env[size_t(in.imm)] = top(); break;
                case 0x23:
                    if (uint32_t(in.imm) == spIndex) push(V{ Fp, spSet ? r.base : 0 });
                    else num();
                    break;
                case 0x24:
                {
                    V v = pop();
                    if (uint32_t(in.imm) == spIndex)
                    {
                        if (v.kind != Fp) { r.ok = false; r.why = "sets the stack pointer to something unknown"; break; }
                        if (!spSet) { r.base = v.v; spSet = true; }
                        else if (v.v != 0 && v.v != r.base) { r.ok = false; r.why = "moves the stack pointer"; }
                    }
                    else
                        escape(v, "stored in a global");
                    break;
                }
                case 0x41: push(V{ Const, int64_t(int32_t(in.imm)) }); break;
                case 0x6a: case 0x6b:
                {
                    V b = pop(), a = pop();
                    bool af = a.kind == Fp || a.kind == FpDyn || a.kind == Conf;
                    bool bf = b.kind == Fp || b.kind == FpDyn || b.kind == Conf;
                    if (a.kind == Const && b.kind == Const) push(V{ Const, op == 0x6a ? a.v + b.v : a.v - b.v });
                    else if (a.kind == Fp && b.kind == Const) push(V{ Fp, op == 0x6a ? a.v + b.v : a.v - b.v });
                    else if (op == 0x6a && b.kind == Fp && a.kind == Const) push(V{ Fp, a.v + b.v });
                    else if (af && bf) { escape(a, "arithmetic"); escape(b, "arithmetic"); num(); }
                    else if (a.kind == Fp) push(V{ FpDyn, a.v });
                    else if (op == 0x6a && b.kind == Fp) push(V{ FpDyn, b.v });
                    else if (af) push(a.kind == Conf ? a : V{ FpDyn, a.v });
                    else if (op == 0x6a && bf) push(b.kind == Conf ? b : V{ FpDyn, b.v });
                    else { escape(b, "arithmetic"); num(); }
                    break;
                }
                case 0xfc0a: case 0xfc0b:
                {
                    V n = pop(), b = pop(), a = pop();
                    escape(a, op == 0xfc0a ? "memory.copy" : "memory.fill");
                    escape(b, "memory.copy");
                    escape(n, "a length");
                    break;
                }
                default:
                    if (op >= 0x28 && op <= 0x35)
                    {
                        V a = pop();
                        access(ii, a, uint32_t(in.imm), accessBytes(op));
                        num();
                    }
                    else if (op >= 0x36 && op <= 0x3e)
                    {
                        V v = pop(), a = pop();
                        escape(v, "stored to memory");
                        access(ii, a, uint32_t(in.imm), accessBytes(op));
                    }
                    else if ((op >= 0x46 && op <= 0x4f) || (op >= 0x51 && op <= 0x5a))
                    {
                        pop(); pop(); num(); // comparisons: the pointers stay where they are
                    }
                    else if (op == 0x45 || op == 0x50)
                    {
                        pop(); num();
                    }
                    else if ((op >= 0x67 && op <= 0x69) || (op >= 0x79 && op <= 0x7b) || (op >= 0x8b && op <= 0x91)
                             || (op >= 0x99 && op <= 0x9f) || (op >= 0xa7 && op <= 0xc4) || (op >= 0xfc00 && op <= 0xfc07))
                    {
                        escape(pop(), "converted"); num();
                    }
                    else if ((op >= 0x5b && op <= 0x66) || (op >= 0x92 && op <= 0x98) || (op >= 0xa0 && op <= 0xa6))
                    {
                        pop(); pop(); num();
                    }
                    else if ((op >= 0x6c && op <= 0x78) || (op >= 0x7c && op <= 0x8a))
                    {
                        V b = pop(), a = pop();
                        escape(a, "arithmetic"); escape(b, "arithmetic");
                        num();
                    }
                    else if (op == 0x3f || op == 0x42 || op == 0x43 || op == 0x44) num();
                    else if (op == 0x40) { pop(); num(); }
                    else { r.ok = false; r.why = "instruction " + hex(op); }
                    break;
                }
            }
        }

        // FAKE_OWL_FRAMES_STATS=<part of a name>: what the analysis found
        void stats(const char* filter) const
        {
            size_t fns = 0, words = 0, acc = 0;
            for (size_t fi = m.numImportedFuncs; fi < m.funcs.size(); ++fi)
            {
                const Func& f = m.funcs[fi];
                const Result& r = results[fi];
                size_t n = 0;
                for (auto& a : r.accesses) n += a.second != 0;
                if (!r.promoted.empty()) { ++fns; words += r.words.size(); acc += n; }
                if (r.escapes.empty() && r.promoted.empty() && r.ok)
                    continue;
                if (*filter == 0 || f.name.find(filter) == std::string::npos)
                    continue;
                std::cerr << "frames: " << f.name.substr(0, 90) << (r.ok ? "" : " (not promoted: " + r.why + ")")
                          << ": frame " << -r.base << " B, " << r.promoted.size() << " slots promoted ("
                          << r.words.size() << " words, " << n << " accesses), " << r.escapes.size() << " escapes\n";
                auto it = layouts.find(f.name);
                if (it != layouts.end())
                    for (size_t i = 0; i < it->second.size(); ++i)
                        std::cerr << "    slot " << (it->second[i].off - r.base) << " +" << it->second[i].size
                                  << (r.promoted.count(i) ? " promoted" : "") << '\n';
                for (auto& [o, why] : r.escapes)
                    std::cerr << "    escape at " << (o - r.base) << ": " << why.substr(0, 100) << '\n';
            }
            std::cerr << "frames: " << fns << " functions with promoted slots, " << words << " words, " << acc << " accesses\n";
        }
    };

    struct Writer
    {
        const Module& m;
        std::ostringstream out;
        std::vector<std::string> funcNames;

        // Traces from programs that run in a trace (closest hit, miss) make
        // the call graph recursive, which WGSL forbids: the functions on
        // such cycles get a copy per level of nested traces, up to
        // maxTraceDepth levels (a trace below that does nothing)
        int maxTraceDepth = 2;
        std::vector<bool> recursive; // by function index, and dispatchNode()
        uint32_t traceFunc = ~0u;
        int level = 0; // of the function being written

        // checks every store (see dbgSt in WebGPURuntime.wgsl)
        bool debugStores = false;
        std::vector<std::string> storeSites;

        // Outlining. Metal (WGSL -> MSL in Dawn) inlines every function
        // into the kernel, so a function called from n places, by callers
        // called from m places, ends up n * m times in it: device code
        // with deep call trees of big functions (renderers' shading and
        // texture sampling) grows to millions of lines that take Metal
        // hours to compile. Outlined functions are emitted once each, as
        // cases of a state machine (fakeOwlMachine: loop { switch pc }):
        // their locals are module-scope variables, a call sets the
        // callee's parameters and return label and jumps to its entry.
        // Outlined are, when the kernel would be bigger than outlineBudget
        // wasm instructions with all functions inlined, those that make
        // it smallest, chosen greedily until it is within the budget, and
        // (as only the machine can call into it) all functions that call
        // them.
        // Jumps through the machine are slow (10x, for volumes sampled
        // in the loop that steps through their cells): in modules without
        // ray generation, functions called in loops are only outlined
        // if the kernel would else be bigger than hotBudgets budgets
        int outlineBudget = 40000;
        enum { hotBudgets = 15 };
        std::vector<bool> outlined;       // by call graph node
        std::vector<bool> machineEntry;   // functions called from outside of it
        std::vector<uint32_t> entryLabel; // by call graph node, if outlined
        uint32_t nextLabel = 0;
        std::set<std::string> machineDeclared;
        std::vector<std::pair<std::string, VT>> machineVars;
        std::ostringstream machineDecls, machineCases;

        Spaces spaces;
        // frame slots written as variables (see Frames)
        Frames frames;
        bool promoteFrames = true;
        // word accesses by the address spaces they were given (statistics)
        std::map<std::string, size_t> spaceCounts;

        explicit Writer(const Module& mod, int maxTraceDepth, int outlineBudget)
            : m(mod), maxTraceDepth(maxTraceDepth), outlineBudget(outlineBudget), spaces(mod), frames(mod)
        {
            for (size_t i = 0; i < m.funcs.size(); ++i)
            {
                const Func& f = m.funcs[i];
                if (f.imported)
                    funcNames.push_back("imp_" + identifier(f.importName)); // the runtime's
                else if (f.name.rfind("fakeOwlDevice", 0) == 0)
                    funcNames.push_back(identifier(f.name)); // the WGSL runtime calls these
                else
                    funcNames.push_back("w" + std::to_string(i) + (f.name.empty() ? "" : "_" + identifier(f.name)));
                if (!f.imported && f.name == "fakeOwlTrace")
                    traceFunc = uint32_t(i);
            }
            findRecursion();
            chooseOutlined();
        }

        // Node of the call graph for the dispatch of program kind k
        size_t dispatchNode(size_t k) const
        {
            return m.funcs.size() + k;
        }

        // The program kind an imported function dispatches, or -1
        int dispatchKind(uint32_t func) const
        {
            const Func& f = m.funcs[func];
            if (!f.imported)
                return -1;
            for (size_t k = 0; k < programKinds().size(); ++k)
                if (f.importName == std::string("fakeOwlCall") + programKinds()[k].kind)
                    return int(k);
            return -1;
        }

        std::vector<std::vector<size_t>> callGraph(bool withTraceCalls) const
        {
            size_t n = m.funcs.size() + programKinds().size();
            std::vector<std::vector<size_t>> g(n);
            for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
                for (const Instr& in : m.funcs[i].code)
                {
                    if (in.op != 0x10)
                        continue;
                    uint32_t callee = uint32_t(in.imm);
                    if (!withTraceCalls && callee == traceFunc)
                        continue;
                    int k = dispatchKind(callee);
                    if (k >= 0)
                        g[i].push_back(dispatchNode(size_t(k)));
                    else if (!m.funcs[callee].imported)
                        g[i].push_back(callee);
                }
            for (const Program& p : m.programs)
                g[dispatchNode(p.kind)].push_back(p.func);
            return g;
        }

        // Nodes on cycles (Tarjan's strongly connected components)
        static std::vector<bool> onCycles(const std::vector<std::vector<size_t>>& g)
        {
            size_t n = g.size();
            std::vector<int> index(n, -1), low(n, 0);
            std::vector<bool> onStack(n, false), result(n, false);
            std::vector<size_t> stack;
            int counter = 0;
            struct Frame { size_t v; size_t edge; };
            for (size_t root = 0; root < n; ++root)
            {
                if (index[root] >= 0)
                    continue;
                std::vector<Frame> work{ { root, 0 } };
                index[root] = low[root] = counter++;
                stack.push_back(root);
                onStack[root] = true;
                while (!work.empty())
                {
                    Frame& fr = work.back();
                    size_t v = fr.v;
                    if (fr.edge < g[v].size())
                    {
                        size_t w = g[v][fr.edge++];
                        if (index[w] < 0)
                        {
                            index[w] = low[w] = counter++;
                            stack.push_back(w);
                            onStack[w] = true;
                            work.push_back({ w, 0 });
                        }
                        else if (onStack[w])
                            low[v] = std::min(low[v], index[w]);
                        continue;
                    }
                    if (low[v] == index[v])
                    {
                        std::vector<size_t> scc;
                        size_t w;
                        do
                        {
                            w = stack.back();
                            stack.pop_back();
                            onStack[w] = false;
                            scc.push_back(w);
                        } while (w != v);
                        bool selfLoop = std::find(g[v].begin(), g[v].end(), v) != g[v].end();
                        if (scc.size() > 1 || selfLoop)
                            for (size_t x : scc)
                                result[x] = true;
                    }
                    work.pop_back();
                    if (!work.empty())
                        low[work.back().v] = std::min(low[work.back().v], low[v]);
                }
            }
            return result;
        }

        void findRecursion()
        {
            recursive = onCycles(callGraph(true));
            std::vector<bool> other = onCycles(callGraph(false));
            for (size_t i = 0; i < m.funcs.size(); ++i)
                if (other[i])
                    fail("recursion in device code (" + (m.funcs[i].name.empty() ? std::to_string(i) : m.funcs[i].name) +
                         "): WGSL has no recursion");
        }

        void chooseOutlined()
        {
            size_t n = m.funcs.size() + programKinds().size();
            outlined.assign(n, false);
            entryLabel.assign(n, 0);
            // The functions called from outside: ray generation; in modules
            // without (of programs that other modules' traces call), the
            // programs, and in modules of kernels these
            machineEntry.assign(m.funcs.size(), false);
            std::vector<size_t> roots;
            bool rayGen = false;
            for (const Program& p : m.programs)
                rayGen = rayGen || programKinds()[p.kind].kind == std::string("RayGen");
            for (size_t i = m.numImportedFuncs; i < m.funcs.size() && rayGen; ++i)
                if (m.funcs[i].name == "fakeOwlDeviceRayGen")
                    roots.push_back(i);
            if (!rayGen)
            {
                for (const Program& p : m.programs)
                    if (std::find(roots.begin(), roots.end(), p.func) == roots.end())
                        roots.push_back(p.func);
                for (const Kernel& k : m.kernels)
                    roots.push_back(k.func);
            }
            for (size_t r : roots)
                machineEntry[r] = true;
            for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
                if (m.funcs[i].name.rfind("fakeOwlDevice", 0) == 0)
                    machineEntry[i] = true;
            auto isRoot = [&](size_t v) { return std::find(roots.begin(), roots.end(), v) != roots.end(); };
            // Functions marked to be outlined (__noinline__ in device code,
            // see fake/cuda.h); none: what the budget asks for
            std::vector<size_t> marked;
            for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
                if (m.funcs[i].name.find("fakeOwlOutline") != std::string::npos)
                    marked.push_back(i);
            if (roots.empty() || (outlineBudget <= 0 && marked.empty()))
                return;

            // calls (and how many) of each node; without the traces of
            // functions on cycles, which makes the graph acyclic
            std::vector<std::map<size_t, int>> calls(n);
            std::vector<uint64_t> own(n, 0);
            std::vector<std::set<size_t>> callsInLoops(n);
            for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
            {
                own[i] = m.funcs[i].code.size();
                std::vector<bool> inLoop; // (of the open constructs)
                for (const Instr& in : m.funcs[i].code)
                {
                    if (in.op == 0x02 || in.op == 0x03 || in.op == 0x04) // block, loop, if
                        inLoop.push_back(in.op == 0x03 || (!inLoop.empty() && inLoop.back()));
                    else if (in.op == 0x0b && !inLoop.empty()) // end
                        inLoop.pop_back();
                    if (in.op != 0x10)
                        continue;
                    uint32_t callee = uint32_t(in.imm);
                    if (callee == traceFunc && recursive[i])
                        continue;
                    int k = dispatchKind(callee);
                    if (k < 0 && m.funcs[callee].imported)
                        continue;
                    size_t node = k >= 0 ? dispatchNode(size_t(k)) : callee;
                    ++calls[i][node];
                    if (!inLoop.empty() && inLoop.back())
                        callsInLoops[i].insert(node);
                }
            }
            for (const Program& p : m.programs)
                if (rayGen)
                {
                    ++calls[dispatchNode(p.kind)][p.func];
                    ++own[dispatchNode(p.kind)];
                }

            // callers first, and sizes inlined
            std::vector<size_t> order;
            std::vector<int> state(n, 0);
            std::vector<std::pair<size_t, std::map<size_t, int>::const_iterator>> work;
            size_t nextRoot = 0;
            while (!work.empty() || nextRoot < roots.size())
            {
                if (work.empty())
                {
                    size_t r = roots[nextRoot++];
                    if (state[r] == 0)
                    {
                        state[r] = 1;
                        work.push_back({ r, calls[r].begin() });
                    }
                    continue;
                }
                auto& [v, it] = work.back();
                if (it != calls[v].end())
                {
                    size_t c = (it++)->first;
                    if (state[c] == 0)
                    {
                        state[c] = 1;
                        work.push_back({ c, calls[c].begin() });
                    }
                    continue;
                }
                order.push_back(v);
                work.pop_back();
            }
            std::vector<double> full(n, 0.0); // (order is callees first)
            for (size_t v : order)
            {
                full[v] = double(own[v]);
                for (auto& [c, cnt] : calls[v])
                    full[v] += cnt * full[c];
            }
            std::reverse(order.begin(), order.end());

            // called in loops, or by functions that are
            std::vector<bool> hot(n, false);
            for (size_t v : order)
                for (auto& [c, cnt] : calls[v])
                    if (hot[v] || callsInLoops[v].count(c) != 0)
                        hot[c] = true;

            // The kernel's size: the code of the root and of each outlined
            // node, with the calls of the others inlined. (Without ray
            // generation, of the biggest root: a launch has the programs it
            // uses, often one of several for as many data types, and
            // kernels are compiled one by one)
            std::vector<size_t> calleesFirst(order.rbegin(), order.rend());
            auto kernelSize = [&](const std::vector<bool>& out) {
                std::vector<double> inl(n, 0.0);
                double total = 0.0, biggestRoot = 0.0;
                for (size_t v : calleesFirst)
                {
                    inl[v] = double(own[v]);
                    for (auto& [c, cnt] : calls[v])
                        inl[v] += cnt * (out[c] ? 4.0 : inl[c]);
                    if (out[v] || (rayGen && isRoot(v)))
                        total += inl[v];
                    else if (isRoot(v))
                        biggestRoot = std::max(biggestRoot, inl[v]);
                }
                return total + biggestRoot;
            };
            // a set of outlined nodes with another, and its callers (only
            // the machine can call into it)
            std::vector<std::vector<size_t>> g = callGraph(true), callers(n);
            for (size_t v = 0; v < (rayGen ? n : m.funcs.size()); ++v)
                for (size_t c : g[v])
                    callers[c].push_back(v);
            auto with = [&](std::vector<bool> out, size_t f) {
                std::vector<size_t> todo{ f };
                while (!todo.empty())
                {
                    size_t v = todo.back();
                    todo.pop_back();
                    if (out[v])
                        continue;
                    out[v] = true;
                    for (size_t c : callers[v])
                        todo.push_back(c);
                }
                return out;
            };
            // Greedily, what makes the kernel smallest, until it is within
            // the budget (or nothing does)
            double size = kernelSize(outlined);
            if (!marked.empty())
            {
                size_t reached = 0;
                for (size_t f : marked)
                    if (state[f] != 0) // (called by the kernel)
                    {
                        outlined = with(outlined, f);
                        ++reached;
                    }
                size_t total = size_t(std::count(outlined.begin(), outlined.end(), true));
                std::cerr << "fake_owl_wgsl: outlining " << reached << " of " << marked.size()
                          << " marked functions (" << total << " with their callers)\n";
                size = outlineBudget; // (no more)
            }
            // (functions called in loops last, see hotBudgets)
            bool allowHot = rayGen;
            while (!marked.empty() ? false : size > outlineBudget)
            {
                std::vector<bool> best;
                size_t bestFunc = 0;
                double bestSize = size * 0.99;
                for (size_t f : order)
                {
                    if (isRoot(f) || outlined[f] || full[f] < 64.0 || (hot[f] && !allowHot))
                        continue;
                    std::vector<bool> trial = with(outlined, f);
                    double s = kernelSize(trial);
                    if (s < bestSize)
                    {
                        bestSize = s;
                        bestFunc = f;
                        best = std::move(trial);
                    }
                }
                if (best.empty())
                {
                    if (allowHot || size <= double(outlineBudget) * hotBudgets)
                        break;
                    allowHot = true;
                    continue;
                }
                if (std::getenv("FAKE_OWL_OUTLINE_VERBOSE"))
                    std::cerr << "fake_owl_wgsl: outlining " << unitName(bestFunc) << (hot[bestFunc] ? " (called in a loop)" : "")
                              << ": " << size << " -> " << bestSize << " instructions\n";
                outlined = std::move(best);
                size = bestSize;
                allowHot = rayGen || (allowHot && size > double(outlineBudget) * hotBudgets);
            }

            bool any = false;
            for (size_t v = 0; v < n; ++v)
            {
                if (!outlined[v])
                    continue;
                any = true;
                if (recursive[v])
                {
                    std::cerr << "fake_owl_wgsl: not outlining: an outlined function would be on a cycle of traces\n";
                    outlined.assign(n, false);
                    return;
                }
            }
            if (!any)
                return;
            for (size_t v = 0; v < n; ++v)
                if (outlined[v])
                    entryLabel[v] = ++nextLabel;
        }

        // The machine's name for a call graph node
        std::string unitName(size_t node) const
        {
            if (node < m.funcs.size())
                return funcNames[node];
            return std::string("imp_fakeOwlCall") + programKinds()[node - m.funcs.size()].kind;
        }

        // The node of a callee if it is outlined, or ~0
        size_t outlinedCallee(uint32_t callee) const
        {
            int k = dispatchKind(callee);
            size_t node = k >= 0 ? dispatchNode(size_t(k)) : (m.funcs[callee].imported ? ~size_t(0) : callee);
            return node != ~size_t(0) && outlined[node] ? node : ~size_t(0);
        }

        bool isRecursive(uint32_t func) const
        {
            int k = dispatchKind(func);
            return k >= 0 ? recursive[dispatchNode(size_t(k))] : recursive[func];
        }

        std::string nameAt(uint32_t func, int lvl) const
        {
            return lvl == 0 ? funcNames[func] : funcNames[func] + "_t" + std::to_string(lvl);
        }

        // The callee's name in a call from the function being written; ""
        // for a trace below maxTraceDepth
        std::string calleeName(uint32_t callee, bool callerRecursive) const
        {
            if (!isRecursive(callee) || !callerRecursive)
                return funcNames[callee];
            int lvl = level + (callee == traceFunc ? 1 : 0);
            return lvl < maxTraceDepth ? nameAt(callee, lvl) : std::string();
        }

        std::string globalName(uint32_t i) const
        {
            const Global& g = m.globals[i];
            if (g.name == "__stack_pointer")
                return "rt_stackPointer";
            return "g" + std::to_string(i);
        }

        void writeGlobals()
        {
            for (size_t i = 0; i < m.globals.size(); ++i)
            {
                const Global& g = m.globals[i];
                if (g.name == "__stack_pointer")
                    continue; // the runtime's
                std::string init;
                if (g.type == I32)
                    init = std::to_string(uint32_t(g.ival)) + "u";
                else if (g.type == I64)
                    init = "vec2u(" + std::to_string(uint32_t(g.ival)) + "u, " + std::to_string(uint32_t(uint64_t(g.ival) >> 32)) + "u)";
                else
                    init = floatLiteral(g.fval);
                out << (g.mut ? "var<private> " : "const ") << globalName(uint32_t(i)) << ": " << wgslType(g.type)
                    << " = " << init << ";\n";
            }
            out << '\n';
        }

        // --- one function ---

        struct Ctl
        {
            int kind = 0; // 0 block, 1 loop, 2 if, 3 function
            VT result = NONE;
            std::string resVar;
            bool emitted = false; // a WGSL loop (it is a branch target)
            bool escaped = false; // a branch to an outer construct passes through it
            bool branchedTo = false;
            bool hasElse = false;
            bool thenLive = false; // the then branch falls through
            size_t height = 0;
            int id = 0;
            bool flat = false;      // machine: a construct of cases (not WGSL)
            uint32_t label = 0;     // machine: of the end (loop: head)
            uint32_t elseLabel = 0; // machine: of an if's else branch
        };

        struct FuncState
        {
            const Func* f = nullptr;
            const FuncType* type = nullptr;
            std::vector<VT> localTypes;
            std::vector<std::string> stack;
            std::vector<VT> stackTypes;
            std::vector<Ctl> ctls;
            std::vector<bool> targeted; // by instruction index (openers)
            std::ostringstream body;
            int indent = 1;
            int temps = 0;
            int nextId = 1;
            bool dead = false;
            int skip = 0; // nesting depth of dead code being skipped
            bool jumped = false; // the last line emitted was a jump

            // Values known to be addresses on the device stack (derived
            // from __stack_pointer), by temporary's name; locals that only
            // ever hold such addresses (assumed, and checked: a function
            // is written again without a local found to hold others)
            std::set<std::string> stackValues;
            std::set<uint32_t> stackLocals;
            // the function's promoted frame slots (see Frames), or none
            const Frames::Result* frame = nullptr;
            bool stackLocalsChanged = false;

            // written into the machine (see outlineBudget): names of
            // the function's variables start with lp
            bool machine = false;
            std::string lp;
            bool open = false; // a case of the machine is being written
            std::vector<bool> split; // by opener: contains outlined calls

            // Locals that are only used in one case, and set first there
            // (not in structured code), are that case's own variables
            // (machine state otherwise, live in all of the machine)
            std::vector<int> localCase; // -1 unused, -2 several cases
            std::vector<bool> localSetFirst;
            std::vector<size_t> caseStart; // offset of each case's body
        };

        void line(FuncState& s, const std::string& text)
        {
            for (int i = 0; i < s.indent; ++i)
                s.body << "  ";
            s.body << text << '\n';
            s.jumped = text == "break;" || text == "continue;" || text == "return;"
                || text.compare(0, 7, "return ") == 0;
        }

        std::string pop(FuncState& s)
        {
            if (s.stack.empty())
                fail("stack underflow in " + s.f->name);
            std::string v = s.stack.back();
            s.stack.pop_back();
            s.stackTypes.pop_back();
            return v;
        }

        void push(FuncState& s, VT t, const std::string& v)
        {
            s.stack.push_back(v);
            s.stackTypes.push_back(t);
        }

        // Evaluates expr now (into a let), pushes the result
        void pushTemp(FuncState& s, VT t, const std::string& expr)
        {
            std::string name = "v" + std::to_string(s.temps++);
            line(s, "let " + name + ": " + wgslType(t) + " = " + expr + ";");
            push(s, t, name);
        }

        VT blockResult(int64_t bt)
        {
            if (bt == NONE)
                return NONE;
            if (bt >= 0x1000)
            {
                const FuncType& t = m.types[size_t(bt - 0x1000)];
                if (!t.params.empty() || t.results.size() > 1)
                    fail("blocks with parameters or several results are not supported");
                return t.results.empty() ? NONE : t.results[0];
            }
            return VT(bt);
        }

        void markTargets(FuncState& s)
        {
            const std::vector<Instr>& code = s.f->code;
            s.targeted.assign(code.size(), false);
            std::vector<int> openers{ -1 };
            for (size_t i = 0; i < code.size(); ++i)
            {
                const Instr& in = code[i];
                auto target = [&](uint32_t depth) {
                    if (depth >= openers.size())
                        fail("bad branch depth");
                    int t = openers[openers.size() - 1 - depth];
                    if (t >= 0)
                        s.targeted[size_t(t)] = true;
                };
                switch (in.op)
                {
                case 0x02: case 0x03: case 0x04: openers.push_back(int(i)); break;
                case 0x0b: openers.pop_back(); break;
                case 0x0c: case 0x0d: target(uint32_t(in.imm)); break;
                case 0x0e: for (uint32_t d : in.table) target(d); break;
                default: break;
                }
            }
        }

        // The statements that branch to the construct depth levels out
        // (the value for its result, if any, on top of the stack)
        void branch(FuncState& s, uint32_t depth)
        {
            if (s.machine && (depth + 1 == s.ctls.size() || s.ctls[s.ctls.size() - 1 - depth].flat))
            {
                // out of structured code in the machine: set pc, leave the case
                if (depth + 1 == s.ctls.size())
                {
                    if (!s.type->results.empty())
                        line(s, s.lp + "ret = " + s.stack.back() + ";");
                    line(s, "pc = " + s.lp + "ra;");
                }
                else
                {
                    Ctl& t = s.ctls[s.ctls.size() - 1 - depth];
                    if (t.kind != 1)
                    {
                        t.branchedTo = true;
                        if (t.result != NONE)
                            line(s, t.resVar + " = " + s.stack.back() + ";");
                    }
                    for (size_t i = 0; i < t.height; ++i)
                    {
                        std::string slot = slotName(s, i);
                        if (s.stack[i] != slot)
                            line(s, slot + " = " + s.stack[i] + ";");
                    }
                    line(s, "pc = " + std::to_string(t.label) + "u;");
                }
                leaveCase(s, depth);
                return;
            }
            if (depth + 1 == s.ctls.size()) // the function: return
            {
                if (s.type->results.empty())
                    line(s, "return;");
                else
                    line(s, "return " + s.stack.back() + ";");
                return;
            }
            Ctl& t = s.ctls[s.ctls.size() - 1 - depth];
            if (t.kind != 1 && t.result != NONE)
                line(s, t.resVar + " = " + s.stack.back() + ";");
            if (t.kind != 1)
                t.branchedTo = true;
            int crossed = 0;
            for (size_t i = s.ctls.size() - depth; i < s.ctls.size(); ++i)
            {
                if (s.ctls[i].emitted)
                {
                    s.ctls[i].escaped = true;
                    ++crossed;
                }
            }
            if (crossed == 0)
                line(s, t.kind == 1 ? "continue;" : "break;");
            else
            {
                line(s, "brk = " + std::to_string(t.id) + "u;");
                line(s, "break;");
            }
        }

        // After an emitted loop that branches pass through: on to the
        // next emitted construct out
        void propagate(FuncState& s)
        {
            for (size_t i = s.ctls.size(); i-- > 0;)
            {
                Ctl& e = s.ctls[i];
                if (e.flat)
                {
                    // (only a branch out of the case gets here)
                    line(s, "if (brk != 0u) { brk = 0u; break; }");
                    return;
                }
                if (!e.emitted)
                    continue;
                line(s, "if (brk == " + std::to_string(e.id) + "u) { brk = 0u; " + (e.kind == 1 ? "continue;" : "break;")
                        + " } else if (brk != 0u) { break; }");
                return;
            }
            fail("internal error: a branch leaves the function");
        }

        // The address space of the last address addr() returned
        enum Space { SpAny, SpHeap, SpData, SpStack, SpHeapData };
        Space lastSpace = SpAny;

        std::string addr(FuncState& s, const Instr& in)
        {
            std::string a = pop(s);
            uint32_t c;
            lastSpace = SpAny;
            if (isStack(s, a))
                lastSpace = SpStack;
            else if (isConst(a, c))
            {
                uint32_t full = c + uint32_t(in.imm);
                lastSpace = full >= 0xF0000000u ? SpStack : full >= 0xE0000000u ? SpData : SpHeap;
                return std::to_string(full) + "u";
            }
            else if (!s.f->code.empty() && &in >= &s.f->code.front() && &in <= &s.f->code.back())
            {
                // (an offset keeps the space: objects do not straddle them)
                switch (Spaces::spacesOf(spaces.site(size_t(s.f - &m.funcs.front()), size_t(&in - &s.f->code.front()))))
                {
                case Spaces::H: lastSpace = SpHeap; break;
                case Spaces::D: lastSpace = SpData; break;
                case Spaces::S: lastSpace = SpStack; break;
                case Spaces::H | Spaces::D: lastSpace = SpHeapData; break;
                default: break;
                }
            }
            if (in.imm == 0)
                return a;
            return "(" + a + " + " + std::to_string(uint32_t(in.imm)) + "u)";
        }

        // Word access functions (ldw, stw, ld64w, st64w) for the last
        // address, when its space is known
        std::string spaced(const std::string& fn)
        {
            std::string r = fn;
            switch (lastSpace)
            {
            case SpStack: r += "S"; break;
            case SpData: r += "D"; break;
            case SpHeap: r += "H"; break;
            case SpHeapData: r += "HD"; break;
            default: break;
            }
            ++spaceCounts[r];
            return r;
        }

        // A store, checked with --debug-stores (bad ones are skipped)
        // A word of a promoted frame slot: fw<word from the frame's start>
        static std::string frameWord(const FuncState& s, int64_t w)
        {
            return "fw" + std::to_string(w - (s.frame->base >> 2));
        }

        // An access to a promoted frame slot (see Frames): to its words
        void frameAccess(FuncState& s, size_t ip, const Instr& in)
        {
            int64_t o = s.frame->accesses[ip].first;
            std::string w0 = frameWord(s, o >> 2), w1 = frameWord(s, (o >> 2) + 1);
            std::string sh = std::to_string(uint32_t(o & 3) * 8u) + "u";
            std::string b8 = "((" + w0 + " >> " + sh + ") & 255u)", b16 = "((" + w0 + " >> " + sh + ") & 65535u)";
            auto narrow = [&](const std::string& v, const char* mask) {
                line(s, w0 + " = (" + w0 + " & ~(" + mask + " << " + sh + ")) | ((" + v + " & " + mask + ") << " + sh + ");");
            };
            if (in.op <= 0x35)
            {
                pop(s); // (the address)
                switch (in.op)
                {
                case 0x28: pushTemp(s, I32, w0); break;
                case 0x29: pushTemp(s, I64, "vec2u(" + w0 + ", " + w1 + ")"); break;
                case 0x2a: pushTemp(s, F32, "bitcast<f32>(" + w0 + ")"); break;
                case 0x2b: pushTemp(s, F64, "f64BitsToF32(vec2u(" + w0 + ", " + w1 + "))"); break;
                case 0x2c: pushTemp(s, I32, "sext8(" + b8 + ")"); break;
                case 0x2d: pushTemp(s, I32, b8); break;
                case 0x2e: pushTemp(s, I32, "sext16(" + b16 + ")"); break;
                case 0x2f: pushTemp(s, I32, b16); break;
                case 0x30: pushTemp(s, I64, "i64ExtendS(sext8(" + b8 + "))"); break;
                case 0x31: pushTemp(s, I64, "vec2u(" + b8 + ", 0u)"); break;
                case 0x32: pushTemp(s, I64, "i64ExtendS(sext16(" + b16 + "))"); break;
                case 0x33: pushTemp(s, I64, "vec2u(" + b16 + ", 0u)"); break;
                case 0x34: pushTemp(s, I64, "i64ExtendS(" + w0 + ")"); break;
                case 0x35: pushTemp(s, I64, "vec2u(" + w0 + ", 0u)"); break;
                }
                return;
            }
            std::string v = pop(s);
            pop(s); // (the address)
            switch (in.op)
            {
            case 0x36: line(s, w0 + " = " + v + ";"); break;
            case 0x37: line(s, w0 + " = " + v + ".x;"); line(s, w1 + " = " + v + ".y;"); break;
            case 0x38: line(s, w0 + " = bitcast<u32>(" + v + ");"); break;
            case 0x39:
            {
                std::string t = "ft" + std::to_string(s.temps++);
                line(s, "let " + t + " = f32ToF64Bits(" + v + ");");
                line(s, w0 + " = " + t + ".x;");
                line(s, w1 + " = " + t + ".y;");
                break;
            }
            case 0x3a: narrow(v, "255u"); break;
            case 0x3b: narrow(v, "65535u"); break;
            case 0x3c: narrow(v + ".x", "255u"); break;
            case 0x3d: narrow(v + ".x", "65535u"); break;
            case 0x3e: line(s, w0 + " = " + v + ".x;"); break;
            }
        }

        void store(FuncState& s, const std::string& a, const std::string& text)
        {
            if (!debugStores)
            {
                line(s, text);
                return;
            }
            line(s, "if (dbgSt(" + a + ", " + std::to_string(storeSites.size() + 1) + "u)) { " + text + " }");
            storeSites.push_back(s.f->name);
        }

        void unary(FuncState& s, VT t, const std::string& pre, const std::string& post = ")")
        {
            std::string a = pop(s);
            pushTemp(s, t, pre + a + post);
        }

        void binary(FuncState& s, VT t, const std::string& fn)
        {
            std::string b = pop(s), a = pop(s);
            pushTemp(s, t, fn + "(" + a + ", " + b + ")");
        }

        static bool isConst(const std::string& v, uint32_t& value)
        {
            if (v.size() < 2 || v.back() != 'u' || !std::isdigit((unsigned char)v[0]))
                return false;
            for (size_t i = 0; i + 1 < v.size(); ++i)
                if (!std::isdigit((unsigned char)v[i]))
                    return false;
            value = uint32_t(std::stoull(v.substr(0, v.size() - 1)));
            return true;
        }

        static bool isStack(const FuncState& s, const std::string& v)
        {
            return s.stackValues.count(v) != 0;
        }

        void tagStack(FuncState& s)
        {
            s.stackValues.insert(s.stack.back());
        }

        void infix(FuncState& s, VT t, const std::string& op)
        {
            std::string b = pop(s), a = pop(s);
            pushTemp(s, t, "(" + a + " " + op + " " + b + ")");
        }

        void compare(FuncState& s, const std::string& op, const std::string& cast = "")
        {
            std::string b = pop(s), a = pop(s);
            if (!cast.empty())
            {
                a = cast + "(" + a + ")";
                b = cast + "(" + b + ")";
            }
            pushTemp(s, I32, "select(0u, 1u, " + a + " " + op + " " + b + ")");
        }

        void writeFunction(size_t index)
        {
            const Func& f = m.funcs[index];
            const FuncType& ft = m.types[f.type];
            // Locals that may hold device stack addresses: all but the
            // parameters at first, fewer each time one is found not to
            std::set<uint32_t> stackLocals;
            for (size_t i = ft.params.size(); i < ft.params.size() + f.locals.size(); ++i)
                stackLocals.insert(uint32_t(i));
            size_t sites = storeSites.size();
            uint32_t labels = nextLabel;
            for (;;)
            {
                storeSites.resize(sites);
                nextLabel = labels;
                FuncState s;
                s.stackLocals = stackLocals;
                writeFunction(index, s);
                if (!s.stackLocalsChanged)
                    return;
                stackLocals = s.stackLocals;
            }
        }

        void writeFunction(size_t index, FuncState& s)
        {
            const Func& f = m.funcs[index];
            s.f = &f;
            s.type = &m.types[f.type];
            s.localTypes = s.type->params;
            s.localTypes.insert(s.localTypes.end(), f.locals.begin(), f.locals.end());
            markTargets(s);

            Ctl fn;
            fn.kind = 3;
            fn.result = s.type->results.empty() ? NONE : s.type->results[0];
            s.ctls.push_back(fn);

            s.machine = outlined[index];
            if (promoteFrames && !s.machine && frames.results[index].ok && !frames.results[index].words.empty())
                s.frame = &frames.results[index];
            if (s.machine)
            {
                s.ctls.back().flat = true;
                markSplits(s);
                declare("brk", I32);
                s.lp = funcNames[index] + "_";
                for (size_t i = 0; i < s.type->params.size(); ++i)
                    declare(s.lp + "l" + std::to_string(i), s.localTypes[i]);
                s.localCase.assign(s.localTypes.size(), -1);
                s.localSetFirst.assign(s.localTypes.size(), false);
                declare(s.lp + "ra", I32);
                if (fn.result != NONE)
                    declare(s.lp + "ret", fn.result);
                openCase(s, entryLabel[index]);
            }

            const std::vector<Instr>& code = f.code;
            for (size_t ip = 0; ip < code.size(); ++ip)
            {
                const Instr& in = code[ip];
                if (s.dead)
                {
                    if (in.op == 0x02 || in.op == 0x03 || in.op == 0x04)
                    {
                        ++s.skip;
                        continue;
                    }
                    if (in.op == 0x0b && s.skip > 0)
                    {
                        --s.skip;
                        continue;
                    }
                    if (in.op != 0x0b && in.op != 0x05)
                        continue;
                    if (in.op == 0x05 && s.skip > 0)
                        continue;
                }
                writeInstr(s, ip, in);
            }

            if (s.stackLocalsChanged)
                return; // written again
            if (s.machine)
            {
                if (s.open)
                    fail("internal error: the machine's code of " + f.name + " falls off its end");
                std::map<size_t, std::string> inserts; // by case
                for (size_t i = s.type->params.size(); i < s.localTypes.size(); ++i)
                {
                    std::string name = s.lp + "l" + std::to_string(i);
                    int c = s.localCase[i];
                    if (c == -1)
                        continue;
                    if (c >= 0 && s.localSetFirst[i])
                        inserts[size_t(c)] += "        var " + name + ": " + wgslType(s.localTypes[i]) + ";\n";
                    else
                    {
                        declare(name, s.localTypes[i]);
                        inserts[0] += "        " + name + " = " + zero(s.localTypes[i]) + ";\n";
                    }
                }
                std::string body = s.body.str();
                for (auto it = inserts.rbegin(); it != inserts.rend(); ++it)
                    body.insert(s.caseStart[it->first], it->second);
                machineCases << "      // " << funcNames[index] << "\n" << body;
                return;
            }
            out << "fn " << nameAt(uint32_t(index), level) << "(";
            for (size_t i = 0; i < s.type->params.size(); ++i)
                out << (i ? ", " : "") << "p" << i << ": " << wgslType(s.type->params[i]);
            out << ")";
            if (!s.type->results.empty())
                out << " -> " << wgslType(s.type->results[0]);
            out << "\n{\n";
            for (size_t i = 0; i < s.localTypes.size(); ++i)
            {
                out << "  var l" << i << ": " << wgslType(s.localTypes[i]) << " = ";
                if (i < s.type->params.size())
                    out << "p" << i;
                else
                    out << zero(s.localTypes[i]);
                out << ";\n";
            }
            out << "  var brk: u32 = 0u;\n";
            if (s.frame)
                for (int64_t w : s.frame->words)
                    out << "  var " << frameWord(s, w) << ": u32 = 0u;\n";
            out << s.body.str();
            out << "}\n\n";
        }

        // --- the machine (see outlineBudget) ---

        void declare(const std::string& name, VT t)
        {
            if (machineDeclared.insert(name).second)
                machineVars.push_back({ name, t });
        }

        // Where values on the operand stack go between cases
        std::string slotName(FuncState& s, size_t i)
        {
            VT t = s.stackTypes[i];
            std::string name = s.lp + "s" + std::to_string(i) + (t == I32 ? "i" : t == I64 ? "l" : "f");
            declare(name, t);
            return name;
        }

        // The operand stack's lowest count values into their slots
        void spill(FuncState& s, size_t count)
        {
            for (size_t i = 0; i < count && i < s.stack.size(); ++i)
            {
                std::string name = slotName(s, i);
                if (s.stack[i] != name)
                {
                    line(s, name + " = " + s.stack[i] + ";");
                    s.stack[i] = name;
                }
            }
        }

        // Which constructs contain calls to outlined functions (those are
        // written as cases, the others as structured WGSL)
        void markSplits(FuncState& s)
        {
            const std::vector<Instr>& code = s.f->code;
            s.split.assign(code.size(), false);
            std::vector<size_t> openers;
            for (size_t i = 0; i < code.size(); ++i)
            {
                const Instr& in = code[i];
                if (in.op == 0x02 || in.op == 0x03 || in.op == 0x04)
                    openers.push_back(i);
                else if (in.op == 0x0b && !openers.empty())
                    openers.pop_back();
                else if (in.op == 0x10 && outlinedCallee(uint32_t(in.imm)) != ~size_t(0))
                    for (size_t o : openers)
                        s.split[o] = true;
            }
        }

        // From structured code in a case, after pc is set: out of the
        // case (break leaves the machine's switch, from WGSL loops of the
        // constructs crossed by way of brk)
        void leaveCase(FuncState& s, uint32_t depth)
        {
            int crossed = 0;
            for (size_t i = s.ctls.size() - depth; i < s.ctls.size(); ++i)
                if (!s.ctls[i].flat && s.ctls[i].emitted)
                {
                    s.ctls[i].escaped = true;
                    ++crossed;
                }
            if (crossed > 0)
                line(s, "brk = 4294967295u;");
            line(s, "break;");
        }

        void localAccess(FuncState& s, uint32_t local, bool set)
        {
            if (local < s.type->params.size())
                return;
            int c = int(s.caseStart.size()) - 1;
            int& lc = s.localCase[local];
            if (lc == -1)
            {
                lc = c;
                s.localSetFirst[local] = set && !inStructured(s);
            }
            else if (lc != c)
                lc = -2;
        }

        bool inStructured(const FuncState& s) const
        {
            return !s.ctls.back().flat;
        }

        // Starts the case of a label; the operand stack (its height set)
        // is in its slots
        void openCase(FuncState& s, uint32_t label)
        {
            if (s.open) // (dead: structured code before left the case)
                closeCase(s);
            s.indent = 3;
            line(s, "case " + std::to_string(label) + "u: {");
            s.indent = 4;
            s.caseStart.push_back(size_t(s.body.tellp()));
            for (size_t i = 0; i < s.stack.size(); ++i)
                s.stack[i] = slotName(s, i);
            s.open = true;
            s.dead = false;
        }

        // Ends the open case (its last statements set pc)
        void closeCase(FuncState& s)
        {
            s.indent = 3;
            line(s, "}");
            s.open = false;
            s.dead = true;
        }

        void jumpTo(FuncState& s, uint32_t label)
        {
            line(s, "pc = " + std::to_string(label) + "u;");
            closeCase(s);
        }

        // Statements that branch depth constructs out (a block's or the
        // function's result on top of the stack), for the machine
        std::string machineJump(FuncState& s, uint32_t depth)
        {
            if (depth + 1 == s.ctls.size())
            {
                std::string r = s.type->results.empty() ? "" : s.lp + "ret = " + s.stack.back() + "; ";
                return r + "pc = " + s.lp + "ra;";
            }
            Ctl& t = s.ctls[s.ctls.size() - 1 - depth];
            std::string r;
            if (t.kind != 1)
            {
                t.branchedTo = true;
                if (t.result != NONE)
                    r = t.resVar + " = " + s.stack.back() + "; ";
            }
            return r + "pc = " + std::to_string(t.label) + "u;";
        }

        // Control flow (and calls to outlined functions) of a function in
        // the machine: every construct boundary that is branched to is a
        // label, starting a case; false if in is none of those
        bool machineInstr(FuncState& s, size_t ip, const Instr& in)
        {
            switch (in.op)
            {
            case 0x00: // unreachable
                line(s, "pc = " + s.lp + "ra;");
                if (inStructured(s))
                {
                    leaveCase(s, uint32_t(s.ctls.size() - 1));
                    s.dead = true;
                    return true;
                }
                closeCase(s);
                return true;
            case 0x02: case 0x03: case 0x04:
            {
                if (!s.split[ip])
                    return false;
                Ctl c;
                c.flat = true;
                c.kind = in.op == 0x02 ? 0 : in.op == 0x03 ? 1 : 2;
                c.result = blockResult(in.imm);
                c.emitted = s.targeted[ip] || c.kind == 2;
                c.id = s.nextId++;
                std::string cond;
                if (c.kind == 2)
                    cond = pop(s);
                if (c.result != NONE && c.kind != 1)
                {
                    c.resVar = s.lp + "r" + std::to_string(c.id);
                    declare(c.resVar, c.result);
                }
                c.height = s.stack.size();
                if (c.emitted)
                    c.label = ++nextLabel;
                if (c.kind == 1 && c.emitted)
                {
                    spill(s, s.stack.size());
                    jumpTo(s, c.label);
                    openCase(s, c.label);
                }
                else if (c.kind == 2)
                {
                    c.elseLabel = ++nextLabel;
                    uint32_t then = ++nextLabel;
                    spill(s, s.stack.size());
                    line(s, "if (" + cond + " != 0u) { pc = " + std::to_string(then) + "u; } else { pc = "
                            + std::to_string(c.elseLabel) + "u; }");
                    closeCase(s);
                    openCase(s, then);
                }
                s.ctls.push_back(c);
                return true;
            }
            case 0x05: // else
            {
                if (inStructured(s))
                    return false;
                Ctl& c = s.ctls.back();
                c.thenLive = !s.dead;
                if (!s.dead)
                {
                    if (c.result != NONE)
                        line(s, c.resVar + " = " + pop(s) + ";");
                    spill(s, c.height);
                    jumpTo(s, c.label);
                }
                s.stack.resize(c.height);
                s.stackTypes.resize(c.height);
                c.hasElse = true;
                openCase(s, c.elseLabel);
                return true;
            }
            case 0x0b: // end
            {
                if (inStructured(s))
                    return false;
                Ctl c = s.ctls.back();
                bool fallthrough = !s.dead;
                if (c.kind == 3)
                {
                    if (fallthrough)
                    {
                        if (c.result != NONE)
                            line(s, s.lp + "ret = " + pop(s) + ";");
                        line(s, "pc = " + s.lp + "ra;");
                    }
                    if (s.open)
                        closeCase(s);
                    return true;
                }
                s.ctls.pop_back();
                if (c.kind == 1 || !c.emitted)
                {
                    // falls through (a loop's end is not branched to)
                    if (!fallthrough)
                    {
                        s.stack.resize(c.height);
                        s.stackTypes.resize(c.height);
                    }
                    return true;
                }
                if (fallthrough)
                {
                    if (c.result != NONE)
                        line(s, c.resVar + " = " + pop(s) + ";");
                    spill(s, c.height);
                    jumpTo(s, c.label);
                }
                s.stack.resize(c.height);
                s.stackTypes.resize(c.height);
                if (c.kind == 2 && !c.hasElse)
                {
                    openCase(s, c.elseLabel); // the condition was false
                    jumpTo(s, c.label);
                }
                bool reachable = fallthrough || c.branchedTo || (c.kind == 2 && (!c.hasElse || c.thenLive));
                if (reachable)
                {
                    openCase(s, c.label);
                    if (c.result != NONE)
                        pushTemp(s, c.result, c.resVar);
                }
                return true;
            }
            case 0x0c:
            {
                if (inStructured(s))
                    return false;
                spill(s, s.stack.size());
                line(s, machineJump(s, uint32_t(in.imm)));
                closeCase(s);
                return true;
            }
            case 0x0d:
            {
                if (inStructured(s))
                    return false;
                std::string c = pop(s);
                spill(s, s.stack.size());
                uint32_t next = ++nextLabel;
                line(s, "if (" + c + " != 0u) { " + machineJump(s, uint32_t(in.imm)) + " } else { pc = "
                        + std::to_string(next) + "u; }");
                closeCase(s);
                openCase(s, next);
                return true;
            }
            case 0x0e:
            {
                if (inStructured(s))
                    return false;
                std::string idx = pop(s);
                spill(s, s.stack.size());
                for (size_t i = 0; i + 1 < in.table.size(); ++i)
                    line(s, std::string(i ? "} else " : "") + "if (" + idx + " == " + std::to_string(i) + "u) { "
                            + machineJump(s, in.table[i]));
                if (in.table.size() > 1)
                    line(s, "} else { " + machineJump(s, in.table.back()) + " }");
                else
                    line(s, machineJump(s, in.table.back()));
                closeCase(s);
                return true;
            }
            case 0x0f: // return
                if (inStructured(s))
                {
                    branch(s, uint32_t(s.ctls.size() - 1));
                    s.dead = true;
                    return true;
                }
                if (!s.type->results.empty())
                    line(s, s.lp + "ret = " + pop(s) + ";");
                line(s, "pc = " + s.lp + "ra;");
                closeCase(s);
                return true;
            case 0x10:
            {
                uint32_t callee = uint32_t(in.imm);
                size_t node = outlinedCallee(callee);
                if (node == ~size_t(0))
                    return false;
                const FuncType& t = m.types[m.funcs[callee].type];
                std::vector<std::string> args(t.params.size());
                for (size_t i = t.params.size(); i-- > 0;)
                    args[i] = pop(s);
                spill(s, s.stack.size());
                std::string cp = unitName(node) + "_";
                for (size_t i = 0; i < args.size(); ++i)
                {
                    declare(cp + "l" + std::to_string(i), t.params[i]);
                    line(s, cp + "l" + std::to_string(i) + " = " + args[i] + ";");
                }
                uint32_t cont = ++nextLabel;
                declare(cp + "ra", I32);
                line(s, cp + "ra = " + std::to_string(cont) + "u;");
                jumpTo(s, entryLabel[node]);
                openCase(s, cont);
                if (!t.results.empty())
                {
                    declare(cp + "ret", t.results[0]);
                    pushTemp(s, t.results[0], cp + "ret");
                }
                return true;
            }
            default:
                return false;
            }
        }

        // The machine's cases of an outlined dispatch of program kind k
        void writeMachineDispatch(size_t k)
        {
            size_t node = dispatchNode(k);
            std::string dp = unitName(node) + "_";
            declare(dp + "l0", I32);
            declare(dp + "ra", I32);
            uint32_t ret = ++nextLabel;
            std::ostringstream& o = machineCases;
            o << "      // " << unitName(node) << "\n      case " << entryLabel[node] << "u: {\n        switch " << dp
              << "l0 {\n";
            for (const Program& p : m.programs)
            {
                if (p.kind != k)
                    continue;
                const std::string& pname = p.name;
                uint32_t idx = p.func;
                const FuncType& t = m.types[m.funcs[idx].type];
                o << "          case " << hex(programId(pname)) << "u: { // " << pname << "\n";
                std::string args;
                for (size_t i = 0; i < t.params.size(); ++i)
                {
                    std::string a = dp + "l" + std::to_string(i + 1);
                    declare(a, t.params[i]);
                    args += (i ? ", " : "") + a;
                }
                if (outlined[idx])
                {
                    std::string cp = funcNames[idx] + "_";
                    for (size_t i = 0; i < t.params.size(); ++i)
                        o << "            " << cp << "l" << i << " = " << dp << "l" << (i + 1) << ";\n";
                    o << "            " << cp << "ra = " << ret << "u;\n            pc = " << entryLabel[idx] << "u;\n";
                }
                else
                    o << "            " << funcNames[idx] << "(" << args << ");\n            pc = " << dp << "ra;\n";
                o << "          }\n";
            }
            o << "          default: { pc = " << dp << "ra; }\n        }\n      }\n";
            o << "      case " << ret << "u: { pc = " << dp << "ra; }\n";
        }

        // The machine, and the entry points that run it (the functions
        // the runtime calls, fakeOwlDevice*, get their arguments in a0...
        // as u32: the machine's state is its locals, Tint would give every
        // function pointers to module-scope variables otherwise)
        void writeMachine()
        {
            for (size_t k = 0; k < programKinds().size(); ++k)
                if (outlined[dispatchNode(k)])
                    writeMachineDispatch(k);
            std::ostringstream prologue, wrappers;
            for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
            {
                if (!outlined[i] || !machineEntry[i])
                    continue;
                const FuncType& t = m.types[m.funcs[i].type];
                if (!t.results.empty() || t.params.size() > 4)
                    fail("unexpected signature of " + m.funcs[i].name);
                std::string cp = funcNames[i] + "_", args;
                prologue << "    case " << entryLabel[i] << "u: {";
                wrappers << "fn " << funcNames[i] << "(";
                for (size_t p = 0; p < t.params.size(); ++p)
                {
                    std::string ps = std::to_string(p);
                    wrappers << (p ? ", " : "") << "p" << ps << ": " << wgslType(t.params[p]);
                    if (t.params[p] == I32)
                    {
                        prologue << " " << cp << "l" << ps << " = a" << ps << ";";
                        args += ", p" + ps;
                    }
                    else if (t.params[p] == F32 || t.params[p] == F64)
                    {
                        prologue << " " << cp << "l" << ps << " = bitcast<f32>(a" << ps << ");";
                        args += ", bitcast<u32>(p" + ps + ")";
                    }
                    else
                        fail("unexpected signature of " + m.funcs[i].name);
                }
                for (size_t p = t.params.size(); p < 4; ++p)
                    args += ", 0u";
                prologue << " }\n";
                wrappers << ")\n{\n  fakeOwlMachine(" << entryLabel[i] << "u" << args << ");\n}\n\n";
            }
            // The machine's state: in a loop over a switch, the compiler
            // has every variable that a case reads live in all of it, so
            // Metal's register allocation takes minutes for hundreds of
            // them. In arrays (indexed dynamically once, so they stay in
            // memory) values only live in registers within a case
            std::string cases = machineCases.str(), pro = prologue.str();
            std::ostringstream decls;
            {
                std::map<std::string, std::string> repl;
                size_t nu = 0, nf = 0, nl = 0;
                for (auto& [name, t] : machineVars)
                {
                    if (name == "brk")
                        continue;
                    if (t == I32)
                        repl[name] = "mu[" + std::to_string(nu++) + "]";
                    else if (t == I64)
                        repl[name] = "ml[" + std::to_string(nl++) + "]";
                    else
                        repl[name] = "mf[" + std::to_string(nf++) + "]";
                }
                auto substitute = [&](const std::string& text) {
                    std::string r;
                    r.reserve(text.size() + text.size() / 4);
                    for (size_t i = 0; i < text.size();)
                    {
                        char c = text[i];
                        if (std::isalpha((unsigned char)c) || c == '_')
                        {
                            size_t j = i;
                            while (j < text.size() && (std::isalnum((unsigned char)text[j]) || text[j] == '_'))
                                ++j;
                            std::string id = text.substr(i, j - i);
                            auto it = repl.find(id);
                            r += it != repl.end() ? it->second : id;
                            i = j;
                        }
                        else if (std::isdigit((unsigned char)c))
                        {
                            size_t j = i;
                            while (j < text.size() && (std::isalnum((unsigned char)text[j]) || text[j] == '_'))
                                ++j;
                            r.append(text, i, j - i);
                            i = j;
                        }
                        else
                            r += text[i++];
                    }
                    return r;
                };
                cases = substitute(cases);
                pro = substitute(pro);
                decls << "  var brk: u32;\n";
                auto pin = [&](const char* a, size_t k, const char* zero) {
                    decls << "  " << a << "[entry % " << std::max<size_t>(k, 1) << "u] = " << zero << ";\n";
                };
                decls << "  var mu: array<u32, " << std::max<size_t>(nu, 1) << ">;\n";
                pin("mu", nu, "0u");
                decls << "  var mf: array<f32, " << std::max<size_t>(nf, 1) << ">;\n";
                pin("mf", nf, "0.0");
                decls << "  var ml: array<vec2u, " << std::max<size_t>(nl, 1) << ">;\n";
                pin("ml", nl, "vec2u()");
            }
            out << "// ---- the machine: outlined functions (see fake_owl_wgsl) ----\n\n";
            out << "fn fakeOwlMachine(entry: u32, a0: u32, a1: u32, a2: u32, a3: u32)\n{\n" << decls.str()
                << "  switch entry {\n" << pro << "    default: {}\n  }\n"
                << "  var pc: u32 = entry;\n  loop {\n    switch pc {\n"
                << cases << "      default: { return; }\n    }\n  }\n}\n\n" << wrappers.str();
        }

        void writeInstr(FuncState& s, size_t ip, const Instr& in)
        {
            if (s.machine && machineInstr(s, ip, in))
                return;
            if (s.frame && in.op >= 0x28 && in.op <= 0x3e && s.frame->accesses[ip].second != 0)
            {
                frameAccess(s, ip, in);
                return;
            }
            switch (in.op)
            {
            case 0x00: // unreachable
                if (s.type->results.empty())
                    line(s, "return;");
                else
                    line(s, std::string("return ") + zero(s.type->results[0]) + ";");
                s.dead = true;
                return;
            case 0x01: return;
            case 0x02: case 0x03: case 0x04:
            {
                Ctl c;
                c.kind = in.op == 0x02 ? 0 : in.op == 0x03 ? 1 : 2;
                c.result = blockResult(in.imm);
                c.emitted = s.targeted[ip];
                c.id = s.nextId++;
                std::string cond;
                if (c.kind == 2)
                    cond = pop(s);
                if (c.result != NONE)
                {
                    c.resVar = "r" + std::to_string(c.id);
                    line(s, "var " + c.resVar + ": " + wgslType(c.result) + ";");
                }
                c.height = s.stack.size();
                if (c.emitted)
                {
                    line(s, "loop {");
                    ++s.indent;
                }
                if (c.kind == 2)
                {
                    line(s, "if (" + cond + " != 0u) {");
                    ++s.indent;
                }
                s.ctls.push_back(c);
                return;
            }
            case 0x05: // else
            {
                Ctl& c = s.ctls.back();
                if (!s.dead && c.result != NONE)
                    line(s, c.resVar + " = " + pop(s) + ";");
                s.stack.resize(c.height);
                s.stackTypes.resize(c.height);
                c.hasElse = true;
                c.thenLive = !s.dead;
                s.dead = false;
                --s.indent;
                line(s, "} else {");
                ++s.indent;
                return;
            }
            case 0x0b: // end
            {
                Ctl c = s.ctls.back();
                bool fallthrough = !s.dead;
                if (c.kind == 3)
                {
                    if (fallthrough && c.result != NONE)
                        line(s, "return " + pop(s) + ";");
                    else if (!fallthrough && c.result != NONE)
                        line(s, std::string("return ") + zero(c.result) + ";");
                    return;
                }
                if (fallthrough && c.result != NONE)
                    line(s, c.resVar + " = " + pop(s) + ";");
                s.stack.resize(c.height);
                s.stackTypes.resize(c.height);
                s.ctls.pop_back();
                if (c.kind == 2)
                {
                    --s.indent;
                    line(s, "}");
                }
                if (c.emitted)
                {
                    // (WGSL warns about unreachable code)
                    if (!s.jumped)
                        line(s, "break;");
                    --s.indent;
                    line(s, "}");
                    if (c.escaped)
                        propagate(s);
                }
                // an if without else falls through when its condition is false
                bool reachable = fallthrough || (c.kind != 1 && c.branchedTo) || (c.kind == 2 && (!c.hasElse || c.thenLive));
                s.dead = !reachable;
                if (c.result != NONE && reachable)
                    pushTemp(s, c.result, c.resVar);
                return;
            }
            case 0x0c:
                branch(s, uint32_t(in.imm));
                s.dead = true;
                return;
            case 0x0d:
            {
                std::string c = pop(s);
                line(s, "if (" + c + " != 0u) {");
                ++s.indent;
                branch(s, uint32_t(in.imm));
                --s.indent;
                line(s, "}");
                return;
            }
            case 0x0e:
            {
                // (each branch jumps: tests one after another, not nested,
                // as WGSL limits the nesting)
                std::string idx = pop(s);
                std::vector<uint32_t> depths; // in order of appearance
                for (uint32_t d : in.table)
                    if (d != in.table.back() && std::find(depths.begin(), depths.end(), d) == depths.end())
                        depths.push_back(d);
                for (uint32_t d : depths)
                {
                    std::string cond;
                    for (size_t i = 0; i + 1 < in.table.size(); ++i)
                        if (in.table[i] == d)
                            cond += (cond.empty() ? "" : " || ") + idx + " == " + std::to_string(i) + "u";
                    line(s, "if (" + cond + ") {");
                    ++s.indent;
                    branch(s, d);
                    --s.indent;
                    line(s, "}");
                }
                branch(s, in.table.back());
                s.jumped = true;
                s.dead = true;
                return;
            }
            case 0x0f:
                if (s.type->results.empty())
                    line(s, "return;");
                else
                    line(s, "return " + pop(s) + ";");
                s.dead = true;
                return;
            case 0x10:
            {
                uint32_t callee = uint32_t(in.imm);
                const FuncType& t = m.types[m.funcs[callee].type];
                std::vector<std::string> args(t.params.size());
                for (size_t i = t.params.size(); i-- > 0;)
                    args[i] = pop(s);
                std::string name = calleeName(callee, recursive[size_t(s.f - m.funcs.data())]);
                if (name.empty()) // a trace below the maximum depth
                {
                    if (!t.results.empty())
                        pushTemp(s, t.results[0], zero(t.results[0]));
                    return;
                }
                std::string call = name + "(";
                for (size_t i = 0; i < args.size(); ++i)
                    call += (i ? ", " : "") + args[i];
                call += ")";
                if (t.results.empty())
                    line(s, call + ";");
                else
                    pushTemp(s, t.results[0], call);
                return;
            }
            case 0x1a: pop(s); return;
            case 0x1b: case 0x1c:
            {
                std::string c = pop(s), b = pop(s);
                VT t = s.stackTypes.back();
                std::string a = pop(s);
                pushTemp(s, t, "select(" + b + ", " + a + ", " + c + " != 0u)");
                return;
            }
            case 0x20:
                if (s.machine)
                    localAccess(s, uint32_t(in.imm), false);
                pushTemp(s, s.localTypes[size_t(in.imm)], s.lp + "l" + std::to_string(in.imm));
                if (s.stackLocals.count(uint32_t(in.imm)))
                    tagStack(s);
                return;
            case 0x21: case 0x22:
            {
                std::string v = in.op == 0x21 ? pop(s) : s.stack.back();
                if (!isStack(s, v) && s.stackLocals.erase(uint32_t(in.imm)))
                    s.stackLocalsChanged = true;
                if (s.machine)
                    localAccess(s, uint32_t(in.imm), true);
                line(s, s.lp + "l" + std::to_string(in.imm) + " = " + v + ";");
                return;
            }
            case 0x23:
                pushTemp(s, m.globals[size_t(in.imm)].type, globalName(uint32_t(in.imm)));
                if (m.globals[size_t(in.imm)].name == "__stack_pointer")
                    tagStack(s);
                return;
            case 0x24: line(s, globalName(uint32_t(in.imm)) + " = " + pop(s) + ";"); return;

            // loads
            // Accesses that wasm says are word aligned (memarg align >= 2)
            // skip the checks for unaligned ones
            case 0x28: { std::string a = addr(s, in); pushTemp(s, I32, std::string(in.align >= 2 ? spaced("ldw") + "(" : "ld32(") + a + ")"); return; }
            case 0x29: { std::string a = addr(s, in); pushTemp(s, I64, std::string(in.align >= 2 ? spaced("ld64w") + "(" : "ld64(") + a + ")"); return; }
            case 0x2a: { std::string a = addr(s, in); pushTemp(s, F32, std::string(in.align >= 2 ? "bitcast<f32>(" + spaced("ldw") + "(" : "bitcast<f32>(ld32(") + a + "))"); return; }
            case 0x2b: { std::string a = addr(s, in); pushTemp(s, F64, std::string(in.align >= 2 ? "f64BitsToF32(" + spaced("ld64w") + "(" : "f64BitsToF32(ld64(") + a + "))"); return; }
            case 0x2c: { std::string a = addr(s, in); pushTemp(s, I32, "sext8(ld8(" + a + "))"); return; }
            case 0x2d: { std::string a = addr(s, in); pushTemp(s, I32, "ld8(" + a + ")"); return; }
            case 0x2e: { std::string a = addr(s, in); pushTemp(s, I32, "sext16(ld16(" + a + "))"); return; }
            case 0x2f: { std::string a = addr(s, in); pushTemp(s, I32, "ld16(" + a + ")"); return; }
            case 0x30: { std::string a = addr(s, in); pushTemp(s, I64, "i64ExtendS(sext8(ld8(" + a + ")))"); return; }
            case 0x31: { std::string a = addr(s, in); pushTemp(s, I64, "vec2u(ld8(" + a + "), 0u)"); return; }
            case 0x32: { std::string a = addr(s, in); pushTemp(s, I64, "i64ExtendS(sext16(ld16(" + a + ")))"); return; }
            case 0x33: { std::string a = addr(s, in); pushTemp(s, I64, "vec2u(ld16(" + a + "), 0u)"); return; }
            case 0x34: { std::string a = addr(s, in); pushTemp(s, I64, std::string(in.align >= 2 ? "i64ExtendS(" + spaced("ldw") + "(" : "i64ExtendS(ld32(") + a + "))"); return; }
            case 0x35: { std::string a = addr(s, in); pushTemp(s, I64, std::string(in.align >= 2 ? "vec2u(" + spaced("ldw") + "(" : "vec2u(ld32(") + a + "), 0u)"); return; }
            // stores
            case 0x36: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, std::string(in.align >= 2 ? spaced("stw") + "(" : "st32(") + a + ", " + v + ");"); return; }
            case 0x37: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, std::string(in.align >= 2 ? spaced("st64w") + "(" : "st64(") + a + ", " + v + ");"); return; }
            case 0x38: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, std::string(in.align >= 2 ? spaced("stw") + "(" : "st32(") + a + ", bitcast<u32>(" + v + "));"); return; }
            case 0x39: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, std::string(in.align >= 2 ? spaced("st64w") + "(" : "st64(") + a + ", f32ToF64Bits(" + v + "));"); return; }
            case 0x3a: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, "st8(" + a + ", " + v + ");"); return; }
            case 0x3b: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, "st16(" + a + ", " + v + ");"); return; }
            case 0x3c: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, "st8(" + a + ", " + v + ".x);"); return; }
            case 0x3d: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, "st16(" + a + ", " + v + ".x);"); return; }
            case 0x3e: { std::string v = pop(s); std::string a = addr(s, in); store(s, a, std::string(in.align >= 2 ? spaced("stw") + "(" : "st32(") + a + ", " + v + ".x);"); return; }
            case 0x3f: pushTemp(s, I32, "65536u"); return;
            case 0x40: pop(s); pushTemp(s, I32, "0xffffffffu"); return;

            case 0x41: push(s, I32, std::to_string(uint32_t(in.imm)) + "u"); return;
            case 0x42:
                push(s, I64, "vec2u(" + std::to_string(uint32_t(uint64_t(in.imm))) + "u, "
                             + std::to_string(uint32_t(uint64_t(in.imm) >> 32)) + "u)");
                return;
            case 0x43: case 0x44: push(s, in.op == 0x43 ? F32 : F64, floatLiteral(in.fimm)); return;

            // i32
            case 0x45: unary(s, I32, "select(0u, 1u, ", " == 0u)"); return;
            case 0x46: compare(s, "=="); return;
            case 0x47: compare(s, "!="); return;
            case 0x48: compare(s, "<", "bitcast<i32>"); return;
            case 0x49: compare(s, "<"); return;
            case 0x4a: compare(s, ">", "bitcast<i32>"); return;
            case 0x4b: compare(s, ">"); return;
            case 0x4c: compare(s, "<=", "bitcast<i32>"); return;
            case 0x4d: compare(s, "<="); return;
            case 0x4e: compare(s, ">=", "bitcast<i32>"); return;
            case 0x4f: compare(s, ">="); return;
            // i64
            case 0x50: unary(s, I32, "select(0u, 1u, all(", " == vec2u(0u)))"); return;
            case 0x51: binary(s, I32, "i64Eq"); return;
            case 0x52: binary(s, I32, "i64Ne"); return;
            case 0x53: binary(s, I32, "i64LtS"); return;
            case 0x54: binary(s, I32, "i64LtU"); return;
            case 0x55: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "i64LtS(" + b + ", " + a + ")"); return; }
            case 0x56: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "i64LtU(" + b + ", " + a + ")"); return; }
            case 0x57: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "(1u - i64LtS(" + b + ", " + a + "))"); return; }
            case 0x58: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "(1u - i64LtU(" + b + ", " + a + "))"); return; }
            case 0x59: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "(1u - i64LtS(" + a + ", " + b + "))"); return; }
            case 0x5a: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "(1u - i64LtU(" + a + ", " + b + "))"); return; }
            // f32, f64
            case 0x5b: case 0x61: compare(s, "=="); return;
            case 0x5c: case 0x62: compare(s, "!="); return;
            case 0x5d: case 0x63: compare(s, "<"); return;
            case 0x5e: case 0x64: compare(s, ">"); return;
            case 0x5f: case 0x65: compare(s, "<="); return;
            case 0x60: case 0x66: compare(s, ">="); return;
            // i32 arithmetic
            case 0x67: unary(s, I32, "countLeadingZeros("); return;
            case 0x68: unary(s, I32, "countTrailingZeros("); return;
            case 0x69: unary(s, I32, "countOneBits("); return;
            // (offsets from device stack addresses stay on the stack)
            case 0x6a: case 0x6b:
            {
                size_t n = s.stack.size();
                bool st = isStack(s, s.stack[n - 2]) || (in.op == 0x6a && isStack(s, s.stack[n - 1]));
                infix(s, I32, in.op == 0x6a ? "+" : "-");
                if (st)
                    tagStack(s);
                return;
            }
            case 0x6c: infix(s, I32, "*"); return;
            case 0x6d: binary(s, I32, "i32DivS"); return;
            case 0x6e: infix(s, I32, "/"); return;
            case 0x6f: binary(s, I32, "i32RemS"); return;
            case 0x70: infix(s, I32, "%"); return;
            case 0x71:
            {
                // (aligning)
                size_t n = s.stack.size();
                uint32_t c;
                bool st = (isStack(s, s.stack[n - 2]) && isConst(s.stack[n - 1], c) && (c >> 28) == 0xFu)
                        || (isStack(s, s.stack[n - 1]) && isConst(s.stack[n - 2], c) && (c >> 28) == 0xFu);
                infix(s, I32, "&");
                if (st)
                    tagStack(s);
                return;
            }
            case 0x72: infix(s, I32, "|"); return;
            case 0x73: infix(s, I32, "^"); return;
            case 0x74: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "(" + a + " << (" + b + " & 31u))"); return; }
            case 0x75: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "bitcast<u32>(bitcast<i32>(" + a + ") >> (" + b + " & 31u))"); return; }
            case 0x76: { std::string b = pop(s), a = pop(s); pushTemp(s, I32, "(" + a + " >> (" + b + " & 31u))"); return; }
            case 0x77: binary(s, I32, "i32Rotl"); return;
            case 0x78: binary(s, I32, "i32Rotr"); return;
            // i64 arithmetic
            case 0x79: unary(s, I64, "i64Clz("); return;
            case 0x7a: unary(s, I64, "i64Ctz("); return;
            case 0x7b: unary(s, I64, "i64Popcnt("); return;
            case 0x7c: binary(s, I64, "i64Add"); return;
            case 0x7d: binary(s, I64, "i64Sub"); return;
            case 0x7e: binary(s, I64, "i64Mul"); return;
            case 0x7f: binary(s, I64, "i64DivS"); return;
            case 0x80: binary(s, I64, "i64DivU"); return;
            case 0x81: binary(s, I64, "i64RemS"); return;
            case 0x82: binary(s, I64, "i64RemU"); return;
            case 0x83: infix(s, I64, "&"); return;
            case 0x84: infix(s, I64, "|"); return;
            case 0x85: infix(s, I64, "^"); return;
            case 0x86: binary(s, I64, "i64Shl"); return;
            case 0x87: binary(s, I64, "i64ShrS"); return;
            case 0x88: binary(s, I64, "i64ShrU"); return;
            case 0x89: binary(s, I64, "i64Rotl"); return;
            case 0x8a: binary(s, I64, "i64Rotr"); return;
            // f32, f64 arithmetic
            case 0x8b: case 0x99: unary(s, F32, "abs("); return;
            case 0x8c: case 0x9a: unary(s, F32, "(-", ")"); return;
            case 0x8d: case 0x9b: unary(s, F32, "ceil("); return;
            case 0x8e: case 0x9c: unary(s, F32, "floor("); return;
            case 0x8f: case 0x9d: unary(s, F32, "trunc("); return;
            case 0x90: case 0x9e: unary(s, F32, "round("); return;
            case 0x91: case 0x9f: unary(s, F32, "sqrt("); return;
            case 0x92: case 0xa0: infix(s, F32, "+"); return;
            case 0x93: case 0xa1: infix(s, F32, "-"); return;
            case 0x94: case 0xa2: infix(s, F32, "*"); return;
            case 0x95: case 0xa3: infix(s, F32, "/"); return;
            case 0x96: case 0xa4: binary(s, F32, "min"); return;
            case 0x97: case 0xa5: binary(s, F32, "max"); return;
            case 0x98: case 0xa6: binary(s, F32, "f32Copysign"); return;
            // conversions
            case 0xa7: unary(s, I32, "(", ").x"); return;
            case 0xa8: case 0xaa: case 0xfc00: case 0xfc02: unary(s, I32, "bitcast<u32>(i32(", "))"); return;
            case 0xa9: case 0xab: case 0xfc01: case 0xfc03: unary(s, I32, "u32("); return;
            case 0xac: unary(s, I64, "i64ExtendS("); return;
            case 0xad: unary(s, I64, "vec2u(", ", 0u)"); return;
            case 0xae: case 0xb0: case 0xfc04: case 0xfc06: unary(s, I64, "i64FromF32S("); return;
            case 0xaf: case 0xb1: case 0xfc05: case 0xfc07: unary(s, I64, "i64FromF32U("); return;
            case 0xb2: case 0xb7: unary(s, F32, "f32(bitcast<i32>(", "))"); return;
            case 0xb3: case 0xb8: unary(s, F32, "f32("); return;
            case 0xb4: case 0xb9: unary(s, F32, "f32FromI64S("); return;
            case 0xb5: case 0xba: unary(s, F32, "f32FromI64U("); return;
            case 0xb6: case 0xbb: unary(s, F32, "(", ")"); return;
            case 0xbc: unary(s, I32, "bitcast<u32>("); return;
            case 0xbd: unary(s, I64, "f32ToF64Bits("); return;
            case 0xbe: unary(s, F32, "bitcast<f32>("); return;
            case 0xbf: unary(s, F32, "f64BitsToF32("); return;
            case 0xc0: unary(s, I32, "sext8("); return;
            case 0xc1: unary(s, I32, "sext16("); return;
            case 0xc2: unary(s, I64, "i64ExtendS(sext8(", ".x))"); return;
            case 0xc3: unary(s, I64, "i64ExtendS(sext16(", ".x))"); return;
            case 0xc4: unary(s, I64, "i64ExtendS(", ".x)"); return;
            case 0xfc0a: { std::string n = pop(s), src = pop(s), dst = pop(s); line(s, "memCopy(" + dst + ", " + src + ", " + n + ");"); return; }
            case 0xfc0b: { std::string n = pop(s), v = pop(s), dst = pop(s); line(s, "memFill(" + dst + ", " + v + ", " + n + ");"); return; }
            default:
                fail("unsupported instruction " + hex(in.op) + " in " + s.f->name);
            }
        }

        // --- program dispatch and data ---

        void writeDispatch()
        {
            for (size_t k = 0; k < programKinds().size(); ++k)
            {
                const ProgramKind& pk = programKinds()[k];
                bool rec = recursive[dispatchNode(k)];
                // the programs' signature (bounds programs have arguments)
                const FuncType* type = nullptr;
                for (const Program& p : m.programs)
                    if (p.kind == k)
                    {
                        type = &m.types[m.funcs[p.func].type];
                        break;
                    }
                size_t numParams = type != nullptr ? type->params.size() : (std::string(pk.kind) == "Bounds" ? 3 : 0);
                if (outlined[dispatchNode(k)])
                    continue; // (in the machine)
                for (int lvl = 0; lvl < (rec ? maxTraceDepth : 1); ++lvl)
                {
                    std::string name = std::string("imp_fakeOwlCall") + pk.kind + (lvl == 0 ? "" : "_t" + std::to_string(lvl));
                    std::string params, args;
                    for (size_t i = 0; i < numParams; ++i)
                    {
                        params += ", a" + std::to_string(i) + ": " + (type ? wgslType(type->params[i]) : std::string("u32"));
                        args += (i ? ", a" : "a") + std::to_string(i);
                    }
                    out << "fn " << name << "(id: u32" << params << ")\n{\n  switch id {\n";
                    for (const Program& p : m.programs)
                    {
                        if (p.kind != k)
                            continue;
                        if (m.types[m.funcs[p.func].type].params.size() != numParams || (p.ofKernel && numParams != 3))
                            fail("program " + p.name + " has an unexpected signature");
                        std::string callee = rec && recursive[p.func] ? nameAt(p.func, lvl) : funcNames[p.func];
                        // (kernels: of data, all boxes, and how many)
                        out << "    case " << hex(programId(p.name)) << "u: { "
                            << (p.ofKernel ? "startBoundsThread(a2); " : "") << callee << "("
                            << (p.ofKernel ? "a0, a1 - a2 * 24u, a2 + 1u" : args) << "); } // " << p.name << '\n';
                    }
                    out << "    default: {}\n  }\n}\n\n";
                }
            }
        }

        void writeData()
        {
            uint32_t base = 0xE0000000u, end = base;
            auto heapBase = m.globalExports.find("__heap_base");
            if (heapBase != m.globalExports.end())
                end = uint32_t(m.globals[heapBase->second].ival);
            for (const DataSegment& d : m.data)
                end = std::max<uint32_t>(end, d.offset + uint32_t(d.bytes.size()));
            out << "//@ddata size " << (end - base) << '\n';
            static const char* b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (const DataSegment& d : m.data)
            {
                if (d.offset < base)
                    fail("data below the device data base: link with --global-base=3758096384");
                std::string enc;
                for (size_t i = 0; i < d.bytes.size(); i += 3)
                {
                    uint32_t v = uint32_t(d.bytes[i]) << 16;
                    if (i + 1 < d.bytes.size()) v |= uint32_t(d.bytes[i + 1]) << 8;
                    if (i + 2 < d.bytes.size()) v |= d.bytes[i + 2];
                    enc += b64[(v >> 18) & 63];
                    enc += b64[(v >> 12) & 63];
                    enc += i + 1 < d.bytes.size() ? b64[(v >> 6) & 63] : '=';
                    enc += i + 2 < d.bytes.size() ? b64[v & 63] : '=';
                }
                out << "//@ddata " << (d.offset - base) << ' ' << enc << '\n';
            }
            // Where the host puts the launch parameters (optixLaunchParams)
            auto lp = m.globalExports.find("optixLaunchParams");
            if (lp != m.globalExports.end())
                out << "//@sym optixLaunchParams " << (uint32_t(m.globals[lp->second].ival) - base) << '\n';
        }

        // --- stack use (see //@stack in WebGPULibrary.js) ---
        // The WGSL stack (stk) is private memory of each invocation, of
        // which GPUs keep less in flight the bigger it is: its size is the
        // pipeline's worst case, from what each module tells of its entry
        // points: the most stack they use themselves, and how deep in it
        // they call into programs (of any module) and traces

        // A function's frame (from its prologue: __stack_pointer - N), or
        // -1 for frames of unknown size (stack allocations of sizes
        // computed at run time)
        int64_t frameSize(uint32_t f) const
        {
            uint32_t sp = ~0u;
            for (size_t i = 0; i < m.globals.size(); ++i)
                if (m.globals[i].name == "__stack_pointer")
                    sp = uint32_t(i);
            int64_t frame = 0;
            const std::vector<Instr>& c = m.funcs[f].code;
            for (size_t i = 0; i + 2 < c.size(); ++i)
            {
                if (c[i].op != 0x23 || uint32_t(c[i].imm) != sp)
                    continue;
                if (c[i + 2].op == 0x6b) // i32.sub
                {
                    if (c[i + 1].op != 0x41)
                        return -1;
                    frame = std::max<int64_t>(frame, uint32_t(c[i + 1].imm));
                }
            }
            // (sets the stack pointer, but not from such a prologue)
            if (frame == 0)
                for (const Instr& in : c)
                    if (in.op == 0x24 && uint32_t(in.imm) == sp)
                        return -1;
            return frame;
        }

        void writeStackUse()
        {
            size_t n = m.funcs.size();
            std::vector<int64_t> frame(n, 0);
            for (size_t i = m.numImportedFuncs; i < n; ++i)
            {
                if (!m.funcs[i].live)
                    continue;
                frame[i] = frameSize(uint32_t(i));
                if (frame[i] < 0)
                {
                    out << "//@stack-unknown " << m.funcs[i].name << '\n';
                    return;
                }
            }
            // per function: the most it uses (calls but those into
            // programs and traces included), and how deep it calls those
            // (by kind: "Trace" or a program kind)
            struct Use
            {
                int64_t own = 0;
                std::map<std::string, int64_t> calls;
            };
            std::vector<Use> use(n);
            std::vector<int> state(n, 0);
            std::function<void(uint32_t)> visit = [&](uint32_t f) {
                if (state[f] != 0)
                    return;
                state[f] = 1;
                Use u;
                u.own = frame[f];
                for (const Instr& in : m.funcs[f].code)
                {
                    if (in.op != 0x10)
                        continue;
                    uint32_t callee = uint32_t(in.imm);
                    int k = dispatchKind(callee);
                    std::string kind = callee == traceFunc ? "Trace" : k >= 0 ? programKinds()[size_t(k)].kind : "";
                    if (!kind.empty())
                    {
                        int64_t& d = u.calls[kind];
                        d = std::max(d, frame[f]);
                        continue;
                    }
                    if (m.funcs[callee].imported)
                        continue;
                    visit(callee);
                    const Use& c = use[callee];
                    u.own = std::max(u.own, frame[f] + c.own);
                    for (auto& [kd, d] : c.calls)
                    {
                        int64_t& e = u.calls[kd];
                        e = std::max(e, frame[f] + d);
                    }
                }
                use[f] = u;
                state[f] = 2;
            };
            out << "//@stack-trace-depth " << maxTraceDepth << '\n';
            if (!m.kernels.empty())
                out << "//@stack-state 16\n"; // (kernels do not trace: no State)
            for (size_t i = m.numImportedFuncs; i < n; ++i)
            {
                if (!m.funcs[i].live)
                    continue;
                std::string nm = m.funcs[i].name;
                if (nm == "fakeOwlDeviceStateBytes")
                {
                    for (const Instr& in : m.funcs[i].code)
                        if (in.op == 0x41)
                        {
                            out << "//@stack-state " << uint32_t(in.imm) << '\n';
                            break;
                        }
                    continue;
                }
                std::string entry;
                std::vector<std::string> entries;
                if (nm == "fakeOwlDeviceRayGen" || nm == "fakeOwlDeviceBounds")
                    entry = "root";
                else if (uint32_t(i) == traceFunc)
                    entry = "Trace";
                for (const Program& p : m.programs)
                    if (p.func == i)
                    {
                        entry = programKinds()[p.kind].kind;
                        entries.push_back(entry);
                        nm = p.name;
                    }
                for (size_t k = 0; k < m.kernels.size(); ++k)
                    if (m.kernels[k].func == i)
                    {
                        entry = "root";
                        nm = "fakeOwlKernel" + std::to_string(k);
                    }
                if (entry.empty())
                    continue;
                visit(uint32_t(i));
                if (entries.empty())
                    entries.push_back(entry);
                for (const std::string& e : entries)
                {
                    out << "//@stack " << e << ' ' << nm << ' ' << use[i].own;
                    for (auto& [kd, d] : use[i].calls)
                        out << ' ' << kd << ':' << d;
                    out << '\n';
                }
            }
        }

        // Whether the code run from function f changes words of the heap that
        // other threads may change at the same time: with atomics, or as it
        // stores parts of a word (e.g. arrays of 16 bit values, one per
        // thread), which reads the word and stores it back
        bool needsAtomics(uint32_t f, bool partsOfWords) const
        {
            std::vector<bool> seen(m.funcs.size(), false);
            std::vector<uint32_t> todo{ f };
            while (!todo.empty())
            {
                uint32_t v = todo.back();
                todo.pop_back();
                if (seen[v])
                    continue;
                seen[v] = true;
                if (m.funcs[v].importName.rfind("fakeOwlAtomic", 0) == 0)
                    return true;
                for (size_t i = 0; i < m.funcs[v].code.size(); ++i)
                {
                    const Instr& in = m.funcs[v].code[i];
                    if (in.op == 0x10)
                        todo.push_back(uint32_t(in.imm));
                    bool part = (in.op >= 0x3a && in.op <= 0x3d) || (in.op >= 0x36 && in.op <= 0x3e && in.align < 2);
                    if (!part || !partsOfWords)
                        continue;
                    uint8_t c = spaces.site(v, i);
                    if (c == 0 || (Spaces::spacesOf(c) & Spaces::H))
                        return true;
                }
            }
            return false;
        }

        // The runtime's part between the markers <name>-begin and <name>-end
        static void removePart(std::string& text, const std::string& name)
        {
            size_t b = text.find("//@" + name + "-begin"), e = text.find("//@" + name + "-end");
            if (b == std::string::npos || e == std::string::npos)
                fail("the runtime has no " + name + " part");
            text.erase(b, e - b);
        }

        // Imports the runtime does not have (output, exceptions): they do
        // nothing
        void writeStubs(const std::string& runtime)
        {
            static const char* silent[] = { "printf", "puts", "putchar", "vprintf", "iprintf", "fprintf", "fwrite",
                                            "fputc", "fputs", "fflush", "abort", "exit", "__assert_fail", "free" };
            for (size_t i = 0; i < m.numImportedFuncs; ++i)
            {
                const Func& f = m.funcs[i];
                if (!f.live || dispatchKind(uint32_t(i)) >= 0 || runtime.find("fn " + funcNames[i] + "(") != std::string::npos)
                    continue;
                if (f.importName.rfind("fakeOwlAtomic64", 0) == 0)
                    fail("64 bit atomics are not supported (WGSL has none)");
                bool known = f.importName.rfind("__cxa_", 0) == 0;
                for (const char* n : silent)
                    known = known || f.importName == n;
                if (!known)
                    std::cerr << "fake_owl_wgsl: warning: device code calls " << demangle(f.importName)
                              << ", which does nothing on the GPU\n";
                const FuncType& t = m.types[f.type];
                out << "fn " << funcNames[i] << "(";
                for (size_t p = 0; p < t.params.size(); ++p)
                    out << (p ? ", p" : "p") << p << ": " << wgslType(t.params[p]);
                out << ")";
                if (!t.results.empty())
                    out << " -> " << wgslType(t.results[0]) << " { return " << zero(t.results[0]) << "; }\n";
                else
                    out << " {}\n";
            }
            out << '\n';
        }

        // Kernels' entry points (one is launched at a time)
        void writeKernels()
        {
            for (size_t k = 0; k < m.kernels.size(); ++k)
                out << "// " << m.kernels[k].demangled << "\n@compute @workgroup_size(64, 1, 1)\nfn fakeOwlKernel" << k
                    << "(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32)\n{\n"
                    << "    if (startKernelThread(wg, li)) { " << funcNames[m.kernels[k].func] << "(U.launch); }\n}\n\n";
        }

        std::string write(std::string runtime)
        {
            removePart(runtime, m.kernels.empty() ? "kernels" : "rays");
            out << "// Generated by fake_owl_wgsl: the WebGPU backend's runtime, then the module's functions\n\n";
            out << runtime << "\n\n// ---- module ----\n\n";
            writeGlobals();
            writeStubs(runtime);
            for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
            {
                if (!m.funcs[i].live)
                    continue;
                for (level = 0; level < (recursive[i] ? maxTraceDepth : 1); ++level)
                    writeFunction(i);
                level = 0;
            }
            if (nextLabel > 0)
                writeMachine();
            writeKernels();
            // (a pipeline with programs of several modules gets dispatch
            // functions over all of theirs instead, see WebGPULibrary.js)
            out << "//@dispatch-begin\n";
            if (m.kernels.empty())
                writeDispatch();
            out << "//@dispatch-end\n";
            // (see fakeOwlAtomicHeap in WebGPULibrary.js)
            for (size_t k = 0; k < m.kernels.size(); ++k)
                if (needsAtomics(m.kernels[k].func, true))
                    out << "//@atomic-heap fakeOwlKernel" << k << '\n';
            for (const Program& p : m.programs)
                if (needsAtomics(p.func, false))
                    out << "//@atomic-heap " << p.name << '\n';
            writeStackUse();
            writeData();
            return out.str();
        }

        // A C file with the kernels' FakeOwlKernelModule (fake/cuda.h)
        std::string embedKernels(const std::string& symbol, const std::string& text) const
        {
            std::ostringstream c;
            c << "#include <stddef.h>\n\ntypedef struct { const char* demangled; const char* symbol; } FakeOwlKernelName;\n"
                 "typedef struct { const char* code; const FakeOwlKernelName* kernels; int numKernels; } FakeOwlKernelModule;\n\n"
                 "static const char code[] = {\n";
            for (size_t i = 0; i < text.size(); ++i)
                c << int((signed char)text[i]) << (i % 24 == 23 ? ",\n" : ",");
            c << "0\n};\n\nstatic const FakeOwlKernelName kernels[] = {\n";
            for (size_t k = 0; k < m.kernels.size(); ++k)
                c << "    { \"" << m.kernels[k].demangled << "\", \"fakeOwlKernel" << k << "\" },\n";
            c << "    { NULL, NULL }\n};\n\nconst FakeOwlKernelModule " << symbol << " = { code, kernels, "
              << m.kernels.size() << " };\n";
            return c.str();
        }
    };

    std::vector<uint8_t> readFile(const std::string& path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            fail("cannot read " + path);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

    // A C file with the module's text (fake_owl_compile_and_embed)
    std::string embed(const std::string& varName, const std::string& text)
    {
        std::ostringstream c;
        c << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n\nconst unsigned char " << varName << "[] = {\n";
        for (size_t i = 0; i < text.size(); ++i)
        {
            c << int((unsigned char)text[i]) << ',';
            if (i % 24 == 23)
                c << '\n';
        }
        c << "0\n};\n\n#ifdef __cplusplus\n}\n#endif\n";
        return c.str();
    }
} // namespace

int main(int argc, char** argv)
{
    std::string input, runtime, output, embedFile, embedName;
    bool kernels = false;
    int maxTraceDepth = 2;
    int outlineBudget = 40000;
    if (const char* t = std::getenv("FAKE_OWL_OUTLINE_BUDGET"))
        outlineBudget = std::atoi(t);
    bool debugStores = false;
    std::vector<std::string> frameLayouts;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "-o" && i + 1 < argc)
            output = argv[++i];
        else if (a == "--max-trace-depth" && i + 1 < argc)
            maxTraceDepth = std::max(1, std::atoi(argv[++i]));
        else if (a == "--debug-stores")
            debugStores = true;
        else if (a == "--outline-budget" && i + 1 < argc)
            outlineBudget = std::atoi(argv[++i]);
        else if (a == "--runtime" && i + 1 < argc)
            runtime = argv[++i];
        else if (a == "--frame-layout" && i + 1 < argc)
            frameLayouts.push_back(argv[++i]);
        else if ((a == "--embed" || a == "--kernels") && i + 2 < argc)
        {
            kernels = a == "--kernels";
            embedName = argv[++i];
            embedFile = argv[++i];
        }
        else
            input = a;
    }
    if (input.empty() || runtime.empty() || (output.empty() && embedFile.empty()))
    {
        std::cerr << "usage: fake_owl_wgsl module.wasm --runtime WebGPURuntime.wgsl [-o module.wgsl] "
                     "[--embed varName file.c | --kernels varName file.c] [--max-trace-depth n] [--debug-stores] [--outline-budget n] "
                     "[--frame-layout file.yaml]...\n";
        return 1;
    }
    Module m = readModule(readFile(input));
    markLive(m);
    if (!kernels && !m.kernels.empty())
        fail("the module has kernels (use --kernels)");
    std::vector<uint8_t> rt = readFile(runtime);
    Writer w(m, maxTraceDepth, outlineBudget);
    // frame slots as variables: with the compile's frame layout
    // (FAKE_OWL_FRAMES=0: none)
    if (const char* e = std::getenv("FAKE_OWL_FRAMES"); e && std::atoi(e) == 0)
        w.promoteFrames = false;
    if (frameLayouts.empty())
        w.promoteFrames = false;
    if (w.promoteFrames)
    {
        for (const std::string& f : frameLayouts)
            w.frames.readLayout(f);
        for (size_t i = m.numImportedFuncs; i < m.funcs.size(); ++i)
            if (m.funcs[i].live)
                w.frames.analyze(i);
        if (const char* fs = std::getenv("FAKE_OWL_FRAMES_STATS"))
            w.frames.stats(fs);
    }
    w.debugStores = debugStores;
    std::string wgsl = w.write(std::string(rt.begin(), rt.end()));
    if (std::getenv("FAKE_OWL_SPACES_STATS"))
    {
        std::cerr << "fake_owl_wgsl: " << input << ": address spaces " << (w.spaces.ok ? "inferred" : "not inferred")
                  << " (the heap holds " << int(w.spaces.memH) << ", the data " << int(w.spaces.memD)
                  << ", the frames " << int(w.spaces.memS) << ", the State " << int(w.spaces.memT) << "):";
        if (std::getenv("FAKE_OWL_SPACES_DEBUG"))
            for (auto& [nm, idx] : m.funcExports)
                std::cerr << "  export " << nm << " (" << m.types[m.funcs[idx].type].params.size() << " params)\n";
        if (std::getenv("FAKE_OWL_SPACES_DEBUG"))
        {
            std::cerr << "  State words:";
            for (auto& [wd, c] : w.spaces.cells)
                std::cerr << " +" << (wd * 4 - 0xF0000000u) << "=" << int(c);
            std::cerr << '\n';
        }
        for (auto& [fn, n] : w.spaceCounts)
            std::cerr << ' ' << fn << '=' << n;
        std::cerr << '\n';
    }
    for (std::size_t i = 0; i < w.storeSites.size(); ++i)
        wgsl += "//@site " + std::to_string(i + 1) + " " + w.storeSites[i] + "\n";
    if (!output.empty())
        std::ofstream(output, std::ios::binary) << wgsl;
    if (!embedFile.empty())
        std::ofstream(embedFile, std::ios::binary) << (kernels ? w.embedKernels(embedName, wgsl) : embed(embedName, wgsl));
    return 0;
}
