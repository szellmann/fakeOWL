// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Prints a prepared module as AIR text in the typed-pointer syntax that
// Apple's metal compiler reads, independently of the LLVM version the
// module comes from. Every pointer value is an i8 pointer in its Metal
// address space; loads, stores and GEPs cast it to the type they access.

#include <cinttypes>
#include <cstdio>
#include <set>

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Operator.h>

#include "Air.h"

using namespace llvm;

namespace air
{
    namespace
    {
        std::string quoted(StringRef name)
        {
            std::string s = "\"";
            for (char c : name)
            {
                if (c == '"' || c == '\\' || !isPrint(c))
                {
                    char buf[4];
                    snprintf(buf, sizeof(buf), "\\%02X", (unsigned char)c);
                    s += buf;
                }
                else
                    s += c;
            }
            return s + "\"";
        }

        std::string ptrType(unsigned space, const std::string& pointee = "i8")
        {
            if (space == SpaceThread)
                return pointee + "*";
            return pointee + " addrspace(" + std::to_string(space) + ")*";
        }

        // Names AIR gives what LLVM's intrinsics do
        struct MathIntrinsic
        {
            Intrinsic::ID id;
            const char* air;
            bool hasFast;   // air.fast_<op> exists
            unsigned args;  // arguments AIR takes (LLVM's may have extra flags)
        };

        const MathIntrinsic mathIntrinsics[] = {
            { Intrinsic::sin, "sin", true, 1 },       { Intrinsic::cos, "cos", true, 1 },
            { Intrinsic::sqrt, "sqrt", true, 1 },     { Intrinsic::exp, "exp", true, 1 },
            { Intrinsic::exp2, "exp2", true, 1 },     { Intrinsic::log, "log", true, 1 },
            { Intrinsic::log2, "log2", true, 1 },     { Intrinsic::log10, "log10", true, 1 },
            { Intrinsic::pow, "pow", true, 2 },       { Intrinsic::fabs, "fabs", true, 1 },
            { Intrinsic::floor, "floor", true, 1 },   { Intrinsic::ceil, "ceil", true, 1 },
            { Intrinsic::trunc, "trunc", true, 1 },   { Intrinsic::round, "round", true, 1 },
            { Intrinsic::rint, "rint", true, 1 },     { Intrinsic::nearbyint, "rint", true, 1 },
            { Intrinsic::minnum, "fmin", true, 2 },   { Intrinsic::maxnum, "fmax", true, 2 },
            { Intrinsic::fma, "fma", false, 3 },      { Intrinsic::fmuladd, "fma", false, 3 },
        };

        // C math library functions without LLVM intrinsics (float versions
        // end in f: atanf, ...)
        const char* libmFunctions[] = {
            "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
            "exp", "exp2", "exp10", "log", "log2", "log10", "pow", "sqrt", "fabs",
            "floor", "ceil", "trunc", "round", "rint", "fmin", "fmax", "fmod",
        };

        struct IntIntrinsic
        {
            Intrinsic::ID id;
            const char* air;
            const char* sign; // "s.", "u." or ""
            unsigned args;
        };

        const IntIntrinsic intIntrinsics[] = {
            { Intrinsic::smin, "min", "s.", 2 },  { Intrinsic::smax, "max", "s.", 2 },
            { Intrinsic::umin, "min", "u.", 2 },  { Intrinsic::umax, "max", "u.", 2 },
            { Intrinsic::abs, "abs", "s.", 1 },   { Intrinsic::ctpop, "popcount", "", 1 },
            { Intrinsic::ctlz, "clz", "", 1 },    { Intrinsic::cttz, "ctz", "", 1 },
        };

        // AIR's type suffix: f32, v3f32, i32, v2i32, ...
        std::string typeSuffix(Type* t)
        {
            std::string prefix;
            if (auto* vt = dyn_cast<FixedVectorType>(t))
            {
                prefix = "v" + std::to_string(vt->getNumElements());
                t = vt->getElementType();
            }
            if (t->isFloatTy()) return prefix + "f32";
            if (t->isHalfTy()) return prefix + "f16";
            if (t->isDoubleTy()) return prefix + "f64";
            if (t->isIntegerTy()) return prefix + "i" + std::to_string(t->getIntegerBitWidth());
            return "";
        }

        struct Writer
        {
            Module& module;
            const SpaceMap& spaces;
            const Options& options;
            Diagnostics& diag;

            std::map<const Value*, std::string> names;
            unsigned nextTemp = 0;
            std::string body;          // the current function's instructions
            std::map<std::string, std::string> declarations;  // name -> declare line

            Writer(Module& m, const SpaceMap& s, const Options& o, Diagnostics& d)
                : module(m), spaces(s), options(o), diag(d) {}

            bool isRuntime(StringRef name) const
            {
                return options.passState && name.find(options.runtimePrefix) == 0;
            }

            unsigned spaceOf(const Value* v, unsigned fallback = SpaceDevice) const
            {
                if (auto* g = dyn_cast<GlobalVariable>(v))
                    return g->isConstant() ? SpaceConstant : SpaceDevice;
                auto it = spaces.find(v);
                return it == spaces.end() ? fallback : it->second;
            }

            // A type; pointers in it are device pointers, except a top-level
            // pointer, which is in topSpace
            std::string type(Type* t, unsigned topSpace = SpaceDevice)
            {
                if (t->isPointerTy()) return ptrType(topSpace);
                if (t->isVoidTy()) return "void";
                if (t->isHalfTy()) return "half";
                if (t->isFloatTy()) return "float";
                if (t->isDoubleTy()) return "double";
                if (t->isLabelTy()) return "label";
                if (t->isIntegerTy()) return "i" + std::to_string(t->getIntegerBitWidth());
                if (auto* vt = dyn_cast<FixedVectorType>(t))
                    return "<" + std::to_string(vt->getNumElements()) + " x " + type(vt->getElementType()) + ">";
                if (auto* at = dyn_cast<ArrayType>(t))
                    return "[" + std::to_string(at->getNumElements()) + " x " + type(at->getElementType()) + "]";
                if (auto* st = dyn_cast<StructType>(t))
                {
                    if (st->hasName())
                        return "%" + quoted(st->getName());
                    std::string s = st->isPacked() ? "<{ " : "{ ";
                    for (unsigned i = 0; i < st->getNumElements(); ++i)
                        s += (i ? ", " : "") + type(st->getElementType(i));
                    return s + (st->isPacked() ? " }>" : " }");
                }
                std::string text;
                raw_string_ostream os(text);
                t->print(os);
                diag.error("unsupported type " + os.str());
                return "void";
            }

            std::string temp() { return "%t" + std::to_string(nextTemp++); }

            void line(const std::string& s) { body += "  " + s + "\n"; }

            std::string constant(const Constant* c, unsigned ptrSpace = SpaceDevice)
            {
                // Splats (LLVM 19 and newer can make vector ConstantInts and
                // ConstantFPs)
                if (auto* vt = dyn_cast<FixedVectorType>(c->getType()))
                    if (isa<ConstantInt>(c) || isa<ConstantFP>(c))
                    {
                        const Constant* e = nullptr;
                        if (auto* ci = dyn_cast<ConstantInt>(c))
                            e = ConstantInt::get(c->getContext(), ci->getValue());
                        else
                            e = ConstantFP::get(c->getContext(), cast<ConstantFP>(c)->getValueAPF());
                        std::string scalar = type(vt->getElementType()) + " " + constant(e);
                        std::string s = "<";
                        for (unsigned i = 0; i < vt->getNumElements(); ++i)
                            s += (i ? ", " : "") + scalar;
                        return s + ">";
                    }
                if (auto* ci = dyn_cast<ConstantInt>(c))
                {
                    if (ci->getType()->isIntegerTy(1))
                        return ci->isZero() ? "false" : "true";
                    return toString(ci->getValue(), 10, true);
                }
                if (auto* cf = dyn_cast<ConstantFP>(c))
                {
                    APFloat v = cf->getValueAPF();
                    char buf[32];
                    if (cf->getType()->isHalfTy())
                    {
                        snprintf(buf, sizeof(buf), "0xH%04" PRIX64, v.bitcastToAPInt().getZExtValue());
                        return buf;
                    }
                    bool lost;
                    v.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &lost);
                    snprintf(buf, sizeof(buf), "0x%016" PRIX64, v.bitcastToAPInt().getZExtValue());
                    return buf;
                }
                if (isa<ConstantPointerNull>(c)) return "null";
                if (isa<UndefValue>(c)) return "undef";
                if (isa<ConstantAggregateZero>(c)) return "zeroinitializer";
                if (auto* g = dyn_cast<GlobalValue>(c))
                    return "@" + quoted(g->getName());
                if (auto* cds = dyn_cast<ConstantDataSequential>(c))
                {
                    bool vec = isa<FixedVectorType>(cds->getType());
                    std::string s = vec ? "<" : "[";
                    for (unsigned i = 0; i < cds->getNumElements(); ++i)
                        s += (i ? ", " : "") + type(cds->getElementType()) + " "
                             + constant(cds->getElementAsConstant(i));
                    return s + (vec ? ">" : "]");
                }
                if (isa<ConstantArray>(c) || isa<ConstantStruct>(c) || isa<ConstantVector>(c))
                {
                    std::string open = "[", close = "]";
                    if (isa<ConstantVector>(c)) { open = "<"; close = ">"; }
                    if (auto* st = dyn_cast<StructType>(c->getType()))
                    {
                        open = st->isPacked() ? "<{ " : "{ ";
                        close = st->isPacked() ? " }>" : " }";
                    }
                    std::string s = open;
                    for (unsigned i = 0; i < c->getNumOperands(); ++i)
                    {
                        const auto* e = cast<Constant>(c->getOperand(i));
                        s += (i ? ", " : "") + type(e->getType()) + " " + constant(e);
                    }
                    return s + close;
                }
                std::string text;
                raw_string_ostream os(text);
                c->print(os);
                diag.error("unsupported constant " + os.str());
                return "undef";
            }

            // A value as an operand, without its type
            std::string ref(const Value* v, unsigned ptrSpace = SpaceDevice)
            {
                if (auto* c = dyn_cast<Constant>(v))
                {
                    // a global as an i8 pointer
                    if (auto* g = dyn_cast<GlobalVariable>(c))
                        return "bitcast (" + ptrType(spaceOf(g), type(g->getValueType())) + " @"
                               + quoted(g->getName()) + " to " + ptrType(spaceOf(g)) + ")";
                    return constant(c, ptrSpace);
                }
                auto it = names.find(v);
                if (it == names.end())
                {
                    diag.error("internal: value without a name");
                    return "undef";
                }
                return it->second;
            }

            // "type value" of an operand
            std::string typed(const Value* v, unsigned ptrSpace = SpaceUnknown)
            {
                unsigned space = ptrSpace == SpaceUnknown ? spaceOf(v) : ptrSpace;
                return type(v->getType(), space) + " " + ref(v, space);
            }

            // A pointer operand, as a pointer to pointee: "T addrspace(n)* x"
            std::string pointerTo(const Value* p, Type* pointee, unsigned& space)
            {
                space = spaceOf(p);
                std::string to = ptrType(space, type(pointee));
                if (auto* g = dyn_cast<GlobalVariable>(p))
                {
                    std::string from = ptrType(space, type(g->getValueType()));
                    std::string name = "@" + quoted(g->getName());
                    if (from == to)
                        return to + " " + name;
                    return to + " bitcast (" + from + " " + name + " to " + to + ")";
                }
                if (isa<ConstantPointerNull>(p)) return to + " null";
                if (isa<UndefValue>(p)) return to + " undef";
                if (to == ptrType(space))
                    return to + " " + ref(p);
                std::string t = temp();
                line(t + " = bitcast " + ptrType(space) + " " + ref(p) + " to " + to);
                return to + " " + t;
            }

            // An instruction's result t (a typed pointer) as the i8 pointer v
            void castResult(const std::string& v, const std::string& t, const std::string& from, unsigned space)
            {
                line(v + " = bitcast " + from + " " + t + " to " + ptrType(space));
            }

            static std::string fastMath(const Instruction& inst)
            {
                if (!isa<FPMathOperator>(inst))
                    return "";
                FastMathFlags f = inst.getFastMathFlags();
                if (f.isFast()) return "fast ";
                std::string s;
                if (f.noNaNs()) s += "nnan ";
                if (f.noInfs()) s += "ninf ";
                if (f.noSignedZeros()) s += "nsz ";
                if (f.allowReciprocal()) s += "arcp ";
                if (f.allowContract()) s += "contract ";
                if (f.approxFunc()) s += "afn ";
                if (f.allowReassoc()) s += "reassoc ";
                return s;
            }

            static std::string align(MaybeAlign a)
            {
                return a ? ", align " + std::to_string(a->value()) : "";
            }

            void declare(const std::string& name, Type* ret, const std::vector<std::string>& params,
                         bool pure)
            {
                if (declarations.count(name))
                    return;
                std::string s = "declare " + type(ret) + " @" + quoted(name) + "(";
                for (size_t i = 0; i < params.size(); ++i)
                    s += (i ? ", " : "") + params[i];
                s += ")";
                if (pure)
                    s += " #1";
                declarations[name] = s;
            }

            // llvm.vector.reduce.{add,mul,and,or,xor,umin,umax,smin,smax}
            // on integer vectors and llvm.vector.reduce.{fadd,fmul,fmin,fmax}
            // on floating point vectors, as a chain of scalar operations
            // (integer min and max: compare and select; fmin and fmax: AIR's
            // scalar fmin and fmax, which, like the reductions, return the
            // other operand for a NaN; fadd and fmul: in order, from the start
            // value, which is right with or without reassociation)
            bool vectorReduce(const IntrinsicInst& ii, const std::string& v)
            {
                const char* op = nullptr;
                const char* cmp = nullptr;
                const char* fcall = nullptr;
                bool fp = false;
                switch (ii.getIntrinsicID())
                {
                case Intrinsic::vector_reduce_add: op = "add"; break;
                case Intrinsic::vector_reduce_mul: op = "mul"; break;
                case Intrinsic::vector_reduce_and: op = "and"; break;
                case Intrinsic::vector_reduce_or:  op = "or"; break;
                case Intrinsic::vector_reduce_xor: op = "xor"; break;
                case Intrinsic::vector_reduce_umin: cmp = "ult"; break;
                case Intrinsic::vector_reduce_umax: cmp = "ugt"; break;
                case Intrinsic::vector_reduce_smin: cmp = "slt"; break;
                case Intrinsic::vector_reduce_smax: cmp = "sgt"; break;
                case Intrinsic::vector_reduce_fadd: op = "fadd"; fp = true; break;
                case Intrinsic::vector_reduce_fmul: op = "fmul"; fp = true; break;
                case Intrinsic::vector_reduce_fmin: fcall = "fmin"; fp = true; break;
                case Intrinsic::vector_reduce_fmax: fcall = "fmax"; fp = true; break;
                default: return false;
                }
                // fadd and fmul take the start value first, then the vector
                bool hasStart = fp && op;
                const Value* vec = ii.getArgOperand(hasStart ? 1 : 0);
                auto* vt = dyn_cast<FixedVectorType>(vec->getType());
                if (!vt || (fp ? !vt->getElementType()->isFloatingPointTy() : !vt->getElementType()->isIntegerTy()))
                    return false;
                std::string et = type(vt->getElementType());
                std::string fm = fastMath(ii);
                std::string fname;
                if (fcall)
                {
                    bool fast = ii.getFastMathFlags().approxFunc();
                    fname = std::string("air.") + (fast ? "fast_" : "") + fcall + "." + typeSuffix(vt->getElementType());
                    declare(fname, vt->getElementType(), { et, et }, true);
                }
                std::string acc = hasStart ? ref(ii.getArgOperand(0)) : "";
                unsigned n = vt->getNumElements();
                for (unsigned i = 0; i < n; ++i)
                {
                    bool last = i + 1 == n;
                    bool first = acc.empty();
                    std::string e = last && first ? v : temp();
                    line(e + " = extractelement " + typed(vec) + ", i32 " + std::to_string(i));
                    if (!first)
                    {
                        std::string r = last ? v : temp();
                        if (cmp)
                        {
                            std::string c = temp();
                            line(c + " = icmp " + cmp + " " + et + " " + acc + ", " + e);
                            line(r + " = select i1 " + c + ", " + et + " " + acc + ", " + et + " " + e);
                        }
                        else if (fcall)
                            line(r + " = call " + fm + et + " @" + quoted(fname) + "(" + et + " " + acc + ", " + et + " " + e + ")");
                        else
                            line(r + " = " + op + " " + (fp ? fm : "") + et + " " + acc + ", " + e);
                        e = r;
                    }
                    acc = e;
                }
                return true;
            }

            void call(const CallInst& ci, const std::string& v)
            {
                const Function* callee = ci.getCalledFunction();
                if (!callee || ci.isInlineAsm())
                {
                    diag.error("indirect call or inline assembly in " + ci.getFunction()->getName().str());
                    return;
                }
                std::string name = callee->getName().str();
                unsigned numArgs = ci.arg_size();
                bool pure = false;

                if (callee->isDeclaration() && !callee->isIntrinsic())
                    for (const char* f : libmFunctions)
                    {
                        Type* t = ci.getType();
                        if (name == std::string(f) + "f" && t->isFloatTy() || name == f && t->isDoubleTy())
                        {
                            bool fast = std::string(f) != "fmod" && ci.getFastMathFlags().approxFunc();
                            name = std::string("air.") + (fast ? "fast_" : "") + f + "." + typeSuffix(t);
                            pure = true;
                            break;
                        }
                    }

                if (auto* ii = dyn_cast<IntrinsicInst>(&ci))
                {
                    Intrinsic::ID id = ii->getIntrinsicID();
                    std::string suffix = typeSuffix(ci.getType());
                    bool mapped = false;
                    for (const MathIntrinsic& m : mathIntrinsics)
                        if (m.id == id && !suffix.empty())
                        {
                            bool fast = m.hasFast && ci.getFastMathFlags().approxFunc();
                            name = std::string("air.") + (fast ? "fast_" : "") + m.air + "." + suffix;
                            numArgs = m.args;
                            mapped = pure = true;
                        }
                    for (const IntIntrinsic& m : intIntrinsics)
                        if (m.id == id && !suffix.empty())
                        {
                            name = std::string("air.") + m.air + "." + m.sign + suffix;
                            numArgs = m.args;
                            mapped = pure = true;
                        }
                    // llvm.tan, llvm.atan, llvm.atan2, ... (LLVM 19 and newer
                    // make intrinsics of libm functions; matched by name, as
                    // older LLVMs have no Intrinsic IDs for them)
                    if (!mapped && !suffix.empty())
                        for (const char* f : libmFunctions)
                            if (name == std::string("llvm.") + f + "." + suffix)
                            {
                                bool fast = std::string(f) != "fmod" && ci.getFastMathFlags().approxFunc();
                                name = std::string("air.") + (fast ? "fast_" : "") + f + "." + suffix;
                                mapped = pure = true;
                                break;
                            }
                    if (vectorReduce(*ii, v))
                        return;
                    if (id == Intrinsic::memcpy || id == Intrinsic::memmove || id == Intrinsic::memset)
                    {
                        const char* op = id == Intrinsic::memcpy ? "memcpy" : id == Intrinsic::memmove ? "memmove" : "memset";
                        unsigned dst = spaceOf(ci.getArgOperand(0));
                        name = std::string("llvm.") + op + ".p" + std::to_string(dst) + "i8";
                        if (id != Intrinsic::memset)
                            name += ".p" + std::to_string(spaceOf(ci.getArgOperand(1))) + "i8";
                        name += "." + typeSuffix(ci.getArgOperand(2)->getType());
                        mapped = true;
                    }
                    if (!mapped)
                    {
                        diag.error("intrinsic " + name + " has no AIR equivalent (yet)");
                        return;
                    }
                }

                // printf's strings, in any address space
                if (name == "fakeOwlPrintfString")
                {
                    unsigned s = spaceOf(ci.getArgOperand(0));
                    name += s == SpaceThread ? "Thread" : s == SpaceConstant ? "Constant" : "";
                }

                std::vector<std::string> args, params;
                // the runtime's functions and kept ones get the state
                if (isRuntime(name) || !callee->isDeclaration())
                {
                    args.push_back(ptrType(SpaceThread) + " %state");
                    params.push_back(ptrType(SpaceThread));
                }
                for (unsigned i = 0; i < numArgs; ++i)
                {
                    const Value* a = ci.getArgOperand(i);
                    args.push_back(typed(a));
                    params.push_back(type(a->getType(), spaceOf(a)));
                }
                if (callee->isDeclaration())
                    declare(name, ci.getType(), params, pure);

                std::string s = ci.getType()->isVoidTy() ? "" : v + " = ";
                s += "call " + fastMath(ci) + type(ci.getType(), spaceOf(&ci)) + " @" + quoted(name) + "(";
                for (size_t i = 0; i < args.size(); ++i)
                    s += (i ? ", " : "") + args[i];
                line(s + ")");
            }

            // Atomics: 32 bit, on device memory (relaxed, device scope)
            bool atomicOperand(const Instruction& inst, const Value* p, Type* t)
            {
                if (spaceOf(p) != SpaceDevice || !(t->isIntegerTy(32) || t->isFloatTy()))
                {
                    diag.error("atomics on 32 bit values in device memory only (" + inst.getFunction()->getName().str() + ")");
                    return false;
                }
                return true;
            }

            void atomicRMW(const AtomicRMWInst& rmw, const std::string& v)
            {
                Type* t = rmw.getType();
                if (!atomicOperand(rmw, rmw.getPointerOperand(), t))
                    return;
                std::string op;
                switch (rmw.getOperation())
                {
                case AtomicRMWInst::Xchg: op = "xchg"; break;
                case AtomicRMWInst::Add:  op = "add.s"; break;
                case AtomicRMWInst::Sub:  op = "sub.s"; break;
                case AtomicRMWInst::And:  op = "and.s"; break;
                case AtomicRMWInst::Or:   op = "or.s"; break;
                case AtomicRMWInst::Xor:  op = "xor.s"; break;
                case AtomicRMWInst::Max:  op = "max.s"; break;
                case AtomicRMWInst::Min:  op = "min.s"; break;
                case AtomicRMWInst::UMax: op = "max.u"; break;
                case AtomicRMWInst::UMin: op = "min.u"; break;
                case AtomicRMWInst::FAdd: op = "add"; break;
                case AtomicRMWInst::FSub: op = "sub"; break;
                default: break;
                }
                bool fp = t->isFloatTy();
                if (op.empty() || fp != (rmw.getOperation() == AtomicRMWInst::FAdd || rmw.getOperation() == AtomicRMWInst::FSub
                                         || rmw.getOperation() == AtomicRMWInst::Xchg))
                {
                    diag.error(std::string("unsupported atomic operation ") + AtomicRMWInst::getOperationName(rmw.getOperation()).str()
                               + " on " + type(t) + " (" + rmw.getFunction()->getName().str() + ")");
                    return;
                }
                const Value* val = rmw.getValOperand();
                std::string name = "air.atomic.global." + op + "." + typeSuffix(t);
                unsigned ps;
                std::string p = pointerTo(rmw.getPointerOperand(), t, ps);
                std::string pt = ptrType(SpaceDevice, type(t));
                declare(name, t, { pt, type(t), "i32", "i32", "i1" }, false);
                line(v + " = call " + type(t) + " @" + quoted(name) + "(" + p + ", " + type(t) + " " + ref(val)
                     + ", i32 0, i32 2, i1 true)");
            }

            // A strong compare and exchange (a runtime function; Metal has
            // the weak one only)
            void atomicCmpXchg(const AtomicCmpXchgInst& cas, const std::string& v)
            {
                Type* t = cas.getCompareOperand()->getType();
                if (!atomicOperand(cas, cas.getPointerOperand(), t) || !t->isIntegerTy(32))
                    return;
                std::string name = "__fake_owl_atomic_cas_i32";
                declare(name, t, { ptrType(SpaceDevice), "i32", "i32" }, false);
                std::string old = temp(), eq = temp(), first = temp();
                line(old + " = call i32 @" + name + "(" + ptrType(SpaceDevice) + " " + ref(cas.getPointerOperand())
                     + ", i32 " + ref(cas.getCompareOperand()) + ", i32 " + ref(cas.getNewValOperand()) + ")");
                line(eq + " = icmp eq i32 " + old + ", " + ref(cas.getCompareOperand()));
                line(first + " = insertvalue { i32, i1 } undef, i32 " + old + ", 0");
                line(v + " = insertvalue { i32, i1 } " + first + ", i1 " + eq + ", 1");
            }

            void instruction(const Instruction& inst)
            {
                std::string v = names[&inst];
                unsigned space = spaceOf(&inst);

                if (auto* ret = dyn_cast<ReturnInst>(&inst))
                    line(ret->getReturnValue() ? "ret " + typed(ret->getReturnValue()) : "ret void");
                else if (auto* br = dyn_cast<BranchInst>(&inst))
                {
                    if (br->isUnconditional())
                        line("br label " + names[br->getSuccessor(0)]);
                    else
                        line("br " + typed(br->getCondition()) + ", label " + names[br->getSuccessor(0)]
                             + ", label " + names[br->getSuccessor(1)]);
                }
                else if (auto* sw = dyn_cast<SwitchInst>(&inst))
                {
                    std::string s = "switch " + typed(sw->getCondition()) + ", label "
                                    + names[sw->getDefaultDest()] + " [";
                    for (auto& c : sw->cases())
                        s += " " + typed(c.getCaseValue()) + ", label " + names[c.getCaseSuccessor()];
                    line(s + " ]");
                }
                else if (isa<UnreachableInst>(inst))
                    line("unreachable");
                else if (auto* phi = dyn_cast<PHINode>(&inst))
                {
                    std::string s = v + " = phi " + type(phi->getType(), space);
                    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
                        s += std::string(i ? "," : "") + " [ " + ref(phi->getIncomingValue(i), space) + ", "
                             + names[phi->getIncomingBlock(i)] + " ]";
                    line(s);
                }
                else if (auto* sel = dyn_cast<SelectInst>(&inst))
                    line(v + " = select " + fastMath(inst) + typed(sel->getCondition()) + ", "
                         + typed(sel->getTrueValue(), space) + ", " + typed(sel->getFalseValue(), space));
                else if (auto* bin = dyn_cast<BinaryOperator>(&inst))
                {
                    std::string flags;
                    if (isa<OverflowingBinaryOperator>(bin))
                    {
                        if (bin->hasNoUnsignedWrap()) flags += "nuw ";
                        if (bin->hasNoSignedWrap()) flags += "nsw ";
                    }
                    if (isa<PossiblyExactOperator>(bin) && bin->isExact())
                        flags += "exact ";
                    line(v + " = " + bin->getOpcodeName() + " " + flags + fastMath(inst)
                         + typed(bin->getOperand(0)) + ", " + ref(bin->getOperand(1)));
                }
                else if (auto* un = dyn_cast<UnaryOperator>(&inst))
                    line(v + " = " + un->getOpcodeName() + " " + fastMath(inst) + typed(un->getOperand(0)));
                else if (auto* cmp = dyn_cast<CmpInst>(&inst))
                {
                    const Value* a = cmp->getOperand(0);
                    const Value* b = cmp->getOperand(1);
                    unsigned ps = a->getType()->isPointerTy() ? (isa<Constant>(a) ? spaceOf(b) : spaceOf(a)) : SpaceDevice;
                    line(v + " = " + cmp->getOpcodeName() + " " + fastMath(inst)
                         + CmpInst::getPredicateName(cmp->getPredicate()).str() + " "
                         + type(a->getType(), ps) + " " + ref(a, ps) + ", " + ref(b, ps));
                }
                else if (auto* alloca = dyn_cast<AllocaInst>(&inst))
                {
                    std::string t = type(alloca->getAllocatedType());
                    std::string count = alloca->isArrayAllocation() ? ", " + typed(alloca->getArraySize()) : "";
                    if (t == "i8")
                        line(v + " = alloca i8" + count + align(alloca->getAlign()));
                    else
                    {
                        std::string a = temp();
                        line(a + " = alloca " + t + count + align(alloca->getAlign()));
                        castResult(v, a, ptrType(SpaceThread, t), SpaceThread);
                    }
                }
                else if (auto* load = dyn_cast<LoadInst>(&inst))
                {
                    unsigned ps;
                    std::string p = pointerTo(load->getPointerOperand(), load->getType(), ps);
                    line(v + " = load " + std::string(load->isVolatile() ? "volatile " : "")
                         + type(load->getType()) + ", " + p + align(load->getAlign()));
                }
                else if (auto* store = dyn_cast<StoreInst>(&inst))
                {
                    unsigned ps;
                    const Value* val = store->getValueOperand();
                    std::string p = pointerTo(store->getPointerOperand(), val->getType(), ps);
                    line(std::string("store ") + (store->isVolatile() ? "volatile " : "")
                         + type(val->getType()) + " " + ref(val) + ", " + p + align(store->getAlign()));
                }
                else if (auto* gep = dyn_cast<GetElementPtrInst>(&inst))
                {
                    if (gep->getType()->isVectorTy())
                    {
                        diag.error("vector GEPs are not supported");
                        return;
                    }
                    unsigned ps;
                    Type* source = gep->getSourceElementType();
                    std::string p = pointerTo(gep->getPointerOperand(), source, ps);
                    std::vector<Value*> indices(gep->idx_begin(), gep->idx_end());
                    Type* result = GetElementPtrInst::getIndexedType(source, indices);
                    std::string s = (gep->isInBounds() ? "getelementptr inbounds " : "getelementptr ")
                                    + type(source) + ", " + p;
                    for (const Value* i : indices)
                        s += ", " + typed(i);
                    std::string rt = type(result);
                    if (rt == "i8")
                        line(v + " = " + s);
                    else
                    {
                        std::string g = temp();
                        line(g + " = " + s);
                        castResult(v, g, ptrType(ps, rt), ps);
                    }
                }
                else if (auto* cast = dyn_cast<CastInst>(&inst))
                {
                    const Value* src = cast->getOperand(0);
                    if (isa<BitCastInst>(cast) && cast->getType()->isPointerTy())
                        names[&inst] = ref(src); // no-op with opaque pointers
                    else if (isa<AddrSpaceCastInst>(cast))
                        diag.error("address space casts are not supported");
                    else
                        line(v + " = " + cast->getOpcodeName() + " " + typed(src) + " to "
                             + type(cast->getType(), space));
                }
                else if (auto* ci = dyn_cast<CallInst>(&inst))
                    call(*ci, v);
                else if (auto* ee = dyn_cast<ExtractElementInst>(&inst))
                    line(v + " = extractelement " + typed(ee->getVectorOperand()) + ", " + typed(ee->getIndexOperand()));
                else if (auto* ie = dyn_cast<InsertElementInst>(&inst))
                    line(v + " = insertelement " + typed(ie->getOperand(0)) + ", " + typed(ie->getOperand(1))
                         + ", " + typed(ie->getOperand(2)));
                else if (auto* sv = dyn_cast<ShuffleVectorInst>(&inst))
                {
                    SmallVector<int, 16> mask;
                    sv->getShuffleMask(mask);
                    std::string m = "<";
                    for (size_t i = 0; i < mask.size(); ++i)
                        m += (i ? ", i32 " : "i32 ") + (mask[i] < 0 ? std::string("undef") : std::to_string(mask[i]));
                    line(v + " = shufflevector " + typed(sv->getOperand(0)) + ", " + typed(sv->getOperand(1))
                         + ", <" + std::to_string(mask.size()) + " x i32> " + m + ">");
                }
                else if (auto* ev = dyn_cast<ExtractValueInst>(&inst))
                {
                    std::string s = v + " = extractvalue " + typed(ev->getAggregateOperand());
                    for (unsigned i : ev->indices())
                        s += ", " + std::to_string(i);
                    line(s);
                }
                else if (auto* iv = dyn_cast<InsertValueInst>(&inst))
                {
                    std::string s = v + " = insertvalue " + typed(iv->getAggregateOperand()) + ", "
                                    + typed(iv->getInsertedValueOperand());
                    for (unsigned i : iv->indices())
                        s += ", " + std::to_string(i);
                    line(s);
                }
                else if (auto* rmw = dyn_cast<AtomicRMWInst>(&inst))
                    atomicRMW(*rmw, v);
                else if (auto* cas = dyn_cast<AtomicCmpXchgInst>(&inst))
                    atomicCmpXchg(*cas, v);
                else if (auto* fr = dyn_cast<FreezeInst>(&inst))
                {
                    if (fr->getType()->isPointerTy())
                        names[&inst] = ref(fr->getOperand(0));
                    else
                        line(v + " = freeze " + typed(fr->getOperand(0)));
                }
                else
                    diag.error(std::string("unsupported instruction '") + inst.getOpcodeName() + "' in "
                               + inst.getFunction()->getName().str());
            }

            std::string function(Function& f)
            {
                names.clear();
                body.clear();
                nextTemp = 0;
                unsigned n = 0;
                std::string header = "define " + type(f.getReturnType(), spaceOf(&f)) + " @" + quoted(f.getName()) + "(";
                if (options.passState)
                {
                    header += ptrType(SpaceThread) + " %state";
                    ++n;
                }
                for (Argument& a : f.args())
                {
                    names[&a] = "%a" + std::to_string(n);
                    header += (n ? ", " : "") + type(a.getType(), spaceOf(&a)) + " " + names[&a];
                    ++n;
                }
                // kept functions stay functions on the GPU, too
                header += f.hasFnAttribute(KeptAttribute) ? ") #2 {\n" : ") #0 {\n";
                n = 0;
                for (BasicBlock& bb : f)
                {
                    names[&bb] = "%bb" + std::to_string(n++);
                    for (Instruction& inst : bb)
                        if (!inst.getType()->isVoidTy())
                            names[&inst] = "%v" + std::to_string(nextTemp++);
                }
                for (BasicBlock& bb : f)
                {
                    body += names[&bb].substr(1) + ":\n";
                    for (Instruction& inst : bb)
                        instruction(inst);
                }
                return header + body + "}\n";
            }

            std::string global(GlobalVariable& g)
            {
                std::string s = "@" + quoted(g.getName()) + " = internal addrspace(" + std::to_string(SpaceConstant)
                                + ") constant " + type(g.getValueType()) + " ";
                s += g.hasInitializer() ? constant(g.getInitializer()) : "zeroinitializer";
                return s + align(g.getAlign()) + "\n";
            }
        };
    } // namespace

    void writeAir(Module& module, const SpaceMap& spaces, const Options& options, raw_ostream& out,
                  Diagnostics& diag)
    {
        Writer w(module, spaces, options, diag);

        std::string functions;
        std::vector<std::string> visible;
        for (Function& f : module)
            if (!f.isDeclaration())
                functions += "\n" + w.function(f);

        out << "; generated by fake_owl_air from " << module.getModuleIdentifier() << "\n";
        out << "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32"
               "-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128"
               "-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n";
        // keep in step with FAKE_OWL_METAL_TARGET (src/CMakeLists.txt)
        out << "target triple = \"air64-apple-macosx14.0.0\"\n\n";

        for (StructType* st : module.getIdentifiedStructTypes())
        {
            out << "%" << quoted(st->getName()) << " = type ";
            if (st->isOpaque())
            {
                out << "opaque\n";
                continue;
            }
            out << (st->isPacked() ? "<{ " : "{ ");
            for (unsigned i = 0; i < st->getNumElements(); ++i)
                out << (i ? ", " : "") << w.type(st->getElementType(i));
            out << (st->isPacked() ? " }>\n" : " }\n");
        }
        out << "\n";
        for (GlobalVariable& g : module.globals())
            if (g.isConstant() && !g.use_empty())
                out << w.global(g);

        out << functions << "\n";

        if (options.passState)
        {
            std::string state = ptrType(SpaceThread) + " %state";
            std::string boundsParams = ", " + ptrType(SpaceDevice) + " %geomData, " + ptrType(SpaceThread)
                    + " %bounds, i32 %primID";
            std::string kernelParams = ", " + ptrType(SpaceDevice) + " %args";
            auto dispatcher = [&](const char* name, const char* prefix)
            {
                bool kernel = prefix == nullptr;
                std::string moreParams = kernel ? kernelParams
                        : std::string(prefix) == "__boundsFunc__" ? boundsParams : "";
                std::map<uint32_t, std::string> ids;
                for (const Entry& e : options.entries)
                {
                    if (kernel ? !isKernel(e.name) : e.name.find(prefix) != 0)
                        continue;
                    uint32_t id = programId(e.name);
                    if (ids.count(id))
                        diag.error("programs " + ids[id] + " and " + e.name + " have the same id");
                    ids[id] = e.name;
                }
                std::string params = state + ", i32 %id" + moreParams;
                std::string args = state + moreParams;
                out << "define void @" << name << "(" << params << ") #0 {\n";
                out << "entry:\n  switch i32 %id, label %done [";
                unsigned n = 0;
                for (auto& [id, program] : ids)
                    out << "\n    i32 " << int32_t(id) << ", label %p" << n++;
                out << "\n  ]\n";
                n = 0;
                for (auto& [id, program] : ids)
                    out << "p" << n++ << ":\n  call void @" << quoted(program) << "(" << args
                        << ")\n  br label %done\n";
                out << "done:\n  ret void\n}\n\n";
            };
            // One per kind of program, so that the call graph has no
            // cycles unless programs trace from closest-hit or miss
            dispatcher("fakeOwlCallRayGen", "__raygen__");
            dispatcher("fakeOwlCallClosestHit", "__closesthit__");
            dispatcher("fakeOwlCallAnyHit", "__anyhit__");
            dispatcher("fakeOwlCallIntersection", "__intersection__");
            dispatcher("fakeOwlCallMiss", "__miss__");
            dispatcher("fakeOwlCallBounds", "__boundsFunc__");
            dispatcher("fakeOwlCallKernel", nullptr);

            // Visible functions of the programs (see Options::moduleTag)
            for (const Entry& e : options.entries)
            {
                if (e.name.find("__boundsFunc__") == 0 || isKernel(e.name))
                    continue;
                // ..._<frame size>_<program>: the host sizes the
                // per-thread stacks of frames with it
                std::string frame = "0";
                if (Function* f = module.getFunction(e.name); f && f->hasFnAttribute("fake-owl-frame"))
                    frame = f->getFnAttribute("fake-owl-frame").getValueAsString().str();
                std::string name = "fakeOwlVisible_" + options.moduleTag + "_" + frame + "_" + e.name;
                out << "define void @" << quoted(name) << "(" << state << ") #0 {\n"
                    << "entry:\n  call void @" << quoted(e.name) << "(" << state << ")\n  ret void\n}\n\n";
                visible.push_back(name);
            }
        }

        for (auto& [name, decl] : w.declarations)
            out << decl << "\n";

        out << "\nattributes #0 = { nounwind }\n";
        out << "attributes #1 = { nounwind readnone }\n";
        out << "attributes #2 = { nounwind noinline }\n\n";
        out << "!llvm.module.flags = !{!0}\n"
               "!air.version = !{!1}\n"
               "!air.language_version = !{!2}\n"
               "!0 = !{i32 1, !\"wchar_size\", i32 4}\n"
               "!1 = !{i32 2, i32 6, i32 0}\n"
               "!2 = !{!\"Metal\", i32 3, i32 1, i32 0}\n";
        if (!visible.empty())
        {
            // !{function, !{}, arguments}, as metal writes for [[visible]]
            unsigned first = 3, empty = first + unsigned(visible.size()), args = empty + 1;
            out << "!air.visible = !{";
            for (size_t i = 0; i < visible.size(); ++i)
                out << (i ? ", !" : "!") << first + i;
            out << "}\n";
            for (size_t i = 0; i < visible.size(); ++i)
                out << "!" << first + i << " = !{void (" << ptrType(SpaceThread) << ")* @" << quoted(visible[i])
                    << ", !" << empty << ", !" << args << "}\n";
            out << "!" << empty << " = !{}\n";
            out << "!" << args << " = !{!" << args + 1 << "}\n";
            out << "!" << args + 1 << " = !{i32 0, !\"air.visible_input\", !\"air.arg_type_name\", !\"void\", "
                   "!\"air.arg_name\", !\"state\"}\n";
        }
    }
} // air
