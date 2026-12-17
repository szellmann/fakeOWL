// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <functional>
#include <map>
#include <optional>
#include <set>

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/LowerInvoke.h>

#include "Air.h"

using namespace llvm;

namespace air
{
    // keptFunctions(): instructions (with what a function calls)
    static const uint64_t MinKeptSize = 200;
    static const uint64_t MinKeptSavings = 5000;

    // Instructions using constant expressions get them as instructions:
    // the writer then only deals with plain operands
    static void expandConstantExprs(Function& f)
    {
        std::vector<Instruction*> work;
        for (BasicBlock& bb : f)
            for (Instruction& inst : bb)
                work.push_back(&inst);

        while (!work.empty())
        {
            Instruction* inst = work.back();
            work.pop_back();
            for (unsigned i = 0; i < inst->getNumOperands(); ++i)
            {
                auto* ce = dyn_cast<ConstantExpr>(inst->getOperand(i));
                if (!ce)
                    continue;
                Instruction* expanded = ce->getAsInstruction();
                if (auto* phi = dyn_cast<PHINode>(inst))
                    expanded->insertBefore(phi->getIncomingBlock(i)->getTerminator());
                else
                    expanded->insertBefore(inst);
                inst->setOperand(i, expanded);
                work.push_back(expanded);
            }
        }
    }

    // ARM NEON intrinsics (from SIMD code written for the CPU, compiled
    // for arm64 hosts), expanded into generic operations. NaN handling may
    // differ: fmin/fmax become minnum/maxnum (AIR's fmin/fmax), which
    // return the other operand where NEON returns NaN. The reciprocal
    // (square root) estimates are exact here; the Newton steps that
    // usually follow them keep them so.
    static bool expandNeonIntrinsic(IntrinsicInst& call)
    {
        StringRef name = call.getCalledFunction()->getName();
        const StringRef prefix = "llvm.aarch64.neon.";
        if (!name.starts_with(prefix))
            return false;
        // fmin.v4f32 -> fmin
        StringRef op = name.drop_front(prefix.size()).split('.').first;

        IRBuilder<> b(&call);
        Type* t = call.getType();
        auto arg = [&](unsigned i) { return call.getArgOperand(i); };
        auto one = [&](Type* ty) { return ConstantFP::get(ty, 1.0); };
        Value* result = nullptr;

        if (op == "fmin" || op == "fminnm")
            result = b.CreateBinaryIntrinsic(Intrinsic::minnum, arg(0), arg(1));
        else if (op == "fmax" || op == "fmaxnm")
            result = b.CreateBinaryIntrinsic(Intrinsic::maxnum, arg(0), arg(1));
        else if (op == "fminv" || op == "fminnmv" || op == "fmaxv" || op == "fmaxnmv")
        {
            // across the vector's elements
            Intrinsic::ID id = op.starts_with("fmin") ? Intrinsic::minnum : Intrinsic::maxnum;
            Value* vec = arg(0);
            auto* vt = dyn_cast<FixedVectorType>(vec->getType());
            if (!vt)
                return false;
            result = b.CreateExtractElement(vec, uint64_t(0));
            for (unsigned i = 1; i < vt->getNumElements(); ++i)
                result = b.CreateBinaryIntrinsic(id, result, b.CreateExtractElement(vec, uint64_t(i)));
        }
        else if (op == "frecpe")
            result = b.CreateFDiv(one(t), arg(0));
        else if (op == "frecps")
            // 2 - a*b
            result = b.CreateFSub(ConstantFP::get(t, 2.0), b.CreateFMul(arg(0), arg(1)));
        else if (op == "frsqrte")
            result = b.CreateFDiv(one(t), b.CreateUnaryIntrinsic(Intrinsic::sqrt, arg(0)));
        else if (op == "frsqrts")
            // (3 - a*b) / 2
            result = b.CreateFMul(b.CreateFSub(ConstantFP::get(t, 3.0), b.CreateFMul(arg(0), arg(1))),
                                  ConstantFP::get(t, 0.5));
        else
            return false;

        call.replaceAllUsesWith(result);
        call.eraseFromParent();
        return true;
    }

    // Intrinsics without an AIR equivalent, expanded into integer
    // operations on the bits of the float (scalar or vector)
    static bool expandIntrinsic(IntrinsicInst& call)
    {
        if (expandNeonIntrinsic(call))
            return true;

        Intrinsic::ID id = call.getIntrinsicID();
        if (id != Intrinsic::copysign && id != Intrinsic::is_fpclass)
            return false;

        IRBuilder<> b(&call);
        Value* x = call.getArgOperand(0);
        Type* ft = x->getType();
        unsigned bits = ft->getScalarSizeInBits();
        Type* it = ft->isVectorTy() ? VectorType::get(b.getIntNTy(bits), cast<VectorType>(ft)->getElementCount())
                                    : (Type*)b.getIntNTy(bits);
        auto c = [&](const APInt& v) { return ConstantInt::get(it, v); };
        APInt sign = APInt::getSignMask(bits);
        APInt mag = ~sign;
        unsigned mantissa = APFloat::semanticsPrecision(ft->getScalarType()->getFltSemantics()) - 1;
        APInt inf = APInt::getBitsSet(bits, mantissa, bits - 1);
        APInt quiet = APInt::getOneBitSet(bits, mantissa - 1);
        APInt minNormal = APInt::getOneBitSet(bits, mantissa);

        Value* xi = b.CreateBitCast(x, it);
        Value* result = nullptr;
        if (id == Intrinsic::copysign)
        {
            Value* yi = b.CreateBitCast(call.getArgOperand(1), it);
            Value* r = b.CreateOr(b.CreateAnd(xi, c(mag)), b.CreateAnd(yi, c(sign)));
            result = b.CreateBitCast(r, ft);
        }
        else
        {
            unsigned mask = unsigned(cast<ConstantInt>(call.getArgOperand(1))->getZExtValue());
            Value* abs = b.CreateAnd(xi, c(mag));
            Value* neg = b.CreateICmpNE(b.CreateAnd(xi, c(sign)), c(APInt(bits, 0)));
            Value* pos = b.CreateNot(neg);
            Value* isInf = b.CreateICmpEQ(abs, c(inf));
            Value* isNan = b.CreateICmpUGT(abs, c(inf));
            Value* isQuiet = b.CreateICmpNE(b.CreateAnd(abs, c(quiet)), c(APInt(bits, 0)));
            Value* isZero = b.CreateICmpEQ(abs, c(APInt(bits, 0)));
            Value* isSub = b.CreateAnd(b.CreateICmpULT(abs, c(minNormal)), b.CreateNot(isZero));
            Value* isNormal = b.CreateAnd(b.CreateICmpUGE(abs, c(minNormal)), b.CreateICmpULT(abs, c(inf)));
            Value* classes[10] = {
                b.CreateAnd(isNan, b.CreateNot(isQuiet)), b.CreateAnd(isNan, isQuiet),
                b.CreateAnd(isInf, neg), b.CreateAnd(isNormal, neg), b.CreateAnd(isSub, neg), b.CreateAnd(isZero, neg),
                b.CreateAnd(isZero, pos), b.CreateAnd(isSub, pos), b.CreateAnd(isNormal, pos), b.CreateAnd(isInf, pos) };
            result = ConstantInt::getFalse(call.getType());
            for (unsigned i = 0; i < 10; ++i)
                if (mask & (1u << i))
                    result = b.CreateOr(result, classes[i]);
        }
        call.replaceAllUsesWith(result);
        call.eraseFromParent();
        return true;
    }

    // Bitcasts between vectors of i1 and integers (SIMD code's masks:
    // movemask), which Metal's GPU compiler can't legalize, as element
    // operations; freezes of masks are dropped
    static void expandMaskBitcasts(Function& f)
    {
        for (BasicBlock& bb : f)
            for (Instruction& inst : make_early_inc_range(bb))
            {
                // Freezes of masks, which it can't legalize either: the
                // mask as it is
                if (auto* fr = dyn_cast<FreezeInst>(&inst))
                {
                    if (auto* vt = dyn_cast<FixedVectorType>(fr->getType()); vt && vt->getElementType()->isIntegerTy(1))
                    {
                        fr->replaceAllUsesWith(fr->getOperand(0));
                        fr->eraseFromParent();
                    }
                    continue;
                }
                auto* bc = dyn_cast<BitCastInst>(&inst);
                if (!bc)
                    continue;
                Type* from = bc->getSrcTy();
                Type* to = bc->getDestTy();
                IRBuilder<> b(bc);
                if (auto* vt = dyn_cast<FixedVectorType>(from);
                    vt && vt->getElementType()->isIntegerTy(1) && to->isIntegerTy())
                {
                    // <N x i1> -> iN: bit i is element i
                    Value* r = ConstantInt::get(to, 0);
                    for (unsigned i = 0; i < vt->getNumElements(); ++i)
                    {
                        Value* e = b.CreateZExt(b.CreateExtractElement(bc->getOperand(0), uint64_t(i)), to);
                        r = b.CreateOr(r, i ? b.CreateShl(e, i) : e);
                    }
                    bc->replaceAllUsesWith(r);
                    bc->eraseFromParent();
                }
                else if (auto* vt = dyn_cast<FixedVectorType>(to);
                         vt && vt->getElementType()->isIntegerTy(1) && from->isIntegerTy())
                {
                    // iN -> <N x i1>
                    Value* r = PoisonValue::get(vt);
                    for (unsigned i = 0; i < vt->getNumElements(); ++i)
                    {
                        Value* bit = b.CreateTrunc(i ? b.CreateLShr(bc->getOperand(0), i) : bc->getOperand(0),
                                                   b.getInt1Ty());
                        r = b.CreateInsertElement(r, bit, uint64_t(i));
                    }
                    bc->replaceAllUsesWith(r);
                    bc->eraseFromParent();
                }
            }
    }

    // 128-bit vectors as i128 (what the optimizer makes of copying parts
    // of vectors: bitcast to i128, lshr, trunc), which Metal's GPU
    // compiler can't legalize, as extracts of 32-bit elements. Supports
    // shifts by multiples of 32 and truncations; reports anything else.
    static void expandWideBitcasts(Function& f, Diagnostics& diag)
    {
        std::vector<BitCastInst*> casts;
        for (BasicBlock& bb : f)
            for (Instruction& inst : bb)
                if (auto* bc = dyn_cast<BitCastInst>(&inst);
                    bc && bc->getDestTy()->isIntegerTy(128) && bc->getSrcTy()->isVectorTy())
                    casts.push_back(bc);
        for (BitCastInst* bc : casts)
        {
            IRBuilder<> b(bc->getNextNode());
            Value* words = b.CreateBitCast(bc->getOperand(0), FixedVectorType::get(b.getInt32Ty(), 4));
            // The bits [offset, offset + width) of the i128, width <= 64
            auto bits = [&](IRBuilder<>& at, unsigned offset, IntegerType* t) -> Value*
            {
                unsigned word = offset / 32;
                Value* lo = at.CreateExtractElement(words, uint64_t(word));
                if (t->getBitWidth() <= 32)
                    return t->getBitWidth() == 32 ? lo : at.CreateTrunc(lo, t);
                Value* r = at.CreateZExt(lo, t);
                if (word + 1 < 4)
                {
                    Value* hi = at.CreateZExt(at.CreateExtractElement(words, uint64_t(word + 1)), t);
                    r = at.CreateOr(r, at.CreateShl(hi, 32));
                }
                return r;
            };
            std::function<bool(Instruction*, unsigned)> expand = [&](Instruction* v, unsigned offset) -> bool
            {
                for (User* u : make_early_inc_range(v->users()))
                {
                    auto* inst = cast<Instruction>(u);
                    IRBuilder<> at(inst);
                    if (auto* tr = dyn_cast<TruncInst>(inst); tr && tr->getDestTy()->getIntegerBitWidth() <= 64)
                    {
                        tr->replaceAllUsesWith(bits(at, offset, cast<IntegerType>(tr->getDestTy())));
                        tr->eraseFromParent();
                    }
                    else if (auto* sh = dyn_cast<BinaryOperator>(inst); sh && sh->getOpcode() == Instruction::LShr
                             && isa<ConstantInt>(sh->getOperand(1)) && sh->getOperand(0) == v
                             && cast<ConstantInt>(sh->getOperand(1))->getZExtValue() % 32 == 0)
                    {
                        if (!expand(sh, offset + unsigned(cast<ConstantInt>(sh->getOperand(1))->getZExtValue())))
                            return false;
                        if (sh->use_empty())
                            sh->eraseFromParent();
                    }
                    else
                        return false;
                }
                return true;
            };
            if (!expand(bc, 0))
            {
                std::string text;
                raw_string_ostream os(text);
                bc->print(os);
                diag.error("unsupported use of a 128-bit integer (" + f.getName().str() + "):" + os.str());
                continue;
            }
            bc->eraseFromParent();
            if (auto* w = dyn_cast<Instruction>(words); w && w->use_empty())
                w->eraseFromParent();
        }
    }

    // Intrinsics that only carry information for the optimizer
    static bool isDroppable(const IntrinsicInst& call)
    {
        switch (call.getIntrinsicID())
        {
        case Intrinsic::lifetime_start:
        case Intrinsic::lifetime_end:
        case Intrinsic::assume:
        case Intrinsic::experimental_noalias_scope_decl:
        case Intrinsic::invariant_start:
        case Intrinsic::invariant_end:
        case Intrinsic::dbg_declare:
        case Intrinsic::dbg_value:
        case Intrinsic::dbg_label:
            return true;
        default:
            return false;
        }
    }

    std::vector<Entry> optixPrograms(const Module& module)
    {
        static const char* prefixes[] = { "__raygen__", "__closesthit__", "__anyhit__",
                                          "__intersection__", "__miss__" };
        std::vector<Entry> entries;
        for (const Function& f : module)
        {
            if (f.isDeclaration())
                continue;
            for (const char* p : prefixes)
                if (f.getName().find(p) == 0)
                    entries.push_back({ f.getName().str(), {} });
            // OWL's bounds programs: (const void* geomData, box3f& bounds, int primID)
            if (f.getName().find("__boundsFunc__") == 0)
                entries.push_back({ f.getName().str(), { SpaceDevice, SpaceThread } });
        }
        return entries;
    }

    // The conversions of a printf format, in order ('s', 'd', 'f', ...);
    // false if it is not a constant string
    static bool formatConversions(const Value* format, std::string& conversions, std::string& text)
    {
        auto* g = dyn_cast<GlobalVariable>(format->stripPointerCasts());
        if (!g || !g->hasInitializer())
            return false;
        auto* data = dyn_cast<ConstantDataSequential>(g->getInitializer());
        if (!data || !data->isString())
            return false;
        text = data->getAsCString().str();
        for (size_t i = 0; i < text.size(); ++i)
        {
            if (text[i] != '%')
                continue;
            ++i;
            if (i < text.size() && text[i] == '%')
                continue;
            while (i < text.size() && std::string("-+ #0123456789.*hlLqjzt").find(text[i]) != std::string::npos)
            {
                if (text[i] == '*')
                    conversions += 'd'; // width or precision argument
                ++i;
            }
            if (i < text.size())
                conversions += text[i];
        }
        return true;
    }

    // Device printf (and puts and putchar, that compilers make of it): a
    // runtime call per argument, after one that reserves room in the
    // launch's log; the host prints the log after the launch. Floats are
    // passed as floats (the GPU has no doubles).
    static void lowerPrintf(Module& module, const std::set<std::string>& entryNames, Diagnostics& diag)
    {
        LLVMContext& ctx = module.getContext();
        PointerType* ptr = PointerType::get(ctx, 0);
        Type* i32 = Type::getInt32Ty(ctx);
        Type* i64 = Type::getInt64Ty(ctx);
        Type* f32 = Type::getFloatTy(ctx);
        Type* voidTy = Type::getVoidTy(ctx);
        FunctionCallee begin = module.getOrInsertFunction("fakeOwlPrintfBegin", FunctionType::get(voidTy, { ptr, i32, i32 }, false));
        FunctionCallee intArg = module.getOrInsertFunction("fakeOwlPrintfInt", FunctionType::get(voidTy, { i64 }, false));
        FunctionCallee floatArg = module.getOrInsertFunction("fakeOwlPrintfFloat", FunctionType::get(voidTy, { f32 }, false));
        FunctionCallee stringArg = module.getOrInsertFunction("fakeOwlPrintfString", FunctionType::get(voidTy, { ptr }, false));

        auto constantString = [&](const char* s)
        {
            Constant* init = ConstantDataArray::getString(ctx, s);
            return new GlobalVariable(module, init->getType(), true, GlobalValue::PrivateLinkage, init, ".fakeOwlFormat");
        };

        for (const std::string& name : entryNames)
            for (BasicBlock& bb : *module.getFunction(name))
                for (Instruction& inst : make_early_inc_range(bb))
                {
                    auto* call = dyn_cast<CallInst>(&inst);
                    Function* callee = call ? call->getCalledFunction() : nullptr;
                    if (!callee || !callee->isDeclaration())
                        continue;
                    StringRef fn = callee->getName();
                    if (fn != "printf" && fn != "puts" && fn != "putchar")
                        continue;

                    IRBuilder<> b(call);
                    Value* format;
                    std::vector<Value*> args;
                    if (fn == "printf")
                    {
                        format = call->getArgOperand(0);
                        for (unsigned i = 1; i < call->arg_size(); ++i)
                            args.push_back(call->getArgOperand(i));
                    }
                    else
                    {
                        format = constantString(fn == "puts" ? "%s\n" : "%c");
                        args.push_back(call->getArgOperand(0));
                    }
                    std::string conversions, text;
                    if (!formatConversions(format, conversions, text))
                    {
                        diag.error("printf with a format that is not a constant string in " + name);
                        continue;
                    }
                    unsigned numStrings = 0;
                    for (size_t i = 0; i < args.size(); ++i)
                        numStrings += i < conversions.size() && conversions[i] == 's';
                    b.CreateCall(begin, { format, b.getInt32(unsigned(args.size())), b.getInt32(numStrings) });
                    for (size_t i = 0; i < args.size(); ++i)
                    {
                        Value* a = args[i];
                        char conv = i < conversions.size() ? conversions[i] : 0;
                        Type* t = a->getType();
                        if (t->isPointerTy() && conv == 's')
                            b.CreateCall(stringArg, { a }); // the writer picks the address space
                        else if (t->isPointerTy())
                        {
                            // %p: the host pointer, before translation
                            if (auto* tc = dyn_cast<CallInst>(a); tc && tc->getCalledFunction()
                                && tc->getCalledFunction()->getName() == "fakeOwlTranslatePointer")
                                a = tc->getArgOperand(0);
                            b.CreateCall(intArg, { b.CreatePtrToInt(a, i64) });
                        }
                        else if (t->isIntegerTy())
                            b.CreateCall(intArg, { b.CreateSExtOrTrunc(a, i64) });
                        else if (t->isFloatingPointTy())
                        {
                            Value* f = a;
                            if (auto* ext = dyn_cast<FPExtInst>(a); ext && ext->getSrcTy()->isFloatTy())
                                f = ext->getOperand(0);
                            else if (!t->isFloatTy())
                                f = b.CreateFPTrunc(a, f32);
                            b.CreateCall(floatArg, { f });
                        }
                        else
                            diag.error("printf argument of an unsupported type in " + name);
                    }
                    if (!call->use_empty())
                        call->replaceAllUsesWith(ConstantInt::get(call->getType(), 0));
                    call->eraseFromParent();
                    // promotions to double that only printf used
                    for (Value* a : args)
                        if (auto* ext = dyn_cast<FPExtInst>(a); ext && ext->use_empty())
                            ext->eraseFromParent();
                }
    }

    // Pointers to stack variables that are stored in memory: OptiX device
    // code may do that (e.g. per-ray data that points to more per-ray
    // data, read by other programs), Metal can't (it has no generic
    // pointers, and pointers loaded from memory are device pointers, see
    // AddressSpaces.cpp). Such variables, and those that are mixed with
    // device pointers (phis, selects), are moved into a frame in device
    // memory that the runtime gives each program call (fakeOwlFrame(size),
    // on a per-thread stack); returns the frame's size (0: none)
    //
    // escaping: per kept function, the parameters whose pointers must be
    // device pointers (it stores them); f's are added. Kept functions free
    // their frames when they return (fakeOwlFramePop(size)).
    static uint64_t moveEscapingAllocas(Function& f, std::map<Function*, std::set<unsigned>>& escaping,
                                        Diagnostics& diag)
    {
        // Pointers that are the same pointer, or derived from each other
        std::map<Value*, Value*> parent;
        std::function<Value*(Value*)> find = [&](Value* v) -> Value*
        {
            auto it = parent.find(v);
            if (it == parent.end() || it->second == v)
                return v;
            return it->second = find(it->second);
        };
        auto unite = [&](Value* a, Value* b)
        {
            if (isa<Constant>(b)) // null, undef: any space
                return;
            parent.emplace(a, a);
            parent.emplace(b, b);
            a = find(a);
            b = find(b);
            if (a != b)
                parent[a] = b;
        };
        for (BasicBlock& bb : f)
            for (Instruction& inst : bb)
            {
                if (!inst.getType()->isPointerTy())
                    continue;
                if (auto* gep = dyn_cast<GetElementPtrInst>(&inst))
                    unite(&inst, gep->getPointerOperand());
                else if (isa<BitCastInst>(inst) || isa<FreezeInst>(inst) || isa<AddrSpaceCastInst>(inst))
                    unite(&inst, inst.getOperand(0));
                else if (auto* sel = dyn_cast<SelectInst>(&inst))
                {
                    unite(&inst, sel->getTrueValue());
                    unite(&inst, sel->getFalseValue());
                }
                else if (auto* phi = dyn_cast<PHINode>(&inst))
                    for (Value* in : phi->incoming_values())
                        unite(&inst, in);
            }

        // Classes whose pointers must be device pointers
        std::set<Value*> device;
        for (BasicBlock& bb : f)
            for (Instruction& inst : bb)
            {
                if (auto* store = dyn_cast<StoreInst>(&inst))
                {
                    Value* v = store->getValueOperand();
                    if (v->getType()->isPointerTy() && !isa<Constant>(v))
                        device.insert(find(v));
                    continue;
                }
                auto* call = dyn_cast<CallBase>(&inst);
                Function* callee = call ? call->getCalledFunction() : nullptr;
                if (callee && !callee->isDeclaration())
                {
                    // kept functions: arguments they store
                    for (unsigned i : escaping[callee])
                        if (i < call->arg_size() && !isa<Constant>(call->getArgOperand(i)))
                            device.insert(find(call->getArgOperand(i)));
                }
                else if (inst.getType()->isPointerTy() && (isa<LoadInst>(inst) || call))
                    device.insert(find(&inst));
            }
        for (Argument& a : f.args())
            if (a.getType()->isPointerTy() && device.count(find(&a)))
                escaping[&f].insert(a.getArgNo());

        std::vector<AllocaInst*> moved;
        for (BasicBlock& bb : f)
            for (Instruction& inst : bb)
                if (auto* a = dyn_cast<AllocaInst>(&inst); a && device.count(find(a)))
                    moved.push_back(a);
        if (moved.empty())
            return 0;

        const DataLayout& dl = f.getParent()->getDataLayout();
        LLVMContext& ctx = f.getContext();
        PointerType* ptr = PointerType::get(ctx, 0);
        FunctionCallee frameFn = f.getParent()->getOrInsertFunction(
                "fakeOwlFrame", FunctionType::get(ptr, { Type::getInt32Ty(ctx) }, false));
        CallInst* frame = CallInst::Create(frameFn, { ConstantInt::get(Type::getInt32Ty(ctx), 0) }, "frame",
                                           &*f.getEntryBlock().getFirstInsertionPt());
        uint64_t size = 0;
        for (AllocaInst* a : moved)
        {
            std::optional<TypeSize> bytes = a->getAllocationSize(dl);
            if (!bytes || bytes->isScalable())
            {
                diag.error("a stack variable of dynamic size is stored in memory (" + f.getName().str() + ")");
                continue;
            }
            uint64_t alignment = std::min<uint64_t>(a->getAlign().value(), 16);
            size = (size + alignment - 1) / alignment * alignment;
            auto* gep = GetElementPtrInst::Create(Type::getInt8Ty(ctx), frame,
                                                  { ConstantInt::get(Type::getInt64Ty(ctx), size) },
                                                  a->getName() + ".frame", a->getIterator());
            a->replaceAllUsesWith(gep);
            a->eraseFromParent();
            size += bytes->getFixedValue();
        }
        size = (size + 15) / 16 * 16;
        frame->setArgOperand(0, ConstantInt::get(Type::getInt32Ty(ctx), size));
        if (f.hasFnAttribute(KeptAttribute))
        {
            FunctionCallee pop = f.getParent()->getOrInsertFunction(
                    "fakeOwlFramePop", FunctionType::get(Type::getVoidTy(ctx), { Type::getInt32Ty(ctx) }, false));
            for (BasicBlock& bb : f)
                if (auto* ret = dyn_cast<ReturnInst>(bb.getTerminator()))
                    CallInst::Create(pop, { ConstantInt::get(Type::getInt32Ty(ctx), size) }, "", ret->getIterator());
        }
        return size;
    }

    // The functions of names, each after the functions it calls
    static std::vector<Function*> calleesFirst(Module& module, const std::set<std::string>& names)
    {
        std::vector<Function*> order;
        std::set<Function*> visited;
        std::function<void(Function*)> post = [&](Function* f)
        {
            if (!visited.insert(f).second)
                return;
            for (BasicBlock& bb : *f)
                for (Instruction& inst : bb)
                    if (auto* call = dyn_cast<CallBase>(&inst))
                        if (Function* callee = call->getCalledFunction(); callee && !callee->isDeclaration())
                            post(callee);
            order.push_back(f);
        };
        for (const std::string& name : names)
            post(module.getFunction(name));
        return order;
    }

    // Metal GPUs have no doubles: double arithmetic (mostly from double
    // literals: x * 0.5) is done in float. Doubles in memory are not
    // supported.
    static void demoteDoubles(Function& f, Diagnostics& diag)
    {
        Module& module = *f.getParent();
        LLVMContext& ctx = module.getContext();
        Type* f32 = Type::getFloatTy(ctx);
        std::map<Value*, Value*> demoted;
        std::vector<std::pair<PHINode*, PHINode*>> phis;

        // Scalars and vectors
        auto isDouble = [](Type* t) { return t->getScalarType()->isDoubleTy(); };
        auto floatType = [&](Type* t) -> Type*
        {
            if (auto* vt = dyn_cast<FixedVectorType>(t))
                return FixedVectorType::get(f32, vt->getNumElements());
            return f32;
        };
        auto isFloat = [](Type* t) { return t->getScalarType()->isFloatTy(); };
        auto value = [&](Value* v) -> Value*
        {
            if (!isDouble(v->getType()))
                return v;
            auto demote = [&](ConstantFP* c) -> Constant*
            {
                APFloat a = c->getValueAPF();
                bool lost;
                a.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
                return ConstantFP::get(floatType(c->getType()), a); // splats stay splats
            };
            if (auto* c = dyn_cast<ConstantFP>(v))
                return demote(c);
            if (isa<PoisonValue>(v))
                return PoisonValue::get(floatType(v->getType()));
            if (isa<UndefValue>(v))
                return UndefValue::get(floatType(v->getType()));
            if (auto* c = dyn_cast<Constant>(v); c && v->getType()->isVectorTy())
            {
                std::vector<Constant*> elements;
                for (unsigned i = 0; i < cast<FixedVectorType>(v->getType())->getNumElements(); ++i)
                {
                    Constant* e = c->getAggregateElement(i);
                    if (auto* fp = dyn_cast_or_null<ConstantFP>(e))
                        elements.push_back(demote(fp));
                    else if (e && isa<UndefValue>(e))
                        elements.push_back(isa<PoisonValue>(e) ? PoisonValue::get(f32) : UndefValue::get(f32));
                    else
                        return nullptr;
                }
                return ConstantVector::get(elements);
            }
            auto it = demoted.find(v);
            return it != demoted.end() ? it->second : nullptr;
        };

        std::vector<Instruction*> dead;
        ReversePostOrderTraversal<Function*> rpo(&f);
        for (BasicBlock* bb : rpo)
            for (Instruction& inst : *bb)
            {
                bool involved = isDouble(inst.getType());
                for (Value* op : inst.operands())
                    involved |= isDouble(op->getType());
                if (!involved)
                    continue;

                IRBuilder<> b(&inst);
                Value* result = nullptr;
                auto op = [&](unsigned i) { return value(inst.getOperand(i)); };
                if (auto* phi = dyn_cast<PHINode>(&inst))
                {
                    PHINode* p = b.CreatePHI(floatType(phi->getType()), phi->getNumIncomingValues());
                    phis.push_back({ phi, p });
                    result = p;
                }
                else if (isa<FPExtInst>(inst) && isFloat(inst.getOperand(0)->getType()))
                    result = inst.getOperand(0);
                else if (isa<FPTruncInst>(inst) && isFloat(inst.getType()))
                {
                    if (Value* v = op(0))
                        inst.replaceAllUsesWith(v);
                }
                else if (auto* bin = dyn_cast<BinaryOperator>(&inst); bin && op(0) && op(1))
                {
                    result = b.CreateBinOp(bin->getOpcode(), op(0), op(1));
                    if (auto* r = dyn_cast<Instruction>(result))
                        r->copyIRFlags(bin);
                }
                else if (auto* un = dyn_cast<UnaryOperator>(&inst); un && op(0))
                {
                    result = b.CreateUnOp(un->getOpcode(), op(0));
                    if (auto* r = dyn_cast<Instruction>(result))
                        r->copyIRFlags(un);
                }
                else if (auto* cmp = dyn_cast<FCmpInst>(&inst); cmp && op(0) && op(1))
                    inst.replaceAllUsesWith(b.CreateFCmp(cmp->getPredicate(), op(0), op(1)));
                else if ((isa<SIToFPInst>(inst) || isa<UIToFPInst>(inst)) && isDouble(inst.getType()))
                    result = isa<SIToFPInst>(inst) ? b.CreateSIToFP(inst.getOperand(0), floatType(inst.getType()))
                                                   : b.CreateUIToFP(inst.getOperand(0), floatType(inst.getType()));
                else if ((isa<FPToSIInst>(inst) || isa<FPToUIInst>(inst)) && op(0))
                    inst.replaceAllUsesWith(isa<FPToSIInst>(inst) ? b.CreateFPToSI(op(0), inst.getType())
                                                                  : b.CreateFPToUI(op(0), inst.getType()));
                else if (auto* sel = dyn_cast<SelectInst>(&inst); sel && op(1) && op(2))
                    result = b.CreateSelect(sel->getCondition(), op(1), op(2));
                else if (isa<ExtractElementInst>(inst) && op(0))
                    result = b.CreateExtractElement(op(0), inst.getOperand(1));
                else if (isa<InsertElementInst>(inst) && op(0) && op(1))
                    result = b.CreateInsertElement(op(0), op(1), inst.getOperand(2));
                else if (auto* sv = dyn_cast<ShuffleVectorInst>(&inst); sv && op(0) && op(1))
                    result = b.CreateShuffleVector(op(0), op(1), sv->getShuffleMask());
                else if (auto* call = dyn_cast<CallInst>(&inst))
                {
                    Function* callee = call->getCalledFunction();
                    std::vector<Value*> args;
                    bool ok = callee != nullptr;
                    for (Value* a : call->args())
                    {
                        args.push_back(value(a));
                        ok &= args.back() != nullptr;
                    }
                    Function* replacement = nullptr;
                    if (ok && callee->isIntrinsic())
                    {
                        // overloaded on the floating point type only
                        std::vector<Type*> types;
                        if (isDouble(call->getType()))
                            types.push_back(floatType(call->getType()));
                        else
                            for (Value* a : args)
                                if (isFloat(a->getType()))
                                {
                                    types.push_back(a->getType());
                                    break;
                                }
#if LLVM_VERSION_MAJOR >= 20
                        replacement = Intrinsic::getOrInsertDeclaration(&module, callee->getIntrinsicID(), types);
#else
                        replacement = Intrinsic::getDeclaration(&module, callee->getIntrinsicID(), types);
#endif
                    }
                    else if (ok && callee->isDeclaration())
                    {
                        // C math functions: sqrt -> sqrtf
                        std::vector<Type*> params;
                        for (Value* a : args)
                            params.push_back(a->getType());
                        Type* ret = isDouble(call->getType()) ? floatType(call->getType()) : call->getType();
                        replacement = cast<Function>(module.getOrInsertFunction(callee->getName().str() + "f",
                                                                                FunctionType::get(ret, params, false))
                                                             .getCallee());
                    }
                    if (replacement)
                    {
                        CallInst* c = b.CreateCall(replacement, args);
                        c->copyFastMathFlags(call);
                        if (isDouble(call->getType()))
                            result = c;
                        else
                            inst.replaceAllUsesWith(c);
                    }
                    else
                        ok = false;
                    if (!ok)
                    {
                        diag.error("double arithmetic that can't be done in float in " + f.getName().str()
                                   + " (Metal GPUs have no doubles)");
                        return;
                    }
                }
                else
                {
                    std::string text;
                    raw_string_ostream os(text);
                    inst.print(os);
                    diag.error("doubles (in memory, or bits) are not supported on Metal GPUs, in "
                               + f.getName().str() + ":" + os.str());
                    return;
                }
                if (result)
                    demoted[&inst] = result;
                dead.push_back(&inst);
            }

        for (auto [phi, p] : phis)
            for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
            {
                Value* v = value(phi->getIncomingValue(i));
                if (!v)
                {
                    diag.error("internal: double phi input without a float version in " + f.getName().str());
                    return;
                }
                p->addIncoming(v, phi->getIncomingBlock(i));
            }

        for (Instruction* inst : dead)
            if (!inst->getType()->isVoidTy())
                inst->replaceAllUsesWith(PoisonValue::get(inst->getType()));
        for (auto it = dead.rbegin(); it != dead.rend(); ++it)
            (*it)->eraseFromParent();
    }

    // Functions that are not inlined: those that inlining everything
    // would copy into the entries so often that their copies make up much
    // of the code. Sizes count instructions, with what the function calls
    // inlined. Not: functions whose address is taken, recursive ones and
    // variadic ones.
    static std::set<Function*> keptFunctions(Module& module, const std::set<std::string>& entryNames)
    {
        std::map<Function*, std::map<Function*, unsigned>> calls;
        std::map<Function*, uint64_t> own;
        for (Function& f : module)
        {
            if (f.isDeclaration())
                continue;
            for (BasicBlock& bb : f)
                for (Instruction& inst : bb)
                {
                    ++own[&f];
                    if (auto* call = dyn_cast<CallBase>(&inst))
                        if (Function* callee = call->getCalledFunction(); callee && !callee->isDeclaration())
                            ++calls[&f][callee];
                }
        }

        // Expanded sizes; functions on a cycle are never kept
        std::map<Function*, uint64_t> size;
        std::set<Function*> onStack, recursive;
        std::function<uint64_t(Function*)> expanded = [&](Function* f) -> uint64_t
        {
            if (auto it = size.find(f); it != size.end())
                return it->second;
            if (onStack.count(f))
            {
                recursive.insert(f);
                return own[f];
            }
            onStack.insert(f);
            uint64_t s = own[f];
            for (auto [callee, n] : calls[f])
                s = std::min<uint64_t>(s + n * expanded(callee), uint64_t(1) << 40);
            onStack.erase(f);
            return size[f] = s;
        };

        // Copies of each function when everything is inlined into the
        // entries (in topological order: callers first)
        std::vector<Function*> order;
        std::set<Function*> visited;
        std::function<void(Function*)> post = [&](Function* f)
        {
            if (!visited.insert(f).second)
                return;
            for (auto [callee, n] : calls[f])
                post(callee);
            order.push_back(f);
        };
        std::map<Function*, uint64_t> copies;
        for (const std::string& name : entryNames)
        {
            Function* e = module.getFunction(name);
            expanded(e);
            post(e);
            copies[e] = 1;
        }
        std::set<Function*> kept;
        for (auto it = order.rbegin(); it != order.rend(); ++it)
        {
            Function* f = *it;
            uint64_t n = copies[f];
            // A kept function is one copy (its callees are inlined into
            // that one)
            bool keep = !entryNames.count(f->getName().str()) && !recursive.count(f) && !f->hasAddressTaken()
                        && !f->isVarArg() && n >= 2 && size[f] >= MinKeptSize && (n - 1) * size[f] >= MinKeptSavings;
            if (keep)
            {
                kept.insert(f);
                n = 1;
            }
            for (auto [callee, k] : calls[f])
                copies[callee] = std::min<uint64_t>(copies[callee] + n * k, uint64_t(1) << 40);
        }
        return kept;
    }

    void prepare(Module& module, const Options& options, Diagnostics& diag)
    {
        std::set<std::string> entryNames;
        for (const Entry& e : options.entries)
        {
            Function* f = module.getFunction(e.name);
            if (!f || f->isDeclaration())
            {
                diag.error("entry '" + e.name + "' is not defined in the module");
                continue;
            }
            entryNames.insert(e.name);
            f->removeFnAttr(Attribute::NoInline);
            f->removeFnAttr(Attribute::OptimizeNone);
            f->setLinkage(GlobalValue::ExternalLinkage);
        }
        if (!diag.ok())
            return;

        // Everything else is inlined into the entries (Metal has no
        // function pointers, and address spaces are then known per use),
        // except large functions that would be inlined many times: they
        // stay functions (see keptFunctions()), as inlining them makes
        // code that Metal's GPU compiler takes very long for
        std::set<Function*> kept = keptFunctions(module, entryNames);
        for (Function& f : module)
        {
            if (f.isDeclaration() || entryNames.count(f.getName().str()))
                continue;
            f.removeFnAttr(Attribute::NoInline);
            f.removeFnAttr(Attribute::OptimizeNone);
            f.removeFnAttr(Attribute::AlwaysInline);
            if (kept.count(&f))
            {
                f.addFnAttr(Attribute::NoInline);
                f.addFnAttr(KeptAttribute);
            }
            else
                f.addFnAttr(Attribute::AlwaysInline);
            f.setLinkage(GlobalValue::InternalLinkage);
        }

        StripDebugInfo(module);

        // Device code is compiled with exceptions (so headers that throw
        // in host-only code still compile); nothing on the GPU unwinds
        {
            FunctionAnalysisManager fam;
            PassBuilder pb;
            pb.registerFunctionAnalyses(fam);
            for (Function& f : module)
                if (!f.isDeclaration())
                {
                    LowerInvokePass().run(f, fam);
                    f.addFnAttr(Attribute::NoUnwind);
                }
        }

        LoopAnalysisManager lam;
        FunctionAnalysisManager fam;
        CGSCCAnalysisManager cgam;
        ModuleAnalysisManager mam;
        PassBuilder pb;
        pb.registerModuleAnalyses(mam);
        pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam);
        pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cgam, mam);
        ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(OptimizationLevel::O2);
        mpm.run(module, mam);

        for (Function& f : module)
        {
            if (f.isDeclaration())
                continue;
            if (!entryNames.count(f.getName().str()) && !f.hasFnAttribute(KeptAttribute))
            {
                diag.error("function '" + f.getName().str() + "' could not be inlined "
                           "(recursive, or its address is taken)");
                continue;
            }
            for (BasicBlock& bb : f)
                for (Instruction& inst : make_early_inc_range(bb))
                    if (auto* call = dyn_cast<IntrinsicInst>(&inst))
                    {
                        if (isDroppable(*call))
                            call->eraseFromParent();
                        else
                            expandIntrinsic(*call);
                    }
            expandConstantExprs(f);
            expandMaskBitcasts(f);
            expandWideBitcasts(f, diag);
            if (f.hasPersonalityFn())
                f.setPersonalityFn(nullptr);
        }

        // The functions that are left: entries and kept ones
        std::set<std::string> functionNames;
        for (Function& f : module)
            if (!f.isDeclaration())
                functionNames.insert(f.getName().str());

        // OptiX launch params (a global the host writes before each
        // launch): Metal has no mutable globals, so they come from the
        // runtime (fakeOwlLaunchParams(), which gets the state as well)
        if (GlobalVariable* lp = module.getGlobalVariable("optixLaunchParams"); lp && options.passState)
        {
            PointerType* ptr = PointerType::get(module.getContext(), 0);
            FunctionCallee get = module.getOrInsertFunction("fakeOwlLaunchParams", FunctionType::get(ptr, false));
            std::map<Function*, Value*> perFunction;
            lp->removeDeadConstantUsers();
            for (Use& use : make_early_inc_range(lp->uses()))
            {
                auto* inst = dyn_cast<Instruction>(use.getUser());
                if (!inst)
                    continue;
                Function* f = inst->getFunction();
                Value*& value = perFunction[f];
                if (!value)
                    value = CallInst::Create(get, "launchParams", &*f->getEntryBlock().getFirstInsertionPt());
                use.set(value);
            }
            if (lp->use_empty())
                lp->eraseFromParent();
        }

        // Stack variables that are stored in memory: into device memory;
        // callees first (pointers that a kept function stores make its
        // callers' stack variables move)
        if (options.passState)
        {
            // fake-owl-frame: the stack a call needs, with what it calls
            std::map<Function*, std::set<unsigned>> escaping;
            std::map<Function*, uint64_t> stack;
            for (Function* f : calleesFirst(module, functionNames))
            {
                uint64_t calls = 0;
                for (BasicBlock& bb : *f)
                    for (Instruction& inst : bb)
                        if (auto* call = dyn_cast<CallBase>(&inst))
                            if (Function* callee = call->getCalledFunction(); callee && stack.count(callee))
                                calls = std::max(calls, stack[callee]);
                uint64_t size = moveEscapingAllocas(*f, escaping, diag);
                stack[f] = size + calls;
                if (size != 0 && f->getName().starts_with("__boundsFunc__"))
                    diag.error("a stack variable of bounds program " + f->getName().str() + " is stored in memory "
                               "(not supported)");
                if (stack[f] != 0)
                    f->addFnAttr("fake-owl-frame", std::to_string(stack[f]));
            }
        }

        // Pointers stored in memory are host pointers: device memory is
        // also host memory, at another address on the GPU. The runtime
        // translates each pointer loaded from memory (GPU pointers stay as
        // they are, so translating twice does no harm).
        if (options.passState)
        {
            PointerType* ptr = PointerType::get(module.getContext(), 0);
            FunctionCallee translate = module.getOrInsertFunction("fakeOwlTranslatePointer",
                                                                  FunctionType::get(ptr, { ptr }, false));
            for (const std::string& name : functionNames)
                for (BasicBlock& bb : *module.getFunction(name))
                    for (Instruction& inst : make_early_inc_range(bb))
                    {
                        if (!inst.getType()->isPointerTy() || !(isa<LoadInst>(inst) || isa<ExtractValueInst>(inst)))
                            continue;
                        CallInst* t = CallInst::Create(translate, { &inst }, inst.getName() + ".gpu");
                        t->insertAfter(&inst);
                        inst.replaceUsesWithIf(t, [t](Use& u) { return u.getUser() != t; });
                    }
            lowerPrintf(module, functionNames, diag);
        }

        for (const std::string& name : functionNames)
            demoteDoubles(*module.getFunction(name), diag);
    }
} // air
