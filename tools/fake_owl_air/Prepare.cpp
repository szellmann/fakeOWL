// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <map>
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

        auto isDouble = [](Type* t) { return t->isDoubleTy(); };
        auto value = [&](Value* v) -> Value*
        {
            if (!isDouble(v->getType()))
                return v;
            if (auto* c = dyn_cast<ConstantFP>(v))
            {
                APFloat a = c->getValueAPF();
                bool lost;
                a.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
                return ConstantFP::get(ctx, a);
            }
            if (isa<PoisonValue>(v))
                return PoisonValue::get(f32);
            if (isa<UndefValue>(v))
                return UndefValue::get(f32);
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
                    PHINode* p = b.CreatePHI(f32, phi->getNumIncomingValues());
                    phis.push_back({ phi, p });
                    result = p;
                }
                else if (isa<FPExtInst>(inst) && inst.getOperand(0)->getType()->isFloatTy())
                    result = inst.getOperand(0);
                else if (isa<FPTruncInst>(inst) && inst.getType()->isFloatTy())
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
                    result = isa<SIToFPInst>(inst) ? b.CreateSIToFP(inst.getOperand(0), f32)
                                                   : b.CreateUIToFP(inst.getOperand(0), f32);
                else if ((isa<FPToSIInst>(inst) || isa<FPToUIInst>(inst)) && op(0))
                    inst.replaceAllUsesWith(isa<FPToSIInst>(inst) ? b.CreateFPToSI(op(0), inst.getType())
                                                                  : b.CreateFPToUI(op(0), inst.getType()));
                else if (auto* sel = dyn_cast<SelectInst>(&inst); sel && op(1) && op(2))
                    result = b.CreateSelect(sel->getCondition(), op(1), op(2));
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
                            types.push_back(f32);
                        else
                            for (Value* a : args)
                                if (a->getType()->isFloatTy())
                                {
                                    types.push_back(f32);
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
                        Type* ret = isDouble(call->getType()) ? f32 : call->getType();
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
        // function pointers, and address spaces are then known per use)
        for (Function& f : module)
        {
            if (f.isDeclaration() || entryNames.count(f.getName().str()))
                continue;
            f.removeFnAttr(Attribute::NoInline);
            f.removeFnAttr(Attribute::OptimizeNone);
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
            if (!entryNames.count(f.getName().str()))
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
            if (f.hasPersonalityFn())
                f.setPersonalityFn(nullptr);
        }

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

        // Pointers stored in memory are host pointers: device memory is
        // also host memory, at another address on the GPU. The runtime
        // translates each pointer loaded from memory (GPU pointers stay as
        // they are, so translating twice does no harm).
        if (options.passState)
        {
            PointerType* ptr = PointerType::get(module.getContext(), 0);
            FunctionCallee translate = module.getOrInsertFunction("fakeOwlTranslatePointer",
                                                                  FunctionType::get(ptr, { ptr }, false));
            for (const std::string& name : entryNames)
                for (BasicBlock& bb : *module.getFunction(name))
                    for (Instruction& inst : make_early_inc_range(bb))
                    {
                        if (!inst.getType()->isPointerTy() || !(isa<LoadInst>(inst) || isa<ExtractValueInst>(inst)))
                            continue;
                        CallInst* t = CallInst::Create(translate, { &inst }, inst.getName() + ".gpu");
                        t->insertAfter(&inst);
                        inst.replaceUsesWithIf(t, [t](Use& u) { return u.getUser() != t; });
                    }
            lowerPrintf(module, entryNames, diag);
        }

        for (const std::string& name : entryNames)
            demoteDoubles(*module.getFunction(name), diag);
    }
} // air
