// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <set>

#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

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

    // Intrinsics without an AIR equivalent, expanded into integer
    // operations on the bits of the float (scalar or vector)
    static bool expandIntrinsic(IntrinsicInst& call)
    {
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
    }
} // air
