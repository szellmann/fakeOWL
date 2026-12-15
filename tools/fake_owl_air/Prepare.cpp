// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <set>

#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DebugInfo.h>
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
                        if (isDroppable(*call))
                            call->eraseFromParent();
            expandConstantExprs(f);
        }
    }
} // air
