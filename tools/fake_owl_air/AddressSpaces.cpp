// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Metal needs the address space of every pointer, the device code's IR has
// generic pointers. With everything inlined into the entries, a pointer's
// space follows from where it comes from:
//
//   - entry parameters: as given (Options)
//   - allocas: thread
//   - pointers loaded from memory: device (pointers in buffers, launch
//     params and SBT data point into buffers, as in OWL)
//   - integers converted to pointers: thread (OWL packs the pointer to a
//     ray's per-ray data, on the stack of ray gen, into payload registers)
//   - constant globals: constant
//   - GEPs, phis, selects, freezes: the space of their pointer operands

#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>

#include "Air.h"

using namespace llvm;

namespace air
{
    const char* spaceName(unsigned space)
    {
        switch (space)
        {
        case SpaceThread: return "thread";
        case SpaceDevice: return "device";
        case SpaceConstant: return "constant";
        case SpaceThreadgroup: return "threadgroup";
        default: return "unknown";
        }
    }

    namespace
    {
        struct Inference
        {
            SpaceMap spaces;
            Diagnostics& diag;
            bool changed = false;

            explicit Inference(Diagnostics& d) : diag(d) {}

            unsigned get(const Value* v) const
            {
                if (auto* g = dyn_cast<GlobalVariable>(v))
                    return g->isConstant() ? SpaceConstant : SpaceUnknown;
                auto it = spaces.find(v);
                return it == spaces.end() ? SpaceUnknown : it->second;
            }

            void set(const Value* v, unsigned space, const Instruction* where)
            {
                if (space == SpaceUnknown)
                    return;
                auto it = spaces.find(v);
                if (it == spaces.end())
                {
                    spaces[v] = space;
                    changed = true;
                }
                else if (it->second != space)
                {
                    std::string text;
                    raw_string_ostream os(text);
                    if (where)
                        where->print(os);
                    diag.error(std::string("pointer in both ") + spaceName(it->second) + " and "
                               + spaceName(space) + " space at:" + os.str());
                    it->second = space; // report once
                }
            }

            void visit(const Instruction& inst)
            {
                if (auto* store = dyn_cast<StoreInst>(&inst))
                {
                    const Value* v = store->getValueOperand();
                    if (v->getType()->isPointerTy() && !isa<ConstantPointerNull>(v) && !isa<UndefValue>(v))
                    {
                        unsigned space = get(v);
                        if (space != SpaceUnknown && space != SpaceDevice)
                            diag.error(std::string("a ") + spaceName(space) + " pointer is stored in "
                                       "memory, where pointers are device pointers ("
                                       + inst.getFunction()->getName().str() + ")");
                    }
                    return;
                }
                if (!inst.getType()->isPointerTy())
                    return;
                if (isa<AllocaInst>(inst))
                    set(&inst, SpaceThread, &inst);
                else if (isa<LoadInst>(inst))
                    set(&inst, SpaceDevice, &inst);
                else if (isa<IntToPtrInst>(inst))
                    set(&inst, SpaceThread, &inst);
                else if (auto* gep = dyn_cast<GetElementPtrInst>(&inst))
                    set(&inst, get(gep->getPointerOperand()), &inst);
                else if (auto* fr = dyn_cast<FreezeInst>(&inst))
                    set(&inst, get(fr->getOperand(0)), &inst);
                else if (auto* bc = dyn_cast<BitCastInst>(&inst))
                    set(&inst, get(bc->getOperand(0)), &inst);
                else if (auto* sel = dyn_cast<SelectInst>(&inst))
                {
                    set(&inst, get(sel->getTrueValue()), &inst);
                    set(&inst, get(sel->getFalseValue()), &inst);
                }
                else if (auto* phi = dyn_cast<PHINode>(&inst))
                {
                    for (const Value* in : phi->incoming_values())
                        set(&inst, get(in), &inst);
                }
                else if (isa<CallBase>(inst))
                    set(&inst, SpaceDevice, &inst);
                else
                {
                    std::string text;
                    raw_string_ostream os(text);
                    inst.print(os);
                    diag.error("pointer from an unsupported instruction:" + os.str());
                    set(&inst, SpaceDevice, &inst);
                }
            }
        };
    } // namespace

    SpaceMap inferAddressSpaces(Module& module, const Options& options, Diagnostics& diag)
    {
        Inference inf(diag);
        for (const Entry& e : options.entries)
        {
            Function* f = module.getFunction(e.name);
            unsigned p = 0;
            for (Argument& arg : f->args())
            {
                if (!arg.getType()->isPointerTy())
                    continue;
                inf.set(&arg, p < e.paramSpaces.size() ? e.paramSpaces[p] : SpaceDevice, nullptr);
                ++p;
            }
        }

        for (int iteration = 0; iteration < 100; ++iteration)
        {
            inf.changed = false;
            for (const Entry& e : options.entries)
                for (const BasicBlock& bb : *module.getFunction(e.name))
                    for (const Instruction& inst : bb)
                        inf.visit(inst);
            if (!inf.changed || !diag.ok())
                break;
        }

        // Pointers only ever null or undef: any space does
        for (const Entry& e : options.entries)
            for (const BasicBlock& bb : *module.getFunction(e.name))
                for (const Instruction& inst : bb)
                    if (inst.getType()->isPointerTy() && inf.get(&inst) == SpaceUnknown)
                        inf.spaces[&inst] = SpaceDevice;

        for (GlobalVariable& g : module.globals())
            if (!g.isConstant() && (g.removeDeadConstantUsers(), !g.use_empty()))
                diag.error("global variable '" + g.getName().str() + "' is not constant "
                           "(Metal has no mutable program-scope variables)");
        return inf.spaces;
    }
} // air
