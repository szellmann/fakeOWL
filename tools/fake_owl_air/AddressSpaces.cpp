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
//     ray's per-ray data, on the stack of ray gen, into payload registers),
//     or device with Options::devicePayload
//   - constant globals: constant
//   - GEPs, phis, selects, freezes: the space of their pointer operands
//
// Functions that are not inlined (KeptAttribute) get a version per
// combination of the spaces of their pointer arguments; the pointers they
// return are in the space their return instructions give (the function's
// entry in the SpaceMap).

#include <map>
#include <set>
#include <vector>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/Transforms/Utils/Cloning.h>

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

            unsigned payloadSpace;

            Inference(Diagnostics& d, const Options& options)
                : diag(d), payloadSpace(options.devicePayload ? SpaceDevice : SpaceThread) {}

            // Versions of kept functions, by function and spaces of their
            // pointer parameters
            std::map<std::pair<Function*, std::vector<unsigned>>, Function*> versions;
            std::set<Function*> analyzed;

            unsigned get(const Value* v) const
            {
                if (auto* g = dyn_cast<GlobalVariable>(v))
                    return g->isConstant() ? SpaceConstant : SpaceUnknown;
                if (isa<ConstantPointerNull>(v) || isa<UndefValue>(v))
                    return SpaceUnknown;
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
                if (auto* ret = dyn_cast<ReturnInst>(&inst))
                {
                    if (Value* v = ret->getReturnValue(); v && v->getType()->isPointerTy() && !isa<Constant>(v))
                        set(inst.getFunction(), get(v), &inst);
                    return;
                }
                if (!inst.getType()->isPointerTy())
                    return;
                if (isa<AllocaInst>(inst))
                    set(&inst, SpaceThread, &inst);
                else if (isa<LoadInst>(inst))
                    set(&inst, SpaceDevice, &inst);
                else if (isa<IntToPtrInst>(inst))
                    set(&inst, payloadSpace, &inst);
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
                else if (auto* call = dyn_cast<CallBase>(&inst))
                {
                    // kept functions (versions): what they return
                    Function* callee = call->getCalledFunction();
                    if (callee && !callee->isDeclaration())
                        set(&inst, get(callee), &inst);
                    else
                        set(&inst, SpaceDevice, &inst);
                }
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

    namespace
    {
        // Infers f's spaces, with versions of the kept functions it calls
        void analyze(Inference& inf, Function& f)
        {
            if (!inf.analyzed.insert(&f).second)
                return;
            for (int round = 0; round < 100 && inf.diag.ok(); ++round)
            {
                for (int iteration = 0; iteration < 100; ++iteration)
                {
                    inf.changed = false;
                    for (const BasicBlock& bb : f)
                        for (const Instruction& inst : bb)
                            inf.visit(inst);
                    if (!inf.changed || !inf.diag.ok())
                        break;
                }

                // Calls of kept functions whose arguments' spaces are
                // known (or never will be: null, undef): to the version
                // for them
                bool called = false;
                for (BasicBlock& bb : f)
                    for (Instruction& inst : bb)
                    {
                        auto* call = dyn_cast<CallBase>(&inst);
                        Function* callee = call ? call->getCalledFunction() : nullptr;
                        if (!callee || callee->isDeclaration() || !callee->hasFnAttribute(KeptAttribute)
                            || inf.analyzed.count(callee))
                            continue;
                        std::vector<unsigned> sig;
                        bool known = true;
                        for (unsigned i = 0; i < call->arg_size(); ++i)
                        {
                            Value* a = call->getArgOperand(i);
                            if (!a->getType()->isPointerTy())
                                continue;
                            unsigned space = inf.get(a);
                            if (space == SpaceUnknown)
                            {
                                if (!isa<Constant>(a))
                                    known = false;
                                space = SpaceDevice;
                            }
                            sig.push_back(space);
                        }
                        if (!known && round < 50)
                            continue;
                        Function*& version = inf.versions[{ callee, sig }];
                        if (!version)
                        {
                            ValueToValueMapTy map;
                            version = CloneFunction(callee, map);
                            std::string suffix;
                            for (unsigned space : sig)
                                suffix += spaceName(space)[0];
                            version->setName(callee->getName() + ".as." + suffix);
                            unsigned p = 0;
                            for (Argument& arg : version->args())
                                if (arg.getType()->isPointerTy())
                                    inf.set(&arg, sig[p++], nullptr);
                            analyze(inf, *version);
                        }
                        call->setCalledFunction(version);
                        called = true;
                    }
                if (!called)
                    break;
            }
        }
    }

    SpaceMap inferAddressSpaces(Module& module, const Options& options, Diagnostics& diag)
    {
        Inference inf(diag, options);
        std::vector<Function*> entries;
        for (const Entry& e : options.entries)
        {
            Function* f = module.getFunction(e.name);
            entries.push_back(f);
            unsigned p = 0;
            for (Argument& arg : f->args())
            {
                if (!arg.getType()->isPointerTy())
                    continue;
                inf.set(&arg, p < e.paramSpaces.size() ? e.paramSpaces[p] : SpaceDevice, nullptr);
                ++p;
            }
        }
        for (Function* f : entries)
            analyze(inf, *f);

        // The kept functions themselves are replaced by their versions
        // (they may call each other)
        std::vector<Function*> originals;
        for (Function& f : module)
            if (!f.isDeclaration() && f.hasFnAttribute(KeptAttribute) && !inf.analyzed.count(&f))
                originals.push_back(&f);
        for (Function* f : originals)
            f->dropAllReferences();
        for (Function* f : originals)
        {
            if (f->use_empty())
                f->eraseFromParent();
            else
                diag.error("internal: kept function " + f->getName().str() + " without a version");
        }

        // Pointers only ever null or undef: any space does
        for (Function* f : inf.analyzed)
            for (const BasicBlock& bb : *f)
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
