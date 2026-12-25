// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <functional>
#include <map>
#include <optional>
#include <set>

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/StringExtras.h>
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
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/LowerInvoke.h>

#include "Air.h"

using namespace llvm;

namespace air
{
    // keptFunctions(): instructions (with what a function calls). Calls are
    // expensive on the GPU, and pointer arguments can force variables into
    // device memory: with 28000 instead of 5000, barney is 14-18% faster (3
    // times for unstructured volumes), and takes up to 5 s longer to
    // compile pipelines when it first runs. Without a limit, that is 10 s
    // for its triangles alone, for another 3%
    static const uint64_t MinKeptSize = 200;
    static const uint64_t MinKeptSavings = 28000;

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

    // powi (clang makes it from multiplications when math is relaxed): as
    // multiplications again, or as pow if the exponent isn't constant
    static bool expandPowi(IntrinsicInst& call)
    {
        if (call.getIntrinsicID() != Intrinsic::powi)
            return false;

        IRBuilder<> b(&call);
        Value* x = call.getArgOperand(0);
        Value* n = call.getArgOperand(1);
        Type* ft = x->getType();
        Value* result = nullptr;
        if (auto* constant = dyn_cast<ConstantInt>(n))
        {
            b.setFastMathFlags(call.getFastMathFlags());
            int64_t exponent = constant->getSExtValue();
            for (uint64_t e = uint64_t(std::abs(exponent)); e != 0; e >>= 1)
            {
                if (e & 1)
                    result = result ? b.CreateFMul(result, x) : x;
                if (e > 1)
                    x = b.CreateFMul(x, x);
            }
            Value* one = ConstantFP::get(ft, 1.);
            if (!result)
                result = one;
            else if (exponent < 0)
                result = b.CreateFDiv(one, result);
        }
        else
        {
            // (not the approximate pow: it needn't support negative x)
            Value* y = b.CreateSIToFP(n, ft->getScalarType());
            if (auto* vt = dyn_cast<VectorType>(ft))
                y = b.CreateVectorSplat(vt->getElementCount(), y);
            result = b.CreateBinaryIntrinsic(Intrinsic::pow, x, y);
        }
        call.replaceAllUsesWith(result);
        call.eraseFromParent();
        return true;
    }

    // Intrinsics without an AIR equivalent, expanded into integer
    // operations on the bits of the float (scalar or vector)
    static bool expandIntrinsic(IntrinsicInst& call)
    {
        if (expandNeonIntrinsic(call) || expandPowi(call))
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

    // Integers of 33 to 63 bits (e.g. i48, three half floats as LLVM
    // combines them), which Metal's GPU compilers can't legalize: as i64
    // whose other bits are zero, loaded and stored in parts
    static void widenIntegers(Function& f, Diagnostics& diag)
    {
        auto odd = [](Type* t) { return t->isIntegerTy() && t->getIntegerBitWidth() > 32 && t->getIntegerBitWidth() < 64; };
        std::vector<Instruction*> work;
        ReversePostOrderTraversal<Function*> order(&f);
        for (BasicBlock* bb : order)
            for (Instruction& inst : *bb)
            {
                bool any = odd(inst.getType());
                for (Value* op : inst.operands())
                    any |= odd(op->getType());
                if (any)
                    work.push_back(&inst);
            }
        if (work.empty())
            return;

        LLVMContext& ctx = f.getContext();
        const DataLayout& dl = f.getParent()->getDataLayout();
        Type* i64 = Type::getInt64Ty(ctx);
        std::map<Value*, Value*> wide;
        std::vector<PHINode*> phis;
        auto get = [&](Value* v) -> Value*
        {
            if (auto* c = dyn_cast<ConstantInt>(v))
                return ConstantInt::get(i64, c->getZExtValue());
            if (isa<UndefValue>(v))
                return ConstantInt::get(i64, 0);
            auto it = wide.find(v);
            return it == wide.end() ? nullptr : it->second;
        };
        // The parts of memory of n bits: [offset, width] in bits
        auto parts = [](unsigned n)
        {
            std::vector<std::pair<unsigned, unsigned>> result;
            for (unsigned at = 0; at < n;)
            {
                unsigned width = n - at >= 32 ? 32 : n - at >= 16 ? 16 : 8;
                result.push_back({ at, width });
                at += width;
            }
            return result;
        };
        for (Instruction* inst : work)
        {
            IRBuilder<> b(inst);
            Type* t = inst->getType();
            unsigned n = odd(t) ? t->getIntegerBitWidth() : 0;
            uint64_t mask = n != 0 ? (uint64_t(1) << n) - 1 : 0;
            Value* result = nullptr; // of an odd type, or replaces inst
            auto unsupported = [&]()
            {
                std::string text;
                raw_string_ostream os(text);
                inst->print(os);
                diag.error("integer of an unsupported size at:" + os.str());
            };
            if (auto* phi = dyn_cast<PHINode>(inst))
            {
                result = b.CreatePHI(i64, phi->getNumIncomingValues());
                phis.push_back(phi);
            }
            else if (auto* load = dyn_cast<LoadInst>(inst); load && n % 8 == 0)
            {
                result = b.getInt64(0);
                for (auto [at, width] : parts(n))
                {
                    Value* part = b.CreateAlignedLoad(b.getIntNTy(width),
                            b.CreateConstInBoundsGEP1_64(b.getInt8Ty(), load->getPointerOperand(), at / 8),
                            commonAlignment(load->getAlign(), at / 8), load->isVolatile());
                    result = b.CreateOr(result, b.CreateShl(b.CreateZExt(part, i64), at));
                }
            }
            else if (auto* store = dyn_cast<StoreInst>(inst);
                     store && store->getValueOperand()->getType()->getIntegerBitWidth() % 8 == 0)
            {
                Value* v = get(store->getValueOperand());
                for (auto [at, width] : parts(store->getValueOperand()->getType()->getIntegerBitWidth()))
                    b.CreateAlignedStore(b.CreateTrunc(b.CreateLShr(v, at), b.getIntNTy(width)),
                            b.CreateConstInBoundsGEP1_64(b.getInt8Ty(), store->getPointerOperand(), at / 8),
                            commonAlignment(store->getAlign(), at / 8), store->isVolatile());
            }
            else if (isa<ZExtInst>(inst))
            {
                Value* v = inst->getOperand(0);
                result = odd(v->getType()) ? get(v) : b.CreateZExt(v, i64);
                if (n == 0 && t != i64)
                    result = b.CreateZExt(result, t);
            }
            else if (isa<SExtInst>(inst))
            {
                Value* v = inst->getOperand(0);
                if (odd(v->getType()))
                {
                    unsigned shift = 64 - v->getType()->getIntegerBitWidth();
                    v = b.CreateAShr(b.CreateShl(get(v), shift), shift);
                }
                else
                    v = b.CreateSExt(v, i64);
                result = n != 0 ? b.CreateAnd(v, mask) : t == i64 ? v : b.CreateSExt(v, t);
            }
            else if (isa<TruncInst>(inst))
            {
                Value* v = inst->getOperand(0);
                v = odd(v->getType()) ? get(v) : b.CreateTrunc(v, i64);
                result = n != 0 ? b.CreateAnd(v, mask) : b.CreateTrunc(v, t);
            }
            else if (isa<FreezeInst>(inst))
                result = b.CreateFreeze(get(inst->getOperand(0)));
            else if (auto* select = dyn_cast<SelectInst>(inst))
                result = b.CreateSelect(select->getCondition(), get(select->getTrueValue()), get(select->getFalseValue()));
            else if (auto* cmp = dyn_cast<ICmpInst>(inst); cmp && !cmp->isSigned())
                result = b.CreateICmp(cmp->getPredicate(), get(cmp->getOperand(0)), get(cmp->getOperand(1)));
            else if (auto* op = dyn_cast<BinaryOperator>(inst);
                     op && op->getOpcode() != Instruction::AShr && op->getOpcode() != Instruction::SDiv
                     && op->getOpcode() != Instruction::SRem)
            {
                result = b.CreateBinOp(op->getOpcode(), get(op->getOperand(0)), get(op->getOperand(1)));
                if (op->getOpcode() == Instruction::Shl || op->getOpcode() == Instruction::Add
                    || op->getOpcode() == Instruction::Sub || op->getOpcode() == Instruction::Mul)
                    result = b.CreateAnd(result, mask);
            }
            else if (isa<BitCastInst>(inst))
            {
                // vectors of smaller elements
                Type* vt = n != 0 ? inst->getOperand(0)->getType() : t;
                auto* vec = dyn_cast<FixedVectorType>(vt);
                if (vec)
                {
                    unsigned width = unsigned(dl.getTypeSizeInBits(vec->getElementType()).getFixedValue());
                    Type* bits = b.getIntNTy(width);
                    result = n != 0 ? (Value*)b.getInt64(0) : PoisonValue::get(vec);
                    for (unsigned i = 0; i < vec->getNumElements(); ++i)
                        if (n != 0)
                            result = b.CreateOr(result, b.CreateShl(b.CreateZExt(b.CreateBitCast(
                                    b.CreateExtractElement(inst->getOperand(0), i), bits), i64), i * width));
                        else
                            result = b.CreateInsertElement(result, b.CreateBitCast(b.CreateTrunc(
                                    b.CreateLShr(get(inst->getOperand(0)), i * width), bits), vec->getElementType()), i);
                }
            }

            if (result == nullptr && !isa<StoreInst>(inst))
            {
                unsupported();
                return;
            }
            if (n != 0)
                wide[inst] = result;
            else if (result != nullptr)
                inst->replaceAllUsesWith(result);
        }
        for (PHINode* phi : phis)
            for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
            {
                Value* v = get(phi->getIncomingValue(i));
                cast<PHINode>(wide[phi])->addIncoming(v ? v : ConstantInt::get(i64, 0), phi->getIncomingBlock(i));
            }
        for (Instruction* inst : work)
            if (!inst->getType()->isVoidTy())
                inst->replaceAllUsesWith(PoisonValue::get(inst->getType()));
        for (Instruction* inst : work)
            inst->eraseFromParent();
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

    // sincosf(x, sin, cos), and what macOS' __sincosf() calls: returns both
    static void expandSincos(Module& module)
    {
        LLVMContext& ctx = module.getContext();
        Type* f32 = Type::getFloatTy(ctx);
        FunctionType* unary = FunctionType::get(f32, { f32 }, false);
        for (const char* name : { "sincosf", "__sincosf", "__sincosf_stret" })
        {
            Function* f = module.getFunction(name);
            if (!f || !f->isDeclaration())
                continue;
            for (User* user : make_early_inc_range(f->users()))
            {
                auto* call = dyn_cast<CallBase>(user);
                if (!call || call->getCalledFunction() != f)
                    continue;
                IRBuilder<> b(call);
                Value* x = call->getArgOperand(0);
                Value* s = b.CreateCall(module.getOrInsertFunction("sinf", unary), { x });
                Value* c = b.CreateCall(module.getOrInsertFunction("cosf", unary), { x });
                if (call->arg_size() == 3)
                {
                    b.CreateStore(s, call->getArgOperand(1));
                    b.CreateStore(c, call->getArgOperand(2));
                }
                else
                {
                    Value* r = PoisonValue::get(call->getType());
                    if (call->getType()->isVectorTy())
                        r = b.CreateInsertElement(b.CreateInsertElement(r, s, uint64_t(0)), c, uint64_t(1));
                    else
                        r = b.CreateInsertValue(b.CreateInsertValue(r, s, 0), c, 1);
                    call->replaceAllUsesWith(r);
                }
                if (auto* invoke = dyn_cast<InvokeInst>(call))
                {
                    b.CreateBr(invoke->getNormalDest());
                    invoke->getUnwindDest()->removePredecessor(invoke->getParent());
                }
                call->eraseFromParent();
            }
        }
    }

    // ldexpf(x, e): multiplications by powers of two (what LLVM makes of
    // conversions of half floats in integer code, among others). Metal's
    // ldexp() is much code, and slow to compile where there are many
    static void expandLdexp(Module& module)
    {
        Function* f = module.getFunction("ldexpf");
        if (!f || !f->isDeclaration())
            return;
        for (User* user : make_early_inc_range(f->users()))
        {
            auto* call = dyn_cast<CallInst>(user);
            if (!call || call->getCalledFunction() != f)
                continue;
            IRBuilder<> b(call);
            Value* x = call->getArgOperand(0);
            Value* e = call->getArgOperand(1);
            auto pow2 = [&](Value* n) // n in [-126, 127]
            {
                return b.CreateBitCast(b.CreateShl(b.CreateAdd(n, b.getInt32(127)), 23), b.getFloatTy());
            };
            if (auto* c = dyn_cast<ConstantInt>(e); c && c->getSExtValue() >= -126 && c->getSExtValue() <= 127)
                x = b.CreateFMul(x, pow2(e));
            else
            {
                // In two steps (three for the few exponents beyond +-252
                // that denormals need are not worth it)
                e = b.CreateBinaryIntrinsic(Intrinsic::smax, e, b.getInt32(-252));
                e = b.CreateBinaryIntrinsic(Intrinsic::smin, e, b.getInt32(254));
                Value* first = b.CreateAShr(e, 1);
                x = b.CreateFMul(b.CreateFMul(x, pow2(first)), pow2(b.CreateSub(e, first)));
            }
            call->replaceAllUsesWith(x);
            call->eraseFromParent();
        }
    }

    // Bounds programs may be C++ functions (that a kernel calls,
    // __boundsFuncKernel__<name>, which CUDA would launch): they get C
    // names here. Mangled: _Z<length><name>PKv...,
    // _ZN<namespaces><length><name>EPKv...
    static void nameBoundsPrograms(Module& module)
    {
        for (Function& f : make_early_inc_range(module))
        {
            StringRef mangled = f.getName();
            size_t at = mangled.find("__boundsFunc__");
            if (f.isDeclaration() || !mangled.starts_with("_Z") || at == StringRef::npos)
                continue;
            size_t digits = at;
            while (digits > 0 && isDigit(mangled[digits - 1]))
                --digits;
            unsigned length = 0;
            if (mangled.slice(digits, at).getAsInteger(10, length))
                continue;
            StringRef params = mangled.substr(at + length);
            if (!params.starts_with("PKv") && !params.starts_with("EPKv"))
                continue;
            std::string name = mangled.substr(at, length).str();
            if (!module.getFunction(name))
                f.setName(name);
        }

        // Or clang inlined them (in an unnamed namespace) and only left the
        // kernel, __boundsFuncKernel__<name>(geom, boxes, numPrims), which
        // computes the box of the primitive of its thread: here, one
        // thread for primitive primID that writes to boxes[primID]
        LLVMContext& ctx = module.getContext();
        Type* i32 = Type::getInt32Ty(ctx);
        PointerType* ptr = PointerType::get(ctx, 0);
        for (Function& kernel : make_early_inc_range(module))
        {
            StringRef name = kernel.getName();
            if (kernel.isDeclaration() || !name.consume_front("__boundsFuncKernel__") || kernel.arg_size() != 3
                || !kernel.getArg(0)->getType()->isPointerTy() || !kernel.getArg(1)->getType()->isPointerTy()
                || !kernel.getArg(2)->getType()->isIntegerTy(32))
                continue;
            std::string boundsName = "__boundsFunc__" + name.str();
            if (module.getFunction(boundsName))
                continue;
            Function* f = Function::Create(FunctionType::get(Type::getVoidTy(ctx), { ptr, ptr, i32 }, false),
                                           GlobalValue::ExternalLinkage, boundsName, module);
            IRBuilder<> b(BasicBlock::Create(ctx, "entry", f));
            Value* primID = f->getArg(2);
            Value* offset = b.CreateMul(b.CreateZExt(primID, b.getInt64Ty()), b.getInt64(-24)); // (box3f)
            Value* boxes = b.CreateGEP(b.getInt8Ty(), f->getArg(1), offset);
            BasicBlock* done = BasicBlock::Create(ctx, "done", f);
            ReturnInst::Create(ctx, done);
            ValueToValueMapTy map;
            map[kernel.getArg(0)] = f->getArg(0);
            map[kernel.getArg(1)] = boxes;
            map[kernel.getArg(2)] = b.CreateAdd(primID, b.getInt32(1));
            SmallVector<ReturnInst*, 4> returns;
            CloneFunctionInto(f, &kernel, map, CloneFunctionChangeType::LocalChangesOnly, returns);
            b.CreateBr(cast<BasicBlock>(map[&kernel.getEntryBlock()]));
            for (ReturnInst* ret : returns)
            {
                BranchInst::Create(done, ret);
                ret->eraseFromParent();
            }
            for (BasicBlock& bb : *f)
                for (Instruction& inst : make_early_inc_range(bb))
                {
                    auto* call = dyn_cast<CallInst>(&inst);
                    Function* callee = call ? call->getCalledFunction() : nullptr;
                    if (!callee)
                        continue;
                    StringRef n = callee->getName();
                    auto* dim = call->arg_size() == 1 ? dyn_cast<ConstantInt>(call->getArgOperand(0)) : nullptr;
                    Value* v = n == "fakeOwlThreadIdx" ? (dim && dim->isZero() ? primID : (Value*)b.getInt32(0))
                            : n == "fakeOwlBlockIdx" ? (Value*)b.getInt32(0)
                            : n == "fakeOwlBlockDim" || n == "fakeOwlGridDim" ? (Value*)b.getInt32(1) : nullptr;
                    if (v)
                    {
                        call->replaceAllUsesWith(v);
                        call->eraseFromParent();
                    }
                }
        }
    }

    std::vector<Entry> optixPrograms(Module& module)
    {
        nameBoundsPrograms(module);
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
        for (const std::string& k : kernels(module))
            entries.push_back({ k, { SpaceDevice } });
        return entries;
    }

    bool isKernel(StringRef name)
    {
        return name.contains(KernelEntryName);
    }

    std::vector<std::string> kernels(const Module& module)
    {
        std::vector<std::string> result;
        for (const Function& f : module)
        {
            if (f.isDeclaration() || !isKernel(f.getName()))
                continue;
            // Kernels launched here, but defined in another file: their
            // entry points are in that one's module, if it launches them
            // (the entry point's name has the kernel's in it)
            bool defined = true;
            for (const BasicBlock& bb : f)
                for (const Instruction& inst : bb)
                    if (auto* call = dyn_cast<CallBase>(&inst))
                        if (const Function* callee = call->getCalledFunction(); callee && callee->isDeclaration()
                                && !callee->isIntrinsic()
                                && f.getName().contains(("L" + callee->getName() + "E").str()))
                            defined = false;
            if (defined)
                result.push_back(f.getName().str());
        }
        return result;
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
                                        bool devicePayload, Diagnostics& diag)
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
                if (devicePayload && isa<PtrToIntInst>(inst) && !isa<Constant>(inst.getOperand(0)))
                    device.insert(find(inst.getOperand(0)));
                if (devicePayload && isa<IntToPtrInst>(inst))
                    device.insert(find(&inst));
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
                                                  a->getName() + ".frame", a);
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
                    CallInst::Create(pop, { ConstantInt::get(Type::getInt32Ty(ctx), size) }, "", ret);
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

        // Drop what the entries don't use: host code (e.g. of .cu files)
        {
            std::set<GlobalValue*> used;
            std::vector<GlobalValue*> work;
            std::set<const Constant*> seen;
            std::function<void(Value*)> use = [&](Value* v)
            {
                if (auto* g = dyn_cast<GlobalValue>(v))
                {
                    if (used.insert(g).second)
                        work.push_back(g);
                }
                else if (auto* c = dyn_cast<Constant>(v); c && seen.insert(c).second)
                    for (Value* op : c->operands())
                        use(op);
            };
            for (const std::string& name : entryNames)
                use(module.getFunction(name));
            while (!work.empty())
            {
                GlobalValue* g = work.back();
                work.pop_back();
                if (auto* f = dyn_cast<Function>(g))
                {
                    for (BasicBlock& bb : *f)
                        for (Instruction& inst : bb)
                            for (Value* op : inst.operands())
                                use(op);
                }
                else if (auto* gv = dyn_cast<GlobalVariable>(g); gv && gv->hasInitializer())
                    use(gv->getInitializer());
                else if (auto* alias = dyn_cast<GlobalAlias>(g))
                    use(alias->getAliasee());
            }
            for (const char* list : { "llvm.used", "llvm.compiler.used", "llvm.global_ctors", "llvm.global_dtors" })
                if (GlobalVariable* gv = module.getGlobalVariable(list, true))
                    gv->eraseFromParent();
            std::vector<GlobalValue*> unused;
            for (GlobalAlias& a : module.aliases())
                if (!used.count(&a))
                    unused.push_back(&a);
            for (GlobalVariable& gv : module.globals())
                if (!used.count(&gv))
                {
                    gv.setInitializer(nullptr);
                    gv.setLinkage(GlobalValue::ExternalLinkage);
                    gv.setComdat(nullptr);
                    unused.push_back(&gv);
                }
            for (Function& f : module)
                if (!used.count(&f))
                {
                    if (!f.isDeclaration())
                        f.deleteBody();
                    f.setComdat(nullptr);
                    unused.push_back(&f);
                }
            for (GlobalValue* g : unused)
            {
                g->removeDeadConstantUsers();
                if (g->use_empty())
                    g->eraseFromParent();
            }
        }

        expandSincos(module);
        expandLdexp(module);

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
            widenIntegers(f, diag);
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
                uint64_t size = moveEscapingAllocas(*f, escaping, options.devicePayload, diag);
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
        // they are, so translating twice does no harm). LLVM may load
        // pointers as integers, so those converted to device pointers are
        // translated, too.
        if (options.passState)
        {
            PointerType* ptr = PointerType::get(module.getContext(), 0);
            FunctionCallee translate = module.getOrInsertFunction("fakeOwlTranslatePointer",
                                                                  FunctionType::get(ptr, { ptr }, false));
            for (const std::string& name : functionNames)
                for (BasicBlock& bb : *module.getFunction(name))
                    for (Instruction& inst : make_early_inc_range(bb))
                    {
                        if (!inst.getType()->isPointerTy() || !(isa<LoadInst>(inst) || isa<ExtractValueInst>(inst)
                                                              || (options.devicePayload && isa<IntToPtrInst>(inst))))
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
