// LLVM atomics and intrinsics to AIR. The expansions of ldexp, frexp, fpclass and funnel
// shifts, and the atomics' calling convention, follow PoCL's Metal driver (MIT, see
// LICENSES/PoCL.txt).
#include "abi.h"
#include "air_private.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Transforms/Utils/LowerAtomic.h"
#include <map>

using namespace llvm;

namespace mcl {

static std::string typeName(Type *t) {
  std::string s;
  if (auto *v = dyn_cast<FixedVectorType>(t)) s = "v" + std::to_string(v->getNumElements());
  Type *e = t->getScalarType();
  return s + (e->isIntegerTy() ? "i" : "f") + std::to_string(e->getPrimitiveSizeInBits().getFixedValue());
}

FunctionCallee airFunction(Module &m, const Twine &name, Type *ret, ArrayRef<Type *> args, bool pure) {
  FunctionCallee f = m.getOrInsertFunction(name.str(), FunctionType::get(ret, args, false));
  auto *fn = cast<Function>(f.getCallee());
  fn->addFnAttr(Attribute::NoUnwind);
  if (pure) fn->setDoesNotAccessMemory(), fn->addFnAttr(Attribute::WillReturn);
  return f;
}

// --- Atomics ---------------------------------------------------------------------------

namespace {
enum { MemDevice = 1, MemThreadgroup = 2, MemTexture = 4 };
enum { ScopeThread = 0, ScopeThreadgroup = 1, ScopeDevice = 2, ScopeSimdgroup = 4 };
constexpr unsigned kSeqCst = 5;

unsigned metalScope(LLVMContext &c, SyncScope::ID id, unsigned as) {
  SmallVector<StringRef, 8> names;
  c.getSyncScopeNames(names);
  StringRef n = id < names.size() ? names[id] : "";
  if (n == "singlethread" || n == "work_item") return ScopeThread;
  if (n == "subgroup" || n == "sub_group") return ScopeSimdgroup;
  if (n == "workgroup" || as == kThreadgroup) return ScopeThreadgroup;
  return ScopeDevice;
}

struct Atomics {
  Module &m;
  std::string &why;
  LLVMContext &c = m.getContext();
  Type *i32 = Type::getInt32Ty(c);

  void fence(IRBuilder<> &b, unsigned flags, unsigned scope) {
    FunctionCallee f = airFunction(m, "air.atomic.fence", b.getVoidTy(), {i32, i32, i32}, false);
    b.CreateCall(f, {b.getInt32(flags), b.getInt32(kSeqCst), b.getInt32(scope)});
  }

  // air.atomic.<global|local>.<op>(pointer, operands..., order..., scope, volatile). The
  // writer needs the element type of the pointers, which are opaque by now.
  Value *call(IRBuilder<> &b, unsigned as, const Twine &op, Type *ret, Type *elem, ArrayRef<Value *> ops, unsigned orders, unsigned scope) {
    SmallVector<Value *, 8> args(ops);
    for (unsigned i = 0; i < orders; i++) args.push_back(b.getInt32(0));
    args.push_back(b.getInt32(scope));
    args.push_back(b.getTrue());
    SmallVector<Type *, 8> types;
    for (Value *a : args) types.push_back(a->getType());
    FunctionCallee f = airFunction(m, Twine("air.atomic.") + (as == kDevice ? "global." : "local.") + op, ret, types, false);
    SmallVector<Metadata *, 4> md;
    for (unsigned i = 0; i < types.size(); i++)
      if (types[i]->isPointerTy()) {
        md.push_back(ConstantAsMetadata::get(b.getInt32(i)));
        md.push_back(ConstantAsMetadata::get(Constant::getNullValue(elem)));
      }
    cast<Function>(f.getCallee())->setMetadata("arg_eltypes", MDNode::get(c, md));
    return b.CreateCall(f, args);
  }

  static const char *rmwName(AtomicRMWInst::BinOp op, Type *t, unsigned as) {
    bool f = t->isFloatTy(), i = t->isIntegerTy(32);
    switch (op) {
    case AtomicRMWInst::Xchg: return f || i ? "xchg" : nullptr;
    case AtomicRMWInst::Add: return i ? "add.s" : nullptr;
    case AtomicRMWInst::Sub: return i ? "sub.s" : nullptr;
    case AtomicRMWInst::And: return i ? "and.s" : nullptr;
    case AtomicRMWInst::Or: return i ? "or.s" : nullptr;
    case AtomicRMWInst::Xor: return i ? "xor.s" : nullptr;
    case AtomicRMWInst::Max: return i ? "max.s" : nullptr;
    case AtomicRMWInst::Min: return i ? "min.s" : nullptr;
    case AtomicRMWInst::UMax: return i ? "max.u" : nullptr;
    case AtomicRMWInst::UMin: return i ? "min.u" : nullptr;
    case AtomicRMWInst::FAdd: return f && as == kDevice ? "add" : nullptr;
    case AtomicRMWInst::FSub: return f && as == kDevice ? "sub" : nullptr;
    default: return nullptr;
    }
  }

  // Operations AIR lacks: a compare-exchange loop.
  void expand(AtomicRMWInst *r) {
    Type *t = r->getType(), *it = i32;
    BasicBlock *before = r->getParent(), *after = before->splitBasicBlock(r->getIterator());
    BasicBlock *loop = BasicBlock::Create(c, "", before->getParent(), after);
    before->getTerminator()->eraseFromParent();
    IRBuilder<> b(before);
    LoadInst *init = b.CreateAlignedLoad(t, r->getPointerOperand(), r->getAlign());
    init->setAtomic(AtomicOrdering::Monotonic, r->getSyncScopeID());
    b.CreateBr(loop);
    b.SetInsertPoint(loop);
    PHINode *old = b.CreatePHI(t, 2);
    old->addIncoming(init, before);
    Value *next = buildAtomicRMWValue(r->getOperation(), b, old, r->getValOperand());
    auto *cx = b.CreateAtomicCmpXchg(r->getPointerOperand(), b.CreateBitCast(old, it), b.CreateBitCast(next, it), r->getAlign(),
                                     r->getOrdering(), AtomicCmpXchgInst::getStrongestFailureOrdering(r->getOrdering()), r->getSyncScopeID());
    Value *seen = b.CreateBitCast(b.CreateExtractValue(cx, 0), t);
    old->addIncoming(seen, loop);
    b.CreateCondBr(b.CreateExtractValue(cx, 1), after, loop);
    r->replaceAllUsesWith(seen);
    r->eraseFromParent();
  }

  // Private memory has one thread.
  void plain(Instruction *i) {
    IRBuilder<> b(i);
    if (auto *l = dyn_cast<LoadInst>(i)) return l->setAtomic(AtomicOrdering::NotAtomic);
    if (auto *s = dyn_cast<StoreInst>(i)) return s->setAtomic(AtomicOrdering::NotAtomic);
    Value *r;
    if (auto *rmw = dyn_cast<AtomicRMWInst>(i)) {
      r = b.CreateLoad(rmw->getType(), rmw->getPointerOperand());
      b.CreateStore(buildAtomicRMWValue(rmw->getOperation(), b, r, rmw->getValOperand()), rmw->getPointerOperand());
    } else {
      auto *cx = cast<AtomicCmpXchgInst>(i);
      Value *old = b.CreateLoad(cx->getNewValOperand()->getType(), cx->getPointerOperand());
      Value *eq = b.CreateICmpEQ(old, cx->getCompareOperand());
      b.CreateStore(b.CreateSelect(eq, cx->getNewValOperand(), old), cx->getPointerOperand());
      r = b.CreateInsertValue(b.CreateInsertValue(PoisonValue::get(cx->getType()), old, 0), eq, 1);
    }
    i->replaceAllUsesWith(r);
    i->eraseFromParent();
  }

  bool run() {
    // OpenCL's atomic_inc and atomic_dec arrive as increments that wrap at a limit, the largest value.
    for (Function &f : m)
      for (Instruction &i : instructions(f))
        if (auto *r = dyn_cast<AtomicRMWInst>(&i))
          if (auto op = r->getOperation(); op == AtomicRMWInst::UIncWrap || op == AtomicRMWInst::UDecWrap)
            if (auto *limit = dyn_cast<ConstantInt>(r->getValOperand()); limit && limit->isMinusOne()) {
              r->setOperation(op == AtomicRMWInst::UIncWrap ? AtomicRMWInst::Add : AtomicRMWInst::Sub);
              r->setOperand(1, ConstantInt::get(limit->getType(), 1));
            }

    SmallVector<AtomicRMWInst *, 8> loops;
    for (Function &f : m)
      for (Instruction &i : instructions(f))
        if (auto *r = dyn_cast<AtomicRMWInst>(&i))
          if (unsigned as = r->getPointerAddressSpace(); as != kPrivate && !rmwName(r->getOperation(), r->getType(), as)) {
            if (r->getType()->getPrimitiveSizeInBits() != 32) return why = "atomic operations are 32-bit only on this device", false;
            loops.push_back(r);
          }
    for (auto *r : loops) expand(r);

    SmallVector<Instruction *, 32> all;
    for (Function &f : m)
      for (Instruction &i : instructions(f))
        if (i.isAtomic()) all.push_back(&i);
    for (Instruction *i : all) {
      IRBuilder<> b(i);
      if (auto *f = dyn_cast<FenceInst>(i)) {
        fence(b, MemDevice | MemThreadgroup, metalScope(c, f->getSyncScopeID(), kDevice));
        f->eraseFromParent();
        continue;
      }
      Value *p;
      AtomicOrdering order;
      SyncScope::ID id;
      Type *t;
      if (auto *r = dyn_cast<AtomicRMWInst>(i)) p = r->getPointerOperand(), order = r->getOrdering(), id = r->getSyncScopeID(), t = r->getType();
      else if (auto *x = dyn_cast<AtomicCmpXchgInst>(i)) p = x->getPointerOperand(), order = x->getMergedOrdering(), id = x->getSyncScopeID(), t = x->getNewValOperand()->getType();
      else if (auto *l = dyn_cast<LoadInst>(i)) p = l->getPointerOperand(), order = l->getOrdering(), id = l->getSyncScopeID(), t = l->getType();
      else { auto *s = cast<StoreInst>(i); p = s->getPointerOperand(), order = s->getOrdering(), id = s->getSyncScopeID(), t = s->getValueOperand()->getType(); }
      unsigned as = p->getType()->getPointerAddressSpace();
      if (as == kPrivate) { plain(i); continue; }
      if (as != kDevice && as != kThreadgroup) return why = "atomic operation on a pointer whose address space is unknown", false;
      if (!t->isIntegerTy(32) && !t->isFloatTy()) return why = "atomic operations are 32-bit only on this device", false;

      // MSL 3.2 has relaxed atomics only, so ordering comes from fences around them.
      unsigned scope = metalScope(c, id, as), mem = as == kDevice ? MemDevice : MemThreadgroup;
      if (isReleaseOrStronger(order)) fence(b, mem, scope);
      Value *r = nullptr;
      if (auto *rmw = dyn_cast<AtomicRMWInst>(i)) {
        Value *v = rmw->getValOperand();
        bool xchg = rmw->getOperation() == AtomicRMWInst::Xchg;
        if (xchg) v = b.CreateBitCast(v, i32);
        Type *vt = v->getType();
        r = b.CreateBitCast(call(b, as, Twine(rmwName(rmw->getOperation(), t, as)) + "." + typeName(vt), vt, vt, {p, v}, 1, scope), t);
      } else if (auto *cx = dyn_cast<AtomicCmpXchgInst>(i)) {
        IRBuilder<> e(&*i->getFunction()->getEntryBlock().getFirstInsertionPt());
        Value *expect = e.CreateAlloca(i32);
        b.CreateStore(cx->getCompareOperand(), expect);
        Value *old = call(b, as, "cmpxchg.weak.i32", i32, i32, {p, expect, cx->getNewValOperand()}, 2, scope);
        Value *ok = b.CreateICmpEQ(old, cx->getCompareOperand());
        r = b.CreateInsertValue(b.CreateInsertValue(PoisonValue::get(cx->getType()), old, 0), ok, 1);
      } else if (isa<LoadInst>(i)) {
        r = b.CreateBitCast(call(b, as, "load.i32", i32, i32, {p}, 1, scope), t);
      } else {
        call(b, as, "store.i32", b.getVoidTy(), i32, {p, b.CreateBitCast(cast<StoreInst>(i)->getValueOperand(), i32)}, 1, scope);
      }
      if (isAcquireOrStronger(order)) fence(b, mem, scope);
      if (r) i->replaceAllUsesWith(r);
      i->eraseFromParent();
    }
    return true;
  }
};
} // namespace

bool lowerAtomics(Module &m, std::string &why) { return Atomics{m, why}.run(); }

// 64-bit atomics, which Apple's GPUs do not have (but for a minimum and maximum without a
// result): the operation is done on two 32-bit halves, under a lock that the address picks
// from a table. The halves are read and written as 32-bit atomics, which other threads see.
//
// The lanes of a SIMD group run in step, so none may wait for a lock that another has. They go
// round a loop together. In each round the first lane still waiting tries for its lock, once,
// and if it gets it, the operations of all lanes with the same address are done one after
// the other in registers, with one load and one store. If not, they pause, longer each time:
// many groups after one lock would keep its owner from releasing it. simd_any, which no
// optimizer may move or copy, keeps the lanes together.
static void underLock(Module &m, Instruction *i) {
  LLVMContext &c = m.getContext();
  Type *i16 = Type::getInt16Ty(c), *i32 = Type::getInt32Ty(c), *i64 = Type::getInt64Ty(c), *i1 = Type::getInt1Ty(c);
  Type *pair = FixedVectorType::get(i32, 2);
  auto *rmw = dyn_cast<AtomicRMWInst>(i);
  auto *cx = dyn_cast<AtomicCmpXchgInst>(i);
  auto *ld = dyn_cast<LoadInst>(i);
  auto *st = dyn_cast<StoreInst>(i);
  Value *p;
  AtomicOrdering order;
  SyncScope::ID id;
  if (rmw) p = rmw->getPointerOperand(), order = rmw->getOrdering(), id = rmw->getSyncScopeID();
  else if (cx) p = cx->getPointerOperand(), order = cx->getMergedOrdering(), id = cx->getSyncScopeID();
  else if (ld) p = ld->getPointerOperand(), order = ld->getOrdering(), id = ld->getSyncScopeID();
  else p = st->getPointerOperand(), order = st->getOrdering(), id = st->getSyncScopeID();
  const bool shared = p->getType()->getPointerAddressSpace() == kDevice;
  const SyncScope::ID all = shared ? SyncScope::ID(SyncScope::System) : c.getOrInsertSyncScopeID("workgroup");
  const auto seq = AtomicOrdering::SequentiallyConsistent, relaxed = AtomicOrdering::Monotonic;

  BasicBlock *before = i->getParent(), *after = before->splitBasicBlock(i->getIterator());
  Function *f = before->getParent();
  auto block = [&] { return BasicBlock::Create(c, "", f, after); };
  BasicBlock *loop = block(), *waiting = block(), *same = block(), *attempt = block(), *take = block(), *take_end = block(), *tried = block(),
             *have = block(), *turn = nullptr, *finish = block(), *release = block(), *unlucky = block(), *pause = block(), *latch = block();
  before->getTerminator()->eraseFromParent();

  // Functions on the active lanes of the SIMD group.
  auto simd = [&](IRBuilder<> &b, const char *name, Type *ret, ArrayRef<Value *> args) {
    SmallVector<Type *, 2> types;
    for (Value *a : args) types.push_back(a->getType());
    FunctionCallee callee = airFunction(m, name, ret, types, false);
    cast<Function>(callee.getCallee())->addFnAttr(Attribute::Convergent);
    CallInst *r = b.CreateCall(callee, args);
    r->addFnAttr(Attribute::Convergent);
    return r;
  };
  auto first = [&](IRBuilder<> &b, Value *v) { // the first lane's
    return b.CreateBitCast(simd(b, "air.simd_broadcast_first.u.v2i32", pair, {b.CreateBitCast(v, pair)}), i64);
  };
  auto elected = [&](IRBuilder<> &b) { return simd(b, "air.simd_is_first", i1, {}); };

  IRBuilder<> entry(&f->getEntryBlock(), f->getEntryBlock().getFirstInsertionPt()); // it can be empty now
  Value *spin = entry.CreateAlloca(i32);

  IRBuilder<> b(before);
  if (isReleaseOrStronger(order)) b.CreateFence(seq, id);
  Value *root = b.CreateCall(m.getOrInsertFunction("__mcl_root", FunctionType::get(PointerType::get(c, kConstant), false)));
  Value *lane = b.CreateCall(m.getOrInsertFunction("__mcl_simd_lane", FunctionType::get(i32, false)));
  Value *table = b.CreateLoad(PointerType::get(c, kDevice), b.CreateConstInBoundsGEP1_64(b.getInt8Ty(), root, offsetof(Root, samplers)));
  Value *address = b.CreateZExtOrTrunc(b.CreatePtrToInt(p, b.getIntPtrTy(m.getDataLayout(), p->getType()->getPointerAddressSpace())), i64);
  Value *a = b.CreateLShr(address, 3), *h;
  if (shared) {
    h = b.CreateTrunc(b.CreateXor(a, b.CreateLShr(a, 12)), i32);
  } else { // the same address in every work-group, but not the same memory
    Value *g = b.CreateCall(m.getOrInsertFunction("__mcl_group_pos", FunctionType::get(FixedVectorType::get(i32, 3), false)));
    h = b.CreateTrunc(a, i32);
    const uint32_t step[3] = {0x9e3779b1u, 0x85ebca77u, 0xc2b2ae3du};
    for (unsigned k = 0; k < 3; k++) h = b.CreateXor(h, b.CreateLShr(b.CreateMul(b.CreateExtractElement(g, k), b.getInt32(step[k])), 16));
  }
  Value *at = b.CreateAdd(b.CreateShl(b.CreateAnd(h, kLocks - 1), 2), b.getInt32(kLocksAt));
  Value *lock = b.CreateGEP(b.getInt8Ty(), table, b.CreateZExt(at, i64));
  Value *high = b.CreateConstInBoundsGEP1_64(i32, p, 1);
  b.CreateBr(loop);

  b.SetInsertPoint(loop);
  PHINode *done = b.CreatePHI(i1, 2), *result = b.CreatePHI(i64, 2), *wait = b.CreatePHI(i32, 2);
  done->addIncoming(b.getFalse(), before), result->addIncoming(b.getInt64(0), before), wait->addIncoming(b.getInt32(8), before);
  b.CreateCondBr(done, latch, waiting);

  b.SetInsertPoint(waiting);
  b.CreateCondBr(b.CreateICmpEQ(first(b, address), address), same, latch);

  b.SetInsertPoint(same); // the lanes with the first one's address
  Value *leads = elected(b);
  b.CreateCondBr(leads, attempt, tried);

  b.SetInsertPoint(attempt); // reading does not take the lock's memory from its owner
  LoadInst *held = b.CreateAlignedLoad(i32, lock, Align(4));
  held->setAtomic(relaxed);
  b.CreateCondBr(b.CreateICmpEQ(held, b.getInt32(0)), take, tried);

  b.SetInsertPoint(take);
  Value *was = b.CreateAtomicRMW(AtomicRMWInst::Xchg, lock, b.getInt32(1), Align(4), relaxed);
  b.CreateCondBr(b.CreateICmpEQ(was, b.getInt32(0)), take_end, tried);

  b.SetInsertPoint(take_end);
  b.CreateFence(seq, all);
  Value *loaded = b.getInt64(0);
  if (!st) {
    auto half = [&](Value *q) {
      LoadInst *l = b.CreateAlignedLoad(i32, q, Align(4));
      l->setAtomic(relaxed, all);
      return b.CreateZExt(l, i64);
    };
    Value *lo = half(p);
    loaded = b.CreateOr(lo, b.CreateShl(half(high), 32));
  }
  b.CreateBr(tried);

  b.SetInsertPoint(tried);
  PHINode *got = b.CreatePHI(i32, 4), *memory = b.CreatePHI(i64, 4);
  for (BasicBlock *from : {same, attempt, take}) got->addIncoming(b.getInt32(0), from), memory->addIncoming(b.getInt64(0), from);
  got->addIncoming(b.getInt32(1), take_end), memory->addIncoming(loaded, take_end);
  Value *ours = simd(b, "air.simd_broadcast_first.u.i32", i32, {got});
  b.CreateCondBr(b.CreateICmpNE(ours, b.getInt32(0)), have, unlucky);

  // Each lane in turn: its result is what the one before it left.
  b.SetInsertPoint(have);
  Value *old = b.getInt64(0), *last = nullptr;
  if (ld) {
    old = first(b, memory);
    b.CreateBr(finish);
  } else if (st) { // as if the first lane's came last
    last = b.CreateBitCast(st->getValueOperand(), i64);
    b.CreateBr(finish);
  } else {
    Value *start = first(b, memory), *lanes = simd(b, "air.simd_active_threads_mask.i64", i64, {});
    turn = BasicBlock::Create(c, "", f, finish);
    b.CreateBr(turn);
    b.SetInsertPoint(turn);
    PHINode *value = b.CreatePHI(i64, 2), *left = b.CreatePHI(i64, 2), *mine = b.CreatePHI(i64, 2);
    Value *next;
    if (cx) {
      next = b.CreateSelect(b.CreateICmpEQ(value, cx->getCompareOperand()), cx->getNewValOperand(), value);
    } else {
      Value *v = rmw->getValOperand();
      next = v->getType()->isDoubleTy() ? b.CreateBitCast(v, i64) : buildAtomicRMWValue(rmw->getOperation(), b, value, v);
    }
    Value *who = b.CreateTrunc(b.CreateBinaryIntrinsic(Intrinsic::cttz, left, b.getTrue()), i32);
    old = b.CreateSelect(b.CreateICmpEQ(who, lane), value, mine);
    last = b.CreateBitCast(simd(b, "air.simd_broadcast.u.v2i32", pair, {b.CreateBitCast(next, pair), b.CreateTrunc(who, i16)}), i64);
    Value *rest = b.CreateAnd(left, b.CreateSub(left, b.getInt64(1)));
    value->addIncoming(start, have), value->addIncoming(last, turn);
    left->addIncoming(lanes, have), left->addIncoming(rest, turn);
    mine->addIncoming(b.getInt64(0), have), mine->addIncoming(old, turn);
    b.CreateCondBr(b.CreateICmpEQ(rest, b.getInt64(0)), finish, turn);
  }

  b.SetInsertPoint(finish);
  b.CreateCondBr(leads, release, latch);

  b.SetInsertPoint(release);
  if (last) {
    auto half = [&](Value *v, Value *q) { b.CreateAlignedStore(b.CreateTrunc(v, i32), q, Align(4))->setAtomic(relaxed, all); };
    half(last, p), half(b.CreateLShr(last, 32), high);
  }
  b.CreateFence(seq, all);
  b.CreateAlignedStore(b.getInt32(0), lock, Align(4))->setAtomic(relaxed);
  b.CreateBr(latch);

  b.SetInsertPoint(unlucky); // the counter is in memory, so that the loop takes time
  b.CreateStore(b.getInt32(0), spin, true);
  b.CreateBr(pause);
  b.SetInsertPoint(pause);
  Value *more = b.CreateAdd(b.CreateLoad(i32, spin, true), b.getInt32(1));
  b.CreateStore(more, spin, true);
  BasicBlock *paused = BasicBlock::Create(c, "", f, latch);
  b.CreateCondBr(b.CreateICmpULT(more, wait), pause, paused);
  b.SetInsertPoint(paused);
  Value *longer = b.CreateBinaryIntrinsic(Intrinsic::umin, b.CreateShl(wait, 1), b.getInt32(128));
  b.CreateBr(latch);

  b.SetInsertPoint(latch);
  PHINode *now = b.CreatePHI(i1, 5), *seen = b.CreatePHI(i64, 5), *next_wait = b.CreatePHI(i32, 5);
  auto from = [&](BasicBlock *bb, Value *d, Value *r, Value *w) { now->addIncoming(d, bb), seen->addIncoming(r, bb), next_wait->addIncoming(w, bb); };
  from(loop, b.getTrue(), result, wait);
  from(waiting, b.getFalse(), result, wait);
  from(finish, b.getTrue(), old, wait);
  from(release, b.getTrue(), old, wait);
  from(paused, b.getFalse(), result, longer);
  done->addIncoming(now, latch), result->addIncoming(seen, latch), wait->addIncoming(next_wait, latch);
  b.CreateCondBr(simd(b, "air.simd_any", i1, {b.CreateNot(now)}), loop, after);

  b.SetInsertPoint(i);
  if (isAcquireOrStronger(order)) b.CreateFence(seq, id);
  if (cx) {
    Value *equal = b.CreateICmpEQ(seen, cx->getCompareOperand());
    i->replaceAllUsesWith(b.CreateInsertValue(b.CreateInsertValue(PoisonValue::get(cx->getType()), seen, 0), equal, 1));
  } else if (!st) {
    i->replaceAllUsesWith(b.CreateBitCast(seen, i->getType()));
  }
  i->eraseFromParent();
}

bool lowerWideAtomics(Module &m, std::string &why) {
  SmallVector<Instruction *, 16> wide;
  for (Function &f : m)
    for (Instruction &i : instructions(f)) {
      Type *t = nullptr;
      const Value *p = nullptr;
      if (auto *r = dyn_cast<AtomicRMWInst>(&i)) t = r->getType(), p = r->getPointerOperand();
      else if (auto *x = dyn_cast<AtomicCmpXchgInst>(&i)) t = x->getNewValOperand()->getType(), p = x->getPointerOperand();
      else if (i.isAtomic() && (isa<LoadInst>(i) || isa<StoreInst>(i))) t = getLoadStoreType(&i), p = getLoadStorePointerOperand(&i);
      if (!t || !(t->isIntegerTy(64) || t->isDoubleTy())) continue;
      if (unsigned as = p->getType()->getPointerAddressSpace(); as != kDevice && as != kThreadgroup) continue; // lowerAtomics
      if (auto *r = dyn_cast<AtomicRMWInst>(&i); r && t->isDoubleTy() && r->getOperation() != AtomicRMWInst::Xchg)
        return why = "atomic arithmetic on double is not supported", false;
      wide.push_back(&i);
    }
  for (Instruction *i : wide) underLock(m, i);
  return true;
}

// --- Intrinsics ------------------------------------------------------------------------

namespace {
// AIR's math functions exist for one to four components. Of 64-bit integers we use two at most (freezesWide).
Value *callAir(Module &m, IRBuilder<> &b, const Twine &name, Type *ret, ArrayRef<Value *> args) {
  auto *v = dyn_cast<FixedVectorType>(args[0]->getType());
  auto one = [&](ArrayRef<Value *> a, Type *r) {
    SmallVector<Type *, 3> ts;
    for (Value *x : a) ts.push_back(x->getType());
    return b.CreateCall(airFunction(m, name + "." + typeName(a[0]->getType()), r, ts, true), a);
  };
  if (!v || v->getNumElements() <= (v->getScalarSizeInBits() == 64 ? 2 : 4)) return one(args, ret);
  Value *out = PoisonValue::get(ret);
  for (unsigned i = 0; i < v->getNumElements(); i++) {
    SmallVector<Value *, 3> a;
    for (Value *x : args) a.push_back(x->getType()->isVectorTy() ? b.CreateExtractElement(x, i) : x);
    out = b.CreateInsertElement(out, one(a, ret->getScalarType()), i);
  }
  return out;
}

// A value that Metal cannot tell is `v`: it evaluates some functions of constants wrongly
// (docs/decisions/0005-metal-workarounds.md). Costs nothing, as it is the same for all work-items.
Value *hide(IRBuilder<> &b, Value *v) {
  Function *f = b.GetInsertBlock()->getParent();
  IRBuilder<> e(&*f->getEntryBlock().getFirstInsertionPt());
  Type *i32 = b.getInt32Ty(), *t = v->getType(), *it = t->getWithNewType(b.getIntNTy(t->getScalarSizeInBits()));
  unsigned root = 0; // of a kernel; threadInputs() says where it is in another function
  f->getFnAttribute("mcl-root").getValueAsString().getAsInteger(10, root);
  Value *dims = e.CreateLoad(i32, e.CreateConstInBoundsGEP1_64(e.getInt8Ty(), f->getArg(root), offsetof(Root, work_dim)));
  Value *zero = e.CreateZExtOrTrunc(e.CreateAnd(dims, 256), it->getScalarType()); // it is 1, 2 or 3
  if (auto *vt = dyn_cast<FixedVectorType>(t)) zero = b.CreateVectorSplat(vt->getNumElements(), zero);
  return b.CreateBitCast(b.CreateXor(b.CreateBitCast(v, it), zero), t);
}
Value *callMath(Module &m, IRBuilder<> &b, StringRef name, bool fast, Type *t, SmallVector<Value *, 3> args) {
  if (name == "pow" || name == "powr") args[0] = hide(b, args[0]);
  return callAir(m, b, Twine(fast ? "air.fast_" : "air.") + name, t, args);
}

Type *scalarIfWide(Type *t) { // see callAir
  auto *v = dyn_cast<FixedVectorType>(t);
  return v && v->getNumElements() > 4 ? v->getElementType() : t;
}

struct Float {
  unsigned bits, mant;
  int bias;
  Type *it;
  Float(Type *t) : bits(t->getScalarSizeInBits()) {
    auto &s = t->getScalarType()->getFltSemantics();
    mant = APFloat::semanticsPrecision(s) - 1, bias = APFloat::semanticsMaxExponent(s);
    it = t->getWithNewType(IntegerType::get(t->getContext(), bits));
  }
  Constant *k(uint64_t v) const { return ConstantInt::get(it, v); }
  uint64_t sign() const { return 1ull << (bits - 1); }
  uint64_t inf() const { return (sign() - 1) & ~((1ull << mant) - 1); }
};

Value *copysign(IRBuilder<> &b, Value *mag, Value *sgn) {
  Float f(mag->getType());
  Value *m = b.CreateAnd(b.CreateBitCast(mag, f.it), f.k(f.sign() - 1));
  return b.CreateBitCast(b.CreateOr(m, b.CreateAnd(b.CreateBitCast(sgn, f.it), f.k(f.sign()))), mag->getType());
}

// Rounds once: the steps before the last are exact, or the result is zero or infinite anyway.
Value *ldexp(IRBuilder<> &b, Value *x, Value *n) {
  Type *t = x->getType(), *nt = n->getType();
  if (t->getScalarType()->isHalfTy()) {
    Value *lo = ConstantInt::getSigned(nt, -60), *hi = ConstantInt::get(nt, 60);
    n = b.CreateSelect(b.CreateICmpSLT(n, lo), lo, n);
    n = b.CreateSelect(b.CreateICmpSGT(n, hi), hi, n);
    return b.CreateFPTrunc(ldexp(b, b.CreateFPExt(x, t->getWithNewType(b.getFloatTy())), n), t);
  }
  Float f(t);
  auto k = [&](int v) { return ConstantInt::getSigned(nt, v); };
  const int top = f.bias, bottom = 1 - f.bias, down = bottom + f.mant + 1;
  for (int step = 0; step < 2; step++) {
    Value *over = b.CreateICmpSGT(n, k(top)), *under = b.CreateICmpSLT(n, k(bottom));
    Value *scaled = b.CreateSelect(under, b.CreateFMul(x, ConstantFP::get(t, std::ldexp(1.0, down))), x);
    x = b.CreateSelect(over, b.CreateFMul(x, ConstantFP::get(t, std::ldexp(1.0, top))), scaled);
    n = b.CreateSelect(over, b.CreateSub(n, k(top)), b.CreateSelect(under, b.CreateSub(n, k(down)), n));
  }
  n = b.CreateSelect(b.CreateICmpSLT(n, k(bottom)), k(bottom), n);
  n = b.CreateSelect(b.CreateICmpSGT(n, k(top)), k(top), n);
  Value *bits = b.CreateShl(b.CreateAdd(b.CreateSExtOrTrunc(n, f.it), f.k(f.bias)), f.k(f.mant));
  return b.CreateFMul(x, b.CreateBitCast(bits, t));
}

Value *frexp(IRBuilder<> &b, Value *x, StructType *st) {
  Type *t = x->getType();
  Float f(t);
  Value *mag = b.CreateAnd(b.CreateBitCast(x, f.it), f.k(f.sign() - 1)), *zero = f.k(0);
  Value *sub = b.CreateAnd(b.CreateICmpULT(mag, f.k(1ull << f.mant)), b.CreateICmpNE(mag, zero));
  Value *scale = b.CreateBitCast(f.k((uint64_t)(f.bias + f.mant + 1) << f.mant), t);
  Value *bits = b.CreateBitCast(b.CreateSelect(sub, b.CreateFMul(x, scale), x), f.it);
  Value *e = b.CreateLShr(b.CreateAnd(bits, f.k(f.inf())), f.k(f.mant));
  e = b.CreateSub(b.CreateSub(e, f.k(f.bias - 1)), b.CreateSelect(sub, f.k(f.mant + 1), zero));
  Value *man = b.CreateBitCast(b.CreateOr(b.CreateAnd(bits, f.k(~f.inf())), f.k((uint64_t)(f.bias - 1) << f.mant)), t);
  Value *special = b.CreateOr(b.CreateICmpEQ(mag, zero), b.CreateICmpUGE(mag, f.k(f.inf())));
  Value *r = b.CreateInsertValue(PoisonValue::get(st), b.CreateSelect(special, x, man), 0);
  return b.CreateInsertValue(r, b.CreateSExtOrTrunc(b.CreateSelect(special, zero, e), st->getElementType(1)), 1);
}

// Classes are ranges of the magnitude's bits, so a set of neighbouring ones takes one comparison.
Value *fpclass(IRBuilder<> &b, Value *x, unsigned mask) {
  if (popcount(mask & 0x3ffu) > 5) return b.CreateNot(fpclass(b, x, ~mask & 0x3ff));
  Float f(x->getType());
  Value *bits = b.CreateBitCast(x, f.it), *mag = b.CreateAnd(bits, f.k(f.sign() - 1));
  uint64_t inf = f.inf();
  uint64_t start[] = {0, 1, 1ull << f.mant, inf, inf + 1, inf | (1ull << (f.mant - 1)), f.sign()};
  // Zero, subnormal, normal, infinite, signaling, quiet: their bits for each sign.
  const unsigned negative[] = {1 << 5, 1 << 4, 1 << 3, 1 << 2, 1, 2}, positive[] = {1 << 6, 1 << 7, 1 << 8, 1 << 9, 1, 2};
  unsigned n = 0, p = 0;
  for (unsigned i = 0; i < 6; i++) n |= !!(mask & negative[i]) << i, p |= !!(mask & positive[i]) << i;
  Value *r = nullptr;
  auto add = [&](unsigned set, Value *sign) {
    for (unsigned i = 0; i < 6; i++) {
      if (!(set >> i & 1)) continue;
      unsigned e = i;
      while (e < 6 && set >> e & 1) e++;
      Value *low = i ? b.CreateSub(mag, f.k(start[i])) : mag;
      Value *in = b.CreateICmpULT(low, f.k(start[e] - start[i]));
      if (sign) in = b.CreateAnd(in, sign);
      r = r ? b.CreateOr(r, in) : in;
      i = e;
    }
  };
  add(n & p, nullptr);
  if (n & ~p) add(n & ~p, b.CreateICmpSLT(bits, f.k(0)));
  if (p & ~n) add(p & ~n, b.CreateICmpSGE(bits, f.k(0)));
  return r ? r : Constant::getNullValue(CmpInst::makeCmpResultType(x->getType()));
}

// The lesser or greater. Unlike C's fmin and fmax, a NaN wins, and -0 is less than 0.
Value *extreme(IRBuilder<> &b, bool max, Value *x, Value *y) {
  Type *t = x->getType(), *it = t->getWithNewType(b.getIntNTy(t->getScalarSizeInBits()));
  Value *xi = b.CreateBitCast(x, it), *yi = b.CreateBitCast(y, it);
  Value *same = b.CreateBitCast(max ? b.CreateAnd(xi, yi) : b.CreateOr(xi, yi), t);
  Value *r = b.CreateSelect(max ? b.CreateFCmpOGT(x, y) : b.CreateFCmpOLT(x, y), x, y);
  r = b.CreateSelect(b.CreateFCmpOEQ(x, y), same, r);
  return b.CreateSelect(b.CreateFCmpUNO(x, y), b.CreateFAdd(x, y), r);
}

// Floating point: in order, as the instruction has it unless reordering is allowed.
Value *reduceFloat(Module &m, IRBuilder<> &b, Intrinsic::ID id, CallInst *c) {
  bool start = id == Intrinsic::vector_reduce_fadd || id == Intrinsic::vector_reduce_fmul;
  Value *v = c->getArgOperand(start), *r = start ? c->getArgOperand(0) : nullptr;
  b.setFastMathFlags(c->getFastMathFlags());
  for (unsigned i = 0; i < cast<FixedVectorType>(v->getType())->getNumElements(); i++) {
    Value *e = b.CreateExtractElement(v, i);
    if (!r) { r = e; continue; }
    switch (id) {
    case Intrinsic::vector_reduce_fadd: r = b.CreateFAdd(r, e); break;
    case Intrinsic::vector_reduce_fmul: r = b.CreateFMul(r, e); break;
    case Intrinsic::vector_reduce_fmin: r = callAir(m, b, "air.fmin", r->getType(), {r, e}); break;
    case Intrinsic::vector_reduce_fmax: r = callAir(m, b, "air.fmax", r->getType(), {r, e}); break;
    default: r = extreme(b, id == Intrinsic::vector_reduce_fmaximum, r, e); break;
    }
  }
  return r;
}

Value *reduce(IRBuilder<> &b, Intrinsic::ID id, Value *v) {
  Value *r = b.CreateExtractElement(v, (uint64_t)0);
  for (unsigned i = 1; i < cast<FixedVectorType>(v->getType())->getNumElements(); i++) {
    Value *e = b.CreateExtractElement(v, i);
    auto pick = [&](CmpInst::Predicate p) { return b.CreateSelect(b.CreateICmp(p, r, e), r, e); };
    switch (id) {
    case Intrinsic::vector_reduce_and: r = b.CreateAnd(r, e); break;
    case Intrinsic::vector_reduce_or: r = b.CreateOr(r, e); break;
    case Intrinsic::vector_reduce_xor: r = b.CreateXor(r, e); break;
    case Intrinsic::vector_reduce_add: r = b.CreateAdd(r, e); break;
    case Intrinsic::vector_reduce_mul: r = b.CreateMul(r, e); break;
    case Intrinsic::vector_reduce_smax: r = pick(CmpInst::ICMP_SGT); break;
    case Intrinsic::vector_reduce_smin: r = pick(CmpInst::ICMP_SLT); break;
    case Intrinsic::vector_reduce_umax: r = pick(CmpInst::ICMP_UGT); break;
    default: r = pick(CmpInst::ICMP_ULT); break;
    }
  }
  return r;
}

// Saturating, overflow-checked and similar integer arithmetic, as plain code.
Value *integer(IRBuilder<> &b, Intrinsic::ID id, CallInst *c) {
  if (!c->arg_size()) return nullptr;
  if (Type *first = c->getArgOperand(0)->getType()->getScalarType(); !first->isIntegerTy() && !first->isFloatingPointTy()) return nullptr;
  Value *x = c->getArgOperand(0), *y = c->arg_size() > 1 ? c->getArgOperand(1) : nullptr;
  Type *t = x->getType();
  unsigned bits = t->getScalarSizeInBits();
  Constant *zero = Constant::getNullValue(t);
  auto pair = [&](Value *r, Value *o) { return b.CreateInsertValue(b.CreateInsertValue(PoisonValue::get(c->getType()), r, 0), o, 1); };
  auto neg = [&](Value *v) { return b.CreateICmpSLT(v, zero); };
  switch (id) {
  case Intrinsic::uadd_sat: {
    Value *s = b.CreateAdd(x, y);
    return b.CreateSelect(b.CreateICmpULT(s, x), Constant::getAllOnesValue(t), s);
  }
  case Intrinsic::usub_sat: return b.CreateSelect(b.CreateICmpUGT(x, y), b.CreateSub(x, y), zero);
  case Intrinsic::sadd_sat:
  case Intrinsic::ssub_sat:
  case Intrinsic::sadd_with_overflow:
  case Intrinsic::ssub_with_overflow: {
    bool add = id == Intrinsic::sadd_sat || id == Intrinsic::sadd_with_overflow;
    Value *r = add ? b.CreateAdd(x, y) : b.CreateSub(x, y);
    Value *o = neg(b.CreateAnd(b.CreateXor(x, r), add ? b.CreateXor(y, r) : b.CreateXor(x, y)));
    if (id == Intrinsic::sadd_with_overflow || id == Intrinsic::ssub_with_overflow) return pair(r, o);
    Value *sat = b.CreateSelect(neg(x), ConstantInt::get(t, APInt::getSignedMinValue(bits)), ConstantInt::get(t, APInt::getSignedMaxValue(bits)));
    return b.CreateSelect(o, sat, r);
  }
  case Intrinsic::uadd_with_overflow: { Value *r = b.CreateAdd(x, y); return pair(r, b.CreateICmpULT(r, x)); }
  case Intrinsic::usub_with_overflow: return pair(b.CreateSub(x, y), b.CreateICmpULT(x, y));
  case Intrinsic::umul_with_overflow:
  case Intrinsic::smul_with_overflow: {
    bool sg = id == Intrinsic::smul_with_overflow;
    Value *r = b.CreateMul(x, y), *hi = callAir(*c->getModule(), b, sg ? "air.mul_hi.s" : "air.mul_hi.u", t, {x, y});
    return pair(r, b.CreateICmpNE(hi, sg ? b.CreateAShr(r, bits - 1) : zero));
  }
  case Intrinsic::fshl:
  case Intrinsic::fshr: {
    Value *s = b.CreateAnd(c->getArgOperand(2), ConstantInt::get(t, bits - 1));
    Value *inv = b.CreateAnd(b.CreateNeg(s), ConstantInt::get(t, bits - 1));
    bool left = id == Intrinsic::fshl;
    Value *r = left ? b.CreateOr(b.CreateShl(x, s), b.CreateLShr(y, inv)) : b.CreateOr(b.CreateShl(x, inv), b.CreateLShr(y, s));
    return b.CreateSelect(b.CreateICmpEQ(s, zero), left ? x : y, r);
  }
  case Intrinsic::bswap: {
    Value *r = zero;
    for (unsigned i = 0; i < bits; i += 8)
      r = b.CreateOr(r, b.CreateShl(b.CreateAnd(b.CreateLShr(x, i), ConstantInt::get(t, 255)), bits - 8 - i));
    return r;
  }
  case Intrinsic::scmp:
  case Intrinsic::ucmp: {
    bool sg = id == Intrinsic::scmp;
    Value *gt = b.CreateICmp(sg ? CmpInst::ICMP_SGT : CmpInst::ICMP_UGT, x, y), *lt = b.CreateICmp(sg ? CmpInst::ICMP_SLT : CmpInst::ICMP_ULT, x, y);
    return b.CreateSub(b.CreateZExt(gt, c->getType()), b.CreateZExt(lt, c->getType()));
  }
  case Intrinsic::fptosi_sat:
  case Intrinsic::fptoui_sat: {
    bool sg = id == Intrinsic::fptosi_sat;
    Type *rt = c->getType();
    unsigned rb = rt->getScalarSizeInBits();
    if (rb == 32) { // what the GPU does, for every float
      if (!t->getScalarType()->isFloatTy()) x = b.CreateFPExt(x, t->getWithNewType(b.getFloatTy()));
      return callAir(*c->getModule(), b, (sg ? "air.convert.s." : "air.convert.u.") + typeName(scalarIfWide(rt)) + ".f", rt, {x});
    }
    APInt lo = sg ? APInt::getSignedMinValue(rb) : APInt(rb, 0), hi = sg ? APInt::getSignedMaxValue(rb) : APInt::getMaxValue(rb);
    auto fp = [&](const APInt &v) {
      APFloat f(t->getScalarType()->getFltSemantics());
      f.convertFromAPInt(v, sg, APFloat::rmTowardZero);
      return ConstantFP::get(t, f);
    };
    Value *r = sg ? b.CreateFPToSI(x, rt) : b.CreateFPToUI(x, rt);
    r = b.CreateSelect(b.CreateFCmpOLT(x, fp(lo)), ConstantInt::get(rt, lo), r);
    r = b.CreateSelect(b.CreateFCmpOGT(x, fp(hi)), ConstantInt::get(rt, hi), r);
    return b.CreateSelect(b.CreateFCmpUNO(x, x), Constant::getNullValue(rt), r);
  }
  default: return nullptr;
  }
}

struct Math { const char *name; bool fast; };
const std::map<Intrinsic::ID, Math> kMath = {
    {Intrinsic::sqrt, {"sqrt", true}},   {Intrinsic::fma, {"fma", false}},    {Intrinsic::fmuladd, {"fma", false}},
    {Intrinsic::floor, {"floor", true}}, {Intrinsic::ceil, {"ceil", true}},   {Intrinsic::trunc, {"trunc", true}},
    {Intrinsic::rint, {"rint", true}},   {Intrinsic::nearbyint, {"rint", true}}, {Intrinsic::roundeven, {"rint", true}},
    {Intrinsic::round, {"round", true}}, {Intrinsic::exp, {"exp", true}},     {Intrinsic::exp2, {"exp2", true}},
    {Intrinsic::exp10, {"exp10", true}}, {Intrinsic::log, {"log", true}},     {Intrinsic::log2, {"log2", true}},
    {Intrinsic::log10, {"log10", true}}, {Intrinsic::pow, {"pow", true}},     {Intrinsic::sin, {"sin", true}},
    {Intrinsic::cos, {"cos", true}},     {Intrinsic::tan, {"tan", true}},     {Intrinsic::fabs, {"fabs", true}},
    {Intrinsic::asin, {"asin", true}},   {Intrinsic::acos, {"acos", true}},   {Intrinsic::atan, {"atan", true}},
    {Intrinsic::atan2, {"atan2", true}}, {Intrinsic::sinh, {"sinh", true}},   {Intrinsic::cosh, {"cosh", true}},
    {Intrinsic::tanh, {"tanh", true}},
    {Intrinsic::minnum, {"fmin", true}}, {Intrinsic::maxnum, {"fmax", true}}, {Intrinsic::minimumnum, {"fmin", true}},
    {Intrinsic::maximumnum, {"fmax", true}}};
const std::map<Intrinsic::ID, const char *> kInt = {
    {Intrinsic::abs, "abs.s"},   {Intrinsic::smin, "min.s"}, {Intrinsic::smax, "max.s"}, {Intrinsic::umin, "min.u"}, {Intrinsic::umax, "max.u"},
    {Intrinsic::ctlz, "clz"},    {Intrinsic::cttz, "ctz"},   {Intrinsic::ctpop, "popcount"}, {Intrinsic::bitreverse, "reverse_bits"}};
} // namespace

// Bit masks made from boolean vectors, and back. Apple's back end has no such bitcast.
bool isMaskCast(Instruction &i) {
  auto *c = dyn_cast<BitCastInst>(&i);
  auto mask = [](Type *t) { return t->isVectorTy() && t->isIntOrIntVectorTy(1); };
  return c && mask(c->getSrcTy()) != mask(c->getDestTy());
}
Value *maskCast(IRBuilder<> &b, BitCastInst *c) {
  Value *x = c->getOperand(0);
  Type *t = c->getType(), *i32 = b.getInt32Ty();
  bool from = x->getType()->isIntOrIntVectorTy(1);
  unsigned n = cast<FixedVectorType>(from ? x->getType() : t)->getNumElements();
  Type *wide = n > 32 ? b.getInt64Ty() : i32, *narrow = b.getIntNTy(n);
  if (from) {
    Value *r = Constant::getNullValue(wide);
    for (unsigned i = 0; i < n; i++) r = b.CreateOr(r, b.CreateShl(b.CreateZExt(b.CreateExtractElement(x, i), wide), i));
    return b.CreateBitCast(b.CreateTrunc(r, narrow), t);
  }
  Value *v = b.CreateZExt(b.CreateBitCast(x, narrow), wide), *r = PoisonValue::get(t);
  for (unsigned i = 0; i < n; i++)
    r = b.CreateInsertElement(r, b.CreateICmpNE(b.CreateAnd(v, uint64_t(1) << i), Constant::getNullValue(wide)), i);
  return r;
}

// LLVM calls the conversion of NaN, and of what does not fit, undefined, and when it can see
// such a value so is everything made from it: sinpi(NAN) would be 0. The GPU has results for
// them, which are those of the saturating conversion, and OpenCL programs expect no worse.
// Metal's compiler has the same habit, so a few functions also hide the value from it.
void defineConversions(Module &m) {
  for (Function &f : m) {
    bool unseen = false;
    for (const char *name : {"piArgReduction", "expm1"}) unseen |= f.getName().contains(name);
    for (Instruction &i : make_early_inc_range(instructions(f))) {
      if (auto *c = dyn_cast<CallInst>(&i); unseen && c && c->getCalledFunction() && c->getCalledFunction()->getName().contains("convert_")) {
        Value *x = c->getArgOperand(0);
        if (!x->getType()->isFPOrFPVectorTy()) continue;
        c->setArgOperand(0, CallInst::Create(airFunction(m, "mcl.hide." + typeName(x->getType()), x->getType(), {x->getType()}, true), {x}, "", c->getIterator()));
        continue;
      }
      unsigned bits = i.getType()->getScalarSizeInBits();
      if (!isa<FPToSIInst, FPToUIInst>(i) || bits == 1 || bits > 32) continue;
      IRBuilder<> b(&i);
      Type *wide = i.getType()->getWithNewType(b.getInt32Ty());
      Value *x = i.getOperand(0);
      Value *r = b.CreateIntrinsic(isa<FPToSIInst>(i) ? Intrinsic::fptosi_sat : Intrinsic::fptoui_sat, {wide, x->getType()}, {x});
      i.replaceAllUsesWith(b.CreateTrunc(r, i.getType()));
      i.eraseFromParent();
    }
  }
}

bool lowerIntrinsics(Module &m, bool fast_math, std::string &why) {
  // The kernel library's calls of Metal's math functions (tools/gen/gen_kernellib.py).
  for (Function &f : make_early_inc_range(m)) {
    StringRef name = f.getName();
    bool fast = name.starts_with("mcl.fast.") || (fast_math && name.starts_with("mcl.math."));
    if (name.starts_with("mcl.hide.")) {
      for (User *u : make_early_inc_range(f.users())) {
        auto *c = cast<CallInst>(u);
        IRBuilder<> b(c);
        c->replaceAllUsesWith(hide(b, c->getArgOperand(0)));
        c->eraseFromParent();
      }
      f.eraseFromParent();
      continue;
    }
    if (!name.consume_front("mcl.math.") && !name.consume_front("mcl.precise.") && !name.consume_front("mcl.fast.")) continue;
    name = name.rsplit('.').first;
    for (User *u : make_early_inc_range(f.users())) {
      auto *c = cast<CallInst>(u);
      IRBuilder<> b(c);
      c->replaceAllUsesWith(callMath(m, b, name, fast, c->getType(), SmallVector<Value *, 3>(c->args())));
      c->eraseFromParent();
    }
    f.eraseFromParent();
  }
  SmallVector<Instruction *, 64> work;
  for (Function &f : m)
    for (Instruction &i : instructions(f)) {
      auto *c = dyn_cast<CallInst>(&i);
      if ((c && c->getCalledFunction() && c->getCalledFunction()->isIntrinsic()) || i.getOpcode() == Instruction::FRem || isa<UnreachableInst>(i) || isa<PtrToAddrInst>(i) || isMaskCast(i))
        work.push_back(&i);
    }
  for (Instruction *i : work) {
    IRBuilder<> b(i);
    if (isa<UnreachableInst>(i)) { // the back end mishandles it
      Type *t = i->getFunction()->getReturnType();
      if (t->isVoidTy()) b.CreateRetVoid();
      else b.CreateRet(Constant::getNullValue(t));
      i->eraseFromParent();
      continue;
    }
    if (i->getOpcode() == Instruction::FRem) {
      i->replaceAllUsesWith(callAir(m, b, "air.fmod", i->getType(), {i->getOperand(0), i->getOperand(1)}));
      i->eraseFromParent();
      continue;
    }
    if (isa<PtrToAddrInst>(i)) { // new in LLVM 22
      i->replaceAllUsesWith(b.CreatePtrToInt(i->getOperand(0), i->getType()));
      i->eraseFromParent();
      continue;
    }
    if (auto *mc = dyn_cast<BitCastInst>(i)) {
      mc->replaceAllUsesWith(maskCast(b, mc));
      mc->eraseFromParent();
      continue;
    }
    auto *c = cast<CallInst>(i);
    Intrinsic::ID id = c->getIntrinsicID();
    Type *t = c->getType();
    Value *r = nullptr, *x = c->arg_size() ? c->getArgOperand(0) : nullptr;
    switch (id) {
    case Intrinsic::memcpy: case Intrinsic::memmove: case Intrinsic::memset: continue;
    case Intrinsic::memcpy_inline: {
      auto *mi = cast<MemCpyInst>(c);
      b.CreateMemCpy(mi->getRawDest(), mi->getDestAlign(), mi->getRawSource(), mi->getSourceAlign(), mi->getLength(), mi->isVolatile());
      c->eraseFromParent();
      continue;
    }
    case Intrinsic::canonicalize: case Intrinsic::arithmetic_fence: case Intrinsic::expect: case Intrinsic::ssa_copy:
    case Intrinsic::ptr_annotation: case Intrinsic::annotation: r = x; break;
    case Intrinsic::copysign: r = copysign(b, x, c->getArgOperand(1)); break;
    case Intrinsic::ldexp: r = ldexp(b, x, c->getArgOperand(1)); break;
    case Intrinsic::frexp: r = frexp(b, x, cast<StructType>(t)); break;
    case Intrinsic::is_fpclass: r = fpclass(b, x, cast<ConstantInt>(c->getArgOperand(1))->getZExtValue()); break;
    case Intrinsic::vector_reduce_and: case Intrinsic::vector_reduce_or: case Intrinsic::vector_reduce_xor: case Intrinsic::vector_reduce_add:
    case Intrinsic::vector_reduce_mul: case Intrinsic::vector_reduce_smax: case Intrinsic::vector_reduce_smin:
    case Intrinsic::vector_reduce_umax: case Intrinsic::vector_reduce_umin: r = reduce(b, id, x); break;
    case Intrinsic::vector_reduce_fadd: case Intrinsic::vector_reduce_fmul: case Intrinsic::vector_reduce_fmin: case Intrinsic::vector_reduce_fmax:
    case Intrinsic::vector_reduce_fminimum: case Intrinsic::vector_reduce_fmaximum: r = reduceFloat(m, b, id, c); break;
    case Intrinsic::minimum: case Intrinsic::maximum: r = extreme(b, id == Intrinsic::maximum, x, c->getArgOperand(1)); break;
    case Intrinsic::powi: { // only for relaxed maths
      Value *n = b.CreateSIToFP(c->getArgOperand(1), t->getScalarType());
      if (auto *v = dyn_cast<FixedVectorType>(t)) n = b.CreateVectorSplat(v->getNumElements(), n);
      r = callMath(m, b, "pow", false, t, {x, n});
      break;
    }
    case Intrinsic::sincos: {
      Type *one = x->getType();
      r = b.CreateInsertValue(PoisonValue::get(t), callAir(m, b, "air.sin", one, {x}), 0);
      r = b.CreateInsertValue(r, callAir(m, b, "air.cos", one, {x}), 1);
      break;
    }
    case Intrinsic::ptrmask: r = b.CreateIntToPtr(b.CreateAnd(b.CreatePtrToInt(x, c->getArgOperand(1)->getType()), c->getArgOperand(1)), t); break;
    default: break;
    }
    if (!r) r = integer(b, id, c);
    if (auto it = kMath.find(id); !r && it != kMath.end()) {
      bool fast = it->second.fast && t->getScalarType()->isFloatTy() && c->hasApproxFunc();
      SmallVector<Value *, 3> args(c->args());
      r = callMath(m, b, it->second.name, fast, t, args);
      if (id == Intrinsic::round && !fast) r = copysign(b, r, x); // Metal's makes -0.25 a positive zero
    }
    if (auto it = kInt.find(id); !r && it != kInt.end()) {
      SmallVector<Value *, 2> args(c->args());
      if (id == Intrinsic::abs) args.pop_back();
      // Zero is defined for the count functions, whatever LLVM concluded about this call.
      if (id == Intrinsic::ctlz || id == Intrinsic::cttz) args[1] = b.getFalse();
      r = callAir(m, b, Twine("air.") + it->second, t, args);
    }
    if (!r && !t->isVoidTy()) return why = "unsupported LLVM intrinsic " + c->getCalledFunction()->getName().str(), false;
    if (r) c->replaceAllUsesWith(r);
    c->eraseFromParent(); // lifetime markers, assumptions, prefetches: hints
  }
  return true;
}

// On a busy GPU, Metal can read private memory right after a loop before the loop's last write
// to it has finished (docs/decisions/0005-metal-workarounds.md). A fence between them waits.
void guardPrivateReads(Function &f) {
  DominatorTree dt(f);
  LoopInfo li(dt);
  if (li.empty()) return;
  SmallPtrSet<BasicBlock *, 8> fences;
  for (Instruction &i : instructions(f)) {
    auto *a = dyn_cast<AllocaInst>(&i);
    if (!a) continue;
    SmallVector<Value *, 16> todo{a};
    SmallPtrSet<Value *, 16> seen;
    SmallPtrSet<Loop *, 4> loops; // that write to it
    SmallPtrSet<BasicBlock *, 8> reads;
    while (!todo.empty()) {
      Value *v = todo.pop_back_val();
      if (!seen.insert(v).second) continue;
      for (User *u : v->users()) {
        auto *x = cast<Instruction>(u);
        if (isa<GetElementPtrInst, PHINode, SelectInst, BitCastInst>(x)) {
          todo.push_back(x);
          continue;
        }
        if (x->mayWriteToMemory())
          for (Loop *l = li.getLoopFor(x->getParent()); l; l = l->getParentLoop()) loops.insert(l);
        if (x->mayReadFromMemory()) reads.insert(x->getParent());
      }
    }
    for (Loop *l : loops) {
      SmallVector<BasicBlock *, 4> exits;
      l->getUniqueExitBlocks(exits);
      for (BasicBlock *e : exits) {
        bool soon = reads.count(e);
        for (BasicBlock *next : successors(e)) soon |= reads.count(next);
        if (soon) fences.insert(e);
      }
    }
  }
  for (BasicBlock *e : fences) {
    IRBuilder<> b(&*e->getFirstInsertionPt());
    Type *i32 = b.getInt32Ty();
    b.CreateCall(airFunction(*f.getParent(), "air.atomic.fence", b.getVoidTy(), {i32, i32, i32}, false),
                 {b.getInt32(1), b.getInt32(5), b.getInt32(2)}); // device memory, seq_cst, device scope: no less helps
  }
}

} // namespace mcl
