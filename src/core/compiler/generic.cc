// OpenCL's generic address space, which Metal does not have.
//
// Most generic pointers have a known address space once everything is inlined, and the
// InferAddressSpaces pass gives them it (air_lower.cc). The rest are 64-bit values with the
// address space in their top two bits: none for global memory, whose addresses are the
// GPU's own, and a tag for local and private memory, whose addresses are offsets. Every
// access through one of them chooses among the three at run time.
//
// Built-ins that take generic pointers are defined here before the kernel library is linked:
// each calls the library's overload for the pointer's address space.
#include "air_private.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LowerAtomic.h"
#include <map>

using namespace llvm;

namespace mcl {

namespace {

constexpr unsigned kTagShift = 62;
constexpr uint64_t kAddressMask = (uint64_t(1) << kTagShift) - 1;
const unsigned kSpaces[] = {kDevice, kThreadgroup, kPrivate}; // global first: a null pointer is global

uint64_t tagOf(unsigned space) { return space == kThreadgroup ? 1 : space == kPrivate ? 2 : 0; }

// The library's name for a built-in whose generic pointer parameters (in order) point to `spaces`.
std::string namedOverload(StringRef generic, ArrayRef<unsigned> spaces) {
  std::string name = generic.str();
  size_t at = 0;
  for (unsigned s : spaces) {
    at = name.find("PU3AS4", at);
    if (at == std::string::npos) return "";
    if (s == kPrivate) name.erase(at + 1, 5); // "P", with no qualifier
    else name[at + 5] = char('0' + s);
    at++;
  }
  return name;
}

FunctionCallee spaceQuery(Module &m) {
  return m.getOrInsertFunction("mcl.space", FunctionType::get(Type::getInt32Ty(m.getContext()), {PointerType::get(m.getContext(), kGeneric)}, false));
}

void define(Function &f) {
  f.setLinkage(GlobalValue::InternalLinkage);
  f.removeFnAttr(Attribute::NoInline);
  f.removeFnAttr(Attribute::OptimizeNone);
  f.addFnAttr(Attribute::AlwaysInline);
}

// to_global, to_local, to_private: the pointer if it points there, else null.
bool defineCast(Function &f) {
  StringRef n = f.getName();
  if (!(n.starts_with("__to_") || n.starts_with("_Z9to_global") || n.starts_with("_Z8to_local") || n.starts_with("_Z10to_private")) ||
      f.arg_size() != 1 || !f.getReturnType()->isPointerTy())
    return false;
  define(f);
  IRBuilder<> b(BasicBlock::Create(f.getContext(), "", &f));
  Value *p = f.getArg(0);
  if (p->getType()->getPointerAddressSpace() != kGeneric) p = b.CreateAddrSpaceCast(p, PointerType::get(f.getContext(), kGeneric));
  unsigned want = f.getReturnType()->getPointerAddressSpace();
  Value *here = b.CreateICmpEQ(b.CreateCall(spaceQuery(*f.getParent()), {p}), b.getInt32(want));
  b.CreateRet(b.CreateSelect(here, b.CreateAddrSpaceCast(p, f.getReturnType()), Constant::getNullValue(f.getReturnType())));
  return true;
}

// get_fence: the fence that covers what the pointer points to.
bool defineFence(Function &f) {
  if (!f.getName().starts_with("_Z9get_fenceP") || f.arg_size() != 1) return false;
  define(f);
  IRBuilder<> b(BasicBlock::Create(f.getContext(), "", &f));
  Value *local = b.CreateICmpEQ(b.CreateCall(spaceQuery(*f.getParent()), {f.getArg(0)}), b.getInt32(kThreadgroup));
  Type *t = f.getReturnType();
  b.CreateRet(b.CreateSelect(local, ConstantInt::get(t, 1 /* CLK_LOCAL_MEM_FENCE */), ConstantInt::get(t, 2 /* CLK_GLOBAL_MEM_FENCE */)));
  return true;
}

} // namespace

void dispatchGeneric(Module &m, function_ref<bool(StringRef)> available) {
  for (Function &f : make_early_inc_range(m)) {
    if (!f.isDeclaration() || f.use_empty() || f.isIntrinsic()) continue;
    if (defineCast(f) || defineFence(f)) continue;
    if (!f.getName().contains("PU3AS4") || available(f.getName())) continue;
    SmallVector<unsigned, 2> params; // the generic ones
    for (Argument &a : f.args())
      if (a.getType()->isPointerTy() && a.getType()->getPointerAddressSpace() == kGeneric) params.push_back(a.getArgNo());
    if (params.empty() || params.size() > 3) continue;
    // Every combination of address spaces that the library has an overload for.
    std::vector<std::pair<std::vector<unsigned>, std::string>> ways;
    std::vector<unsigned> spaces(params.size(), 0);
    for (size_t n = 0, total = size_t(1) << (2 * params.size()); n < total; n++) {
      bool ok = true;
      for (size_t i = 0; i < params.size(); i++) {
        unsigned k = (n >> (2 * i)) & 3;
        if (k > 2) ok = false;
        else spaces[i] = kSpaces[k];
      }
      if (!ok) continue;
      std::string name = namedOverload(f.getName(), spaces);
      if (!name.empty() && available(name)) ways.push_back({spaces, name});
    }
    if (ways.empty()) continue; // left undefined, and reported so
    define(f);
    LLVMContext &c = f.getContext();
    auto *entry = BasicBlock::Create(c, "", &f), *join = BasicBlock::Create(c, "", &f);
    IRBuilder<> b(entry);
    SmallVector<Value *, 3> space;
    for (unsigned p : params) space.push_back(b.CreateCall(spaceQuery(m), {f.getArg(p)}));
    PHINode *result = nullptr;
    if (!f.getReturnType()->isVoidTy()) result = PHINode::Create(f.getReturnType(), ways.size(), "", join);
    for (size_t w = 0; w < ways.size(); w++) {
      auto *call = BasicBlock::Create(c, "", &f, join);
      if (w + 1 < ways.size()) { // the last one is what remains
        Value *match = b.getTrue();
        for (size_t i = 0; i < params.size(); i++) match = b.CreateAnd(match, b.CreateICmpEQ(space[i], b.getInt32(ways[w].first[i])));
        auto *next = BasicBlock::Create(c, "", &f, join);
        b.CreateCondBr(match, call, next);
        b.SetInsertPoint(next);
      } else {
        b.CreateBr(call);
      }
      IRBuilder<> cb(call);
      SmallVector<Value *, 6> args;
      SmallVector<Type *, 6> types;
      for (Argument &a : f.args()) {
        Value *v = &a;
        auto at = find(params, a.getArgNo());
        if (at != params.end()) v = cb.CreateAddrSpaceCast(v, PointerType::get(c, ways[w].first[at - params.begin()]));
        args.push_back(v);
        types.push_back(v->getType());
      }
      FunctionCallee callee = m.getOrInsertFunction(ways[w].second, FunctionType::get(f.getReturnType(), types, false));
      if (auto *g = dyn_cast<Function>(callee.getCallee())) g->setCallingConv(f.getCallingConv());
      CallInst *r = cb.CreateCall(callee, args);
      r->setCallingConv(f.getCallingConv());
      if (result) result->addIncoming(r, call);
      cb.CreateBr(join);
    }
    IRBuilder<> jb(join);
    if (result) jb.CreateRet(result);
    else jb.CreateRetVoid();
  }
}

namespace {

struct Generic {
  Module &M;
  LLVMContext &C;
  std::string &why;
  IntegerType *I64;
  std::map<Type *, Type *> mapped;

  Generic(Module &m, std::string &w) : M(m), C(m.getContext()), why(w), I64(Type::getInt64Ty(m.getContext())) {}

  // The address space that `v` points to, where every way it can be reached agrees.
  int knownSpace(Value *v, SmallPtrSetImpl<Value *> &seen) {
    if (!seen.insert(v).second) return -2; // no say
    if (v->getType()->isPointerTy() && v->getType()->getPointerAddressSpace() != kGeneric) return v->getType()->getPointerAddressSpace();
    if (isa<ConstantPointerNull>(v) || isa<UndefValue>(v)) return -2;
    if (auto *o = dyn_cast<Operator>(v)) {
      if (o->getOpcode() == Instruction::AddrSpaceCast || o->getOpcode() == Instruction::BitCast || o->getOpcode() == Instruction::GetElementPtr)
        return knownSpace(o->getOperand(0), seen);
    }
    auto merge = [&](auto values) {
      int r = -2;
      for (Value *x : values) {
        int s = knownSpace(x, seen);
        if (s == -1 || (r >= 0 && s >= 0 && s != r)) return -1;
        if (s >= 0) r = s;
      }
      return r;
    };
    if (auto *p = dyn_cast<PHINode>(v)) return merge(p->incoming_values());
    if (auto *s = dyn_cast<SelectInst>(v)) return merge(SmallVector<Value *, 2>{s->getTrueValue(), s->getFalseValue()});
    return -1;
  }

  bool usesGeneric(Type *t) {
    if (auto *p = dyn_cast<PointerType>(t)) return p->getAddressSpace() == kGeneric;
    return any_of(t->subtypes(), [&](Type *s) { return usesGeneric(s); });
  }

  // Whether a value is a generic pointer or a constant computed from one, at any depth.
  bool mentionsGeneric(Value *v) {
    if (usesGeneric(v->getType())) return true;
    auto *ce = dyn_cast<ConstantExpr>(v);
    return ce && any_of(ce->operands(), [&](Use &u) { return mentionsGeneric(u); });
  }

  // The same type with global pointers in place of generic ones.
  Type *map(Type *t) {
    if (!usesGeneric(t)) return t;
    if (auto it = mapped.find(t); it != mapped.end()) return it->second;
    Type *r = t;
    if (t->isPointerTy()) r = PointerType::get(C, kDevice);
    else if (auto *v = dyn_cast<VectorType>(t)) r = VectorType::get(map(v->getElementType()), v->getElementCount());
    else if (auto *a = dyn_cast<ArrayType>(t)) r = ArrayType::get(map(a->getElementType()), a->getNumElements());
    else if (auto *s = dyn_cast<StructType>(t)) {
      SmallVector<Type *, 8> fields;
      for (Type *e : s->elements()) fields.push_back(map(e));
      if (s->isLiteral()) r = StructType::get(C, fields, s->isPacked());
      else r = StructType::create(C, fields, (s->getName() + ".mcl").str(), s->isPacked());
    } else if (auto *f = dyn_cast<FunctionType>(t)) {
      SmallVector<Type *, 8> ps;
      for (Type *p : f->params()) ps.push_back(map(p));
      r = FunctionType::get(map(f->getReturnType()), ps, f->isVarArg());
    }
    return mapped[t] = r;
  }

  Value *address(IRBuilder<> &b, Value *generic) { return b.CreateAnd(b.CreatePtrToInt(generic, I64), kAddressMask); }
  Value *tag(IRBuilder<> &b, Value *generic) { return b.CreateLShr(b.CreatePtrToInt(generic, I64), kTagShift); }

  // An access through a generic pointer, as one access for each address space.
  bool split(Instruction *i, unsigned operand) {
    Value *p = i->getOperand(operand);
    BasicBlock *head = i->getParent();
    BasicBlock *tail = SplitBlock(head, i);
    head->getTerminator()->eraseFromParent();
    IRBuilder<> b(head);
    Value *t = tag(b, p);
    PHINode *result = nullptr;
    if (!i->getType()->isVoidTy()) {
      IRBuilder<> tb(&tail->front());
      result = tb.CreatePHI(i->getType(), 3);
    }
    SwitchInst *sw = nullptr;
    std::vector<Instruction *> more;
    for (unsigned space : kSpaces) {
      auto *bb = BasicBlock::Create(C, "", head->getParent(), tail);
      if (!sw) sw = b.CreateSwitch(t, bb, 2);
      else sw->addCase(b.getInt64(tagOf(space)), bb);
      IRBuilder<> sb(bb);
      Value *q = sb.CreateIntToPtr(address(sb, p), PointerType::get(C, space));
      Instruction *n = i->clone();
      sb.Insert(n);
      n->setOperand(operand, q);
      if (auto *mi = dyn_cast<MemIntrinsic>(n)) { // the declaration names the pointer types
        Instruction *r;
        if (auto *mt = dyn_cast<MemTransferInst>(mi))
          r = isa<MemMoveInst>(mt) ? sb.CreateMemMove(mt->getRawDest(), mt->getDestAlign(), mt->getRawSource(), mt->getSourceAlign(), mt->getLength(), mt->isVolatile())
                                   : sb.CreateMemCpy(mt->getRawDest(), mt->getDestAlign(), mt->getRawSource(), mt->getSourceAlign(), mt->getLength(), mt->isVolatile());
        else {
          auto *ms = cast<MemSetInst>(mi);
          r = sb.CreateMemSet(ms->getRawDest(), ms->getValue(), ms->getLength(), ms->getDestAlign(), ms->isVolatile());
        }
        n->eraseFromParent();
        n = r;
      } else if (space == kPrivate && (isa<AtomicRMWInst>(n) || isa<AtomicCmpXchgInst>(n))) { // a work-item's own memory needs no atomics
        Value *r;
        if (auto *rmw = dyn_cast<AtomicRMWInst>(n)) {
          Value *old = sb.CreateLoad(rmw->getType(), q, rmw->isVolatile());
          sb.CreateStore(buildAtomicRMWValue(rmw->getOperation(), sb, old, rmw->getValOperand()), q, rmw->isVolatile());
          r = old;
        } else {
          auto *x = cast<AtomicCmpXchgInst>(n);
          Value *old = sb.CreateLoad(x->getNewValOperand()->getType(), q, x->isVolatile());
          Value *same = sb.CreateICmpEQ(old, x->getCompareOperand());
          sb.CreateStore(sb.CreateSelect(same, x->getNewValOperand(), old), q, x->isVolatile());
          r = sb.CreateInsertValue(sb.CreateInsertValue(PoisonValue::get(x->getType()), old, 0), same, 1);
        }
        n->eraseFromParent();
        n = nullptr;
        if (result) result->addIncoming(r, bb);
      }
      if (n && result) result->addIncoming(n, bb);
      sb.CreateBr(tail);
      if (n) more.push_back(n);
    }
    if (result) i->replaceAllUsesWith(result);
    i->eraseFromParent();
    for (Instruction *n : more)
      if (n->getParent() && !lower(n)) return false;
    return true;
  }

  // Rewrites one instruction that uses a generic pointer. False on failure.
  bool lower(Instruction *i) {
    if (auto *c = dyn_cast<AddrSpaceCastInst>(i)) {
      unsigned from = c->getSrcAddressSpace(), to = c->getDestAddressSpace();
      IRBuilder<> b(c);
      Value *r;
      if (to == kGeneric && from != kGeneric) {
        Value *v = b.CreatePtrToInt(c->getOperand(0), I64);
        if (uint64_t t = tagOf(from)) v = b.CreateOr(v, t << kTagShift);
        r = b.CreateIntToPtr(v, c->getType());
      } else if (from == kGeneric && to != kGeneric) {
        r = b.CreateIntToPtr(address(b, c->getOperand(0)), c->getType());
      } else {
        return true;
      }
      c->replaceAllUsesWith(r);
      c->eraseFromParent();
      return true;
    }
    if (auto *call = dyn_cast<CallInst>(i); call && call->getCalledFunction() && call->getCalledFunction()->getName() == "mcl.space") {
      IRBuilder<> b(call);
      Value *t = tag(b, call->getArgOperand(0));
      Value *s = b.CreateSelect(b.CreateICmpEQ(t, b.getInt64(1)), b.getInt32(kThreadgroup),
                                b.CreateSelect(b.CreateICmpEQ(t, b.getInt64(2)), b.getInt32(kPrivate), b.getInt32(kDevice)));
      call->replaceAllUsesWith(s);
      call->eraseFromParent();
      return true;
    }
    unsigned operand = ~0u;
    if (auto *l = dyn_cast<LoadInst>(i)) operand = l->getPointerOperandIndex();
    else if (auto *s = dyn_cast<StoreInst>(i)) operand = s->getPointerOperandIndex();
    else if (auto *r = dyn_cast<AtomicRMWInst>(i)) operand = r->getPointerOperandIndex();
    else if (auto *x = dyn_cast<AtomicCmpXchgInst>(i)) operand = x->getPointerOperandIndex();
    else if (auto *mi = dyn_cast<MemIntrinsic>(i)) {
      if (mi->getRawDest()->getType()->getPointerAddressSpace() == kGeneric) operand = 0;
      else if (auto *mt = dyn_cast<MemTransferInst>(mi); mt && mt->getRawSource()->getType()->getPointerAddressSpace() == kGeneric) operand = 1;
    } else if (auto *ii = dyn_cast<IntrinsicInst>(i); ii && ii->isLifetimeStartOrEnd()) {
      if (pointerSpace(ii->getArgOperand(ii->arg_size() - 1)->getType()) == kGeneric) return ii->eraseFromParent(), true;
    } else if (auto *cb = dyn_cast<CallBase>(i)) {
      for (Value *a : cb->args())
        if (pointerSpace(a->getType()) == kGeneric && !isa<Constant>(a)) {
          Function *f = cb->getCalledFunction();
          why = "a generic pointer is passed to '" + (f ? demangle(f->getName().str()) : std::string("a function pointer")) + "'";
          return false;
        }
    }
    if (operand != ~0u && pointerSpace(i->getOperand(operand)->getType()) == kGeneric) return split(i, operand);
    return true;
  }

  static unsigned pointerSpace(Type *t) { return t->isPointerTy() ? t->getPointerAddressSpace() : ~0u; }

  // Generic values become global pointers: the tagged values themselves.
  bool retype(Function &f) {
    for (Instruction &i : instructions(f)) {
      for (Use &u : i.operands()) {
        auto *k = dyn_cast<Constant>(u.get());
        if (!k || isa<GlobalValue>(k) || !usesGeneric(k->getType())) continue;
        Type *t = map(k->getType());
        if (isa<PoisonValue>(k)) u.set(PoisonValue::get(t));
        else if (isa<UndefValue>(k)) u.set(UndefValue::get(t));
        else if (k->isNullValue()) u.set(Constant::getNullValue(t));
        else if (auto *ce = dyn_cast<ConstantExpr>(k)) { // such as a tagged address that folded
          Instruction *n = ce->getAsInstruction();
          auto *phi = dyn_cast<PHINode>(&i);
          n->insertBefore(phi ? phi->getIncomingBlock(u)->getTerminator()->getIterator() : i.getIterator());
          n->mutateType(t);
          u.set(n);
        } else return why = "unsupported generic pointer constant", false;
      }
      if (auto *a = dyn_cast<AllocaInst>(&i)) a->setAllocatedType(map(a->getAllocatedType()));
      if (auto *g = dyn_cast<GetElementPtrInst>(&i)) {
        g->setSourceElementType(map(g->getSourceElementType()));
        g->setResultElementType(map(g->getResultElementType()));
      }
      if (auto *cb = dyn_cast<CallBase>(&i)) cb->mutateFunctionType(cast<FunctionType>(map(cb->getFunctionType())));
      if (usesGeneric(i.getType())) i.mutateType(map(i.getType()));
    }
    return true;
  }

  bool run() {
    // Where the address space is known after all, the question answers itself.
    if (Function *q = M.getFunction("mcl.space")) {
      for (User *u : make_early_inc_range(q->users())) {
        auto *call = dyn_cast<CallInst>(u);
        if (!call) continue;
        SmallPtrSet<Value *, 8> seen;
        int s = knownSpace(call->getArgOperand(0), seen);
        if (s == -2) s = kDevice; // only null
        if (s < 0) continue;
        call->replaceAllUsesWith(ConstantInt::get(call->getType(), s));
        call->eraseFromParent();
      }
      for (Function &f : M)
        if (!f.isDeclaration()) {
          for (BasicBlock &bb : f) ConstantFoldTerminator(&bb, true);
          removeUnreachableBlocks(f);
        }
    }
    bool any = false;
    for (Function &f : M) {
      if (f.isDeclaration()) continue;
      for (Instruction &i : instructions(f))
        if (usesGeneric(i.getType()) || any_of(i.operands(), [&](Use &u) { return mentionsGeneric(u); })) any = true;
    }
    if (!any) return true;
    for (Function &f : M) {
      if (f.isDeclaration()) continue;
      if (any_of(f.args(), [&](Argument &a) { return usesGeneric(a.getType()); }) || usesGeneric(f.getReturnType()))
        return why = "function '" + demangle(f.getName().str()) + "' takes or returns a generic pointer and cannot be inlined", false;
      // Constant expressions become instructions, so that they can be rewritten.
      for (bool more = true; more;) {
        more = false;
        for (Instruction &i : instructions(f))
          for (Use &u : i.operands())
            if (auto *ce = dyn_cast<ConstantExpr>(u.get()); ce && mentionsGeneric(ce)) {
              Instruction *n = ce->getAsInstruction();
              n->insertBefore(isa<PHINode>(i) ? cast<PHINode>(i).getIncomingBlock(u)->getTerminator()->getIterator() : i.getIterator());
              u.set(n);
              more = true;
            }
      }
      std::vector<Instruction *> work;
      for (Instruction &i : instructions(f)) work.push_back(&i);
      for (Instruction *i : work)
        if (!lower(i)) return false;
      if (!retype(f)) return false;
    }
    if (Function *q = M.getFunction("mcl.space"); q && q->use_empty()) q->eraseFromParent();
    return true;
  }
};

} // namespace

bool lowerGeneric(Module &m, std::string &why) { return Generic(m, why).run(); }

} // namespace mcl
