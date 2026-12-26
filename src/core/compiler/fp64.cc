// Double precision, which Apple's GPUs do not have.
//
// Every operation on doubles becomes a call of a function of the kernel library
// (kernellib/softfloat.cl) that does it on their bits, as integers. This runs as the library is
// linked, round after round, so that the library's own double functions (libclc's) are done
// too, and the functions they call are linked in turn.
//
// After inlining, LLVM can make fneg, fabs, copysign and comparisons of the bit operations that
// do them here: lateDouble does those again, in place. Metal's compiler takes doubles in loads,
// stores, arguments and bitcasts, but fails on selects, phis and constants of them, so
// lateDouble then moves doubles within functions as their bits.
#include "air_private.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/ADT/PostOrderIterator.h"
#include <functional>
#include <map>
#include <set>

using namespace llvm;

namespace mcl {

namespace {

constexpr uint64_t kSign = 0x8000000000000000ull;

class Soft {
public:
  Soft(Module &m, bool late) : M(m), C(m.getContext()), late(late), D(Type::getDoubleTy(C)), I64(Type::getInt64Ty(C)), I32(Type::getInt32Ty(C)) {}

  bool run(std::string &why) {
    std::vector<Instruction *> work;
    for (Function &f : M)
      for (Instruction &i : instructions(f))
        if (wanted(i)) work.push_back(&i);
    for (Instruction *i : work) {
      IRBuilder<> b(i);
      Value *r = lower(b, *i);
      if (!r) {
        std::string s;
        raw_string_ostream os(s);
        i->print(os);
        why = "double precision: unsupported operation:" + s;
        return false;
      }
      r->takeName(i);
      i->replaceAllUsesWith(r);
      i->eraseFromParent();
    }
    if (late)
      for (Function &f : M)
        if (!f.isDeclaration()) retype(f);
    return true;
  }

private:
  Module &M;
  LLVMContext &C;
  bool late;
  Type *D, *I64, *I32;

  static bool isD(Type *t) { return t->getScalarType()->isDoubleTy(); }

  // Metal's compiler fails on doubles that are not simply loaded and stored: selects, phis,
  // constants and casts of them. After everything else, function bodies move doubles as their
  // bits, with casts left only where a call or a return takes a double. Nothing optimizes
  // after this, which would make doubles of them again.
  void retype(Function &f) {
    std::map<Value *, Value *> to; // a double's bits
    std::vector<Instruction *> gone;
    std::vector<std::pair<PHINode *, PHINode *>> phis;
    std::set<Instruction *> made; // get()'s casts
    auto intType = [&](Type *t) { return t->getWithNewType(I64); };
    std::function<Value *(Value *)> get = [&](Value *v) -> Value * {
      if (auto i = to.find(v); i != to.end()) return i->second;
      Type *it = intType(v->getType());
      Value *r;
      if (auto *k = dyn_cast<Constant>(v)) {
        r = ConstantFoldCastOperand(Instruction::BitCast, k, it, M.getDataLayout());
        if (!r) r = ConstantExpr::getBitCast(k, it);
      } else if (auto *a = dyn_cast<Argument>(v)) {
        made.insert(cast<Instruction>(r = new BitCastInst(a, it, "", f.getEntryBlock().getFirstInsertionPt())));
      } else {
        auto *i = cast<Instruction>(v);
        made.insert(cast<Instruction>(r = new BitCastInst(i, it, "", isa<PHINode>(i) ? i->getParent()->getFirstInsertionPt() : std::next(i->getIterator()))));
      }
      return to[v] = r;
    };
    ReversePostOrderTraversal<Function *> rpo(&f);
    for (BasicBlock *bb : rpo)
      for (Instruction &i : *bb) {
        if (!isD(i.getType())) continue;
        Type *it = intType(i.getType());
        IRBuilder<> b(&i);
        Value *r = nullptr;
        if (auto *l = dyn_cast<LoadInst>(&i)) {
          auto *n = b.CreateAlignedLoad(it, l->getPointerOperand(), l->getAlign(), l->isVolatile());
          n->copyMetadata(*l);
          r = n;
        } else if (auto *p = dyn_cast<PHINode>(&i)) {
          auto *q = PHINode::Create(it, p->getNumIncomingValues(), "", p->getIterator());
          phis.push_back({p, q});
          r = q;
        } else if (auto *s = dyn_cast<SelectInst>(&i)) {
          r = b.CreateSelect(s->getCondition(), get(s->getTrueValue()), get(s->getFalseValue()));
        } else if (auto *e = dyn_cast<ExtractElementInst>(&i)) {
          r = b.CreateExtractElement(get(e->getVectorOperand()), e->getIndexOperand());
        } else if (auto *e = dyn_cast<InsertElementInst>(&i)) {
          r = b.CreateInsertElement(get(e->getOperand(0)), get(e->getOperand(1)), e->getOperand(2));
        } else if (auto *s = dyn_cast<ShuffleVectorInst>(&i)) {
          r = b.CreateShuffleVector(get(s->getOperand(0)), get(s->getOperand(1)), s->getShuffleMask());
        } else if (auto *c = dyn_cast<BitCastInst>(&i)) {
          Value *x = c->getOperand(0);
          r = x->getType() == it ? x : isD(x->getType()) ? get(x) : b.CreateBitCast(x, it);
        } else {
          continue; // calls and the like keep their doubles; get() casts them when used
        }
        r->takeName(&i);
        to[&i] = r;
        gone.push_back(&i);
      }
    for (auto [p, q] : phis)
      for (unsigned k = 0; k < p->getNumIncomingValues(); k++) q->addIncoming(get(p->getIncomingValue(k)), p->getIncomingBlock(k));
    std::set<Instruction *> dead(gone.begin(), gone.end());
    // What still takes doubles.
    for (BasicBlock &bb : f)
      for (Instruction &i : make_early_inc_range(bb)) {
        if (dead.count(&i)) continue;
        if (auto *s = dyn_cast<StoreInst>(&i); s && isD(s->getValueOperand()->getType())) {
          s->setOperand(0, get(s->getValueOperand()));
          continue;
        }
        if (made.count(&i)) continue;
        if (auto *c = dyn_cast<BitCastInst>(&i); c && isD(c->getOperand(0)->getType())) {
          Value *x = get(c->getOperand(0));
          if (x->getType() == c->getType()) c->replaceAllUsesWith(x), dead.insert(c), gone.push_back(c);
          else c->setOperand(0, x);
          continue;
        }
        for (Use &u : i.operands()) {
          Value *v = u.get();
          if (!isD(v->getType()) || isa<GlobalValue>(v) || (isa<Constant>(v) && !isa<ConstantFP, ConstantDataVector, ConstantVector>(v))) continue;
          if (!isa<Constant>(v) && !to.count(v)) continue; // a call's double, as it was
          if (isa<IntrinsicInst>(i) && cast<IntrinsicInst>(i).isAssumeLikeIntrinsic()) continue;
          Instruction *at = &i;
          if (auto *phi = dyn_cast<PHINode>(&i)) at = phi->getIncomingBlock(u)->getTerminator();
          auto *back = new BitCastInst(get(v), v->getType(), "", at->getIterator());
          made.insert(back);
          u.set(back);
        }
      }
    for (Instruction *i : gone) i->replaceAllUsesWith(PoisonValue::get(i->getType()));
    for (Instruction *i : gone) i->eraseFromParent();
  }

  bool wanted(Instruction &i) {
    if (isa<UnaryOperator>(i) || isa<BinaryOperator>(i)) return isD(i.getType());
    if (isa<FCmpInst>(i)) return isD(i.getOperand(0)->getType());
    if (isa<FPExtInst, FPTruncInst, SIToFPInst, UIToFPInst, FPToSIInst, FPToUIInst>(i))
      return isD(i.getType()) || isD(i.getOperand(0)->getType());
    if (auto *c = dyn_cast<IntrinsicInst>(&i)) {
      if (isD(c->getType())) return true;
      for (Value *a : c->args())
        if (isD(a->getType())) return !isa<MemIntrinsic>(c) && !c->isLifetimeStartOrEnd() && !c->isAssumeLikeIntrinsic();
    }
    return false;
  }

  // A library function on bits.
  Value *call(IRBuilder<> &b, StringRef name, Type *ret, ArrayRef<Value *> args) {
    SmallVector<Type *, 3> ts;
    for (Value *a : args) ts.push_back(a->getType());
    FunctionCallee f = M.getOrInsertFunction(name, FunctionType::get(ret, ts, false));
    if (auto *fn = dyn_cast<Function>(f.getCallee())) {
      fn->setCallingConv(CallingConv::SPIR_FUNC);
      fn->setDoesNotThrow();
      fn->setDoesNotAccessMemory();
      fn->setWillReturn();
    }
    // The routines branch on their arguments, where hardware would not: an undefined lane of
    // a vector, harmless to hardware, would make the branch undefined behaviour, which the
    // optimizer may delete code for. Freezing makes it some value.
    SmallVector<Value *, 3> frozen;
    for (Value *a : args) frozen.push_back(isa<Constant>(a) && !isa<UndefValue>(a) && !cast<Constant>(a)->containsUndefOrPoisonElement() ? a : b.CreateFreeze(a));
    CallInst *c = b.CreateCall(f, frozen);
    c->setCallingConv(CallingConv::SPIR_FUNC);
    c->setDoesNotAccessMemory();
    return c;
  }
  Value *bits(IRBuilder<> &b, Value *v) { return b.CreateBitCast(v, I64); }
  Value *dbl(IRBuilder<> &b, Value *v) { return b.CreateBitCast(v, D); }
  Value *soft(IRBuilder<> &b, StringRef name, ArrayRef<Value *> ds) {
    SmallVector<Value *, 3> as;
    for (Value *d : ds) as.push_back(bits(b, d));
    return dbl(b, call(b, name, I64, as));
  }

  // Lane by lane, for vectors.
  Value *lanes(IRBuilder<> &b, Type *ret, ArrayRef<Value *> ops, function_ref<Value *(ArrayRef<Value *>)> one) {
    auto *vt = dyn_cast<FixedVectorType>(ret);
    for (Value *o : ops)
      if (!vt) vt = dyn_cast<FixedVectorType>(o->getType());
    if (!vt) return one(ops);
    Value *r = PoisonValue::get(ret);
    for (unsigned l = 0; l < vt->getNumElements(); l++) {
      SmallVector<Value *, 3> s;
      for (Value *o : ops) s.push_back(o->getType()->isVectorTy() ? b.CreateExtractElement(o, l) : o);
      Value *x = one(s);
      r = ret->isVectorTy() ? b.CreateInsertElement(r, x, l) : x;
    }
    return r;
  }

  // Inline, needing no library: the optimizer makes these of bit tests after the library is in.
  // 0: equal, 1: greater, 2: less, 3: unordered, as __mcl_dcmp.
  Value *compare(IRBuilder<> &b, Value *x, Value *y) {
    Value *a = bits(b, x), *c = bits(b, y), *inf = b.getInt64(0x7ff0000000000000ull);
    Value *am = b.CreateAnd(a, ~kSign), *cm = b.CreateAnd(c, ~kSign);
    Value *nan = b.CreateOr(b.CreateICmpUGT(am, inf), b.CreateICmpUGT(cm, inf));
    Value *zeros = b.CreateICmpEQ(b.CreateOr(am, cm), b.getInt64(0));
    // Ordered as signed integers: negatives by their magnitude, reversed.
    auto key = [&](Value *v, Value *m) { return b.CreateSelect(b.CreateICmpSLT(v, b.getInt64(0)), b.CreateNeg(m), m); };
    Value *ka = key(a, am), *kc = key(c, cm);
    Value *r = b.CreateSelect(b.CreateICmpSGT(ka, kc), b.getInt32(1), b.CreateSelect(b.CreateICmpSLT(ka, kc), b.getInt32(2), b.getInt32(0)));
    r = b.CreateSelect(zeros, b.getInt32(0), r);
    return b.CreateSelect(nan, b.getInt32(3), r);
  }
  // The bit of LLVM's FPClassTest that x has, as __mcl_dclass.
  Value *classify(IRBuilder<> &b, Value *x) {
    Value *v = bits(b, x), *a = b.CreateAnd(v, ~kSign), *neg = b.CreateICmpSLT(v, b.getInt64(0));
    auto pick = [&](int n, int p) { return b.CreateSelect(neg, b.getInt32(n), b.getInt32(p)); };
    Value *r = pick(3, 8);                                                                       // normal
    r = b.CreateSelect(b.CreateICmpULT(a, b.getInt64(0x0010000000000000ull)), pick(4, 7), r);    // subnormal
    r = b.CreateSelect(b.CreateICmpEQ(a, b.getInt64(0)), pick(5, 6), r);                         // zero
    r = b.CreateSelect(b.CreateICmpEQ(a, b.getInt64(0x7ff0000000000000ull)), pick(2, 9), r);     // infinity
    Value *quiet = b.CreateICmpNE(b.CreateAnd(a, b.getInt64(0x0008000000000000ull)), b.getInt64(0));
    return b.CreateSelect(b.CreateICmpUGT(a, b.getInt64(0x7ff0000000000000ull)), b.CreateSelect(quiet, b.getInt32(1), b.getInt32(0)), r);
  }

  Value *sign(IRBuilder<> &b, Value *x) { return b.CreateAnd(bits(b, x), kSign); }
  Value *magnitude(IRBuilder<> &b, Value *x) { return b.CreateAnd(bits(b, x), ~kSign); }

  Value *lower(IRBuilder<> &b, Instruction &i) {
    Type *t = i.getType();
    if (auto *u = dyn_cast<UnaryOperator>(&i)) {
      if (u->getOpcode() != Instruction::FNeg) return nullptr;
      return lanes(b, t, {u->getOperand(0)}, [&](ArrayRef<Value *> o) { return dbl(b, b.CreateXor(bits(b, o[0]), kSign)); });
    }
    if (auto *bo = dyn_cast<BinaryOperator>(&i)) {
      const char *name = nullptr;
      switch (bo->getOpcode()) {
      case Instruction::FAdd: name = "__mcl_dadd"; break;
      case Instruction::FSub: name = "__mcl_dsub"; break;
      case Instruction::FMul: name = "__mcl_dmul"; break;
      case Instruction::FDiv: name = "__mcl_ddiv"; break;
      case Instruction::FRem: name = "__mcl_drem"; break;
      default: return nullptr;
      }
      if (late) return nullptr;
      return lanes(b, t, {bo->getOperand(0), bo->getOperand(1)}, [&](ArrayRef<Value *> o) { return soft(b, name, o); });
    }
    if (auto *c = dyn_cast<FCmpInst>(&i)) {
      unsigned p = c->getPredicate(); // bits: equal, greater, less, unordered
      return lanes(b, t, {c->getOperand(0), c->getOperand(1)}, [&](ArrayRef<Value *> o) -> Value * {
        if (p == FCmpInst::FCMP_FALSE) return b.getFalse();
        if (p == FCmpInst::FCMP_TRUE) return b.getTrue();
        return b.CreateTrunc(b.CreateLShr(b.getInt32(p), compare(b, o[0], o[1])), b.getInt1Ty());
      });
    }
    if (late && !isa<IntrinsicInst>(i)) return nullptr;
    Value *x = i.getOperand(0);
    Type *from = x->getType()->getScalarType(), *to = t->getScalarType();
    if (isa<FPExtInst>(i))
      return lanes(b, t, {x}, [&](ArrayRef<Value *> o) {
        Value *f = from->isHalfTy() ? b.CreateFPExt(o[0], b.getFloatTy()) : o[0];
        return dbl(b, call(b, "__mcl_f2d", I64, {b.CreateBitCast(f, I32)}));
      });
    if (isa<FPTruncInst>(i))
      return lanes(b, t, {x}, [&](ArrayRef<Value *> o) -> Value * {
        if (to->isHalfTy()) return b.CreateBitCast(call(b, "__mcl_d2h", b.getInt16Ty(), {bits(b, o[0])}), to);
        return b.CreateBitCast(call(b, "__mcl_d2f", I32, {bits(b, o[0])}), to);
      });
    if (isa<SIToFPInst, UIToFPInst>(i)) {
      bool s = isa<SIToFPInst>(i);
      if (from->getIntegerBitWidth() > 64) return nullptr;
      return lanes(b, t, {x}, [&](ArrayRef<Value *> o) {
        Value *w = s ? b.CreateSExt(o[0], I64) : b.CreateZExt(o[0], I64);
        return dbl(b, call(b, s ? "__mcl_i2d" : "__mcl_u2d", I64, {w}));
      });
    }
    if (isa<FPToSIInst, FPToUIInst>(i)) {
      if (to->getIntegerBitWidth() > 64) return nullptr;
      bool s = isa<FPToSIInst>(i);
      return lanes(b, t, {x}, [&](ArrayRef<Value *> o) {
        return b.CreateTrunc(call(b, s ? "__mcl_d2i" : "__mcl_d2u", I64, {bits(b, o[0])}), to);
      });
    }
    if (auto *c = dyn_cast<IntrinsicInst>(&i)) return intrinsic(b, *c);
    return nullptr;
  }

  Value *intrinsic(IRBuilder<> &b, IntrinsicInst &c) {
    Type *t = c.getType();
    SmallVector<Value *, 3> args(c.args());
    auto each = [&](function_ref<Value *(ArrayRef<Value *>)> one) { return lanes(b, t, args, one); };
    auto library = [&](const char *name) -> Value * {
      if (late) return nullptr;
      return each([&](ArrayRef<Value *> o) { return soft(b, name, o); });
    };
    switch (c.getIntrinsicID()) {
    case Intrinsic::fabs: return each([&](ArrayRef<Value *> o) { return dbl(b, magnitude(b, o[0])); });
    case Intrinsic::copysign: return each([&](ArrayRef<Value *> o) { return dbl(b, b.CreateOr(magnitude(b, o[0]), sign(b, o[1]))); });
    case Intrinsic::canonicalize:
    case Intrinsic::arithmetic_fence: return args[0];
    case Intrinsic::fma:
    case Intrinsic::fmuladd: return library("__mcl_dfma");
    case Intrinsic::sqrt: return library("__mcl_dsqrt");
    case Intrinsic::floor: return library("__mcl_dfloor");
    case Intrinsic::ceil: return library("__mcl_dceil");
    case Intrinsic::trunc: return library("__mcl_dtrunc");
    case Intrinsic::round: return library("__mcl_dround");
    case Intrinsic::rint:
    case Intrinsic::nearbyint:
    case Intrinsic::roundeven: return library("__mcl_drint");
    case Intrinsic::minnum:
    case Intrinsic::minimumnum: return library("__mcl_dminnum");
    case Intrinsic::maxnum:
    case Intrinsic::maximumnum: return library("__mcl_dmaxnum");
    case Intrinsic::minimum: return library("__mcl_dminimum");
    case Intrinsic::maximum: return library("__mcl_dmaximum");
    case Intrinsic::ldexp:
      if (late) return nullptr;
      return each([&](ArrayRef<Value *> o) { return dbl(b, call(b, "__mcl_dldexp", I64, {bits(b, o[0]), b.CreateSExtOrTrunc(o[1], I32)})); });
    case Intrinsic::frexp: {
      if (late) return nullptr;
      auto *st = cast<StructType>(t);
      Type *mt = st->getElementType(0), *et = st->getElementType(1);
      Value *m = lanes(b, mt, {args[0]}, [&](ArrayRef<Value *> o) { return dbl(b, call(b, "__mcl_dfrexp_m", I64, {bits(b, o[0])})); });
      Value *e = lanes(b, et, {args[0]}, [&](ArrayRef<Value *> o) {
        return b.CreateSExtOrTrunc(call(b, "__mcl_dfrexp_e", I32, {bits(b, o[0])}), et->getScalarType());
      });
      return b.CreateInsertValue(b.CreateInsertValue(PoisonValue::get(st), m, 0), e, 1);
    }
    case Intrinsic::is_fpclass: {
      uint64_t mask = cast<ConstantInt>(args[1])->getZExtValue();
      return lanes(b, t, {args[0]}, [&](ArrayRef<Value *> o) {
        return b.CreateTrunc(b.CreateLShr(b.getInt32(mask), classify(b, o[0])), b.getInt1Ty());
      });
    }
    case Intrinsic::fptosi_sat:
    case Intrinsic::fptoui_sat: {
      if (late) return nullptr;
      bool s = c.getIntrinsicID() == Intrinsic::fptosi_sat;
      Type *to = t->getScalarType();
      unsigned w = to->getIntegerBitWidth();
      if (w > 64) return nullptr;
      return lanes(b, t, {args[0]}, [&](ArrayRef<Value *> o) {
        Value *v = call(b, s ? "__mcl_d2i" : "__mcl_d2u", I64, {bits(b, o[0])}); // saturated to 64 bits, NaN 0
        if (w < 64) {
          if (s) v = b.CreateBinaryIntrinsic(Intrinsic::smax, b.CreateBinaryIntrinsic(Intrinsic::smin, v, b.getInt64(APInt::getSignedMaxValue(w).getSExtValue())),
                                             b.getInt64(APInt::getSignedMinValue(w).getSExtValue()));
          else v = b.CreateBinaryIntrinsic(Intrinsic::umin, v, b.getInt64(APInt::getMaxValue(w).getZExtValue()));
        }
        return b.CreateTrunc(v, to);
      });
    }
    default: break;
    }
    // Math functions that LLVM has as intrinsics: OpenCL's, from the library.
    static const std::pair<Intrinsic::ID, const char *> kMath[] = {
        {Intrinsic::sin, "_Z3sind"},   {Intrinsic::cos, "_Z3cosd"},     {Intrinsic::tan, "_Z3tand"},     {Intrinsic::asin, "_Z4asind"},
        {Intrinsic::acos, "_Z4acosd"}, {Intrinsic::atan, "_Z4atand"},   {Intrinsic::sinh, "_Z4sinhd"},   {Intrinsic::cosh, "_Z4coshd"},
        {Intrinsic::tanh, "_Z4tanhd"}, {Intrinsic::exp, "_Z3expd"},     {Intrinsic::exp2, "_Z4exp2d"},   {Intrinsic::exp10, "_Z5exp10d"},
        {Intrinsic::log, "_Z3logd"},   {Intrinsic::log2, "_Z4log2d"},   {Intrinsic::log10, "_Z5log10d"}, {Intrinsic::pow, "_Z3powdd"},
        {Intrinsic::atan2, "_Z5atan2dd"}};
    for (auto [id, name] : kMath) {
      if (c.getIntrinsicID() != id) continue;
      if (late) return nullptr;
      return each([&](ArrayRef<Value *> o) {
        SmallVector<Type *, 2> ts(o.size(), D);
        FunctionCallee f = M.getOrInsertFunction(name, FunctionType::get(D, ts, false));
        if (auto *fn = dyn_cast<Function>(f.getCallee())) fn->setCallingConv(CallingConv::SPIR_FUNC);
        CallInst *r = b.CreateCall(f, o);
        r->setCallingConv(CallingConv::SPIR_FUNC);
        return r;
      });
    }
    return nullptr;
  }
};

} // namespace

bool softenDouble(Module &m, std::string &why) { return Soft(m, false).run(why); }
bool lateDouble(Module &m, std::string &why) { return Soft(m, true).run(why); }

static bool manyOf(const Type *t) { return isa<FixedVectorType>(t) && cast<FixedVectorType>(t)->getNumElements() > 2; }
// On an M1, Metal's compiler crashes on a freeze of these.
static bool wideLongs(const Type *t) { return manyOf(t) && t->getScalarType()->isIntegerTy(64); }

// What is left of doubles after lateDouble: functions that were not inlined pass and return them, and LLVM's optimizer
// freezes them, and the library has tables. On an M1, Metal's compiler crashes on kernels with these. Their bits go
// through instead. Vectors of more than two go through one by one, and come back in private memory, because it crashes on
// most functions that take and return those too.
void doublesAsBits(Module &m) {
  LLVMContext &c = m.getContext();
  auto as = [&](Type *t) { return t->getScalarType()->isDoubleTy() ? t->getWithNewType(Type::getInt64Ty(c)) : t; };
  auto recast = [](Instruction *before, Value *v, Type *t) -> Value * {
    if (v->getType() == t) return v;
    if (auto *b = dyn_cast<BitCastInst>(v); b && b->getOperand(0)->getType() == t) return b->getOperand(0);
    return CastInst::Create(Instruction::BitCast, v, t, "", before->getIterator());
  };
  for (Function &f : make_early_inc_range(m)) {
    if (f.isDeclaration() || !f.hasLocalLinkage()) continue;
    // A wide vector is as many parameters as it has elements, and a wide result is a pointer to it. Other vectors of
    // more than two in these functions go through the same way.
    Type *result = as(f.getReturnType());
    bool by_pointer = wideLongs(result);
    AttributeList of = f.getAttributes();
    SmallVector<Type *, 16> params;
    SmallVector<AttributeSet, 16> sets;
    bool same = result == f.getReturnType() && !by_pointer;
    for (Argument &a : f.args()) {
      Type *t = as(a.getType());
      bool wide = manyOf(t);
      same &= t == a.getType() && !wideLongs(t);
      params.append(wide ? cast<FixedVectorType>(t)->getNumElements() : 1, wide ? t->getScalarType() : t);
      // An attribute of a double can be one that an integer must not have.
      sets.resize(params.size(), t == a.getType() && !wide ? of.getParamAttrs(a.getArgNo()) : AttributeSet());
    }
    if (same || !all_of(f.users(), [&](User *u) { return isa<CallInst>(u) && cast<CallInst>(u)->getCalledFunction() == &f; })) continue;
    if (by_pointer) params.push_back(PointerType::get(c, 0)), sets.push_back(AttributeSet());
    auto *type = FunctionType::get(by_pointer ? Type::getVoidTy(c) : result, params, false);
    Function *n = Function::Create(type, f.getLinkage(), f.getAddressSpace(), "", &m);
    n->takeName(&f);
    n->setCallingConv(f.getCallingConv());
    n->setAttributes(AttributeList::get(c, of.getFnAttrs(), result == f.getReturnType() && !by_pointer ? of.getRetAttrs() : AttributeSet(), sets));
    if (by_pointer) {
      n->setMemoryEffects(n->getMemoryEffects() | MemoryEffects::argMemOnly(ModRefInfo::Mod));
      n->removeFnAttr(Attribute::Speculatable);
    }
    n->splice(n->end(), &f);
    Instruction *first = &*n->getEntryBlock().getFirstInsertionPt();
    unsigned at = 0;
    for (Argument &a : f.args()) {
      Type *t = as(a.getType());
      Value *v;
      if (manyOf(t)) {
        v = PoisonValue::get(t);
        IRBuilder<> b(first);
        for (unsigned k = 0; k < cast<FixedVectorType>(t)->getNumElements(); k++) v = b.CreateInsertElement(v, n->getArg(at++), k);
      } else {
        v = n->getArg(at++);
        v->takeName(&a);
      }
      a.replaceAllUsesWith(recast(first, v, a.getType()));
    }
    for (BasicBlock &b : *n)
      if (auto *r = dyn_cast<ReturnInst>(b.getTerminator()); r && r->getReturnValue()) {
        Value *v = recast(r, r->getReturnValue(), result);
        if (!by_pointer) {
          r->setOperand(0, v);
          continue;
        }
        IRBuilder<> ir(r);
        for (unsigned k = 0; k < cast<FixedVectorType>(result)->getNumElements(); k++)
          ir.CreateStore(ir.CreateExtractElement(v, k), ir.CreateConstInBoundsGEP1_64(ir.getInt64Ty(), n->getArg(at), k));
        ir.CreateRetVoid();
        r->eraseFromParent();
      }
    for (User *u : make_early_inc_range(f.users())) {
      auto *call = cast<CallInst>(u);
      IRBuilder<> b(call);
      SmallVector<Value *, 16> args;
      for (Value *a : call->args()) {
        Type *t = as(a->getType());
        Value *v = recast(call, a, t);
        if (!manyOf(t)) args.push_back(v);
        else
          for (unsigned k = 0; k < cast<FixedVectorType>(t)->getNumElements(); k++) args.push_back(b.CreateExtractElement(v, k));
      }
      if (by_pointer) {
        IRBuilder<> e(&*call->getFunction()->getEntryBlock().getFirstInsertionPt());
        args.push_back(e.CreateAlloca(ArrayType::get(e.getInt64Ty(), cast<FixedVectorType>(result)->getNumElements())));
      }
      CallInst *r = b.CreateCall(type, n, args);
      r->setCallingConv(call->getCallingConv());
      Value *v = r;
      if (by_pointer) {
        v = PoisonValue::get(result);
        for (unsigned k = 0; k < cast<FixedVectorType>(result)->getNumElements(); k++)
          v = b.CreateInsertElement(v, b.CreateLoad(b.getInt64Ty(), b.CreateConstInBoundsGEP1_64(b.getInt64Ty(), args.back(), k)), k);
      }
      if (!call->use_empty()) call->replaceAllUsesWith(recast(call, v, call->getType()));
      call->eraseFromParent();
    }
    f.eraseFromParent();
  }
  for (Function &f : m)
    for (Instruction &i : make_early_inc_range(instructions(f))) {
      auto *z = dyn_cast<FreezeInst>(&i);
      if (!z) continue;
      Type *t = as(z->getType());
      if (t == z->getType()) continue;
      Value *bits = IRBuilder<>(z).CreateFreeze(recast(z, z->getOperand(0), t));
      for (User *u : make_early_inc_range(z->users())) // most take the bits
        if (u->getType() == bits->getType() && isa<BitCastInst>(u)) u->replaceAllUsesWith(bits);
      if (!z->use_empty()) z->replaceAllUsesWith(recast(z, bits, z->getType()));
      z->eraseFromParent();
    }
  for (Function &f : m)
    for (Instruction &i : instructions(f)) // there and back
      if (auto *b = isa<BitCastInst>(i) ? dyn_cast<BitCastInst>(i.getOperand(0)) : nullptr; b && b->getOperand(0)->getType() == i.getType())
        i.replaceAllUsesWith(b->getOperand(0));
  for (GlobalVariable &g : make_early_inc_range(m.globals())) {
    auto *table = g.hasInitializer() ? dyn_cast<ConstantDataArray>(g.getInitializer()) : nullptr;
    if (!table || !table->getElementType()->isDoubleTy() || !g.hasLocalLinkage()) continue;
    SmallVector<uint64_t, 64> words;
    for (unsigned i = 0; i < table->getNumElements(); i++) words.push_back(table->getElementAsAPFloat(i).bitcastToAPInt().getZExtValue());
    Constant *w = ConstantDataArray::get(c, words);
    auto *n = new GlobalVariable(m, w->getType(), g.isConstant(), g.getLinkage(), w, "", &g, g.getThreadLocalMode(), g.getAddressSpace());
    n->copyAttributesFrom(&g);
    n->takeName(&g);
    g.replaceAllUsesWith(n);
    g.eraseFromParent();
  }
}

// On an M1, Metal's compiler also crashes on a freeze of a vector of booleans, or of three or more 64-bit integers. Doing
// these one by one is not enough: its optimizer moves a freeze up to what the value was taken from, such as a load or a
// value of a loop. So functions with a freeze and such vectors have to do without vectors.
bool freezesWide(const Function &f) {
  auto wide = [](const Type *t) { return wideLongs(t) || (t->isVectorTy() && t->isIntOrIntVectorTy(1)); };
  bool freezes = false, vectors = false;
  for (const Instruction &i : instructions(f)) {
    freezes |= isa<FreezeInst>(i);
    vectors |= wide(i.getType()) || any_of(i.operands(), [&](const Use &u) { return wide(u->getType()); });
  }
  return freezes && vectors;
}

} // namespace mcl
