// Cooperative matrices (SPV_KHR_cooperative_matrix), on Metal's 8x8 SIMD-group matrices.
//
// A matrix is made of 8x8 tiles, row by row, and each of the 32 lanes of a SIMD group holds two
// neighbouring elements of every tile, in the places where the AIR functions expect them. So a
// matrix becomes an array of rows * columns / 32 elements, and what is done to each element
// alone needs no other lane. The translator has made a target type of every matrix type, and
// calls of __spirv_* functions of everything that is done with one.
#include "air_private.h"
#include "internal.h"
#define SPV_ENABLE_UTILITY_CODE
#include "spirv.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include <map>
#include <optional>

using namespace llvm;

namespace mcl {
namespace {

constexpr unsigned kTile = 8, kLanes = 32, kPart = kTile * kTile / kLanes; // elements of a tile per lane

constexpr StringLiteral kElement = "__mcl_matrix.";

struct Matrix {
  Type *type;
  unsigned rows, columns;
  unsigned tiles() const { return rows / kTile * (columns / kTile); }
  unsigned length() const { return tiles() * kPart; }
  ArrayType *array() const { return ArrayType::get(type, length()); }
};

std::optional<Matrix> matrixOf(Type *t) {
  auto *e = dyn_cast<TargetExtType>(t);
  if (!e || e->getName() != "spirv.CooperativeMatrixKHR") return {};
  return Matrix{e->getTypeParameter(0), e->getIntParameter(1), e->getIntParameter(2)};
}

// A call of one of the translator's functions, read before the types are replaced.
struct Operation {
  CallInst *call;
  StringRef name;
  std::optional<Matrix> result;
  SmallVector<std::optional<Matrix>, 4> args;
  std::string pointee; // the mangled type that the pointer points to
  unsigned index = 0;  // of the element, for extract and insert
};

class Matrices {
public:
  Matrices(Module &m, std::string &why) : M(m), C(m.getContext()), why(why) {}

  bool run() {
    SmallVector<Function *, 16> declared;
    for (Function &f : make_early_inc_range(M)) {
      if (!f.isDeclaration()) continue;
      if (!f.getName().contains("spirv.CooperativeMatrix") && !f.getName().contains("__spirv_CooperativeMatrix") && !uses(f.getFunctionType())) continue;
      declared.push_back(&f);
      for (User *u : f.users()) {
        auto *c = dyn_cast<CallInst>(u);
        if (!c || c->getCalledOperand() != &f) return fail("a function on matrices is not called directly");
        if (!read(c, f.getName())) return false;
      }
    }
    if (declared.empty() && none_of(M, [&](Function &f) { return usesMatrices(f); })) return true;
    for (GlobalVariable &g : M.globals())
      if (uses(g.getValueType())) return fail("a variable at program scope holds a matrix");
    for (auto &[from, to] : types)
      if (auto m = matrixOf(from); m && (m->rows % kTile || m->columns % kTile || !m->length())) return fail("unsupported size of a cooperative matrix");
    if (!replaceTypes()) return false;
    for (Operation &o : operations) {
      IRBuilder<> b(o.call);
      Value *v = expand(b, o);
      if (!v && !o.call->getType()->isVoidTy()) return why.empty() ? fail("unsupported operation on a cooperative matrix: " + o.name) : false;
      if (!why.empty()) return false;
      if (v) o.call->replaceAllUsesWith(v);
      o.call->eraseFromParent();
    }
    for (Function *f : declared) f->eraseFromParent();
    return true;
  }

private:
  Module &M;
  LLVMContext &C;
  std::string &why;
  std::map<Type *, Type *> types;
  std::vector<Operation> operations;
  Type *I32 = Type::getInt32Ty(C), *I64 = Type::getInt64Ty(C), *F32 = Type::getFloatTy(C);

  bool fail(const Twine &s) { return why = s.str(), false; }

  // --- Types ---------------------------------------------------------------------------

  Type *map(Type *t) {
    if (auto i = types.find(t); i != types.end()) return i->second;
    Type *r = t;
    if (auto m = matrixOf(t)) r = m->array();
    else if (auto *a = dyn_cast<ArrayType>(t)) r = ArrayType::get(map(a->getElementType()), a->getNumElements());
    else if (auto *s = dyn_cast<StructType>(t); s && !s->isOpaque()) {
      SmallVector<Type *, 8> e;
      for (Type *x : s->elements()) e.push_back(map(x));
      if (ArrayRef<Type *>(e) != s->elements()) r = s->isLiteral() ? StructType::get(C, e, s->isPacked()) : StructType::create(C, e, "", s->isPacked());
    } else if (auto *f = dyn_cast<FunctionType>(t)) {
      SmallVector<Type *, 8> e;
      for (Type *x : f->params()) e.push_back(map(x));
      r = FunctionType::get(map(f->getReturnType()), e, f->isVarArg());
    }
    return types[t] = r;
  }
  bool uses(Type *t) { return map(t) != t; }

  bool usesMatrices(Function &f) {
    bool r = uses(f.getFunctionType());
    for (Instruction &i : instructions(f)) {
      r |= uses(i.getType());
      if (auto *a = dyn_cast<AllocaInst>(&i)) r |= uses(a->getAllocatedType());
    }
    return r;
  }

  Constant *constant(Constant *k) {
    Type *t = map(k->getType());
    if (t == k->getType()) return k;
    if (isa<PoisonValue>(k)) return PoisonValue::get(t);
    if (isa<UndefValue>(k)) return UndefValue::get(t);
    if (k->isNullValue() || matrixOf(k->getType())) return Constant::getNullValue(t);
    SmallVector<Constant *, 8> e;
    for (Use &u : k->operands()) e.push_back(constant(cast<Constant>(u.get())));
    if (auto *a = dyn_cast<ArrayType>(t)) return ConstantArray::get(a, e);
    return ConstantStruct::get(cast<StructType>(t), e);
  }

  bool replaceTypes() {
    for (Function &f : make_early_inc_range(M)) {
      if (f.isDeclaration()) continue;
      for (Instruction &i : instructions(f)) {
        for (Use &u : i.operands())
          if (auto *k = dyn_cast<Constant>(u.get()); k && !isa<GlobalValue>(k)) u.set(constant(k));
        i.mutateType(map(i.getType()));
        if (auto *a = dyn_cast<AllocaInst>(&i)) a->setAllocatedType(map(a->getAllocatedType()));
        if (auto *g = dyn_cast<GetElementPtrInst>(&i)) {
          g->setSourceElementType(map(g->getSourceElementType()));
          SmallVector<Value *, 4> at(g->indices());
          g->setResultElementType(GetElementPtrInst::getIndexedType(g->getSourceElementType(), at));
          if (!g->getResultElementType()) return fail("an index into a matrix that it does not have");
        }
        if (auto *c = dyn_cast<CallBase>(&i)) c->mutateFunctionType(cast<FunctionType>(map(c->getFunctionType())));
      }
      auto *t = cast<FunctionType>(map(f.getFunctionType()));
      if (t == f.getFunctionType()) continue;
      Function *n = Function::Create(t, f.getLinkage(), f.getAddressSpace(), "", &M);
      n->copyAttributesFrom(&f);
      n->copyMetadata(&f, 0);
      n->takeName(&f);
      n->splice(n->begin(), &f);
      for (auto [from, to] : zip(f.args(), n->args())) {
        from.mutateType(to.getType());
        from.replaceAllUsesWith(&to);
        to.takeName(&from);
      }
      f.replaceAllUsesWith(n);
      f.eraseFromParent();
    }
    return true;
  }

  // --- The translator's functions ------------------------------------------------------

  // Reads _Z<length>__spirv_<name>[_R<result type>]<parameter types>.
  bool read(CallInst *c, StringRef n) {
    Operation o{c, n, matrixOf(c->getType()), {}, "", 0};
    for (Value *a : c->args()) o.args.push_back(matrixOf(a->getType()));
    StringRef all = n, id = n, rest;
    if (id.consume_front(kElement)) { // from expandElements()
      o.name = id.take_until([](char c) { return c == '.'; });
      if (id.drop_front(o.name.size() + 1).consumeInteger(10, o.index)) return fail("unknown function on matrices: " + all);
      operations.push_back(std::move(o));
      return true;
    }
    if (n.consume_front("_Z")) {
      size_t length = 0;
      if (n.consumeInteger(10, length) || length > n.size()) return fail("unknown function on matrices: " + all);
      id = n.take_front(length), rest = n.drop_front(length);
    }
    if (!id.consume_front("__spirv_")) return fail("unknown function on matrices: " + all);
    o.name = id.take_front(id.find("_R"));
    // What the pointer that is not to a matrix points to.
    auto skipQualifiers = [](StringRef &s) {
      if (s.size() > 4 && s.starts_with("U3AS")) s = s.drop_front(5);
      while (!s.empty() && (s.front() == 'K' || s.front() == 'V')) s = s.drop_front();
    };
    if (o.name == "CooperativeMatrixLoadKHR" || o.name == "CooperativeMatrixStoreKHR") {
      if (!rest.consume_front("P")) return fail("unknown pointer to a matrix: " + all);
      skipQualifiers(rest);
      o.pointee = rest.str();
    } else if (o.name.contains("AccessChain")) {
      size_t at = all.find("__spirv_CooperativeMatrixKHR__");
      if (at == StringRef::npos) return fail("unknown pointer to a matrix: " + all);
      o.pointee = all.drop_front(at + strlen("__spirv_CooperativeMatrixKHR__")).split('_').first.str();
    }
    operations.push_back(std::move(o));
    return true;
  }

  // The size of a mangled scalar or vector, or 0.
  static unsigned sizeOf(StringRef t) {
    unsigned n = 1;
    if (t.consume_front("Dv")) {
      if (t.consumeInteger(10, n) || !t.consume_front("_")) return 0;
      if (n == 3) n = 4;
    }
    if (t.starts_with("Dh") || t.starts_with("DF16")) return 2 * n;
    switch (t.empty() ? 0 : t.front()) {
    case 'a': case 'c': case 'h': case 'b': return n;
    case 's': case 't': return 2 * n;
    case 'i': case 'j': case 'f': return 4 * n;
    case 'l': case 'm': case 'd': return 8 * n;
    }
    return 0;
  }
  Type *named(StringRef n) {
    n.consume_front("u");
    if (n == "char") return Type::getInt8Ty(C);
    if (n == "short") return Type::getInt16Ty(C);
    if (n == "int") return I32;
    if (n == "long") return I64;
    if (n == "half") return Type::getHalfTy(C);
    if (n == "float") return F32;
    if (n == "double") return Type::getDoubleTy(C);
    return nullptr;
  }

  template <class F> Value *each(IRBuilder<> &b, const Matrix &m, F element) {
    Value *r = PoisonValue::get(m.array());
    for (unsigned i = 0; i < m.length(); i++) r = b.CreateInsertValue(r, element(i), i);
    return r;
  }

  // Calls f(element's index here, its address) for all that this lane holds.
  template <class F> void addresses(IRBuilder<> &b, const Matrix &m, Value *p, Value *layout, Value *stride, unsigned unit, F f) {
    auto *by_column = dyn_cast<ConstantInt>(layout);
    if (!by_column || by_column->getZExtValue() > 1) return void(fail("unsupported layout of a cooperative matrix in memory"));
    bool columns = by_column->isOne();
    auto accessor = M.getOrInsertFunction("__mcl_matrix_lane", FunctionType::get(I32, false));
    cast<Function>(accessor.getCallee())->setDoesNotAccessMemory();
    Value *lane = b.CreateCall(accessor);
    auto bit = [&](unsigned from, unsigned to) {
      Value *v = b.CreateAnd(b.CreateLShr(lane, from), 1);
      return b.CreateShl(v, to);
    };
    // Where Metal has lane l's two elements: in each tile, 2x2 lanes in a block of four by two.
    Value *row = b.CreateZExt(b.CreateOr(b.CreateOr(bit(1, 0), bit(2, 1)), bit(4, 2)), I64);
    Value *column = b.CreateZExt(b.CreateOr(bit(0, 1), bit(3, 2)), I64);
    unsigned size = m.type->getPrimitiveSizeInBits() / 8;
    stride = b.CreateMul(b.CreateSExtOrTrunc(stride, I64), b.getInt64(unit));
    Value *major = columns ? column : row, *minor = columns ? row : column;
    Value *base = b.CreateAdd(b.CreateMul(major, stride), b.CreateMul(minor, b.getInt64(size)));
    for (unsigned t = 0, i = 0; t < m.tiles(); t++)
      for (unsigned e = 0; e < kPart; e++, i++) {
        unsigned r = t / (m.columns / kTile) * kTile, c = t % (m.columns / kTile) * kTile + e;
        Value *at = b.CreateAdd(base, b.CreateAdd(b.CreateMul(stride, b.getInt64(columns ? c : r)), b.getInt64((columns ? r : c) * size)));
        f(i, b.CreateGEP(b.getInt8Ty(), p, at), Align(size));
      }
  }

  // --- Multiplication ------------------------------------------------------------------

  // A tile as the AIR functions take it: 64 elements, of which the lane's are the first.
  Value *tile(IRBuilder<> &b, Value *m, unsigned index, Type *t, bool is_signed) {
    Value *v = PoisonValue::get(FixedVectorType::get(t, kTile * kTile));
    for (unsigned e = 0; e < kPart; e++) {
      Value *x = b.CreateExtractValue(m, index * kPart + e);
      if (x->getType()->isIntegerTy()) x = is_signed ? b.CreateSIToFP(x, t) : b.CreateUIToFP(x, t);
      else if (x->getType() != t) x = b.CreateFPExt(x, t);
      v = b.CreateInsertElement(v, x, e);
    }
    return v;
  }

  Value *multiply(IRBuilder<> &b, const Operation &o) {
    const Matrix &A = *o.args[0], &B = *o.args[1], &R = *o.result;
    enum { SignedA = 1, SignedB = 2, SignedC = 4, SignedR = 8, Saturating = 16 };
    uint64_t flags = 0;
    if (o.call->arg_size() > 3) {
      auto *k = dyn_cast<ConstantInt>(o.call->getArgOperand(3));
      if (!k) return fail("the operands of a matrix multiplication are not constant"), nullptr;
      flags = k->getZExtValue();
    }
    bool is_float = A.type->isFloatingPointTy();
    if (is_float != B.type->isFloatingPointTy() || is_float != R.type->isFloatingPointTy() || A.columns != B.rows || A.rows != R.rows || B.columns != R.columns)
      return fail("the matrices of a multiplication do not match"), nullptr;
    auto bits = [](Type *t) { return t->getPrimitiveSizeInBits(); };
    if (is_float ? bits(A.type) > 32 || bits(B.type) > 32 || bits(R.type) > 32 || bits(o.args[2]->type) > 32 : bits(A.type) != 8 || bits(B.type) != 8)
      return fail("unsupported component types in a matrix multiplication"), nullptr;
    // Products of bytes are added up in floats, exactly: a sum of 256 is below 2^24.
    if (!is_float && A.columns > 256) return fail("unsupported size of a cooperative matrix"), nullptr;
    Type *in = is_float && A.type == B.type ? A.type : F32, *sum = is_float ? R.type : F32;
    if (is_float && bits(sum) < bits(in)) sum = in;
    Type *vi = FixedVectorType::get(in, kTile * kTile), *vs = FixedVectorType::get(sum, kTile * kTile);
    auto suffix = [](Type *t) { return t->isHalfTy() ? ".v64f16" : ".v64f32"; };
    auto mac = airFunction(M, Twine("air.simdgroup_matrix_8x8_multiply_accumulate") + suffix(sum) + suffix(in) + suffix(in) + suffix(sum), vs, {vi, vi, vs}, false);
    cast<Function>(mac.getCallee())->setConvergent();
    cast<Function>(mac.getCallee())->setDoesNotAccessMemory();
    Value *a = o.call->getArgOperand(0), *m = o.call->getArgOperand(1), *c = o.call->getArgOperand(2);
    unsigned rows = R.rows / kTile, columns = R.columns / kTile, inner = A.columns / kTile;
    SmallVector<Value *, 16> at, bt;
    for (unsigned t = 0; t < A.tiles(); t++) at.push_back(tile(b, a, t, in, flags & SignedA));
    for (unsigned t = 0; t < B.tiles(); t++) bt.push_back(tile(b, m, t, in, flags & SignedB));
    Value *result = PoisonValue::get(R.array());
    for (unsigned r = 0; r < rows; r++)
      for (unsigned k = 0; k < columns; k++) {
        unsigned t = r * columns + k;
        Value *s = is_float ? tile(b, c, t, sum, false) : Constant::getNullValue(vs);
        for (unsigned i = 0; i < inner; i++) s = b.CreateCall(mac, {at[r * inner + i], bt[i * columns + k], s});
        for (unsigned e = 0; e < kPart; e++) {
          Value *x = b.CreateExtractElement(s, e);
          if (is_float) x = x->getType() == R.type ? x : b.CreateFPTrunc(x, R.type);
          else x = accumulate(b, x, b.CreateExtractValue(c, t * kPart + e), R.type, flags & (SignedA | SignedB), flags & SignedC, flags & SignedR, flags & Saturating);
          result = b.CreateInsertValue(result, x, t * kPart + e);
        }
      }
    return result;
  }
  // The sum of products `x`, a whole number, added to `c`.
  Value *accumulate(IRBuilder<> &b, Value *x, Value *c, Type *t, bool signed_x, bool signed_c, bool signed_r, bool saturating) {
    Value *s = signed_x ? b.CreateFPToSI(x, I32) : b.CreateFPToUI(x, I32);
    if (!saturating) return b.CreateAdd(b.CreateIntCast(s, t, signed_x), b.CreateIntCast(c, t, signed_c));
    Type *wide = I64;
    Value *sum = b.CreateAdd(b.CreateIntCast(s, wide, signed_x), b.CreateIntCast(c, wide, signed_c));
    unsigned n = t->getIntegerBitWidth();
    APInt low = signed_r ? APInt::getSignedMinValue(n).sext(64) : APInt(64, 0), high = signed_r ? APInt::getSignedMaxValue(n).sext(64) : APInt::getMaxValue(n).zext(64);
    sum = b.CreateSelect(b.CreateICmpSLT(sum, b.getInt(low)), b.getInt(low), sum);
    sum = b.CreateSelect(b.CreateICmpSGT(sum, b.getInt(high)), b.getInt(high), sum);
    return b.CreateTrunc(sum, t);
  }

  // --- Operations ----------------------------------------------------------------------

  Value *expand(IRBuilder<> &b, const Operation &o) {
    auto arg = [&](unsigned i) { return o.call->getArgOperand(i); };
    auto part = [&](unsigned i, unsigned e) { return b.CreateExtractValue(arg(i), e); };
    auto memory = [&](unsigned pointer, const Matrix &m, auto f) {
      unsigned unit = sizeOf(o.pointee), n = o.call->arg_size(), last = pointer == 0 && !o.result ? 2 : 1;
      if (!unit) return void(fail("unknown pointer to a matrix: " + o.pointee));
      addresses(b, m, arg(pointer), arg(last), n > last + 1 ? arg(last + 1) : b.getInt64(0), unit, f);
    };
    if (o.name == "CooperativeMatrixLoadKHR") {
      Value *r = PoisonValue::get(o.result->array());
      memory(0, *o.result, [&](unsigned i, Value *p, Align a) { r = b.CreateInsertValue(r, b.CreateAlignedLoad(o.result->type, p, a), i); });
      return r;
    }
    if (o.name == "CooperativeMatrixStoreKHR") {
      memory(0, *o.args[1], [&](unsigned i, Value *p, Align a) { b.CreateAlignedStore(part(1, i), p, a); });
      return nullptr;
    }
    if (o.name == "CooperativeMatrixMulAddKHR") return multiply(b, o);
    if (o.name == "CooperativeMatrixLengthKHR") return o.args[0] ? ConstantInt::get(o.call->getType(), o.args[0]->length()) : nullptr;
    if (o.name.contains("AccessChain")) {
      Type *t = named(o.pointee);
      return t ? b.CreateGEP(t, arg(0), arg(o.call->arg_size() - 1)) : nullptr;
    }
    if (o.name == "extract") return o.index < o.args[0]->length() ? part(0, o.index) : nullptr;
    if (o.name == "insert") return o.index < o.result->length() ? b.CreateInsertValue(arg(0), arg(1), o.index) : nullptr;
    if (!o.result) return nullptr;
    const Matrix &m = *o.result;
    if (o.name == "CompositeConstruct" || o.name == "ConstantComposite" || o.name == "SpecConstantComposite") return each(b, m, [&](unsigned) { return arg(0); });
    if (o.name == "MatrixTimesScalar")
      return each(b, m, [&](unsigned i) { return m.type->isFloatingPointTy() ? b.CreateFMul(part(0, i), arg(1)) : b.CreateMul(part(0, i), arg(1)); });
    static const std::pair<StringRef, Instruction::BinaryOps> binary[] = {
        {"FAdd", Instruction::FAdd}, {"FSub", Instruction::FSub}, {"FMul", Instruction::FMul}, {"FDiv", Instruction::FDiv}, {"IAdd", Instruction::Add},
        {"ISub", Instruction::Sub},  {"IMul", Instruction::Mul},  {"SDiv", Instruction::SDiv}, {"UDiv", Instruction::UDiv}};
    for (auto &[name, op] : binary)
      if (o.name == name) return each(b, m, [&, op = op](unsigned i) { return b.CreateBinOp(op, part(0, i), part(1, i)); });
    if (o.name == "FNegate") return each(b, m, [&](unsigned i) { return b.CreateFNeg(part(0, i)); });
    if (o.name == "SNegate") return each(b, m, [&](unsigned i) { return b.CreateNeg(part(0, i)); });
    if (!o.args[0] || o.args[0]->length() != m.length()) return nullptr;
    auto cast = [&](auto f) { return each(b, m, [&](unsigned i) { return f(part(0, i)); }); };
    if (o.name == "FConvert") return cast([&](Value *v) { return b.CreateFPCast(v, m.type); });
    if (o.name == "ConvertFToS") return cast([&](Value *v) { return b.CreateFPToSI(v, m.type); });
    if (o.name == "ConvertFToU") return cast([&](Value *v) { return b.CreateFPToUI(v, m.type); });
    if (o.name == "ConvertSToF") return cast([&](Value *v) { return b.CreateSIToFP(v, m.type); });
    if (o.name == "ConvertUToF") return cast([&](Value *v) { return b.CreateUIToFP(v, m.type); });
    if (o.name == "SConvert") return cast([&](Value *v) { return b.CreateSExtOrTrunc(v, m.type); });
    if (o.name == "UConvert") return cast([&](Value *v) { return b.CreateZExtOrTrunc(v, m.type); });
    if (o.name == "Bitcast") return cast([&](Value *v) { return b.CreateBitCast(v, m.type); });
    return nullptr;
  }
};

} // namespace

// The translator cannot take an element out of a matrix that is a value, or put one in. These
// instructions become calls of functions that Matrices knows, "extract.<index>.<type's id>".
std::string expandElements(const std::string &il) {
  std::vector<uint32_t> in(il.size() / 4);
  memcpy(in.data(), il.data(), in.size() * 4);
  if (in.size() < 5 || in[0] != SpvMagicNumber) return il;
  struct Type { uint32_t op; std::vector<uint32_t> of; }; // what it consists of
  std::map<uint32_t, Type> types;
  std::map<uint32_t, uint32_t> type_of;
  std::map<std::string, uint32_t> functions;
  std::vector<uint32_t> out, declared, decorated;
  size_t annotations = 0, body = 0; // where they go in `out`
  uint32_t &bound = in[3];
  auto put = [](std::vector<uint32_t> &to, uint32_t op, std::initializer_list<uint32_t> w, ArrayRef<uint32_t> more = {}) {
    to.push_back(uint32_t(w.size() + more.size() + 1) << 16 | op);
    to.insert(to.end(), w), to.insert(to.end(), more.begin(), more.end());
  };
  auto function = [&](bool insert, uint32_t matrix, uint32_t index) {
    std::string name = (kElement + (insert ? "insert." : "extract.") + Twine(index) + "." + Twine(matrix)).str();
    uint32_t &f = functions[name];
    if (f) return f;
    f = bound++;
    uint32_t element = types[matrix].of[0], type = bound++, result = insert ? matrix : element;
    std::vector<uint32_t> words(name.size() / 4 + 1);
    memcpy(words.data(), name.data(), name.size());
    words.push_back(SpvLinkageTypeImport);
    put(decorated, SpvOpDecorate, {f, SpvDecorationLinkageAttributes}, words);
    if (insert) put(declared, SpvOpTypeFunction, {type, result, matrix, element});
    else put(declared, SpvOpTypeFunction, {type, result, matrix});
    return f;
  };
  out.assign(in.begin(), in.begin() + 5);
  for (size_t at = 5, n; at < in.size(); at += n) {
    n = in[at] >> 16;
    uint32_t op = in[at] & 0xffff;
    if (!n || at + n > in.size()) return il;
    ArrayRef<uint32_t> w(&in[at], n);
    bool has_id = false, has_type = false;
    SpvHasResultAndType((SpvOp)op, &has_id, &has_type);
    if (has_id && has_type && n > 2) type_of[w[2]] = w[1];
    if (has_id && !has_type && n > 1 && !annotations && op != SpvOpString && op != SpvOpExtInstImport && op != SpvOpDecorationGroup) annotations = out.size();
    if (op == SpvOpFunction && !body) body = out.size();
    if (op == SpvOpTypeCooperativeMatrixKHR || op == SpvOpTypeVector) types[w[1]] = {op, {w[2]}};
    else if (op == SpvOpTypeArray) types[w[1]] = {op, {w[2]}};
    else if (op == SpvOpTypeStruct) types[w[1]] = {op, w.drop_front(2).vec()};
    bool insert = op == SpvOpCompositeInsert;
    if ((insert || op == SpvOpCompositeExtract) && body) {
      uint32_t composite = w[insert ? 4 : 3], type = type_of[composite];
      ArrayRef<uint32_t> path = w.drop_front(insert ? 5 : 4);
      size_t depth = 0;
      while (depth < path.size() && types.count(type) && types[type].op != SpvOpTypeCooperativeMatrixKHR) {
        const Type &t = types[type];
        uint32_t i = t.op == SpvOpTypeStruct ? path[depth] : 0;
        if (i >= t.of.size()) return il;
        type = t.of[i], depth++;
      }
      if (depth + 1 == path.size() && types.count(type) && types[type].op == SpvOpTypeCooperativeMatrixKHR) {
        uint32_t matrix = composite, f = function(insert, type, path[depth]);
        if (depth) put(out, SpvOpCompositeExtract, {type, matrix = bound++, composite}, path.take_front(depth));
        if (!insert) put(out, SpvOpFunctionCall, {w[1], w[2], f, matrix});
        else if (!depth) put(out, SpvOpFunctionCall, {w[1], w[2], f, matrix, w[3]});
        else {
          uint32_t changed = bound++;
          put(out, SpvOpFunctionCall, {type, changed, f, matrix, w[3]});
          put(out, SpvOpCompositeInsert, {w[1], w[2], changed, composite}, path.take_front(depth));
        }
        continue;
      }
    }
    out.insert(out.end(), w.begin(), w.end());
  }
  if (functions.empty()) return il;
  for (auto &[name, f] : functions) {
    StringRef s(name);
    uint32_t matrix = 0;
    bool insert = s.contains(".insert.");
    s.rsplit('.').second.getAsInteger(10, matrix);
    uint32_t element = types[matrix].of[0];
    put(declared, SpvOpFunction, {insert ? matrix : element, f, SpvFunctionControlMaskNone, f + 1});
    put(declared, SpvOpFunctionParameter, {matrix, bound++});
    if (insert) put(declared, SpvOpFunctionParameter, {element, bound++});
    put(declared, SpvOpFunctionEnd, {});
  }
  out.insert(out.begin() + body, declared.begin(), declared.end());
  out.insert(out.begin() + annotations, decorated.begin(), decorated.end());
  out[3] = bound;
  return std::string((const char *)out.data(), out.size() * 4);
}

bool lowerMatrices(Module &m, std::string &why) { return Matrices(m, why).run(); }

} // namespace mcl
