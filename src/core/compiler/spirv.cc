// Changes to a SPIR-V module before SPIRV-LLVM-Translator reads it, for what that does not do.
//
// - An element taken out of a cooperative matrix that is a value, or put into one, becomes a
//   call of a function, "__mcl_matrix.extract.<index>.<type>", which matrix.cc expands.
// - bfloat16 (SPV_KHR_bfloat16) and 8-bit floating point (SPV_EXT_float8) become integers of
//   their size, which loads, stores and all else that only moves them take. Conversions and
//   the dot product go through float, by way of "__mcl_format.decode.<format>" and "encode".
#include "internal.h"
#define SPV_ENABLE_UTILITY_CODE
#include "spirv.h"
#include "llvm/IR/IRBuilder.h"
#include <map>

using namespace llvm;

namespace mcl {
namespace {

using Words = std::vector<uint32_t>;

struct Format {
  StringLiteral name;
  unsigned bits, mantissa, bias;
  uint32_t largest, infinity, nan; // the magnitudes' encodings
};
const Format kFormats[] = {{"bf16", 16, 7, 127, 0x7f7f, 0x7f80, 0x7fc0},
                           {"e4m3", 8, 3, 7, 0x7e, 0x7f, 0x7f}, // no infinity: what is too large becomes NaN
                           {"e5m2", 8, 2, 15, 0x7b, 0x7c, 0x7e}};

const Format *formatOf(uint32_t width, uint32_t encoding) {
  if (width == 16 && encoding == SpvFPEncodingBFloat16KHR) return &kFormats[0];
  if (width == 8 && encoding == SpvFPEncodingFloat8E4M3EXT) return &kFormats[1];
  if (width == 8 && encoding == SpvFPEncodingFloat8E5M2EXT) return &kFormats[2];
  return nullptr;
}

class Rewriter {
public:
  Rewriter(const std::string &il, std::string &why) : in(il.size() / 4), why(why) { memcpy(in.data(), il.data(), in.size() * 4); }

  // Leaves `il` alone if there is nothing to change.
  bool run(std::string &il) {
    if (in.size() < 5 || in[0] != SpvMagicNumber) return true;
    out.assign(in.begin(), in.begin() + 5);
    for (size_t at = 5, n; at < in.size(); at += n) {
      n = in[at] >> 16;
      if (!n || at + n > in.size()) return true; // for the translator to refuse
      if (!instruction(SpvOp(in[at] & 0xffff), ArrayRef<uint32_t>(&in[at], n))) return false;
    }
    if (functions.empty() && !replaced) return true;
    for (auto &[name, f] : functions) {
      put(declared, SpvOpFunction, {f.result, f.id, SpvFunctionControlMaskNone, f.type});
      for (uint32_t t : f.parameters) put(declared, SpvOpFunctionParameter, {t, in[3]++});
      put(declared, SpvOpFunctionEnd, {});
    }
    if (body) out.insert(out.begin() + body, declared.begin(), declared.end());
    if (annotations) out.insert(out.begin() + annotations, decorated.begin(), decorated.end());
    out[3] = in[3];
    il.assign((const char *)out.data(), out.size() * 4);
    return true;
  }

private:
  struct Type { SpvOp op; Words of; const Format *format; }; // what it consists of
  struct Function { uint32_t id, type, result; Words parameters; };
  Words in, out, declared, decorated;
  std::string &why;
  std::map<uint32_t, Type> types;
  std::map<uint32_t, uint32_t> type_of, rounding;
  std::map<uint32_t, bool> saturated;
  std::map<std::string, Function> functions;
  size_t annotations = 0, body = 0; // where `decorated` and `declared` go in `out`
  bool replaced = false;

  static void put(Words &to, SpvOp op, std::initializer_list<uint32_t> w, ArrayRef<uint32_t> more = {}) {
    to.push_back(uint32_t(w.size() + more.size() + 1) << 16 | op);
    to.insert(to.end(), w), to.insert(to.end(), more.begin(), more.end());
  }
  uint32_t call(const std::string &name, uint32_t result, const Words &parameters) {
    Function &f = functions[name];
    if (f.id) return f.id;
    f = {in[3], in[3] + 1, result, parameters};
    in[3] += 2;
    Words words(name.size() / 4 + 1);
    memcpy(words.data(), name.data(), name.size());
    words.push_back(SpvLinkageTypeImport);
    put(decorated, SpvOpDecorate, {f.id, SpvDecorationLinkageAttributes}, words);
    put(declared, SpvOpTypeFunction, {f.type, result}, parameters);
    return f.id;
  }

  const Format *format(uint32_t type) {
    auto t = types.find(type);
    if (t == types.end()) return nullptr;
    return t->second.op == SpvOpTypeVector ? format(t->second.of[0]) : t->second.format;
  }
  // The type of as many floats as `type` has components.
  uint32_t floats(uint32_t type) {
    auto find = [&](const Type &want) {
      for (auto &[id, t] : types)
        if (t.op == want.op && t.of == want.of && !t.format) return id;
      uint32_t id = in[3]++;
      put(declared, want.op, {id}, want.of);
      types[id] = want;
      return id;
    };
    uint32_t f = find({SpvOpTypeFloat, {32}, nullptr});
    return types[type].op == SpvOpTypeVector ? find({SpvOpTypeVector, {f, types[type].of[1]}, nullptr}) : f;
  }
  uint32_t decode(uint32_t value, uint32_t result = 0) {
    uint32_t type = type_of[value], f = floats(type), id = result ? result : in[3]++;
    put(out, SpvOpFunctionCall, {f, id, call((kFormat + "decode." + format(type)->name + "." + Twine(type)).str(), f, {type}), value});
    return id;
  }
  void encode(uint32_t type, uint32_t result, uint32_t value, uint32_t from) {
    std::string name = (kFormat + "encode." + format(type)->name + "." + Twine(rounding.count(result) ? rounding[result] : uint32_t(SpvFPRoundingModeRTE)) +
                        (saturated.count(result) ? ".largest." : ".infinity.") + Twine(type) + "." + Twine(from)).str();
    put(out, SpvOpFunctionCall, {type, result, call(name, type, {from}), value});
  }

  bool instruction(SpvOp op, ArrayRef<uint32_t> w) {
    bool has_id = false, has_type = false;
    SpvHasResultAndType(op, &has_id, &has_type);
    if (has_id && has_type && w.size() > 2) type_of[w[2]] = w[1];
    if (has_id && !has_type && !annotations && op != SpvOpString && op != SpvOpExtInstImport && op != SpvOpDecorationGroup) annotations = out.size();
    if (op == SpvOpFunction && !body) body = out.size();
    auto keep = [&] { return out.insert(out.end(), w.begin(), w.end()), true; };
    switch (op) {
    case SpvOpDecorate:
      if (w.size() == 4 && w[2] == SpvDecorationFPRoundingMode) rounding[w[1]] = w[3];
      if (w.size() == 3 && w[2] == SpvDecorationSaturatedToLargestFloat8NormalConversionEXT) return saturated[w[1]] = true;
      return keep();
    case SpvOpTypeFloat: {
      const Format *f = w.size() > 3 ? formatOf(w[2], w[3]) : nullptr;
      types[w[1]] = {op, w.drop_front(2).vec(), f};
      if (!f) return keep();
      put(out, SpvOpTypeInt, {w[1], f->bits, 0});
      return replaced = true;
    }
    case SpvOpTypeCooperativeMatrixKHR:
      if (format(w[2])) return why = "cooperative matrices of bfloat16 and 8-bit floating point are not supported", false;
      [[fallthrough]];
    case SpvOpTypeVector: case SpvOpTypeArray: case SpvOpTypeStruct:
      types[w[1]] = {op, w.drop_front(2).vec(), nullptr};
      return keep();
    case SpvOpCompositeExtract: case SpvOpCompositeInsert:
      return (body && element(op == SpvOpCompositeInsert, w)) || keep();
    case SpvOpFConvert: case SpvOpConvertFToS: case SpvOpConvertFToU: case SpvOpConvertSToF: case SpvOpConvertUToF: {
      bool from = format(type_of[w[3]]), to = format(w[1]);
      if (!body || (!from && !to)) return keep();
      uint32_t value = w[3], type = type_of[value], f = floats(type);
      if (from && !to && w[1] == f) return decode(value, w[2]), true;
      if (from) value = decode(value), type = f;
      if (!to) return put(out, op, {w[1], w[2], value}), true;
      const Type &scalar = types[types[type].op == SpvOpTypeVector ? types[type].of[0] : type];
      // Straight from double to 8 bits, so as not to round twice. bfloat16 is defined by way of float.
      bool is_double = scalar.op == SpvOpTypeFloat && scalar.of[0] == 64 && format(w[1])->bits == 8;
      if (type != f && !is_double) {
        uint32_t id = in[3]++;
        put(out, op, {f, id, value});
        value = id, type = f;
      }
      return encode(w[1], w[2], value, type), true;
    }
    case SpvOpDot: {
      if (!format(w[1])) return keep();
      uint32_t a = decode(w[3]), b = decode(w[4]), sum = in[3]++, f = floats(w[1]);
      put(out, op, {f, sum, a, b});
      return encode(w[1], w[2], sum, f), true;
    }
    default: return keep();
    }
  }

  bool element(bool insert, ArrayRef<uint32_t> w) {
    uint32_t composite = w[insert ? 4 : 3], type = type_of[composite];
    ArrayRef<uint32_t> path = w.drop_front(insert ? 5 : 4);
    size_t depth = 0;
    for (; depth < path.size() && types.count(type) && types[type].op != SpvOpTypeCooperativeMatrixKHR; depth++) {
      const Type &t = types[type];
      uint32_t i = t.op == SpvOpTypeStruct ? path[depth] : 0;
      if (i >= t.of.size()) return false;
      type = t.of[i];
    }
    if (depth + 1 != path.size() || !types.count(type) || types[type].op != SpvOpTypeCooperativeMatrixKHR) return false;
    uint32_t matrix = composite, scalar = types[type].of[0];
    std::string name = (kElement + (insert ? "insert." : "extract.") + Twine(path[depth]) + "." + Twine(type)).str();
    uint32_t f = insert ? call(name, type, {type, scalar}) : call(name, scalar, {type});
    if (depth) put(out, SpvOpCompositeExtract, {type, matrix = in[3]++, composite}, path.take_front(depth));
    if (!insert) put(out, SpvOpFunctionCall, {w[1], w[2], f, matrix});
    else if (!depth) put(out, SpvOpFunctionCall, {w[1], w[2], f, matrix, w[3]});
    else {
      uint32_t changed = in[3]++;
      put(out, SpvOpFunctionCall, {type, changed, f, matrix, w[3]});
      put(out, SpvOpCompositeInsert, {w[1], w[2], changed, composite}, path.take_front(depth));
    }
    return true;
  }
};

// Both work on the bits, so that the GPU neither flushes nor rounds anything its own way.

Value *decodeFormat(IRBuilder<> &b, const Format &f, Value *v) {
  Type *i32 = v->getType()->getWithNewType(b.getInt32Ty()), *f32 = i32->getWithNewType(b.getFloatTy());
  auto k = [&](uint32_t x) { return ConstantInt::get(i32, x); };
  v = b.CreateZExt(v, i32);
  if (f.bits == 16) return b.CreateBitCast(b.CreateShl(v, 16), f32);
  Value *sign = b.CreateShl(b.CreateLShr(v, f.bits - 1), 31), *a = b.CreateAnd(v, k((1u << (f.bits - 1)) - 1));
  Value *normal = b.CreateAdd(b.CreateShl(a, 23 - f.mantissa), k((127 - f.bias) << 23));
  Value *small = b.CreateFMul(b.CreateUIToFP(a, f32), ConstantFP::get(f32, std::ldexp(1.0, 1 - int(f.bias + f.mantissa))));
  Value *r = b.CreateSelect(b.CreateICmpULT(a, k(1u << f.mantissa)), b.CreateBitCast(small, i32), normal);
  if (f.infinity != f.nan) r = b.CreateSelect(b.CreateICmpEQ(a, k(f.infinity)), k(0x7f800000), r);
  r = b.CreateSelect(b.CreateICmpUGT(a, k(f.infinity == f.nan ? f.largest : f.infinity)), k(0x7fc00000), r);
  return b.CreateBitCast(b.CreateOr(r, sign), f32);
}

Value *encodeFormat(IRBuilder<> &b, const Format &f, Value *v, unsigned rounding, bool saturate, Type *to) {
  Type *i32 = to->getWithNewType(b.getInt32Ty()), *f32 = to->getWithNewType(b.getFloatTy());
  auto k = [&](uint32_t x) { return ConstantInt::get(i32, x); };
  Value *u;
  if (v->getType()->getScalarType()->isDoubleTy()) { // to the float next to it whose last bit is set, if it is not one
    Value *near = b.CreateFPTrunc(v, f32), *back = b.CreateFPExt(near, v->getType());
    u = b.CreateBitCast(near, i32);
    Value *beyond = b.CreateFCmpOGT(b.CreateUnaryIntrinsic(Intrinsic::fabs, back), b.CreateUnaryIntrinsic(Intrinsic::fabs, v));
    u = b.CreateSub(u, b.CreateZExt(beyond, i32));
    u = b.CreateOr(u, b.CreateZExt(b.CreateFCmpONE(back, v), i32));
  } else {
    u = b.CreateBitCast(v, i32);
  }
  Value *sign = b.CreateLShr(u, 31), *a = b.CreateAnd(u, k(0x7fffffff)), *r;
  if (f.bits == 16 && rounding == SpvFPRoundingModeRTE) {
    r = b.CreateLShr(b.CreateAdd(b.CreateAdd(a, k(0x7fff)), b.CreateAnd(b.CreateLShr(a, 16), k(1))), 16);
  } else {
    auto umax = [&](Value *x, uint32_t y) { return b.CreateBinaryIntrinsic(Intrinsic::umax, x, k(y)); };
    Value *field = b.CreateLShr(a, 23), *e = umax(field, 1), *least = k(127 - f.bias + 1); // the exponents of `a` and of the smallest normal number
    Value *s = b.CreateOr(b.CreateAnd(a, k(0x7fffff)), b.CreateShl(b.CreateZExt(b.CreateICmpNE(field, k(0)), i32), 23));
    Value *below = b.CreateSelect(b.CreateICmpULT(e, least), b.CreateSub(least, e), k(0)); // how far the result is from normal
    Value *shift = b.CreateBinaryIntrinsic(Intrinsic::umin, b.CreateAdd(below, k(23 - f.mantissa)), k(31));
    Value *q = b.CreateLShr(s, shift), *rest = b.CreateSub(s, b.CreateShl(q, shift)), *half = b.CreateShl(k(1), b.CreateSub(shift, k(1))), *up;
    Value *some = b.CreateICmpNE(rest, k(0)), *negative = b.CreateICmpNE(sign, k(0));
    switch (rounding) {
    case SpvFPRoundingModeRTZ: up = ConstantInt::getFalse(some->getType()); break;
    case SpvFPRoundingModeRTP: up = b.CreateAnd(some, b.CreateNot(negative)); break;
    case SpvFPRoundingModeRTN: up = b.CreateAnd(some, negative); break;
    default: up = b.CreateICmpUGT(b.CreateAdd(rest, b.CreateAnd(q, k(1))), half);
    }
    q = b.CreateAdd(q, b.CreateZExt(up, i32));
    r = b.CreateAdd(q, b.CreateShl(b.CreateSub(b.CreateSelect(b.CreateICmpULT(e, least), least, e), least), f.mantissa));
    r = b.CreateSelect(b.CreateICmpUGT(r, k(f.largest)), k(saturate ? f.largest : f.infinity), r);
  }
  r = b.CreateSelect(b.CreateICmpUGT(a, k(0x7f800000)), k(f.nan), r);
  return b.CreateTrunc(b.CreateOr(r, b.CreateShl(sign, f.bits - 1)), to);
}

} // namespace

bool rewriteSpirv(std::string &il, std::string &why) { return Rewriter(il, why).run(il); }

void lowerFormats(Module &m) {
  for (llvm::Function &f : m) {
    if (!f.getName().starts_with(kFormat)) continue;
    SmallVector<StringRef, 8> part;
    f.getName().drop_front(kFormat.size()).split(part, '.');
    const Format *format = find_if(kFormats, [&](const Format &x) { return x.name == part[1]; });
    IRBuilder<> b(BasicBlock::Create(m.getContext(), "", &f));
    unsigned rounding = SpvFPRoundingModeRTE;
    if (part[0] == "encode") part[2].getAsInteger(10, rounding);
    b.CreateRet(part[0] == "decode" ? decodeFormat(b, *format, f.getArg(0)) : encodeFormat(b, *format, f.getArg(0), rounding, part[3] == "largest", f.getReturnType()));
    f.setLinkage(GlobalValue::InternalLinkage);
    f.addFnAttr(Attribute::AlwaysInline);
  }
}

} // namespace mcl
