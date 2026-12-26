// Double precision from integer operations: IEEE 754 binary64, rounded to nearest, ties to even,
// with subnormals. Apple's GPUs have no double precision, so MetalCL's compiler (compiler/fp64.cc)
// replaces each operation on doubles with a call of one of these, on the doubles' bits. Metal
// itself moves doubles about as 64-bit values. Nothing here may use a double, or the compiler
// would replace it with a call of itself.
#include "mcl.h"

#define SIGN 0x8000000000000000UL
#define INF 0x7ff0000000000000UL
#define FRAC 0x000fffffffffffffUL
#define ONE 0x0010000000000000UL // the implicit bit
#define QUIET 0x0008000000000000UL
#define QNAN 0x7ff8000000000000UL
#define CF __attribute__((const))

typedef ulong D;

// OpenCL takes shift counts modulo the width: counts of 64 or more need care.

// x >> n, and whether anything shifted out was set, in the lowest bit.
static inline ulong shr_sticky(ulong x, uint n) {
  if (n == 0) return x;
  if (n >= 64) return x != 0;
  return x >> n | (ulong)((x << (64 - n)) != 0);
}

// The same for a 128-bit value.
static inline void shr128_sticky(ulong *hi, ulong *lo, uint n) {
  if (n == 0) return;
  if (n >= 128) {
    *lo = (*hi | *lo) != 0, *hi = 0;
  } else if (n >= 64) {
    ulong out = n == 64 ? *lo : *hi << (128 - n) | *lo;
    *lo = (n == 64 ? *hi : *hi >> (n - 64)) | (ulong)(out != 0), *hi = 0;
  } else {
    ulong out = *lo << (64 - n);
    *lo = *hi << (64 - n) | *lo >> n | (ulong)(out != 0), *hi >>= n;
  }
}

static inline void shl128(ulong *hi, ulong *lo, uint n) {
  if (n == 0) return;
  if (n >= 64) *hi = *lo << (n - 64), *lo = 0;
  else *hi = *hi << n | *lo >> (64 - n), *lo <<= n;
}

static inline int clz128(ulong hi, ulong lo) { return hi ? (int)clz(hi) : 64 + (int)clz(lo); }

// Moves a subnormal's significand up until ONE is set, and returns the exponent it has then.
static inline int normalize(ulong *sig) {
  int shift = (int)clz(*sig) - 11;
  *sig <<= shift;
  return 1 - shift;
}

// The double nearest sig / 2^55 * 2^(exp - 1023) with the sign: sig has its leading bit at 55,
// the fraction below that and three bits more, the lowest of which says whether anything below
// is set. exp may be out of range either way.
static inline D round_pack(ulong sign, int exp, ulong sig) {
  if (exp >= 0x7ff) return sign | INF;
  if (exp <= 0) {
    sig = shr_sticky(sig, (uint)(1 - exp));
    exp = 0;
  }
  uint rest = sig & 7;
  D r = sign | (ulong)exp << 52 | (sig >> 3 & FRAC);
  if (rest > 4 || (rest == 4 && (r & 1))) r++; // carries into the exponent as it should
  return r;
}

// --- Arithmetic ----------------------------------------------------------------------------

// Each of these first does the ordinary case, normal numbers in and out, in as few and as cheap
// steps as Apple's GPUs have: they take 32 bits at a time, shift and multiply at a quarter of the
// speed at which they add and select, and shift by a variable at an eighth, so that multiplying
// by a power of two is the quickest way to shift 64 bits and more. The rest goes to any_*(),
// which are plain and slow. Both give the one right answer, to the bit: tests/host/softfloat.cc and
// tests/gpu/doubles.c compare them with MetalCL 1.4.0's, which had only the plain way, and with
// a processor's.

#define HI(x) ((uint)((x) >> 32))
#define LO(x) ((uint)(x))
#define JOIN(h, l) ((ulong)(h) << 32 | (l))
#define WIDE(a, b) ((ulong)(a) * (b)) // of uints

// 2^n as a number, n below 32, made so that no compiler knows it for a power of two: it would
// make the shift out of the multiplication again.
static inline uint pow2(uint n) { return (uint)as_float((n + 127) << 23); }

CF D __mcl_dadd(D a, D b) {
  ulong aa = a & ~SIGN, ba = b & ~SIGN;
  bool swap = ba > aa, minus = (HI(a) ^ HI(b)) >> 31;
  ulong x = swap ? ba : aa, y = swap ? aa : ba;
  uint xh = HI(x), yh = HI(y), sign = (swap ? HI(b) : HI(a)) & 0x80000000u;
  if (xh >= 0x7ff00000u) { // infinity or NaN
    if (aa > INF) return a | QUIET;
    if (ba > INF) return b | QUIET;
    if (aa == INF) return (a ^ b) == SIGN ? QNAN : a;
    return b;
  }
  // Zero and the subnormals have the exponent 1 and no implicit bit.
  uint xe = xh >> 20, ye = yh >> 20;
  xh = (xh & 0xfffff) | (xe ? 0x100000u : 0), yh = (yh & 0xfffff) | (ye ? 0x100000u : 0);
  xe = xe ? xe : 1, ye = ye ? ye : 1;
  // The larger one's leading bit goes to 62; the smaller, one bit further up, is multiplied by
  // 2^(31-k) and divided by 2^32, for its shift by k and that one bit, 32 more by moving words.
  uint n = xe - ye;
  n = n < 63 ? n : 63;
  ulong xm = JOIN(xh, LO(x)) << 10, ym = JOIN(yh, LO(y)) << 11;
  bool far = n >= 32;
  uint y1 = far ? HI(ym) : LO(ym), y2 = far ? 0 : HI(ym), rest = far ? LO(ym) : 0, p = pow2(~n & 31);
  ulong w = WIDE(y1, p);
  ym = WIDE(y2, p) + HI(w);
  rest |= LO(w); // what is below the 64 bits: only whether it is zero matters
  ulong r = xm + (minus ? ~ym : ym) + (ulong)(minus & (rest == 0));
  if (!r) return a & b & SIGN; // -0 only for -0 + -0
  // The leading bit goes to 63, or for a subnormal result the exponent to 1.
  uint r1 = HI(r), r0 = LO(r), c = clz(r1 ? r1 : r0) + (r1 ? 0 : 32);
  c = c < xe ? c : xe;
  far = c >= 32;
  r1 = far ? r0 : r1, r0 = far ? 0 : r0, p = pow2(c & 31);
  r = WIDE(r0, p);
  r1 = r1 * p + HI(r), r0 = LO(r);
  // Rounded; the implicit bit, or a carry, adds one to the exponent.
  ulong m = JOIN(r1, r0) >> 11;
  m += (ulong)((r0 & 0x7ff) > 0x400 - (uint)((rest | (LO(m) & 1)) != 0));
  uint h = HI(m) + ((xe - c) << 20);
  if (h >= 0x7ff00000u) return JOIN(sign | 0x7ff00000u, 0);
  return JOIN(sign | h, LO(m));
}

CF D __mcl_dsub(D a, D b) { return __mcl_dadd(a, b ^ SIGN); }

static D any_mul(D a, D b) {
  ulong aa = a & ~SIGN, ba = b & ~SIGN, sign = (a ^ b) & SIGN;
  if (aa > INF) return a | QUIET;
  if (ba > INF) return b | QUIET;
  if (aa == INF) return ba ? sign | INF : QNAN;
  if (ba == INF) return aa ? sign | INF : QNAN;
  if (!aa || !ba) return sign;
  int ae = aa >> 52, be = ba >> 52;
  ulong as = aa & FRAC, bs = ba & FRAC;
  if (!ae) ae = normalize(&as);
  if (!be) be = normalize(&bs);
  as |= ONE, bs = (bs | ONE) << 11;
  ulong hi = mul_hi(as, bs), lo = as * bs; // the leading bit at 115 or 116
  int e = ae + be - 1023;
  if (hi & ONE) e++;
  else hi = hi << 1 | lo >> 63, lo <<= 1;
  if (e >= 0x7ff) return sign | INF;
  if (e <= 0) {
    uint s = 1 - e;
    if (s >= 64) return sign;
    shr128_sticky(&hi, &lo, s);
  } else {
    hi = (hi & FRAC) | (ulong)e << 52;
  }
  hi |= sign;
  if (lo > SIGN || (lo == SIGN && (hi & 1))) hi++;
  return hi;
}

static D any_div(D a, D b) {
  ulong aa = a & ~SIGN, ba = b & ~SIGN, sign = (a ^ b) & SIGN;
  if (aa > INF) return a | QUIET;
  if (ba > INF) return b | QUIET;
  if (aa == INF) return ba == INF ? QNAN : sign | INF;
  if (ba == INF) return sign;
  if (!aa) return ba ? sign : QNAN;
  if (!ba) return sign | INF;
  int ae = aa >> 52, be = ba >> 52;
  ulong as = aa & FRAC, bs = ba & FRAC;
  if (!ae) ae = normalize(&as);
  if (!be) be = normalize(&bs);
  as |= ONE, bs |= ONE;
  int e = ae - be + 1023;
  if (as < bs) as <<= 1, e--;
  // 56 bits of the quotient, one at a time; what remains says whether it is exact.
  ulong q = 0;
  for (int i = 0; i < 56; i++) {
    q <<= 1;
    if (as >= bs) as -= bs, q |= 1;
    as <<= 1;
  }
  return round_pack(sign, e, q | (ulong)(as != 0));
}

static D any_sqrt(D a) {
  ulong aa = a & ~SIGN;
  if (aa > INF) return a | QUIET;
  if (!aa) return a; // keeps the sign of zero
  if (a & SIGN) return QNAN;
  if (aa == INF) return a;
  int e = aa >> 52;
  ulong m = aa & FRAC;
  if (!e) e = normalize(&m);
  m |= ONE;
  // a = m * 2^p with p even, and sqrt(a) = sqrt(m * 2^58) * 2^(p/2 - 29): 56 bits of that root,
  // two bits of m * 2^58 at a time.
  int p = e - 1075;
  if (p & 1) m <<= 1, p--;
  ulong r = 0, q = 0;
  for (int i = 55; i >= 0; i--) {
    int j = 2 * i - 58;
    ulong two = j >= 0 ? m >> j & 3 : j == -1 ? (m & 1) << 1 : 0;
    r = r << 2 | two;
    ulong t = q << 2 | 1;
    if (r >= t) r -= t, q = q << 1 | 1;
    else q <<= 1;
  }
  return round_pack(0, p / 2 - 29 + 55 + 1023, q | (ulong)(r != 0));
}

// a * b + c, rounded once.
static D any_fma(D a, D b, D c) {
  ulong aa = a & ~SIGN, ba = b & ~SIGN, ca = c & ~SIGN, ps = (a ^ b) & SIGN, cs = c & SIGN;
  if (aa > INF) return a | QUIET;
  if (ba > INF) return b | QUIET;
  if (ca > INF) return c | QUIET;
  if (aa == INF || ba == INF) {
    if (!aa || !ba) return QNAN;
    return ca == INF && cs != ps ? QNAN : ps | INF;
  }
  if (ca == INF) return c;
  if (!aa || !ba) return ca ? c : ps & c; // -0 only for -0 + -0
  int ae = aa >> 52, be = ba >> 52;
  ulong as = aa & FRAC, bs = ba & FRAC;
  if (!ae) ae = normalize(&as);
  if (!be) be = normalize(&bs);
  as |= ONE, bs |= ONE;
  // The product, exactly: (ph, pl) * 2^pe, the leading bit moved to 125.
  ulong ph = mul_hi(as, bs), pl = as * bs;
  int pe = ae + be - 2150;
  int shift = clz128(ph, pl) - 2;
  shl128(&ph, &pl, shift);
  pe -= shift;
  ulong rh, rl, rs;
  int re;
  if (!ca) {
    rh = ph, rl = pl, rs = ps, re = pe;
  } else {
    int ce = ca >> 52;
    ulong cm = ca & FRAC;
    if (!ce) ce = normalize(&cm);
    ulong ch = (cm | ONE) << 9, cl = 0; // the leading bit at 125 too
    int cexp = ce - 1075 - 73;
    if (pe >= cexp) shr128_sticky(&ch, &cl, (uint)min(pe - cexp, 200)), re = pe;
    else shr128_sticky(&ph, &pl, (uint)min(cexp - pe, 200)), re = cexp;
    if (ps == cs) {
      rl = pl + cl, rh = ph + ch + (ulong)(rl < pl), rs = ps;
    } else if (ph > ch || (ph == ch && pl >= cl)) {
      rl = pl - cl, rh = ph - ch - (ulong)(pl < cl), rs = ps;
    } else {
      rl = cl - pl, rh = ch - ph - (ulong)(cl < pl), rs = cs;
    }
    if (!rh && !rl) return 0; // exactly: +0
  }
  // 56 bits, the leading one at 55, the rest in the lowest.
  int m = 127 - clz128(rh, rl);
  ulong sig;
  if (m > 55) shr128_sticky(&rh, &rl, (uint)(m - 55)), sig = rl;
  else sig = rl << (55 - m);
  return round_pack(rs, re + m + 1023, sig);
}

// fmod: exact.
CF D __mcl_drem(D x, D y) {
  ulong xa = x & ~SIGN, ya = y & ~SIGN, s = x & SIGN;
  if (xa > INF) return x | QUIET;
  if (ya > INF) return y | QUIET;
  if (xa == INF || !ya) return QNAN;
  if (xa < ya) return x;
  int xe = xa >> 52, ye = ya >> 52;
  ulong xm = xa & FRAC, ym = ya & FRAC;
  if (!xe) xe = normalize(&xm);
  if (!ye) ye = normalize(&ym);
  xm |= ONE, ym |= ONE;
  for (; xe > ye; xe--) {
    if (xm >= ym) xm -= ym;
    xm <<= 1;
  }
  if (xm >= ym) xm -= ym;
  if (!xm) return s;
  int sh = (int)clz(xm) - 11;
  xm <<= sh, ye -= sh;
  return ye > 0 ? s | (ulong)ye << 52 | (xm & FRAC) : s | xm >> (1 - ye);
}

// The exponent field of a normal number less one is below this; zero's, the subnormals',
// infinity's and NaN's are not.
#define NORMAL 0x7feu
#define EXP(h) ((h) >> 20 & 0x7ff)
#define SIG(h, l) JOIN(((h) & 0xfffff) | 0x100000, l)

// x * y in four words
static inline void product(ulong x, ulong y, ulong *hi, ulong *lo) {
  ulong w0 = WIDE(LO(x), LO(y)), w1 = WIDE(HI(x), LO(y)) + HI(w0), w2 = WIDE(LO(x), HI(y)) + LO(w1);
  *hi = WIDE(HI(x), HI(y)) + HI(w1) + HI(w2), *lo = JOIN(LO(w2), LO(w0));
}

CF D __mcl_dmul(D a, D b) {
  uint ah = HI(a), bh = HI(b), ae = EXP(ah), be = EXP(bh);
  uint e = ae + be - 1024; // the result's, less one, and one more if the product carries
  if ((ae - 1 >= NORMAL) | (be - 1 >= NORMAL) | (e >= NORMAL - 1)) return any_mul(a, b);
  ulong hi, lo;
  product(SIG(ah, LO(a)), SIG(bh, LO(b)) << 11, &hi, &lo); // the leading bit at 115 or 116
  bool carry = HI(hi) & 0x100000;
  e += carry;
  hi += carry ? 0 : hi + (HI(lo) >> 31), lo += carry ? 0 : lo;
  // Up when above a half, or a half and odd. The implicit bit adds one to the exponent.
  ulong r = JOIN(HI(hi) + (e << 20), LO(hi)) + (ulong)(HI(lo) > 0x80000000u - (uint)((LO(lo) | (LO(hi) & 1)) != 0));
  return JOIN(HI(r) | ((ah ^ bh) & 0x80000000u), LO(r));
}

// sig / 2^55 as round_pack takes it, for an exponent in range.
static inline D round_normal(uint sign, uint exp, ulong sig) {
  ulong m = (sig + 3 + (LO(sig) >> 3 & 1)) >> 3; // carries when above a half, or a half and odd
  return JOIN(sign | (HI(m) + ((exp - 1) << 20)), LO(m));
}

// x * d, the low 64 bits
static inline ulong times(ulong x, int d) {
  uint u = (uint)d;
  ulong r = WIDE(LO(x), u);
  return JOIN(HI(r) + HI(x) * u - (d < 0 ? LO(x) : 0), LO(r));
}

// Long division with digits of 18 bits, each estimated in single precision from what is left.
// Nothing here needs those estimates to be good, only the reciprocal to be right to 18 bits, which
// is checked: then no digit is off by more than 6, and what is left, below 2^56, cannot
// wrap around. So q is the quotient if and only if that ends in [0, y). If either
// ever fails, any_div() does it bit by bit.
CF D __mcl_ddiv(D a, D b) {
  uint ah = HI(a), bh = HI(b), ae = EXP(ah), be = EXP(bh), sign = (ah ^ bh) & 0x80000000u;
  if ((ae - 1 >= NORMAL) | (be - 1 >= NORMAL)) return any_div(a, b);
  ulong x = SIG(ah, LO(a)), y = SIG(bh, LO(b));
  float top = (float)(uint)(y >> 21), inv = native_recip(top);
  bool good = fabs(inv * top - 1.0f) < 0x1p-18f;
  inv *= 0x1p22f;
  int d = (int)rint((float)(int)(x >> 25) * inv * 2.0f);
  long r = (x << 19) - times(y, d);
  ulong q = (ulong)(uint)d << 18;
  d = (int)rint((float)(int)(r >> 25) * inv);
  r = (r << 18) - times(y, d);
  q = (q + (ulong)(long)d) << 18;
  d = (int)rint((float)(int)(r >> 25) * inv);
  r = (r << 18) - times(y, d);
  q += (ulong)(long)d;
  bool under = r < 0;
  r += under ? y : 0, q -= (ulong)under;
  uint e = ae - be + 1023;
  if (!(good & ((ulong)r < y) & (e - 2 < NORMAL - 1))) return any_div(a, b);
  bool low = !(HI(q) & 0x800000u);
  q += low ? q : 0, e -= low;
  return round_normal(sign, e, q | (ulong)(r != 0));
}

// The same for the square root: s is it if and only if 0 <= x - s * s <= 2 * s. With an estimate
// right to 18 bits, no digit is off by more than 9, and what is left stays below 2^61.
CF D __mcl_dsqrt(D a) {
  uint ah = HI(a);
  if (ah - 0x100000u >= NORMAL << 20) return any_sqrt(a); // negative ones too
  uint e = ah >> 20;
  ulong x = SIG(ah, LO(a));
  x += e & 1 ? 0 : x;
  // The root of x * 2^58: 20 bits of it, then twice 18 more.
  float top = (float)(uint)(x >> 22), inv = native_rsqrt(top), root = top * inv;
  bool good = fabs(root * inv - 1.0f) < 0x1p-17f;
  uint s0 = (uint)rint(root * 16.0f);
  inv *= 64.0f;
  long r = x - (WIDE(s0, s0) << 14);
  int d = (int)rint((float)(int)(r >> 7) * inv);
  r = (r << 22) - times(((ulong)s0 << 19) + (ulong)(long)d, d);
  ulong s = ((ulong)s0 << 18) + (ulong)(long)d;
  d = (int)rint((float)(int)(r >> 12) * inv * 2.0f);
  r = (r << 36) - times((s << 19) + (ulong)(long)d, d);
  s = (s << 18) + (ulong)(long)d;
  bool under = r < 0;
  s -= (ulong)under;
  ulong twice = s << 1;
  r += under ? twice + 1 : 0;
  if (!(good & ((ulong)r <= twice))) return any_sqrt(a);
  return round_normal(0, (e + 1023) >> 1, s | (ulong)(r != 0));
}

// a * b + c, rounded once. The sum is in 128 bits, the leading bit of the one with the larger
// exponent at 116 (or 115, of a product), with room above it.
CF D __mcl_dfma(D a, D b, D c) {
  uint ah = HI(a), bh = HI(b), ch = HI(c), ae = EXP(ah), be = EXP(bh), ce = EXP(ch);
  if ((ae - 1 >= NORMAL) | (be - 1 >= NORMAL) | (ce > NORMAL)) return any_fma(a, b, c);
  ulong ph, pl;
  product(SIG(ah, LO(a)), SIG(bh, LO(b)) << 11, &ph, &pl);
  int pe = (int)(ae + be) - 1022;
  ulong cm = JOIN((ch & 0xfffff) | (ce ? 0x100000 : 0), LO(c));
  ce = ce ? ce : 1; // zero and the subnormals, as in __mcl_dadd
  int n = pe - (int)ce;
  bool product_first = n >= 0;
  int e = product_first ? pe : (int)ce;
  ulong xh = product_first ? ph : cm, xl = product_first ? pl : 0;
  uint y3 = product_first ? HI(cm) : HI(ph), y2 = product_first ? LO(cm) : LO(ph);
  uint y1 = product_first ? 0 : HI(pl), y0 = product_first ? 0 : LO(pl);
  // Down by n: whole words, one too many, and then up by less than a word.
  n = product_first ? n : -n;
  n = n < 127 ? n : 127;
  uint words = (uint)(n + 31) >> 5, p = pow2(-n & 31), rest = 0, last = 0;
  bool t = words & 4;
  rest = t ? y2 | y1 | y0 : 0, last = t ? y3 : 0;
  y3 = t ? 0 : y3, y2 = t ? 0 : y2, y1 = t ? 0 : y1, y0 = t ? 0 : y0;
  t = words & 2;
  rest |= t ? y0 : 0, last = t ? y1 : last;
  y0 = t ? y2 : y0, y1 = t ? y3 : y1, y2 = t ? 0 : y2, y3 = t ? 0 : y3;
  t = words & 1;
  rest |= t ? last : 0, last = t ? y0 : last;
  y0 = t ? y1 : y0, y1 = t ? y2 : y1, y2 = t ? y3 : y2, y3 = t ? 0 : y3;
  ulong w = WIDE(last, p);
  rest |= LO(w);
  w = WIDE(y0, p) + HI(w), y0 = LO(w);
  w = WIDE(y1, p) + HI(w);
  ulong yl = JOIN(LO(w), y0), yh = WIDE(y2, p) + HI(w);
  yh = JOIN(HI(yh) + y3 * p, LO(yh));
  // Plus or minus that.
  uint sign = (ah ^ bh) & 0x80000000u;
  bool minus = (sign ^ ch) >> 31;
  sign = product_first ? sign : ch & 0x80000000u;
  yl = minus ? ~yl : yl, yh = minus ? ~yh : yh;
  ulong rl = xl + yl, rh = xh + yh + (ulong)(rl < xl), one = minus & (rest == 0);
  rl += one, rh += (ulong)(rl < one);
  if (HI(rh) >> 31) { // which only happens where nothing was shifted out
    rl = -rl, rh = ~rh + (ulong)(rl == 0);
    sign ^= 0x80000000u;
  }
  if (!(rh | rl)) return any_fma(a, b, c); // for the sign of zero
  // The leading bit goes to 127.
  uint r3 = HI(rh), r2 = LO(rh), r1 = HI(rl), r0 = LO(rl);
  uint s = 0;
  t = !(r3 | r2);
  r3 = t ? r1 : r3, r2 = t ? r0 : r2, r1 = t ? 0 : r1, r0 = t ? 0 : r0, s = t ? 64 : 0;
  t = !r3;
  r3 = t ? r2 : r3, r2 = t ? r1 : r2, r1 = t ? r0 : r1, r0 = t ? 0 : r0, s = t ? s + 32 : s;
  uint k = clz(r3);
  p = pow2(k);
  rest |= r0;
  w = WIDE(r1, p), rest |= LO(w);
  w = WIDE(r2, p) + HI(w);
  r3 = r3 * p + HI(w), r2 = LO(w);
  e += 10 - (int)(s + k);
  if ((uint)e >= NORMAL) return any_fma(a, b, c);
  ulong m = JOIN(r3, r2) >> 11;
  m = JOIN(HI(m) + ((uint)e << 20), LO(m)) + (ulong)((r2 & 0x7ff) > 0x400 - (uint)((rest | (LO(m) & 1)) != 0));
  return JOIN(HI(m) | sign, LO(m));
}

// --- Comparison ----------------------------------------------------------------------------

// 0: equal, 1: greater, 2: less, 3: unordered. LLVM's fcmp predicates are masks of those.
CF int __mcl_dcmp(D a, D b) {
  ulong aa = a & ~SIGN, ba = b & ~SIGN;
  if (aa > INF || ba > INF) return 3;
  if (!(aa | ba)) return 0;
  long x = a & SIGN ? -(long)aa : (long)aa, y = b & SIGN ? -(long)ba : (long)ba;
  return x == y ? 0 : x > y ? 1 : 2;
}

CF D __mcl_dminnum(D a, D b) {
  int c = __mcl_dcmp(a, b);
  if (c == 3) return (a & ~SIGN) > INF ? ((b & ~SIGN) > INF ? a | QUIET : b) : a;
  return c == 1 ? b : c == 0 && (b & SIGN) ? b : a;
}
CF D __mcl_dmaxnum(D a, D b) {
  int c = __mcl_dcmp(a, b);
  if (c == 3) return (a & ~SIGN) > INF ? ((b & ~SIGN) > INF ? a | QUIET : b) : a;
  return c == 2 ? b : c == 0 && (a & SIGN) ? b : a;
}
CF D __mcl_dminimum(D a, D b) {
  int c = __mcl_dcmp(a, b);
  if (c == 3) return ((a & ~SIGN) > INF ? a : b) | QUIET;
  return c == 1 ? b : c == 0 && (b & SIGN) ? b : a;
}
CF D __mcl_dmaximum(D a, D b) {
  int c = __mcl_dcmp(a, b);
  if (c == 3) return ((a & ~SIGN) > INF ? a : b) | QUIET;
  return c == 2 ? b : c == 0 && (a & SIGN) ? b : a;
}

// The bit of LLVM's FPClassTest that x has.
CF int __mcl_dclass(D x) {
  ulong a = x & ~SIGN;
  bool neg = x >> 63;
  if (a > INF) return a & QUIET ? 1 : 0;
  if (a == INF) return neg ? 2 : 9;
  if (!a) return neg ? 5 : 6;
  if (a < ONE) return neg ? 4 : 7;
  return neg ? 3 : 8;
}

// --- Conversions ---------------------------------------------------------------------------

static D any_f2d(uint f) {
  ulong sign = (ulong)(f & 0x80000000u) << 32;
  int e = f >> 23 & 0xff;
  ulong m = f & 0x7fffff;
  if (e == 0xff) return sign | INF | m << 29 | (m ? QUIET : 0);
  if (!e) {
    if (!m) return sign;
    int s = (int)clz((uint)m) - 8;
    m = (m << s) & 0x7fffff, e = 1 - s;
  }
  return sign | (ulong)(e - 127 + 1023) << 52 | m << 29;
}

CF D __mcl_f2d(uint f) {
  uint a = f & 0x7fffffffu;
  if (a - 0x800000u >= 0x7f000000u) return any_f2d(f); // zero and all that is not normal
  return JOIN((f & 0x80000000u) | ((a >> 3) + ((1023 - 127) << 20)), f << 29);
}

static uint any_d2f(D d) {
  uint sign = (uint)(d >> 32) & 0x80000000u;
  ulong a = d & ~SIGN;
  if (a > INF) return sign | 0x7fc00000u | (uint)((a & FRAC) >> 29);
  if (a == INF) return sign | 0x7f800000u;
  if (!a) return sign;
  int e = a >> 52;
  ulong m = a & FRAC;
  if (!e) e = normalize(&m);
  ulong sig = shr_sticky(m | ONE, 26); // the leading bit at 26
  e += 127 - 1023;
  if (e >= 0xff) return sign | 0x7f800000u;
  if (e <= 0) sig = shr_sticky(sig, (uint)min(1 - e, 64)), e = 0;
  uint rest = sig & 7, r = sign | (uint)e << 23 | ((uint)(sig >> 3) & 0x7fffff);
  if (rest > 4 || (rest == 4 && (r & 1))) r++;
  return r;
}

CF uint __mcl_d2f(D d) {
  uint h = HI(d), l = LO(d), a = h & 0x7fffffffu;
  if (a - 0x38100000u >= 0x47f00000u - 0x38100000u) return any_d2f(d); // of the floats' normal exponents
  uint r = (a << 3 | l >> 29) - ((1023 - 127) << 23), rest = l & 0x1fffffffu;
  r += rest > 0x10000000u - (r & 1); // into the exponent if it carries, and on to infinity
  return (h & 0x80000000u) | r;
}

CF ushort __mcl_d2h(D d) {
  ushort sign = (ushort)(d >> 48) & 0x8000;
  ulong a = d & ~SIGN;
  if (a > INF) return sign | 0x7e00 | (ushort)((a & FRAC) >> 42);
  if (a == INF) return sign | 0x7c00;
  if (!a) return sign;
  int e = a >> 52;
  ulong m = a & FRAC;
  if (!e) e = normalize(&m);
  ulong sig = shr_sticky(m | ONE, 39); // the leading bit at 13
  e += 15 - 1023;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) sig = shr_sticky(sig, (uint)min(1 - e, 64)), e = 0;
  uint rest = sig & 7, r = sign | (uint)e << 10 | ((uint)(sig >> 3) & 0x3ff);
  if (rest > 4 || (rest == 4 && (r & 1))) r++;
  return (ushort)r;
}

static inline D from_magnitude(ulong x, ulong sign) {
  if (!x) return sign;
  int m = 63 - (int)clz(x);
  return round_pack(sign, m + 1023, m > 55 ? shr_sticky(x, (uint)(m - 55)) : x << (55 - m));
}
CF D __mcl_u2d(ulong x) { return from_magnitude(x, 0); }
CF D __mcl_i2d(long x) { return x < 0 ? from_magnitude(-(ulong)x, SIGN) : from_magnitude((ulong)x, 0); }

// Toward zero. Out of range saturates, and NaN is 0, which LLVM leaves open and its saturating
// conversions ask for.
CF long __mcl_d2i(D d) {
  ulong a = d & ~SIGN;
  if (a > INF) return 0;
  int e = (int)(a >> 52) - 1023;
  if (e < 0) return 0;
  if (e >= 63) return d & SIGN ? LONG_MIN : LONG_MAX;
  ulong m = (a & FRAC) | ONE, v = e >= 52 ? m << (e - 52) : m >> (52 - e);
  return d & SIGN ? -(long)v : (long)v;
}
CF ulong __mcl_d2u(D d) {
  ulong a = d & ~SIGN;
  if (a > INF) return 0;
  int e = (int)(a >> 52) - 1023;
  if (e < 0) return 0;
  if (d & SIGN) return 0;
  if (e >= 64) return ULONG_MAX;
  ulong m = (a & FRAC) | ONE;
  return e >= 52 ? m << (e - 52) : m >> (52 - e);
}

// --- Rounding to integers ------------------------------------------------------------------

#define EXPONENT(x) ((int)((x) >> 52 & 0x7ff) - 1023)

CF D __mcl_dtrunc(D x) {
  int e = EXPONENT(x);
  if (e >= 52) return e == 1024 && (x & FRAC) ? x | QUIET : x;
  if (e < 0) return x & SIGN;
  return x & ~(FRAC >> e);
}
CF D __mcl_dfloor(D x) {
  int e = EXPONENT(x);
  if (e >= 52) return e == 1024 && (x & FRAC) ? x | QUIET : x;
  if (e < 0) return !(x & ~SIGN) ? x : x & SIGN ? 0xbff0000000000000UL : 0;
  ulong m = FRAC >> e;
  if (!(x & m)) return x;
  if (x & SIGN) x += m;
  return x & ~m;
}
CF D __mcl_dceil(D x) {
  int e = EXPONENT(x);
  if (e >= 52) return e == 1024 && (x & FRAC) ? x | QUIET : x;
  if (e < 0) return !(x & ~SIGN) ? x : x & SIGN ? SIGN : 0x3ff0000000000000UL;
  ulong m = FRAC >> e;
  if (!(x & m)) return x;
  if (!(x & SIGN)) x += m;
  return x & ~m;
}
// Halfway away from zero.
CF D __mcl_dround(D x) {
  int e = EXPONENT(x);
  if (e >= 52) return e == 1024 && (x & FRAC) ? x | QUIET : x;
  if (e < 0) return e == -1 ? (x & SIGN) | 0x3ff0000000000000UL : x & SIGN;
  ulong m = FRAC >> e;
  if (!(x & m)) return x;
  x += (ONE >> 1) >> e;
  return x & ~m;
}
// Halfway to even.
CF D __mcl_drint(D x) {
  int e = EXPONENT(x);
  if (e >= 52) return e == 1024 && (x & FRAC) ? x | QUIET : x;
  ulong s = x & SIGN;
  if (e < 0) return (x & ~SIGN) > 0x3fe0000000000000UL ? s | 0x3ff0000000000000UL : s;
  ulong m = FRAC >> e, unit = m + 1, f = x & m, mid = unit >> 1;
  x &= ~m;
  if (f > mid || (f == mid && (x & unit))) x += unit;
  return x;
}

// --- Exponents -----------------------------------------------------------------------------

CF D __mcl_dldexp(D x, int n) {
  ulong a = x & ~SIGN;
  if (a > INF) return x | QUIET;
  if (a == INF || !a) return x;
  int e = a >> 52;
  ulong m = a & FRAC;
  if (!e) e = normalize(&m);
  return round_pack(x & SIGN, e + clamp(n, -4000, 4000), (m | ONE) << 3);
}
// x = m * 2^e with |m| in [0.5, 1): m, then e.
CF D __mcl_dfrexp_m(D x) {
  ulong a = x & ~SIGN;
  if (a > INF) return x | QUIET;
  if (a == INF || !a) return x;
  int e = a >> 52;
  ulong m = a & FRAC;
  if (!e) normalize(&m);
  return (x & SIGN) | 1022UL << 52 | (m & FRAC);
}
CF int __mcl_dfrexp_e(D x) {
  ulong a = x & ~SIGN;
  if (a >= INF || !a) return 0;
  int e = a >> 52;
  ulong m = a & FRAC;
  if (!e) e = normalize(&m);
  return e - 1022;
}
