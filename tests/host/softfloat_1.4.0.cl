// MetalCL 1.4.0's src/core/kernellib/softfloat.cl, for tests/host/softfloat.cc and tests/gpu/doubles.c
// to compare the present one with. Not a part of the library, and not to be changed: only these lines
// and the #include of mcl.h differ from the original.
//
// Double precision from integer operations: IEEE 754 binary64, rounded to nearest, ties to even,
// with subnormals. Apple's GPUs have no double precision, so MetalCL's compiler (compiler/fp64.cc)
// replaces each operation on doubles with a call of one of these, on the doubles' bits. Metal
// itself moves doubles about as 64-bit values. Nothing here may use a double, or the compiler
// would replace it with a call of itself.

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

CF D __mcl_dadd(D a, D b) {
  ulong aa = a & ~SIGN, ba = b & ~SIGN;
  if (aa - 1 >= INF - 1 || ba - 1 >= INF - 1) { // zero, infinity or NaN
    if (aa > INF) return a | QUIET;
    if (ba > INF) return b | QUIET;
    if (aa == INF) return (a ^ b) == SIGN ? QNAN : a;
    if (ba == INF) return b;
    if (!aa) return ba ? b : a & b; // -0 only for -0 + -0
    if (!ba) return a;
  }
  if (ba > aa) {
    D t = a; a = b; b = t;
    ulong u = aa; aa = ba; ba = u;
  }
  int ae = aa >> 52, be = ba >> 52;
  ulong as = aa & FRAC, bs = ba & FRAC;
  if (!ae) ae = normalize(&as);
  if (!be) be = normalize(&bs);
  as = (as | ONE) << 3;
  bs = shr_sticky((bs | ONE) << 3, (uint)(ae - be));
  if ((a ^ b) & SIGN) {
    as -= bs;
    if (!as) return 0; // exactly: +0
    int s = (int)clz(as) - 8;
    as <<= s, ae -= s;
  } else {
    as += bs;
    if (as & ONE << 4) as = shr_sticky(as, 1), ae++;
  }
  return round_pack(a & SIGN, ae, as);
}

CF D __mcl_dsub(D a, D b) { return __mcl_dadd(a, b ^ SIGN); }

CF D __mcl_dmul(D a, D b) {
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

CF D __mcl_ddiv(D a, D b) {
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

CF D __mcl_dsqrt(D a) {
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
CF D __mcl_dfma(D a, D b, D c) {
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

CF D __mcl_f2d(uint f) {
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

CF uint __mcl_d2f(D d) {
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
