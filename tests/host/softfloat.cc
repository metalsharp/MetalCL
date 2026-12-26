// The double precision of the kernel library (src/core/kernellib/softfloat.cl) on this machine's
// processor, against that of MetalCL 1.4.0 (softfloat_1.4.0.cl) and the processor's own doubles.
// Needs no GPU, no LLVM and no Mac: both files are OpenCL C that is C++ too, given a few names.
//
//   clang++ -std=c++20 -O2 -ffp-contract=off -pthread tests/host/softfloat.cc -o softfloat && ./softfloat
//   ./softfloat [ROUNDS] [SEED]      ROUNDS: millions of random rounds (default 40). SEED: default 1.
//
// Every function of the file has to give what 1.4.0's gave, in every bit, those of NaNs included.
// The processor's results have to be the same too, but any NaN is as good as another there.
// Division and square root start from the GPU's estimates of 1/x and 1/sqrt(x), of which OpenCL
// promises nothing. So they are tested with wrong ones as well, which must not change any result.
#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <thread>
#include <vector>

// --- OpenCL C's names -----------------------------------------------------------------------

#define MCL_H // not mcl.h, which is for the GPU
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
static_assert(sizeof(ulong) == 8 && sizeof(long) == 8);

static thread_local float estimate_error = 0; // relative, of the two estimates

namespace cl {
inline uint clz(uint x) { return x ? __builtin_clz(x) : 32; }
inline ulong clz(ulong x) { return x ? __builtin_clzl(x) : 64; }
inline ulong mul_hi(ulong a, ulong b) { return (ulong)((unsigned __int128)a * b >> 64); }
inline int min(int a, int b) { return a < b ? a : b; }
inline int clamp(int x, int a, int b) { return x < a ? a : x > b ? b : x; }
inline float as_float(uint x) { return std::bit_cast<float>(x); }
inline float cl_rint(float x) { return std::nearbyintf(x); }
inline float cl_fabs(float x) { return std::fabs(x); }
inline float native_recip(float x) { return 1 / x * (1 + estimate_error); }
inline float native_rsqrt(float x) { return 1 / std::sqrt(x) * (1 + estimate_error); }
} // namespace cl

namespace before {
using namespace cl;
#include "softfloat_1.4.0.cl"
} // namespace before
#undef SIGN
#undef INF
#undef FRAC
#undef ONE
#undef QUIET
#undef QNAN
#undef CF
#undef EXPONENT
#define fabs cl_fabs // the C++ library may have global ones for float too, or only for double
#define rint cl_rint
namespace now {
using namespace cl;
#include "../../src/core/kernellib/softfloat.cl"
} // namespace now
#undef fabs
#undef rint

// --- Comparing ------------------------------------------------------------------------------

static double dbl(ulong x) { return std::bit_cast<double>(x); }
static ulong bits(double x) { return std::bit_cast<ulong>(x); }
static uint bits(float x) { return std::bit_cast<uint>(x); }
static bool isNan(ulong x) { return (x & ~SIGN) > INF; }

static std::atomic<ulong> compared, wrong;
static std::mutex printing;
static thread_local ulong count; // added to `compared` when a thread ends

static void differs(const char *f, const char *than, ulong a, ulong b, ulong c, ulong got, ulong want) {
  if (wrong++ >= 40) return;
  std::lock_guard lock(printing);
  printf("%s(%016lx, %016lx, %016lx) = %016lx, but %016lx %s (error of the estimates: %g)\n", f, a, b, c, got, want, than, estimate_error);
}

static void same(const char *f, ulong got, ulong want, ulong a, ulong b, ulong c) {
  count++;
  if (got != want) differs(f, "in 1.4.0", a, b, c, got, want);
}
static void sameAnd(ulong cpu, const char *f, ulong got, ulong want, ulong a, ulong b, ulong c) {
  same(f, got, want, a, b, c);
  if (got != cpu && !(isNan(got) && isNan(cpu))) differs(f, "on the processor", a, b, c, got, cpu);
}
// Function, the operands to print, and its arguments
#define SAME(f, a, b, c, ...) same(#f, (ulong)now::f(__VA_ARGS__), (ulong)before::f(__VA_ARGS__), a, b, c)
#define SAME_AND(cpu, f, a, b, c, ...) sameAnd((ulong)(cpu), #f, (ulong)now::f(__VA_ARGS__), (ulong)before::f(__VA_ARGS__), a, b, c)

static void add(ulong a, ulong b) {
  SAME_AND(bits(dbl(a) + dbl(b)), __mcl_dadd, a, b, 0, a, b);
  SAME_AND(bits(dbl(a) - dbl(b)), __mcl_dsub, a, b, 0, a, b);
}
static void mul(ulong a, ulong b) { SAME_AND(bits(dbl(a) * dbl(b)), __mcl_dmul, a, b, 0, a, b); }
static void div(ulong a, ulong b) { SAME_AND(bits(dbl(a) / dbl(b)), __mcl_ddiv, a, b, 0, a, b); }
static void root(ulong a) { SAME_AND(bits(std::sqrt(dbl(a))), __mcl_dsqrt, a, 0, 0, a); }
static void fma(ulong a, ulong b, ulong c) { SAME_AND(bits(std::fma(dbl(a), dbl(b), dbl(c))), __mcl_dfma, a, b, c, a, b, c); }
static void toFloat(ulong a) {
  if (isNan(a)) SAME(__mcl_d2f, a, 0, 0, a);
  else SAME_AND(bits((float)dbl(a)), __mcl_d2f, a, 0, 0, a);
}
static void fromFloat(uint a) { SAME_AND(bits((double)std::bit_cast<float>(a)), __mcl_f2d, a, 0, 0, a); }

// What this file has besides. The change that these tests came with left them alone.
static void others(ulong a, ulong b) {
  SAME(__mcl_dcmp, a, b, 0, a, b), SAME(__mcl_dclass, a, 0, 0, a);
  SAME(__mcl_dminnum, a, b, 0, a, b), SAME(__mcl_dmaxnum, a, b, 0, a, b);
  SAME(__mcl_dminimum, a, b, 0, a, b), SAME(__mcl_dmaximum, a, b, 0, a, b);
  SAME(__mcl_d2h, a, 0, 0, a);
  SAME_AND(bits((double)(long)a), __mcl_i2d, a, 0, 0, (long)a), SAME_AND(bits((double)a), __mcl_u2d, a, 0, 0, a);
  SAME(__mcl_d2i, a, 0, 0, a), SAME(__mcl_d2u, a, 0, 0, a);
  SAME(__mcl_dtrunc, a, 0, 0, a), SAME(__mcl_dfloor, a, 0, 0, a), SAME(__mcl_dceil, a, 0, 0, a);
  SAME(__mcl_dround, a, 0, 0, a), SAME(__mcl_drint, a, 0, 0, a);
  SAME(__mcl_dldexp, a, b, 0, a, (int)(b % 5000) - 2500);
  SAME(__mcl_dfrexp_m, a, 0, 0, a), SAME(__mcl_dfrexp_e, a, 0, 0, a);
  // One step for each power of two between the two: only near ones here.
  ulong near = (b & (SIGN | FRAC)) | (std::min<ulong>(a >> 52 & 0x7ff, 2000) + (b >> 52 & 31)) << 52;
  SAME(__mcl_drem, a, near, 0, a, near), SAME(__mcl_drem, near, a, 0, near, a);
}
static void all(ulong a, ulong b, ulong c) {
  add(a, b), mul(a, b), div(a, b), root(a), fma(a, b, c), toFloat(a), fromFloat((uint)b), others(a, b);
}

// --- Operands -------------------------------------------------------------------------------

// Zero, the subnormals' and normals' limits, 1 and its neighbours, 2^53 and thereabouts, the limits of
// float, the largest, infinity, and NaNs: quiet and signalling, with different payloads.
static const ulong kSpecial[] = {
    0, 1, 2, 3, 0x7ffffffffffff, 0x8000000000000, 0x8000000000001, FRAC - 1, FRAC, ONE, ONE + 1, 2 * ONE - 1, 2 * ONE, 2 * ONE + 1, 3 * ONE,
    0x3690000000000000, 0x3690000000000001, 0x36a0000000000000, 0x380fffffe0000000, 0x380fffffefffffff, 0x380ffffff0000000, 0x3810000000000000,
    0x3c90000000000000, 0x3ca0000000000000, 0x3ca0000000000001, 0x3cb0000000000000, 0x3fdfffffffffffff, 0x3fe0000000000000, 0x3fe0000000000001,
    0x3fefffffffffffff, 0x3ff0000000000000, 0x3ff0000000000001, 0x3ff0000010000000, 0x3ff0000030000000, 0x3ff5555555555555, 0x3ff8000000000000,
    0x3fffffffffffffff, 0x4000000000000000, 0x4008000000000000, 0x41dfffffffc00000, 0x41e0000000000000, 0x4330000000000000, 0x4330000000000001,
    0x433fffffffffffff, 0x4340000000000000, 0x43dfffffffffffff, 0x43e0000000000000, 0x43f0000000000000, 0x47efffffe0000000, 0x47efffffefffffff,
    0x47effffff0000000, 0x47f0000000000000, 0x1ff0000000000000, 0x5fefffffffffffff, 0x5ff0000000000000, 0x7fdfffffffffffff, 0x7fe0000000000000,
    0x7feffffffffffffe, 0x7fefffffffffffff, INF, INF + 1, INF + 0x123456789abcd, INF + QUIET - 1, QNAN, QNAN + 1, QNAN + 0x123456789abcd, 0x7fffffffffffffff};
constexpr int kSpecials = std::size(kSpecial);
static ulong special(int i) { return kSpecial[i >> 1] ^ (i & 1 ? SIGN : 0); } // below 2 * kSpecials

// Fractions with few bits, long runs, or both ends.
static const ulong kFraction[] = {0, 1, 2, 3, FRAC, FRAC - 1, FRAC - 2, ONE >> 1, (ONE >> 1) + 1, (ONE >> 1) - 1, 0x5555555555555, 0xaaaaaaaaaaaaa, 0x00000ffffffff, 0xfffff00000000};
constexpr int kFractions = std::size(kFraction);

struct Random {
  ulong s;
  explicit Random(ulong seed) : s(seed * 0x9e3779b97f4a7c15 | 1) { next(), next(); }
  ulong next() { return s ^= s << 13, s ^= s >> 7, s ^= s << 17, s * 0x2545f4914f6cdd1d; }
  int below(int n) { return (int)((next() >> 32) * (ulong)n >> 32); }
  ulong sign() { return next() & SIGN; }
  ulong fraction() {
    ulong m = next() & FRAC, k = 1ul << below(53), l = 1ul << below(53);
    switch (below(10)) {
    case 0: return 0;
    case 1: return m & -k;             // zeros at the end
    case 2: return (m | (k - 1)) & FRAC; // ones at the end
    case 3: return (k ^ l) & FRAC;     // two bits
    case 4: return (k - l) & FRAC;     // one run
    case 5: return (ulong)(below(256) - 128) & FRAC; // next to a power of two
    default: return m;
    }
  }
  ulong make(int exponent) { return sign() | (ulong)std::clamp(exponent, 0, 2046) << 52 | fraction(); }
  // Of any exponent for c < 0, otherwise near c; now and then a special one, or at the ends of the range.
  ulong number(int c) {
    int r = below(1000);
    if (r < 10) return special(below(2 * kSpecials));
    if (r < 40) return make(below(4));
    if (r < 60) return make(2046 - below(4));
    return make(c < 0 ? below(2047) : c + below(129) - 64);
  }
};
static ulong step(ulong x, int by) { return x + (ulong)(long)by; } // to the by-th double after x

// --- The tests ------------------------------------------------------------------------------

// Runs f(i) for all i below n on all processors.
template <class F> static void parallel(const char *what, ulong n, F f) {
  const ulong before_ = compared, bad = wrong, block = std::max<ulong>(1, n / 1024);
  std::atomic<ulong> at{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); t++)
    pool.emplace_back([&] {
      for (ulong i; (i = at.fetch_add(block)) < n;)
        for (ulong k = i; k < std::min(n, i + block); k++) f(k);
      compared += count, count = 0;
    });
  for (auto &t : pool) t.join();
  printf("%-64s %8.1f million results, %lu wrong\n", what, (double)(compared - before_) * 1e-6, (ulong)(wrong - bad));
  fflush(stdout);
}

// Each special value with each other one.
static void specials() {
  const int n = 2 * kSpecials;
  parallel("zeros, subnormals, limits, infinities and NaNs", (ulong)n * n, [&](ulong i) {
    ulong a = special((int)(i / n)), b = special((int)(i % n));
    all(a, b, 0);
    for (int c = 0; c < n; c++) fma(a, b, special(c));
  });
}

// Every distance between two exponents at which anything can happen, at both ends of the range and
// in the middle, with every pair of the fractions above.
static void distances() {
  static const int base[] = {0, 1, 2, 30, 53, 54, 64, 1023, 1024, 1990, 2044, 2045, 2046};
  parallel("sums and differences at every distance of the exponents", std::size(base) * 141, [&](ulong i) {
    int e = base[i / 141], f = e + (int)(i % 141) - 70;
    if (f < 0 || f > 2046) return;
    for (int k = 0; k < kFractions * kFractions * 2; k++) {
      ulong a = (ulong)e << 52 | kFraction[k / 2 % kFractions], b = (ulong)f << 52 | kFraction[k / 2 / kFractions] | (k & 1 ? SIGN : 0);
      add(a, b), add(b, a);
    }
  });
  // For a multiply-add the distance is between the product and what is added.
  static const int first[] = {1, 500, 1023, 1500, 2046}, product[] = {-60, -1, 0, 1, 2, 54, 110, 1023, 1990, 2045, 2046, 2047};
  parallel("multiply-adds at every distance", std::size(first) * std::size(product) * 261, [&](ulong i) {
    int e = first[i / 261 % std::size(first)], p = product[i / 261 / std::size(first)], g = p - e + 1023, h = p + (int)(i % 261) - 130;
    if (g < 0 || g > 2046 || h < 0 || h > 2046) return;
    for (int k = 0; k < kFractions * kFractions * kFractions * 2; k++) {
      int j = k / 2;
      fma((ulong)e << 52 | kFraction[j % kFractions], (ulong)g << 52 | kFraction[j / kFractions % kFractions],
          (ulong)h << 52 | kFraction[j / kFractions / kFractions] | (k & 1 ? SIGN : 0));
    }
  });
}

// Operands whose result is hard: exact, nearly so, half way between two doubles or next to that, or
// what is left when most of it cancels.
static void hard(Random &r) {
  const int c = r.below(2) ? 1023 : 200 + r.below(1650);
  ulong a = r.number(c), b = r.number(c), x;
  // Sums: of near numbers, and of one with another of about half its last place.
  x = step(a, r.below(9) - 4) ^ r.sign(), add(a, x);
  x = r.make((int)(a >> 52 & 0x7ff) - 50 - r.below(8)), add(a, x), add(a, x & ~FRAC);
  // Products plus a number that cancels them, all but, or that decides how they are rounded.
  double p = dbl(a) * dbl(b);
  x = step(bits(p) ^ r.sign(), r.below(5) - 2), fma(a, b, x), fma(a, b, bits(dbl(x) * (r.below(2) ? 0.5 : 2)));
  int e = (int)(bits(p) >> 52 & 0x7ff);
  fma(a, b, r.make(e + r.below(121) - 60)), fma(a, b, r.make(e - 50 - r.below(8)) & ~FRAC);
  fma(a, b, r.sign() | (ulong)r.below(3)); // which matters only for ties, and for subnormal results
  // A power of two times anything: products with nothing below their last place, or exactly a half.
  x = r.make(c) & ~(FRAC >> r.below(3)), mul(a, x), fma(a, x, r.make(c + (int)(a >> 52 & 0x7ff) - 1023 - 50 - r.below(8)));
  // (2^52 + i) (2^53 - 2i + 8) is within 2^30 of 2^105 for this i, so the product ends in long runs.
  fma(r.sign() | (ulong)c << 52 | 134217730, r.sign() | (ulong)c << 52 | (ONE - 2 * 134217730 + 8), r.make(2 * c - 1023 + r.below(121) - 60));
  // Quotients and roots of what was multiplied: exact, next to that, and next to a half.
  ulong u = r.make(1023 + r.below(400) - 200), v = r.make(1023 + r.below(400) - 200);
  x = step(bits(dbl(u) * dbl(v)), r.below(5) - 2), div(x, u), div(u, x);
  x = step(bits(dbl(u) * dbl(u)), r.below(5) - 2), root(x), root(x & ~(ulong)0x3ffffff);
  x = u & ~(ulong)0x7ffffff, root(bits(dbl(x) * dbl(x))), div(bits(dbl(x) * dbl(v & ~(ulong)0x7ffffff)), x);
  // Quotients and products at the edge of the subnormals and of infinity.
  int f = 1 + r.below(2046);
  a = r.make(f), div(a, r.make(r.below(2) ? f + 1023 + r.below(60) - 4 : f - 1023 + r.below(5) - 2)), mul(a, r.make(r.below(2) ? 1023 - f + r.below(60) - 55 : 3070 - f + r.below(5) - 2));
  // Doubles half way between two floats, or next to that.
  x = r.sign() | (ulong)(890 + r.below(270)) << 52 | (r.next() & FRAC & ~(ulong)0x1fffffff);
  toFloat(step(x | 0x10000000, r.below(3) - 1)), toFloat(step(x, r.below(3) - 1));
}

static void random(ulong rounds, ulong seed) {
  parallel("random operands, and those whose results are hard to round", rounds / 64, [&](ulong i) {
    Random r(seed << 32 ^ i);
    for (int k = 0; k < 64; k++) {
      int c = k & 1 ? -1 : 64 + r.below(1920); // of any size, or near each other
      all(r.number(c), r.number(c), r.number(c));
      hard(r);
    }
  });
}

// The largest errors here are beyond what the quotient's digits stand; that has to be noticed.
static void estimates(ulong rounds, ulong seed) {
  static const float error[] = {0x1p-24f, -0x1p-24f, 0x1p-22f, -0x1p-22f, 0x1p-20f, -0x1p-20f, 0x1p-19f, -0x1p-19f, 0x1.fp-19f, -0x1.fp-19f, 0x1.fp-18f, -0x1.fp-18f,
                                0x1p-17f, -0x1p-17f, 0x1p-14f, -0x1p-14f, 0x1p-10f, -0x1p-10f, 0x1p-5f, -0x1p-5f};
  parallel("division and square root with wrong estimates", rounds / 64, [&](ulong i) {
    Random r(~seed << 32 ^ i);
    estimate_error = error[i % std::size(error)];
    for (int k = 0; k < 64; k++) {
      ulong a = r.make(1023 + r.below(1000) - 500), b = r.make(1023 + r.below(1000) - 500);
      div(a, b), root(a & ~SIGN);
      ulong p = step(bits(dbl(a) * dbl(b)), r.below(5) - 2), q = step(bits(dbl(a) * dbl(a)), r.below(5) - 2);
      div(p, a), root(q & ~SIGN);
    }
    estimate_error = 0;
  });
}

static void conversions(ulong rounds) {
  parallel("every float to double", 1ul << 32, [](ulong i) { fromFloat((uint)i); });
  // The doubles half way between a float and the next, and their neighbours; the floats themselves too.
  const ulong stride = std::max<ulong>(1, 400000000 / std::max<ulong>(rounds, 1)) | 1;
  parallel("doubles at and between floats to float", (0x7f800000ul + stride - 1) / stride, [&](ulong i) {
    uint f = (uint)(i * stride);
    double x = std::bit_cast<float>(f), y = f == 0x7f7fffff ? 0x1p128 : (double)std::bit_cast<float>(f + 1);
    ulong half = bits((x + y) / 2), s = i & 1 ? SIGN : 0;
    toFloat(bits(x) ^ s), toFloat(half ^ s), toFloat(step(half, 1) ^ s), toFloat(step(half, -1) ^ s);
  });
}

int main(int argc, char **argv) {
  const ulong rounds = (ulong)((argc > 1 ? atof(argv[1]) : 40) * 1e6), seed = argc > 2 ? strtoul(argv[2], nullptr, 0) : 1;
  specials();
  distances();
  random(rounds, seed);
  estimates(rounds, seed);
  conversions(rounds);
  printf("%s: %.0f million results, %lu wrong\n", wrong ? "WRONG" : "all right", (double)compared * 1e-6, (ulong)wrong);
  return wrong != 0;
}
