// bfloat16 (SPV_KHR_bfloat16) and 8-bit floating point (SPV_EXT_float8): every conversion to and
// from them, against a search for the nearest value, in all rounding modes, and bfloat16's dot
// product. The kernels are SPIR-V that the program writes. Then cl_intel_bfloat16_conversions.
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define C(x) do { cl_int _e = (x); if (_e) { printf("FAIL line %d: %d\n", __LINE__, _e); exit(1); } } while (0)

typedef struct { const char *name; int bits, encoding, m, bias; uint32_t largest, inf, nan; int integer; } type; // nan: the first one
static const type F32 = {"float", 32, -1}, F16 = {"half", 16, -1}, F64 = {"double", 64, -1}, I32 = {"int", 32, 0, 0, 0, 0, 0, 0, 1},
                  U32 = {"uint", 32, 0, 0, 0, 0, 0, 0, 2}, BF = {"bfloat16", 16, 0, 7, 127, 0x7f7f, 0x7f80, 0x7f81},
                  E4 = {"e4m3", 8, 4214, 3, 7, 0x7e, 0x7f, 0x7f}, E5 = {"e5m2", 8, 4215, 2, 15, 0x7b, 0x7c, 0x7d};

// --- The reference ---
static double value(const type *t, uint32_t a) { // of a magnitude; also of the one after the largest
  uint32_t e = a >> t->m, f = a & ((1u << t->m) - 1);
  return e ? ldexp((1u << t->m) + f, (int)e - t->bias - t->m) : ldexp(f, 1 - t->bias - t->m);
}
static double decoded(const type *t, uint32_t v) {
  uint32_t s = v >> (t->bits - 1), a = v & ((1u << (t->bits - 1)) - 1);
  double r = a >= t->nan ? NAN : a == t->inf ? INFINITY : value(t, a);
  return s ? -r : r;
}
static uint32_t encoded(const type *t, double x, int mode, int saturate) {
  uint32_t s = signbit(x) ? 1u << (t->bits - 1) : 0, lo = 0, hi = t->largest + 1;
  double a = fabs(x);
  if (isnan(x)) return t->nan;
  if (a < value(t, hi)) {
    while (hi - lo > 1) { uint32_t mid = (lo + hi) / 2; if (value(t, mid) <= a) lo = mid; else hi = mid; }
    double below = a - value(t, lo), above = value(t, hi) - a;
    int up = mode == 0 ? below > above || (below == above && lo & 1) : mode == 1 ? 0 : below > 0 && (mode == 2) == !s;
    lo += up;
  } else lo = hi;
  return s | (lo > t->largest ? (saturate ? t->largest : t->inf) : lo);
}

// --- SPIR-V ---
static uint32_t words[1024], count;
static void op(int code, int n, const uint32_t *w) { words[count++] = (uint32_t)(n + 1) << 16 | code; memcpy(words + count, w, n * 4); count += n; }
#define OP(code, ...) do { uint32_t _w[] = {__VA_ARGS__}; op(code, sizeof _w / 4, _w); } while (0)
static void text(int code, uint32_t a, uint32_t b, int ids, const char *s, uint32_t last) {
  uint32_t w[16] = {a, b}, n = ids + strlen(s) / 4 + 1; memcpy(w + ids, s, strlen(s)); if (last) w[n++] = last; op(code, n, w);
}
static void declare(uint32_t id, const type *t) {
  if (t->integer) OP(21, id, t->bits, 0); else if (t->encoding < 0) OP(22, id, t->bits); else OP(22, id, t->bits, t->encoding);
}
// kernel void k(global IN *in, global OUT *out) { out[i] = convert(in[i]); }, or dot(in[2 * i], in[2 * i + 1]).
static size_t module(const type *from, const type *to, int n, int mode, int saturate, int dot) {
  enum { FN = 1, GID, VOID, ULONG, V3, PV3, IN, OUT, INV, OUTV, PIN, POUT, FT, A, B, ENTRY, G, I, PA, X, R, PB, I2, I3, PA2, Y, ONE, TWO, UINT, END };
  uint32_t head[] = {0x07230203, 0x00010400, 0, END, 0}, in = n > 1 ? INV : IN, out = n > 1 && !dot ? OUTV : OUT, a = log2(from->bits / 8 * (n == 3 ? 4 : n)), b = log2(to->bits / 8 * (n == 3 ? 4 : dot ? 1 : n));
  memcpy(words, head, sizeof head); count = 5;
  static const uint32_t caps[] = {4, 5, 6, 7, 9, 10, 11, 22, 39, 5116, 5117, 4212}; // Addresses, Linkage, Kernel...
  for (int i = 0; i < 12; i++) OP(17, caps[i]);
  text(10, 0, 0, 0, "SPV_KHR_bfloat16", 0); text(10, 0, 0, 0, "SPV_EXT_float8", 0);
  OP(14, 2, 2); text(15, 6, FN, 2, "k", GID);
  OP(71, GID, 11, 28);
  if (mode) OP(71, R, 39, mode);
  if (saturate) OP(71, R, 4216);
  OP(19, VOID); OP(21, ULONG, 64, 0); OP(23, V3, ULONG, 3); OP(32, PV3, 1, V3);
  declare(IN, from); if (from != to) declare(OUT, to);
  uint32_t o = from != to ? OUT : IN; if (out == OUT) out = o;
  if (n > 1) { OP(23, INV, IN, n); if (!dot) OP(23, OUTV, o, n); }
  OP(32, PIN, 5, in); OP(32, POUT, 5, out); OP(33, FT, VOID, PIN, POUT); OP(43, ULONG, ONE, 1, 0); OP(59, PV3, GID, 1);
  OP(54, VOID, FN, 0, FT); OP(55, PIN, A); OP(55, POUT, B); OP(248, ENTRY);
  OP(61, V3, G, GID, 2, 32); OP(81, ULONG, I, G, 0);
  if (dot) { OP(128, ULONG, I2, I, I); OP(128, ULONG, I3, I2, ONE); }
  OP(70, PIN, PA, A, dot ? I2 : I); OP(61, in, X, PA, 2, 1u << a);
  if (dot) { OP(70, PIN, PA2, A, I3); OP(61, in, Y, PA2, 2, 1u << a); OP(148, out, R, X, Y); }
  else OP(from->integer ? (from->integer == 1 ? 111 : 112) : to->integer ? (to->integer == 1 ? 110 : 109) : 115, out, R, X);
  OP(70, POUT, PB, B, I); OP(62, PB, R, 2, 1u << b); op(253, 0, 0); op(56, 0, 0);
  return count * 4;
}
#undef OP

static cl_context ctx; static cl_command_queue q; static cl_device_id dev; static int bad, checks;
static void run(cl_program p, const char *name, const void *in, size_t ni, void *out, size_t no, size_t items) {
  cl_int e = clBuildProgram(p, 1, &dev, "", 0, 0);
  if (e) { static char l[8192]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof l, l, 0); printf("FAIL build: %s\n", l); exit(1); }
  cl_kernel k = clCreateKernel(p, name, &e); C(e);
  cl_mem a = clCreateBuffer(ctx, CL_MEM_COPY_HOST_PTR, ni, (void *)in, &e), b = clCreateBuffer(ctx, 0, no, 0, &e); C(e);
  C(clSetKernelArg(k, 0, sizeof a, &a)); C(clSetKernelArg(k, 1, sizeof b, &b));
  C(clEnqueueNDRangeKernel(q, k, 1, 0, &items, 0, 0, 0, 0)); C(clEnqueueReadBuffer(q, b, 1, 0, no, out, 0, 0, 0));
  clReleaseMemObject(a); clReleaseMemObject(b); clReleaseKernel(k); clReleaseProgram(p);
}
static cl_program il(size_t size) { cl_int e; cl_program p = clCreateProgramWithIL(ctx, words, size, &e); C(e); return p; }
static uint64_t bits(const void *p, int n, size_t i) { uint64_t v = 0; memcpy(&v, (const char *)p + i * n / 8, n / 8); return v; }
static double number(const type *t, uint64_t v) {
  if (t->integer) return t->integer == 1 ? (double)(int32_t)v : (double)(uint32_t)v;
  if (t->encoding >= 0) return decoded(t, v);
  if (t->bits == 64) { double d; memcpy(&d, &v, 8); return d; }
  if (t->bits == 32) { float f; memcpy(&f, &v, 4); return f; }
  __fp16 h; memcpy(&h, &v, 2); return h;
}
static int same(const type *t, uint64_t got, double x, int mode, int saturate) {
  if (t->integer) return !(fabs(x) < 2e9 && (t->integer == 1 || x > -1)) || (t->integer == 1 ? (int32_t)got == (int32_t)x : (uint32_t)got == (uint32_t)x);
  if (t->encoding < 0) { double g = number(t, got); return isnan(x) ? isnan(g) : t->bits == 16 ? (__fp16)x == g : x == g && signbit(x) == signbit(g); }
  uint32_t want = encoded(t, t == &BF ? (float)x : x, mode, saturate);
  return isnan(x) ? (got & ((1u << (t->bits - 1)) - 1)) >= t->nan : got == want;
}
#define N (1 << 18)
static void convert(const type *from, const type *to, int n, int mode, int saturate) {
  static uint64_t in[N], out[N]; size_t lanes = n == 3 ? 4 : n, per = from->bits / 8, total = N;
  memset(in, 0, sizeof in);
  srand(1);
  for (size_t i = 0; i < total; i++) {
    uint64_t v = (uint64_t)rand() << 33 ^ (uint64_t)rand() << 16 ^ rand();
    const type *t = to->encoding >= 0 ? to : from;
    if (from->encoding < 0 && !from->integer && from->bits > 16 && i < total / 4 * 3) { // at a value, or half way between two, or next to that
      uint32_t a = t->bits == 8 ? i / 16 % (t->largest + 2) : rand() % (t->largest + 1); double d = value(t, a);
      if (i & 1) d = (d + value(t, a + 1)) / 2;
      if (from->bits == 32) { float f = d; if (i & 4) f = nextafterf(f, i & 8 ? INFINITY : 0); d = f; } else if (i & 4) d = nextafter(d, i & 8 ? INFINITY : 0);
      if (i & 2) d = -d;
      if (from->bits == 32) { float f = d; v = 0; memcpy(&v, &f, 4); } else memcpy(&v, &d, 8);
    } else if (from->integer && i < total / 2) v = i & 1 ? i / 2 : -(i / 2);
    else if (from->bits <= 16) v = i;
    memcpy((char *)in + i * per, &v, per);
  }
  run(il(module(from, to, n, mode, saturate, 0)), "k", in, total * per, out, total * to->bits / 8, total / lanes);
  int wrong = 0;
  for (size_t i = 0; i < total; i++) {
    if (n == 3 && i % 4 == 3) continue;
    double x = number(from, bits(in, from->bits, i)); uint64_t g = bits(out, to->bits, i);
    if (!same(to, g, x, mode, saturate) && !wrong++) printf("%s to %s, %d wide, mode %d%s: %a (%llx) gave %llx, not %x\n", from->name, to->name, n, mode, saturate ? ", largest" : "", x, (unsigned long long)bits(in, from->bits, i), (unsigned long long)g, to->encoding >= 0 ? encoded(to, to == &BF ? (float)x : x, mode, saturate) : 0);
  }
  checks++; bad += wrong != 0;
  if (wrong) printf("  %d wrong\n", wrong);
}

int main(void) {
  cl_platform_id p; cl_int e; C(clGetPlatformIDs(1, &p, 0)); C(clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 1, &dev, 0));
  ctx = clCreateContext(0, 1, &dev, 0, 0, &e); q = clCreateCommandQueue(ctx, dev, 0, &e);
  const type *small[] = {&BF, &E4, &E5}, *others[] = {&F32, &F16, &F64, &I32, &U32};
  for (int s = 0; s < 3; s++) {
    for (int o = 0; o < 5; o++) {
      convert(small[s], others[o], 1, 0, 0);
      for (int sat = 0; sat < (s ? 2 : 1); sat++) convert(others[o], small[s], 1, 0, sat);
    }
    for (int mode = 1; mode < 4; mode++) for (int sat = 0; sat < (s ? 2 : 1); sat++) convert(&F32, small[s], 1, mode, sat);
    for (int o = 0; o < 3; o++) if (o != s) convert(small[s], small[o], 1, 0, 0);
    for (int n = 2; n <= 16; n = n == 3 ? 4 : n == 2 ? 3 : n * 2) { convert(&F32, small[s], n, 0, 0); convert(small[s], &F32, n, 0, 0); convert(&I32, small[s], n, 0, 0); }
  }
  { // whole numbers, so that the sum is exact before it is rounded
    static uint16_t in[2 * 4 * 4096], out[4096];
    for (int i = 0; i < 2 * 4 * 4096; i++) in[i] = encoded(&BF, rand() % 255 - 127, 0, 0);
    run(il(module(&BF, &BF, 4, 0, 0, 1)), "k", in, sizeof in, out, sizeof out, 4096);
    int wrong = 0;
    for (int i = 0; i < 4096; i++) { double d = 0; for (int j = 0; j < 4; j++) d += decoded(&BF, in[i * 8 + j]) * decoded(&BF, in[i * 8 + 4 + j]); if (decoded(&BF, out[i]) != decoded(&BF, encoded(&BF, d, 0, 0))) wrong++; }
    if (wrong) printf("dot: %d wrong\n", wrong);
    checks++; bad += wrong != 0;
  }
  for (int n = 1; n <= 16; n *= 2) {
    static uint32_t in[N]; static uint16_t mid[N]; static float back[N]; char src[1024], w[4] = ""; if (n > 1) sprintf(w, "%d", n);
    for (int i = 0; i < N; i++) in[i] = (uint32_t)rand() << 1 ^ rand();
    sprintf(src, "#ifndef cl_intel_bfloat16_conversions\n#error not there\n#endif\nkernel void to(global float%s*a,global ushort%s*b){size_t i=get_global_id(0);b[i]=intel_convert_bfloat16%s_as_ushort%s(a[i]);}\n"
                 "kernel void from(global ushort%s*a,global float%s*b){size_t i=get_global_id(0);b[i]=intel_convert_as_bfloat16%s_float%s(a[i]);}\n", w, w, w, w, w, w, w, w);
    const char *s = src; int wrong = 0;
    run(clCreateProgramWithSource(ctx, 1, &s, 0, &e), "to", in, sizeof in, mid, sizeof mid, N / n);
    run(clCreateProgramWithSource(ctx, 1, &s, 0, &e), "from", mid, sizeof mid, back, sizeof back, N / n);
    for (int i = 0; i < N; i++) { float f; memcpy(&f, in + i, 4); if (!same(&BF, mid[i], f, 0, 0) || !same(&F32, bits(back, 32, i), decoded(&BF, mid[i]), 0, 0)) wrong++; }
    if (wrong) printf("intel_convert, %d wide: %d wrong\n", n, wrong);
    checks++; bad += wrong != 0;
  }
  printf("%s: %d of %d\n", bad ? "WRONG" : "all right", checks - bad, checks);
  return bad != 0;
}
