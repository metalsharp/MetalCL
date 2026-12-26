// Double precision on the GPU, against that of MetalCL 1.4.0 (tests/host/softfloat_1.4.0.cl), which is compiled
// as a part of the program here, and against the processor's own doubles.
//   doubles [ROUNDS] [SEED] [SOFTFLOAT]   ROUNDS: of 262,144 operands each, for every set of options (default 40).
//   SOFTFLOAT: the path of softfloat_1.4.0.cl, from the root of the sources by default.
// The kernels use doubles as any program does, so this tests what the compiler makes of the kernel library,
// and the GPU's estimates that division and square root start from. tests/host/softfloat.cc tests the
// library's functions alone, in more depth and without a GPU.
// 1.4.0's results have to be the same in every bit, those of NaNs included. For the processor, any NaN will do.
// METALCL_CALLS=1 METALCL_CACHE=0 compiles the functions as calls, which must give the same.
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
#define C(x) do { cl_int _e = (x); if (_e) { printf("FAIL line %d: %d\n", __LINE__, _e); exit(1); } } while (0)
#define N (1 << 18)
#define OPS 13
static const char *const names[OPS] = {"a + b", "a - b", "a * b", "a / b", "sqrt(a)", "fma(a, b, c)", "(float)a", "(double)(float)", "(double)(long)",
                                       "a * b + c", "a.yx / b.yx", "(a + b) * c / a", "a < b"};
// 1.4.0's functions go by other names here, as the library's are linked too. What they take and return are a double's bits.
static const char *const before =
"#define __mcl_dadd old_add\n#define __mcl_dsub old_sub\n#define __mcl_dmul old_mul\n#define __mcl_ddiv old_div\n#define __mcl_dsqrt old_sqrt\n#define __mcl_dfma old_fma\n"
"#define __mcl_drem old_rem\n#define __mcl_dcmp old_cmp\n#define __mcl_dminnum old_minnum\n#define __mcl_dmaxnum old_maxnum\n#define __mcl_dminimum old_minimum\n"
"#define __mcl_dmaximum old_maximum\n#define __mcl_dclass old_class\n#define __mcl_f2d old_f2d\n#define __mcl_d2f old_d2f\n#define __mcl_d2h old_d2h\n#define __mcl_u2d old_u2d\n"
"#define __mcl_i2d old_i2d\n#define __mcl_d2i old_d2i\n#define __mcl_d2u old_d2u\n#define __mcl_dtrunc old_trunc\n#define __mcl_dfloor old_floor\n#define __mcl_dceil old_ceil\n"
"#define __mcl_dround old_round\n#define __mcl_drint old_rint\n#define __mcl_dldexp old_ldexp\n#define __mcl_dfrexp_m old_frexp_m\n#define __mcl_dfrexp_e old_frexp_e\n";
static const char *const kernels =
"\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n"
"kernel void now(global const double *in, global ulong *out) {\n"
"  size_t i = get_global_id(0); double a = in[3 * i], b = in[3 * i + 1], c = in[3 * i + 2]; global ulong *r = out + 13 * i;\n"
"  r[0] = as_ulong(a + b), r[1] = as_ulong(a - b), r[2] = as_ulong(a * b), r[3] = as_ulong(a / b), r[4] = as_ulong(sqrt(a)), r[5] = as_ulong(fma(a, b, c));\n"
"  r[6] = as_uint((float)a), r[7] = as_ulong((double)as_float((uint)as_ulong(b))), r[8] = as_ulong((double)as_long(a));\n"
"  double p = a * b; r[9] = as_ulong(p + c);\n"
"  double2 q = (double2)(b, a) / (double2)(c, b); r[10] = as_ulong(q.x) ^ as_ulong(q.y);\n"
"  double t = a + b; t = t * c; r[11] = as_ulong(t / a);\n"
"  r[12] = (a < b) | (a == b) << 1 | (a >= b) << 2 | (a != b) << 3; }\n"
"kernel void old(global const ulong *in, global ulong *out) {\n"
"  size_t i = get_global_id(0); ulong a = in[3 * i], b = in[3 * i + 1], c = in[3 * i + 2]; global ulong *r = out + 13 * i;\n"
"  r[0] = old_add(a, b), r[1] = old_sub(a, b), r[2] = old_mul(a, b), r[3] = old_div(a, b), r[4] = old_sqrt(a), r[5] = old_fma(a, b, c);\n"
"  r[6] = old_d2f(a), r[7] = old_f2d((uint)b), r[8] = old_i2d((long)a);\n"
"  r[9] = old_add(old_mul(a, b), c); r[10] = old_div(b, c) ^ old_div(a, b); r[11] = old_div(old_mul(old_add(a, b), c), a);\n"
"  int k = old_cmp(a, b); r[12] = (k == 2) | (k == 0) << 1 | (k < 2) << 2 | (k != 0) << 3; }\n";

typedef uint64_t bits;
#define SIGN (1ull << 63)
#define FRACTION ((1ull << 52) - 1)
static double dbl(bits x) { double d; memcpy(&d, &x, 8); return d; }
static bits of(double d) { bits x; memcpy(&x, &d, 8); return x; }
static bits ofFloat(float f) { uint32_t x; memcpy(&x, &f, 4); return x; }
static float flt(uint32_t x) { float f; memcpy(&f, &x, 4); return f; }

static bits state;
static bits next(void) { state ^= state << 13, state ^= state >> 7, state ^= state << 17; return state * 0x2545f4914f6cdd1dull; }
static int below(int n) { return (int)((next() >> 32) * (bits)n >> 32); }
// Fractions with long runs of ones or zeros, or few bits, or none in particular.
static bits fraction(void) {
  bits m = next() & FRACTION, k = 1ull << below(53), l = 1ull << below(53);
  switch (below(9)) {
  case 0: return 0;
  case 1: return m & -k;
  case 2: return (m | (k - 1)) & FRACTION;
  case 3: return (k ^ l) & FRACTION;
  case 4: return (k - l) & FRACTION;
  default: return m;
  }
}
static bits make(int e) { return (next() & SIGN) | (bits)(e < 0 ? 0 : e > 2046 ? 2046 : e) << 52 | fraction(); }
static bits number(int c) { // near an exponent, or of any for -1; now and then zero, a limit, infinity or a NaN, or at the ends of the range
  static const bits odd[] = {0, 1, FRACTION, FRACTION + 1, 0x3ff0000000000000ull, 0x7fefffffffffffffull, 0x7ff0000000000000ull, 0x7ff0000000000001ull,
                             0x7ff0123456789abcull, 0x7ff8000000000000ull, 0x7ff8123456789abcull, 0x7fffffffffffffffull};
  int r = below(1000);
  if (r < 12) return odd[r] ^ (next() & SIGN);
  if (r < 40) return make(r & 1 ? below(4) : 2046 - below(4));
  return make(c < 0 ? below(2047) : c + below(65) - 32);
}
static void operands(bits *p) {
  int c = below(2) ? 1023 : below(2) ? 64 + below(1900) : -1;
  bits a = number(c), b = number(c), d = number(c), s = next() & SIGN;
  switch (below(10)) {
  case 0: b = (a ^ s) + below(9) - 4; break;                                   // a - b cancels
  case 1: b = make((int)(a >> 52 & 0x7ff) - 50 - below(8)) & (s ? ~0ull : ~FRACTION); break; // a + b is near a half of the last place
  case 2: d = (of(dbl(a) * dbl(b)) ^ s) + below(5) - 2; break;                 // a * b + c cancels
  case 3: d = make((int)(of(dbl(a) * dbl(b)) >> 52 & 0x7ff) + below(121) - 60); break;
  case 4: a = of(dbl(b) * dbl(d)) + below(5) - 2; break;                       // a / b is exact, or nearly
  case 5: a = of(dbl(d) * dbl(d)) + below(3) - 1; break;                       // sqrt(a) is
  case 6: a = s | (bits)(890 + below(270)) << 52 | (((next() & FRACTION & ~0x1fffffffull) | 0x10000000) + below(3) - 1); break; // a is half way between two floats
  case 7: b = make(1 + below(2046)), a = make((int)(b >> 52 & 0x7ff) - 1023 + (below(2) ? below(60) - 55 : 2046 + below(5) - 2)); break; // a / b is at the end of the range
  }
  p[0] = a, p[1] = b, p[2] = d;
}

static void processor(const bits *p, bits *r) {
  volatile double a = dbl(p[0]), b = dbl(p[1]), c = dbl(p[2]), t;
  r[0] = of(a + b), r[1] = of(a - b), r[2] = of(a * b), r[3] = of(a / b), r[4] = of(sqrt(a)), r[5] = of(fma(a, b, c));
  r[6] = ofFloat((float)a), r[7] = of((double)flt((uint32_t)p[1])), r[8] = of((double)(int64_t)p[0]);
  t = a * b, r[9] = of(t + c);
  r[10] = of(b / c) ^ of(a / b);
  t = a + b, t = t * c, r[11] = of(t / a);
  r[12] = (a < b) | (a == b) << 1 | (a >= b) << 2 | (a != b) << 3;
}
static int isNan(int op, bits x) { return op == 6 ? (x & 0x7fffffff) > 0x7f800000 : op != 12 && (x & ~SIGN) > 0x7ff0000000000000ull; }
static int isFinite(bits x) { return (x >> 52 & 0x7ff) != 0x7ff; }

static char *readFile(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) { printf("%s: cannot read it. Run this from the root of the sources, or name the file as the third argument.\n", path); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  char *s = malloc(n + 1);
  if (fread(s, 1, n, f) != (size_t)n) exit(2);
  fclose(f); s[n] = 0;
  return s;
}

int main(int argc, char **argv) {
  const int rounds = argc > 1 ? atoi(argv[1]) : 40; const bits seed = argc > 2 ? strtoull(argv[2], 0, 0) : 1;
  char *reference = readFile(argc > 3 ? argv[3] : "tests/host/softfloat_1.4.0.cl");
  cl_platform_id p; cl_device_id d; cl_int e; char text[16384] = "";
  C(clGetPlatformIDs(1, &p, 0)); C(clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 1, &d, 0));
  clGetDeviceInfo(d, CL_DEVICE_NAME, 256, text, 0); printf("%s, ", text); clGetDeviceInfo(d, CL_DRIVER_VERSION, 256, text, 0); printf("driver %s\n", text);
  cl_context c = clCreateContext(0, 1, &d, 0, 0, &e); C(e); cl_command_queue q = clCreateCommandQueue(c, d, 0, &e); C(e);
  cl_mem in = clCreateBuffer(c, CL_MEM_READ_ONLY, N * 24, 0, &e), now = clCreateBuffer(c, CL_MEM_WRITE_ONLY, N * OPS * 8, 0, &e), old = clCreateBuffer(c, CL_MEM_WRITE_ONLY, N * OPS * 8, 0, &e); C(e);
  bits *a = malloc(N * 24), *x = malloc(N * OPS * 8), *y = malloc(N * OPS * 8);
  static const char *const options[] = {"", "-cl-std=CL3.0", "-cl-opt-disable", "-cl-fast-relaxed-math"};
  unsigned long long compared = 0, bad = 0;
  for (int o = 0; o < 4; o++) {
    // Fast maths may take it that there are no infinities, NaNs and negative zeros, and may round differently
    // where there is more than one operation. A single one with ordinary numbers must still be the same.
    const int fast = o == 3;
    const char *source[] = {before, reference, kernels};
    cl_program g = clCreateProgramWithSource(c, 3, source, 0, &e); C(e);
    if (clBuildProgram(g, 1, &d, options[o], 0, 0)) { clGetProgramBuildInfo(g, d, CL_PROGRAM_BUILD_LOG, sizeof text, text, 0); puts(text); return 1; }
    cl_kernel kn = clCreateKernel(g, "now", &e); if (e) { printf("the kernel with doubles, options \"%s\": clCreateKernel gave %d\n", options[o], e); return 1; }
    cl_kernel ko = clCreateKernel(g, "old", &e); if (e) { printf("the kernel of 1.4.0's functions, options \"%s\": clCreateKernel gave %d\n", options[o], e); return 1; }
    C(clSetKernelArg(kn, 0, sizeof in, &in)); C(clSetKernelArg(kn, 1, sizeof now, &now)); C(clSetKernelArg(ko, 0, sizeof in, &in)); C(clSetKernelArg(ko, 1, sizeof old, &old));
    unsigned long long wrong[OPS] = {0}, wrongCpu[OPS] = {0}, n = 0;
    state = (seed * 4 + o) * 0x9e3779b97f4a7c15ull | 1;
    for (int round = 0; round < rounds; round++) {
      for (size_t i = 0; i < N; i++) operands(a + 3 * i);
      const size_t size = N;
      C(clEnqueueWriteBuffer(q, in, CL_TRUE, 0, N * 24, a, 0, 0, 0));
      C(clEnqueueNDRangeKernel(q, kn, 1, 0, &size, 0, 0, 0, 0)); C(clEnqueueNDRangeKernel(q, ko, 1, 0, &size, 0, 0, 0, 0));
      C(clEnqueueReadBuffer(q, now, CL_TRUE, 0, N * OPS * 8, x, 0, 0, 0)); C(clEnqueueReadBuffer(q, old, CL_TRUE, 0, N * OPS * 8, y, 0, 0, 0));
      for (size_t i = 0; i < N; i++) {
        const bits *v = a + 3 * i; bits r[OPS];
        processor(v, r);
        for (int k = 0; k < OPS; k++) {
          bits got = x[OPS * i + k], want = y[OPS * i + k];
          if (fast && (k > 8 || !isFinite(v[0]) || !isFinite(v[1]) || !isFinite(v[2]) || (k != 6 && !isFinite(want)) || !(want & ~SIGN) || (k == 6 && (want & 0x7f800000) == 0x7f800000))) continue;
          if (fast && k == 7 && ((uint32_t)v[1] & 0x7f800000) == 0x7f800000) continue;
          n++;
          if (got != want && wrong[k]++ < 3)
            printf("%s \"%s\": a %016llx, b %016llx, c %016llx gave %016llx, in 1.4.0 %016llx\n", names[k], options[o], (unsigned long long)v[0], (unsigned long long)v[1], (unsigned long long)v[2], (unsigned long long)got, (unsigned long long)want);
          // The one result that is made of two can't be told to be a NaN's.
          if (k == 10 && (isNan(0, of(dbl(v[1]) / dbl(v[2]))) || isNan(0, of(dbl(v[0]) / dbl(v[1]))))) continue;
          if (got != r[k] && !(isNan(k, got) && isNan(k, r[k])) && wrongCpu[k]++ < 3)
            printf("%s \"%s\": a %016llx, b %016llx, c %016llx gave %016llx, on the processor %016llx\n", names[k], options[o], (unsigned long long)v[0], (unsigned long long)v[1], (unsigned long long)v[2], (unsigned long long)got, (unsigned long long)r[k]);
        }
      }
    }
    unsigned long long w = 0;
    for (int k = 0; k < OPS; k++) {
      if (wrong[k] || wrongCpu[k]) printf("  %s: %llu unlike 1.4.0, %llu unlike the processor\n", names[k], wrong[k], wrongCpu[k]);
      w += wrong[k] + wrongCpu[k];
    }
    printf("options \"%s\": %.1f million results, %llu wrong\n", options[o], n * 1e-6, w);
    compared += n, bad += w;
    clReleaseKernel(kn); clReleaseKernel(ko); clReleaseProgram(g);
  }
  printf("%s: %.1f million results, %llu wrong\n", bad ? "WRONG" : "all right", compared * 1e-6, bad);
  return bad != 0;
}
