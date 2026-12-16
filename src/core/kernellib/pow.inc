// One width of pow.cl: T is the float type, I the int one, H the half one, CVT_* conversions.

// ax^(y + y_lo) for finite ax > 0, by log2(ax) as the sum of two floats. y_lo is 0, or what
// rounding y to a float lost. The error is below 2 ulp for results that are normal numbers.
FN static T core(T ax, T y, T y_lo) {
  // ax = m * 2^e with m in [sqrt(1/2), sqrt(2))
  I sub = ax < 0x1p-126f;
  I i = AS_I(sub ? ax * 0x1p24f : ax) - 0x3f3504f3;
  T e = CVT_T((i >> 23) - (sub ? (I)24 : (I)0));
  T m = AS_T((i & 0x7fffff) + 0x3f3504f3);
  // s + s_lo = (m - 1) / (m + 1); ln(m) = 2 * atanh of that
  T f = m - 1.0f, d = m + 1.0f, d_lo = m - (d - 1.0f), r = 1.0f / d;
  T s = f * r, s_lo = (fma(-s, d, f) - s * d_lo) * r, z = s * s;
  T p = s * z * fma(z, fma(z, fma(z, fma(z, (T)0x1.745d18p-4f, (T)0x1.c71c72p-4f), (T)0x1.24924ap-3f), (T)0x1.99999ap-3f), (T)0x1.555556p-2f);
  T t = s * 0x1.7154760000000p+1f, t_lo = fma(s, (T)0x1.7154760000000p+1f, -t) + fma(s, (T)0x1.4ae0c00000000p-25f, (s_lo + p) * 0x1.7154760000000p+1f);
  T l = e + t, l_lo = ((e - l) + t) + t_lo;
  // y * log2(ax) = n + g
  T w = y * l, w_lo = fma(y, l, -w) + fma(y, l_lo, y_lo * l);
  w_lo = fabs(w) < 200.0f ? w_lo : (T)0.0f;
  w = clamp(w, -200.0f, 200.0f);
  T n = rint(w);
  I k = CVT_I(n), k1 = k >> 1;
  return exp2((w - n) + w_lo) * AS_T((k1 + 127) << 23) * AS_T((k - k1 + 127) << 23);
}

CONSTFN T pow(T x, T y) {
  if (__mcl_is_fast()) return AIR_POW(x, y);
  T ax = fabs(x), ay = fabs(y), r = core(ax, y, 0.0f);
  I whole = rint(y) == y, odd = whole && ay < 0x1p24f && (CVT_I(y) & 1) != 0;
  r = ax == 0.0f || ax == INFINITY ? ((ax == 0.0f) == (y < 0.0f) ? (T)INFINITY : (T)0.0f) : r;
  r = odd ? copysign(r, x) : r;
  r = x < 0.0f && ax != INFINITY && !whole ? (T)NAN : r;
  r = ax == 1.0f && ay == INFINITY ? (T)1.0f : r;
  r = isnan(x) || isnan(y) ? (T)NAN : r;
  return x == 1.0f || y == 0.0f ? (T)1.0f : r;
}

CONSTFN T powr(T x, T y) {
  if (__mcl_is_fast()) return AIR_POWR(x, y);
  T r = core(x, y, 0.0f);
  r = x == 0.0f || x == INFINITY ? (y == 0.0f ? (T)NAN : (x == 0.0f) == (y < 0.0f) ? (T)INFINITY : (T)0.0f) : r;
  r = x == 1.0f ? (fabs(y) == INFINITY ? (T)NAN : (T)1.0f) : r;
  return x < 0.0f || isnan(x) || isnan(y) ? (T)NAN : r;
}

CONSTFN T pown(T x, I n) {
  T ax = fabs(x), y = CVT_T(n), r = core(ax, y, CVT_T(n - CVT_I_SAT(y)));
  r = ax == 0.0f || ax == INFINITY ? ((ax == 0.0f) == (n < 0) ? (T)INFINITY : (T)0.0f) : r;
  r = (n & 1) != 0 ? copysign(r, x) : r;
  r = isnan(x) ? x : r;
  return n == 0 ? (T)1.0f : r;
}

CONSTFN T rootn(T x, I n) {
  // 1 / n as two floats. For an n that is not exact as a float the result is 1 anyway.
  T d = CVT_T(n), y = 1.0f / d, ax = fabs(x), r = core(ax, y, fma(-y, d, 1.0f) * y);
  r = ax == 0.0f || ax == INFINITY ? ((ax == 0.0f) == (n < 0) ? (T)INFINITY : (T)0.0f) : r;
  I odd = (n & 1) != 0;
  r = odd ? copysign(r, x) : r;
  return isnan(x) || n == 0 || (!odd && x < 0.0f) ? (T)NAN : r;
}

CONSTFN H pow(H x, H y) { return CVT_H(pow(CVT_T(x), CVT_T(y))); }
CONSTFN H powr(H x, H y) { return CVT_H(powr(CVT_T(x), CVT_T(y))); }
CONSTFN H pown(H x, I n) { return CVT_H(pown(CVT_T(x), n)); }
CONSTFN H rootn(H x, I n) { return CVT_H(rootn(CVT_T(x), n)); }
