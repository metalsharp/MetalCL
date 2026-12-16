// atomic_compare_exchange_*. `expected` can be in any address space, whatever the atomic's.
#include "mcl.h"
#include "clc/atomic/clc_atomic_compare_exchange.h"
#include "clc/opencl/utils.h"

#define ONE(NAME, T, AS, EAS)                                                                                              \
  _CLC_OVERLOAD _CLC_DEF bool NAME##_explicit(volatile AS atomic_##T *p, EAS T *expected, T desired, memory_order success, \
                                              memory_order failure, memory_scope scope) {                                  \
    T want = *expected;                                                                                                    \
    T old = __clc_atomic_compare_exchange((AS T *)p, want, desired, success, failure, __opencl_get_clang_memory_scope(scope)); \
    if (SAME_##T(old, want)) return true;                                                                                  \
    *expected = old;                                                                                                       \
    return false;                                                                                                          \
  }                                                                                                                        \
  _CLC_OVERLOAD _CLC_DEF bool NAME##_explicit(volatile AS atomic_##T *p, EAS T *expected, T desired, memory_order success, \
                                              memory_order failure) {                                                      \
    return NAME##_explicit(p, expected, desired, success, failure, memory_scope_device);                                   \
  }                                                                                                                        \
  _CLC_OVERLOAD _CLC_DEF bool NAME(volatile AS atomic_##T *p, EAS T *expected, T desired) {                                \
    return NAME##_explicit(p, expected, desired, memory_order_seq_cst, memory_order_seq_cst, memory_scope_device);         \
  }
#define SPACES(NAME, T) \
  ONE(NAME, T, global, global) ONE(NAME, T, global, local) ONE(NAME, T, global, private) \
  ONE(NAME, T, local, global) ONE(NAME, T, local, local) ONE(NAME, T, local, private)
#define TYPES(NAME) \
  SPACES(NAME, int) SPACES(NAME, uint) SPACES(NAME, float) SPACES(NAME, long) SPACES(NAME, ulong) SPACES(NAME, double)

// The comparison is of the representation, not of the value.
#define SAME_int(a, b) ((a) == (b))
#define SAME_uint(a, b) ((a) == (b))
#define SAME_float(a, b) (as_int(a) == as_int(b))
#define SAME_long(a, b) ((a) == (b))
#define SAME_ulong(a, b) ((a) == (b))
#define SAME_double(a, b) (as_long(a) == as_long(b))

TYPES(atomic_compare_exchange_strong)
TYPES(atomic_compare_exchange_weak)
