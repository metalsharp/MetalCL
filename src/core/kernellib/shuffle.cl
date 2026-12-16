// shuffle and shuffle2. libclc picks each element with a switch, which is 3 times as slow, and
// with 16 elements in a loop it crashes Metal's compiler. Here the vectors are put in private
// memory and indexed.
#include "mcl.h"

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SHUFFLE(T, U, N, R)                                            \
  __attribute__((overloadable)) T##R shuffle(T##N x, U##R m) {        \
    union { T##N v; T e[N]; } a;                                       \
    a.v = x;                                                           \
    T##R r;                                                            \
    for (int i = 0; i < R; i++) r[i] = a.e[(uint)m[i] & (N - 1)];      \
    return r;                                                          \
  }                                                                    \
  __attribute__((overloadable)) T##R shuffle2(T##N x, T##N y, U##R m) { \
    union { T##N v[2]; T e[2 * N]; } a;                                \
    a.v[0] = x, a.v[1] = y;                                            \
    T##R r;                                                            \
    for (int i = 0; i < R; i++) r[i] = a.e[(uint)m[i] & (2 * N - 1)];  \
    return r;                                                          \
  }
#define MASKS(T, U, N) SHUFFLE(T, U, N, 2) SHUFFLE(T, U, N, 4) SHUFFLE(T, U, N, 8) SHUFFLE(T, U, N, 16)
#define TYPE(T, U) MASKS(T, U, 2) MASKS(T, U, 4) MASKS(T, U, 8) MASKS(T, U, 16)

TYPE(char, uchar)
TYPE(uchar, uchar)
TYPE(short, ushort)
TYPE(ushort, ushort)
TYPE(half, ushort)
TYPE(int, uint)
TYPE(uint, uint)
TYPE(float, uint)
TYPE(long, ulong)
TYPE(ulong, ulong)
TYPE(double, ulong)
