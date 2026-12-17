# 7. Cooperative matrices

**Decision:** a matrix is a set of Metal's 8x8 SIMD-group matrices, and each of the 32 lanes
holds two neighbouring elements of every 8x8 tile.

**Problem:** `cl_khr_cooperative_matrix` lets a sub-group share one matrix, load, store and
multiply it, and do arithmetic on the elements that each work-item holds. Which elements those
are is up to the implementation. Metal has a type for 8x8 matrices of floating-point numbers
only, and no documented way to get at a lane's elements.

**How:** in AIR such a matrix is a vector of 64, of which a lane's first two elements are its
own. Which ones was measured for each lane. `matrix.cc` uses that order for every type:

- A matrix becomes an array of rows * columns / 32 elements in private memory, or in registers
  once the array is optimized away. Element-wise operations need nothing else.
- Each lane loads and stores its own elements, at any stride and in either layout.
- Multiplication goes tile by tile through Metal's multiply-accumulate.
- Products of 8-bit integers are added up in `float`, which is exact for up to 256 columns, and
  the sum is then added to the accumulator in integers, saturating or wrapping.

SPIRV-LLVM-Translator crashes on an element taken out of a matrix that is a value.
`expandElements` turns those instructions into function calls before the translator sees them.

**Limits:** rows and columns are multiples of 8, and the pipeline must run SIMD groups of 32,
which is checked when a kernel is created.

**Rejected:** the neural accelerators of the M5 and later. Multiplying `half` they are about
twice as fast, and no faster for `float`, but compiled code reaches them only through functions
that Apple does not document.

**Evidence:** the CTS `cl_khr_cooperative_matrix` suite, 22 of 22 on macOS and in both Wines. On
an M6, 256x256 matrices multiply at 4.9 Tflop/s in `float` and 5.1 in `half`.
