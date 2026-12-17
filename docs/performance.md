# Performance

Measured on an Apple M6 (12-core GPU), macOS 27.3, against Apple's OpenCL on the same Mac. The same native arm64 program loads each library in turn; each figure is the best of three runs, taken with the GPU otherwise idle.

"MetalCL's speed" is how many times as fast as Apple it is: above 1 is faster, below 1 is slower.

## Microbenchmarks

The program is [`tests/bench/bench.c`](../tests/bench/bench.c); run it with [`tests/bench/compare.py`](../tests/bench/compare.py).

| Test | Apple | MetalCL | Unit | MetalCL's speed |
| --- | ---: | ---: | --- | ---: |
| Build a program of 22 kernels for the first time | 49.7 | 23.8 | ms | 2.09x |
| Build it again, in the same process | 0.204 | 0.0605 | ms | 3.37x |
| Build a program of one small kernel | 1.92 | 1.31 | ms | 1.47x |
| Enqueue an empty kernel and wait for it | 80.6 | 69.8 | µs | 1.16x |
| Each of many small kernels enqueued together | 1.17 | 0.685 | µs | 1.70x |
| Write a large buffer | 50.5 | 67.1 | GB/s | 1.33x |
| Read it | 50.3 | 67.5 | GB/s | 1.34x |
| Copy it on the GPU | 65.5 | 61.9 | GB/s | 0.94x |
| Fill it | 69.7 | 124 | GB/s | 1.79x |
| Read 64 bytes | 105 | 0.12 | µs | 876x |
| Map and unmap it | 4.66 | 0.158 | µs | 29.49x |
| Multiply-add, `float` | 2,521 | 4,910 | Gop/s | 1.95x |
| The same with `-cl-fast-relaxed-math` | 2,525 | 4,937 | Gop/s | 1.96x |
| Multiply-add, `float4` | 2,621 | 5,196 | Gop/s | 1.98x |
| Multiply-add, `int` | 2,533 | 2,512 | Gop/s | 0.99x |
| Multiply-add, `long` | 400 | 400 | Gop/s | 1.00x |
| Read global memory | 92.2 | 91.8 | GB/s | 1.00x |
| `a = b + s * c` | 128 | 123 | GB/s | 0.97x |
| Random reads | 1.72 | 1.72 | Gread/s | 1.00x |
| Local memory | 1,992 | 2,016 | GB/s | 1.01x |
| `sin cos exp sqrt log pow` | 109 | 130 | Gcall/s | 1.19x |
| The same with `-cl-fast-relaxed-math` | 111 | 326 | Gcall/s | 2.95x |
| The same functions as `native_` | 119 | 413 | Gcall/s | 3.47x |
| Division | 186 | 181 | Gdiv/s | 0.97x |
| N-body | 90.1 | 114 | Ginter/s | 1.27x |
| N-body, fast maths | 90.7 | 113 | Ginter/s | 1.25x |
| Matrix multiplication | 507 | 506 | Gflop/s | 1.00x |
| Sum of a buffer | 61.5 | 62.2 | GB/s | 1.01x |
| Stencil | 9.73 | 11.3 | Gcell/s | 1.16x |
| Mandelbrot set | 2.41 | 2.79 | Gpixel/s | 1.16x |
| SHA-256 | 0.34 | 0.375 | Ghash/s | 1.10x |
| Histogram with atomics | 29.2 | 27.8 | Gatomic/s | 0.95x |
| Image blur | 5.4 | 5.35 | Gpixel/s | 0.99x |

Notes:

- **Reading 64 bytes** and **mapping** are fast because MetalCL's memory is visible to the CPU, so a small read is a copy and a map is free. Apple copies through a staging buffer.
- **`float` arithmetic** is twice as fast because Apple's compiler does not use the GPU's fused multiply-add here; MetalCL's does.
- **Fast and native maths** are quicker because they become the GPU's own fast instructions.
- **Copying a buffer on the GPU** is the one kind that is slightly slower, by a fixed amount per call, with no difference for larger buffers; it is the same Metal blit that Apple uses.

## Programs

- **LuxMark 3.1** (path tracing). Scores, MetalCL against Apple: Hotel 4,451 / 4,248; Microphone 15,375 / 15,124; LuxBall HDR 17,646 / 17,094.
- **darktable 5.6.2**: its 193 integration tests give the same images as Apple's OpenCL, within rounding, in about the same time. (One module, *color reconstruction*, differs on both because its kernel reads a variable before setting it.)
- **hashcat 8.1.0**: cracks the same hashes as Apple's OpenCL, natively and under Wine.
- **Houdini FX 22**: simulations, in seconds, MetalCL against Apple. Vellum cloth 14.7 / 15.8, Vellum fluid 1.79 / 1.96, MPM 5.5 / 8.2, shallow water 1.14 / 1.22, height-field erosion 0.76 / 1.49, Pyro 5.6 / 5.6. The best of three runs each.
- **clpeak**: compute and bandwidth figures match the hardware's limits and Apple's results.

## How the speed is reached

The [AIR decisions](decisions/0002-air.md) explain the compiler. The ones that matter most for speed:

- Kernel arguments are passed in one buffer by GPU address, so there is no per-dispatch argument binding and no 31-buffer limit.
- Commands are batched into few Metal command buffers and committed together.
- Loops that contain `continue` are kept whole, not split into nested loops, which on a GPU would make lanes wait for each other.
- Short loops over private arrays are unrolled so the arrays become registers.
