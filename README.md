# MetalCL

OpenCL 3.1 on Metal, for Macs with Apple silicon. It replaces Apple's OpenCL framework, which stopped at version 1.2, for:

- native programs, arm64 and x86_64
- Windows programs in x86_64 Wine and CrossOver
- Windows programs in arm64 Wine, such as MetalSharp's

It needs macOS 15 or later, and neither Xcode nor any other tool. Windows programs can be 64-bit or 32-bit.

**Status:** 1.0.0 is in its final tests. The downloads below appear with it.

## Get it

| You have | Do this |
| --- | --- |
| Homebrew | `brew install metalsharp/tap/metalcl`, then `metalcl-run PROGRAM` |
| A Mac program | Take `macos` from the [releases](https://github.com/metalsharp/MetalCL/releases) and follow [its guide](docs/using-native.md) |
| Wine or CrossOver | Take `wine-x86_64` or `wine-arm64` from the [releases](https://github.com/metalsharp/MetalCL/releases) and follow [its guide](docs/using-wine.md) |

## What to expect

- **Features.** Everything that OpenCL 3.1 requires, and images, half precision, sub-groups, SPIR-V and coarse-grained shared virtual memory. Apple's GPUs have no double precision, so neither does MetalCL. [What is not supported](docs/unsupported.md) lists the rest.
- **Correctness.** [Results of the Khronos conformance tests](docs/conformance.md), natively and in Wine, with a reason for every test that does not pass. MetalCL has not been submitted to Khronos and is not certified as conformant.
- **Speed.** [Measurements against Apple's OpenCL](docs/performance.md).

## Documentation

| | |
| --- | --- |
| [Building](docs/building.md) | From source, and how the source is arranged |
| [Testing](docs/testing.md) | The conformance tests and our own |
| [Decisions](docs/decisions) | Why MetalCL is made the way it is, including the faults in Metal that it works around |
| [Roadmap](ROADMAP.md) | What was planned, and what comes after 1.0.0 |

Please report problems in the [issues](https://github.com/metalsharp/MetalCL/issues). Say which program, and include what it prints with `METALCL_LOG=1`.

## License

Copyright (c) 2026 MetalSharp. LGPL-3.0-or-later: [`LICENSE`](LICENSE), which adds to the GNU General Public License version 3 in [`LICENSES/GPL-3.0.txt`](LICENSES/GPL-3.0.txt).
