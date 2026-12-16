# Contributing to MetalCL

## Before you start

- **Bugs:** open an issue with the template. The most useful report is a kernel and the arguments that go wrong. Run with `METALCL_LOG=1` and include what it prints.
- **Security issues:** never in a public issue. See [SECURITY.md](SECURITY.md).
- **Larger changes:** open an issue first, so that the approach is agreed before the work.

## Building and testing

[docs/building.md](docs/building.md) covers the build, and [docs/testing.md](docs/testing.md) the tests and how long they take. Before opening a pull request, run the smoke test and the CTS suites that your change can affect.

## Rules

- **Conformance comes from implementing OpenCL.** Code that recognises a conformance test or its kernels is not accepted.
- **Claim only what passes.** A feature or extension is reported once its tests pass.
- **Generated files are not edited by hand.** Change the generator in `tools/gen` instead.
- **Vendored code stays recognisable.** Mark changes to it with `MetalCL:` and list them in [vendor/README.md](vendor/README.md).
- **No changes to Wine.** The Wine module builds against the headers of an unmodified Wine.
- **Workarounds are recorded.** If Metal does something wrong, add the fault, the workaround and the evidence to [the list](docs/decisions/0005-metal-workarounds.md).

## Code

Match the code around yours. Comments say why. A bug fix comes with a test, unless a CTS suite already covers it.
