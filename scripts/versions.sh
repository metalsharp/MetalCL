# What MetalCL is built with. Sourced by the other scripts and by CI.
# shellcheck shell=sh disable=SC2034
LLVM_TAG=llvmorg-23.1.7
TRANSLATOR_COMMIT=75fe29c7b6157648660d3e3b8b2eb4b9ea19fd39   # SPIRV-LLVM-Translator
SPIRV_HEADERS_COMMIT=7944ae8122329d77f6618b5984bd95335828eb1a
TOOLCHAIN=toolchain-23.1.7-1                                  # release with both, built by build-toolchain.sh
CTS_COMMIT=8528a49bf7bca88632af2ff2d6b419feabfb28c3           # OpenCL-CTS
ICD_LOADER_COMMIT=4b6bc7b2b787d5f706287d19f081346a63205c55
LLVM_MINGW=20261215
LLVM_MINGW_SHA256=b4351e7d29b9b0a706802a29e9006b0c617e06608d8d781d521d463c783bf46c
WINE_VERSION=11.0                                             # headers only
WINE_SHA256=c07a6857933c1fc60dff5448d79f39c92481c1e9db5aa628db9d0358446e0701
