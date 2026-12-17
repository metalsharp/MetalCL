// Shared between the compiler library's own files.
#pragma once
#include "compiler.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include <memory>

namespace mcl {

struct BuildOptions {
  std::vector<std::string> clang;    // passed through to the front end
  std::string cl_std;                // "CL1.2", empty if not given
  bool opt_disable = false, fast_math = false, warnings_off = false;
  bool create_library = false;
  bool denormals = false;            // the GPU keeps single-precision denormals
  std::vector<std::string> drives;   // "c=/unix/path", for a Windows program's #include directives
  bool windows = false;              // a Windows program, under Wine
  // Returns false, with a message, for options OpenCL does not define.
  bool parse(const std::string &options, bool link, std::string &log);
};

std::unique_ptr<llvm::Module> compileSource(llvm::LLVMContext &, const std::string &source, const BuildOptions &,
                                            const std::vector<std::pair<std::string, std::string>> &headers,
                                            std::string &log);
std::unique_ptr<llvm::Module> translateSpirv(llvm::LLVMContext &, const std::string &il,
                                             const std::vector<std::pair<uint32_t, uint64_t>> &spec_constants,
                                             std::string &log);

// The kernel library, embedded in this library as bitcode.
llvm::StringRef kernelLibrary();

// Lowers a linked module to AIR in place and describes its kernels.
bool lowerToAir(llvm::Module &, const BuildOptions &, Program &, std::string &log);

// AIR to LLVM 14 bitcode to a Metal library.
bool writeMetallib(llvm::Module &, const std::vector<KernelInfo> &, std::string &out, std::string &log);

constexpr unsigned kAirMajor = 2, kAirMinor = 7, kMetalMajor = 3, kMetalMinor = 2, kMacosMajor = 15;

// What SPIRV-LLVM-Translator cannot do is made calls of functions named so (spirv.cc).
constexpr llvm::StringLiteral kElement = "__mcl_matrix.", kFormat = "__mcl_format.";
bool rewriteSpirv(std::string &il, std::string &why);
// Gives the kFormat functions their bodies.
void lowerFormats(llvm::Module &);

// Cooperative matrices (matrix.cc), as the translator leaves them.
bool lowerMatrices(llvm::Module &, std::string &why);

} // namespace mcl
