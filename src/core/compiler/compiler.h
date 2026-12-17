// The interface between the runtime and the compiler library (libMetalCLCompiler.dylib).
// The compiler is its own library, loaded on the first build, so that LLVM costs nothing
// until a program needs it. Both come from one build; kCompilerAbi guards against mixing.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mcl {

constexpr uint32_t kCompilerAbi = 2;

enum class ArgKind : uint32_t { Pod, Global, Constant, Local, Image, Sampler, Queue, Unsupported };

struct KernelArg {
  ArgKind kind = ArgKind::Pod;
  uint32_t offset = 0; // in the root buffer
  uint32_t size = 0;   // what clSetKernelArg expects
  uint32_t align = 1;  // Local: alignment of the pointee
  uint32_t image_dims = 0;
  bool image_array = false, image_buffer = false, image_depth = false;
  std::string name, type_name;
  uint32_t address_qualifier = 0, access_qualifier = 0; // CL_KERNEL_ARG_*
  uint64_t type_qualifier = 0;
};

struct KernelInfo {
  std::string name, attributes;
  std::string metal_name;
  std::vector<KernelArg> args;
  uint32_t root_size = 0;       // bytes of root buffer, arguments included
  uint32_t local_size = 0;      // bytes of the kernel's own __local variables
  uint32_t private_size = 0;
  uint32_t reqd_wg_size[3] = {}, wg_size_hint[3] = {};
  uint32_t reqd_sub_group_size = 0;
  bool uses_printf = false, uses_globals = false, uses_local = false;
  bool uses_enqueue = false; // enqueue_kernel or enqueue_marker
  bool uses_matrices = false; // cooperative ones, which need SIMD groups of 32
  bool block = false;        // a block's kernel, for enqueue_kernel: not the program's to show
};

// One printf call site. The kernel writes {total words, index, arguments...}.
struct PrintfArg {
  enum Kind : uint32_t { Int, Float, String, Pointer } kind;
  uint32_t elem_size, count; // bytes of one component, components
};
struct PrintfFormat {
  std::string format;
  std::vector<PrintfArg> args;
};

struct Program {
  std::string metallib;
  std::vector<KernelInfo> kernels;
  std::vector<PrintfFormat> printf_formats;
  std::vector<std::string> strings; // %s arguments
  std::string globals;              // initial contents of program-scope variables
  std::vector<std::pair<uint64_t, uint64_t>> relocations; // globals[first] = address of globals + second
  std::vector<std::string> initializers, finalizers;      // kernels, from SPIR-V
  std::vector<std::string> block_kernels;                 // by the number enqueue_kernel records
};

struct Result {
  bool ok = false;
  bool bad_options = false;
  std::string log;
  std::string bitcode; // compile
  Program program;     // link to an executable
};

struct SpecConstant { uint32_t id; uint32_t size; };

struct Compiler {
  virtual ~Compiler() = default;
  // OpenCL C to an LLVM module. `headers` are clCompileProgram's embedded headers.
  virtual Result compile(const std::string &source, const std::string &options,
                         const std::vector<std::pair<std::string, std::string>> &headers) = 0;
  virtual Result compileSpirv(const std::string &il, const std::string &options,
                              const std::vector<std::pair<uint32_t, uint64_t>> &spec_constants) = 0;
  virtual bool specConstants(const std::string &il, std::vector<SpecConstant> &out) = 0;
  // Links modules into a library (bitcode) or, with `executable`, into a Metal library.
  virtual Result link(const std::vector<std::string> &modules, const std::string &options, bool executable) = 0;
  // Identifies this compiler's output, for caches and program binaries.
  virtual const char *version() = 0;
};

} // namespace mcl

extern "C" mcl::Compiler *mcl_compiler_create(uint32_t abi);
