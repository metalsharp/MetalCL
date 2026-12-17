// OpenCL C and SPIR-V to LLVM IR for the spir64 target.
#include "internal.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "LLVMSPIRVLib/LLVMSPIRVLib.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/CodeGen/CodeGenAction.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/Lex/PreprocessorOptions.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/VirtualFileSystem.h"
#include <sstream>

extern "C" const char mcl_opencl_c_base_h[];
extern "C" const unsigned mcl_opencl_c_base_h_size;

namespace mcl {

// Extensions and features, by the first OpenCL C version that has them. The same list is
// what the runtime reports (runtime/device.mm). The CTS's compiler_defines_for_extensions
// and features_macro check that the two agree.
static const char kExtensions[] =
    "+cl_khr_byte_addressable_store,+cl_khr_fp64,+cl_khr_global_int32_base_atomics,+cl_khr_global_int32_extended_atomics,"
    "+cl_khr_local_int32_base_atomics,+cl_khr_local_int32_extended_atomics,+cl_khr_int64_base_atomics,+cl_khr_int64_extended_atomics,+cl_khr_fp16,+cl_khr_3d_image_writes,"
    "+cl_khr_depth_images,+cl_khr_mipmap_image,+cl_khr_mipmap_image_writes,+cl_khr_extended_bit_ops,+cl_khr_integer_dot_product,+cl_khr_subgroups,"
    "+cl_khr_subgroup_ballot,+cl_khr_subgroup_clustered_reduce,+cl_khr_subgroup_extended_types,"
    "+cl_khr_subgroup_non_uniform_arithmetic,+cl_khr_subgroup_non_uniform_vote,+cl_khr_subgroup_rotate,"
    "+cl_khr_subgroup_shuffle,+cl_khr_subgroup_shuffle_relative,+cl_ext_float_atomics";
// Declarations that Clang's header lacks, added to it.
static const char kDeclarations[] = R"(
#ifndef cl_intel_bfloat16_conversions
#define cl_intel_bfloat16_conversions 1
#define __MCL_BFLOAT16(N) \
  ushort##N __attribute__((overloadable, const)) intel_convert_bfloat16##N##_as_ushort##N(float##N); \
  float##N __attribute__((overloadable, const)) intel_convert_as_bfloat16##N##_float##N(ushort##N);
__MCL_BFLOAT16()
__MCL_BFLOAT16(2)
__MCL_BFLOAT16(3)
__MCL_BFLOAT16(4)
__MCL_BFLOAT16(8)
__MCL_BFLOAT16(16)
#undef __MCL_BFLOAT16
#endif
)";
static const char kFeatures[] =
    ",+__opencl_c_3d_image_writes,+__opencl_c_atomic_order_acq_rel,+__opencl_c_atomic_order_seq_cst,"
    "+__opencl_c_atomic_scope_device,+__opencl_c_images,+__opencl_c_int64,+__opencl_c_read_write_images,"
    "+__opencl_c_subgroups,+__opencl_c_integer_dot_product_input_4x8bit,"
    "+__opencl_c_integer_dot_product_input_4x8bit_packed,+__opencl_c_ext_fp32_global_atomic_add,"
    "+__opencl_c_ext_fp32_global_atomic_min_max,+__opencl_c_ext_fp32_local_atomic_add,"
    "+__opencl_c_ext_fp32_local_atomic_min_max,+__opencl_c_work_group_collective_functions,+__opencl_c_program_scope_global_variables,+__opencl_c_generic_address_space,+__opencl_c_pipes,+__opencl_c_device_enqueue,+__opencl_c_fp64";

namespace {
// A Windows program's files: backslashes, and drives as Wine has them. The front end sees
// "C:\\dir\\a.h" as a relative name, so the drive can come after a directory of ours.
struct WindowsPaths : llvm::vfs::ProxyFileSystem {
  std::vector<std::string> drives;
  WindowsPaths(llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> fs, std::vector<std::string> d)
      : ProxyFileSystem(std::move(fs)), drives(std::move(d)) {}
  std::string map(const llvm::Twine &path) {
    std::string p = path.str();
    std::replace(p.begin(), p.end(), '\\', '/');
    for (size_t i = p.size(); i-- > 1;) {
      if (p[i] != ':' || !isalpha((unsigned char)p[i - 1]) || (i > 1 && p[i - 2] != '/')) continue;
      for (auto &d : drives)
        if (tolower(d[0]) == tolower(p[i - 1])) return d.substr(2) + "/" + p.substr(i + 1);
    }
    return p;
  }
  llvm::ErrorOr<llvm::vfs::Status> status(const llvm::Twine &p) override { return ProxyFileSystem::status(map(p)); }
  bool exists(const llvm::Twine &p) override { return ProxyFileSystem::exists(map(p)); }
  llvm::ErrorOr<std::unique_ptr<llvm::vfs::File>> openFileForRead(const llvm::Twine &p) override {
    return ProxyFileSystem::openFileForRead(map(p));
  }
};
} // namespace

std::unique_ptr<llvm::Module> compileSource(llvm::LLVMContext &ctx, const std::string &source, const BuildOptions &opt,
                                            const std::vector<std::pair<std::string, std::string>> &headers,
                                            std::string &log) {
  std::string std_ = opt.cl_std.empty() ? "CL1.2" : opt.cl_std;
  bool v3 = std_[2] >= '2'; // 2.0 has what 3.0 makes features
  std::string exts = std::string("-cl-ext=-all,") + kExtensions + (v3 ? kFeatures : "");
  std::vector<std::string> args = {"-triple", "spir64-unknown-unknown", "-emit-llvm-bc", "-disable-llvm-passes", "-O2",
                                   "-x", "cl", "-cl-std=" + std_, exts, "-fdeclare-opencl-builtins",
                                   "-finclude-default-header", "-internal-isystem", "/__mcl/include", "-nobuiltininc",
                                   "-cl-kernel-arg-info", "-ffp-contract=on", "-fno-validate-pch", "-disable-free",
                                   "-main-file-name", "program.cl", "-D__OPENCL_VERSION__=310", "-DCL_VERSION_3_1=310",
                                   "-U__SPIR__", "-U__SPIR64__",
                                   // The functions are there, but the extension promises independent progress.
                                   "-Ucl_khr_subgroups", "-D__METALCL__=1", "-Wno-unused-command-line-argument",
                                   // OpenCL 1.x programs commonly declare prototypes loosely.
                                   "-Wno-error=implicit-function-declaration",
                                   // Clang checks %f against double even where there is none.
                                   "-Wno-format"};
  // Apple's compiler defines what its C compiler does, and programs built for macOS rely on it:
  // hashcat pads a structure under __APPLE__ on both sides of the device boundary. A Windows
  // program's own compiler defined none of these, so neither does its build.
  if (!opt.windows)
    for (const char *d : {"-D__APPLE__=1", "-D__MACH__=1", "-D__APPLE_CC__=6000", "-D__GNUC__=4", "-D__GNUC_MINOR__=2",
                          "-D__GNUC_PATCHLEVEL__=1"})
      args.push_back(d);
  if (v3) {
    args.push_back("-D__opencl_c_int64=1");
    args.push_back("-D__opencl_c_ext_fp32_global_atomic_load_store=1");
    args.push_back("-D__opencl_c_ext_fp32_local_atomic_load_store=1");
  }
  args.insert(args.end(), opt.clang.begin(), opt.clang.end());
  args.push_back("program.cl");

  std::vector<const char *> argv;
  for (auto &a : args) argv.push_back(a.c_str());

  llvm::raw_string_ostream os(log);
  clang::DiagnosticOptions diagOpts;
  auto *printer = new clang::TextDiagnosticPrinter(os, diagOpts);
  // Real files stay visible, for -I; ours come first.
  auto mem = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  mem->addFile("/__mcl/include/opencl-c-base.h", 0,
               llvm::MemoryBuffer::getMemBufferCopy((llvm::StringRef(mcl_opencl_c_base_h, mcl_opencl_c_base_h_size) + kDeclarations).str()));
  for (auto &h : headers) mem->addFile("/__mcl/user/" + h.first, 0, llvm::MemoryBuffer::getMemBufferCopy(h.second));
  auto real = llvm::vfs::getRealFileSystem();
  if (!opt.drives.empty()) real = llvm::makeIntrusiveRefCnt<WindowsPaths>(real, opt.drives);
  auto vfs = llvm::makeIntrusiveRefCnt<llvm::vfs::OverlayFileSystem>(real);
  vfs->pushOverlay(mem);

  auto inv = std::make_shared<clang::CompilerInvocation>();
  auto diags = clang::CompilerInstance::createDiagnostics(*vfs, diagOpts, printer, true);
  if (!clang::CompilerInvocation::CreateFromArgs(*inv, argv, *diags)) return nullptr;
  if (!headers.empty())
    inv->getHeaderSearchOpts().AddPath("/__mcl/user", clang::frontend::Quoted, false, true);
  inv->getPreprocessorOpts().addRemappedFile("program.cl", llvm::MemoryBuffer::getMemBufferCopy(source).release());

  clang::CompilerInstance ci(inv);
  ci.setVirtualFileSystem(vfs);
  ci.setDiagnostics(diags);
  ci.setVerboseOutputStream(llvm::nulls()); // "1 warning generated."
  ci.createFileManager();
  clang::EmitLLVMOnlyAction action(&ctx);
  if (!ci.ExecuteAction(action) || diags->hasErrorOccurred()) return nullptr;
  return action.takeModule();
}

// The translator calls some built-ins through generic pointers that it has just made from
// named ones. The kernel library has the named overloads only.
static void nameAddressSpaces(llvm::Module &m) {
  for (llvm::Function &f : llvm::make_early_inc_range(m)) {
    if (!f.isDeclaration() || !f.getName().contains("PU3AS4")) continue;
    for (llvm::User *u : llvm::make_early_inc_range(f.users())) {
      auto *c = llvm::dyn_cast<llvm::CallInst>(u);
      if (!c || c->getCalledOperand() != &f) continue;
      std::string name = f.getName().str();
      llvm::SmallVector<llvm::Value *, 6> args(c->args());
      llvm::SmallVector<llvm::Type *, 6> types;
      size_t at = 0;
      for (llvm::Value *&a : args) {
        if (a->getType()->isPointerTy() && a->getType()->getPointerAddressSpace() == 4) {
          a = a->stripPointerCasts();
          if ((at = name.find("PU3AS4", at)) == std::string::npos) break;
          unsigned as = a->getType()->getPointerAddressSpace();
          if (as == 0) name.erase(at + 1, 5);
          else name[at + 5] = char('0' + as);
          at++;
        }
        types.push_back(a->getType());
      }
      if (at == std::string::npos) continue;
      auto callee = m.getOrInsertFunction(name, llvm::FunctionType::get(f.getReturnType(), types, false));
      llvm::cast<llvm::Function>(callee.getCallee())->setCallingConv(f.getCallingConv());
      auto *n = llvm::CallInst::Create(callee, args, "", c->getIterator());
      n->setCallingConv(c->getCallingConv());
      c->replaceAllUsesWith(n);
      c->eraseFromParent();
    }
    if (f.use_empty()) f.eraseFromParent();
  }
}

std::unique_ptr<llvm::Module> translateSpirv(llvm::LLVMContext &ctx, const std::string &il,
                                             const std::vector<std::pair<uint32_t, uint64_t>> &spec, std::string &log) {
  SPIRV::TranslatorOpts opts(SPIRV::VersionNumber::MaximumVersion);
  opts.enableAllExtensions();
  opts.setGenKernelArgNameMDEnabled(true);
  opts.setDesiredBIsRepresentation(SPIRV::BIsRepresentation::OpenCL20);
  for (auto &s : spec) opts.setSpecConst(s.first, s.second);
  std::string err, rewritten = il;
  if (!rewriteSpirv(rewritten, err)) return log += "error: " + err + "\n", nullptr;
  std::istringstream in(rewritten);
  llvm::Module *m = nullptr;
  if (!llvm::readSpirv(ctx, opts, in, m, err) || !m) {
    log += "error: invalid SPIR-V: " + err + "\n";
    return nullptr;
  }
  std::unique_ptr<llvm::Module> r(m);
  if (!lowerMatrices(*m, err)) return log += "error: " + err + "\n", nullptr;
  lowerFormats(*m);
  nameAddressSpaces(*m);
  return r;
}

} // namespace mcl
