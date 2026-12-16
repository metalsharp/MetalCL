// The compiler library's entry point: links modules and runs the stages in order.
#include "internal.h"
#include "air_private.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/Linker.h"
#include "LLVMSPIRVLib/LLVMSPIRVLib.h"
#include "llvm/ADT/StringExtras.h"
#include <mach-o/ldsyms.h>
#include <mach-o/loader.h>
#include <set>
#include <sstream>

extern "C" const char mcl_kernel_library[];
extern "C" const unsigned mcl_kernel_library_size;

using namespace llvm;

namespace mcl {

StringRef kernelLibrary() { return StringRef(mcl_kernel_library, mcl_kernel_library_size); }

namespace {

std::string toBitcode(Module &m) {
  SmallVector<char, 0> v;
  raw_svector_ostream os(v);
  WriteBitcodeToFile(m, os);
  return std::string(v.begin(), v.end());
}

// The kernel library (written by tools/gen/build_kernellib.py): many small modules, and which
// of them defines each symbol. Reading them as one would take ten times as long as all the rest.
struct Library {
  struct Range { uint32_t at, size; };
  struct Symbol { uint32_t name, module; };
  StringRef data = kernelLibrary();
  uint32_t modules = word(0), count = word(4);
  const Range *ranges = reinterpret_cast<const Range *>(data.data() + 8);
  const Symbol *symbols = reinterpret_cast<const Symbol *>(ranges + modules);

  uint32_t word(size_t at) const { return *reinterpret_cast<const uint32_t *>(data.data() + at); }
  StringRef name(const Symbol &s) const { return StringRef(data.data() + s.name); }
  int find(StringRef n) const {
    auto *s = std::lower_bound(symbols, symbols + count, n, [&](const Symbol &a, StringRef b) { return name(a) < b; });
    return s != symbols + count && name(*s) == n ? int(s->module) : -1;
  }

  // Adds what `m` uses, and what that uses in turn.
  bool link(Module &m, std::string &log) const {
    dispatchGeneric(m, [&](StringRef n) {
      Function *f = m.getFunction(n);
      return find(n) >= 0 || (f && !f->isDeclaration());
    });
    for (bool more = true; more;) {
      more = false;
      // Double precision: each round, in what the last linked in too.
      if (std::string why; !softenDouble(m, why)) return log += "error: " + why + "\n", false;
      std::set<int> need;
      auto want = [&](GlobalValue &g) {
        if (g.isDeclaration() && !g.use_empty())
          if (int i = find(g.getName()); i >= 0) need.insert(i);
      };
      for (Function &f : m)
        if (!f.isIntrinsic()) want(f);
      for (GlobalVariable &g : m.globals()) want(g);
      for (int i : need) { // perhaps not for the first time, if other functions of it are needed now
        auto part = getLazyBitcodeModule(MemoryBufferRef(data.substr(ranges[i].at, ranges[i].size), "kernel library"), m.getContext());
        if (!part) return log += "error: " + toString(part.takeError()) + "\n", false;
        if (m.getDataLayout() != (*part)->getDataLayout()) m.setDataLayout((*part)->getDataLayout());
        m.setTargetTriple((*part)->getTargetTriple());
        if (Linker::linkModules(m, std::move(*part), Linker::LinkOnlyNeeded)) return false;
        more = true;
      }
    }
    return true;
  }
};

void logTo(LLVMContext &c, std::string &log) {
  c.setDiagnosticHandlerCallBack(
      [](const DiagnosticInfo *d, void *p) {
        if (d->getSeverity() != DS_Error) return;
        raw_string_ostream os(*static_cast<std::string *>(p));
        DiagnosticPrinterRawOStream dp(os);
        os << "error: ";
        d->print(dp);
        os << "\n";
      },
      &log);
}

void dump(Module &m, const char *stage) {
  static const char *dir = getenv("METALCL_DUMP");
  if (!dir) return;
  static std::atomic<int> n{0};
  std::error_code ec;
  raw_fd_ostream os(std::string(dir) + "/" + std::to_string(n++) + "." + stage + ".ll", ec);
  if (!ec) m.print(os, nullptr);
}

// This library's LC_UUID: what one build compiled, another does not reuse.
std::string buildId() {
  auto *c = (const load_command *)(&_mh_dylib_header + 1);
  for (uint32_t i = 0; i < _mh_dylib_header.ncmds; i++, c = (const load_command *)((const char *)c + c->cmdsize))
    if (c->cmd == LC_UUID) return toHex(ArrayRef<uint8_t>(((const uuid_command *)c)->uuid, 16));
  return "";
}

struct CompilerImpl final : Compiler {
  Result compile(const std::string &src, const std::string &options, const std::vector<std::pair<std::string, std::string>> &headers) override {
    Result r;
    BuildOptions o;
    if (!o.parse(options, false, r.log)) return r.bad_options = true, r;
    LLVMContext c;
    auto m = compileSource(c, src, o, headers, r.log);
    if (!m) return r;
    dump(*m, "cl");
    r.bitcode = toBitcode(*m);
    r.ok = true;
    return r;
  }

  Result compileSpirv(const std::string &il, const std::string &options, const std::vector<std::pair<uint32_t, uint64_t>> &spec) override {
    Result r;
    BuildOptions o;
    if (!o.parse(options, false, r.log)) return r.bad_options = true, r;
    LLVMContext c;
    logTo(c, r.log);
    auto m = translateSpirv(c, il, spec, r.log);
    if (!m) return r;
    dump(*m, "spv");
    r.bitcode = toBitcode(*m);
    r.ok = true;
    return r;
  }

  bool specConstants(const std::string &il, std::vector<SpecConstant> &out) override {
    std::istringstream in(il);
    std::vector<SpecConstInfoTy> v;
    if (!getSpecConstInfo(in, v)) return false;
    for (auto &s : v) out.push_back({s.ID, s.Size});
    return true;
  }

  Result link(const std::vector<std::string> &modules, const std::string &options, bool executable) override {
    Result r;
    BuildOptions o;
    // A program that is built in one step passes its compile options here too.
    if (!o.parse(options, !executable, r.log) && !executable) return r.bad_options = true, r;
    r.log.clear();
    LLVMContext c;
    logTo(c, r.log);
    std::unique_ptr<Module> all;
    for (auto &bc : modules) {
      auto m = parseBitcodeFile(MemoryBufferRef(bc, "program"), c);
      if (!m) {
        r.log += "error: " + toString(m.takeError()) + "\n";
        return r;
      }
      if (!all) all = std::move(*m);
      else if (Linker::linkModules(*all, std::move(*m))) return r;
    }
    if (!all) return r.log += "error: nothing to link\n", r;
    if (!executable) {
      r.bitcode = toBitcode(*all);
      r.ok = true;
      return r;
    }
    static const Library library;
    if (!library.link(*all, r.log)) return r;
    if (!lowerToAir(*all, o, r.program, r.log)) return dump(*all, "failed"), r;
    dump(*all, "air");
    r.ok = r.program.kernels.empty() || writeMetallib(*all, r.program.kernels, r.program.metallib, r.log);
    return r;
  }

  const char *version() override {
    static const std::string v = "MetalCL compiler " METALCL_VERSION " (LLVM " LLVM_VERSION_STRING ", AIR 2.7) " + buildId();
    return v.c_str();
  }
};

} // namespace
} // namespace mcl

extern "C" __attribute__((visibility("default"))) mcl::Compiler *mcl_compiler_create(uint32_t abi) {
  return abi == mcl::kCompilerAbi ? new mcl::CompilerImpl : nullptr;
}
