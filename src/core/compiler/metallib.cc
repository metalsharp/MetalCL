// The Metal library container. Layout after Metal.jl's and PoCL's descriptions of it and
// Apple's own files; see docs/decisions/0002-air.md.
#include "internal.h"
// The vendored writer's header, found before LLVM's own of the same name (CMakeLists.txt).
#include "llvm/Bitcode/BitcodeWriter.h"
#include "DowngradeError.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include <cstring>


namespace mcl {
namespace {

struct Bytes {
  std::string b;
  template <class T> void num(T v) { b.append(reinterpret_cast<const char *>(&v), sizeof v); }
  void tag(const char *t) { b.append(t, 4); }
  void field(const char *t, const std::string &v) { tag(t), num<uint16_t>(v.size()), b += v; }
};

} // namespace

bool writeMetallib(llvm::Module &m, const std::vector<KernelInfo> &kernels, std::string &out, std::string &log) {
  llvm::SmallVector<char, 0> bc;
  try {
    llvm::raw_svector_ostream os(bc);
    llvm::BitcodeWriter140::prepareModule(m);
    llvm::WriteBitcode140ToFile(m, os);
  } catch (const llvmdg::DowngradeError &e) {
    log += "error: cannot write AIR: " + e.Message + "\n";
    return false;
  }
  std::string code(bc.begin(), bc.end());
  auto hash = llvm::SHA256::hash(llvm::arrayRefFromStringRef(code));

  // Every function refers to the one module that holds them all.
  Bytes list;
  for (auto &k : kernels) {
    Bytes f;
    f.field("NAME", k.metal_name + '\0');
    f.field("TYPE", std::string(1, 2)); // kernel
    f.field("HASH", std::string(reinterpret_cast<char *>(hash.data()), hash.size()));
    f.field("OFFT", std::string(24, '\0')); // public and private metadata, module
    Bytes v;
    v.num<uint16_t>(kAirMajor), v.num<uint16_t>(kAirMinor), v.num<uint16_t>(kMetalMajor), v.num<uint16_t>(kMetalMinor);
    f.field("VERS", v.b);
    Bytes s;
    s.num<uint64_t>(code.size());
    f.field("MDSZ", s.b);
    f.tag("ENDT");
    list.num<uint32_t>(f.b.size() + 4);
    list.b += f.b;
  }

  Bytes ext;
  ext.field("UUID", std::string(reinterpret_cast<char *>(hash.data()), 16));
  ext.tag("ENDT");
  Bytes empty;
  empty.num<uint32_t>(8), empty.tag("ENDT");

  constexpr uint64_t kHeader = 88;
  uint64_t list_at = kHeader, pub = list_at + 4 + list.b.size() + ext.b.size(), priv = pub + empty.b.size(),
           mod = priv + empty.b.size(), end = mod + code.size();
  Bytes h;
  h.tag("MTLB");
  h.num<uint16_t>(0x8001), h.num<uint16_t>(2), h.num<uint16_t>(8);
  h.num<uint8_t>(0), h.num<uint8_t>(0x81);
  h.num<uint16_t>(kMacosMajor), h.num<uint8_t>(0), h.num<uint8_t>(0);
  h.num<uint64_t>(end);
  h.num<uint64_t>(list_at), h.num<uint64_t>(list.b.size());
  h.num<uint64_t>(pub), h.num<uint64_t>(empty.b.size());
  h.num<uint64_t>(priv), h.num<uint64_t>(empty.b.size());
  h.num<uint64_t>(mod), h.num<uint64_t>(code.size());
  h.num<uint32_t>(kernels.size());
  h.b += list.b + ext.b + empty.b + empty.b + code;
  out = std::move(h.b);
  return true;
}

} // namespace mcl
