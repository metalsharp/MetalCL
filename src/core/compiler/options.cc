// clBuildProgram, clCompileProgram and clLinkProgram option strings.
#include "internal.h"
#include "llvm/ADT/StringSet.h"

namespace mcl {

static bool split(const std::string &s, std::vector<std::string> &out) {
  std::string cur;
  bool in = false, any = false;
  for (size_t i = 0; i < s.size(); i++) {
    char c = s[i];
    if (c == '"') {
      in = !in, any = true;
    } else if (c == '\\' && i + 1 < s.size() && (s[i + 1] == '"' || s[i + 1] == '\\' || s[i + 1] == ' ')) {
      cur += s[++i], any = true;
    } else if (!in && isspace((unsigned char)c)) {
      if (any) out.push_back(cur);
      cur.clear(), any = false;
    } else {
      cur += c, any = true;
    }
  }
  if (any) out.push_back(cur);
  return !in;
}

bool BuildOptions::parse(const std::string &options, bool link, std::string &log) {
  std::vector<std::string> t;
  if (!split(options, t)) return log += "error: unterminated quote in build options\n", false;
  static const llvm::StringSet<> plain = {
      "-cl-single-precision-constant", "-cl-mad-enable",       "-cl-no-signed-zeros", "-cl-unsafe-math-optimizations",
      "-cl-finite-math-only",          "-cl-fast-relaxed-math", "-cl-strict-aliasing", "-Werror"};
  static const llvm::StringSet<> ignored = {"-cl-denorms-are-zero", "-cl-kernel-arg-info", "-cl-uniform-work-group-size",
                                            "-cl-no-subgroup-ifp",  "-g",                  "-enable-link-options",
                                            "-cl-nv-verbose",       "-O0", "-O1", "-O2", "-O3",
                                            "-cl-enable-amd64"}; // Apple's takes it too; Houdini passes it
  for (size_t i = 0; i < t.size(); i++) {
    const std::string &o = t[i];
    auto value = [&](size_t prefix) -> std::string {
      if (o.size() > prefix) return o.substr(prefix);
      return i + 1 < t.size() ? t[++i] : std::string();
    };
    if (o.empty()) continue;
    if (o.rfind("-D", 0) == 0 || o.rfind("-I", 0) == 0) {
      std::string flag = o.substr(0, 2), v = value(2);
      if (link || v.empty()) return log += "error: invalid build option '" + o + "'\n", false;
      clang.push_back(flag), clang.push_back(v);
    } else if (o.rfind("-cl-std=", 0) == 0) {
      cl_std = o.substr(8);
      static const llvm::StringSet<> known = {"CL1.0", "CL1.1", "CL1.2", "CL2.0", "CL3.0", "CL3.1"};
      if (!known.contains(cl_std)) return log += "error: unsupported OpenCL C version in '" + o + "'\n", false;
    } else if (o == "-mcl-denormals") { // from the runtime
      denormals = true;
    } else if (o.rfind("-mcl-drive=", 0) == 0) { // from the Wine module
      drives.push_back(o.substr(11));
    } else if (o == "-mcl-windows") { // from the Wine module
      windows = true;
    } else if (o == "-cl-opt-disable") {
      opt_disable = true;
    } else if (o == "-w") {
      warnings_off = true, clang.push_back("-w");
    } else if (o == "-create-library") {
      if (!link) return log += "error: -create-library is a link option\n", false;
      create_library = true;
    } else if (o == "-x") {
      value(2); // "-x spir", from cl_khr_spir; the runtime recognises the binary itself
    } else if (o.rfind("-spir-std=", 0) == 0 || ignored.contains(o)) {
    } else if (plain.contains(o)) {
      if (o == "-cl-fast-relaxed-math" || o == "-cl-unsafe-math-optimizations") fast_math = true;
      clang.push_back(o);
    } else {
      return log += "error: unknown build option '" + o + "'\n", false;
    }
  }
  return true;
}

} // namespace mcl
