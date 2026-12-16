// Compiles an OpenCL C, SPIR-V or LLVM bitcode file as the runtime would, without a GPU:
//   mclc file.cl [options...]      prints the kernels; METALCL_DUMP=dir writes the IR stages
#include "compiler.h"
#include <cstdio>
#include <fstream>
#include <sstream>

int main(int argc, char **argv) {
  if (argc < 2) return fprintf(stderr, "usage: mclc file [options]\n"), 2;
  std::ifstream f(argv[1], std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string src = ss.str(), opts, out;
  for (int i = 2; i < argc; i++) {
    if (std::string(argv[i]) == "-o" && i + 1 < argc) { out = argv[++i]; continue; }
    opts += std::string(" ") + argv[i];
  }
  auto *c = mcl_compiler_create(mcl::kCompilerAbi);
  bool spirv = src.size() > 4 && (unsigned char)src[0] == 3 && src[3] == 7;
  mcl::Result r;
  if (src.compare(0, 2, "BC") == 0) r.ok = true, r.bitcode = src; // a ".cl" stage of METALCL_DUMP, through llvm-as
  else r = spirv ? c->compileSpirv(src, opts, {}) : c->compile(src, opts, {});
  fputs(r.log.c_str(), stderr);
  if (!r.ok) return 1;
  r = c->link({r.bitcode}, opts, true);
  fputs(r.log.c_str(), stderr);
  if (!r.ok) return 1;
  for (auto &k : r.program.kernels) {
    printf("%s [%s] root %u local %u private %u%s\n", k.name.c_str(), k.attributes.c_str(), k.root_size, k.local_size, k.private_size,
           k.uses_printf ? " printf" : "");
    for (auto &a : k.args) printf("  +%u %s %s (kind %u, %u bytes)\n", a.offset, a.type_name.c_str(), a.name.c_str(), (unsigned)a.kind, a.size);
  }
  printf("metallib %zu bytes, globals %zu bytes\n", r.program.metallib.size(), r.program.globals.size());
  if (!out.empty()) std::ofstream(out, std::ios::binary) << r.program.metallib;
}
