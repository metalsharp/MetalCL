// Programs and kernels: building, reflection, arguments, and dispatch.
#include "objects.h"
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <pthread.h>

using namespace mcl;

namespace mcl {

// cache.cc
bool cacheLoad(const std::string &key, Result &r);
void cacheStore(const std::string &key, const Result &r);
std::string serialize(const Program &p);
bool deserialize(const std::string &s, Program &p);

Executable::~Executable() { if (globals) context->untrack(globals); }

// --- The compiler library --------------------------------------------------------------

static Compiler *compiler() {
  static Compiler *c = [] {
    // Beside this library, wherever that has been installed.
    Dl_info me;
    std::string path = "libMetalCLCompiler.dylib";
    if (dladdr((void *)&compiler, &me)) {
      std::string self = me.dli_fname;
      path = self.substr(0, self.rfind('/') + 1) + path;
    }
    void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h && dladdr((void *)&compiler, &me)) {
      // In an iOS app both are frameworks, side by side in the app's Frameworks folder.
      std::string self = me.dli_fname;
      size_t dir = self.rfind('/');
      size_t frameworks = dir == std::string::npos ? dir : self.rfind('/', dir - 1);
      if (frameworks != std::string::npos)
        h = dlopen((self.substr(0, frameworks + 1) + "MetalCLCompiler.framework/MetalCLCompiler").c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    auto make = h ? (Compiler * (*)(uint32_t)) dlsym(h, "mcl_compiler_create") : nullptr;
    Compiler *r = make ? make(kCompilerAbi) : nullptr;
    if (!r) fprintf(stderr, "MetalCL: cannot load the compiler: %s\n", h ? "version mismatch" : dlerror());
    return r;
  }();
  return c;
}

// Clang recurses deeply, and an application's threads can have very small stacks.
static void onBigStack(const std::function<void()> &f) {
  pthread_attr_t a;
  pthread_attr_init(&a);
  pthread_attr_setstacksize(&a, 64 << 20);
  pthread_t t;
  auto run = [](void *p) -> void * { @autoreleasepool { (*(const std::function<void()> *)p)(); } return nullptr; };
  if (pthread_create(&t, &a, run, (void *)&f) == 0) pthread_join(t, nullptr);
  else f();
  pthread_attr_destroy(&a);
}

static std::string hashKey(std::initializer_list<std::string> parts) {
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  for (auto &p : parts) {
    uint64_t n = p.size();
    CC_SHA256_Update(&c, &n, 8);
    CC_SHA256_Update(&c, p.data(), (CC_LONG)p.size());
  }
  unsigned char d[32];
  CC_SHA256_Final(d, &c);
  std::string s;
  char hex[3];
  for (unsigned char b : d) snprintf(hex, 3, "%02x", b), s += hex;
  return s;
}

// Makes the Metal library from a compiled program.
static std::shared_ptr<Executable> load(cl_context ctx, Program &&prog, std::string &log) {
  auto x = std::make_shared<Executable>();
  x->context = Ref<_cl_context>(ctx);
  x->program = std::move(prog);
  Program &p = x->program;
  if (!p.kernels.empty()) {
    dispatch_data_t d = dispatch_data_create(p.metallib.data(), p.metallib.size(), nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *e = nil;
    x->library = [ctx->mtl() newLibraryWithData:d error:&e];
    if (!x->library) return log += std::string("error: Metal rejected the program: ") + (e.localizedDescription.UTF8String ?: "") + "\n", nullptr;
  }
  if (!p.globals.empty()) {
    x->globals = [ctx->mtl() newBufferWithBytes:p.globals.data() length:p.globals.size() options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!x->globals) return log += "error: out of memory\n", nullptr;
    for (auto &[at, target] : p.relocations) {
      uint64_t v = x->globals.gpuAddress + target;
      memcpy((uint8_t *)x->globals.contents + at, &v, 8);
    }
    ctx->track(x->globals);
  }
  return x;
}

static id<MTLComputePipelineState> pipeline(Executable &x, const KernelInfo &k, std::string &err) {
  std::lock_guard l(x.lock);
  auto &p = x.pipelines[k.name];
  if (p) return p;
  id<MTLFunction> f = [x.library newFunctionWithName:@(k.metal_name.c_str())];
  if (!f) return err = "kernel not found in the Metal library", nil;
  auto d = [MTLComputePipelineDescriptor new];
  d.computeFunction = f;
  d.label = @(k.name.c_str());
  if (size_t n = (size_t)k.reqd_wg_size[0] * k.reqd_wg_size[1] * k.reqd_wg_size[2]) d.maxTotalThreadsPerThreadgroup = n;
  NSError *e = nil;
  p = [x.context->mtl() newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
  if (!p) err = e.localizedDescription.UTF8String ?: "pipeline creation failed";
  if (p && k.uses_matrices && p.threadExecutionWidth != 32) p = nil, err = "a kernel with cooperative matrices did not get SIMD groups of 32";
  return p;
}

// --- Program binaries ------------------------------------------------------------------
// "MCLB", a format version, the binary type, then the compiler's version, the options, the
// program's bitcode and, for an executable, a serialized Program. That last part is only good
// for the compiler that made it. Any later one builds the bitcode again: programs keep
// binaries across updates of MetalCL, and not all can handle CL_INVALID_BINARY.

struct BinaryHeader { char magic[4]; uint32_t version, type, name_size, options_size, bitcode_size; };
constexpr uint32_t kBinaryVersion = 2;

static std::string packBinary(cl_program p) {
  if (p->binary_type == CL_PROGRAM_BINARY_TYPE_NONE) return "";
  if (p->bitcode.empty() && !p->objects.empty() && compiler())
    onBigStack([&] { p->bitcode = compiler()->link(p->objects, "", false).bitcode; });
  std::string v = compiler() ? compiler()->version() : "";
  BinaryHeader h{{'M', 'C', 'L', 'B'}, kBinaryVersion, p->binary_type, (uint32_t)v.size(), (uint32_t)p->options.size(), (uint32_t)p->bitcode.size()};
  std::string s((const char *)&h, sizeof h);
  s += v + p->options + p->bitcode;
  return p->binary_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE ? s + serialize(p->exe->program) : s;
}

static bool isSpirv(const void *p, size_t n) { return n >= 20 && (*(const uint32_t *)p == 0x07230203 || *(const uint32_t *)p == 0x03022307); }

// --- Building --------------------------------------------------------------------------

using Notify = void(CL_CALLBACK *)(cl_program, void *);

static Result compileModule(cl_program p, const std::string &options, const std::vector<std::pair<std::string, std::string>> &headers) {
  if (!p->il.empty()) return compiler()->compileSpirv(p->il, options, {p->spec_constants.begin(), p->spec_constants.end()});
  return compiler()->compile(p->source, options, headers);
}

static cl_int settle(cl_program p, cl_int code, cl_build_status s) {
  p->status = s;
  if (logging() && code) logf("build failed (%d):\n%s", code, p->log.c_str());
  return code;
}

// What the compiler needs to know about the device.
static std::string targetOptions(cl_program p) { return p->host_options + (p->context->devices[0]->denormals ? " -mcl-denormals" : ""); }

static cl_int buildNow(cl_program p) {
  if (p->from_binary && p->binary_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE) return settle(p, CL_SUCCESS, CL_BUILD_SUCCESS);
  if (!compiler()) return p->log = "error: the MetalCL compiler library is missing\n", settle(p, CL_COMPILER_NOT_AVAILABLE, CL_BUILD_ERROR);
  Result r;
  std::string spec;
  for (auto &[k, v] : p->spec_constants) spec += std::to_string(k) + "=" + std::to_string(v) + ";";
  // A program that includes files depends on more than its own text.
  bool cacheable = p->source.find("#include") == std::string::npos;
  // The options the compiler is given: under Wine they say it is a Windows program, which changes the build.
  std::string key = hashKey({compiler()->version(), p->source, p->il, p->bitcode, p->host_options, spec, p->context->devices[0]->denormals ? "d" : ""});
  if (!cacheable || !cacheLoad(key, r)) {
    onBigStack([&] {
      std::string bc = p->bitcode, log;
      if (!p->from_binary) {
        r = compileModule(p, p->host_options, {});
        if (!r.ok) return;
        bc = r.bitcode, log = r.log;
      }
      r = compiler()->link({bc}, targetOptions(p), true);
      r.bitcode = bc;
      r.log = log + r.log;
    });
    if (r.ok && cacheable) cacheStore(key, r);
  }
  p->log = r.log;
  if (r.bad_options) return settle(p, CL_INVALID_BUILD_OPTIONS, CL_BUILD_ERROR);
  if (!r.ok) return settle(p, CL_BUILD_PROGRAM_FAILURE, CL_BUILD_ERROR);
  p->exe = load(p->context.get(), std::move(r.program), p->log);
  if (!p->exe) return settle(p, CL_BUILD_PROGRAM_FAILURE, CL_BUILD_ERROR);
  p->bitcode = r.bitcode;
  p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
  return settle(p, CL_SUCCESS, CL_BUILD_SUCCESS);
}

// Runs a build now, or with a callback on another thread.
static cl_int start(cl_program p, Notify fn, void *data, std::function<cl_int()> work) {
  p->status = CL_BUILD_IN_PROGRESS;
  if (!fn) @autoreleasepool { std::lock_guard l(p->lock); return work(); }
  Ref<_cl_program> keep(p);
  dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
    { std::lock_guard l(keep->lock); work(); }
    fn(keep.get(), data);
  });
  return CL_SUCCESS;
}

static cl_int checkBuild(cl_program p, cl_uint n, const cl_device_id *d, Notify fn, void *data) {
  if (!valid(p)) return CL_INVALID_PROGRAM;
  if ((n == 0) != (d == nullptr) || (!fn && data)) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < n; i++)
    if (!valid(d[i]) || std::find(p->context->devices.begin(), p->context->devices.end(), d[i]) == p->context->devices.end()) return CL_INVALID_DEVICE;
  if (p->status == CL_BUILD_IN_PROGRESS || p->kernels) return CL_INVALID_OPERATION;
  return CL_SUCCESS;
}

} // namespace mcl

static cl_program newProgram(cl_context c) {
  auto *p = new _cl_program;
  p->context = Ref<_cl_context>(c);
  return p;
}

API cl_program CL_API_CALL clCreateProgramWithSource(cl_context c, cl_uint n, const char **s, const size_t *len, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if (!n || !s) return fail(CL_INVALID_VALUE);
  for (cl_uint i = 0; i < n; i++) if (!s[i]) return fail(CL_INVALID_VALUE);
  auto *p = newProgram(c);
  for (cl_uint i = 0; i < n; i++) p->source.append(s[i], len && len[i] ? strnlen(s[i], len[i]) : strlen(s[i]));
  if (err) *err = CL_SUCCESS;
  return p;
}

API cl_program CL_API_CALL clCreateProgramWithIL(cl_context c, const void *il, size_t len, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if (!il || !len || !isSpirv(il, len)) return fail(CL_INVALID_VALUE);
  auto *p = newProgram(c);
  p->il.assign((const char *)il, len);
  if (err) *err = CL_SUCCESS;
  return p;
}

API cl_program CL_API_CALL clCreateProgramWithBinary(cl_context c, cl_uint n, const cl_device_id *d, const size_t *len, const unsigned char **bin, cl_int *status, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if (!n || !d || !len || !bin) return fail(CL_INVALID_VALUE);
  for (cl_uint i = 0; i < n; i++) if (!valid(d[i])) return fail(CL_INVALID_DEVICE);
  for (cl_uint i = 0; i < n; i++)
    if (!len[i] || !bin[i]) { if (status) status[i] = CL_INVALID_VALUE; return fail(CL_INVALID_VALUE); }
  auto bad = [&](cl_program p) { if (p) unref(p); if (status) status[0] = CL_INVALID_BINARY; return fail(CL_INVALID_BINARY); };
  const unsigned char *b = bin[0];
  size_t size = len[0];
  auto *p = newProgram(c);
  if (isSpirv(b, size)) { // cl_khr_spir's successor: accepted here too
    p->il.assign((const char *)b, size);
  } else {
    BinaryHeader h;
    if (size < sizeof h) return bad(p);
    memcpy(&h, b, sizeof h);
    if (memcmp(h.magic, "MCLB", 4) || h.version != kBinaryVersion || !compiler()) return bad(p);
    if ((uint64_t)h.name_size + h.options_size + h.bitcode_size > size - sizeof h) return bad(p);
    auto *at = (const char *)b + sizeof h;
    auto take = [&](size_t n) { return std::string(std::exchange(at, at + n), n); };
    bool current = take(h.name_size) == compiler()->version();
    p->options = p->host_options = take(h.options_size);
    p->bitcode = take(h.bitcode_size);
    std::string body(at, (const char *)b + size - at);
    p->from_binary = true;
    p->binary_type = h.type;
    if (h.type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE) {
      Program prog;
      @autoreleasepool {
        if (!current) {
          Result r;
          onBigStack([&] { r = compiler()->link({p->bitcode}, targetOptions(p), true); });
          if (!r.ok) return bad(p);
          prog = std::move(r.program);
        } else if (!deserialize(body, prog)) return bad(p);
        if (!(p->exe = load(c, std::move(prog), p->log))) return bad(p);
      }
    } else {
      bool ok = false;
      onBigStack([&] { ok = compiler()->link({p->bitcode}, "", false).ok; });
      if (!ok) return bad(p);
    }
  }
  if (status) for (cl_uint i = 0; i < n; i++) status[i] = CL_SUCCESS;
  if (err) *err = CL_SUCCESS;
  return p;
}
API cl_program CL_API_CALL clCreateProgramWithBuiltInKernels(cl_context c, cl_uint n, const cl_device_id *d, const char *names, cl_int *err) {
  if (err) *err = !valid(c) ? CL_INVALID_CONTEXT : !n || !d || !names ? CL_INVALID_VALUE : CL_INVALID_VALUE;
  return nullptr;
}

API cl_int CL_API_CALL clBuildProgram(cl_program p, cl_uint n, const cl_device_id *d, const char *opts, Notify fn, void *data) {
  if (cl_int e = checkBuild(p, n, d, fn, data)) return e;
  p->setOptions(opts);
  return start(p, fn, data, [p] { return buildNow(p); });
}

API cl_int CL_API_CALL clCompileProgram(cl_program p, cl_uint n, const cl_device_id *d, const char *opts, cl_uint nh, const cl_program *heads, const char **names, Notify fn, void *data) {
  if (cl_int e = checkBuild(p, n, d, fn, data)) return e;
  if ((nh == 0) != (heads == nullptr) || (nh == 0) != (names == nullptr)) return CL_INVALID_VALUE;
  if (p->from_binary || (p->source.empty() && p->il.empty())) return CL_INVALID_OPERATION;
  std::vector<std::pair<std::string, std::string>> h;
  for (cl_uint i = 0; i < nh; i++) {
    if (!valid(heads[i])) return CL_INVALID_PROGRAM;
    h.push_back({names[i], heads[i]->source});
  }
  p->setOptions(opts);
  return start(p, fn, data, [p, h] {
    if (!compiler()) return settle(p, CL_COMPILER_NOT_AVAILABLE, CL_BUILD_ERROR);
    Result r;
    onBigStack([&] { r = compileModule(p, p->host_options, h); });
    p->log = r.log;
    if (r.bad_options) return settle(p, CL_INVALID_COMPILER_OPTIONS, CL_BUILD_ERROR);
    if (!r.ok) return settle(p, CL_COMPILE_PROGRAM_FAILURE, CL_BUILD_ERROR);
    p->bitcode = r.bitcode;
    p->exe = nullptr;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
    return settle(p, CL_SUCCESS, CL_BUILD_SUCCESS);
  });
}

API cl_program CL_API_CALL clLinkProgram(cl_context c, cl_uint n, const cl_device_id *d, const char *opts, cl_uint np, const cl_program *in, Notify fn, void *data, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if ((n == 0) != (d == nullptr) || !np || !in || (!fn && data)) return fail(CL_INVALID_VALUE);
  for (cl_uint i = 0; i < n; i++)
    if (!valid(d[i]) || std::find(c->devices.begin(), c->devices.end(), d[i]) == c->devices.end()) return fail(CL_INVALID_DEVICE);
  std::vector<std::string> mods;
  for (cl_uint i = 0; i < np; i++) {
    if (!valid(in[i])) return fail(CL_INVALID_PROGRAM);
    if (in[i]->binary_type != CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT && in[i]->binary_type != CL_PROGRAM_BINARY_TYPE_LIBRARY) return fail(CL_INVALID_OPERATION);
    mods.push_back(in[i]->bitcode);
  }
  auto *p = newProgram(c);
  p->setOptions(opts);
  bool library = p->options.find("-create-library") != std::string::npos;
  p->objects = mods;
  auto work = [p, mods, library] {
    if (!compiler()) return settle(p, CL_LINKER_NOT_AVAILABLE, CL_BUILD_ERROR);
    Result r;
    onBigStack([&] {
      // Check the options as link options, whatever is being made.
      if (!library) r = compiler()->link({mods[0]}, p->options, false);
      if (library || r.ok) r = compiler()->link(mods, targetOptions(p), !library);
    });
    p->log = r.log;
    if (r.bad_options) return settle(p, CL_INVALID_LINKER_OPTIONS, CL_BUILD_ERROR);
    if (!r.ok) return settle(p, CL_LINK_PROGRAM_FAILURE, CL_BUILD_ERROR);
    if (library) p->bitcode = r.bitcode, p->binary_type = CL_PROGRAM_BINARY_TYPE_LIBRARY;
    else if (!(p->exe = load(p->context.get(), std::move(r.program), p->log))) return settle(p, CL_LINK_PROGRAM_FAILURE, CL_BUILD_ERROR);
    else p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
    return settle(p, CL_SUCCESS, CL_BUILD_SUCCESS);
  };
  cl_int e = start(p, fn, data, work);
  if (err) *err = e;
  // A failed link still returns a program, for its log, unless the options were wrong.
  if (e == CL_INVALID_LINKER_OPTIONS) return unref(p), nullptr;
  return p;
}

API cl_int CL_API_CALL clRetainProgram(cl_program p) { return retainApi(p, CL_INVALID_PROGRAM); }
API cl_int CL_API_CALL clReleaseProgram(cl_program p) { return releaseApi(p, CL_INVALID_PROGRAM); }
API cl_int CL_API_CALL clUnloadCompiler(void) { return CL_SUCCESS; }
API cl_int CL_API_CALL clUnloadPlatformCompiler(cl_platform_id p) { return valid(p) ? CL_SUCCESS : CL_INVALID_PLATFORM; }
API cl_int CL_API_CALL clSetProgramReleaseCallback(cl_program p, void(CL_CALLBACK *fn)(cl_program, void *), void *) {
  return !valid(p) ? CL_INVALID_PROGRAM : !fn ? CL_INVALID_VALUE : CL_INVALID_OPERATION; // no program-scope destructors
}
API cl_int CL_API_CALL clSetProgramSpecializationConstant(cl_program p, cl_uint id, size_t size, const void *v) {
  if (!valid(p) || p->il.empty()) return CL_INVALID_PROGRAM;
  std::vector<SpecConstant> list;
  if (!compiler() || !compiler()->specConstants(p->il, list)) return CL_INVALID_PROGRAM;
  for (auto &s : list) {
    if (s.id != id) continue;
    if (size != s.size || !v) return CL_INVALID_VALUE;
    uint64_t x = 0;
    memcpy(&x, v, size);
    p->spec_constants[id] = x;
    return CL_SUCCESS;
  }
  return CL_INVALID_SPEC_ID;
}

API cl_int CL_API_CALL clGetProgramInfo(cl_program p, cl_program_info q, size_t size, void *value, size_t *ret) {
  if (!valid(p)) return CL_INVALID_PROGRAM;
  Info i{size, value, ret};
  switch (q) {
  case CL_PROGRAM_REFERENCE_COUNT: return i.put<cl_uint>(p->api_refs);
  case CL_PROGRAM_CONTEXT: return i.put<cl_context>(p->context.get());
  case CL_PROGRAM_NUM_DEVICES: return i.put<cl_uint>(p->context->devices.size());
  case CL_PROGRAM_DEVICES: return i.list(p->context->devices);
  case CL_PROGRAM_SOURCE: return i.put(p->source);
  case CL_PROGRAM_IL: return i.bytes(p->il.data(), p->il.size());
  case CL_PROGRAM_BINARY_SIZES: {
    std::vector<size_t> v(p->context->devices.size(), packBinary(p).size());
    return i.list(v);
  }
  case CL_PROGRAM_BINARIES: {
    size_t n = p->context->devices.size();
    if (ret) *ret = n * sizeof(char *);
    if (!value) return CL_SUCCESS;
    if (size < n * sizeof(char *)) return CL_INVALID_VALUE;
    std::string b = packBinary(p);
    for (size_t k = 0; k < n; k++) if (auto *dst = ((unsigned char **)value)[k]) memcpy(dst, b.data(), b.size());
    return CL_SUCCESS;
  }
  case CL_PROGRAM_NUM_KERNELS:
    return p->exe ? i.put<size_t>(std::count_if(p->exe->program.kernels.begin(), p->exe->program.kernels.end(), [](auto &k) { return !k.block; }))
                  : CL_INVALID_PROGRAM_EXECUTABLE;
  case CL_PROGRAM_KERNEL_NAMES: {
    if (!p->exe) return CL_INVALID_PROGRAM_EXECUTABLE;
    std::string s;
    for (auto &k : p->exe->program.kernels)
      if (!k.block) s += (s.empty() ? "" : ";") + k.name;
    return i.put(s);
  }
  case CL_PROGRAM_SCOPE_GLOBAL_CTORS_PRESENT: case CL_PROGRAM_SCOPE_GLOBAL_DTORS_PRESENT: return i.put<cl_bool>(CL_FALSE);
  }
  return CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clGetProgramBuildInfo(cl_program p, cl_device_id d, cl_program_build_info q, size_t size, void *value, size_t *ret) {
  if (!valid(p)) return CL_INVALID_PROGRAM;
  if (!valid(d) || std::find(p->context->devices.begin(), p->context->devices.end(), d) == p->context->devices.end()) return CL_INVALID_DEVICE;
  Info i{size, value, ret};
  switch (q) {
  case CL_PROGRAM_BUILD_STATUS: return i.put<cl_build_status>(p->status);
  case CL_PROGRAM_BUILD_OPTIONS: return i.put(p->options);
  case CL_PROGRAM_BUILD_LOG: return i.put(p->status == CL_BUILD_IN_PROGRESS ? std::string() : p->log);
  case CL_PROGRAM_BINARY_TYPE: return i.put(p->binary_type);
  case CL_PROGRAM_BUILD_GLOBAL_VARIABLE_TOTAL_SIZE: return i.put<size_t>(p->exe ? p->exe->program.globals.size() : 0);
  }
  return CL_INVALID_VALUE;
}

// --- Kernels ---------------------------------------------------------------------------

id<MTLComputePipelineState> mcl::kernelPipeline(Executable &x, const KernelInfo &k, std::string &err) { return pipeline(x, k, err); }

static cl_kernel makeKernel(cl_program p, const KernelInfo &info, cl_int &err) {
  std::string why;
  id<MTLComputePipelineState> pso = pipeline(*p->exe, info, why);
  if (!pso) {
    logf("kernel %s: %s", info.name.c_str(), why.c_str());
    err = CL_OUT_OF_RESOURCES;
    return nullptr;
  }
  auto *k = new _cl_kernel;
  k->program = Ref<_cl_program>(p);
  p->kernels++;
  k->exe = p->exe;
  k->info = &info;
  k->pipeline = pso;
  k->args.resize(info.args.size());
  err = CL_SUCCESS;
  return k;
}
API cl_kernel CL_API_CALL clCreateKernel(cl_program p, const char *name, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(p)) return fail(CL_INVALID_PROGRAM);
  if (!name) return fail(CL_INVALID_VALUE);
  if (!p->exe) return fail(CL_INVALID_PROGRAM_EXECUTABLE);
  for (auto &k : p->exe->program.kernels)
    if (k.name == name && !k.block) @autoreleasepool {
      cl_int e;
      cl_kernel r = makeKernel(p, k, e);
      if (err) *err = e;
      return r;
    }
  return fail(CL_INVALID_KERNEL_NAME);
}
API cl_int CL_API_CALL clCreateKernelsInProgram(cl_program p, cl_uint n, cl_kernel *out, cl_uint *count) {
  if (!valid(p)) return CL_INVALID_PROGRAM;
  if (!p->exe) return CL_INVALID_PROGRAM_EXECUTABLE;
  std::vector<const KernelInfo *> v; // a block's kernel is enqueue_kernel's
  for (auto &k : p->exe->program.kernels)
    if (!k.block) v.push_back(&k);
  if (out && n < v.size()) return CL_INVALID_VALUE;
  if (count) *count = v.size();
  @autoreleasepool {
    for (size_t i = 0; out && i < v.size(); i++) {
      cl_int e;
      if (!(out[i] = makeKernel(p, *v[i], e))) return e;
    }
  }
  return CL_SUCCESS;
}
API cl_kernel CL_API_CALL clCloneKernel(cl_kernel s, cl_int *err) {
  if (!valid(s)) { if (err) *err = CL_INVALID_KERNEL; return nullptr; }
  auto *k = new _cl_kernel;
  std::lock_guard l(s->lock);
  k->program = s->program;
  k->program->kernels++;
  k->exe = s->exe, k->info = s->info, k->pipeline = s->pipeline, k->args = s->args;
  if (err) *err = CL_SUCCESS;
  return k;
}
API cl_int CL_API_CALL clRetainKernel(cl_kernel k) { return retainApi(k, CL_INVALID_KERNEL); }
API cl_int CL_API_CALL clReleaseKernel(cl_kernel k) { return releaseApi(k, CL_INVALID_KERNEL); }

template <class T> static T readHandle(const void *v) {
  uintptr_t h = 0;
  if (v) memcpy(&h, v, g_client.pointer_size);
  return (T)h;
}
API cl_int CL_API_CALL clSetKernelArg(cl_kernel k, cl_uint i, size_t size, const void *v) {
  if (!valid(k)) return CL_INVALID_KERNEL;
  if (i >= k->args.size()) return CL_INVALID_ARG_INDEX;
  const KernelArg &a = k->info->args[i];
  ArgValue n;
  n.set = true;
  switch (a.kind) {
  case ArgKind::Pod:
    if (!v) return CL_INVALID_ARG_VALUE;
    if (size != a.size) return CL_INVALID_ARG_SIZE;
    n.pod.assign((const uint8_t *)v, (const uint8_t *)v + size);
    break;
  case ArgKind::Local:
    if (v) return CL_INVALID_ARG_VALUE;
    n.local = size; // zero is valid since 3.1
    break;
  case ArgKind::Sampler: {
    if (size != g_client.pointer_size) return CL_INVALID_ARG_SIZE;
    auto s = readHandle<cl_sampler>(v);
    if (!valid(s)) return CL_INVALID_SAMPLER;
    n.sampler = Ref<_cl_sampler>(s);
    break;
  }
  case ArgKind::Queue: {
    if (size != g_client.pointer_size) return CL_INVALID_ARG_SIZE;
    auto q = readHandle<cl_command_queue>(v);
    if (!valid(q) || !q->onDevice()) return CL_INVALID_DEVICE_QUEUE;
    n.device_queue = q->records;
    n.address = q->records.gpuAddress;
    break;
  }
  case ArgKind::Global:
  case ArgKind::Constant:
  case ArgKind::Image: {
    if (size != g_client.pointer_size) return CL_INVALID_ARG_SIZE;
    auto m = readHandle<cl_mem>(v);
    if (a.kind == ArgKind::Image) {
      if (!v) return CL_INVALID_ARG_VALUE;
      if (!valid(m) || !m->isImage()) return CL_INVALID_MEM_OBJECT;
      bool rd = a.access_qualifier == CL_KERNEL_ARG_ACCESS_READ_ONLY, wr = a.access_qualifier == CL_KERNEL_ARG_ACCESS_WRITE_ONLY;
      if ((!rd && m->flags & CL_MEM_READ_ONLY) || (!wr && m->flags & CL_MEM_WRITE_ONLY)) return CL_INVALID_ARG_VALUE;
    } else if (a.type_qualifier & CL_KERNEL_ARG_TYPE_PIPE) {
      if (!valid(m) || m->type != CL_MEM_OBJECT_PIPE) return CL_INVALID_MEM_OBJECT;
    } else if (m && (!valid(m) || m->type != CL_MEM_OBJECT_BUFFER)) {
      return CL_INVALID_MEM_OBJECT;
    }
    n.mem = ArgMem(m);
    break;
  }
  default: return CL_INVALID_ARG_VALUE;
  }
  std::lock_guard l(k->lock);
  k->args[i] = std::move(n);
  return CL_SUCCESS;
}

API cl_int CL_API_CALL clGetKernelInfo(cl_kernel k, cl_kernel_info q, size_t size, void *value, size_t *ret) {
  if (!valid(k)) return CL_INVALID_KERNEL;
  Info i{size, value, ret};
  switch (q) {
  case CL_KERNEL_FUNCTION_NAME: return i.put(k->info->name);
  case CL_KERNEL_NUM_ARGS: return i.put<cl_uint>(k->args.size());
  case CL_KERNEL_REFERENCE_COUNT: return i.put<cl_uint>(k->api_refs);
  case CL_KERNEL_CONTEXT: return i.put<cl_context>(k->program->context.get());
  case CL_KERNEL_PROGRAM: return i.put<cl_program>(k->program.get());
  case CL_KERNEL_ATTRIBUTES: return i.put(k->program->il.empty() ? k->info->attributes : ""); // OpenCL C only
  }
  return CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clGetKernelArgInfo(cl_kernel k, cl_uint n, cl_kernel_arg_info q, size_t size, void *value, size_t *ret) {
  if (!valid(k)) return CL_INVALID_KERNEL;
  if (n >= k->args.size()) return CL_INVALID_ARG_INDEX;
  const KernelArg &a = k->info->args[n];
  Info i{size, value, ret};
  switch (q) {
  case CL_KERNEL_ARG_ADDRESS_QUALIFIER: return i.put<cl_kernel_arg_address_qualifier>(a.address_qualifier);
  case CL_KERNEL_ARG_ACCESS_QUALIFIER: return i.put<cl_kernel_arg_access_qualifier>(a.access_qualifier);
  case CL_KERNEL_ARG_TYPE_NAME: return i.put(a.type_name);
  case CL_KERNEL_ARG_TYPE_QUALIFIER: return i.put<cl_kernel_arg_type_qualifier>(a.type_qualifier);
  case CL_KERNEL_ARG_NAME: return i.put(a.name);
  }
  return CL_INVALID_VALUE;
}

// Bytes of __local memory: the kernel's own, then each argument's block.
static size_t localLayout(cl_kernel k, std::vector<uint32_t> *offsets) {
  size_t n = k->info->local_size;
  for (size_t i = 0; i < k->args.size(); i++) {
    if (k->info->args[i].kind != ArgKind::Local) continue;
    size_t a = k->info->args[i].align;
    n = (n + a - 1) / a * a;
    if (offsets) offsets->push_back(n);
    n += k->args[i].local;
  }
  return n;
}

API cl_int CL_API_CALL clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id d, cl_kernel_work_group_info q, size_t size, void *value, size_t *ret) {
  if (!valid(k)) return CL_INVALID_KERNEL;
  auto &devs = k->program->context->devices;
  if (d ? std::find(devs.begin(), devs.end(), d) == devs.end() : devs.size() > 1) return CL_INVALID_DEVICE;
  Info i{size, value, ret};
  switch (q) {
  case CL_KERNEL_WORK_GROUP_SIZE: return i.put<size_t>(std::min<size_t>(k->pipeline.maxTotalThreadsPerThreadgroup, devs[0]->max_wg));
  case CL_KERNEL_COMPILE_WORK_GROUP_SIZE: { auto *r = k->info->reqd_wg_size; return i.put(std::array<size_t, 3>{r[0], r[1], r[2]}); }
  case CL_KERNEL_LOCAL_MEM_SIZE: { std::lock_guard l(k->lock); return i.put<cl_ulong>(localLayout(k, nullptr)); }
  case CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: return i.put<size_t>(k->pipeline.threadExecutionWidth);
  case CL_KERNEL_PRIVATE_MEM_SIZE: return i.put<cl_ulong>(k->info->private_size);
  }
  return CL_INVALID_VALUE; // CL_KERNEL_GLOBAL_WORK_SIZE is for custom devices and built-in kernels
}

API cl_int CL_API_CALL clGetKernelSubGroupInfo(cl_kernel k, cl_device_id d, cl_kernel_sub_group_info q, size_t in, const void *iv, size_t size, void *value, size_t *ret) {
  if (!valid(k)) return CL_INVALID_KERNEL;
  auto &devs = k->program->context->devices;
  if (d ? std::find(devs.begin(), devs.end(), d) == devs.end() : devs.size() > 1) return CL_INVALID_DEVICE;
  Info i{size, value, ret};
  size_t width = k->pipeline.threadExecutionWidth, max = std::min<size_t>(k->pipeline.maxTotalThreadsPerThreadgroup, devs[0]->max_wg);
  size_t total = 1;
  if (q == CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE || q == CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE) {
    if (!iv || !in || in % sizeof(size_t) || in > 3 * sizeof(size_t)) return CL_INVALID_VALUE;
    for (size_t j = 0; j < in / sizeof(size_t); j++) total *= ((const size_t *)iv)[j];
    if (!total) return CL_INVALID_VALUE;
  }
  switch (q) {
  case CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE: return i.put<size_t>(std::min(width, total));
  case CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE: return i.put<size_t>((total + width - 1) / width);
  case CL_KERNEL_LOCAL_SIZE_FOR_SUB_GROUP_COUNT: {
    if (!iv || in != sizeof(size_t)) return CL_INVALID_VALUE;
    size_t n = *(const size_t *)iv * width;
    bool ok = n && n <= max;
    if (size_t r = (size_t)k->info->reqd_wg_size[0] * k->info->reqd_wg_size[1] * k->info->reqd_wg_size[2]) ok &= r == n;
    if (value && (size % sizeof(size_t) || !size || size > 3 * sizeof(size_t))) return CL_INVALID_VALUE;
    size_t dims = value ? size / sizeof(size_t) : 3, v[3] = {ok ? n : 0, size_t(ok), size_t(ok)};
    return i.bytes(v, dims * sizeof(size_t));
  }
  case CL_KERNEL_MAX_NUM_SUB_GROUPS: return i.put<size_t>(std::max<size_t>(1, max / width));
  case CL_KERNEL_COMPILE_NUM_SUB_GROUPS: return i.put<size_t>(0);
  case CL_KERNEL_COMPILE_SUB_GROUP_SIZE_INTEL: return i.put<size_t>(k->info->reqd_sub_group_size);
  }
  return CL_INVALID_VALUE;
}

// --- Dispatch --------------------------------------------------------------------------

// A local size for a range the application left to us: divides the range, fills SIMD-groups.
static MTLSize pickLocal(cl_kernel k, const size_t g[3], cl_uint dims) {
  auto *r = k->info->reqd_wg_size;
  if (r[0]) return MTLSizeMake(r[0], r[1], r[2]);
  size_t max = std::min<size_t>(k->pipeline.maxTotalThreadsPerThreadgroup, 1024), width = k->pipeline.threadExecutionWidth, l[3] = {1, 1, 1};
  auto best = [](size_t n, size_t cap, size_t step) { // the largest divisor, preferring multiples of step
    size_t any = 1;
    for (size_t d = std::min(n, cap); d > 1; d--)
      if (n % d == 0) { if (d % step == 0) return d; if (any == 1) any = d; }
    return any;
  };
  size_t cap = dims > 1 ? std::min<size_t>(max, width) : std::min<size_t>(max, 256);
  l[0] = best(g[0], cap, width);
  if (dims > 1) l[1] = best(g[1], std::min<size_t>(max / l[0], 8), 8);
  if (dims > 2) l[2] = best(g[2], std::min<size_t>(max / l[0] / l[1], 4), 4);
  return MTLSizeMake(l[0], l[1], l[2]);
}

static cl_int checkRange(cl_kernel k, cl_device_id d, cl_uint dims, const size_t *off, const size_t *global, const size_t *local, size_t g[3], size_t o[3], size_t l[3], bool &empty) {
  if (dims < 1 || dims > 3) return CL_INVALID_WORK_DIMENSION;
  empty = !global;
  for (cl_uint i = 0; i < 3; i++) {
    g[i] = i < dims && global ? global[i] : 1;
    o[i] = i < dims && off ? off[i] : 0;
    l[i] = i < dims && local ? local[i] : 1;
    if (!g[i]) empty = true;
    if (g[i] > UINT32_MAX) return CL_INVALID_GLOBAL_WORK_SIZE;
    if (o[i] + g[i] < o[i]) return CL_INVALID_GLOBAL_OFFSET;
  }
  auto *r = k->info->reqd_wg_size;
  if (local) {
    size_t n = 1;
    for (int i = 0; i < 3; i++) {
      if (!l[i]) return CL_INVALID_WORK_GROUP_SIZE;
      if (l[i] > d->max_wg) return CL_INVALID_WORK_ITEM_SIZE;
      if (r[0] && l[i] != r[i]) return CL_INVALID_WORK_GROUP_SIZE;
      n *= l[i];
    }
    if (n > k->pipeline.maxTotalThreadsPerThreadgroup) return CL_INVALID_WORK_GROUP_SIZE;
  }
  const size_t chk[3] = {local ? l[0] : r[0], local ? l[1] : r[1], local ? l[2] : r[2]};
  // Before OpenCL 2.0 the groups must fill the range.
  bool uniform = k->program->options.find("-cl-uniform-work-group-size") != std::string::npos ||
                 (k->program->il.empty() && k->program->options.find("-cl-std=CL3") == std::string::npos && k->program->options.find("-cl-std=CL2") == std::string::npos);
  if (chk[0] && uniform)
    for (int i = 0; i < 3; i++) if (g[i] % chk[i]) return CL_INVALID_WORK_GROUP_SIZE;
  return CL_SUCCESS;
}

API cl_int CL_API_CALL clGetKernelSuggestedLocalWorkSize(cl_command_queue q, cl_kernel k, cl_uint dims, const size_t *off, const size_t *global, size_t *out) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid(k)) return CL_INVALID_KERNEL;
  if (k->program->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
  if (!out) return CL_INVALID_VALUE;
  {
    std::lock_guard l(k->lock);
    for (auto &a : k->args) if (!a.set) return CL_INVALID_KERNEL_ARGS;
  }
  size_t g[3], o[3], l[3];
  bool empty;
  if (cl_int e = checkRange(k, q->device, dims, off, global, nullptr, g, o, l, empty)) return e;
  if (empty) return CL_INVALID_GLOBAL_WORK_SIZE;
  MTLSize s = pickLocal(k, g, dims);
  size_t v[3] = {s.width, s.height, s.depth};
  std::copy_n(v, dims, out);
  return CL_SUCCESS;
}

cl_int mcl::enqueueKernel(cl_command_queue q, cl_kernel k, cl_uint dims, const size_t *off, const size_t *global, const size_t *local, cl_uint n, const cl_event *list,
                          cl_event *ev, cl_command_type type) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid(k)) return CL_INVALID_KERNEL;
  if (k->program->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
  size_t g[3], o[3], l[3];
  bool empty;
  if (cl_int e = checkRange(k, q->device, dims, off, global, local, g, o, l, empty)) return e;
  if (cl_int e = checkWaitList(q->context.get(), n, list)) return e;
  const KernelInfo &info = *k->info;
  Event e = newCommand(q, type);
  std::vector<uint8_t> root(std::max<size_t>(info.root_size, sizeof(Root)));
  size_t tg;
  {
    std::lock_guard lock(k->lock);
    std::vector<uint32_t> locals;
    tg = localLayout(k, &locals);
    size_t nl = 0;
    for (size_t i = 0; i < k->args.size(); i++) {
      const ArgValue &v = k->args[i];
      const KernelArg &a = info.args[i];
      if (!v.set || (v.mem && v.mem->gone)) return CL_INVALID_KERNEL_ARGS;
      if (v.mem)
        if (cl_int e = checkHeld(v.mem.ref().get())) return e;
      auto put = [&](auto x) { memcpy(&root[a.offset], &x, sizeof x); };
      switch (a.kind) {
      case ArgKind::Pod: memcpy(&root[a.offset], v.pod.data(), v.pod.size()); break;
      case ArgKind::Local: put(locals[nl++]); break;
      case ArgKind::Sampler: put(v.sampler->bits); break;
      case ArgKind::Image: put((uint64_t)v.mem->descriptor.gpuAddress); e->mems.push_back(v.mem.ref()); break;
      default:
        put(v.mem ? v.mem->address() : v.address);
        if (v.mem) e->mems.push_back(v.mem.ref());
      }
    }
  }
  if (tg > q->device->local_mem) return CL_OUT_OF_RESOURCES;
  if (empty) return submit(e, n, list, ev); // nothing to run, still a command

  MTLSize grid = MTLSizeMake(g[0], g[1], g[2]), group = local ? MTLSizeMake(l[0], l[1], l[2]) : pickLocal(k, g, dims);
  auto *r = (Root *)root.data();
  size_t gs[3] = {group.width, group.height, group.depth};
  for (int i = 0; i < 3; i++) {
    r->global_offset[i] = o[i], r->global_size[i] = g[i];
    r->enqueued_local_size[i] = gs[i], r->num_groups[i] = (g[i] + gs[i] - 1) / gs[i];
  }
  r->work_dim = dims;
  r->samplers = q->device->samplers.gpuAddress;
  auto exe = k->exe;
  if (exe->globals) r->globals = exe->globals.gpuAddress;
  id<MTLComputePipelineState> pso = k->pipeline;
  auto *c = q->context.get();
  e->keep.push_back(exe);
  bool prints = info.uses_printf, uniform = g[0] % gs[0] == 0 && g[1] % gs[1] == 0 && g[2] % gs[2] == 0;
  bool enqueues = info.uses_enqueue;
  if (enqueues) {
    r->device_queue = defaultDeviceQueue(c);
    e->hold = e->enqueues = true; // what it enqueues runs before the commands after it
  }
  MTLSize groups = MTLSizeMake(r->num_groups[0], r->num_groups[1], r->num_groups[2]);
  e->encode = [=, root = std::move(root)](Queue &mq, _cl_event &self) mutable -> cl_int {
    if (prints) {
      id<MTLBuffer> pb = c->staging((1 << 20) + sizeof(PrintfHeader));
      if (!pb) return CL_OUT_OF_RESOURCES;
      auto *h = (PrintfHeader *)pb.contents;
      *h = {0, (1 << 20) / 4};
      ((Root *)root.data())->printf_buffer = pb.gpuAddress;
      self.finish = [=] {
        auto *h = (const PrintfHeader *)pb.contents;
        printResults(exe->program, (const uint32_t *)(h + 1), std::min(h->cursor, h->capacity));
        c->recycle(pb);
      };
    }
    if (enqueues) {
      auto then = self.finish;
      auto *ep = &self;
      cl_command_queue hq = self.queue.get();
      self.finish = [=] {
        if (then) then();
        startChildren(ep, hq, exe);
      };
    }
    id<MTLComputeCommandEncoder> enc = mq.computeEncoder();
    [enc setComputePipelineState:pso];
    [enc setBytes:root.data() length:root.size() atIndex:0];
    if (tg) [enc setThreadgroupMemoryLength:(tg + 15) & ~size_t(15) atIndex:0];
    if (uniform) [enc dispatchThreadgroups:groups threadsPerThreadgroup:group];
    else [enc dispatchThreads:grid threadsPerThreadgroup:group];
    return CL_SUCCESS;
  };
  return submit(e, n, list, ev);
}

API cl_int CL_API_CALL clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint dims, const size_t *off, const size_t *global, const size_t *local, cl_uint n, const cl_event *l, cl_event *ev) {
  @autoreleasepool { return enqueueKernel(q, k, dims, off, global, local, n, l, ev, CL_COMMAND_NDRANGE_KERNEL); }
}
API cl_int CL_API_CALL clEnqueueTask(cl_command_queue q, cl_kernel k, cl_uint n, const cl_event *l, cl_event *ev) {
  size_t one = 1;
  @autoreleasepool { return enqueueKernel(q, k, 1, nullptr, &one, &one, n, l, ev, CL_COMMAND_TASK); }
}
API cl_int CL_API_CALL clEnqueueNativeKernel(cl_command_queue q, void(CL_CALLBACK *)(void *), void *, size_t, cl_uint, const cl_mem *, const void **, cl_uint, const cl_event *, cl_event *) {
  return valid(q) ? CL_INVALID_OPERATION : CL_INVALID_COMMAND_QUEUE; // CL_EXEC_NATIVE_KERNEL is not offered
}
