// The runtime's objects. A handle is a pointer to one of these, whose first word is the ICD
// dispatch table. One lock, g_lock, guards queue and event state, and is held while commands
// are encoded and completed; compilation and the application's callbacks run outside it.
#pragma once
#define CL_TARGET_OPENCL_VERSION 310
#define CL_USE_DEPRECATED_OPENCL_1_0_APIS
#define CL_USE_DEPRECATED_OPENCL_1_1_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_2_0_APIS
#define CL_USE_DEPRECATED_OPENCL_2_1_APIS
#define CL_USE_DEPRECATED_OPENCL_2_2_APIS
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <CL/cl_gl.h>
#include "../../../include/metalcl/direct3d.h"
#include <CL/cl_icd.h>
#import <Metal/Metal.h>
#include "../../../include/metalcl/client.h"
#include "../compiler/abi.h"
#include "../compiler/compiler.h"
#include "shared_semaphore.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define API extern "C" __attribute__((visibility("default")))

namespace mcl {

// client.mm
extern mcl_client g_client;
extern bool g_native; // it is the default one
void *allocObject(size_t size);
void freeObject(void *p, size_t size);
id<MTLBuffer> visibleBuffer(id<MTLDevice> d, size_t size); // memory the program can be given a pointer to
const char *visibleString(const char *s);                  // a constant

extern std::mutex g_lock;
extern std::condition_variable g_changed; // an event completed

enum class Magic : uint32_t {
  Platform = 0x4d434c50, Device = 0x4d434c44, Context = 0x4d434c43, Queue = 0x4d434c51, Mem = 0x4d434c4d,
  Sampler = 0x4d434c53, Program = 0x4d434c47, Kernel = 0x4d434c4b, Event = 0x4d434c45, CommandBuffer = 0x4d434c42, Semaphore = 0x4d434c53 + 0x100, Dead = 0xdeadc1c1
};

template <Magic M> struct Object {
  const void *dispatch = g_client.dispatch;
  Magic magic = M;
  std::atomic<int32_t> refs{1};     // all references
  std::atomic<cl_uint> api_refs{1}; // what the application holds, and sees
  static void *operator new(size_t n) { return allocObject(n); }
  static void operator delete(void *p, size_t n) { freeObject(p, n); }
};

template <class T> bool valid(T *o) { return o && o->magic == T::kMagic; }

// Internal references. An object is destroyed when the last of either kind goes.
template <class T> T *ref(T *o) { if (o) o->refs++; return o; }
template <class T> void unref(T *o) {
  if (!o) return;
  if constexpr (requires { o->releasing(); }) o->releasing();
  if (--o->refs == 0) {
    o->magic = Magic::Dead;
    delete o;
  }
}
template <class T> class Ref {
  T *p = nullptr;
public:
  Ref() = default;
  explicit Ref(T *o) : p(ref(o)) {}
  Ref(const Ref &r) : p(ref(r.p)) {}
  Ref(Ref &&r) noexcept : p(std::exchange(r.p, nullptr)) {}
  Ref &operator=(Ref r) noexcept { std::swap(p, r.p); return *this; }
  ~Ref() { unref(p); }
  static Ref adopt(T *o) { Ref r; r.p = o; return r; }
  T *get() const { return p; }
  T *operator->() const { return p; }
  explicit operator bool() const { return p; }
};
// clRetain*, clRelease*.
template <class T> cl_int retainApi(T *o, cl_int bad) { if (!valid(o)) return bad; o->api_refs++; o->refs++; return CL_SUCCESS; }
template <class T> cl_int releaseApi(T *o, cl_int bad) { if (!valid(o) || !o->api_refs) return bad; o->api_refs--; unref(o); return CL_SUCCESS; }

// clGet*Info results.
struct Info {
  size_t size;
  void *value;
  size_t *ret;
  cl_int bytes(const void *p, size_t n) {
    if (value) {
      if (size < n) return CL_INVALID_VALUE;
      if (n) memcpy(value, p, n);
    }
    if (ret) *ret = n;
    return CL_SUCCESS;
  }
  template <class T> cl_int put(const T &v) { return bytes(&v, sizeof v); }
  cl_int put(const char *s) { return bytes(s, strlen(s) + 1); }
  cl_int put(const std::string &s) { return bytes(s.c_str(), s.size() + 1); }
  template <class T> cl_int list(const std::vector<T> &v) { return bytes(v.data(), v.size() * sizeof(T)); }
};

struct Queue;
struct Batch;
bool logging();
void logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
uint64_t now(); // nanoseconds, the clock of profiling results

struct IdHash {
  size_t operator()(__unsafe_unretained id o) const { return std::hash<void *>()((__bridge void *)o); }
};
// What a command buffer may reach. It is kept until the command buffer has completed.
struct Residency {
  id<MTLResidencySet> settled, recent;
  void attach(id<MTLCommandBuffer> cb) const {
    if (settled) [cb useResidencySet:settled];
    if (recent) [cb useResidencySet:recent];
  }
};

} // namespace mcl

struct _cl_platform_id : mcl::Object<mcl::Magic::Platform> {
  static constexpr auto kMagic = mcl::Magic::Platform;
  std::vector<cl_device_id> devices;
};

struct _cl_device_id : mcl::Object<mcl::Magic::Device> {
  static constexpr auto kMagic = mcl::Magic::Device;
  cl_platform_id platform = nullptr;
  id<MTLDevice> mtl;
  std::string name;
  bool default_device = false;
  size_t max_wg = 1024, local_mem = 32768;
  cl_ulong max_alloc = 0, global_mem = 0;
  cl_uint units = 8, clock = 1000;
  size_t linear_align = 16, max_2d = 16384, max_3d = 2048, max_layers = 2048, max_texels = 0;
  bool denormals = false; // keeps them, in single precision
  id<MTLBuffer> samplers;                   // table of sampler resource IDs, then locks: abi.h
  std::vector<id<MTLSamplerState>> sampler_states;
  id<MTLComputePipelineState> fill; // clEnqueueFillBuffer
  std::once_flag fill_once;
  bool svm = false; // see offersSvm
  std::once_flag svm_once;
};

struct _cl_context : mcl::Object<mcl::Magic::Context> {
  static constexpr auto kMagic = mcl::Magic::Context;
  std::vector<cl_device_id> devices;
  std::vector<cl_context_properties> properties;
  void(CL_CALLBACK *notify)(const char *, const void *, size_t, void *) = nullptr;
  void *notify_data = nullptr;
  std::vector<std::pair<void(CL_CALLBACK *)(cl_context, void *), void *>> destructors;
  // Every allocation the GPU may reach through a pointer, and whether it is in `young`.
  // Their owners keep them until untrack(). All under residency_lock.
  std::unordered_map<__unsafe_unretained id<MTLAllocation>, bool, mcl::IdHash> resident;
  std::unordered_set<__unsafe_unretained id<MTLAllocation>, mcl::IdHash> young;
  id<MTLResidencySet> settled, recent;             // nil when out of date
  size_t settled_removed = 0, recent_removed = 0;  // bytes that they hold for nothing
  static constexpr size_t kKeepRemoved = 16 << 20;
  std::mutex residency_lock;
  // Bytes the program has released while commands still use them: not in a batch on its way
  // to the GPU yet, and in those that are (under g_lock).
  std::atomic<size_t> released{0};
  size_t releasing = 0;
  // Released memory that only kernel arguments refer to, oldest first. Not references.
  std::deque<cl_mem> stale;
  std::mutex stale_lock;
  std::deque<std::pair<cl_command_queue, std::shared_ptr<mcl::Batch>>> reclaim; // under g_lock
  std::mutex pool_lock;
  std::multimap<size_t, id<MTLBuffer>> pool; // staging
  size_t pool_bytes = 0;
  struct Svm { id<MTLBuffer> buffer; void *base; size_t size; cl_svm_mem_flags flags; };
  std::map<uintptr_t, Svm> svm; // by address, under g_lock
  // Enqueuing from kernels (enqueue.mm): the device queues, which are not references, the
  // default among them, and the device-side events that they share. Under device_lock,
  // which may be taken under g_lock but not the other way round.
  std::mutex device_lock;
  std::atomic<int> device_running{0}; // kernels whose children are still to run
  std::vector<cl_command_queue> device_queues;
  cl_command_queue default_device_queue = nullptr;
  void *gl_group = nullptr;               // the OpenGL objects it shares, or null: gl_sharing.mm
  std::map<void *, int> gl_resident;      // their storage, by its memory objects; under gl_lock
  std::mutex gl_lock;
  int direct3d = 0;                       // the version it shares objects with, 10 or 11, or 0: direct3d.mm
  id<MTLBuffer> device_events;
  bool crosses = false;        // a command has waited for another queue's; under g_lock
  cl_event enqueuer = nullptr; // the kernel that may be enqueuing now, not a reference; under g_lock

  ~_cl_context();
  id<MTLDevice> mtl() const { return devices[0]->mtl; }
  void track(id<MTLAllocation> a);
  void untrack(id<MTLAllocation> a);
  mcl::Residency residency(); // for a command buffer that is about to be committed
  void trimResidency();
  id<MTLBuffer> staging(size_t size, bool visible = false); // shared memory, recycled
  void recycle(id<MTLBuffer> b);
  std::optional<Svm> findSvm(const void *p);
  void freeSvm(void *p);
  void freeAllSvm();
};

namespace mcl {
constexpr cl_uint kPipeMaxPacket = 1024; // bytes

struct Mapping {
  void *ptr;
  size_t origin[3], region[3];
  size_t level; // of a mipmapped image
  size_t offset, size;
  cl_map_flags flags;
  id<MTLBuffer> staging; // images
  size_t row_pitch, slice_pitch;
};
} // namespace mcl

namespace mcl {
struct GlObject { // gl_sharing.mm
  mcl::Ref<_cl_context> context;
  void *object = nullptr; // wmgl_shared_object
  id<MTLResource> storage;
  cl_gl_object_type type = 0;
  cl_GLuint name = 0;
  cl_GLenum target = 0;
  cl_GLint level = 0;
  ~GlObject();
};
} // namespace mcl

namespace mcl {
// Memory from outside OpenCL: external.mm. An image that a linear texture cannot show has its
// own storage, with copies when it is acquired and released.
struct External {
  id<MTLBuffer> copied; // the shared memory, if the image is not a view of it
};
} // namespace mcl

namespace mcl {
// A Direct3D resource, whose contents the host moves to and from the object's memory: direct3d.mm.
struct Direct3DObject {
  int version = 0; // 10 or 11
  size_t resource = 0; // its address in the program
  cl_uint subresource = 0;
  bool held = false; // acquired
};
} // namespace mcl

struct _cl_mem : mcl::Object<mcl::Magic::Mem> {
  static constexpr auto kMagic = mcl::Magic::Mem;
  mcl::Ref<_cl_context> context;
  cl_mem_object_type type = CL_MEM_OBJECT_BUFFER;
  cl_mem_flags flags = 0;
  size_t size = 0;
  void *host_ptr = nullptr;
  std::vector<cl_mem_properties> properties;
  std::vector<std::pair<void(CL_CALLBACK *)(cl_mem, void *), void *>> destructors;
  std::vector<mcl::Mapping> maps; // under g_lock

  // Buffers: a view of `buffer`, possibly another object's.
  id<MTLBuffer> buffer;
  size_t offset = 0;      // in `buffer`
  size_t origin = 0;      // in the parent, for sub-buffers
  mcl::Ref<_cl_mem> parent; // sub-buffer, or image made from a buffer
  bool shadow = false;    // CL_MEM_USE_HOST_PTR memory the GPU cannot reach: copied on map
  bool owns = false;
  void *svm = nullptr;

  // Pipes: a header, then the packets (kernellib/pipe.cl).
  cl_uint packet_size = 0, packets = 0;

  // Images.
  id<MTLTexture> texture;
  cl_image_format format{};
  cl_image_desc desc{};
  size_t pixel = 0, row_pitch = 0, slice_pitch = 0;
  id<MTLBuffer> descriptor; // mcl::ImageDescriptor

  std::unique_ptr<mcl::GlObject> gl; // made from an OpenGL object
  std::unique_ptr<mcl::External> external; // made from an external memory handle
  std::unique_ptr<mcl::Direct3DObject> d3d; // made from a Direct3D resource

  std::atomic<int> arg_refs{0}; // the references that kernel arguments hold
  std::atomic<bool> announced{false};
  void announce(); // runs the destructor callbacks, once
  void releasing() { if (int a = arg_refs; a && refs - 1 <= a) announce(), becomeStale(); }
  bool stale = false, gone = false; // under the context's stale_lock
  void becomeStale();

  ~_cl_mem();
  bool isImage() const { return type != CL_MEM_OBJECT_BUFFER && type != CL_MEM_OBJECT_PIPE; }
  uint8_t *contents() const { return (uint8_t *)buffer.contents + offset; }
  uint64_t address() const { return buffer.gpuAddress + offset; }
};

struct _cl_sampler : mcl::Object<mcl::Magic::Sampler> {
  static constexpr auto kMagic = mcl::Magic::Sampler;
  mcl::Ref<_cl_context> context;
  cl_bool normalized = CL_TRUE;
  cl_addressing_mode addressing = CL_ADDRESS_CLAMP;
  cl_filter_mode filter = CL_FILTER_NEAREST;
  cl_filter_mode mip_filter = CL_FILTER_NEAREST; // cl_khr_mipmap_image
  float lod_min = 0, lod_max = MAXFLOAT;
  std::vector<cl_sampler_properties> properties;
  uint32_t bits = 0; // the CLK_* literal
};

namespace mcl {
// A built program, shared by the kernels made from it: rebuilding does not affect them.
struct Executable {
  Program program;
  id<MTLLibrary> library;
  id<MTLBuffer> globals;
  mcl::Ref<_cl_context> context;
  std::mutex lock;
  std::map<std::string, id<MTLComputePipelineState>> pipelines;
  ~Executable();
};
} // namespace mcl

struct _cl_program : mcl::Object<mcl::Magic::Program> {
  static constexpr auto kMagic = mcl::Magic::Program;
  mcl::Ref<_cl_context> context;
  std::string source, il;
  bool from_binary = false;
  std::atomic<cl_build_status> status{CL_BUILD_NONE};
  cl_program_binary_type binary_type = CL_PROGRAM_BINARY_TYPE_NONE;
  std::string options, log, bitcode;
  std::vector<std::string> objects; // the bitcode that clLinkProgram made it from
  std::string host_options; // `options`, with paths as the compiler needs them
  void setOptions(const char *o) {
    options = o ? o : "";
    const char *h = mcl::g_client.build_options ? mcl::g_client.build_options() : nullptr;
    host_options = h ? h : options;
  }
  std::map<uint32_t, uint64_t> spec_constants;
  std::shared_ptr<mcl::Executable> exe;
  std::atomic<int> kernels{0}; // attached; a program with kernels cannot be rebuilt
  std::mutex lock;             // builds
};

namespace mcl {
// A kernel argument does not keep a memory object alive as far as the application can tell:
// its destructor callbacks run as if the kernel were not there. The memory itself stays for a
// while, so that a kernel enqueued too late still finds it.
class ArgMem {
  Ref<_cl_mem> m;
public:
  ArgMem() = default;
  explicit ArgMem(cl_mem o);
  ArgMem(const ArgMem &r) : ArgMem(r.m.get()) {}
  ArgMem &operator=(ArgMem r) noexcept { std::swap(m, r.m); return *this; }
  ~ArgMem();
  const Ref<_cl_mem> &ref() const { return m; }
  cl_mem operator->() const { return m.get(); }
  explicit operator bool() const { return (bool)m; }
};
struct ArgValue {
  bool set = false;
  std::vector<uint8_t> pod;
  ArgMem mem;
  Ref<_cl_sampler> sampler;
  size_t local = 0;
  uint64_t address = 0; // SVM or NULL, or a device queue's buffer
  id<MTLBuffer> device_queue; // queue_t
};
} // namespace mcl

struct _cl_kernel : mcl::Object<mcl::Magic::Kernel> {
  static constexpr auto kMagic = mcl::Magic::Kernel;
  mcl::Ref<_cl_program> program;
  std::shared_ptr<mcl::Executable> exe;
  const mcl::KernelInfo *info = nullptr;
  id<MTLComputePipelineState> pipeline;
  std::vector<mcl::ArgValue> args;
  std::mutex lock;
  ~_cl_kernel() { if (program) program->kernels--; }
};

// An event is also the command it stands for.
struct _cl_event : mcl::Object<mcl::Magic::Event> {
  static constexpr auto kMagic = mcl::Magic::Event;
  mcl::Ref<_cl_context> context;
  mcl::Ref<_cl_command_queue> queue;
  cl_command_type type = 0;
  std::atomic<cl_int> status{CL_QUEUED};
  uint64_t t_queued = 0, t_submit = 0, t_start = 0, t_end = 0;
  struct Callback { cl_int state; void(CL_CALLBACK *fn)(cl_event, cl_int, void *); void *data; };
  std::vector<Callback> callbacks;

  // The command. encode() adds its GPU work to the queue's open command buffer; finish()
  // runs on the host when the GPU has done it. Either may be empty. If nothing is ahead of
  // the command, direct() replaces both: the CPU does the work at once. encode() is given the
  // event it works for, which is another one if the command was recorded (command_buffer.mm).
  std::function<void()> direct;
  std::function<cl_int(mcl::Queue &, _cl_event &)> encode;
  std::function<void()> finish;
  std::vector<mcl::Ref<_cl_event>> deps;      // must be ahead of this one on the GPU
  std::vector<mcl::Ref<_cl_event>> host_deps; // must have completed
  bool hold = false;                          // later commands wait for finish()
  bool publish = false;                       // others wait for it: committed at once
  bool enqueues = false;                      // may enqueue kernels: one at a time in a context
  bool deferred = false;                      // finish() started work that completes the command
  bool encoded = false;
  cl_int failed = CL_SUCCESS;                 // encode() could only do a part
  std::shared_ptr<mcl::Batch> batch;
  std::vector<mcl::Ref<_cl_mem>> mems;
  std::vector<std::shared_ptr<void>> keep;
  const void *host_dst = nullptr, *host_src = nullptr; // application memory written or read
  size_t host_size = 0;
  bool done() const { return status <= CL_COMPLETE; }
};

namespace mcl {

// One Metal command buffer and the commands in it.
struct Batch {
  id<MTLCommandBuffer> cb;
  Residency residency;
  std::vector<Ref<_cl_event>> commands;
  Ref<_cl_event> part; // the command whose rest is in a later batch: commitPart()
  uint64_t value = 0; // of the queue's timeline, when done
  bool committed = false, completed = false;
  bool signals = false; // the timeline, from the GPU
  size_t released = 0; // see _cl_context::released
};
void reclaim(cl_context c); // waits if much released memory is still in use

struct Queue {
  id<MTLCommandQueue> mtl;
  id<MTLSharedEvent> timeline;      // signalled by the GPU, if the context's queues wait for each other
  id<MTLSharedEvent> host_timeline; // the same values, signalled by the host when a batch has completed
  id<MTLFence> fence;
  uint64_t value = 0;
  std::shared_ptr<Batch> open;
  std::deque<std::shared_ptr<Batch>> in_flight;
  std::deque<Ref<_cl_event>> waiting; // not encoded yet
  Ref<_cl_event> barrier;             // out of order: what later commands wait for
  Ref<_cl_event> holding;
  id<MTLComputeCommandEncoder> compute;
  id<MTLBlitCommandEncoder> blit;
  int encoded = 0;

  id<MTLComputeCommandEncoder> computeEncoder();
  id<MTLBlitCommandEncoder> blitEncoder();
  void endEncoding();
};

} // namespace mcl

struct _cl_command_queue : mcl::Object<mcl::Magic::Queue>, mcl::Queue {
  static constexpr auto kMagic = mcl::Magic::Queue;
  mcl::Ref<_cl_context> context;
  cl_device_id device = nullptr;
  cl_command_queue_properties props = 0;
  cl_uint queue_size = 0;
  std::vector<cl_queue_properties> properties;
  id<MTLBuffer> records; // an on-device queue's: mcl::DeviceQueue, then records (enqueue.mm)
  bool onDevice() const { return props & CL_QUEUE_ON_DEVICE; }
  bool inOrder() const { return !(props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE); }
  bool profiling() const { return props & CL_QUEUE_PROFILING_ENABLE; }
  ~_cl_command_queue();
};

namespace mcl {

using Event = Ref<_cl_event>;

// queue.mm
cl_int checkWaitList(cl_context ctx, cl_uint n, const cl_event *list);
Event newCommand(cl_command_queue q, cl_command_type type);
// Queues a command. `out` receives an application reference. Block::Taken waits until the
// command no longer needs the application's memory, Block::Done until it has completed.
enum class Block { No, Taken, Done };
cl_int submit(const Event &cmd, cl_uint n, const cl_event *list, cl_event *out, Block block = Block::No);
// For encode() of a long command: lets the GPU start on what `e` has encoded so far.
void commitPart(Queue &q, _cl_event &e);
// While one exists, submit() on this thread stores the command in `to` and does not queue it.
class Recording {
public:
  explicit Recording(Event *to);
  ~Recording();
};
void flush(cl_command_queue q);
cl_int wait(const Event &e);
void finishQueue(cl_command_queue q);
void complete(cl_event e, cl_int status); // user events
bool idle(cl_command_queue q);

// program.mm
id<MTLComputePipelineState> pipelineFor(cl_kernel k, std::string &err);
cl_int enqueueKernel(cl_command_queue q, cl_kernel k, cl_uint dims, const size_t *offset, const size_t *global, const size_t *local,
                     cl_uint n, const cl_event *list, cl_event *ev, cl_command_type type);
void printResults(const Program &p, const uint32_t *words, uint32_t count);
id<MTLComputePipelineState> kernelPipeline(Executable &x, const KernelInfo &k, std::string &err);

// enqueue.mm: queues on the device, and what kernels enqueue to them.
constexpr cl_uint kMaxDeviceEvents = 4096, kMaxDeviceQueues = 4, kDeviceQueuePreferred = 4 << 20, kDeviceQueueMax = 64 << 20; // bytes
cl_int makeDeviceQueue(cl_command_queue q, cl_uint size);
void dropDeviceQueue(cl_command_queue q);
uint64_t defaultDeviceQueue(cl_context c);
void startChildren(cl_event e, cl_command_queue q, const std::shared_ptr<Executable> &exe); // under g_lock
inline bool hostQueue(cl_command_queue q) { return valid(q) && !q->onDevice(); }

// device.mm
cl_platform_id platform();
extern const char kDeviceExtensions[], kPlatformExtensions[];

// memory.mm
cl_int checkMemFlags(cl_mem_flags &f, const void *host_ptr);
cl_int fillBuffer(cl_command_queue q, id<MTLBuffer> b, size_t at, size_t size, const void *pattern, size_t ps, const Event &e, cl_uint n, const cl_event *l, cl_event *ev);
void copyMemory(void *dst, const void *src, size_t size);
void hostCopy(uint8_t *dst, size_t dr, size_t ds, const uint8_t *src, size_t sr, size_t ss, const size_t region[3]);

// svm.mm
bool offersSvm(cl_device_id d);

// image.mm
MTLPixelFormat pixelFormat(const cl_image_format &f, size_t *pixel);
cl_int unmapImage(cl_command_queue q, cl_mem m, const Mapping &map, cl_uint n, const cl_event *list, cl_event *ev);

// An image over `t`, which has the image's shape.
cl_mem imageFromTexture(cl_context c, cl_mem_flags flags, id<MTLTexture> t, const cl_image_desc &d, cl_int *err);

// gl_sharing.mm
bool offersGlSharing();
// Sets the context's OpenGL objects from CL_GL_CONTEXT_KHR's value.
cl_int shareGl(cl_context c, cl_context_properties context);
void unshareGl(cl_context c);

// external.mm
struct Import { // from the properties of clCreateBufferWithProperties and clCreateImageWithProperties
  bool any = false;
  mutable int fd = -1;
  Direct3DObject d3d; // if it has a version
  std::vector<cl_mem_properties> list;
  Import() = default;
  Import(const Import &) = delete;
  ~Import(); // a program keeps its descriptor when the call fails, but not one made for its handle
};
cl_int importOf(cl_context c, const cl_mem_properties *props, Import &im);
id<MTLBuffer> mapImport(cl_context c, const Import &im, size_t size, cl_int *err); // takes the handle
bool offersExternal(), offersExternalMemory(); // file descriptors, or a Windows program's handles
const std::vector<cl_external_memory_handle_type_khr> &memoryHandleTypes();
const std::vector<cl_external_semaphore_handle_type_khr> &semaphoreHandleTypes(bool exports);

// direct3d.mm
cl_int checkHeld(cl_mem m); // an error if the memory is a Direct3D resource's that is not acquired
bool importDirect3D(cl_mem_properties name, cl_mem_properties value, Direct3DObject &o); // false if it is not for one
cl_int shareDirect3D(cl_context c, cl_context_properties name, cl_context_properties device);
cl_int direct3DInfo(cl_mem m, cl_uint name, Info &i);

// image.mm: between an image and the shared memory it was made from
void exchangeImage(Queue &q, cl_mem m, bool acquire);

const void *extensionAddress(const char *name);

} // namespace mcl
