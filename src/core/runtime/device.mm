// The platform and its devices.
#include "objects.h"
#include "spirv.h"
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#import <IOKit/IOKitLib.h>
#endif
#include <array>

namespace mcl {


// Kept in step with the compiler's own list (compiler/frontend.cc).
const char kDeviceExtensions[] =
    "cl_khr_byte_addressable_store cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics "
    "cl_khr_local_int32_base_atomics cl_khr_local_int32_extended_atomics cl_khr_int64_base_atomics cl_khr_int64_extended_atomics cl_khr_fp16 cl_khr_fp64 cl_khr_3d_image_writes "
    "cl_khr_depth_images cl_khr_image2d_from_buffer cl_khr_mipmap_image cl_khr_mipmap_image_writes cl_khr_create_command_queue cl_khr_il_program "
    "cl_khr_device_uuid cl_khr_extended_bit_ops cl_khr_extended_versioning cl_khr_integer_dot_product "
    "cl_khr_spirv_queries cl_khr_spirv_no_integer_wrap_decoration cl_khr_subgroup_ballot "
    "cl_khr_subgroup_clustered_reduce cl_khr_subgroup_extended_types cl_khr_subgroup_non_uniform_arithmetic "
    "cl_khr_subgroup_non_uniform_vote cl_khr_subgroup_rotate cl_khr_subgroup_shuffle cl_khr_subgroup_shuffle_relative "
    "cl_khr_suggested_local_work_size cl_khr_command_buffer cl_khr_cooperative_matrix cl_khr_semaphore cl_khr_icd cl_ext_float_atomics "
    "cl_intel_bfloat16_conversions";
const char kPlatformExtensions[] = "cl_khr_icd cl_khr_extended_versioning cl_khr_create_command_queue "
                                   "cl_khr_il_program cl_khr_suggested_local_work_size cl_khr_semaphore";

cl_int spirvInfo(cl_device_info q, Info &i);

static std::string externalExtensions() {
  std::string kind = g_native ? "opaque_fd" : "win32", s;
  if (offersExternalMemory()) s += " cl_khr_external_memory cl_khr_external_memory_" + kind;
  if (offersExternal()) s += " cl_khr_external_semaphore cl_khr_external_semaphore_" + kind;
  if (g_client.direct3d) s += " cl_khr_d3d10_sharing cl_khr_d3d11_sharing";
  return s;
}

// METALCL_HIDE_EXTENSIONS: extensions, with commas between them, that a program should not see because it uses them
// wrongly. They work all the same.
static std::string shown(const std::string &all) {
  const char *setting = getenv("METALCL_HIDE_EXTENSIONS");
  if (!setting) return all;
  std::string hidden = "," + std::string(setting) + ",", s;
  for (size_t i = 0, j; i < all.size(); i = j + 1) {
    j = std::min(all.find(' ', i), all.size());
    std::string name = all.substr(i, j - i);
    if (hidden.find("," + name + ",") == std::string::npos) s += (s.empty() ? "" : " ") + name;
  }
  return s;
}

// OpenGL sharing is there when the program uses WineMetalGL.
static const char *deviceExtensions() {
  static const std::string have = std::string(kDeviceExtensions) + externalExtensions(), usual = shown(have),
                           all = shown(have + " cl_khr_gl_sharing");
  return (offersGlSharing() ? all : usual).c_str();
}
static const char *platformExtensions() {
  static const std::string all = shown(std::string(kPlatformExtensions) + externalExtensions());
  return all.c_str();
}

static std::vector<cl_name_version> extensionList(const char *s) {
  std::vector<cl_name_version> v;
  std::string all(s);
  for (size_t i = 0; i < all.size();) {
    size_t j = std::min(all.find(' ', i), all.size());
    cl_name_version n{};
    strlcpy(n.name, all.substr(i, j - i).c_str(), sizeof n.name);
    n.version = !strcmp(n.name, "cl_khr_integer_dot_product") ? CL_MAKE_VERSION(2, 0, 0) : CL_MAKE_VERSION(1, 0, 0);
    v.push_back(n);
    i = j + 1;
  }
  return v;
}

// --- Discovery -------------------------------------------------------------------------

static id<MTLSamplerState> makeSampler(id<MTLDevice> d, unsigned mode, bool opaque) {
  auto s = [MTLSamplerDescriptor new];
  s.minFilter = s.magFilter = MTLSamplerMinMagFilterLinear;
  static const MTLSamplerAddressMode modes[] = {MTLSamplerAddressModeClampToEdge, MTLSamplerAddressModeClampToEdge,
                                                MTLSamplerAddressModeClampToBorderColor, MTLSamplerAddressModeRepeat,
                                                MTLSamplerAddressModeMirrorRepeat};
  s.sAddressMode = s.tAddressMode = s.rAddressMode = modes[mode];
  s.borderColor = opaque ? MTLSamplerBorderColorOpaqueBlack : MTLSamplerBorderColorTransparentBlack;
  s.mipFilter = MTLSamplerMipFilterNearest; // kernels give a whole level (cl_khr_mipmap_image)
  s.supportArgumentBuffers = YES;
  return [d newSamplerStateWithDescriptor:s];
}

cl_platform_id platform() {
  static cl_platform_id p = [] {
    auto *p = new _cl_platform_id;
    @autoreleasepool {
      id<MTLDevice> first = MTLCreateSystemDefaultDevice();
#if TARGET_OS_OSX
      NSMutableArray<id<MTLDevice>> *all = [MTLCopyAllDevices() mutableCopy];
#else
      NSMutableArray<id<MTLDevice>> *all = [NSMutableArray array]; // iOS has the one
#endif
      if (first && ![all containsObject:first]) [all insertObject:first atIndex:0];
      for (id<MTLDevice> m in all) {
        // Buffers by address, and bindless textures, need Metal 3 and a unified GPU.
        if (![m supportsFamily:MTLGPUFamilyApple7] || ![m supportsFamily:MTLGPUFamilyMetal3]) continue;
        auto *d = new _cl_device_id;
        d->platform = p;
        d->mtl = m;
        d->name = m.name.UTF8String;
        d->default_device = m.registryID == first.registryID;
        d->max_alloc = m.maxBufferLength;
        d->global_mem = m.recommendedMaxWorkingSetSize;
        if (g_client.alloc) { // all of it must fit in the program's address space
          d->max_alloc = std::min<cl_ulong>(d->max_alloc, 512 << 20);
          d->global_mem = std::min<cl_ulong>(d->global_mem, 2048ull << 20);
        }
        d->local_mem = m.maxThreadgroupMemoryLength;
        d->max_wg = std::min<size_t>(m.maxThreadsPerThreadgroup.width, 1024);
        // Measured on this family: every float operation keeps denormals. Earlier ones are not
        // known to, and CL_FP_DENORM is a promise.
        d->denormals = [m supportsFamily:(MTLGPUFamily)1011];
        d->linear_align = 16;
        for (MTLPixelFormat f : {MTLPixelFormatR8Unorm, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA32Float, MTLPixelFormatRG16Float})
          d->linear_align = std::max<size_t>(d->linear_align, [m minimumLinearTextureAlignmentForPixelFormat:f]);
        d->max_texels = 1ull << 28;
        int n = 0;
#if TARGET_OS_OSX
        // The GPU core count is in the I/O registry; performance cores would be a poor guess.
        io_registry_entry_t e = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(m.registryID));
        if (e) {
          if (CFTypeRef v = IORegistryEntrySearchCFProperty(e, kIOServicePlane, CFSTR("gpu-core-count"), nullptr,
                                                            kIORegistryIterateRecursively | kIORegistryIterateParents)) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &n);
            CFRelease(v);
          }
          IOObjectRelease(e);
        }
#endif // iOS keeps the I/O registry to itself: the guess below stands
        d->units = n > 0 ? n : 8;
        d->samplers = [m newBufferWithLength:kLocksAt + kLocks * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        for (int i = 0; i < 10; i++) {
          id<MTLSamplerState> s = makeSampler(m, i % 5, i >= 5);
          d->sampler_states.push_back(s);
          MTLResourceID r = s.gpuResourceID;
          memcpy((uint8_t *)d->samplers.contents + i * 8, &r, 8);
        }
        p->devices.insert(d->default_device ? p->devices.begin() : p->devices.end(), d);
      }
    }
    return p;
  }();
  return p;
}

// The same as MoltenVK's, which is how a program finds the Vulkan device that can share memory
// with this one: MVKPhysicalDevice::populateDeviceIDProperties().
static std::array<cl_uchar, CL_UUID_SIZE_KHR> deviceUuid(id<MTLDevice> d) {
  auto v = NSProcessInfo.processInfo.operatingSystemVersion;
  float version = (float)v.majorVersion + (float)v.minorVersion / 100.0f + (float)v.patchVersion / 10000.0f, major, minor = std::modf(version, &major);
  uint32_t apple = 10;
  while (apple && ![d supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + apple - 1)]) apple--;
  uint32_t mac = [d supportsFamily:MTLGPUFamilyMac2] ? 2 : 0;
  uint32_t ids[2] = {NSSwapHostIntToBig(0x106b), NSSwapHostIntToBig(((uint32_t)major << 24) + ((uint32_t)(uint8_t)(minor * 100) << 16) + (mac << 8) + apple)};
  uint64_t place = 0;
#if TARGET_OS_OSX
  for (uint64_t x : {(uint64_t)d.location, (uint64_t)d.locationNumber, (uint64_t)d.peerGroupID, (uint64_t)d.peerIndex}) place = (place * 33) ^ x;
#endif // an iOS device has one GPU, and no place to tell it by
  place = NSSwapHostLongLongToBig(place);
  std::array<cl_uchar, CL_UUID_SIZE_KHR> u;
  memcpy(u.data(), ids, 8), memcpy(u.data() + 8, &place, 8);
  return u;
}

} // namespace mcl

using namespace mcl;

API cl_int CL_API_CALL clGetPlatformIDs(cl_uint n, cl_platform_id *out, cl_uint *count) {
  if ((!n && out) || (!out && !count)) return CL_INVALID_VALUE;
  if (out) *out = platform();
  if (count) *count = 1;
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clIcdGetPlatformIDsKHR(cl_uint n, cl_platform_id *out, cl_uint *count) { return clGetPlatformIDs(n, out, count); }

API cl_int CL_API_CALL clGetPlatformInfo(cl_platform_id p, cl_platform_info q, size_t size, void *value, size_t *ret) {
  if (p && !valid(p)) return CL_INVALID_PLATFORM;
  Info i{size, value, ret};
  switch (q) {
  case CL_PLATFORM_PROFILE: return i.put("FULL_PROFILE");
  case CL_PLATFORM_VERSION: return i.put("OpenCL 3.1 MetalCL " METALCL_VERSION);
  case CL_PLATFORM_NUMERIC_VERSION: return i.put<cl_version>(CL_MAKE_VERSION(3, 1, 0));
  case CL_PLATFORM_NAME: return i.put("MetalCL");
  case CL_PLATFORM_VENDOR: return i.put("MetalSharp");
  case CL_PLATFORM_EXTENSIONS: return i.put(platformExtensions());
  case CL_PLATFORM_EXTENSIONS_WITH_VERSION: return i.list(extensionList(platformExtensions()));
  case CL_PLATFORM_ICD_SUFFIX_KHR: return i.put("MCL");
  case CL_PLATFORM_SEMAPHORE_TYPES_KHR: return i.put<cl_semaphore_type_khr>(CL_SEMAPHORE_TYPE_BINARY_KHR);
  case CL_PLATFORM_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR: return i.list(memoryHandleTypes());
  case CL_PLATFORM_SEMAPHORE_IMPORT_HANDLE_TYPES_KHR: return i.list(semaphoreHandleTypes(false));
  case CL_PLATFORM_SEMAPHORE_EXPORT_HANDLE_TYPES_KHR: return i.list(semaphoreHandleTypes(true));
  case CL_PLATFORM_HOST_TIMER_RESOLUTION: return i.put<cl_ulong>(42);
  }
  return CL_INVALID_VALUE;
}

API cl_int CL_API_CALL clGetDeviceIDs(cl_platform_id p, cl_device_type type, cl_uint n, cl_device_id *out, cl_uint *count) {
  if (p && !valid(p)) return CL_INVALID_PLATFORM;
  const cl_device_type known = CL_DEVICE_TYPE_DEFAULT | CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR | CL_DEVICE_TYPE_CUSTOM;
  if (type != CL_DEVICE_TYPE_ALL && (!type || type & ~known)) return CL_INVALID_DEVICE_TYPE;
  if ((!n && out) || (!out && !count)) return CL_INVALID_VALUE;
  std::vector<cl_device_id> v;
  for (cl_device_id d : platform()->devices)
    if (type == CL_DEVICE_TYPE_ALL || type & CL_DEVICE_TYPE_GPU || (type & CL_DEVICE_TYPE_DEFAULT && d->default_device)) v.push_back(d);
  if (count) *count = v.size();
  if (v.empty()) return CL_DEVICE_NOT_FOUND;
  if (out) std::copy_n(v.begin(), std::min<size_t>(n, v.size()), out);
  return CL_SUCCESS;
}

API cl_int CL_API_CALL clGetDeviceInfo(cl_device_id d, cl_device_info q, size_t size, void *value, size_t *ret) {
  if (!valid(d)) return CL_INVALID_DEVICE;
  Info i{size, value, ret};
  auto u = [&](cl_uint v) { return i.put(v); };
  auto b = [&](bool v) { return i.put<cl_bool>(v); };
  auto z = [&](size_t v) { return i.put(v); };
  auto l = [&](cl_ulong v) { return i.put(v); };
  auto versions = [&](std::initializer_list<cl_name_version> v) { return i.list(std::vector<cl_name_version>(v)); };
  switch (q) {
  case CL_DEVICE_TYPE: return l(CL_DEVICE_TYPE_GPU);
  case CL_DEVICE_VENDOR_ID: return u(0x106b);
  case CL_DEVICE_MAX_COMPUTE_UNITS: return u(d->units);
  case CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: return u(3);
  case CL_DEVICE_MAX_WORK_ITEM_SIZES: return i.put(std::array<size_t, 3>{d->max_wg, d->max_wg, d->max_wg});
  case CL_DEVICE_MAX_WORK_GROUP_SIZE: return z(d->max_wg);
  case CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR: case CL_DEVICE_PREFERRED_VECTOR_WIDTH_SHORT: case CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT:
  case CL_DEVICE_PREFERRED_VECTOR_WIDTH_LONG: case CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT: case CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF:
  case CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR: case CL_DEVICE_NATIVE_VECTOR_WIDTH_SHORT: case CL_DEVICE_NATIVE_VECTOR_WIDTH_INT:
  case CL_DEVICE_NATIVE_VECTOR_WIDTH_LONG: case CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT: case CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF: return u(1);
  case CL_DEVICE_PREFERRED_VECTOR_WIDTH_DOUBLE: case CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE: return u(1);
  case CL_DEVICE_MAX_CLOCK_FREQUENCY: return u(d->clock);
  case CL_DEVICE_ADDRESS_BITS: return u(64);
  case CL_DEVICE_MAX_MEM_ALLOC_SIZE: return l(d->max_alloc);
  case CL_DEVICE_IMAGE_SUPPORT: return b(true);
  case CL_DEVICE_MAX_READ_IMAGE_ARGS: return u(128);
  case CL_DEVICE_MAX_WRITE_IMAGE_ARGS: return u(64);
  case CL_DEVICE_MAX_READ_WRITE_IMAGE_ARGS: return u(64);
  case CL_DEVICE_IMAGE2D_MAX_WIDTH: case CL_DEVICE_IMAGE2D_MAX_HEIGHT: return z(d->max_2d);
  case CL_DEVICE_IMAGE3D_MAX_WIDTH: case CL_DEVICE_IMAGE3D_MAX_HEIGHT: case CL_DEVICE_IMAGE3D_MAX_DEPTH: return z(d->max_3d);
  case CL_DEVICE_IMAGE_MAX_BUFFER_SIZE: return z(d->max_texels);
  case CL_DEVICE_IMAGE_MAX_ARRAY_SIZE: return z(d->max_layers);
  case CL_DEVICE_MAX_SAMPLERS: return u(16);
  case CL_DEVICE_IMAGE_PITCH_ALIGNMENT: case CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT: return u(d->linear_align);
  case CL_DEVICE_MAX_PARAMETER_SIZE: return z(3968); // the root buffer fits setBytes
  case CL_DEVICE_MEM_BASE_ADDR_ALIGN: return u(std::max<size_t>(1024, d->linear_align * 8));
  case CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE: return u(128);
  case CL_DEVICE_SINGLE_FP_CONFIG: return l(CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN | CL_FP_FMA | (d->denormals ? CL_FP_DENORM : 0));
  case CL_DEVICE_HALF_FP_CONFIG: return l(CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN | CL_FP_DENORM | CL_FP_FMA);
  // In software (compiler/fp64.cc), correctly rounded, with subnormals. The rounding modes are
  // OpenCL 1.2's minimum, which its conversions provide; OpenCL C cannot select one otherwise.
  case CL_DEVICE_DOUBLE_FP_CONFIG:
    return l(CL_FP_FMA | CL_FP_ROUND_TO_NEAREST | CL_FP_ROUND_TO_ZERO | CL_FP_ROUND_TO_INF | CL_FP_INF_NAN | CL_FP_DENORM);
  case CL_DEVICE_GLOBAL_MEM_CACHE_TYPE: return u(CL_READ_WRITE_CACHE);
  case CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE: return u(128);
  case CL_DEVICE_GLOBAL_MEM_CACHE_SIZE: return l(8 << 20);
  case CL_DEVICE_GLOBAL_MEM_SIZE: return l(d->global_mem);
  case CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE: return l(d->max_alloc);
  case CL_DEVICE_MAX_CONSTANT_ARGS: return u(31);
  // Program-scope variables are in one buffer for each built program (runtime/program.mm).
  case CL_DEVICE_MAX_GLOBAL_VARIABLE_SIZE: return z(64u << 20);
  case CL_DEVICE_GLOBAL_VARIABLE_PREFERRED_TOTAL_SIZE: return z(64u << 20);
  case CL_DEVICE_LOCAL_MEM_TYPE: return u(CL_LOCAL);
  case CL_DEVICE_LOCAL_MEM_SIZE: return l(d->local_mem);
  case CL_DEVICE_ERROR_CORRECTION_SUPPORT: return b(false);
  case CL_DEVICE_HOST_UNIFIED_MEMORY: return b(true);
  case CL_DEVICE_PROFILING_TIMER_RESOLUTION: return z(42);
  case CL_DEVICE_ENDIAN_LITTLE: case CL_DEVICE_AVAILABLE: case CL_DEVICE_COMPILER_AVAILABLE: case CL_DEVICE_LINKER_AVAILABLE: return b(true);
  case CL_DEVICE_EXECUTION_CAPABILITIES: return l(CL_EXEC_KERNEL);
  case CL_DEVICE_QUEUE_ON_HOST_PROPERTIES: return l(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE);
  case CL_DEVICE_COOPERATIVE_MATRIX_POINTER_ALIGNMENT_KHR: return u(1); // the component's own, then
  case CL_DEVICE_COOPERATIVE_MATRIX_STRIDE_MULTIPLE_KHR: return u(1);
  case CL_DEVICE_SEMAPHORE_TYPES_KHR: return clGetPlatformInfo(d->platform, CL_PLATFORM_SEMAPHORE_TYPES_KHR, size, value, ret);
  // A file descriptor always holds rows of texels, also for Vulkan's optimal tiling.
  case CL_DEVICE_EXTERNAL_MEMORY_IMPORT_ASSUME_LINEAR_IMAGES_HANDLE_TYPES_KHR:
  case CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR: return clGetPlatformInfo(d->platform, CL_PLATFORM_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR, size, value, ret);
  case CL_DEVICE_SEMAPHORE_IMPORT_HANDLE_TYPES_KHR: return i.list(semaphoreHandleTypes(false));
  case CL_DEVICE_SEMAPHORE_EXPORT_HANDLE_TYPES_KHR: return i.list(semaphoreHandleTypes(true));
  case CL_DEVICE_COMMAND_BUFFER_CAPABILITIES_KHR: return l(CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR | CL_COMMAND_BUFFER_CAPABILITY_DEVICE_SIDE_ENQUEUE_KHR);
  case CL_DEVICE_COMMAND_BUFFER_SUPPORTED_QUEUE_PROPERTIES_KHR: return l(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE);
  case CL_DEVICE_COMMAND_BUFFER_REQUIRED_QUEUE_PROPERTIES_KHR: return l(0);
  case CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES: return l(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE);
  case CL_DEVICE_QUEUE_ON_DEVICE_PREFERRED_SIZE: return u(kDeviceQueuePreferred);
  case CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE: return u(kDeviceQueueMax);
  case CL_DEVICE_MAX_ON_DEVICE_QUEUES: return u(kMaxDeviceQueues);
  case CL_DEVICE_MAX_ON_DEVICE_EVENTS: return u(kMaxDeviceEvents);
  case CL_DEVICE_BUILT_IN_KERNELS: return i.put("");
  case CL_DEVICE_BUILT_IN_KERNELS_WITH_VERSION: return versions({});
  case CL_DEVICE_PLATFORM: return i.put(d->platform);
  case CL_DEVICE_NAME: return i.put(d->name);
  case CL_DEVICE_VENDOR: return i.put("Apple");
  case CL_DRIVER_VERSION: return i.put(METALCL_VERSION);
  case CL_DEVICE_PROFILE: return i.put("FULL_PROFILE");
  case CL_DEVICE_VERSION: return i.put("OpenCL 3.1 MetalCL " METALCL_VERSION);
  case CL_DEVICE_NUMERIC_VERSION: return i.put<cl_version>(CL_MAKE_VERSION(3, 1, 0));
  case CL_DEVICE_OPENCL_C_VERSION: return i.put("OpenCL C 1.2 MetalCL " METALCL_VERSION);
  case CL_DEVICE_OPENCL_C_ALL_VERSIONS:
    return versions({{CL_MAKE_VERSION(1, 0, 0), "OpenCL C"}, {CL_MAKE_VERSION(1, 1, 0), "OpenCL C"}, {CL_MAKE_VERSION(1, 2, 0), "OpenCL C"},
                     {CL_MAKE_VERSION(2, 0, 0), "OpenCL C"}, {CL_MAKE_VERSION(3, 0, 0), "OpenCL C"}, {CL_MAKE_VERSION(3, 1, 0), "OpenCL C"}});
  case CL_DEVICE_OPENCL_C_FEATURES: {
    std::vector<cl_name_version> v;
    for (const char *n : {"__opencl_c_3d_image_writes", "__opencl_c_atomic_order_acq_rel", "__opencl_c_atomic_order_seq_cst",
                          "__opencl_c_atomic_scope_device", "__opencl_c_images", "__opencl_c_int64", "__opencl_c_read_write_images",
                          "__opencl_c_subgroups", "__opencl_c_integer_dot_product_input_4x8bit", "__opencl_c_integer_dot_product_input_4x8bit_packed",
                          "__opencl_c_work_group_collective_functions", "__opencl_c_program_scope_global_variables",
                          "__opencl_c_generic_address_space", "__opencl_c_pipes", "__opencl_c_device_enqueue", "__opencl_c_fp64"})
      for (cl_version ver : {CL_MAKE_VERSION(3, 0, 0), CL_MAKE_VERSION(3, 1, 0)}) {
        cl_name_version nv{ver, {}};
        strlcpy(nv.name, n, sizeof nv.name);
        v.push_back(nv);
      }
    return i.list(v);
  }
    // The format is fixed. Year 0 stands for "none", as in Mesa: no official submission exists.
  case CL_DEVICE_LATEST_CONFORMANCE_VERSION_PASSED: return i.put("v0000-01-01-00");
  case CL_DEVICE_OPENCL_C_NUMERIC_VERSION_KHR: return i.put<cl_version>(CL_MAKE_VERSION(1, 2, 0));
  case CL_DEVICE_EXTENSIONS: return i.put(deviceExtensions());
  case CL_DEVICE_EXTENSIONS_WITH_VERSION: return i.list(extensionList(deviceExtensions()));
  case CL_DEVICE_IL_VERSION: return i.put("SPIR-V_1.0 SPIR-V_1.1 SPIR-V_1.2 SPIR-V_1.3 SPIR-V_1.4 SPIR-V_1.5 SPIR-V_1.6");
  case CL_DEVICE_ILS_WITH_VERSION:
    return versions({{CL_MAKE_VERSION(1, 0, 0), "SPIR-V"}, {CL_MAKE_VERSION(1, 1, 0), "SPIR-V"}, {CL_MAKE_VERSION(1, 2, 0), "SPIR-V"},
                     {CL_MAKE_VERSION(1, 3, 0), "SPIR-V"}, {CL_MAKE_VERSION(1, 4, 0), "SPIR-V"}, {CL_MAKE_VERSION(1, 5, 0), "SPIR-V"},
                     {CL_MAKE_VERSION(1, 6, 0), "SPIR-V"}});
  case CL_DEVICE_PRINTF_BUFFER_SIZE: return z(1 << 20);
  case CL_DEVICE_PREFERRED_INTEROP_USER_SYNC: return b(true);
  case CL_DEVICE_PARENT_DEVICE: return i.put<cl_device_id>(nullptr);
  case CL_DEVICE_PARTITION_MAX_SUB_DEVICES: return u(0);
  case CL_DEVICE_PARTITION_PROPERTIES: return i.put<cl_device_partition_property>(0);
  case CL_DEVICE_PARTITION_AFFINITY_DOMAIN: return l(0);
  case CL_DEVICE_PARTITION_TYPE: return i.bytes(nullptr, 0);
  case CL_DEVICE_REFERENCE_COUNT: return u(1);
  case CL_DEVICE_SVM_CAPABILITIES: return l(offersSvm(d) ? CL_DEVICE_SVM_COARSE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_BUFFER : 0);
  case CL_DEVICE_PREFERRED_PLATFORM_ATOMIC_ALIGNMENT: case CL_DEVICE_PREFERRED_GLOBAL_ATOMIC_ALIGNMENT:
  case CL_DEVICE_PREFERRED_LOCAL_ATOMIC_ALIGNMENT: return u(0);
  case CL_DEVICE_MAX_NUM_SUB_GROUPS: return u(d->max_wg / 32);
  case CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS: return b(false);
  case CL_DEVICE_ATOMIC_MEMORY_CAPABILITIES:
    return l(CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL | CL_DEVICE_ATOMIC_ORDER_SEQ_CST |
             CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP | CL_DEVICE_ATOMIC_SCOPE_DEVICE);
  case CL_DEVICE_ATOMIC_FENCE_CAPABILITIES:
    return l(CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL | CL_DEVICE_ATOMIC_ORDER_SEQ_CST |
             CL_DEVICE_ATOMIC_SCOPE_WORK_ITEM | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP | CL_DEVICE_ATOMIC_SCOPE_DEVICE);
  case CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT: return b(true);
  case CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT: return b(true);
  case CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT: return b(true); // compiler/generic.cc
  case CL_DEVICE_PIPE_SUPPORT: return b(true); // kernellib/pipe.cl
  case CL_DEVICE_MAX_PIPE_ARGS: return u(16);
  case CL_DEVICE_PIPE_MAX_ACTIVE_RESERVATIONS: return u(1u << 16); // a reservation is a number, kept nowhere
  case CL_DEVICE_PIPE_MAX_PACKET_SIZE: return u(kPipeMaxPacket);
  case CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: return z(32);
  case CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES: return l(CL_DEVICE_QUEUE_SUPPORTED | CL_DEVICE_QUEUE_REPLACEABLE_DEFAULT);
  // cl_ext_float_atomics
  case CL_DEVICE_SINGLE_FP_ATOMIC_CAPABILITIES_EXT:
    return l(CL_DEVICE_GLOBAL_FP_ATOMIC_LOAD_STORE_EXT | CL_DEVICE_GLOBAL_FP_ATOMIC_ADD_EXT | CL_DEVICE_GLOBAL_FP_ATOMIC_MIN_MAX_EXT |
             CL_DEVICE_LOCAL_FP_ATOMIC_LOAD_STORE_EXT | CL_DEVICE_LOCAL_FP_ATOMIC_ADD_EXT | CL_DEVICE_LOCAL_FP_ATOMIC_MIN_MAX_EXT);
  case CL_DEVICE_DOUBLE_FP_ATOMIC_CAPABILITIES_EXT: case CL_DEVICE_HALF_FP_ATOMIC_CAPABILITIES_EXT: return l(0);
  // cl_khr_integer_dot_product
  case CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR:
    return l(CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR | CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_KHR);
  case CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_8BIT_KHR:
  case CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR:
    return i.put(cl_device_integer_dot_product_acceleration_properties_khr{});
  // cl_khr_device_uuid
  case CL_DEVICE_UUID_KHR: return i.put(deviceUuid(d->mtl));
  case CL_DRIVER_UUID_KHR: {
    uint8_t v[CL_UUID_SIZE_KHR] = "MetalCL";
    memcpy(v + 8, "leMt", 4);
    return i.bytes(v, sizeof v);
  }
  // Windows' LUIDs are not known here.
  case CL_DEVICE_LUID_VALID_KHR: return b(g_native);
  case CL_DEVICE_LUID_KHR: {
    uint64_t id = g_native ? NSSwapHostLongLongToBig(d->mtl.registryID) : 0;
    return i.bytes(&id, CL_LUID_SIZE_KHR);
  }
  case CL_DEVICE_NODE_MASK_KHR: return u(g_native);
  }
  return spirvInfo(q, i);
}

namespace mcl {
// cl_khr_spirv_queries: what SPIRV-LLVM-Translator accepts and the back end supports.
// Cooperative matrices: what the compiler (matrix.cc) can multiply.
static std::vector<cl_device_cooperative_matrix_variant_khr> matrixVariants() {
  struct Types { cl_uint a, b, c, r; bool saturating; };
#define T(x) CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_##x##_KHR
  static const Types types[] = {
      {T(FP32), T(FP32), T(FP32), T(FP32), false},      {T(FP16), T(FP16), T(FP16), T(FP16), false},      {T(FP16), T(FP16), T(FP32), T(FP32), false},
      {T(SINT8), T(SINT8), T(SINT32), T(SINT32), false}, {T(UINT8), T(UINT8), T(UINT32), T(UINT32), false}, {T(UINT8), T(SINT8), T(SINT32), T(SINT32), false},
      {T(SINT8), T(UINT8), T(SINT32), T(SINT32), false}, {T(SINT8), T(SINT8), T(SINT32), T(SINT32), true},  {T(UINT8), T(UINT8), T(UINT32), T(UINT32), true},
      {T(UINT8), T(SINT8), T(SINT32), T(SINT32), true},  {T(SINT8), T(UINT8), T(SINT32), T(SINT32), true}};
#undef T
  std::vector<cl_device_cooperative_matrix_variant_khr> v;
  for (cl_uint n : {8, 16, 32})
    for (auto &t : types) v.push_back({n, n, n, t.a, t.b, t.c, t.r, t.saturating});
  return v;
}
API cl_int CL_API_CALL clGetDeviceCooperativeMatrixInfoKHR(cl_device_id d, cl_device_cooperative_matrix_info_khr q, size_t in, const void *iv, size_t size, void *value, size_t *ret) {
  if (!valid(d)) return CL_INVALID_DEVICE;
  Info i{size, value, ret};
  switch (q) {
  case CL_DEVICE_COOPERATIVE_MATRIX_DEFAULT_SUB_GROUP_VARIANTS_KHR: return i.list(matrixVariants());
  case CL_DEVICE_COOPERATIVE_MATRIX_SUB_GROUP_VARIANTS_KHR:
    if (!iv || in != sizeof(cl_uint)) return CL_INVALID_VALUE;
    return i.list(*(const cl_uint *)iv == 32 ? matrixVariants() : std::vector<cl_device_cooperative_matrix_variant_khr>());
  }
  return CL_INVALID_VALUE;
}

cl_int spirvInfo(cl_device_info q, Info &i) {
  static const char *sets[] = {"OpenCL.std"};
  static const char *exts[] = {"SPV_KHR_bit_instructions", "SPV_KHR_cooperative_matrix", "SPV_KHR_expect_assume", "SPV_KHR_integer_dot_product", "SPV_KHR_linkonce_odr",
                               "SPV_KHR_no_integer_wrap_decoration", "SPV_KHR_subgroup_rotate",
                               "SPV_KHR_bfloat16", "SPV_EXT_float8", "SPV_INTEL_bfloat16_conversion",
                               "SPV_EXT_shader_atomic_float_add", "SPV_EXT_shader_atomic_float_min_max"};
  static const cl_uint caps[] = {
      SpvCapabilityAddresses, SpvCapabilityLinkage, SpvCapabilityKernel, SpvCapabilityVector16,
      SpvCapabilityFloat16Buffer, SpvCapabilityFloat16, SpvCapabilityInt64, SpvCapabilityImageBasic,
      SpvCapabilityImageReadWrite, SpvCapabilityGroups, SpvCapabilitySubgroupDispatch, SpvCapabilityUniformDecoration, SpvCapabilityInt16, SpvCapabilityInt8,
      SpvCapabilitySampled1D, SpvCapabilityImage1D, SpvCapabilitySampledBuffer, SpvCapabilityImageBuffer,
      SpvCapabilityLiteralSampler, SpvCapabilityGroupNonUniform, SpvCapabilityGroupNonUniformVote, SpvCapabilityGroupNonUniformArithmetic,
      SpvCapabilityGroupNonUniformBallot, SpvCapabilityGroupNonUniformShuffle, SpvCapabilityGroupNonUniformShuffleRelative, SpvCapabilityGroupNonUniformClustered,
      SpvCapabilityGroupNonUniformRotateKHR, SpvCapabilityBitInstructions, SpvCapabilityExpectAssumeKHR, SpvCapabilityDotProduct,
      SpvCapabilityDotProductInput4x8Bit, SpvCapabilityDotProductInput4x8BitPacked, SpvCapabilityAtomicFloat32AddEXT, SpvCapabilityAtomicFloat32MinMaxEXT,
      SpvCapabilityGenericPointer, SpvCapabilityImageMipmap, SpvCapabilityPipes, SpvCapabilityDeviceEnqueue, SpvCapabilityFloat64, SpvCapabilityInt64Atomics, SpvCapabilityCooperativeMatrixKHR,
      SpvCapabilityBFloat16TypeKHR, SpvCapabilityBFloat16DotProductKHR, SpvCapabilityFloat8EXT, SpvCapabilityBFloat16ConversionINTEL};
  auto strings = [&](const char *const *list, size_t n) {
    std::vector<const char *> v;
    for (size_t k = 0; k < n; k++) v.push_back(visibleString(list[k]));
    return i.list(v);
  };
  switch (q) {
  case CL_DEVICE_SPIRV_EXTENDED_INSTRUCTION_SETS_KHR: return strings(sets, std::size(sets));
  case CL_DEVICE_SPIRV_EXTENSIONS_KHR: return strings(exts, std::size(exts));
  case CL_DEVICE_SPIRV_CAPABILITIES_KHR: return i.bytes(caps, sizeof caps);
  }
  return CL_INVALID_VALUE;
}
} // namespace mcl

// Devices cannot be partitioned.
API cl_int CL_API_CALL clCreateSubDevices(cl_device_id d, const cl_device_partition_property *p, cl_uint, cl_device_id *, cl_uint *) {
  return !valid(d) ? CL_INVALID_DEVICE : CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clRetainDevice(cl_device_id d) { return valid(d) ? CL_SUCCESS : CL_INVALID_DEVICE; }
API cl_int CL_API_CALL clReleaseDevice(cl_device_id d) { return valid(d) ? CL_SUCCESS : CL_INVALID_DEVICE; }
API cl_int CL_API_CALL clGetDeviceAndHostTimer(cl_device_id d, cl_ulong *dev, cl_ulong *host) {
  if (!valid(d)) return CL_INVALID_DEVICE;
  if (!dev || !host) return CL_INVALID_VALUE;
  *dev = *host = now();
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clGetHostTimer(cl_device_id d, cl_ulong *host) {
  if (!valid(d)) return CL_INVALID_DEVICE;
  if (!host) return CL_INVALID_VALUE;
  *host = now();
  return CL_SUCCESS;
}
