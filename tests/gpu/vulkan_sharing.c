// Memory and semaphores that Vulkan and OpenCL share as file descriptors, beyond what the
// conformance tests cover: the contents of 3D images, arrays and mipmap levels in both
// directions, and the two APIs in two processes.
//   vulkan_sharing libMoltenVK.dylib     (MetalVulkan's; it needs VK_KHR_external_memory_fd)
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <dlfcn.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#define C(x) do { long _e = (long)(x); if (_e) { printf("FAIL line %d: %ld\n", __LINE__, _e); exit(1); } } while (0)
extern char **environ;

// --- OpenCL ---
static cl_platform_id platform; static cl_device_id device; static cl_context context; static cl_command_queue queue;
static clCreateSemaphoreWithPropertiesKHR_fn createSemaphore; static clReleaseSemaphoreKHR_fn releaseSemaphore;
static clEnqueueWaitSemaphoresKHR_fn waitSemaphores; static clEnqueueSignalSemaphoresKHR_fn signalSemaphores;
static clEnqueueAcquireExternalMemObjectsKHR_fn acquire; static clEnqueueReleaseExternalMemObjectsKHR_fn release;
static void startCL(void) {
  cl_int e;
  C(clGetPlatformIDs(1, &platform, 0)); C(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, 0));
  context = clCreateContext(0, 1, &device, 0, 0, &e); C(e);
  queue = clCreateCommandQueueWithProperties(context, device, 0, &e); C(e);
#define F(v, n) C(!(v = (n##_fn)clGetExtensionFunctionAddressForPlatform(platform, #n)))
  F(createSemaphore, clCreateSemaphoreWithPropertiesKHR); F(releaseSemaphore, clReleaseSemaphoreKHR);
  F(waitSemaphores, clEnqueueWaitSemaphoresKHR); F(signalSemaphores, clEnqueueSignalSemaphoresKHR);
  F(acquire, clEnqueueAcquireExternalMemObjectsKHR); F(release, clEnqueueReleaseExternalMemObjectsKHR);
}
static cl_semaphore_khr importSemaphore(int fd) {
  cl_semaphore_properties_khr p[] = {CL_SEMAPHORE_TYPE_KHR, CL_SEMAPHORE_TYPE_BINARY_KHR, CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR, fd, 0};
  cl_int e; cl_semaphore_khr s = createSemaphore(context, p, &e); C(e);
  return s;
}

// --- The other process: adds 1 to the buffer whenever it is told to ---
static int other(int memory, int go, int done, size_t size, int rounds) {
  startCL();
  cl_int e; cl_mem_properties p[] = {CL_EXTERNAL_MEMORY_HANDLE_OPAQUE_FD_KHR, memory, 0};
  cl_mem b = clCreateBufferWithProperties(context, p, CL_MEM_READ_WRITE, size, 0, &e); C(e);
  cl_semaphore_khr g = importSemaphore(go), d = importSemaphore(done);
  const char *src = "kernel void add(global uint *b) { b[get_global_id(0)] += 1; }";
  cl_program prog = clCreateProgramWithSource(context, 1, &src, 0, &e); C(e); C(clBuildProgram(prog, 0, 0, "", 0, 0));
  cl_kernel k = clCreateKernel(prog, "add", &e); C(e); C(clSetKernelArg(k, 0, sizeof b, &b));
  for (int i = 0; i < rounds; i++) {
    size_t n = size / 4;
    C(waitSemaphores(queue, 1, &g, 0, 0, 0, 0)); C(acquire(queue, 1, &b, 0, 0, 0));
    C(clEnqueueNDRangeKernel(queue, k, 1, 0, &n, 0, 0, 0, 0));
    C(release(queue, 1, &b, 0, 0, 0)); C(signalSemaphores(queue, 1, &d, 0, 0, 0, 0)); C(clFlush(queue));
  }
  C(clFinish(queue));
  return 0;
}

// --- Vulkan ---
#define FUNCTIONS(X) X(GetPhysicalDeviceMemoryProperties) X(CreateDevice) X(GetDeviceQueue) X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) \
  X(EndCommandBuffer) X(ResetCommandBuffer) X(QueueSubmit) X(QueueWaitIdle) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(BindBufferMemory) X(AllocateMemory) \
  X(FreeMemory) X(MapMemory) X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(BindImageMemory) X(CmdPipelineBarrier) X(CmdCopyBufferToImage) X(CmdCopyImageToBuffer) \
  X(CmdFillBuffer) X(CreateSemaphore) X(DestroySemaphore) X(GetMemoryFdKHR) X(GetSemaphoreFdKHR) X(EnumeratePhysicalDevices)
#define X(n) static PFN_vk##n vk##n;
FUNCTIONS(X)
#undef X
static VkInstance instance; static VkPhysicalDevice physical; static VkDevice dev; static VkQueue vkqueue; static VkCommandBuffer cmd;
static void startVulkan(const char *path) {
  void *lib = dlopen(path, RTLD_NOW); if (!lib) { puts(dlerror()); exit(1); }
  PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
  VkApplicationInfo a = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2};
  VkInstanceCreateInfo ic = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &a};
  C(((PFN_vkCreateInstance)get(0, "vkCreateInstance"))(&ic, 0, &instance));
#define X(n) vk##n = (PFN_vk##n)get(instance, "vk" #n);
  FUNCTIONS(X)
#undef X
  uint32_t n = 1; vkEnumeratePhysicalDevices(instance, &n, &physical);
  float one = 1; VkDeviceQueueCreateInfo qc = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &one};
  const char *ext[] = {"VK_KHR_external_memory_fd", "VK_KHR_external_semaphore_fd"};
  VkDeviceCreateInfo dc = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qc, .enabledExtensionCount = 2, .ppEnabledExtensionNames = ext};
  C(vkCreateDevice(physical, &dc, 0, &dev));
  vkGetDeviceQueue(dev, 0, 0, &vkqueue);
  VkCommandPoolCreateInfo pc = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}; VkCommandPool pool; C(vkCreateCommandPool(dev, &pc, 0, &pool));
  VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1}; C(vkAllocateCommandBuffers(dev, &ca, &cmd));
}
static VkDeviceMemory allocate(VkMemoryRequirements r, VkMemoryPropertyFlags want, int shared) {
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(physical, &mp);
  uint32_t t = 0; while (!(r.memoryTypeBits >> t & 1) || (mp.memoryTypes[t].propertyFlags & want) != want) t++;
  VkExportMemoryAllocateInfo x = {VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
  VkMemoryAllocateInfo a = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, shared ? &x : 0, r.size, t};
  VkDeviceMemory m; C(vkAllocateMemory(dev, &a, 0, &m));
  return m;
}
typedef struct { VkBuffer b; VkDeviceMemory m; void *p; } buffer;
static buffer makeBuffer(size_t size, int shared) {
  VkExternalMemoryBufferCreateInfo x = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
  VkBufferCreateInfo c = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, shared ? &x : 0, .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
  buffer b; C(vkCreateBuffer(dev, &c, 0, &b.b));
  VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b.b, &r);
  b.m = allocate(r, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, shared);
  C(vkBindBufferMemory(dev, b.b, b.m, 0)); C(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.p));
  return b;
}
static void freeBuffer(buffer b) { vkDestroyBuffer(dev, b.b, 0); vkFreeMemory(dev, b.m, 0); }
static int memoryFd(VkDeviceMemory m) {
  VkMemoryGetFdInfoKHR g = {VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, 0, m, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT}; int fd; C(vkGetMemoryFdKHR(dev, &g, &fd));
  return fd;
}
static VkSemaphore makeSemaphore(int *fd) {
  VkExportSemaphoreCreateInfo x = {VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, 0, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT};
  VkSemaphoreCreateInfo c = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &x}; VkSemaphore s; C(vkCreateSemaphore(dev, &c, 0, &s));
  VkSemaphoreGetFdInfoKHR g = {VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, 0, s, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT}; C(vkGetSemaphoreFdKHR(dev, &g, fd));
  return s;
}
static void begin(void) { VkCommandBufferBeginInfo b = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; C(vkBeginCommandBuffer(cmd, &b)); }
static void submit(VkSemaphore wait, VkSemaphore signal) {
  VkPipelineStageFlags st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; C(vkEndCommandBuffer(cmd));
  VkSubmitInfo s = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, !!wait, &wait, &st, 1, &cmd, !!signal, &signal}; C(vkQueueSubmit(vkqueue, 1, &s, 0));
}
static void barrier(VkImage i, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to, uint32_t src, uint32_t dst) {
  VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, 0, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, from, to, src, dst, i,
                            {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
}

// --- Images, there and back ---
typedef struct { const char *name; cl_mem_object_type type; int w, h, d, layers, levels; VkFormat format; cl_image_format cl; int texel; } shape;
static int level(int x, int l) { x >>= l; return x ? x : 1; }
static int failures;
static void image(const shape *s, VkSemaphore toCL, cl_semaphore_khr fromVK, VkSemaphore fromCL, cl_semaphore_khr toVK) {
  int depth = s->format == VK_FORMAT_D32_SFLOAT;
  VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  VkExternalMemoryImageCreateInfo x = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
  VkImageCreateInfo c = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &x, .imageType = s->d ? VK_IMAGE_TYPE_3D : s->h ? VK_IMAGE_TYPE_2D : VK_IMAGE_TYPE_1D, .format = s->format,
    .extent = {s->w, s->h ? s->h : 1, s->d ? s->d : 1}, .mipLevels = s->levels, .arrayLayers = s->layers ? s->layers : 1, .samples = 1,
    .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
  VkImage i; C(vkCreateImage(dev, &c, 0, &i));
  VkMemoryRequirements r; vkGetImageMemoryRequirements(dev, i, &r);
  VkDeviceMemory m = allocate(r, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1); C(vkBindImageMemory(dev, i, m, 0));

  VkBufferImageCopy copies[16]; size_t size = 0;
  for (int l = 0; l < s->levels; l++) {
    copies[l] = (VkBufferImageCopy){size, 0, 0, {aspect, l, 0, c.arrayLayers}, {0}, {level(s->w, l), level(c.extent.height, l), level(c.extent.depth, l)}};
    size += (size_t)s->texel * copies[l].imageExtent.width * copies[l].imageExtent.height * copies[l].imageExtent.depth * c.arrayLayers;
  }
  buffer in = makeBuffer(size, 0), out = makeBuffer(size, 0);
  // Any bytes do for integers; floats between 0 and 1 survive everywhere.
  for (size_t k = 0; k < size / 4; k++) ((uint32_t *)in.p)[k] = depth ? 0x3f000000 + k : (uint32_t)(k * 2654435761u);
  begin();
  barrier(i, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
  vkCmdCopyBufferToImage(cmd, in.b, i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, s->levels, copies);
  barrier(i, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, 0, VK_QUEUE_FAMILY_EXTERNAL);
  submit(0, toCL);

  cl_mem_properties p[] = {CL_EXTERNAL_MEMORY_HANDLE_OPAQUE_FD_KHR, memoryFd(m), 0};
  cl_image_desc d = {.image_type = s->type, .image_width = s->w, .image_height = s->h, .image_depth = s->d, .image_array_size = s->layers, .num_mip_levels = s->levels > 1 ? s->levels : 0};
  cl_int e; cl_mem im = clCreateImageWithProperties(context, p, CL_MEM_READ_WRITE, &s->cl, &d, 0, &e); C(e);
  C(waitSemaphores(queue, 1, &fromVK, 0, 0, 0, 0)); C(acquire(queue, 1, &im, 0, 0, 0));
  char *got = malloc(size); memset(got, 0, size);
  uint32_t *next = malloc(size); for (size_t k = 0; k < size / 4; k++) next[k] = depth ? 0x3e800000 + 3 * k : ~(uint32_t)(k * 2246822519u);
  for (int w = 0; w < 2; w++)
    for (int l = 0; l < s->levels; l++) {
      VkExtent3D q = copies[l].imageExtent;
      size_t o[4] = {0}, g[3] = {q.width, q.height, q.depth}; int dims = s->d ? 3 : s->h ? 2 : 1;
      if (s->layers) g[dims++] = s->layers;
      o[dims] = s->levels > 1 ? l : 0;
      C(w ? clEnqueueWriteImage(queue, im, CL_TRUE, o, g, 0, 0, (char *)next + copies[l].bufferOffset, 0, 0, 0)
          : clEnqueueReadImage(queue, im, CL_TRUE, o, g, 0, 0, got + copies[l].bufferOffset, 0, 0, 0));
    }
  C(release(queue, 1, &im, 0, 0, 0)); C(signalSemaphores(queue, 1, &toVK, 0, 0, 0, 0)); C(clFlush(queue));
  int there = !memcmp(got, in.p, size);

  C(vkQueueWaitIdle(vkqueue));
  begin();
  barrier(i, aspect, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_EXTERNAL, 0);
  vkCmdCopyImageToBuffer(cmd, i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out.b, s->levels, copies);
  submit(fromCL, 0); C(vkQueueWaitIdle(vkqueue));
  int back = !memcmp(out.p, next, size);
  printf("%-28s Vulkan to OpenCL %s, OpenCL to Vulkan %s\n", s->name, there ? "ok" : "WRONG", back ? "ok" : "WRONG");
  failures += !there + !back;
  C(clReleaseMemObject(im)); free(got); free(next); freeBuffer(in); freeBuffer(out); vkDestroyImage(dev, i, 0); vkFreeMemory(dev, m, 0);
}

int main(int n, char **v) {
  if (n == 6) return other(atoi(v[1]), atoi(v[2]), atoi(v[3]), atol(v[4]), atoi(v[5]));
  if (n != 2) { puts("vulkan_sharing libMoltenVK.dylib"); return 2; }
  startVulkan(v[1]); startCL();
  int a, b; VkSemaphore toCL = makeSemaphore(&a), fromCL = makeSemaphore(&b); cl_semaphore_khr fromVK = importSemaphore(a), toVK = importSemaphore(b);
  const cl_image_format rgba8 = {CL_RGBA, CL_UNSIGNED_INT8}, r32 = {CL_R, CL_UNSIGNED_INT32}, rgba16 = {CL_RGBA, CL_UNSIGNED_INT16}, d32 = {CL_DEPTH, CL_FLOAT};
  const shape shapes[] = {
    {"1D", CL_MEM_OBJECT_IMAGE1D, 100, 0, 0, 0, 1, VK_FORMAT_R8G8B8A8_UINT, rgba8, 4},
    {"2D", CL_MEM_OBJECT_IMAGE2D, 61, 37, 0, 0, 1, VK_FORMAT_R8G8B8A8_UINT, rgba8, 4},
    {"2D, 16-bit", CL_MEM_OBJECT_IMAGE2D, 1021, 503, 0, 0, 1, VK_FORMAT_R16G16B16A16_UINT, rgba16, 8},
    {"2D, 32-bit", CL_MEM_OBJECT_IMAGE2D, 33, 65, 0, 0, 1, VK_FORMAT_R32_UINT, r32, 4},
    {"3D", CL_MEM_OBJECT_IMAGE3D, 61, 37, 11, 0, 1, VK_FORMAT_R8G8B8A8_UINT, rgba8, 4},
    {"3D, 16-bit", CL_MEM_OBJECT_IMAGE3D, 130, 70, 33, 0, 1, VK_FORMAT_R16G16B16A16_UINT, rgba16, 8},
    {"2D array", CL_MEM_OBJECT_IMAGE2D_ARRAY, 61, 37, 0, 7, 1, VK_FORMAT_R8G8B8A8_UINT, rgba8, 4},
    {"1D array", CL_MEM_OBJECT_IMAGE1D_ARRAY, 61, 0, 0, 9, 1, VK_FORMAT_R8G8B8A8_UINT, rgba8, 4},
    {"2D, 6 mipmap levels", CL_MEM_OBJECT_IMAGE2D, 61, 37, 0, 0, 6, VK_FORMAT_R8G8B8A8_UINT, rgba8, 4},
    {"2D array, 4 mipmap levels", CL_MEM_OBJECT_IMAGE2D_ARRAY, 61, 37, 0, 5, 4, VK_FORMAT_R32_UINT, r32, 4},
    {"3D, 4 mipmap levels", CL_MEM_OBJECT_IMAGE3D, 61, 37, 11, 0, 4, VK_FORMAT_R8G8B8A8_UINT, rgba8, 4},
    {"depth", CL_MEM_OBJECT_IMAGE2D, 61, 37, 0, 0, 1, VK_FORMAT_D32_SFLOAT, d32, 4},
  };
  for (int round = 0; round < 2; round++)
    for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) image(&shapes[i], toCL, fromVK, fromCL, toVK);

  // Two processes: Vulkan fills here, OpenCL adds 1 there, and a look at the result here.
  enum { SIZE = 1 << 20, ROUNDS = 300 };
  buffer shared = makeBuffer(SIZE, 1); int fds[3] = {memoryFd(shared.m)}; VkSemaphore go = makeSemaphore(&fds[1]), done = makeSemaphore(&fds[2]);
  posix_spawn_file_actions_t f; posix_spawn_file_actions_init(&f);
  char args[5][16]; for (int i = 0; i < 3; i++) { posix_spawn_file_actions_addinherit_np(&f, fds[i]); sprintf(args[i], "%d", fds[i]); }
  sprintf(args[3], "%d", SIZE); sprintf(args[4], "%d", ROUNDS);
  pid_t pid; C(posix_spawn(&pid, v[0], &f, 0, (char *[]){v[0], args[0], args[1], args[2], args[3], args[4], 0}, environ));
  int wrong = 0;
  for (int i = 0; i < ROUNDS; i++) {
    begin(); vkCmdFillBuffer(cmd, shared.b, 0, VK_WHOLE_SIZE, i * 1000); submit(0, go); C(vkQueueWaitIdle(vkqueue));
    begin(); submit(done, 0); C(vkQueueWaitIdle(vkqueue));
    for (int k = 0; k < SIZE / 4; k++) if (((volatile uint32_t *)shared.p)[k] != i * 1000u + 1) { wrong++; break; }
  }
  int status; waitpid(pid, &status, 0);
  printf("%-28s %d of %d rounds ok\n", "two processes", ROUNDS - wrong, ROUNDS);
  failures += !!wrong + !!status;
  puts(failures ? "FAILED" : "PASSED");
  return !!failures;
}
