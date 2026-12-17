// Programs whose pointers are not the library's: 32-bit ones under Wine. Their handles and
// mapped memory must lie where they can address them.
#include "objects.h"

namespace mcl {

mcl_client g_client = {sizeof(mcl_client), nullptr, sizeof(void *)};
bool g_native = true;

// Objects of 32-bit programs come from chunks that are never given back: objects are freed
// on Metal's threads too, and the same few sizes recur.
static std::mutex g_low_lock;
static std::map<size_t, std::vector<void *>> g_low_free;
static char *g_low_at, *g_low_end;

void *allocObject(size_t size) {
  if (!g_client.alloc) return ::operator new(size);
  size = (size + 15) & ~size_t(15);
  std::lock_guard l(g_low_lock);
  auto &f = g_low_free[size];
  if (!f.empty()) {
    void *p = f.back();
    f.pop_back();
    return p;
  }
  if (size_t(g_low_end - g_low_at) < size) {
    const size_t chunk = 64 << 10;
    char *p = (char *)g_client.alloc(chunk);
    if (!p) throw std::bad_alloc();
    g_low_at = p, g_low_end = p + chunk;
  }
  return std::exchange(g_low_at, g_low_at + size);
}
void freeObject(void *p, size_t size) {
  if (!g_client.alloc) return ::operator delete(p);
  std::lock_guard l(g_low_lock);
  g_low_free[(size + 15) & ~size_t(15)].push_back(p);
}

id<MTLBuffer> visibleBuffer(id<MTLDevice> d, size_t size) {
  const MTLResourceOptions o = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
  if (!g_client.alloc) return [d newBufferWithLength:(size + 15) & ~size_t(15) options:o];
  size = (size + 0x3fff) & ~size_t(0x3fff);
  void *p = g_client.alloc(size);
  if (!p) return nil;
  id<MTLBuffer> b = [d newBufferWithBytesNoCopy:p length:size options:o deallocator:^(void *q, NSUInteger n) { g_client.free(q, n); }];
  if (!b) g_client.free(p, size);
  return b;
}

const char *visibleString(const char *s) {
  if (!g_client.alloc) return s;
  static std::mutex lock;
  static std::map<std::string, char *> copies;
  std::lock_guard l(lock);
  char *&c = copies[s];
  if (!c) strcpy(c = (char *)allocObject(strlen(s) + 1), s);
  return c;
}

} // namespace mcl

API int mcl_set_client(const mcl_client *c) {
  if (!c || c->size != sizeof *c || (c->pointer_size != sizeof(void *) && !(c->alloc && c->free))) return -1;
  mcl::g_client = *c;
  mcl::g_native = false;
  return 0;
}
