// Compiled programs on disk, and the form they take there and in program binaries.
#include "../compiler/compiler.h"
#include <ctime>
#include <pthread.h>
#include <mutex>
#include <memory>
#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

namespace mcl {

// --- Serialization: each field in declaration order, little-endian ---------------------

namespace {
struct Writer {
  std::string s;
  template <class T> std::enable_if_t<std::is_arithmetic_v<T> || std::is_enum_v<T>> io(T &v) { s.append((const char *)&v, sizeof v); }
  void io(std::string &v) { uint64_t n = v.size(); io(n), s += v; }
  template <class T> void io(std::vector<T> &v) { uint64_t n = v.size(); io(n); for (auto &x : v) io(x); }
  template <class A, class B> void io(std::pair<A, B> &v) { io(v.first), io(v.second); }
  template <class T> std::enable_if_t<std::is_class_v<T>> io(T &v) { fields(*this, v); }
};
struct Reader {
  const char *p, *end;
  bool ok = true;
  template <class T> std::enable_if_t<std::is_arithmetic_v<T> || std::is_enum_v<T>> io(T &v) {
    if ((size_t)(end - p) < sizeof v) { ok = false, p = end; memset(&v, 0, sizeof v); return; }
    memcpy(&v, p, sizeof v), p += sizeof v;
  }
  void io(std::string &v) {
    uint64_t n; io(n);
    if (n > (uint64_t)(end - p)) { ok = false; return; }
    v.assign(p, n), p += n;
  }
  template <class T> void io(std::vector<T> &v) {
    uint64_t n; io(n);
    if (n > (uint64_t)(end - p)) { ok = false; return; } // every element takes a byte or more
    v.resize(n);
    for (auto &x : v) { io(x); if (!ok) return; }
  }
  template <class A, class B> void io(std::pair<A, B> &v) { io(v.first), io(v.second); }
  template <class T> std::enable_if_t<std::is_class_v<T>> io(T &v) { fields(*this, v); }
};
template <class S> void fields(S &s, KernelArg &a) {
  s.io(a.kind), s.io(a.offset), s.io(a.size), s.io(a.align), s.io(a.image_dims), s.io(a.image_array), s.io(a.image_buffer), s.io(a.image_depth);
  s.io(a.name), s.io(a.type_name), s.io(a.address_qualifier), s.io(a.access_qualifier), s.io(a.type_qualifier);
}
template <class S> void fields(S &s, KernelInfo &k) {
  s.io(k.name), s.io(k.attributes), s.io(k.metal_name), s.io(k.args), s.io(k.root_size), s.io(k.local_size), s.io(k.private_size);
  for (int i = 0; i < 3; i++) s.io(k.reqd_wg_size[i]), s.io(k.wg_size_hint[i]);
  s.io(k.reqd_sub_group_size), s.io(k.uses_printf), s.io(k.uses_globals), s.io(k.uses_local), s.io(k.uses_enqueue), s.io(k.uses_matrices), s.io(k.block);
}
template <class S> void fields(S &s, PrintfArg &a) { s.io(a.kind), s.io(a.elem_size), s.io(a.count); }
template <class S> void fields(S &s, PrintfFormat &f) { s.io(f.format), s.io(f.args); }
template <class S> void fields(S &s, Program &p) {
  s.io(p.metallib), s.io(p.kernels), s.io(p.printf_formats), s.io(p.strings), s.io(p.globals), s.io(p.relocations), s.io(p.initializers), s.io(p.finalizers), s.io(p.block_kernels);
}
} // namespace

std::string serialize(const Program &p) {
  Writer w;
  fields(w, const_cast<Program &>(p));
  return std::move(w.s);
}
bool deserialize(const std::string &s, Program &p) {
  Reader r{s.data(), s.data() + s.size()};
  fields(r, p);
  return r.ok && r.p == r.end;
}

// --- The cache -------------------------------------------------------------------------
// ~/Library/Caches/MetalCL, or METALCL_CACHE_DIR; METALCL_CACHE=0 turns it off. One file per
// program, named by the hash of everything that went into it.

static constexpr uint64_t kMaxBytes = 512ull << 20;

static const std::string &directory() {
  static std::string dir = [] {
    const char *off = getenv("METALCL_CACHE"), *d = getenv("METALCL_CACHE_DIR"), *home = getenv("HOME");
    if (off && !strcmp(off, "0")) return std::string();
    std::string s = d ? d : home ? std::string(home) + "/Library/Caches/MetalCL" : std::string();
    if (!s.empty()) mkdir(s.c_str(), 0700);
    return s;
  }();
  return dir;
}

// Drops the least recently used files when there is too much, and what interrupted writers left.
static void sweep(const std::string &dir) {
  struct File { std::string path; uint64_t size; time_t used; };
  std::vector<File> files;
  uint64_t total = 0;
  time_t now = time(nullptr);
  DIR *dp = opendir(dir.c_str());
  if (!dp) return;
  while (dirent *e = readdir(dp)) {
    std::string name = e->d_name, path = dir + "/" + name;
    size_t at = name.find(".mcl");
    struct stat st;
    if (at == std::string::npos || stat(path.c_str(), &st)) continue;
    if (at + 4 == name.size()) files.push_back({path, (uint64_t)st.st_size, st.st_mtime}), total += st.st_size;
    else if (now - st.st_mtime > 86400) unlink(path.c_str());
  }
  closedir(dp);
  if (total <= kMaxBytes) return;
  std::sort(files.begin(), files.end(), [](auto &a, auto &b) { return a.used < b.used; });
  // A bit below the limit, so that the next time is not soon.
  for (auto &f : files) {
    if (total <= kMaxBytes - kMaxBytes / 8) break;
    if (!unlink(f.path.c_str())) total -= f.size;
  }
}

// With tens of thousands of files that takes long enough to notice, so it is done beside the
// program, once an hour at most among all programs.
static void sweepSometimes() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::string mark = directory() + "/swept";
    struct stat st;
    if (!stat(mark.c_str(), &st) && time(nullptr) - st.st_mtime < 3600) return;
    int fd = open(mark.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) return;
    futimes(fd, nullptr);
    close(fd);
    pthread_t t;
    if (!pthread_create(&t, nullptr, [](void *p) -> void * {
          std::unique_ptr<std::string> dir((std::string *)p);
          pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
          sweep(*dir);
          return nullptr;
        }, new std::string(directory())))
      pthread_detach(t);
  });
}

bool cacheLoad(const std::string &key, Result &r) {
  if (directory().empty()) return false;
  std::string path = directory() + "/" + key + ".mcl", s;
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st;
  if (!fstat(fd, &st)) s.resize(st.st_size);
  bool ok = read(fd, s.data(), s.size()) == (ssize_t)s.size();
  futimes(fd, nullptr);
  close(fd);
  Reader rd{s.data(), s.data() + s.size()};
  Result n;
  rd.io(n.log), rd.io(n.bitcode), fields(rd, n.program);
  if (!ok || !rd.ok || rd.p != rd.end) return unlink(path.c_str()), false;
  n.ok = true;
  r = std::move(n);
  return true;
}

void cacheStore(const std::string &key, const Result &r) {
  if (directory().empty()) return;
  Result &m = const_cast<Result &>(r);
  Writer w;
  w.io(m.log), w.io(m.bitcode), fields(w, m.program);
  // Written aside and renamed, so that a reader sees a whole file or none.
  static std::atomic<unsigned> n{0};
  std::string path = directory() + "/" + key + ".mcl", tmp = path + "." + std::to_string(getpid()) + "." + std::to_string(n++);
  int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) return;
  bool ok = write(fd, w.s.data(), w.s.size()) == (ssize_t)w.s.size();
  close(fd);
  if (!ok || rename(tmp.c_str(), path.c_str())) unlink(tmp.c_str());
  sweepSometimes();
}

} // namespace mcl
