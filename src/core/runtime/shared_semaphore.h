// A binary semaphore that OpenCL, Vulkan and other processes can share, as a file descriptor of
// a page of shared memory. MetalVulkan's MoltenVK has a copy of this file: keep the two the same.
//
// The page counts the signals and the waits as they are submitted, so the n-th wait is for the
// n-th signal. Inside one process, however many libraries use the page there, the GPU waits for
// a Metal event that the page names. A process that came to the page second cannot reach that
// event: it has one of its own, which follows the count of completed signals by a thread.
#pragma once
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <libproc.h>
#endif
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <os/os_sync_wait_on_address.h>
#include <sched.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace metalsharp __attribute__((visibility("hidden"))) {

#if __has_feature(objc_arc)
#define MS_RETAIN(o)
#define MS_RELEASE(o)
#else
#define MS_RETAIN(o) [o retain]
#define MS_RELEASE(o) [o release]
#endif

class SharedSemaphore : public std::enable_shared_from_this<SharedSemaphore> {
  struct Page {
    uint32_t magic, version;
    std::atomic<uint32_t> lock;
    std::atomic<uint32_t> changes;       // for os_sync_wait_on_address
    uint64_t waits, signals, completed;  // handed out, handed out, done
    uint64_t encoded, encoded_after;     // up to here the GPU signals the event; and bit n: encoded + 1 + n
    uint64_t owner_pid, owner_start;     // the process whose event this is, if users is not 0
    uint64_t event;                      // an id<MTLSharedEvent>, which the page holds
    uint32_t users, reserved;
  };
  static constexpr uint32_t kMagic = 0x4d534d31, kVersion = 1;
  static constexpr size_t kSize = 16384;

  Page *page = nullptr;
  int fd = -1; // -1 if the semaphore cannot be shared
  id<MTLSharedEvent> event = nil;
  bool owner = false; // the event is the page's

  struct Waiter { uint64_t ticket; std::function<void()> then; };
  std::mutex waiters_lock;
  std::vector<Waiter> waiters;
  bool watching = false;

  SharedSemaphore() = default;

  struct Locked {
    Page *p;
    explicit Locked(Page *p) : p(p) {
      // Held for a few instructions. A process that was killed right there must not stop the rest.
      uint64_t give_up = 0;
      for (uint32_t spins = 0, free = 0; !p->lock.compare_exchange_weak(free, 1, std::memory_order_acquire); free = 0) {
        if (++spins < 64) continue;
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (!give_up) give_up = now + NSEC_PER_SEC;
        else if (now > give_up) break;
        sched_yield();
      }
    }
    ~Locked() { p->lock.store(0, std::memory_order_release); }
  };

  static void self(uint64_t &pid, uint64_t &start) {
    static const uint64_t started = [] {
#if TARGET_OS_OSX
      proc_bsdinfo i{};
      proc_pidinfo(getpid(), PROC_PIDTBSDINFO, 0, &i, sizeof i);
      return i.pbi_start_tvsec * 1000000 + i.pbi_start_tvusec;
#else
      // iOS has no libproc. An app there shares the page with nobody but itself, so what tells this process from
      // an earlier one with its number only has to differ: the time this was first asked.
      return (uint64_t)clock_gettime_nsec_np(CLOCK_REALTIME) / 1000;
#endif
    }();
    pid = getpid(), start = started;
  }

  // With the lock held.
  void mark(uint64_t t) {
    if (t <= page->encoded || t - page->encoded > 64) return; // one that far ahead waits until it is done
    page->encoded_after |= 1ull << (t - page->encoded - 1);
    advance();
  }
  void advance() {
    for (; page->encoded_after & 1; page->encoded_after >>= 1) page->encoded++;
  }
  bool isMarked(uint64_t t) const {
    return t <= page->encoded || (t - page->encoded <= 64 && page->encoded_after >> (t - page->encoded - 1) & 1);
  }
  // Only upwards: a later value may be there already.
  void raise(uint64_t t) {
    if (event.signaledValue < t) event.signaledValue = t;
  }

  bool map(int f) {
    void *p = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, f < 0 ? MAP_PRIVATE | MAP_ANON : MAP_SHARED, f, 0);
    if (p == MAP_FAILED) return false;
    page = (Page *)p;
    return true;
  }
  void join(id<MTLDevice> device) {
    uint64_t pid, start;
    self(pid, start);
    Locked l(page);
    if (!page->users) { // everyone who used an event is done with it
      event = [device newSharedEvent];
      event.signaledValue = page->encoded = page->completed;
      page->encoded_after = 0;
      page->event = (uint64_t)(uintptr_t)CFBridgingRetain(event);
      page->owner_pid = pid, page->owner_start = start;
    } else if (page->owner_pid == pid && page->owner_start == start) {
      event = (__bridge id<MTLSharedEvent>)(void *)(uintptr_t)page->event;
      MS_RETAIN(event);
    } else {
      event = [device newSharedEvent];
      event.signaledValue = page->completed;
      return;
    }
    page->users++;
    owner = true;
  }
  void notify() {
    page->changes++;
    os_sync_wake_by_address_all(&page->changes, 4, fd < 0 ? OS_SYNC_WAKE_BY_ADDRESS_NONE : OS_SYNC_WAKE_BY_ADDRESS_SHARED);
  }
  void watch() {
    for (;;) {
      uint32_t seen = page->changes;
      std::vector<Waiter> ready;
      {
        std::lock_guard l(waiters_lock);
        for (size_t i = 0; i < waiters.size();) {
          if (state(waiters[i].ticket) == Pending) { i++; continue; }
          ready.push_back(std::move(waiters[i]));
          waiters.erase(waiters.begin() + i);
        }
        if (waiters.empty() && ready.empty()) { watching = false; return; }
      }
      for (auto &w : ready) w.then();
      if (ready.empty()) os_sync_wait_on_address(&page->changes, seen, 4, fd < 0 ? OS_SYNC_WAIT_ON_ADDRESS_NONE : OS_SYNC_WAIT_ON_ADDRESS_SHARED);
    }
  }

public:
  SharedSemaphore(const SharedSemaphore &) = delete;
  ~SharedSemaphore() {
    if (owner) {
      id<MTLSharedEvent> last = nil;
      {
        Locked l(page);
        if (!--page->users) {
          last = (__bridge id<MTLSharedEvent>)(void *)(uintptr_t)page->event;
          page->event = page->owner_pid = page->owner_start = 0;
        }
      }
      if (last) CFRelease((__bridge CFTypeRef)last);
    }
    MS_RELEASE(event);
    if (page) munmap(page, kSize);
    if (fd >= 0) close(fd);
  }

  // Not signaled.
  static std::shared_ptr<SharedSemaphore> create(id<MTLDevice> device, bool shareable) {
    std::shared_ptr<SharedSemaphore> s(new SharedSemaphore);
    if (shareable) {
      static std::atomic<uint32_t> count{0};
      char name[32];
      snprintf(name, sizeof name, "/msem.%d.%u", getpid(), count++);
      s->fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
      if (s->fd < 0) return nullptr;
      shm_unlink(name);
      fcntl(s->fd, F_SETFD, FD_CLOEXEC);
      if (ftruncate(s->fd, kSize)) return nullptr;
    }
    if (!s->map(s->fd)) return nullptr;
    s->page->magic = kMagic, s->page->version = kVersion;
    s->join(device);
    return s;
  }
  // The same semaphore as another one's. Takes `f` if it succeeds.
  static std::shared_ptr<SharedSemaphore> import(id<MTLDevice> device, int f) {
    struct stat st;
    if (fstat(f, &st) || st.st_size < (off_t)kSize) return nullptr;
    std::shared_ptr<SharedSemaphore> s(new SharedSemaphore);
    if (!s->map(f)) return nullptr;
    if (s->page->magic != kMagic || s->page->version != kVersion) return nullptr;
    s->fd = f;
    s->join(device);
    return s;
  }
  // A new file descriptor for this semaphore, or -1.
  int share() const { return fd < 0 ? -1 : fcntl(fd, F_DUPFD_CLOEXEC, 0); }

  bool signaled() {
    Locked l(page);
    return page->completed > page->waits;
  }

  // The GPU waits for, and signals, this event. A ticket is the value.
  id<MTLSharedEvent> gpuEvent() const { return event; }

  // Signaling: a ticket when the signal is submitted. encode() when its command buffer is
  // encoded: if it returns true, the command buffer has to signal the event. end() when that
  // has run, or will never run.
  uint64_t signal() {
    Locked l(page);
    return ++page->signals;
  }
  bool encode(uint64_t t) {
    if (!owner) return false;
    {
      Locked l(page);
      mark(t);
    }
    notify();
    return true;
  }
  void end(uint64_t t) {
    {
      Locked l(page);
      if (page->completed < t) page->completed = t;
      if (page->encoded < t) {
        uint64_t n = t - page->encoded;
        page->encoded_after = n < 64 ? page->encoded_after >> n : 0;
        page->encoded = t;
        advance();
      }
      if (owner) raise(t); // the command buffer failed
    }
    notify();
  }

  // Waiting: a ticket when the wait is submitted. While it is Pending, the signal may come much
  // later, or from another process. OnGpu: the event will get the ticket's value from a command
  // buffer. Done: no need to wait.
  enum State { Pending, OnGpu, Done };
  uint64_t wait() {
    Locked l(page);
    return ++page->waits;
  }
  State state(uint64_t t) {
    Locked l(page);
    return page->completed >= t ? Done : owner && isMarked(t) ? OnGpu : Pending;
  }
  // For a command buffer that waits for the event whatever the state is: makes sure that the
  // event gets there.
  void follow(uint64_t t) {
    if (state(t) == OnGpu) return;
    whenReady(t, [self = shared_from_this(), t] {
      if (self->state(t) == Done) self->raise(t);
    });
  }
  // Calls `then` on another thread when `t` is no longer Pending.
  void whenReady(uint64_t t, std::function<void()> then) {
    bool start;
    {
      std::lock_guard l(waiters_lock);
      waiters.push_back({t, std::move(then)});
      start = !std::exchange(watching, true);
    }
    if (start) std::thread([self = shared_from_this()] { self->watch(); }).detach();
    else notify();
  }
};

#undef MS_RETAIN
#undef MS_RELEASE

} // namespace metalsharp
