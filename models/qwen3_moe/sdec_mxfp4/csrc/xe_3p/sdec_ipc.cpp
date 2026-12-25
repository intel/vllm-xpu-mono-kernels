// SPDX-License-Identifier: Apache-2.0
// Self-contained Level Zero IPC symmetric memory for TP2 / TP4 decode
// collectives inside _sdec_C.so (no external deep_symm dependency).
//
// Each region holds:
//   [0, 256)                            : 64-bit verification cookie + padding
//   [256, 256 + data_bytes)             : A/B symmetric data region (256 B aligned)
//   [256 + data_bytes, total_bytes)     : zero-initialized signal pad (256 B aligned)

#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "sdec_ops.h"

namespace vllm::sdec {

namespace {

constexpr int64_t kMaxRanks = 8;
constexpr int64_t kAlign = 256;
constexpr int64_t kHdr = 256;

inline int64_t align_up(int64_t v, int64_t a) {
  return (v + a - 1) / a * a;
}

#define SDEC_ZE_CHECK(call)            \
  do {                                 \
    ze_result_t _r = (call);           \
    TORCH_CHECK(                       \
        _r == ZE_RESULT_SUCCESS,       \
        #call " failed: ze_result 0x", \
        std::hex,                      \
        static_cast<uint32_t>(_r));    \
  } while (0)

struct IpcRegion {
  std::mutex mu;
  bool destroyed = false;
  int device_index = -1;
  ze_context_handle_t ctx = nullptr;
  ze_device_handle_t dev = nullptr;
  char* own = nullptr;
  std::array<char*, kMaxRanks> peer{};
  int64_t data_offset = kHdr;
  int64_t signal_offset = 0;
  int64_t total_bytes = 0;
  ze_ipc_mem_handle_t ipc{};
  bool exported = false;
  uint64_t cookie = 0;

  void release_resources() {
    if (destroyed) return;
    destroyed = true;
    for (char*& p : peer) {
      if (p != nullptr) {
        zeMemCloseIpcHandle(ctx, p);
        p = nullptr;
      }
    }
    if (own != nullptr) {
      zeMemFree(ctx, own);
      own = nullptr;
    }
  }

  ~IpcRegion() { release_resources(); }
};

std::mutex g_ipc_mu;
std::vector<std::shared_ptr<IpcRegion>> g_regions;

std::shared_ptr<IpcRegion> get_region(int64_t handle) {
  std::lock_guard<std::mutex> lk(g_ipc_mu);
  TORCH_CHECK(
      handle >= 0 && handle < static_cast<int64_t>(g_regions.size()) &&
          g_regions[handle],
      "xpu_sdec: invalid IPC handle ",
      handle);
  return g_regions[handle];
}

}  // namespace

int64_t ipc_create(int64_t data_bytes, int64_t signal_bytes) {
  TORCH_CHECK(data_bytes > 0 && signal_bytes > 0,
              "xpu_sdec: data_bytes and signal_bytes must be positive");
  auto r = std::make_shared<IpcRegion>();
  r->device_index = static_cast<int>(c10::xpu::current_device());
  sycl::queue& q = c10::xpu::getCurrentXPUStream(r->device_index).queue();
  r->ctx =
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  r->dev =
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  r->data_offset = kHdr;
  r->signal_offset = kHdr + align_up(data_bytes, kAlign);
  r->total_bytes = r->signal_offset + align_up(signal_bytes, kAlign);

  ze_device_mem_alloc_desc_t desc{
      ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  void* p = nullptr;
  SDEC_ZE_CHECK(zeMemAllocDevice(r->ctx, &desc, r->total_bytes, 4096, r->dev, &p));
  r->own = static_cast<char*>(p);

  // Zero entire region (header, data, signal pad) and write verification cookie.
  q.memset(r->own, 0, r->total_bytes).wait();
  r->cookie = (static_cast<uint64_t>(getpid()) << 32) ^
              static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r->own)) ^
              0x9e3779b97f4a7c15ull;
  q.memcpy(r->own, &r->cookie, sizeof(uint64_t)).wait();

  std::lock_guard<std::mutex> lk(g_ipc_mu);
  g_regions.push_back(std::move(r));
  return static_cast<int64_t>(g_regions.size()) - 1;
}

// Returns [pid, fd, cookie_lo, cookie_hi, raw ze_ipc_mem_handle_t u32 words...]
std::vector<int64_t> ipc_export(int64_t handle) {
  auto rp = get_region(handle);
  std::lock_guard<std::mutex> rlk(rp->mu);
  TORCH_CHECK(!rp->destroyed, "xpu_sdec: IPC handle ", handle, " destroyed");
  IpcRegion& r = *rp;
  if (!r.exported) {
    SDEC_ZE_CHECK(zeMemGetIpcHandle(r.ctx, r.own, &r.ipc));
    r.exported = true;
  }
  uint64_t fd = 0;
  if (zeMemGetFileDescriptorFromIpcHandleExp(r.ctx, r.ipc, &fd) !=
      ZE_RESULT_SUCCESS) {
    int fd32 = 0;
    std::memcpy(&fd32, r.ipc.data, sizeof(fd32));
    fd = static_cast<uint64_t>(fd32);
  }
  std::vector<int64_t> out{
      static_cast<int64_t>(getpid()),
      static_cast<int64_t>(fd),
      static_cast<int64_t>(r.cookie & 0xffffffffu),
      static_cast<int64_t>(r.cookie >> 32)};
  uint32_t words[ZE_MAX_IPC_HANDLE_SIZE / 4];
  std::memcpy(words, r.ipc.data, sizeof(words));
  for (uint32_t v : words) {
    out.push_back(static_cast<int64_t>(v));
  }
  return out;
}

int64_t ipc_open(
    int64_t handle,
    int64_t peer_rank,
    std::vector<int64_t> peer_info,
    int64_t local_fd) {
  auto rp = get_region(handle);
  std::lock_guard<std::mutex> rlk(rp->mu);
  TORCH_CHECK(!rp->destroyed, "xpu_sdec: IPC handle ", handle, " destroyed");
  IpcRegion& r = *rp;
  TORCH_CHECK(peer_rank >= 0 && peer_rank < kMaxRanks,
              "xpu_sdec: peer_rank out of range");
  TORCH_CHECK(r.peer[peer_rank] == nullptr,
              "xpu_sdec: peer_rank already opened");
  TORCH_CHECK(peer_info.size() == 4 + ZE_MAX_IPC_HANDLE_SIZE / 4,
              "xpu_sdec: bad peer IPC info length");

  const uint64_t peer_cookie =
      static_cast<uint64_t>(static_cast<uint32_t>(peer_info[2])) |
      (static_cast<uint64_t>(static_cast<uint32_t>(peer_info[3])) << 32);

  sycl::queue& q = c10::xpu::getCurrentXPUStream(r.device_index).queue();
  auto verify = [&](void* ptr) {
    uint64_t c = 0;
    q.memcpy(&c, ptr, sizeof(c)).wait();
    if (c == peer_cookie) return true;
    zeMemCloseIpcHandle(r.ctx, ptr);
    return false;
  };

  ze_ipc_mem_handle_t raw{};
  uint32_t words[ZE_MAX_IPC_HANDLE_SIZE / 4];
  for (size_t i = 0; i < ZE_MAX_IPC_HANDLE_SIZE / 4; ++i) {
    words[i] = static_cast<uint32_t>(peer_info[4 + i]);
  }
  std::memcpy(raw.data, words, sizeof(words));

  void* ptr = nullptr;
  auto open_with_fd = [&](int fd) {
    ze_ipc_mem_handle_t ph = raw;
    int fd32 = fd;
    std::memcpy(ph.data, &fd32, sizeof(fd32));
    uint32_t pw[ZE_MAX_IPC_HANDLE_SIZE / 4];
    std::memcpy(pw, ph.data, sizeof(pw));
    for (int i = 1; i < static_cast<int>(ZE_MAX_IPC_HANDLE_SIZE / 4); ++i) {
      if (pw[i] == static_cast<uint32_t>(peer_info[0])) {
        pw[i] = static_cast<uint32_t>(getpid());
      }
    }
    std::memcpy(ph.data + 4, pw + 1, sizeof(pw) - 4);
    const ze_result_t rr = zeMemOpenIpcHandle(r.ctx, r.dev, ph, 0, &ptr);
    return rr == ZE_RESULT_SUCCESS && verify(ptr);
  };

  int64_t mode = -1;
  if (local_fd >= 0) {
    TORCH_CHECK(open_with_fd(static_cast<int>(local_fd)),
                "xpu_sdec: failed to open peer IPC handle with local_fd");
    mode = 2;
  } else {
    const ze_result_t r0 = zeMemOpenIpcHandle(r.ctx, r.dev, raw, 0, &ptr);
    if (r0 == ZE_RESULT_SUCCESS && verify(ptr)) {
      mode = 0;
    } else {
      const int pidfd = static_cast<int>(
          syscall(SYS_pidfd_open, static_cast<pid_t>(peer_info[0]), 0));
      TORCH_CHECK(pidfd >= 0,
                  "xpu_sdec: pidfd_open(", peer_info[0], ") failed, errno ",
                  errno);
      const int fd = static_cast<int>(
          syscall(SYS_pidfd_getfd, pidfd, static_cast<int>(peer_info[1]), 0));
      const int err = errno;
      close(pidfd);
      TORCH_CHECK(fd >= 0, "xpu_sdec: pidfd_getfd failed, errno ", err);
      const bool opened = open_with_fd(fd);
      close(fd);
      if (opened) {
        mode = 1;
      }
      TORCH_CHECK(mode >= 0,
                  "xpu_sdec: failed to open peer IPC handle (raw 0x",
                  std::hex,
                  static_cast<uint32_t>(r0),
                  ")");
    }
  }
  r.peer[peer_rank] = static_cast<char*>(ptr);
  return mode;
}

int64_t ipc_data_ptr(int64_t handle, int64_t peer_rank) {
  auto rp = get_region(handle);
  std::lock_guard<std::mutex> rlk(rp->mu);
  TORCH_CHECK(!rp->destroyed, "xpu_sdec: IPC handle ", handle, " destroyed");
  IpcRegion& r = *rp;
  char* base = nullptr;
  if (peer_rank < 0) {
    base = r.own;
  } else {
    TORCH_CHECK(peer_rank < kMaxRanks, "xpu_sdec: peer_rank out of range");
    base = r.peer[peer_rank];
  }
  TORCH_CHECK(base != nullptr, "xpu_sdec: peer region not opened");
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(base + r.data_offset));
}

int64_t ipc_signal_ptr(int64_t handle, int64_t peer_rank) {
  auto rp = get_region(handle);
  std::lock_guard<std::mutex> rlk(rp->mu);
  TORCH_CHECK(!rp->destroyed, "xpu_sdec: IPC handle ", handle, " destroyed");
  IpcRegion& r = *rp;
  char* base = nullptr;
  if (peer_rank < 0) {
    base = r.own;
  } else {
    TORCH_CHECK(peer_rank < kMaxRanks, "xpu_sdec: peer_rank out of range");
    base = r.peer[peer_rank];
  }
  TORCH_CHECK(base != nullptr, "xpu_sdec: peer region not opened");
  return static_cast<int64_t>(
      reinterpret_cast<uintptr_t>(base + r.signal_offset));
}

void ipc_destroy(int64_t handle) {
  std::shared_ptr<IpcRegion> r;
  {
    std::lock_guard<std::mutex> lk(g_ipc_mu);
    if (handle < 0 || handle >= static_cast<int64_t>(g_regions.size()) ||
        !g_regions[handle]) {
      return;
    }
    r = std::move(g_regions[handle]);
  }
  std::lock_guard<std::mutex> rlk(r->mu);
  r->release_resources();
}

}  // namespace vllm::sdec
