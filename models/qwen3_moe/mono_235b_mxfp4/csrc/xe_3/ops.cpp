// SPDX-License-Identifier: Apache-2.0
//
// Host side of the mono decode layer: IPC mailbox regions, the per-device
// state (counters, scratch, health words), the per-layer registry (vLLM
// weights and caches used in place), and the per-step launch on the current
// torch XPU queue.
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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "types.hpp"
#include "xe3.h"

namespace mono_q3moe {
extern template void launch<1>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<2>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<4>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<8>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<16>(sycl::queue&, const Ptrs&, const Scratch&);
}  // namespace mono_q3moe

namespace vllm::mono_q3moe::xe3 {

namespace K = ::mono_q3moe;

#define ZE_CHECK(call)                 \
  do {                                 \
    ze_result_t _r = (call);           \
    TORCH_CHECK(                       \
        _r == ZE_RESULT_SUCCESS,       \
        #call " failed: ze_result 0x", \
        std::hex,                      \
        static_cast<uint32_t>(_r));    \
  } while (0)

int64_t slm_bytes() { return K::SLM_BYTES; }
int64_t resident_work_groups() { return K::NWG; }
int64_t max_rows() { return K::MAXR; }
// The attention chunks adapt to the total context of a call (at most
// MAX_CHUNKS partials); the limit is the RoPE table of the model.
int64_t max_context() { return 262144; }

// -----------------------------------------------------------------------------
// per-device state: counters + scratch (one buffer), health words
namespace {
struct DeviceState {
  void* scratch = nullptr;
  int* health = nullptr;
  int fault = 0;  // tests: fault_inject (read into Ptrs at every launch)
  K::Scratch S{};
};
std::mutex g_dev_mu;
std::unordered_map<int, DeviceState> g_dev;

DeviceState& device_state(int device) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  DeviceState& d = g_dev[device];
  if (!d.scratch) {
    sycl::queue& q = c10::xpu::getCurrentXPUStream(device).queue();
    d.health = sycl::malloc_device<int>(K::H_WORDS, q);
    TORCH_CHECK(d.health, "mono_q3moe: allocation of the health words failed");
    q.memset(d.health, 0, K::H_WORDS * sizeof(int)).wait();
    d.scratch = sycl::malloc_device(K::scratch_bytes(), q);
    TORCH_CHECK(d.scratch, "mono_q3moe: allocation of the scratch failed");
    q.memset(d.scratch, 0, K::scratch_bytes()).wait();
    d.S = K::scratch_carve(d.scratch);
    const uint64_t h = reinterpret_cast<uint64_t>(d.health);
    q.memcpy(d.S.cnt + K::HEALTH_PTR, &h, sizeof(h)).wait();
  }
  return d;
}
}  // namespace

torch::Tensor health(int64_t device) {
  const int d = device < 0 ? (int)c10::xpu::current_device() : (int)device;
  DeviceState& st = device_state(d);
  return torch::from_blob(
      st.health,
      {K::H_WORDS},
      torch::TensorOptions().dtype(torch::kInt32).device(torch::kXPU, d));
}

// Tests only: delta != 0, this rank's next launches send no all-reduce data
// (its peers' waits give up and set FAILED); 0: back to normal.
void fault_inject(int64_t device, int64_t delta) {
  const int d = device < 0 ? (int)c10::xpu::current_device() : (int)device;
  DeviceState& st = device_state(d);
  // A host flag, read into the kernel arguments at every launch (a graph
  // keeps the value it captured). The mailboxes are not repaired: a test
  // re-creates the processes.
  std::lock_guard<std::mutex> lk(g_dev_mu);
  st.fault = delta != 0;
}

// -----------------------------------------------------------------------------
// IPC regions: one per rank, the first 64 B hold a cookie the importer reads
// back to verify the mapping; the mailboxes start at 64 B.
namespace {
constexpr int64_t kHdr = 64;

struct Region {
  ze_context_handle_t ctx = nullptr;
  ze_device_handle_t dev = nullptr;
  char* own = nullptr;
  std::array<char*, K::TPMAX> peer{};
  int64_t bytes = 0;
  ze_ipc_mem_handle_t ipc{};
  bool exported = false;
  uint64_t cookie = 0;
};
std::mutex g_mu;
std::vector<std::unique_ptr<Region>> g_regions;

Region& region(int64_t h) {
  std::lock_guard<std::mutex> lk(g_mu);
  TORCH_CHECK(
      h >= 0 && h < (int64_t)g_regions.size() && g_regions[h],
      "mono_q3moe: invalid IPC handle ",
      h);
  return *g_regions[h];
}
}  // namespace

int64_t mbox_bytes() { return (int64_t)(K::MBOX_WORDS * sizeof(uint64_t)); }

int64_t ipc_create(int64_t bytes) {
  TORCH_CHECK(bytes > 0, "mono_q3moe: region bytes must be positive");
  auto r = std::make_unique<Region>();
  sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
  r->ctx =
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  r->dev =
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  r->bytes = kHdr + bytes;
  ze_device_mem_alloc_desc_t desc{
      ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  void* p = nullptr;
  ZE_CHECK(zeMemAllocDevice(r->ctx, &desc, r->bytes, 4096, r->dev, &p));
  r->own = static_cast<char*>(p);
  // header 0; the mailboxes all ones: 0xFFFF is the all-reduce's "not
  // arrived" BF16 (the reader puts it back after reading)
  q.memset(r->own, 0, kHdr).wait();
  q.memset(r->own + kHdr, 0xff, r->bytes - kHdr).wait();
  r->cookie = ((uint64_t)getpid() << 32) ^ (uint64_t)(uintptr_t)r->own ^
              0x9e3779b97f4a7c15ull;
  q.memcpy(r->own, &r->cookie, sizeof(uint64_t)).wait();
  std::lock_guard<std::mutex> lk(g_mu);
  g_regions.push_back(std::move(r));
  return (int64_t)g_regions.size() - 1;
}

// [pid, fd, cookie lo, cookie hi, raw ze_ipc_mem_handle_t words]
std::vector<int64_t> ipc_export(int64_t h) {
  Region& r = region(h);
  if (!r.exported) {
    ZE_CHECK(zeMemGetIpcHandle(r.ctx, r.own, &r.ipc));
    r.exported = true;
  }
  uint64_t fd = 0;
  if (zeMemGetFileDescriptorFromIpcHandleExp(r.ctx, r.ipc, &fd) !=
      ZE_RESULT_SUCCESS) {
    int fd32 = 0;  // the Intel handle starts with the dma-buf fd
    std::memcpy(&fd32, r.ipc.data, sizeof(fd32));
    fd = (uint64_t)fd32;
  }
  std::vector<int64_t> out{
      (int64_t)getpid(),
      (int64_t)fd,
      (int64_t)(r.cookie & 0xffffffffu),
      (int64_t)(r.cookie >> 32)};
  uint32_t w[ZE_MAX_IPC_HANDLE_SIZE / 4];
  std::memcpy(w, r.ipc.data, sizeof(w));
  for (uint32_t v : w)
    out.push_back(v);
  return out;
}

// Imports peer `peer_rank`'s region. local_fd >= 0: the peer's dma-buf fd,
// already received into this process (unix socket SCM_RIGHTS). Otherwise tries
// the raw handle (the driver imports the fd), then pidfd_getfd (needs ptrace
// permission). Accepted only if the peer's cookie reads back.
int64_t ipc_open(
    int64_t h,
    int64_t peer_rank,
    std::vector<int64_t> peer,
    int64_t local_fd) {
  Region& r = region(h);
  TORCH_CHECK(
      peer_rank >= 0 && peer_rank < K::TPMAX,
      "mono_q3moe: peer rank out of range");
  TORCH_CHECK(
      r.peer[peer_rank] == nullptr, "mono_q3moe: peer already opened");
  TORCH_CHECK(
      peer.size() == 4 + ZE_MAX_IPC_HANDLE_SIZE / 4,
      "mono_q3moe: bad peer handle info");
  const uint64_t peer_cookie =
      (uint64_t)(uint32_t)peer[2] | ((uint64_t)(uint32_t)peer[3] << 32);
  sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
  auto verify = [&](void* p) {
    uint64_t c = 0;
    q.memcpy(&c, p, sizeof(c)).wait();
    if (c == peer_cookie) return true;
    zeMemCloseIpcHandle(r.ctx, p);
    return false;
  };
  ze_ipc_mem_handle_t raw{};
  uint32_t w[ZE_MAX_IPC_HANDLE_SIZE / 4];
  for (size_t i = 0; i < ZE_MAX_IPC_HANDLE_SIZE / 4; ++i)
    w[i] = (uint32_t)peer[4 + i];
  std::memcpy(raw.data, w, sizeof(w));
  void* p = nullptr;
  auto open_with_fd = [&](int fd) {
    ze_ipc_mem_handle_t ph = raw;
    int fd32 = fd;
    std::memcpy(ph.data, &fd32, sizeof(fd32));
    uint32_t pw[ZE_MAX_IPC_HANDLE_SIZE / 4];
    std::memcpy(pw, ph.data, sizeof(pw));
    for (int i = 1; i < ZE_MAX_IPC_HANDLE_SIZE / 4; ++i)
      if (pw[i] == (uint32_t)peer[0]) pw[i] = (uint32_t)getpid();
    std::memcpy(ph.data + 4, pw + 1, sizeof(pw) - 4);
    const ze_result_t rr = zeMemOpenIpcHandle(r.ctx, r.dev, ph, 0, &p);
    return rr == ZE_RESULT_SUCCESS && verify(p);
  };
  int64_t mode = -1;
  if (local_fd >= 0) {
    TORCH_CHECK(
        open_with_fd((int)local_fd),
        "mono_q3moe: could not open the peer IPC handle with the received fd");
    mode = 2;
  } else {
    const ze_result_t r0 = zeMemOpenIpcHandle(r.ctx, r.dev, raw, 0, &p);
    if (r0 == ZE_RESULT_SUCCESS && verify(p)) mode = 0;
    if (mode < 0) {
      const int pidfd = (int)syscall(SYS_pidfd_open, (pid_t)peer[0], 0);
      TORCH_CHECK(
          pidfd >= 0,
          "mono_q3moe: pidfd_open(",
          peer[0],
          ") failed, errno ",
          errno);
      const int fd = (int)syscall(SYS_pidfd_getfd, pidfd, (int)peer[1], 0);
      const int err = errno;
      close(pidfd);
      TORCH_CHECK(fd >= 0, "mono_q3moe: pidfd_getfd failed, errno ", err);
      if (open_with_fd(fd))
        mode = 1;
      else
        close(fd);
      TORCH_CHECK(
          mode >= 0,
          "mono_q3moe: could not open the peer IPC handle (raw 0x",
          std::hex,
          (uint32_t)r0,
          ")");
    }
  }
  r.peer[peer_rank] = static_cast<char*>(p);
  return mode;
}

// device address of the mailboxes in the own region (peer_rank < 0) or in
// peer peer_rank's imported region
int64_t ipc_ptr(int64_t h, int64_t peer_rank) {
  Region& r = region(h);
  char* p = nullptr;
  if (peer_rank < 0) {
    p = r.own;
  } else {
    TORCH_CHECK(peer_rank < K::TPMAX, "mono_q3moe: peer rank out of range");
    p = r.peer[peer_rank];
  }
  TORCH_CHECK(p != nullptr, "mono_q3moe: region not opened");
  return (int64_t)(uintptr_t)(p + kHdr);
}

// -----------------------------------------------------------------------------
// layers
namespace {
struct Layer {
  K::Ptrs P{};
  torch::Tensor o_wp;  // o_proj weight prepacked at registration (owned)
  int device = -1;
  uint64_t* mbox = nullptr;
  std::array<uint64_t*, K::TPMAX> peer{};
};
std::mutex g_layer_mu;
std::unordered_map<int64_t, Layer> g_layers;

const uint16_t* bf(
    const torch::Tensor& t, std::initializer_list<int64_t> shape, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == at::kBFloat16 && t.is_contiguous() &&
          t.sizes().vec() == std::vector<int64_t>(shape),
      "mono_q3moe: ",
      name,
      " must be a contiguous bfloat16 tensor of shape ",
      c10::IntArrayRef(shape),
      ", got ",
      t.scalar_type(),
      " ",
      t.sizes(),
      " strides ",
      t.strides());
  return reinterpret_cast<const uint16_t*>(t.data_ptr());
}
const float* scalar_f32(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == at::kFloat && t.numel() == 1,
      "mono_q3moe: ",
      name,
      " must be one float32 (per-tensor)");
  return t.data_ptr<float>();
}
// 1-byte tensor (uint8, fp4x2, e8m0, fp8) with the given logical shape and
// strides, as raw bytes
const uint8_t* bytes_as(
    const torch::Tensor& t,
    std::initializer_list<int64_t> shape,
    std::initializer_list<int64_t> strides,
    const char* name) {
  TORCH_CHECK(
      t.element_size() == 1 &&
          t.sizes().vec() == std::vector<int64_t>(shape) &&
          t.strides().vec() == std::vector<int64_t>(strides),
      "mono_q3moe: ",
      name,
      " must be a 1-byte tensor of shape ",
      c10::IntArrayRef(shape),
      " and strides ",
      c10::IntArrayRef(strides),
      ", got ",
      t.scalar_type(),
      " ",
      t.sizes(),
      " strides ",
      t.strides());
  return static_cast<const uint8_t*>(t.data_ptr());
}
}  // namespace

// tensors (the vLLM tensors of one decoder layer, per rank). Only their
// device addresses are kept: they must stay alive (and in place) while the
// layer is registered; register the layer again when any of them moves.
//   0 input_layernorm.weight            bf16 [4096]
//   1 post_attention_layernorm.weight   bf16 [4096]
//   2 qkv_proj.weight                   bf16 [2304, 4096]
//   3 q_norm.weight, 4 k_norm.weight    bf16 [128]
//   5 rotary cos_sin_cache              bf16 [max_pos, 128] (cos 64 | sin 64)
//   6 kv cache                          fp8 [blocks, 1, bs, 256] or
//                                           [blocks, bs, 1, 256] (K | V)
//   7 _q_scale, 8 _k_scale, 9 _v_scale  f32 [1]
//  10 o_proj.weight                     fp4x2 [1024, 4096] = t() of [4096, 1024]
//  11 o_proj.weight_scale               e8m0 [64, 4096]
//  12 mlp.gate.weight                   bf16 [128, 4096]
//  13 w13_weight (prepacked)            fp4x2 [128, 768, 2048]
//  14 w13_weight_scale (N-major)        e8m0 [128, 768, 128]
//  15 w2_weight (prepacked)             fp4x2 [128, 4096, 192]
//  16 w2_weight_scale (N-major)         e8m0 [128, 4096, 12]
void register_layer(
    int64_t layer,
    int64_t rank,
    int64_t tp,
    int64_t mbox,
    const std::vector<int64_t>& peers,
    const std::vector<torch::Tensor>& t) {
  TORCH_CHECK(t.size() == 17u, "mono_q3moe: a layer takes 17 tensors");
  TORCH_CHECK(
      tp == 1 || tp == K::TPMAX,
      "mono_q3moe: tp must be 4 (or 1 for single-card tests)");
  TORCH_CHECK(rank >= 0 && rank < tp, "mono_q3moe: rank out of range");
  TORCH_CHECK(
      tp == 1 || (mbox != 0 && (int64_t)peers.size() == tp),
      "mono_q3moe: tp 4 needs the own mailbox and the 4 peer addresses");
  Layer L;
  L.device = t[0].get_device();
  for (const auto& x : t)
    TORCH_CHECK(
        x.is_xpu() && x.get_device() == L.device,
        "mono_q3moe: all tensors of a layer must be on one XPU device");
  K::Ptrs& P = L.P;
  P.in_norm_w = bf(t[0], {K::HID}, "input_layernorm.weight");
  P.post_norm_w = bf(t[1], {K::HID}, "post_attention_layernorm.weight");
  P.qkv_w = bf(t[2], {K::QKV_N, K::HID}, "qkv_proj.weight");
  P.q_norm_w = bf(t[3], {K::HD}, "q_norm.weight");
  P.k_norm_w = bf(t[4], {K::HD}, "k_norm.weight");
  TORCH_CHECK(
      t[5].scalar_type() == at::kBFloat16 && t[5].is_contiguous() &&
          t[5].dim() == 2 && t[5].size(1) == K::HD,
      "mono_q3moe: cos_sin_cache must be contiguous bf16 [max_pos, 128]");
  P.cos_sin = reinterpret_cast<const uint16_t*>(t[5].data_ptr());
  {
    const torch::Tensor& kv = t[6];
    TORCH_CHECK(
        kv.element_size() == 1 && kv.dim() == 4 && kv.size(3) == 2 * K::HD &&
            kv.stride(3) == 1,
        "mono_q3moe: kv cache must be fp8 [blocks, 1, bs, 256] or [blocks, "
        "bs, 1, 256], got ",
        kv.sizes(),
        " strides ",
        kv.strides());
    int tok_dim = -1;
    if (kv.size(1) == 1 && kv.stride(2) == 2 * K::HD) tok_dim = 2;
    if (kv.size(2) == 1 && kv.stride(1) == 2 * K::HD) tok_dim = 1;
    TORCH_CHECK(
        tok_dim > 0 && kv.size(tok_dim) % 32 == 0,
        "mono_q3moe: kv cache tokens must be 256-B rows (one kv head), the "
        "block size a multiple of 32 (attention tiles); got ",
        kv.sizes(),
        " strides ",
        kv.strides());
    P.kv = static_cast<uint8_t*>(kv.data_ptr());
    P.kv_blk_stride = kv.stride(0);
    P.bs = (int)kv.size(tok_dim);
  }
  P.q_scale = scalar_f32(t[7], "q_scale");
  P.k_scale = scalar_f32(t[8], "k_scale");
  P.v_scale = scalar_f32(t[9], "v_scale");
  {
    // o_proj runs on the grouped-GEMM MXFP4 tile: prepack it once into the
    // DPAS B image (1 expert, N 4096, K 2048), as prepack_xe3_grouped_gemm_
    // weight does for the experts (atom group 1)
    const torch::Tensor& ow = t[10];
    const bool tview = ow.element_size() == 1 && ow.dim() == 2 &&
                       ow.size(0) == K::ATT / 2 && ow.size(1) == K::HID &&
                       ow.stride(0) == 1 && ow.stride(1) == K::ATT / 2;
    const bool rowmajor = ow.element_size() == 1 && ow.dim() == 2 &&
                          ow.size(0) == K::HID && ow.size(1) == K::ATT / 2 &&
                          ow.is_contiguous();
    TORCH_CHECK(
        tview || rowmajor,
        "mono_q3moe: o_proj.weight must be fp4x2 [1024, 4096] (t() of a "
        "row-major [4096, 1024]) or [4096, 1024] row-major, got ",
        ow.sizes(),
        " strides ",
        ow.strides());
    const torch::Tensor nk = (tview ? ow.t() : ow).contiguous().view(at::kByte);
    L.o_wp = nk.view(at::kInt)
                 .view({1, K::HID / 16, 16, K::ATT / 64, 1, 8})
                 .permute({0, 3, 1, 4, 5, 2})
                 .contiguous();
    P.o_wp = L.o_wp.data_ptr();
  }
  P.o_s = bytes_as(
      t[11], {K::ATT / 32, K::HID}, {K::HID, 1}, "o_proj.weight_scale");
  P.router_w = bf(t[12], {K::NE, K::HID}, "mlp.gate.weight");
  P.w13 = static_cast<const void*>(bytes_as(
      t[13],
      {K::NE, K::W13N, K::HID / 2},
      {(int64_t)K::W13N * K::HID / 2, K::HID / 2, 1},
      "w13_weight (prepacked)"));
  P.w13_s = bytes_as(
      t[14],
      {K::NE, K::W13N, K::HID / 32},
      {(int64_t)K::W13N * K::HID / 32, 1, K::W13N},
      "w13_weight_scale (N-major)");
  P.w2 = static_cast<const void*>(bytes_as(
      t[15],
      {K::NE, K::HID, K::INTER / 2},
      {(int64_t)K::HID * K::INTER / 2, K::INTER / 2, 1},
      "w2_weight (prepacked)"));
  P.w2_s = bytes_as(
      t[16],
      {K::NE, K::HID, K::INTER / 32},
      {(int64_t)K::HID * K::INTER / 32, 1, K::HID},
      "w2_weight_scale (N-major)");
  P.rank = (int)rank;
  P.tp = (int)tp;
  // benchmarks / tests: MONO_Q3MOE_DEBUG (Ptrs::debug) at registration
  if (const char* d = std::getenv("MONO_Q3MOE_DEBUG")) P.debug = std::atoi(d);
  L.mbox = reinterpret_cast<uint64_t*>(mbox);
  for (int p = 0; p < K::TPMAX; ++p)
    L.peer[p] = (tp > 1 && p != rank)
                    ? reinterpret_cast<uint64_t*>(peers[p])
                    : nullptr;
  if (tp > 1)
    for (int p = 0; p < tp; ++p)
      TORCH_CHECK(
          p == rank || L.peer[p] != nullptr,
          "mono_q3moe: missing the mailbox of peer ",
          p);
  device_state(L.device);
  std::lock_guard<std::mutex> lk(g_layer_mu);
  g_layers[layer] = L;
}

bool decode_layer(
    int64_t layer,
    const torch::Tensor& hidden,
    const torch::Tensor& residual,
    torch::Tensor& hid_out,
    torch::Tensor& res_out,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& slot_mapping) {
  Layer L;
  {
    std::lock_guard<std::mutex> lk(g_layer_mu);
    auto it = g_layers.find(layer);
    TORCH_CHECK(
        it != g_layers.end(), "mono_q3moe: layer ", layer, " not registered");
    L = it->second;
  }
  TORCH_CHECK(
      hidden.get_device() == L.device,
      "mono_q3moe: layer ",
      layer,
      " registered on another device");
  const int64_t rows = hidden.dim() == 2 ? hidden.size(0) : 1;
  if (!(rows == 1 || rows == 2 || rows == 4 || rows == 8 || rows == 16))
    return false;  // the caller pads to a bucket or runs the stock layer
  auto act = [&](const torch::Tensor& x, const char* name) {
    TORCH_CHECK(
        x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
            x.numel() == rows * K::HID && x.get_device() == L.device,
        "mono_q3moe: ",
        name,
        " must be contiguous bf16 [",
        rows,
        ", 4096] on the layer's device");
    return reinterpret_cast<uint16_t*>(x.data_ptr());
  };
  K::Ptrs P = L.P;
  P.hs_in = act(hidden, "hidden");
  P.res_in = act(residual, "residual");
  P.hid_out = act(hid_out, "hid_out");
  P.res_out = act(res_out, "res_out");
  TORCH_CHECK(
      positions.scalar_type() == at::kLong && positions.numel() >= rows &&
          positions.is_contiguous(),
      "mono_q3moe: positions must be contiguous int64 [rows]");
  TORCH_CHECK(
      block_table.scalar_type() == at::kInt && block_table.dim() == 2 &&
          block_table.size(0) >= rows && block_table.stride(1) == 1,
      "mono_q3moe: block_table must be int32 [rows, n] with unit column "
      "stride");
  TORCH_CHECK(
      seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= rows &&
          seq_lens.is_contiguous(),
      "mono_q3moe: seq_lens must be contiguous int32 [rows]");
  TORCH_CHECK(
      slot_mapping.scalar_type() == at::kLong &&
          slot_mapping.numel() >= rows && slot_mapping.is_contiguous(),
      "mono_q3moe: slot_mapping must be contiguous int64 [rows]");
  P.pos = positions.data_ptr<int64_t>();
  P.block_table = block_table.data_ptr<int>();
  P.bt_stride = (int)block_table.stride(0);
  P.seq_lens = seq_lens.data_ptr<int>();
  P.slot = slot_mapping.data_ptr<int64_t>();

  DeviceState& st = device_state(L.device);
  K::Scratch S = st.S;
  {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    P.fault = st.fault;
  }
  S.mbox = L.mbox;
  for (int p = 0; p < K::TPMAX; ++p)
    S.peer[p] = L.peer[p];
  sycl::queue& q = c10::xpu::getCurrentXPUStream(L.device).queue();
  switch (rows) {
    case 1:
      K::launch<1>(q, P, S);
      break;
    case 2:
      K::launch<2>(q, P, S);
      break;
    case 4:
      K::launch<4>(q, P, S);
      break;
    case 8:
      K::launch<8>(q, P, S);
      break;
    default:
      K::launch<16>(q, P, S);
      break;
  }
  return true;
}

}  // namespace vllm::mono_q3moe::xe3
