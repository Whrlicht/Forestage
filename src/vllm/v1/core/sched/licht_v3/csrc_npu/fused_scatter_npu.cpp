// SPDX-License-Identifier: Apache-2.0
// Host launcher for NPU staged scatter/gather:
//   staging [nb, nL, 2, *rest] -> layer[dst_block_ids]
//   layer[src_block_ids] -> staging [nb, nL, 2, *rest]
//
// The Python caller passes the real paged-KV layer tensors.  In the normal
// AscendC build, this file launches device kernels generated from
// fused_scatter_npu_kernel.cpp, matching CUDA's "host launches one device
// kernel" structure.
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <c10/core/DeviceType.h>

#include "acl/acl.h"

#include "aclrtlaunch_licht_scatter_npu_kernel.h"
#include "aclrtlaunch_licht_gather_npu_kernel.h"
#if __has_include(<torch_npu/csrc/core/npu/NPUStream.h>)
#include <torch_npu/csrc/core/npu/NPUStream.h>
#define LICHT_HAS_TORCH_NPU_STREAM 1
#else
#define LICHT_HAS_TORCH_NPU_STREAM 0
#endif

namespace {

bool is_npu_tensor(const torch::Tensor& t) {
    return t.device().type() == c10::DeviceType::PrivateUse1;
}

void check_npu_tensor(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(is_npu_tensor(t), name, " must be an NPU tensor");
}

aclrtStream current_npu_stream() {
#if LICHT_HAS_TORCH_NPU_STREAM
    return c10_npu::getCurrentNPUStream().stream(false);
#else
    // ACL APIs accept the default stream as nullptr on supported runtimes.
    // This keeps the extension buildable across torch-npu header variants.
    return nullptr;
#endif
}

torch::Tensor build_layer_ptrs_tensor(const std::vector<torch::Tensor>& layers,
                                      int64_t nL,
                                      const torch::Tensor& like) {
    std::vector<int64_t> ptrs;
    ptrs.reserve(static_cast<size_t>(nL));
    for (int64_t li = 0; li < nL; ++li) {
        ptrs.push_back(static_cast<int64_t>(
            reinterpret_cast<uintptr_t>(layers[li].data_ptr())));
    }
    auto cpu = torch::empty({nL}, torch::TensorOptions()
                                     .dtype(torch::kInt64)
                                     .device(torch::kCPU));
    std::memcpy(cpu.data_ptr<int64_t>(), ptrs.data(),
                static_cast<size_t>(nL) * sizeof(int64_t));
    return cpu.to(like.device(), /*non_blocking=*/false).contiguous();
}

uint32_t choose_block_dim(int64_t nb, int64_t nL) {
    (void)nb;
    (void)nL;
    return 1;
}

}  // namespace

void licht_scatter(torch::Tensor staging, torch::Tensor idx,
                   std::vector<torch::Tensor> layers, int64_t nb, int64_t nL,
                   int64_t dim, int64_t NBLK, int64_t P) {
    check_npu_tensor(staging, "staging");
    check_npu_tensor(idx, "idx");
    TORCH_CHECK(staging.is_contiguous(),
                "licht_scatter_npu: staging must be contiguous");
    TORCH_CHECK(idx.scalar_type() == at::kLong,
                "licht_scatter_npu: idx must be int64");
    TORCH_CHECK(idx.numel() >= nb,
                "licht_scatter_npu: idx length is smaller than nb");
    TORCH_CHECK(static_cast<int64_t>(layers.size()) >= nL,
                "licht_scatter_npu: layers length is smaller than nL");
    TORCH_CHECK(staging.element_size() == 2,
                "licht_scatter_npu: staging must be fp16/bf16 sized");
    TORCH_CHECK(dim == 0 || dim == 1,
                "licht_scatter_npu: dim must be 0 or 1");
    TORCH_CHECK(nb >= 0 && nL > 0 && NBLK > 0 && P > 0,
                "licht_scatter_npu: invalid nb/nL/NBLK/P");
    if (nb == 0) {
        return;
    }

    aclrtStream stream = current_npu_stream();

    auto layer_ptrs = build_layer_ptrs_tensor(layers, nL, idx);
    const uint32_t block_dim = choose_block_dim(nb, nL);
    auto ret = ACLRT_LAUNCH_KERNEL(licht_scatter_npu_kernel)(
        block_dim, stream, staging.data_ptr(), idx.data_ptr(),
        layer_ptrs.data_ptr(), nb, nL, dim, NBLK, P,
        static_cast<int64_t>(block_dim));
    TORCH_CHECK(ret == ACL_SUCCESS,
                "licht_scatter_npu_kernel launch failed, ret=", ret);
}

void licht_gather(torch::Tensor staging, torch::Tensor idx,
                  std::vector<torch::Tensor> layers, int64_t nb, int64_t nL,
                  int64_t dim, int64_t NBLK, int64_t P) {
    check_npu_tensor(staging, "staging");
    check_npu_tensor(idx, "idx");
    TORCH_CHECK(staging.is_contiguous(),
                "licht_gather_npu: staging must be contiguous");
    TORCH_CHECK(idx.scalar_type() == at::kLong,
                "licht_gather_npu: idx must be int64");
    TORCH_CHECK(idx.numel() >= nb,
                "licht_gather_npu: idx length is smaller than nb");
    TORCH_CHECK(static_cast<int64_t>(layers.size()) >= nL,
                "licht_gather_npu: layers length is smaller than nL");
    TORCH_CHECK(staging.element_size() == 2,
                "licht_gather_npu: staging must be fp16/bf16 sized");
    TORCH_CHECK(dim == 0 || dim == 1,
                "licht_gather_npu: dim must be 0 or 1");
    TORCH_CHECK(nb >= 0 && nL > 0 && NBLK > 0 && P > 0,
                "licht_gather_npu: invalid nb/nL/NBLK/P");
    if (nb == 0) {
        return;
    }

    aclrtStream stream = current_npu_stream();

    auto layer_ptrs = build_layer_ptrs_tensor(layers, nL, idx);
    const uint32_t block_dim = choose_block_dim(nb, nL);
    auto ret = ACLRT_LAUNCH_KERNEL(licht_gather_npu_kernel)(
        block_dim, stream, staging.data_ptr(), idx.data_ptr(),
        layer_ptrs.data_ptr(), nb, nL, dim, NBLK, P,
        static_cast<int64_t>(block_dim));
    TORCH_CHECK(ret == ACL_SUCCESS,
                "licht_gather_npu_kernel launch failed, ret=", ret);
}

int64_t host_register(int64_t host_ptr, int64_t size) {
    TORCH_CHECK(host_ptr != 0 && size > 0,
                "licht_npu_host_register: invalid pointer or size");
    void* device_ptr = nullptr;
    const aclError ret = aclrtHostRegister(
        reinterpret_cast<void*>(static_cast<uintptr_t>(host_ptr)),
        static_cast<uint64_t>(size), ACL_HOST_REGISTER_MAPPED, &device_ptr);
    TORCH_CHECK(ret == ACL_SUCCESS,
                "licht_npu_host_register failed, ret=", ret);
    TORCH_CHECK(device_ptr != nullptr,
                "licht_npu_host_register returned null device pointer");
    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(device_ptr));
}

void host_unregister(int64_t host_ptr) {
    const aclError ret = aclrtHostUnregister(
        reinterpret_cast<void*>(static_cast<uintptr_t>(host_ptr)));
    TORCH_CHECK(ret == ACL_SUCCESS,
                "licht_npu_host_unregister failed, ret=", ret);
}

void licht_scatter_from_arena(
    int64_t arena_ptr, torch::Tensor src_slots, torch::Tensor dst_idx,
    torch::Tensor layer_ptrs, int64_t nb, int64_t nL, int64_t dim,
    int64_t NBLK, int64_t P) {
    TORCH_CHECK(arena_ptr != 0, "direct NPU DMA scatter: null arena pointer");
    if (nb == 0) return;
    auto slots_cpu = src_slots.to(torch::kCPU).contiguous();
    auto dst_cpu = dst_idx.to(torch::kCPU).contiguous();
    auto ptrs_cpu = layer_ptrs.to(torch::kCPU).contiguous();
    const auto* slots = slots_cpu.data_ptr<int64_t>();
    const auto* dst = dst_cpu.data_ptr<int64_t>();
    const auto* ptrs = ptrs_cpu.data_ptr<int64_t>();
    auto* arena = reinterpret_cast<char*>(static_cast<uintptr_t>(arena_ptr));
    const size_t bytes = static_cast<size_t>(P) * sizeof(uint16_t);
    aclrtStream stream = current_npu_stream();
    for (int64_t li = 0; li < nL; ++li) {
        auto* layer = reinterpret_cast<char*>(static_cast<uintptr_t>(ptrs[li]));
        for (int64_t j = 0; j < nb; ++j) for (int64_t kv = 0; kv < 2; ++kv) {
            const int64_t src_elem =
                ((slots[j] * nL + li) * 2 + kv) * P;
            const int64_t dst_elem = (dim == 1)
                ? (kv * NBLK + dst[j]) * P : (dst[j] * 2 + kv) * P;
            aclError ret = aclrtMemcpyAsync(
                layer + dst_elem * sizeof(uint16_t), bytes,
                arena + src_elem * sizeof(uint16_t), bytes,
                ACL_MEMCPY_HOST_TO_DEVICE, stream);
            TORCH_CHECK(ret == ACL_SUCCESS,
                        "direct NPU DMA scatter failed, ret=", ret);
        }
    }
}

void licht_scatter_from_arena_layer(
    int64_t arena_ptr, torch::Tensor src_slots, torch::Tensor dst_idx,
    int64_t layer_ptr, int64_t nb, int64_t nL, int64_t layer_idx,
    int64_t dim, int64_t NBLK, int64_t P) {
    TORCH_CHECK(arena_ptr != 0 && layer_ptr != 0,
                "direct NPU DMA layer scatter: null pointer");
    if (nb == 0) return;
    auto slots_cpu = src_slots.to(torch::kCPU).contiguous();
    auto dst_cpu = dst_idx.to(torch::kCPU).contiguous();
    const auto* slots = slots_cpu.data_ptr<int64_t>();
    const auto* dst = dst_cpu.data_ptr<int64_t>();
    auto* arena = reinterpret_cast<char*>(static_cast<uintptr_t>(arena_ptr));
    auto* layer = reinterpret_cast<char*>(static_cast<uintptr_t>(layer_ptr));
    const size_t bytes = static_cast<size_t>(P) * sizeof(uint16_t);
    for (int64_t j = 0; j < nb; ++j) for (int64_t kv = 0; kv < 2; ++kv) {
        const int64_t src_elem =
            ((slots[j] * nL + layer_idx) * 2 + kv) * P;
        const int64_t dst_elem = (dim == 1)
            ? (kv * NBLK + dst[j]) * P : (dst[j] * 2 + kv) * P;
        aclError ret = aclrtMemcpyAsync(
            layer + dst_elem * sizeof(uint16_t), bytes,
            arena + src_elem * sizeof(uint16_t), bytes,
            ACL_MEMCPY_HOST_TO_DEVICE, current_npu_stream());
        TORCH_CHECK(ret == ACL_SUCCESS,
                    "direct NPU DMA layer scatter failed, ret=", ret);
    }
}

void licht_gather_to_arena_layer(
    int64_t arena_ptr, torch::Tensor dst_slots, torch::Tensor src_idx,
    int64_t layer_ptr, int64_t nb, int64_t nL, int64_t layer_idx,
    int64_t dim, int64_t NBLK, int64_t P) {
    TORCH_CHECK(arena_ptr != 0 && layer_ptr != 0,
                "direct NPU DMA layer gather: null pointer");
    if (nb == 0) return;
    auto slots_cpu = dst_slots.to(torch::kCPU).contiguous();
    auto src_cpu = src_idx.to(torch::kCPU).contiguous();
    const auto* slots = slots_cpu.data_ptr<int64_t>();
    const auto* src = src_cpu.data_ptr<int64_t>();
    auto* arena = reinterpret_cast<char*>(static_cast<uintptr_t>(arena_ptr));
    auto* layer = reinterpret_cast<char*>(static_cast<uintptr_t>(layer_ptr));
    const size_t bytes = static_cast<size_t>(P) * sizeof(uint16_t);
    for (int64_t j = 0; j < nb; ++j) for (int64_t kv = 0; kv < 2; ++kv) {
        const int64_t src_elem = (dim == 1)
            ? (kv * NBLK + src[j]) * P : (src[j] * 2 + kv) * P;
        const int64_t dst_elem =
            ((slots[j] * nL + layer_idx) * 2 + kv) * P;
        aclError ret = aclrtMemcpyAsync(
            arena + dst_elem * sizeof(uint16_t), bytes,
            layer + src_elem * sizeof(uint16_t), bytes,
            ACL_MEMCPY_DEVICE_TO_HOST, current_npu_stream());
        TORCH_CHECK(ret == ACL_SUCCESS,
                    "direct NPU DMA layer gather failed, ret=", ret);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("licht_scatter", &licht_scatter,
          "NPU fused staged scatter for round-kv load",
          py::call_guard<py::gil_scoped_release>(),
          py::arg("staging"), py::arg("idx"), py::arg("layers"),
          py::arg("nb"), py::arg("nL"), py::arg("dim"),
          py::arg("NBLK"), py::arg("P"));
    m.def("licht_gather", &licht_gather,
          "NPU fused staged gather for round-kv store",
          py::call_guard<py::gil_scoped_release>(),
          py::arg("staging"), py::arg("idx"), py::arg("layers"),
          py::arg("nb"), py::arg("nL"), py::arg("dim"),
          py::arg("NBLK"), py::arg("P"));
    m.def("host_register", &host_register,
          "Map host memory into the current NPU address space");
    m.def("host_unregister", &host_unregister, "Unregister mapped host memory");
    m.def("licht_scatter_from_arena", &licht_scatter_from_arena,
          "NPU direct mapped-host arena scatter",
          py::call_guard<py::gil_scoped_release>(),
          py::arg("arena_device_ptr"), py::arg("src_slots"),
          py::arg("dst_idx"), py::arg("layer_ptrs"), py::arg("nb"),
          py::arg("nL"), py::arg("dim"), py::arg("NBLK"), py::arg("P"));
    m.def("licht_scatter_from_arena_layer",
          &licht_scatter_from_arena_layer,
          "NPU direct mapped-host per-layer scatter",
          py::call_guard<py::gil_scoped_release>(),
          py::arg("arena_device_ptr"), py::arg("src_slots"),
          py::arg("dst_idx"), py::arg("layer_ptr"), py::arg("nb"),
          py::arg("nL"), py::arg("layer_idx"), py::arg("dim"),
          py::arg("NBLK"), py::arg("P"));
    m.def("licht_gather_to_arena_layer", &licht_gather_to_arena_layer,
          "NPU direct mapped-host per-layer gather",
          py::call_guard<py::gil_scoped_release>(),
          py::arg("arena_device_ptr"), py::arg("dst_slots"),
          py::arg("src_idx"), py::arg("layer_ptr"), py::arg("nb"),
          py::arg("nL"), py::arg("layer_idx"), py::arg("dim"),
          py::arg("NBLK"), py::arg("P"));
}
