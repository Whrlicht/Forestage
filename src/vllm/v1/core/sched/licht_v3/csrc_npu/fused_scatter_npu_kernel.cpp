// SPDX-License-Identifier: Apache-2.0
// Ascend C kernels for LICHT round-kv staged scatter/gather.
//
// CUDA csrc/fused_scatter.cu launches device kernels for both directions:
//   staging/arena -> paged KV  (scatter)
//   paged KV      -> arena     (gather)
//
// Ascend cannot reuse CUDA's host-pointer direct arena path, but it can still
// move the expensive per-layer/per-block scatter/gather loop onto the device.
// These kernels operate entirely on NPU GM:
//   staging [nb, nL, 2, *rest] <-> paged KV layer tensors.
#include <cstdint>

#include "kernel_operator.h"

namespace {

constexpr uint32_t kTileElements = 8192;
constexpr int64_t kCopyAlignmentElements = 16;

__aicore__ inline void DecodeRun(int64_t run, int64_t nL, int64_t& j,
                                 int64_t& layer_idx, int64_t& kv) {
    kv = run & 1;
    const int64_t m = run >> 1;
    layer_idx = m % nL;
    j = m / nL;
}

__aicore__ inline void CopySpan(
    __gm__ uint16_t* dst, __gm__ uint16_t* src, int64_t count,
    const AscendC::LocalTensor<uint16_t>& tile0,
    const AscendC::LocalTensor<uint16_t>& tile1, event_t mte2_to_mte3_0,
    event_t mte2_to_mte3_1, event_t mte3_to_mte2_0,
    event_t mte3_to_mte2_1, int64_t& tile_serial, bool& tile0_pending,
    bool& tile1_pending) {
    if ((count % kCopyAlignmentElements) != 0) {
        for (int64_t i = 0; i < count; ++i) {
            dst[i] = src[i];
        }
        return;
    }

    AscendC::GlobalTensor<uint16_t> src_global;
    AscendC::GlobalTensor<uint16_t> dst_global;
    src_global.SetGlobalBuffer(src, count);
    dst_global.SetGlobalBuffer(dst, count);
    for (int64_t offset = 0; offset < count; offset += kTileElements) {
        const uint32_t tile_elements = static_cast<uint32_t>(
            (count - offset < kTileElements) ? count - offset : kTileElements);
        const bool use_tile0 = (tile_serial++ & 1) == 0;
        if (use_tile0) {
            if (tile0_pending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(
                    mte3_to_mte2_0);
            }
            AscendC::DataCopy(tile0, src_global[offset], tile_elements);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_0);
            AscendC::DataCopy(dst_global[offset], tile0, tile_elements);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_0);
            tile0_pending = true;
        } else {
            if (tile1_pending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(
                    mte3_to_mte2_1);
            }
            AscendC::DataCopy(tile1, src_global[offset], tile_elements);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_1);
            AscendC::DataCopy(dst_global[offset], tile1, tile_elements);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_1);
            tile1_pending = true;
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void licht_scatter_npu_kernel(
    GM_ADDR staging_gm, GM_ADDR idx_gm, GM_ADDR layer_ptrs_gm, int64_t nb,
    int64_t nL, int64_t dim, int64_t NBLK, int64_t P,
    int64_t launch_blocks) {
    auto staging = reinterpret_cast<__gm__ uint16_t*>(staging_gm);
    auto idx = reinterpret_cast<__gm__ int64_t*>(idx_gm);
    auto layer_ptrs = reinterpret_cast<__gm__ uint64_t*>(layer_ptrs_gm);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buffer0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buffer1;
    pipe.InitBuffer(tile_buffer0, kTileElements * sizeof(uint16_t));
    pipe.InitBuffer(tile_buffer1, kTileElements * sizeof(uint16_t));
    auto tile0 = tile_buffer0.Get<uint16_t>();
    auto tile1 = tile_buffer1.Get<uint16_t>();
    const event_t mte2_to_mte3_0 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    const event_t mte2_to_mte3_1 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    const event_t mte3_to_mte2_0 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    const event_t mte3_to_mte2_1 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    int64_t tile_serial = 0;
    bool tile0_pending = false;
    bool tile1_pending = false;

    const int64_t total_runs = nb * nL * 2;
    (void)launch_blocks;
    for (int64_t run = 0; run < total_runs; ++run) {
        int64_t j = 0;
        int64_t layer_idx = 0;
        int64_t kv = 0;
        DecodeRun(run, nL, j, layer_idx, kv);

        const int64_t dst_blk = idx[j];
        auto layer = reinterpret_cast<__gm__ uint16_t*>(
            layer_ptrs[layer_idx]);
        const int64_t src_off =
            ((j * nL + layer_idx) * 2 + kv) * P;
        const int64_t dst_base = (dim == 1)
            ? ((kv * NBLK + dst_blk) * P)
            : ((dst_blk * 2 + kv) * P);

        CopySpan(layer + dst_base, staging + src_off, P, tile0, tile1,
                 mte2_to_mte3_0, mte2_to_mte3_1, mte3_to_mte2_0,
                 mte3_to_mte2_1, tile_serial, tile0_pending, tile1_pending);
    }
    if (tile0_pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_0);
    }
    if (tile1_pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_1);
    }
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_0);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_1);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_0);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_1);
}

extern "C" __global__ __aicore__ void licht_gather_npu_kernel(
    GM_ADDR staging_gm, GM_ADDR idx_gm, GM_ADDR layer_ptrs_gm, int64_t nb,
    int64_t nL, int64_t dim, int64_t NBLK, int64_t P,
    int64_t launch_blocks) {
    auto staging = reinterpret_cast<__gm__ uint16_t*>(staging_gm);
    auto idx = reinterpret_cast<__gm__ int64_t*>(idx_gm);
    auto layer_ptrs = reinterpret_cast<__gm__ uint64_t*>(layer_ptrs_gm);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buffer0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buffer1;
    pipe.InitBuffer(tile_buffer0, kTileElements * sizeof(uint16_t));
    pipe.InitBuffer(tile_buffer1, kTileElements * sizeof(uint16_t));
    auto tile0 = tile_buffer0.Get<uint16_t>();
    auto tile1 = tile_buffer1.Get<uint16_t>();
    const event_t mte2_to_mte3_0 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    const event_t mte2_to_mte3_1 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    const event_t mte3_to_mte2_0 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    const event_t mte3_to_mte2_1 = static_cast<event_t>(
        pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    int64_t tile_serial = 0;
    bool tile0_pending = false;
    bool tile1_pending = false;

    const int64_t total_runs = nb * nL * 2;
    (void)launch_blocks;
    for (int64_t run = 0; run < total_runs; ++run) {
        int64_t j = 0;
        int64_t layer_idx = 0;
        int64_t kv = 0;
        DecodeRun(run, nL, j, layer_idx, kv);

        const int64_t src_blk = idx[j];
        auto layer = reinterpret_cast<__gm__ uint16_t*>(
            layer_ptrs[layer_idx]);
        const int64_t src_base = (dim == 1)
            ? ((kv * NBLK + src_blk) * P)
            : ((src_blk * 2 + kv) * P);
        const int64_t dst_off =
            ((j * nL + layer_idx) * 2 + kv) * P;

        CopySpan(staging + dst_off, layer + src_base, P, tile0, tile1,
                 mte2_to_mte3_0, mte2_to_mte3_1, mte3_to_mte2_0,
                 mte3_to_mte2_1, tile_serial, tile0_pending, tile1_pending);
    }
    if (tile0_pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_0);
    }
    if (tile1_pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_1);
    }
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_0);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(mte2_to_mte3_1);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_0);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(mte3_to_mte2_1);
}
