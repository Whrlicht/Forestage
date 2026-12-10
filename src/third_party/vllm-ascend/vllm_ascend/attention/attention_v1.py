#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import logging
import os
import time
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch_npu
from vllm.attention.backends.abstract import (AttentionBackend, AttentionImpl,
                                              AttentionLayer, AttentionType)
from vllm.attention.backends.utils import CommonAttentionState
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (get_kv_transfer_group,
                                          has_kv_transfer_group,
                                          is_v1_kv_transfer_group)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.utils import cdiv, direct_register_custom_op
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.ops.attention import vanilla_chunked_prefill
from vllm_ascend.utils import (ACL_FORMAT_FRACTAL_NZ, aligned_16, is_310p,
                               nd_to_nz_2d, nd_to_nz_spec)


logger = logging.getLogger(__name__)


_FIA_CAUSAL_MASKS: dict[torch.device, torch.Tensor] = {}
_LICHT_CUSTOM_OP_LOGGED = False


def _licht_attention_profile_start() -> float | None:
    if os.environ.get("LICHT_ATTENTION_PROFILE") != "1":
        return None
    torch.npu.synchronize()
    return time.perf_counter()


def _licht_attention_profile_end(start: float | None, path: str,
                                 query_lens: List[int],
                                 context_lens: List[int]) -> None:
    trace_path = os.environ.get("LICHT_ATTENTION_TRACE")
    if start is None and not trace_path:
        return
    # Trace-only mode records dispatch metadata without serializing the NPU
    # stream.  Synchronization is needed only for an explicit elapsed-time
    # profile, where ``start`` is non-null.
    if start is not None:
        torch.npu.synchronize()
    elapsed_ms = ((time.perf_counter() - start) * 1000.0
                  if start is not None else None)
    record = {
        "path": path,
        "batch": len(query_lens),
        "qsum": sum(query_lens),
        "qmax": max(query_lens, default=0),
        "ctxmax": max(context_lens, default=0),
        "prefix_aligned_128": all((kv - q) >= 0 and (kv - q) % 128 == 0
                                    for q, kv in zip(query_lens, context_lens)),
        "elapsed_ms": elapsed_ms,
        "timestamp": time.time(),
    }
    if trace_path:
        os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
        with open(trace_path, "a") as f:
            import json
            f.write(json.dumps(record) + "\n")
    if start is not None:
        print("LICHT-ATTN-PROFILE path=%s batch=%d qsum=%d qmax=%d "
              "ctxmax=%d elapsed_ms=%.3f" %
              (path, len(query_lens), sum(query_lens), max(query_lens),
               max(context_lens), elapsed_ms), flush=True)


def _get_fia_causal_mask(device: torch.device) -> torch.Tensor:
    mask = _FIA_CAUSAL_MASKS.get(device)
    if mask is None:
        mask = torch.triu(torch.ones((2048, 2048),
                                     dtype=torch.bool,
                                     device=device),
                          diagonal=1)
        _FIA_CAUSAL_MASKS[device] = mask
    return mask


def wait_for_kv_layer_from_connector(layer_name: str):
    if os.environ.get("LICHT_CONNECTOR_BYPASS_HOOKS") == "1":
        return
    started = time.perf_counter()
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        return
    # TODO: assert ascendMetadata
    connector.wait_for_layer_load(layer_name)
    if os.environ.get("LICHT_CONNECTOR_HOOK_PROFILE") == "1":
        print("LICHT-CONNECTOR-HOOK layer=%s wait_ms=%.3f" %
              (layer_name, (time.perf_counter() - started) * 1000.0),
              flush=True)


def maybe_save_kv_layer_to_connector(
    layer_name: str,
    kv_cache_layer: List[torch.Tensor],
):
    if os.environ.get("LICHT_CONNECTOR_BYPASS_HOOKS") == "1":
        return
    started = time.perf_counter()
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        return
    # TODO: assert ascendMetadata
    connector.save_kv_layer(layer_name, kv_cache_layer, attn_metadata)
    if os.environ.get("LICHT_CONNECTOR_HOOK_PROFILE") == "1":
        print("LICHT-CONNECTOR-HOOK layer=%s save_ms=%.3f" %
              (layer_name, (time.perf_counter() - started) * 1000.0),
              flush=True)


class AscendAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_name() -> str:
        return "ASCEND"

    @staticmethod
    def get_impl_cls() -> Type["AscendAttentionBackendImpl"]:
        return AscendAttentionBackendImpl

    @staticmethod
    def get_metadata_cls() -> Type["AscendMetadata"]:
        return AscendMetadata

    @staticmethod
    def get_state_cls() -> Type["CommonAttentionState"]:
        return CommonAttentionState

    @staticmethod
    def get_builder_cls() -> type["AscendAttentionMetadataBuilder"]:
        return AscendAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        if is_310p():
            return (2, num_blocks, num_kv_heads * head_size // 16, block_size,
                    16)
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_bsh_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads * head_size)

    @staticmethod
    def swap_blocks(
        src_kv_cache: List[torch.Tensor],
        dst_kv_cache: List[torch.Tensor],
        src_to_dst: torch.Tensor,
    ) -> None:
        src_key_cache, src_value_cache = src_kv_cache[0], src_kv_cache[1]
        dst_key_cache, dst_value_cache = dst_kv_cache[0], dst_kv_cache[1]
        src_indices = src_to_dst[:, 0]
        dst_indices = src_to_dst[:, 1]

        dst_key_cache[dst_indices] = src_key_cache[src_indices].to(
            dst_key_cache.device)
        dst_value_cache[dst_indices] = src_value_cache[src_indices].to(
            dst_key_cache.device)

    @staticmethod
    def copy_blocks(
        kv_caches: List[torch.Tensor],
        src_to_dists: torch.Tensor,
    ) -> None:
        src_indices = src_to_dists[:, 0]
        dst_indices = src_to_dists[:, 1]

        for kv_cache in kv_caches:
            key_caches = kv_cache[0]
            value_caches = kv_cache[1]
            key_caches[dst_indices] = key_caches[src_indices]
            value_caches[dst_indices] = value_caches[src_indices]

    @staticmethod
    def get_supported_block_size() -> list[int]:
        return [64]


class AscendAttentionState(Enum):
    PrefillNoCache = 0
    PrefillCacheHit = 1
    DecodeOnly = 2
    ChunkedPrefill = 3
    SpecDecoding = 4


@dataclass
class AscendMetadata:

    # **************************** Basic Properties ************************** #
    attn_mask: Optional[torch.Tensor] = None
    # Current state of this attention run.
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill

    # Number of tokens excluding padding.
    num_actual_tokens: int = 0

    # The sequence length per sequence. Sequence length means the computed
    # tokens + new tokens (is None if it is a decoding).
    # (batch_size,)
    seq_lens: torch.Tensor = None

    query_start_loc: torch.Tensor = None
    query_lens: torch.Tensor = None
    # Maximum query length in the batch (None for decoding).
    max_query_len: Optional[int] = None

    # ********************** KV Cache Related Properties ********************* #
    # Block addresses per sequence (Seq id -> list of physical block).
    # (batch_size, max_blocks_per_seq)
    block_tables: torch.Tensor = None
    prefix_block_tables_128: Optional[torch.Tensor] = None

    # The indices of the token slots that input tokens will be stored into.
    # E.g., if `slot_mapping` is [35, 2, 17] and the block size is 16, the
    # three tokens are stored in the 3rd slot in block 2, 2nd slot in block 0,
    # and 1st slot in block 1, respectively.
    # (num_tokens,)
    slot_mapping: torch.Tensor = None

    # *************************** Other Properties *************************** #
    enable_dbo_across_dp: bool = False
    is_only_prefill: bool = False


class AscendAttentionMetadataBuilder:
    reorder_batch_threshold: ClassVar[int] = 1

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.device = device
        self.max_num_blocks_per_req = cdiv(
            self.model_config.max_model_len,
            AscendAttentionBackend.get_supported_block_size()[0])

    def reorder_batch(self, input_batch,
                      scheduler_output: "SchedulerOutput") -> bool:
        return False

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        model: nn.Module,
    ):
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[:
                                                                       num_reqs
                                                                       + 1]
        block_table = common_attn_metadata.block_table_tensor
        query_lens = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        seq_lens = common_attn_metadata.seq_lens_cpu[:num_reqs]
        slot_mapping = common_attn_metadata.slot_mapping_cpu[:
                                                             num_actual_tokens].to(
                                                                 self.device,
                                                                 non_blocking=
                                                                 True)
        attn_mask = common_attn_metadata.attn_mask
        attn_state = common_attn_metadata.attn_state
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[:
                                                                       num_reqs
                                                                       + 1]
        query_start_loc = query_start_loc_cpu.to(self.device,
                                                 non_blocking=True)

        if is_310p():
            if attn_state == AscendAttentionState.PrefillNoCache:
                mask_nz = nd_to_nz_2d(attn_mask)
                attn_mask = torch_npu.npu_format_cast(mask_nz.contiguous(),
                                                      ACL_FORMAT_FRACTAL_NZ)
            elif attn_state == AscendAttentionState.ChunkedPrefill:
                mask_nz = nd_to_nz_spec(attn_mask)
                attn_mask = torch_npu.npu_format_cast(mask_nz.contiguous(),
                                                      ACL_FORMAT_FRACTAL_NZ)

        attn_metadata = AscendMetadata(
            num_actual_tokens=num_actual_tokens,
            block_tables=block_table,
            prefix_block_tables_128=(
                block_table[:, ::2] // 2
                if os.environ.get("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN") ==
                "flash_prefix_v2" else None),
            query_start_loc=query_start_loc,
            query_lens=query_lens,
            seq_lens=seq_lens,
            max_query_len=common_attn_metadata.max_query_len,
            slot_mapping=slot_mapping,
            attn_mask=attn_mask,
            attn_state=attn_state,
            enable_dbo_across_dp=common_attn_metadata.enable_dbo_across_dp,
            is_only_prefill=common_attn_metadata.is_only_prefill)
        return attn_metadata


class AscendAttentionBackendImpl(AttentionImpl):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[List[float]],
        sliding_window: Optional[int],
        kv_cache_dtype: str,
        logits_soft_cap: Optional[float],
        attn_type: str,
        kv_sharing_target_layer_name: Optional[str],
        **kwargs,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.hidden_size = self.num_heads * self.head_size
        self.kv_cache_dtype = kv_cache_dtype
        self.sliding_window = sliding_window
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes,
                                        dtype=torch.float32,
                                        device="npu")
        self.alibi_slopes = alibi_slopes
        self.attn_type = attn_type

        assert self.num_heads % self.num_kv_heads == 0
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.key_cache = None
        self.value_cache = None

    def _forward_prefill_no_cache(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: Optional[torch.Tensor] = None,
        num_tokens=0,
    ) -> torch.Tensor:
        assert attn_metadata is not None
        assert attn_metadata.attn_mask is not None

        mask = attn_metadata.attn_mask

        if is_310p():
            # align q k v output tensors
            query = aligned_16(query)
            key = aligned_16(key)
            value = aligned_16(value)
            output = aligned_16(output)
            # do reformat in case of broadcasted tensors
            mask = mask.repeat(attn_metadata.seq_lens.size(0), 1, 1, 1)
            mask = torch_npu.npu_format_cast(mask.contiguous(),
                                             ACL_FORMAT_FRACTAL_NZ)

        if os.environ.get("LICHT_NPU_PREFILL_FUSION_ATTN", "0") == "1" \
                and not is_310p():
            # Diagnostic eager-prefill path.  npu_fusion_attention uses the
            # packed TND layout and expects cumulative sequence lengths.
            # Keep the caller-owned output buffer unchanged so the rest of
            # the vLLM attention path retains its normal in-place semantics.
            seq_lens = [int(x) for x in attn_metadata.seq_lens.tolist()]
            cumulative_seq_lens = []
            total_tokens = 0
            for seq_len in seq_lens:
                total_tokens += seq_len
                cumulative_seq_lens.append(total_tokens)
            # The varlen kernel only accepts the canonical 2048x2048
            # compressed causal mask for sparse_mode=2; the legacy backend's
            # mask may be a dynamically sliced or formatted view.
            fusion_mask = _get_fia_causal_mask(query.device)
            fusion_output = torch_npu.npu_fusion_attention(
                query[:total_tokens],
                key[:total_tokens],
                value[:total_tokens],
                head_num=self.num_heads,
                input_layout="TND",
                atten_mask=fusion_mask,
                scale=self.scale,
                keep_prob=1.0,
                actual_seq_qlen=cumulative_seq_lens,
                actual_seq_kvlen=cumulative_seq_lens,
                sparse_mode=2,
            )[0]
            output[:total_tokens].copy_(fusion_output)
        elif os.environ.get("LICHT_NPU_PREFILL_ATTN_V2", "0") == "1" \
                and not is_310p():
            torch_npu.atb._npu_flash_attention_v2(
                query,
                key,
                value,
                [int(x) for x in attn_metadata.seq_lens.tolist()],
                mask=mask,
                kernel_type=0,
                mask_type=1,
                scale_value=self.scale,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                out=output)
        else:
            torch_npu._npu_flash_attention(query=query,
                                           key=key,
                                           value=value,
                                           mask=mask,
                                           seq_len=attn_metadata.seq_lens,
                                           scale_value=self.scale,
                                           num_heads=self.num_heads,
                                           num_kv_heads=self.num_kv_heads,
                                           out=output)
        assert output is not None
        return output[:num_tokens, :, :]

    def _forward_prefill_cache_hit(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert attn_metadata is not None
        assert attn_metadata.attn_mask is not None

        compress_mask = attn_metadata.attn_mask
        batch_size = attn_metadata.query_lens.shape[0]
        block_table = attn_metadata.block_tables[:batch_size, :]
        key_cache = self.key_cache
        value_cache = self.value_cache

        query_lens = [int(x) for x in attn_metadata.query_lens.tolist()]
        context_lens = [int(x) for x in attn_metadata.seq_lens.tolist()]
        profile_start = _licht_attention_profile_start()
        # Keep the scheduler in PrefillCacheHit for nochunk runs while using
        # Prefix V2 as the attention implementation. This is the production
        # A/B switch; forcing ChunkedPrefill would change admission behavior.
        prefix_lens = [kv - q for q, kv in zip(query_lens, context_lens)]
        if (os.environ.get("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN") ==
                "flash_prefix_v2" and not is_310p()
                and all(p >= 0 and p % 128 == 0 for p in prefix_lens)):
            key_cache_128 = self.key_cache.view(
                -1, 128, self.num_kv_heads, self.head_size)
            value_cache_128 = self.value_cache.view(
                -1, 128, self.num_kv_heads, self.head_size)
            result = torch_npu.atb._npu_flash_attention_prefix_v2(
                query, key_cache_128, value_cache_128,
                attn_metadata.prefix_block_tables_128[:batch_size],
                compress_mask, query_lens, context_lens, kernel_type=1,
                mask_type=3, num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads, scale_value=self.scale, out=output)
            _licht_attention_profile_end(profile_start, "PrefixV2CacheHit",
                                          query_lens, context_lens)
            return result
        torch_npu._npu_flash_attention_qlens(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            mask=compress_mask,
            seq_len=attn_metadata.query_lens,
            context_lens=attn_metadata.seq_lens,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale_value=self.scale,
            out=output)
        _licht_attention_profile_end(profile_start, "PrefillCacheHit",
                                      query_lens, context_lens)
        return output

    def _forward_decode_only(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if is_310p():
            # seq_lens_tensor needs to be transferred to the device for 310P.
            attn_metadata.seq_lens = \
                attn_metadata.seq_lens.to(device=query.device)
        if self.sliding_window is not None:
            batch_size = attn_metadata.seq_lens.shape[0]
            block_size = 128
            query = query.view(batch_size, 1, self.num_heads * self.head_size)
            key = self.key_cache
            value = self.value_cache
            if self.key_cache is not None and self.value_cache is not None:
                block_size = self.key_cache.shape[1]
                key = self.key_cache.flatten(2, 3).contiguous()
                value = self.value_cache.flatten(2, 3).contiguous()

            output, _ = torch_npu.npu_fused_infer_attention_score(
                query,
                key,
                value,
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="BSH",
                block_size=block_size,
                pre_tokens=self.sliding_window,
                scale=self.scale,
                block_table=attn_metadata.block_tables,
                actual_seq_lengths=[1] * len(attn_metadata.seq_lens),
                actual_seq_lengths_kv=attn_metadata.seq_lens)

            output = output.view(batch_size, self.num_heads, self.head_size)
        else:
            torch_npu._npu_paged_attention(
                query=query,
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                scale_value=self.scale,
                block_table=attn_metadata.block_tables,
                context_lens=attn_metadata.seq_lens,
                out=output)
        return output

    def _forward_v1_style(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Use chunked prefill for head size 192 scenario, like deepseek
        # paged_attention_splitfuse maybe crash at such scenario.
        # TODO: vanilla path will be removed after the kernel support
        # head_size 192 scenario.
        if self.head_size == 192:
            cu_seqlen_q = [0] + attn_metadata.query_lens.tolist()
            cu_seqlen_k = [0] + attn_metadata.seq_lens.tolist()
            cu_seqlen_q = torch.tensor(cu_seqlen_q, device=query.device)
            cu_seqlen_k = torch.tensor(cu_seqlen_k, device=query.device)
            cu_seqlen_q = torch.cumsum(cu_seqlen_q, dim=0)
            cu_seqlen_k = torch.cumsum(cu_seqlen_k, dim=0)
            max_seqlen_q = torch.max(attn_metadata.query_lens)
            max_seqlen_k = torch.max(attn_metadata.seq_lens)
            vanilla_chunked_prefill(output, query, self.key_cache,
                                    self.value_cache,
                                    attn_metadata.block_tables, cu_seqlen_q,
                                    cu_seqlen_k, max_seqlen_q, max_seqlen_k,
                                    self.scale, None, True)
            return output

        if (os.environ.get("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN") ==
                "flash_prefix_v2" and not is_310p()):
            query_lens = [int(x) for x in attn_metadata.query_lens.tolist()]
            context_lens = [int(x) for x in attn_metadata.seq_lens.tolist()]
            prefix_lens = [
                kv_len - q_len
                for q_len, kv_len in zip(query_lens, context_lens)
            ]
            if (os.environ.get("LICHT_FORCE_FIA_PREFIX") != "1"
                    and all(prefix_len >= 0 and prefix_len % 128 == 0
                            for prefix_len in prefix_lens)):
                # vLLM allocates physical 128-token pages for prefix caching,
                # while the existing Ascend backend exposes each page as two
                # adjacent 64-token kernel blocks. Prefix-v2 requires the
                # original 128-token view and physical page IDs.
                key_cache = self.key_cache.view(
                    -1, 128, self.num_kv_heads, self.head_size)
                value_cache = self.value_cache.view(
                    -1, 128, self.num_kv_heads, self.head_size)
                block_table = attn_metadata.prefix_block_tables_128[
                    :len(query_lens), :]
                profile_start = _licht_attention_profile_start()
                if os.environ.get("LICHT_USE_PREFIX_ENCODER") == "1":
                    result = torch_npu.atb.npu_self_attention_prefix_encoder(
                        query, key_cache, value_cache, block_table,
                        query_lens, context_lens, self.num_heads, self.scale,
                        self.num_kv_heads, mask_type="mask_type_causal_mask",
                        output=output)
                    profile_path = "PrefixEncoder"
                else:
                    result = torch_npu.atb._npu_flash_attention_prefix_v2(
                    query,
                    key_cache,
                    value_cache,
                    block_table,
                    attn_metadata.attn_mask,
                    query_lens,
                    context_lens,
                    kernel_type=1,
                    mask_type=3,
                    num_kv_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                    scale_value=self.scale,
                    out=output)
                    profile_path = "PrefixV2"
                _licht_attention_profile_end(profile_start, profile_path,
                                              query_lens, context_lens)
                return result

            # FusedInferAttentionScore's paged prompt path supports arbitrary
            # prefix lengths with a fixed compressed causal mask. It consumes
            # a padded batch, while vLLM supplies packed variable-length Q.
            batch_size = len(query_lens)
            max_query_len = max(query_lens)
            if batch_size == 1:
                padded_query = query.view(1, query_lens[0], self.num_heads,
                                          self.head_size)
            else:
                padded_query = query.new_zeros(
                    (batch_size, max_query_len, self.num_heads,
                     self.head_size))
                start = 0
                for batch_idx, query_len in enumerate(query_lens):
                    padded_query[batch_idx, :query_len].copy_(
                        query[start:start + query_len])
                    start += query_len
            key_cache = self.key_cache.view(
                -1, 128, self.num_kv_heads * self.head_size)
            value_cache = self.value_cache.view(
                -1, 128, self.num_kv_heads * self.head_size)
            block_table = attn_metadata.prefix_block_tables_128[
                :batch_size, :]
            profile_start = _licht_attention_profile_start()
            fia_output, _ = torch_npu.npu_fused_infer_attention_score(
                padded_query,
                key_cache,
                value_cache,
                atten_mask=_get_fia_causal_mask(query.device),
                actual_seq_lengths=query_lens,
                actual_seq_lengths_kv=context_lens,
                block_table=block_table,
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="BSND",
                scale=self.scale,
                sparse_mode=3,
                inner_precise=0,
                block_size=128)
            _licht_attention_profile_end(profile_start, "FIA", query_lens,
                                          context_lens)
            if batch_size == 1:
                return fia_output.view_as(query)
            return torch.cat([
                fia_output[batch_idx, :query_len]
                for batch_idx, query_len in enumerate(query_lens)
            ])

        # Use paged attention.
        assert attn_metadata is not None
        assert attn_metadata.attn_mask is not None

        if is_310p():
            # Do reformat in case of broadcasted tensors.
            attn_metadata.attn_mask = \
                torch_npu.npu_format_cast(attn_metadata.attn_mask.contiguous(),
                                          ACL_FORMAT_FRACTAL_NZ)
            attn_metadata.seq_lens = \
                attn_metadata.seq_lens.to(device=query.device)

        torch_npu._npu_paged_attention_splitfuse(
            query=query,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            mask=attn_metadata.attn_mask,
            block_table=attn_metadata.block_tables,
            seq_len=attn_metadata.query_lens,
            context_lens=attn_metadata.seq_lens,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale_value=self.scale,
            out=output)
        return output

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: Optional[torch.Tensor] = None,
        trace_flag: bool = True,
    ) -> torch.Tensor:
        """Forward pass with Ascend attention.
        Args:
            query: shape = [batch_size, seq_len, num_heads * head_size]
            key: shape = [batch_size, seq_len, num_kv_heads * head_size]
            value: shape = [batch_size, seq_len, num_kv_heads * head_size]
            kv_cache: shape = [key_cache, value_cache]
                      key_cache = [num_blocks, block_size,
                                   num_kv_heads, head_size]
                      value_cache = [num_blocks, block_size,
                                     num_kv_heads, head_size]
            attn_metadata: Metadata for attention.
        Returns:
            shape = [batch_size * seq_len, num_heads, head_size]
        """
        num_tokens = query.shape[0]
        profile_first_layer = (
            os.environ.get("LICHT_ASCEND_ATTN_DETAIL_PROFILE") == "1"
            and os.environ.get("CONTINUUM_INSTANCE_TAG", "").startswith(
                "prefill_")
            and layer.layer_name.endswith("layers.0.self_attn.attn")
            and attn_metadata is not None and not trace_flag)
        detail_times = None
        if profile_first_layer:
            torch.npu.synchronize()
            detail_times = [time.perf_counter()]
        use_kv_cache_int8 = len(
            kv_cache) > 0 and kv_cache[0].dtype == torch.int8
        if output is None:
            output = torch.empty(num_tokens,
                                 self.num_heads,
                                 self.head_size,
                                 dtype=query.dtype,
                                 device=query.device)
        ori_output = output
        if trace_flag:
            torch.ops.vllm.unified_ascend_attention_with_output(
                query=query,
                key=key,
                value=value,
                output=output,
                layer_name=layer.layer_name)

        elif hasattr(layer, 'quant_method') and use_kv_cache_int8:
            output = layer.quant_method.apply(layer, query, key, value,
                                              kv_cache, attn_metadata,
                                              self.attn_type, self.scale,
                                              output)

        else:
            if attn_metadata is None:
                return output.view(num_tokens, self.hidden_size)
            if (os.environ.get("LICHT_ATTN_PATH_LOG") == "1"
                    and not getattr(self, "_licht_path_logged", False)):
                self._licht_path_logged = True
                logger.info(
                    "LICHT-ATTN-PATH layer=%s tokens=%d state=%s "
                    "query_lens=%s seq_lens=%s mask_shape=%s "
                    "slots=%d only_prefill=%s",
                    layer.layer_name, num_tokens, attn_metadata.attn_state,
                    attn_metadata.query_lens.tolist(),
                    attn_metadata.seq_lens.tolist(),
                    (tuple(attn_metadata.attn_mask.shape)
                     if attn_metadata.attn_mask is not None else None),
                    attn_metadata.slot_mapping.numel(),
                    attn_metadata.is_only_prefill)
            num_actual_tokens = attn_metadata.num_actual_tokens
            debug_attention_shapes = (
                os.environ.get("LICHT_DEBUG_ATTENTION_SHAPES") == "1")
            if debug_attention_shapes:
                # Python-side shape inspection must not run while Ascend is
                # capturing an ACL graph.  Tensor metadata access and logging
                # can otherwise perturb graph capture on some torch_npu builds.
                try:
                    debug_attention_shapes = not torch.npu.is_current_stream_capturing(
                    )
                except AttributeError:
                    pass
            if debug_attention_shapes:
                block_size = AscendAttentionBackend.get_supported_block_size()[0]
                query_tokens = query.shape[0]
                slot_tokens = (attn_metadata.slot_mapping.numel()
                               if attn_metadata.slot_mapping is not None else -1)
                query_len_sum = (int(attn_metadata.query_lens.sum().item())
                                 if attn_metadata.query_lens is not None else -1)
                max_seq_len = (int(attn_metadata.seq_lens.max().item())
                               if attn_metadata.seq_lens is not None
                               and attn_metadata.seq_lens.numel() else 0)
                block_capacity = (attn_metadata.block_tables.shape[1] *
                                  block_size
                                  if attn_metadata.block_tables is not None
                                  and attn_metadata.block_tables.ndim >= 2 else -1)
                logger.warning(
                    "LICHT-ATTN-SHAPES layer=%s state=%s query=%s key=%s "
                    "value=%s output=%s actual=%d query_lens=%s "
                    "query_len_sum=%d slots=%d seq_lens=%s blocks=%s "
                    "block_size=%d block_capacity=%d prefix128=%s",
                    layer.layer_name, attn_metadata.attn_state,
                    tuple(query.shape), tuple(key.shape), tuple(value.shape),
                    tuple(output.shape), num_actual_tokens,
                    attn_metadata.query_lens.tolist(), query_len_sum,
                    slot_tokens, attn_metadata.seq_lens.tolist(),
                    (tuple(attn_metadata.block_tables.shape)
                     if attn_metadata.block_tables is not None else None),
                    block_size, block_capacity,
                    (tuple(attn_metadata.prefix_block_tables_128.shape)
                     if attn_metadata.prefix_block_tables_128 is not None
                     else None))
                if (os.environ.get("LICHT_DEBUG_ATTENTION_STATE") == "1"
                        and layer.layer_name.endswith("layers.0.self_attn.attn")):
                    try:
                        stream = torch.npu.current_stream()
                        block_table = attn_metadata.block_tables
                        mem_free, mem_total = torch.npu.mem_get_info()
                        mem_alloc = torch.npu.memory_stats()[
                            "allocated_bytes.all.current"]
                        logger.warning(
                            "LICHT-ATTN-STATE layer=%s stream=%s stream_id=%s "
                            "query_ptr=%d key_ptr=%d value_ptr=%d output_ptr=%d "
                            "block_ptr=%d block_min=%s block_max=%s slot_ptr=%d "
                            "mem_free=%d mem_total=%d mem_alloc=%d",
                            layer.layer_name, stream, getattr(stream, "stream_id", None),
                            query.data_ptr(), key.data_ptr(), value.data_ptr(),
                            output.data_ptr(),
                            block_table.data_ptr() if block_table is not None else 0,
                            int(block_table.min().item()) if block_table is not None else None,
                            int(block_table.max().item()) if block_table is not None else None,
                            attn_metadata.slot_mapping.data_ptr()
                            if attn_metadata.slot_mapping is not None else 0,
                            mem_free, mem_total, mem_alloc)
                    except Exception as exc:
                        logger.warning("LICHT-ATTN-STATE probe failed: %s", exc)
                assert query_tokens >= num_actual_tokens, (
                    f"query rows {query_tokens} < actual tokens "
                    f"{num_actual_tokens}")
                assert slot_tokens == num_actual_tokens, (
                    f"slot_mapping entries {slot_tokens} != actual tokens "
                    f"{num_actual_tokens}")
                assert query_len_sum == num_actual_tokens, (
                    f"query_lens sum {query_len_sum} != actual tokens "
                    f"{num_actual_tokens}")
                assert max_seq_len <= block_capacity, (
                    f"sequence length {max_seq_len} exceeds block capacity "
                    f"{block_capacity}")
            assert layer._k_scale_float == 1.0 and layer._v_scale_float == 1.0
            attn_type = self.attn_type
            if attn_type != AttentionType.DECODER:
                raise NotImplementedError("Encoder self-attention and "
                                          "encoder/decoder cross-attention "
                                          "are not implemented for "
                                          "PallasAttentionBackendImpl")
            # View q k v to BSH.
            query = query.view(-1, self.num_heads, self.head_size)
            key = key.view(-1, self.num_kv_heads, self.head_size)
            value = value.view(-1, self.num_kv_heads, self.head_size)
            # TODO: Remove this contiguous in the future.
            value = value.contiguous()

            if len(kv_cache) > 1:
                if self.key_cache is None:
                    self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
                if (os.environ.get("LICHT_DEBUG_ATTENTION_STATE") == "1"
                        and layer.layer_name.endswith("layers.0.self_attn.attn")):
                    logger.warning(
                        "LICHT-KV-VIEW layer=%s key_ptr=%d value_ptr=%d "
                        "key_shape=%s value_shape=%s key_stride=%s "
                        "value_stride=%s cache_key_ptr=%d cache_value_ptr=%d",
                        layer.layer_name, kv_cache[0].data_ptr(),
                        kv_cache[1].data_ptr(), tuple(kv_cache[0].shape),
                        tuple(kv_cache[1].shape), tuple(kv_cache[0].stride()),
                        tuple(kv_cache[1].stride()), self.key_cache.data_ptr(),
                        self.value_cache.data_ptr())
                slots = attn_metadata.slot_mapping
                torch_npu._npu_reshape_and_cache(
                    key=key[:num_actual_tokens],
                    value=value[:num_actual_tokens],
                    key_cache=self.key_cache,
                    value_cache=self.value_cache,
                    slot_indices=slots)
            if detail_times is not None:
                torch.npu.synchronize()
                detail_times.append(time.perf_counter())

            # V0-Style scheduler situation.
            if attn_metadata.attn_state == AscendAttentionState.PrefillNoCache:
                output = self._forward_prefill_no_cache(
                    query, key, value, attn_metadata, output, num_tokens)
            elif attn_metadata.attn_state == \
                AscendAttentionState.PrefillCacheHit:
                if os.environ.get("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN") == "flash_prefix_v2":
                    output = self._forward_v1_style(query, attn_metadata,
                                                    output)
                else:
                    output = self._forward_prefill_cache_hit(
                        query, attn_metadata, output)
            elif attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                output = self._forward_decode_only(query, attn_metadata,
                                                   output)
            # Normal V1 situation.
            else:
                output = self._forward_v1_style(query, attn_metadata, output)
            if detail_times is not None:
                torch.npu.synchronize()
                detail_times.append(time.perf_counter())

        # to make in-place change to the output tensor
        if hasattr(layer, 'quant_method') and use_kv_cache_int8:
            output = output.view(num_tokens, self.num_heads, self.head_size)
        # Graph execution may provide a statically padded output buffer while
        # an attention fallback returns only packed, real-token rows (for
        # example, 10 tokens dispatched through the 16-token graph). Preserve
        # the graph-sized buffer and only update rows produced by the kernel.
        output_rows = min(num_tokens, output.shape[0])
        ori_output[:output_rows, :, :] = output[:output_rows, :, :]
        if detail_times is not None:
            torch.npu.synchronize()
            detail_times.append(time.perf_counter())
            logger.info(
                "LICHT-ASCEND-ATTN-DETAIL tokens=%d state=%s "
                "reshape_ms=%.2f kernel_ms=%.2f output_copy_ms=%.2f",
                num_tokens, attn_metadata.attn_state,
                (detail_times[1] - detail_times[0]) * 1000.0,
                (detail_times[2] - detail_times[1]) * 1000.0,
                (detail_times[3] - detail_times[2]) * 1000.0)
        return ori_output.view(num_tokens, self.hidden_size)


def unified_ascend_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    global _LICHT_CUSTOM_OP_LOGGED
    wait_for_kv_layer_from_connector(layer_name)
    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata[layer_name]
    if (os.environ.get("LICHT_ATTN_PATH_LOG") == "1"
            and attn_metadata is not None and not _LICHT_CUSTOM_OP_LOGGED):
        _LICHT_CUSTOM_OP_LOGGED = True
        print(
            "LICHT-ATTN-CUSTOM-PATH layer=%s state=%s q=%s seq=%s "
            "mask=%s slots=%d only_prefill=%s" % (
                layer_name, attn_metadata.attn_state,
                attn_metadata.query_lens.tolist(),
                attn_metadata.seq_lens.tolist(),
                (tuple(attn_metadata.attn_mask.shape)
                 if attn_metadata.attn_mask is not None else None),
                attn_metadata.slot_mapping.numel(),
                attn_metadata.is_only_prefill),
            flush=True)
    self = forward_context.no_compile_layers[layer_name]
    kv_cache = self.kv_cache[forward_context.virtual_engine]
    self.impl.forward(self,
                      query,
                      key,
                      value,
                      kv_cache,
                      attn_metadata,
                      output,
                      trace_flag=False)
    maybe_save_kv_layer_to_connector(layer_name, kv_cache)
    return


def unified_attention_with_output_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="unified_ascend_attention_with_output",
    op_func=unified_ascend_attention_with_output,
    mutates_args=["output"],
    fake_impl=unified_attention_with_output_fake,
    dispatch_key="PrivateUse1",
)
