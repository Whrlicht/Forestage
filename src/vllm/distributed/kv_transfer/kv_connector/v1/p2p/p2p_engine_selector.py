# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Optional

from vllm.config.kv_transfer import KVTransferConfig
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def create_p2p_engine(local_rank: int,
                      config: KVTransferConfig,
                      hostname: str = "",
                      port_offset: int = 0,
                      library_path: Optional[str] = None,
                      vllm_config: Optional["VllmConfig"] = None):
    device_type = current_platform.device_type

    if device_type == "cuda":
        from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_engine import (  # noqa: E501
            P2pNcclEngine)
        return P2pNcclEngine(local_rank=local_rank,
                             config=config,
                             hostname=hostname,
                             port_offset=port_offset,
                             library_path=library_path)

    if device_type in ("npu", "ascend"):
        backend = str(
            config.get_from_extra_config("npu_transfer_backend",
                                         "hccl")).lower()
        if backend in {"datadist", "llm_datadist", "llmdd"}:
            from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_datadist_engine import (  # noqa: E501
                P2pDataDistEngine)
            if vllm_config is None:
                raise ValueError(
                    "vllm_config is required for the LLMDataDist backend")
            return P2pDataDistEngine(local_rank=local_rank,
                                     config=config,
                                     vllm_config=vllm_config,
                                     hostname=hostname,
                                     port_offset=port_offset,
                                     library_path=library_path)
        if backend != "hccl":
            raise ValueError(f"Unsupported NPU KV transfer backend: {backend}")
        from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_hccl_engine import (  # noqa: E501
            P2pHcclEngine)
        return P2pHcclEngine(local_rank=local_rank,
                             config=config,
                             hostname=hostname,
                             port_offset=port_offset,
                             library_path=library_path)

    raise ValueError(f"P2P KV transfer does not support {device_type=}")
