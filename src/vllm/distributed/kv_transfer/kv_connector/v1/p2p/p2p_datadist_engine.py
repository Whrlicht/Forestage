# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import llm_datadist
import torch
import zmq
from llm_datadist import (BlocksCacheKey, CacheDesc, LLMConfig, LLMDataDist,
                          LLMRole)

from vllm.config import VllmConfig
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_hccl_engine import (  # noqa: E501
    P2pHcclEngine)

logger = logging.getLogger(__name__)

_TORCH_TO_DATADIST_DTYPE = {
    torch.float16: llm_datadist.DataType.DT_FLOAT16,
    torch.bfloat16: llm_datadist.DataType.DT_BF16,
    torch.float32: llm_datadist.DataType.DT_FLOAT,
    torch.int8: llm_datadist.DataType.DT_INT8,
    torch.int32: llm_datadist.DataType.DT_INT32,
    torch.int64: llm_datadist.DataType.DT_INT64,
}


class P2pDataDistEngine(P2pHcclEngine):
    """P2P control plane with an LLMDataDist paged-cache data plane."""

    def __init__(self,
                 local_rank: int,
                 config: KVTransferConfig,
                 vllm_config: VllmConfig,
                 hostname: str = "",
                 port_offset: int = 0,
                 library_path: Optional[str] = None) -> None:
        super().__init__(local_rank=local_rank,
                         config=config,
                         hostname=hostname,
                         port_offset=port_offset,
                         library_path=library_path)
        self.vllm_config = vllm_config
        self._rank_table = self._load_rank_table()
        self._agent_metadata = self._select_local_agent()
        role = LLMRole.PROMPT if config.is_kv_producer else LLMRole.DECODER
        self._llm_datadist = LLMDataDist(
            role, int(self._agent_metadata["cluster_id"]))
        self._init_datadist()
        self._cache = None
        self._cache_key = None
        self._cache_registered = threading.Event()
        self._layout: Optional[dict[str, Any]] = None
        self._links: dict[int, Any] = {}
        self._link_events: dict[int, threading.Event] = {}
        self._link_errors: dict[int, BaseException] = {}
        self._link_lock = threading.Lock()
        self._pending_pulls: set[str] = set()
        self._failed_pulls: dict[str, str] = {}
        workers = max(
            1,
            int(config.get_from_extra_config("llmdd_transfer_workers", 1)))
        self._pull_executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="llmdd-pull")
        logger.info(
            "P2pDataDistEngine enabled, role=%s cluster_id=%s device_id=%s",
            "producer" if config.is_kv_producer else "consumer",
            self._agent_metadata["cluster_id"],
            self._agent_metadata["device_id"])

    def _load_rank_table(self) -> dict[str, Any]:
        path = self.config.get_from_extra_config("llmdd_rank_table_path", "")
        path = path or os.environ.get(
            "DISAGGREGATED_PREFILL_RANK_TABLE_PATH", "")
        if not path:
            raise RuntimeError(
                "LLMDataDist requires llmdd_rank_table_path in "
                "kv_connector_extra_config or "
                "DISAGGREGATED_PREFILL_RANK_TABLE_PATH")
        with Path(path).open("r", encoding="utf-8") as f:
            return json.load(f)

    def _select_local_agent(self) -> dict[str, Any]:
        list_name = ("prefill_device_list" if self.config.is_kv_producer else
                     "decode_device_list")
        devices = list(self._rank_table.get(list_name, []))
        if not devices:
            raise RuntimeError(f"No devices found in rank table {list_name}")
        configured_id = str(
            self.config.get_from_extra_config("llmdd_device_id", ""))
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        if not configured_id and visible:
            visible_ids = [x.strip() for x in visible.split(",") if x.strip()]
            if self.local_rank < len(visible_ids):
                configured_id = visible_ids[self.local_rank]
        if not configured_id:
            configured_id = str(self.local_rank)
        matches = [d for d in devices if str(d.get("device_id")) == configured_id]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one {list_name} entry for device_id={configured_id}, "
                f"found {len(matches)}")
        return dict(matches[0])

    def _init_datadist(self) -> None:
        llm_config = LLMConfig()
        llm_config.device_id = self.local_rank
        llm_config.sync_kv_timeout = int(
            self.config.get_from_extra_config("llmdd_sync_timeout_ms", 20000))
        llm_config.enable_switch_role = True
        llm_config.enable_cache_manager = True
        llm_config.enable_remote_cache_accessible = True
        self._llm_datadist.init(llm_config.generate_options())
        self.cache_manager = self._llm_datadist.cache_manager

    def create_connect(self, remote_address: Optional[str] = None):
        assert remote_address is not None
        if remote_address not in self.socks:
            sock = self.context.socket(zmq.DEALER)
            sock.setsockopt_string(zmq.IDENTITY, self.zmq_address)
            sock.connect(f"tcp://{remote_address}")
            self.socks[remote_address] = sock
            self.comms[remote_address] = (None, 0)
        return self.socks[remote_address], self.comms[remote_address]

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if not kv_caches:
            raise RuntimeError("Cannot register an empty KV cache")
        items = list(kv_caches.items())
        first = items[0][1]
        block_dim = self._infer_block_dim(first)
        for layer_name, tensor in items:
            if tensor.shape != first.shape or tensor.dtype != first.dtype:
                raise RuntimeError(
                    "LLMDataDist requires identical KV tensor layouts; "
                    f"layer={layer_name} shape={tuple(tensor.shape)} "
                    f"dtype={tensor.dtype}, expected={tuple(first.shape)} "
                    f"{first.dtype}")
            if self._infer_block_dim(tensor) != block_dim:
                raise RuntimeError("KV cache block dimensions do not match")
        data_type = _TORCH_TO_DATADIST_DTYPE.get(first.dtype)
        if data_type is None:
            raise RuntimeError(
                f"Unsupported LLMDataDist KV dtype: {first.dtype}")
        alignment = int(
            self.config.get_from_extra_config("llmdd_alignment_bytes",
                                              0))
        bad = [(name, tensor.data_ptr()) for name, tensor in items
               if alignment > 0 and tensor.data_ptr() % alignment]
        if bad:
            sample = ", ".join(f"{name}=0x{addr:x}" for name, addr in bad[:3])
            raise RuntimeError(
                f"LLMDataDist KV cache addresses must be {alignment}-byte "
                f"aligned; misaligned: {sample}")
        desc = CacheDesc(len(items),
                         list(first.shape),
                         data_type,
                         batch_dim_index=block_dim)
        key = BlocksCacheKey(
            cluster_id=int(self._agent_metadata["cluster_id"]))
        self._cache = self.cache_manager.register_blocks_cache(
            desc, [tensor.data_ptr() for _, tensor in items], key,
            remote_accessible=True)
        self._cache_key = key
        self.kv_caches = kv_caches
        self._layout = {
            "layer_names": [name for name, _ in items],
            "shape": list(first.shape),
            "dtype": str(first.dtype),
            "block_dim": block_dim,
            "physical_block_size": self._infer_physical_block_size(
                first, block_dim),
        }
        self._cache_registered.set()
        logger.info(
            "Registered LLMDataDist paged KV cache: layers=%d shape=%s "
            "block_dim=%d cluster_id=%s", len(items), tuple(first.shape),
            block_dim, self._agent_metadata["cluster_id"])

    def _handle_custom_rpc(self, data: dict[str, Any],
                           remote_address: bytes) -> Optional[dict[str, Any]]:
        if data.get("cmd") != "DATADIST_LINK":
            return None
        remote_meta = dict(data["agent_metadata"])
        remote_layout = data.get("layout")
        try:
            self._validate_remote_layout(remote_layout)
            self._start_link(remote_meta)
            return {
                "ret": 0,
                "agent_metadata": self._agent_metadata,
                "layout": self._layout,
            }
        except Exception as e:
            logger.exception("LLMDataDist link request failed")
            return {"ret": 1, "error": str(e)}

    def _validate_remote_layout(self,
                                remote_layout: Optional[dict[str, Any]]) -> None:
        if self._layout is None or remote_layout is None:
            raise RuntimeError("KV cache is not registered on both peers")
        for key in ("layer_names", "shape", "dtype", "block_dim",
                    "physical_block_size"):
            if remote_layout.get(key) != self._layout.get(key):
                raise RuntimeError(
                    f"LLMDataDist KV layout mismatch for {key}: "
                    f"local={self._layout.get(key)} "
                    f"remote={remote_layout.get(key)}")

    def _start_link(self, remote_meta: dict[str, Any]) -> threading.Event:
        cluster_id = int(remote_meta["cluster_id"])
        with self._link_lock:
            event = self._link_events.get(cluster_id)
            if event is not None:
                return event
            event = threading.Event()
            self._link_events[cluster_id] = event
            thread = threading.Thread(target=self._link_worker,
                                      args=(remote_meta, event),
                                      daemon=True,
                                      name=f"llmdd-link-{cluster_id}")
            thread.start()
            return event

    def _link_worker(self, remote_meta: dict[str, Any],
                     event: threading.Event) -> None:
        cluster_id = int(remote_meta["cluster_id"])
        try:
            if not self._cache_registered.wait(
                    float(
                        self.config.get_from_extra_config(
                            "llmdd_link_timeout_s", 30.0))):
                raise TimeoutError("KV cache registration timed out")
            rank_table = self._build_pair_rank_table(remote_meta)
            local_id = int(self._agent_metadata["cluster_id"])
            if self.config.is_kv_producer:
                prefill_id, decode_id = local_id, cluster_id
            else:
                prefill_id, decode_id = cluster_id, local_id
            comm_name = f"pd_comm_{prefill_id}_{decode_id}"
            comm_id = self._llm_datadist.link(
                comm_name, {
                    prefill_id: 0,
                    decode_id: 1
                }, json.dumps(rank_table))
            deadline = time.time() + float(
                self.config.get_from_extra_config("llmdd_link_timeout_s",
                                                  30.0))
            while True:
                status = self._llm_datadist.query_register_mem_status(
                    comm_id=comm_id)
                if status == llm_datadist.RegisterMemStatus.OK:
                    break
                if status == llm_datadist.RegisterMemStatus.FAILED:
                    raise RuntimeError(
                        f"LLMDataDist link failed for cluster {cluster_id}")
                if time.time() >= deadline:
                    raise TimeoutError(
                        f"LLMDataDist link timed out for cluster {cluster_id}")
                time.sleep(0.05)
            self._links[cluster_id] = comm_id
            logger.info("LLMDataDist link ready: local=%s remote=%s comm=%s",
                        local_id, cluster_id, comm_id)
        except BaseException as e:
            self._link_errors[cluster_id] = e
            logger.exception("LLMDataDist link failed: remote=%s", cluster_id)
        finally:
            event.set()

    def _build_pair_rank_table(self,
                               remote_meta: dict[str, Any]) -> dict[str, Any]:
        local = self._agent_metadata
        same_server = remote_meta["server_id"] == local["server_id"]
        if self.config.is_kv_producer:
            prefill, decode = local, remote_meta
        else:
            prefill, decode = remote_meta, local

        def device_entry(meta: dict[str, Any], rank: int) -> dict[str, str]:
            result = {
                "device_id": str(meta["device_id"]),
                "device_ip": str(meta["device_ip"]),
                "rank_id": str(rank),
            }
            if meta.get("super_device_id") is not None:
                result["super_device_id"] = str(meta["super_device_id"])
            return result

        prefill_server = {
            "server_id": str(prefill["server_id"]),
            "device": [device_entry(prefill, 0)],
        }
        servers = [prefill_server]
        if same_server:
            prefill_server["device"].append(device_entry(decode, 1))
        else:
            servers.append({
                "server_id": str(decode["server_id"]),
                "device": [device_entry(decode, 1)],
            })
        return {
            "version": "1.2",
            "server_count": "1" if same_server else "2",
            "status": "completed",
            "server_list": servers,
        }

    def launch_block_migration(self,
                               request_id: str,
                               context_block_ids: list[int],
                               decoding_block_ids: list[int],
                               remote_address: str,
                               valid_external_tokens: int = 0,
                               logical_block_size: int = 0) -> bool:
        with self.state_lock:
            error = self._failed_pulls.pop(request_id, None)
            if error is not None:
                logger.warning(
                    "Retrying failed LLMDataDist migration req=%s: %s",
                    request_id, error)
                return False
            if (request_id in self._pending_pulls
                    or request_id in self.completed_recving_req_ids):
                return True
            self._pending_pulls.add(request_id)
        self._pull_executor.submit(self._pull_blocks, request_id,
                                   list(context_block_ids),
                                   list(decoding_block_ids), remote_address,
                                   logical_block_size)
        return True

    def _pull_blocks(self, request_id: str, context_block_ids: list[int],
                     decoding_block_ids: list[int], remote_address: str,
                     logical_block_size: int) -> None:
        started = time.time()
        try:
            if self._cache is None or self._layout is None:
                raise RuntimeError("KV cache is not registered")
            payload = self._rpc(remote_address, {
                "cmd": "DATADIST_LINK",
                "agent_metadata": self._agent_metadata,
                "layout": self._layout,
            })
            if payload.get("ret") != 0:
                raise RuntimeError(payload.get("error", "remote link rejected"))
            remote_meta = dict(payload["agent_metadata"])
            self._validate_remote_layout(payload.get("layout"))
            event = self._start_link(remote_meta)
            timeout_s = float(
                self.config.get_from_extra_config("llmdd_link_timeout_s",
                                                  30.0))
            if not event.wait(timeout_s):
                raise TimeoutError("LLMDataDist link wait timed out")
            cluster_id = int(remote_meta["cluster_id"])
            if cluster_id in self._link_errors:
                raise RuntimeError("LLMDataDist link failed") from \
                    self._link_errors[cluster_id]
            first = next(iter(self.kv_caches.values()))
            block_dim = int(self._layout["block_dim"])
            src_ids, _ = self._expand_physical_block_ids(
                first, block_dim, context_block_ids, logical_block_size)
            dst_ids, _ = self._expand_physical_block_ids(
                first, block_dim, decoding_block_ids, logical_block_size)
            count = min(len(src_ids), len(dst_ids))
            if count == 0:
                raise RuntimeError("No KV blocks to migrate")
            src_ids = src_ids[:count]
            dst_ids = dst_ids[:count]
            self.cache_manager.pull_blocks(
                BlocksCacheKey(cluster_id=cluster_id), self._cache, src_ids,
                dst_ids)
            finished = time.time()
            with self.state_lock:
                self.completed_recving_req_ids.add(request_id)
            self._send_release_callback(
                request_id, remote_address, {
                    "migration_recv_start_ts": started,
                    "migration_recv_complete_ts": finished,
                })
            logger.info(
                "LLMDataDist migration complete req=%s logical_blocks=%d "
                "physical_blocks=%d elapsed_ms=%.2f", request_id,
                len(context_block_ids), count, (finished - started) * 1000.0)
        except Exception as e:
            with self.state_lock:
                self._failed_pulls[request_id] = str(e)
            logger.exception("LLMDataDist migration failed req=%s", request_id)
        finally:
            with self.state_lock:
                self._pending_pulls.discard(request_id)
