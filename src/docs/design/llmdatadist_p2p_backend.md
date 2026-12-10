# LLMDataDist P2P KV Backend

Set the NPU P2P data plane to LLMDataDist while retaining the existing P2P
connector, bridge queue, request metadata, and RELEASE protocol:

```json
{
  "kv_connector": "P2pNcclConnector",
  "kv_role": "kv_consumer",
  "kv_port": "22001",
  "kv_connector_extra_config": {
    "npu_transfer_backend": "llm_datadist",
    "llmdd_rank_table_path": "/path/to/ranktable.json"
  }
}
```

Both the producer and consumer use the same rank table. Generate it with the
official `vllm-ascend/examples/disaggregated_prefill_v1/gen_ranktable.sh`
tool, including the physical device IDs used by the two services. With one
visible device per process, `ASCEND_RT_VISIBLE_DEVICES` selects the matching
rank-table entry. Set `llmdd_device_id` explicitly in the extra config only
when that automatic match is unsuitable.

The backend registers every attention layer's paged KV tensor with
LLMDataDist, using the actual cache block dimension. The consumer expands
vLLM logical blocks to Ascend physical blocks and calls `pull_blocks` with
the source and destination block ID lists. Completion sends the existing
P2P `RELEASE` RPC, so the producer scheduler can free source blocks through
the existing finished-request path.

The default remains `npu_transfer_backend=hccl`; set that value to roll back.
`llmdd_link_timeout_s`, `llmdd_sync_timeout_ms`, and
`llmdd_transfer_workers` are optional extra-config tuning parameters.
