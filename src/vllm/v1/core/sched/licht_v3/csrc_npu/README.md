# LICHT NPU fused scatter/gather

The production launcher exposes one CPU<->NPU selector:

```bash
--round-kv-transfer-mode dma|staging|torch|staging_per_layer
```

`dma` is the default. The modes are independent:

```text
dma:
  registered CPU arena <-> ACL DMA <-> paged KV

staging:
  CPU arena -> NPU staging -> Ascend C scatter -> paged KV
  paged KV -> Ascend C gather -> NPU staging -> CPU arena

torch:
  PyTorch copies and per-layer indexed assignment/gather

staging_per_layer:
  CPU layer -> one-layer NPU staging -> Ascend C scatter -> paged KV layer
  paged KV layer -> Ascend C gather -> one-layer NPU staging -> CPU layer
```

With round-KV pipelining enabled, `staging_per_layer` preloads layer 0 and
then submits layer i+1 after the forward waits for layer i. H2D/D2H uses
PyTorch asynchronous tensor copies; the existing Ascend C kernels run with
`nL=1`. Staging is bounded by one layer and `LICHT_ROUND_KV_STAGE_MB`.

`dma`, `staging`, and `staging_per_layer` fall back directly to `torch`
on setup or runtime failure. They never fall back to one another.

The DMA path uses `aclrtHostRegister` plus `aclrtMemcpyAsync`. It does not
let an AI Core kernel dereference the mapped host pointer. The staged path
launches kernels generated from `fused_scatter_npu_kernel.cpp`.

Build on the Ascend machine:

```bash
cd vllm/v1/core/sched/licht_v3/csrc_npu
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python setup.py build_ext --inplace
```

The built module is imported as `licht_fused_scatter_npu`.
