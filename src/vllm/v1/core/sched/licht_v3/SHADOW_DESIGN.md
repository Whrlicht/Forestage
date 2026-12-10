# LICHT-V3 eligible-step shadow and KV tiering

## Activation and isolation

The redesign is experimental and defaults off:

```bash
--licht-v3 --prefill-opt --shadow-tiering-experiment
```

Without `--shadow-tiering-experiment`, LICHT-V3, prefill-opt, round-KV and the
existing shadow semantics are unchanged. Model inference and scheduler replay
stay in an OS sidecar. Engine processes only publish through bounded,
non-blocking queues; telemetry may be dropped rather than delaying a forward.
CPU-to-device staging is independently opt-in with
`LICHT_V3_SHADOW_DEVICE_STAGING_ENABLE=1`; it defaults off so SSD-to-CPU
experiments do not include speculative device-transfer overhead.

## Prediction contract

The origin is an **eligible step**, not packet send time. EngineCore drains an
arriving request after the current forward; it can first participate in the
following `schedule()` call. Stage 1 reports that predicted global step. Stage
2 starts only after a StepEvent confirms the request in waiting.

Action fields are `admit_next_eligible_step`,
`admit_within_5_eligible_steps`, `predicted_admit_offset` (1..5 or unknown),
predicted need timestamp, and source StepEvent id. Stage 2 replays all waiting
requests together for five steps. Stage 1 marks `horizon_complete=false` while
its ETA is more than five global boundaries away; the sidecar refreshes it on
each real StepEvent until the near-arrival replay becomes valid.

## Stage 1

Stage 1 exists only for parsed tool-agent rounds. A ghost uses:

* `eta = decode_finish + tool_p50 + observed_arrival_residual_p50`;
* estimated prompt = current prompt + assistant output + bucket-median tool
  result tokens;
* the historical conversation prefix as a cross-tier hit.

The arrival residual covers tool/client return, proxy forwarding and the
EngineCore input-drain boundary. It is learned per tool bucket and globally;
the cold-start value is 0.65 seconds. p95 remains the stale-pending deadline.
A future direct-device action must use p95 plus a high residual quantile.

The load generator may delay the actual HTTP send behind its own in-flight
semaphore. That delay is unknowable from decode finish and must not be folded
into the tool model. In tiering-experiment mode the proxy therefore sends a
bounded, non-blocking arrival hint when it receives any real multi-round
request. For SSD-to-CPU, this authoritative return signal is allowed to promote
even when no Stage-1 pending exists or conservative replay cannot place it
within five steps. Replay supplies priority metadata rather than acting as a
hard gate. N+1 device staging still requires the scheduler replay. The real
request re-probes content hashes and generations, so non-SSD hits and stale
hints are no-ops rather than correctness risks.

The proxy also includes the complete chat input in the same bounded hint. A
dedicated thread in the OS sidecar applies the production tokenizer/chat
template; proxy and engine threads never tokenize. The sidecar retains the
previous tokenized prompt plus the decode worker's actual output token ids and
computes a block-aligned LCP for the next round. Every request, including round
zero requests that only affect scheduler competition, becomes an ingress ghost
with exact prompt size and candidate historical hit. Waiting/admitted
StepEvents remain authoritative and replace the ghost. Tokenized-ingress N+1
and N+5 metrics are reported separately from tool Stage 1 and waiting Stage 2.

## Stage 2

Stage 2 applies to every real waiting request. Agent ghosts are atomically
replaced by authoritative request id, arrival, prompt size, hit and evictable
prefix using `(traj_id, agent_round)`. Measured arrival residual and tool-result
length update the online statistics.

## Scheduler replay

The Ascend default enables chunked prefill, so its scheduler delegates to the
vLLM base prefill-opt pass. Replay includes mode-C dynamic chunk with calibrated
BRB, KMAX=16 and 128 alignment; short-first and FCFS per lane; token/sequence
budgets; future-free/allocation guards; theta/relax; oldest-long reservation;
and long-lane closure.

Every target sees the full candidate set. Stage 2 performs one shared replay
for the entire waiting set rather than O(waiting) target-specific replays. In
experimental mode every simulated
call rebuilds timelines from current free blocks and the new mode-C `S*`; it
does not shift the previous call's timeline. On a prefill instance, a request
whose final chunk was scheduled is a one-boundary delayed release, not a
long-lived decode request.

## Three-tier data path

The formal vLLM KV allocator remains capped by
`PREFILL_GPU_MEMORY_UTILIZATION=0.90`. Experimental staging gets an independent
byte allocator capped at 5% of physical device memory and a hard combined 0.95
ceiling. Staging is never represented as official blocks, so it cannot corrupt
scheduler capacity truth.

The data path reuses the round-KV connector and fused scatter:

1. High-confidence Stage 1 N+1 emits `DIRECT_TO_PREFILL`.  A prefill-worker
   background thread pins the existing shared CPU-arena slots and starts the
   existing CPU-to-NPU transfer early.  It stages layer 0 only; decode does not
   create a second transport path.
2. On real arrival the connector resolves the authoritative CPU-arena slots
   again and requires an exact `(traj_id, round, slot ids, slot generations)`
   match.  The official allocator allocates destination blocks first, staged
   layer 0 is scattered into those blocks, and the existing
   `staging_per_layer` pipeline transfers every later layer.
3. Wrong predictions, stale generations and missed deadlines release only the
   staging slot. CPU/SSD lookup remains authoritative fallback.
4. A real proxy arrival or validated N+5 SSD prediction emits
   `PROMOTE_SSD_TO_CPU`; it allocates no device memory and only starts the
   existing non-pipelined `promote_inc` path earlier. Job-owned SSD manifests
   may start at a nonzero historical block and may contain discontinuous or
   overlapping snapshots. Promotion is capped by the committed manifest;
   each logical block selects the newest committed record and the result is
   rebuilt as disjoint ranges. A lock-free CPU hash-table probe then removes
   already-resident blocks before the batch is queued. Exact tokenized HASH
   N+1 work prepares mandatory CPU capacity outside the landing lock by
   evicting cold, unpinned LRU entries in bounded slices. It retries transient
   pressure until its bounded deadline and pins both pre-existing CPU hits and
   newly promoted blocks. The formal load acquires its normal batch pin before
   releasing the shadow lease, so there is no unprotected handoff window.
   Lower-confidence MANIFEST work remains opportunistic: it preserves the
   arena survival reserve and yields the SSD worker whenever exact HASH work is
   pending. Formal store/promote operations always retain landing-lock
   priority. Under pressure a formal landing first evicts unpinned LRU data,
   then revokes MANIFEST leases; exact HASH leases are a final liveness
   fallback only. Reclaim counters are split by source and formal caller. No
   scheduler admission or ordering decision depends on these background
   actions.
5. Stage 2 N+1 may fill device staging from the CPU arena during the current
   forward and uses the same verified scatter path.

The pool is bounded by bytes and deadline and never blocks an engine thread.
It allocates after model/graph warmup and fails closed if measured free memory
cannot support the cap.  Queue-full, CPU miss, generation mismatch, late
prediction and expired staging all fall back to the unchanged transfer path.

The sidecar eagerly warms its tokenizer during service startup.  Decision-tree
inference and scheduler replay remain outside prefill and decode, while engine
callbacks are limited to non-blocking publish or `put_nowait`.  A tool shorter
than sidecar inference plus layer-0 transfer cannot benefit from Stage 1 and is
intentionally left on the normal path.

## Rollout gates

Device actions remain disabled until raw online snapshots show N+1 precision
at least 99% with at least 1000 positive samples under full KV pressure and no
measurable prefill/decode throughput loss. Logs must include prediction source,
ETA, eligible/admit steps, fingerprint generation, tier, transfer interval,
action and fallback reason.
