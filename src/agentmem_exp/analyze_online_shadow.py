#!/usr/bin/env python3
"""Score AgentMem sidecar shadow predictions against raw online StepEvents."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    seq = sorted(values)
    pos = (len(seq) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return seq[lo]
    return seq[lo] * (hi - pos) + seq[hi] * (pos - lo)


def distribution(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": median(values) if values else None,
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def confusion(rows: list[dict], pred_key: str, truth_key: str) -> dict:
    tp = fp = tn = fn = 0
    for row in rows:
        pred = bool(row[pred_key])
        truth = bool(row[truth_key])
        if pred and truth:
            tp += 1
        elif pred:
            fp += 1
        elif truth:
            fn += 1
        else:
            tn += 1
    n = tp + fp + tn + fn
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "positive_rate": (tp + fn) / n if n else None,
        "accuracy": (tp + tn) / n if n else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def dataset(job_id: str) -> str:
    for name in ("lmsys", "wildchat", "longbench", "mtrag"):
        if job_id.startswith(name + "::"):
            return name
    return "swe_bench"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prefill-log", type=Path, required=True)
    parser.add_argument("--decode-monitoring", type=Path, action="append")
    parser.add_argument("--start-ts", type=float,
                        help="Ignore events/predictions before this epoch")
    parser.add_argument("--end-ts", type=float,
                        help="Ignore events/predictions after this epoch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    client = json.loads(args.client.read_text(encoding="utf-8"))
    fully_completed_jobs = {
        str(row["traj_id"]) for row in client.get("results", [])
        if row.get("success") is True
    }
    interrupted_jobs = {
        str(row["traj_id"]) for row in client.get("results", [])
        if row.get("success") is not True
    }
    completed_client_requests = set()
    completed_job_rounds = set()
    client_gaps = {}
    client_round_by_request = {}
    for result in client.get("results", []):
        job_id = str(result["traj_id"])
        if job_id not in fully_completed_jobs:
            continue
        for pos, round_row in enumerate(result.get("rounds") or []):
            request_id = round_row.get("response_id")
            if request_id and round_row.get("request_end_time") is not None:
                completed_client_requests.add(str(request_id))
                completed_job_rounds.add((job_id, pos))
                client_round_by_request[str(request_id)] = round_row
            client_gaps[(job_id, pos)] = round_row.get(
                "client_inter_round_gap_to_next_request_s")

    events = read_jsonl(args.events)
    if args.start_ts is not None:
        events = [row for row in events
                  if float(row.get("step_wall_ts", 0)) >= args.start_ts]
    if args.end_ts is not None:
        events = [row for row in events
                  if float(row.get("step_wall_ts", 0)) <= args.end_ts]
    decode_finish = {}
    for monitoring_path in args.decode_monitoring or []:
        decode_data = json.loads(monitoring_path.read_text(encoding="utf-8"))
        decode_finish.update({
            str(request_id): float(stats["finish_time"])
            for request_id, stats in
            (decode_data.get("request_stats") or {}).items()
            if stats.get("finish_time") is not None
        })
    events_by_step = {int(row["step_id"]): row for row in events}
    max_step = max(events_by_step)
    admission_step = {}
    arrival_step = {}
    arrival_time = {}
    request_job = {}
    key_to_request = {}
    snapshots = {}
    for event in events:
        step = int(event["step_id"])
        for kind in ("waiting_now", "running_now", "admitted"):
            for req in event.get(kind, []):
                request_id = str(req["request_id"])
                job_id = str(req.get("traj_id") or request_id)
                request_job[request_id] = job_id
                if (req.get("traj_id") is not None
                        and req.get("agent_round") is not None):
                    key_to_request.setdefault(
                        (job_id, int(req["agent_round"])), request_id)
                snapshots[(step, request_id)] = req
                if req.get("arrival_step") is not None:
                    arrival_step.setdefault(request_id,
                                            int(req["arrival_step"]))
                elif kind in ("waiting_now", "admitted"):
                    arrival_step.setdefault(request_id, max(step - 1, 0))
                if req.get("arrival_time") is not None:
                    arrival_time.setdefault(request_id,
                                            float(req["arrival_time"]))
        for req in event.get("admitted", []):
            admission_step[str(req["request_id"])] = step

    predictions = read_jsonl(args.predictions)
    if args.start_ts is not None:
        predictions = [row for row in predictions
                       if float(row.get("ts", 0)) >= args.start_ts]
    if args.end_ts is not None:
        predictions = [row for row in predictions
                       if float(row.get("ts", 0)) <= args.end_ts]
    stage2_rows = []
    for pred in predictions:
        if pred.get("kind") != "stage2" or not pred.get("horizon_complete"):
            continue
        request_id = str(pred["request_id"])
        job_id = request_job.get(request_id)
        if (request_id not in completed_client_requests
                or request_id not in admission_step):
            continue
        source = int(pred["source_step"])
        if source + 1 not in events_by_step:
            continue
        admit = admission_step[request_id]
        source_event = events_by_step[source]
        next_event = events_by_step[source + 1]
        source_ids = {
            str(req["request_id"])
            for kind in ("waiting_now", "running_now")
            for req in source_event.get(kind, [])
        }
        next_candidates = [
            req for kind in ("admitted", "waiting_now")
            for req in next_event.get(kind, [])
            if str(req["request_id"]) not in source_ids
        ]
        target = snapshots.get((source, request_id), {})
        needed_tokens = max(int(target.get("num_prompt_tokens", 0))
                            - int(target.get("hit_length", 0)), 0)
        needed_blocks = math.ceil(needed_tokens /
                                  max(int(source_event.get("block_size", 128)), 1))
        row = {
            "request_id": request_id,
            "job_id": job_id,
            "dataset": dataset(job_id),
            "source_step": source,
            "admit_step": admit,
            "pred_n1": bool(pred["predicted_next_step_admit"]),
            "truth_n1": admit == source + 1,
            "pred_n5": bool(pred["predicted_within_5_eligible_steps"]),
            "truth_n5": source < admit <= source + 5,
            "n5_truth_valid": source + 5 <= max_step,
            "predicted_offset": pred.get("predicted_admit_offset"),
            "actual_offset": admit - source,
            "free_blocks": int(source_event.get("current_free_blocks", 0)),
            "needed_blocks": needed_blocks,
            "running": len(source_event.get("running_now", [])),
            "waiting": len(source_event.get("waiting_now", [])),
            "scheduled_tokens": int(source_event.get(
                "num_scheduled_tokens_this_step", 0)),
            "next_unseen_candidates": len(next_candidates),
            "next_unseen_admitted": sum(
                str(req["request_id"]) in {
                    str(item["request_id"])
                    for item in next_event.get("admitted", [])
                } for req in next_candidates),
            "next_finished": len(next_event.get("finished", [])),
            "next_step_s": float(next_event["step_wall_ts"])
                           - float(source_event["step_wall_ts"]),
        }
        stage2_rows.append(row)

    def classify_n1(row: dict) -> str:
        if row["pred_n1"] and not row["truth_n1"]:
            if row["next_unseen_admitted"]:
                return "fp_unseen_arrival_competition"
            if row["free_blocks"] < row["needed_blocks"]:
                return "fp_resource_shortage"
            return "fp_scheduler_order_or_timeline"
        if not row["pred_n1"] and row["truth_n1"]:
            if row["next_finished"]:
                return "fn_release_earlier_than_replay"
            return "fn_replay_too_conservative"
        return "correct"

    for row in stage2_rows:
        row["n1_error_class"] = classify_n1(row)

    stage1_rows = []
    for pred in predictions:
        if pred.get("kind") != "stage1" or not pred.get("horizon_complete"):
            continue
        job_id = str(pred["traj_id"])
        next_round = int(pred["agent_round_next"])
        if (job_id, next_round) not in completed_job_rounds:
            continue
        request_id = key_to_request.get((job_id, next_round))
        if request_id is None or request_id not in admission_step:
            continue
        predicted_eligible = pred.get("predicted_first_eligible_step")
        steps_until = pred.get("steps_until_eligible")
        if predicted_eligible is None or steps_until is None:
            continue
        source = int(predicted_eligible) - int(steps_until)
        admit = admission_step[request_id]
        actual_eligible = int(arrival_step[request_id]) + 1
        actual_gap = client_gaps.get((job_id, next_round - 1))
        row = {
            "job_id": job_id,
            "dataset": dataset(job_id),
            "next_round": next_round,
            "source_step": source,
            "predicted_eligible_step": int(predicted_eligible),
            "actual_eligible_step": actual_eligible,
            "eligible_step_error": int(predicted_eligible) - actual_eligible,
            "pred_n1": bool(pred["predicted_next_step_admit"]),
            "truth_n1": admit == source + 1,
            "pred_n5": bool(pred.get("predicted_within_5_global_steps")),
            "truth_n5": source < admit <= source + 5,
            "n5_truth_valid": source + 5 <= max_step,
            "admit_step": admit,
            "actual_gap_s": actual_gap,
            "tool_p50_s": float(pred["tool_p50_s"]),
            "tool_p95_s": float(pred["tool_p95_s"]),
            "queue_delay_s": float(pred.get("sidecar_queue_delay_s", 0)),
            "inference_s": float(pred.get("sidecar_inference_s", 0)),
            "tool_source": str(pred.get("tool_source", "unknown")),
            "prediction_ts": float(pred["ts"]),
            "predicted_arrival_ts": float(pred["predicted_arrival_ts"]),
            "actual_arrival_ts": float(arrival_time[request_id]),
        }
        row["arrival_time_error_s"] = (
            row["predicted_arrival_ts"] - row["actual_arrival_ts"])
        if actual_gap is not None:
            row["tool_p50_error_s"] = float(pred["tool_p50_s"]) - float(actual_gap)
        current_client = client_round_by_request.get(str(pred["request_id"]))
        current_finish = decode_finish.get(str(pred["request_id"]))
        next_client = client_round_by_request.get(request_id)
        if current_client is not None and current_finish is not None:
            row["decode_finish_to_client_end_s"] = max(
                float(current_client["request_end_time"]) - current_finish,
                0.0)
        if next_client is not None:
            row["client_send_to_prefill_arrival_s"] = max(
                row["actual_arrival_ts"]
                - float(next_client["request_start_time"]), 0.0)
            route = next_client.get("disagg_route") or {}
            if route.get("proxy_req_recv_ts") is not None:
                row["proxy_recv_ts"] = float(route["proxy_req_recv_ts"])
                row["proxy_to_prefill_arrival_s"] = max(
                    row["actual_arrival_ts"] - row["proxy_recv_ts"], 0.0)
        stage1_rows.append(row)

    stage2_n5 = [row for row in stage2_rows if row["n5_truth_valid"]]
    stage1_n5 = [row for row in stage1_rows if row["n5_truth_valid"]]

    tokenized_ingress_rows = []
    for pred in predictions:
        if pred.get("kind") != "proxy_tokenized_arrival":
            continue
        job_id = str(pred["traj_id"])
        agent_round = int(pred.get("agent_round", 0))
        request_id = key_to_request.get((job_id, agent_round))
        if (job_id not in fully_completed_jobs or request_id is None
                or request_id not in admission_step):
            continue
        source = int(pred.get("source_step", 0))
        admit = int(admission_step[request_id])
        if source <= 0 or source >= admit:
            continue
        actual_snapshot = snapshots.get((admit, request_id), {})
        predicted_tokens = int(pred.get("num_prompt_tokens", 0))
        actual_tokens = int(actual_snapshot.get("num_prompt_tokens", 0))
        predicted_hit = int(pred.get("hit_tokens", 0))
        # admitted.hit_length is emitted after schedule() advances the first
        # chunk's num_computed_tokens. admit_anchor is the actual local+external
        # prefix available immediately before admission.
        actual_hit = int(actual_snapshot.get(
            "admit_anchor", actual_snapshot.get("hit_length", 0)))
        tokenized_ingress_rows.append({
            "request_id": request_id, "job_id": job_id,
            "source_step": source, "admit_step": admit,
            "pred_n1": bool(pred.get("predicted_next_step")),
            "truth_n1": admit == source + 1,
            "pred_n5": bool(pred.get("predicted_within_5")),
            "truth_n5": source < admit <= source + 5,
            "tokenize_s": float(pred.get("tokenize_s", 0.0)),
            "history_available": bool(pred.get("history_available")),
            "prompt_token_error": predicted_tokens - actual_tokens,
            "hit_token_error": predicted_hit - actual_hit,
            "predicted_hit_tokens": predicted_hit,
            "lcp_hit_tokens": int(pred.get("lcp_hit_tokens",
                                              predicted_hit)),
            "cpu_hit_blocks": int(pred.get("cpu_hit_blocks", 0)),
            "ssd_hit_blocks": int(pred.get("ssd_hit_blocks", 0)),
            "cache_probe_s": float(pred.get("cache_probe_s", 0.0)),
            "cache_probe_available": bool(
                pred.get("cache_probe_available", False)),
            "hash_intent_published": bool(
                pred.get("hash_intent_published", False)),
        })

    # Candidate Stage-1 action policy: retain wall-clock ETA and re-evaluate it
    # on every real StepEvent instead of freezing an idle-engine step number.
    # Calibrate only on the chronological first half; report on the second.
    ordered_stage1 = sorted(stage1_rows, key=lambda row: row["prediction_ts"])
    split = len(ordered_stage1) // 2
    calibration_rows = ordered_stage1[:split]
    validation_rows = ordered_stage1[split:]
    arrival_residuals = [
        row["actual_arrival_ts"] - row["predicted_arrival_ts"]
        for row in calibration_rows
    ]
    q50_residual = percentile(arrival_residuals, 0.50) or 0.0
    q90_residual = percentile(arrival_residuals, 0.90) or 0.0

    def refresh_policy(rows: list[dict], horizon: int, eta_mode: str) -> dict:
        outcomes = []
        trigger_lead_steps = []
        for row in rows:
            eta = row["predicted_arrival_ts"]
            if eta_mode.startswith("p95"):
                eta += max(row["tool_p95_s"] - row["tool_p50_s"], 0.0)
            if eta_mode == "p50_q50":
                eta += max(q50_residual, 0.0)
            elif eta_mode == "p50_q90":
                eta += max(q90_residual, 0.0)
            elif eta_mode == "p95_q90":
                eta += max(q90_residual, 0.0)
            trigger = None
            start = max(int(row["source_step"]), min(events_by_step))
            for step in range(start, int(row["admit_step"])):
                event = events_by_step.get(step)
                if event is None:
                    continue
                duration = max(float(event.get("sec_per_step_recent", 0.05)),
                               0.001)
                if eta <= float(event["step_wall_ts"]) + horizon * duration:
                    trigger = step
                    break
            if trigger is None:
                outcomes.append(False)
                continue
            correct = int(row["admit_step"]) <= trigger + horizon
            outcomes.append(correct)
            trigger_lead_steps.append(int(row["admit_step"]) - trigger)
        triggered = len(trigger_lead_steps)
        correct = sum(outcomes)
        return {
            "n": len(rows),
            "triggered": triggered,
            "correct_triggers": correct,
            "false_early_triggers": triggered - correct,
            "missed_before_admission": len(rows) - triggered,
            "precision": correct / triggered if triggered else None,
            "target_coverage": triggered / len(rows) if rows else None,
            "correct_action_recall": correct / len(rows) if rows else None,
            "trigger_lead_steps": distribution(
                [float(value) for value in trigger_lead_steps]),
        }

    refreshed_policies = {
        f"n{horizon}_{mode}": refresh_policy(validation_rows, horizon, mode)
        for horizon in (1, 5)
        for mode in ("p50", "p95", "p50_q50", "p50_q90", "p95_q90")
    }

    event_sequence = sorted(events, key=lambda event: event["step_wall_ts"])
    proxy_hint_rows = []
    for row in stage1_rows:
        if "proxy_recv_ts" not in row:
            continue
        source_event = None
        for event in event_sequence:
            if float(event["step_wall_ts"]) > row["proxy_recv_ts"]:
                break
            source_event = event
        if source_event is None:
            continue
        source = int(source_event["step_id"])
        admit = int(row["admit_step"])
        proxy_hint_rows.append({
            "pred_n1": True,
            "truth_n1": admit == source + 1,
            "pred_n5": True,
            "truth_n5": source < admit <= source + 5,
            "lead_steps": admit - source,
            "lead_s": float(events_by_step[admit]["step_wall_ts"])
                      - row["proxy_recv_ts"],
        })
    stage1_errors = Counter()
    for row in stage1_rows:
        if row["pred_n1"] == row["truth_n1"]:
            stage1_errors["correct"] += 1
        elif row["pred_n1"]:
            stage1_errors["fp_eta_too_early" if row["eligible_step_error"] < 0
                          else "fp_scheduler_delay"] += 1
        else:
            stage1_errors["fn_eta_too_late" if row["eligible_step_error"] > 0
                          else "fn_scheduler_replay"] += 1

    promote_re = re.compile(
        r"PROMOTE ok .*?\[(\d+),(\d+)\) blocks=(\d+) ms=(\d+) "
        r"landing_wait_ms=([0-9.]+) ssd_read_ms=([0-9.]+) "
        r"(?:ssd_read_blocks=(\d+) )?cpu_write_ms=([0-9.]+)")
    promotes = []
    lifecycle_queued_re = re.compile(
        r"shadow SSD lifecycle state=(QUEUED|QUEUE_FULL|"
        r"LOW_PRIORITY_THROTTLED) .*?blocks=(\d+) "
        r"need_in_ms=([-0-9.]+)")
    lifecycle_finished_re = re.compile(
        r"shadow SSD lifecycle state=FINISHED .*?ranges=(\d+) blocks=(\d+) "
        r"read_ranges=(\d+) read_blocks=(\d+) "
        r"(?:completed_chunks=(\d+) resident_chunks=(\d+) "
        r"failed_chunks=(\d+) )?elapsed_ms=([0-9.]+) "
        r"need_delta_ms=([-0-9.]+)")
    lifecycle_skip_re = re.compile(
        r"shadow SSD lifecycle state=(NO_SSD_RECORDS|"
        r"ALREADY_CPU_RESIDENT|INFLIGHT_DEDUP)")
    lifecycle_pressure_re = re.compile(
        r"shadow SSD lifecycle state=CPU_PRESSURE_DROP .*?"
        r"dropped_ranges=(\d+) failed_ranges=(\d+)")
    lifecycle_transfer_drop_re = re.compile(
        r"shadow SSD lifecycle state=TRANSFER_DROP .*?"
        r"failed_chunks=(\d+) reasons=(\{.*\})")
    lifecycle_effectiveness_re = re.compile(
        r"shadow SSD EFFECTIVENESS read_blocks=(\d+) "
        r"matched_prompt_blocks=(\d+) consumed_blocks=(\d+) "
        r"evicted_before_admit_blocks=(\d+) not_required_blocks=(\d+) "
        r"mismatched_blocks=(\d+) (?:foreground_ssd_blocks=(\d+) )?"
        r"expired_blocks=(\d+) pending=(\d+)")
    lifecycle_pin_re = re.compile(
        r"shadow SSD CPU-PIN current=(\d+) limit=(\d+) stats=(\{.*\})")
    lifecycle_intent_funnel_re = re.compile(
        r"shadow SSD INTENT-FUNNEL stats=(\{.*\})")
    lifecycle_queued = []
    lifecycle_finished = []
    lifecycle_skips = Counter()
    lifecycle_pressure_drops = []
    lifecycle_transfer_drops = []
    lifecycle_failure_reasons = Counter()
    lifecycle_effectiveness = None
    lifecycle_pin = None
    lifecycle_intent_funnel = None
    for line in args.prefill_log.read_text(
            encoding="utf-8", errors="ignore").splitlines():
        match = promote_re.search(line)
        if match:
            promotes.append({
                "start": int(match.group(1)),
                "end": int(match.group(2)),
                "blocks": int(match.group(3)),
                "operation_ms": float(match.group(4)),
                "landing_wait_ms": float(match.group(5)),
                "ssd_read_ms": float(match.group(6)),
                "ssd_read_blocks": (
                    int(match.group(7)) if match.group(7) is not None
                    else None),
                "cpu_write_ms": float(match.group(8)),
            })
        match = lifecycle_queued_re.search(line)
        if match:
            lifecycle_queued.append({
                "state": match.group(1), "blocks": int(match.group(2)),
                "need_in_ms": float(match.group(3)),
            })
        match = lifecycle_finished_re.search(line)
        if match:
            lifecycle_finished.append({
                "ranges": int(match.group(1)), "blocks": int(match.group(2)),
                "read_ranges": int(match.group(3)),
                "read_blocks": int(match.group(4)),
                "completed_chunks": (
                    int(match.group(5)) if match.group(5) else None),
                "resident_chunks": (
                    int(match.group(6)) if match.group(6) else None),
                "failed_chunks": (
                    int(match.group(7)) if match.group(7) else None),
                "elapsed_ms": float(match.group(8)),
                "need_delta_ms": float(match.group(9)),
            })
        match = lifecycle_skip_re.search(line)
        if match:
            lifecycle_skips[match.group(1)] += 1
        match = lifecycle_pressure_re.search(line)
        if match:
            lifecycle_pressure_drops.append({
                "dropped_ranges": int(match.group(1)),
                "failed_ranges": int(match.group(2)),
            })
        match = lifecycle_transfer_drop_re.search(line)
        if match:
            reasons = ast.literal_eval(match.group(2))
            lifecycle_transfer_drops.append({
                "failed_chunks": int(match.group(1)),
                "reasons": reasons,
            })
            lifecycle_failure_reasons.update(reasons)
        match = lifecycle_effectiveness_re.search(line)
        if match:
            lifecycle_effectiveness = {
                "read_blocks": int(match.group(1)),
                "matched_prompt_blocks": int(match.group(2)),
                "consumed_blocks": int(match.group(3)),
                "evicted_before_admit_blocks": int(match.group(4)),
                "not_required_blocks": int(match.group(5)),
                "mismatched_blocks": int(match.group(6)),
                "foreground_ssd_blocks": int(match.group(7) or 0),
                "expired_blocks": int(match.group(8)),
                "pending": int(match.group(9)),
            }
        match = lifecycle_pin_re.search(line)
        if match:
            lifecycle_pin = {
                "current": int(match.group(1)),
                "limit": int(match.group(2)),
                "stats": ast.literal_eval(match.group(3)),
            }
        match = lifecycle_intent_funnel_re.search(line)
        if match:
            lifecycle_intent_funnel = ast.literal_eval(match.group(1))

    actual_reads = [row for row in promotes if row["ssd_read_ms"] > 0]
    noops = [row for row in promotes
             if row["ssd_read_ms"] == 0 and row["cpu_write_ms"] == 0]
    if lifecycle_effectiveness is not None:
        resolved = sum(lifecycle_effectiveness[key] for key in (
            "consumed_blocks", "evicted_before_admit_blocks",
            "not_required_blocks", "mismatched_blocks", "expired_blocks"))
        required = (lifecycle_effectiveness["consumed_blocks"]
                    + lifecycle_effectiveness["evicted_before_admit_blocks"])
        lifecycle_effectiveness["resolved_blocks"] = resolved
        lifecycle_effectiveness["consumption_precision"] = (
            lifecycle_effectiveness["consumed_blocks"] / resolved
            if resolved else None)
        lifecycle_effectiveness["required_survival_rate"] = (
            lifecycle_effectiveness["consumed_blocks"] / required
            if required else None)

    report = {
        "truth_filter": {
            "fully_completed_jobs": len(fully_completed_jobs),
            "interrupted_jobs_excluded": len(interrupted_jobs),
            "completed_round_requests_retained": len(completed_client_requests),
            "cancelled_inflight_requests_excluded": True,
            "tail_requires_full_future_horizon": True,
        },
        "step_range": [min(events_by_step), max_step],
        "stage2": {
            "n1": confusion(stage2_rows, "pred_n1", "truth_n1"),
            "within_n5": confusion(stage2_n5, "pred_n5", "truth_n5"),
            "n1_error_classes": dict(Counter(
                row["n1_error_class"] for row in stage2_rows
                if row["n1_error_class"] != "correct")),
            "actual_admit_offset_steps": distribution(
                [float(row["actual_offset"]) for row in stage2_rows]),
            "step_duration_s": distribution(
                [row["next_step_s"] for row in stage2_rows]),
        },
        "stage1": {
            "matched_completed_tool_rounds": len(stage1_rows),
            "n1": confusion(stage1_rows, "pred_n1", "truth_n1"),
            "within_n5": confusion(stage1_n5, "pred_n5", "truth_n5"),
            "n1_error_classes": dict(stage1_errors),
            "eligible_step_error": distribution(
                [float(row["eligible_step_error"]) for row in stage1_rows]),
            "absolute_eligible_step_error": distribution(
                [abs(float(row["eligible_step_error"])) for row in stage1_rows]),
            "tool_p50_error_s": distribution([
                row["tool_p50_error_s"] for row in stage1_rows
                if "tool_p50_error_s" in row]),
            "arrival_time_error_s": distribution(
                [row["arrival_time_error_s"] for row in stage1_rows]),
            "sidecar_queue_delay_s": distribution(
                [row["queue_delay_s"] for row in stage1_rows]),
            "sidecar_inference_s": distribution(
                [row["inference_s"] for row in stage1_rows]),
            "decode_finish_to_client_end_s": distribution([
                row["decode_finish_to_client_end_s"] for row in stage1_rows
                if "decode_finish_to_client_end_s" in row]),
            "client_send_to_prefill_arrival_s": distribution([
                row["client_send_to_prefill_arrival_s"] for row in stage1_rows
                if "client_send_to_prefill_arrival_s" in row]),
            "proxy_to_prefill_arrival_s": distribution([
                row["proxy_to_prefill_arrival_s"] for row in stage1_rows
                if "proxy_to_prefill_arrival_s" in row]),
            "by_tool_source": dict(Counter(
                row["tool_source"] for row in stage1_rows)),
            "refresh_policy_holdout": {
                "calibration_n": len(calibration_rows),
                "validation_n": len(validation_rows),
                "actual_minus_predicted_arrival_q50_s": q50_residual,
                "actual_minus_predicted_arrival_q90_s": q90_residual,
                "policies": refreshed_policies,
            },
            "proxy_arrival_hint": {
                "n1": confusion(proxy_hint_rows, "pred_n1", "truth_n1"),
                "within_n5": confusion(
                    proxy_hint_rows, "pred_n5", "truth_n5"),
                "lead_steps": distribution(
                    [float(row["lead_steps"]) for row in proxy_hint_rows]),
                "lead_s": distribution(
                    [row["lead_s"] for row in proxy_hint_rows]),
            },
        },
        "proxy_tokenized_ingress": {
            "matched_completed_requests": len(tokenized_ingress_rows),
            "n1": confusion(
                tokenized_ingress_rows, "pred_n1", "truth_n1"),
            "within_n5": confusion(
                tokenized_ingress_rows, "pred_n5", "truth_n5"),
            "history_available": sum(
                row["history_available"] for row in tokenized_ingress_rows),
            "tokenize_s": distribution(
                [row["tokenize_s"] for row in tokenized_ingress_rows]),
            "prompt_token_exact": sum(
                row["prompt_token_error"] == 0
                for row in tokenized_ingress_rows),
            "hit_token_exact": sum(
                row["hit_token_error"] == 0
                for row in tokenized_ingress_rows),
            "global_probe_improved_over_lcp": sum(
                row["predicted_hit_tokens"] > row["lcp_hit_tokens"]
                for row in tokenized_ingress_rows),
            "cpu_hit_blocks": sum(
                row["cpu_hit_blocks"] for row in tokenized_ingress_rows),
            "ssd_hit_blocks": sum(
                row["ssd_hit_blocks"] for row in tokenized_ingress_rows),
            "hash_intents_published": sum(
                row["hash_intent_published"]
                for row in tokenized_ingress_rows),
            "cache_probe_s": distribution(
                [row["cache_probe_s"] for row in tokenized_ingress_rows]),
            "cache_probe_available": sum(
                row["cache_probe_available"]
                for row in tokenized_ingress_rows),
            "absolute_hit_token_error": distribution([
                abs(float(row["hit_token_error"]))
                for row in tokenized_ingress_rows]),
        },
        "ssd_to_cpu_promote": {
            "operations": len(promotes),
            "reported_blocks": sum(row["blocks"] for row in promotes),
            "actual_ssd_read_operations": len(actual_reads),
            "actual_ssd_read_blocks": sum(
                (row["ssd_read_blocks"]
                 if row["ssd_read_blocks"] is not None else row["blocks"])
                for row in actual_reads),
            "exact_ssd_read_block_telemetry": all(
                row["ssd_read_blocks"] is not None for row in promotes),
            "noop_operations": len(noops),
            "noop_blocks": sum(row["blocks"] for row in noops),
            "nonzero_start_operations": sum(
                row["start"] > 0 for row in promotes),
            "total_ms": sum(row["operation_ms"] for row in promotes),
            "operation_ms": distribution(
                [row["operation_ms"] for row in promotes]),
            "landing_wait_ms": distribution(
                [row["landing_wait_ms"] for row in promotes]),
            "ssd_read_ms": distribution(
                [row["ssd_read_ms"] for row in promotes]),
            "actual_ssd_read_ms": distribution(
                [row["ssd_read_ms"] for row in actual_reads]),
            "cpu_write_ms": distribution(
                [row["cpu_write_ms"] for row in promotes]),
            "shadow_lifecycle": {
                "trace_enabled_in_log": bool(lifecycle_queued),
                "queued": sum(
                    row["state"] == "QUEUED" for row in lifecycle_queued),
                "queue_full": sum(
                    row["state"] == "QUEUE_FULL"
                    for row in lifecycle_queued),
                "low_priority_throttled": sum(
                    row["state"] == "LOW_PRIORITY_THROTTLED"
                    for row in lifecycle_queued),
                "finished": len(lifecycle_finished),
                "skip_reasons": dict(lifecycle_skips),
                "cpu_pressure_drop_batches": len(lifecycle_pressure_drops),
                "cpu_pressure_drop_ranges": sum(
                    row["dropped_ranges"]
                    for row in lifecycle_pressure_drops),
                "transfer_drop_batches": len(lifecycle_transfer_drops),
                "transfer_drop_chunks": sum(
                    row["failed_chunks"]
                    for row in lifecycle_transfer_drops),
                "transfer_failure_reasons": dict(
                    lifecycle_failure_reasons),
                "effectiveness_latest": lifecycle_effectiveness,
                "cpu_pin_latest": lifecycle_pin,
                "intent_funnel_latest": lifecycle_intent_funnel,
                "finished_before_need": sum(
                    row["need_delta_ms"] >= 0
                    for row in lifecycle_finished),
                "actual_read_blocks": sum(
                    row["read_blocks"] for row in lifecycle_finished),
                "elapsed_ms": distribution(
                    [row["elapsed_ms"] for row in lifecycle_finished]),
                "completion_need_delta_ms": distribution(
                    [row["need_delta_ms"] for row in lifecycle_finished]),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".stage1.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in stage1_rows),
        encoding="utf-8")
    args.output.with_suffix(".stage2.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in stage2_rows),
        encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
