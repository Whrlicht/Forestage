#!/usr/bin/env python3
"""
Calculate average job duration from scheduler_timestamps.

Each job's duration is calculated from the first Request_arrival_time
to the last Request_departure_time.
"""

import argparse
import bisect
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple


def resolve_input_dir(input_dir_arg: str) -> Path:
    """Resolve input directory from cwd first, then repository root.

    This makes commands robust when launched from subdirectories like
    agentmem_exp/ while passing repo-root-relative paths (e.g. examples/...).
    """
    raw = Path(input_dir_arg).expanduser()
    if raw.is_absolute():
        return raw

    cwd_candidate = (Path.cwd() / raw).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = (repo_root / raw).resolve()
    if repo_candidate.exists():
        return repo_candidate

    # Keep previous behavior in spirit: return cwd-relative resolved path,
    # but include clearer diagnostics later if it does not exist.
    return cwd_candidate


def resolve_input_path(path_arg: str) -> Path:
    """Resolve path from cwd first, then repository root."""
    raw = Path(path_arg).expanduser()
    if raw.is_absolute():
        return raw

    cwd_candidate = (Path.cwd() / raw).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = (repo_root / raw).resolve()
    if repo_candidate.exists():
        return repo_candidate

    return cwd_candidate


def load_scheduler_timestamps(input_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load scheduler_timestamps from the input directory."""
    timestamp_file = Path(input_dir) / "scheduler_timestamps"

    if not timestamp_file.exists():
        raise FileNotFoundError(f"scheduler_timestamps not found in {input_dir}")

    with open(timestamp_file, 'r') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {timestamp_file}: {exc}. "
                "This usually means the file was truncated/corrupted during "
                "concurrent writes. In disaggregated mode, ensure each "
                "instance uses a distinct RUN_OUTPUT_DIR."
            ) from exc

    return data


def load_monitoring_timestamps(
        input_dir: str) -> Optional[Dict[str, Any]]:
    """Load monitoring_timestamps if present."""
    monitoring_file = Path(input_dir) / "monitoring_timestamps"
    if not monitoring_file.exists():
        return None
    with open(monitoring_file, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {monitoring_file}: {exc}. "
                "In disaggregated mode, ensure each instance writes to its own "
                "RUN_OUTPUT_DIR."
            ) from exc


def truncate_to_time_limit(
        timestamps: Dict[str, List[Dict[str, Any]]],
        monitoring: Optional[Dict[str, Any]],
        limit_seconds: Optional[float],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Optional[Dict[str, Any]],
           Optional[float]]:
    """Keep only fully completed scheduler rounds in the initial time window."""
    if limit_seconds is None:
        return timestamps, monitoring, None

    arrivals = [
        event["Request_arrival_time"]
        for history in timestamps.values() for event in history
        if isinstance(event.get("Request_arrival_time"), (int, float))
    ]
    if not arrivals:
        return timestamps, monitoring, None
    origin = min(arrivals)
    cutoff = origin + limit_seconds

    filtered_timestamps: Dict[str, List[Dict[str, Any]]] = {}
    for job_id, history in timestamps.items():
        retained: List[Dict[str, Any]] = []
        round_events: List[Dict[str, Any]] = []
        for event in history:
            if "Request_arrival_time" in event and round_events:
                arrival = round_events[0].get("Request_arrival_time")
                departure = next((e.get("Request_departure_time")
                                  for e in reversed(round_events)
                                  if isinstance(e.get("Request_departure_time"),
                                                (int, float))), None)
                if (isinstance(arrival, (int, float)) and
                        isinstance(departure, (int, float)) and
                        arrival <= cutoff and departure <= cutoff):
                    retained.extend(round_events)
                round_events = []
            round_events.append(event)
        if round_events:
            arrival = round_events[0].get("Request_arrival_time")
            departure = next((e.get("Request_departure_time")
                              for e in reversed(round_events)
                              if isinstance(e.get("Request_departure_time"),
                                            (int, float))), None)
            if (isinstance(arrival, (int, float)) and
                    isinstance(departure, (int, float)) and
                    arrival <= cutoff and departure <= cutoff):
                retained.extend(round_events)
        if retained:
            filtered_timestamps[job_id] = retained

    if monitoring is None:
        return filtered_timestamps, None, origin
    filtered_monitoring = dict(monitoring)
    request_stats = monitoring.get("request_stats") or {}
    kept_request_ids = {
        request_id for request_id, stat in request_stats.items()
        if isinstance(stat, dict)
        and isinstance(stat.get("arrival_time"), (int, float))
        and isinstance(stat.get("finish_time"), (int, float))
        and stat["arrival_time"] <= cutoff and stat["finish_time"] <= cutoff
    }
    filtered_monitoring["request_stats"] = {
        request_id: stat for request_id, stat in request_stats.items()
        if request_id in kept_request_ids
    }
    request_meta = monitoring.get("request_meta") or {}
    filtered_monitoring["request_meta"] = {
        request_id: meta for request_id, meta in request_meta.items()
        if request_id in kept_request_ids
    }
    for key in ("scheduler_stats", "iteration_stats", "step_compute_log",
                "step_phase_log", "licht_admit_events", "licht_admit_probes"):
        rows = monitoring.get(key)
        if not isinstance(rows, list):
            continue
        filtered_monitoring[key] = [
            row for row in rows if isinstance(row, dict)
            and isinstance(row.get("timestamp", row.get("ts")), (int, float))
            and row.get("timestamp", row.get("ts")) <= cutoff
        ]
    return filtered_timestamps, filtered_monitoring, origin


def discover_instance_dirs(input_dir: Path) -> List[Path]:
    """Find instance subdirectories containing scheduler_timestamps."""
    if not input_dir.exists() or not input_dir.is_dir():
        return []
    if (input_dir / "scheduler_timestamps").exists():
        return [input_dir]

    discovered = [
        child for child in input_dir.iterdir()
        if child.is_dir() and (child / "scheduler_timestamps").exists()
    ]
    return sorted(discovered, key=lambda p: p.name)


def detect_instance_role(instance_dir: Path) -> Optional[str]:
    """Infer role from instance directory name."""
    name = instance_dir.name.lower()
    if name.startswith("prefill_"):
        return "prefill"
    if name.startswith("decode_"):
        return "decode"
    return None


def load_companion_role_timestamps(
    instance_dir: Path
) -> Tuple[Optional[str], Optional[Dict[str, List[Dict[str, Any]]]], Optional[Path]]:
    """Load companion role scheduler_timestamps under same parent dir.

    For prefill_* instance, try decode_* sibling; for decode_*, try prefill_*.
    """
    role = detect_instance_role(instance_dir)
    if role not in ("prefill", "decode"):
        return None, None, None

    parent = instance_dir.parent
    target_prefix = "decode_" if role == "prefill" else "prefill_"
    candidates = sorted(
        child for child in parent.iterdir()
        if child.is_dir() and child.name.startswith(target_prefix)
        and (child / "scheduler_timestamps").exists())
    if not candidates:
        return None, None, None

    companion_dir = candidates[0]
    companion_role = "decode" if role == "prefill" else "prefill"
    return companion_role, load_scheduler_timestamps(str(companion_dir)), companion_dir


def compute_decode_to_next_prefill_pauses(
        prefill_timestamps: Dict[str, List[Dict[str, Any]]],
        decode_timestamps: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[float]]:
    """Compute tool pauses as: decode round i departure -> prefill round i+1 arrival."""
    pauses_by_job: Dict[str, List[float]] = {}
    all_job_ids = set(prefill_timestamps) | set(decode_timestamps)

    for job_id in all_job_ids:
        prefill_rounds, _, _ = _extract_rounds(prefill_timestamps.get(job_id, []))
        decode_rounds, _, _ = _extract_rounds(decode_timestamps.get(job_id, []))

        pauses: List[float] = []
        max_idx = min(len(decode_rounds), max(0, len(prefill_rounds) - 1))
        for idx in range(max_idx):
            decode_departure = decode_rounds[idx].get("departure_time")
            next_prefill_arrival = prefill_rounds[idx + 1].get("arrival_time")
            if decode_departure is None or next_prefill_arrival is None:
                continue
            pause = next_prefill_arrival - decode_departure
            if pause >= 0:
                pauses.append(pause)

        pauses_by_job[job_id] = pauses

    return pauses_by_job


def apply_canonical_toolcall_times(
        job_round_metrics: Dict[str, Any],
        canonical_pauses: Dict[str, List[float]]) -> None:
    """Override per-job tool_call_times with decode->next-prefill pauses."""
    for job_id, job_metrics in job_round_metrics.items():
        pauses = canonical_pauses.get(job_id, [])
        job_metrics["tool_call_times"] = pauses
        job_metrics["avg_tool_call_time"] = (
            sum(pauses) / len(pauses) if pauses else 0)
        job_metrics["tool_call_time_semantics"] = (
            "decode_departure_to_next_prefill_arrival")


def percentile_sorted(data: List[float], p: float) -> float:
    """Calculate percentile p (0-100) from sorted data."""
    if not data:
        return 0.0
    k = (len(data) - 1) * p / 100
    f = int(k)
    c = f + 1 if f + 1 < len(data) else f
    return data[f] + (k - f) * (data[c] - data[f])


def summarize_distribution(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": 0,
            "min": 0,
            "max": 0,
            "p50": 0,
            "p95": 0,
            "p99": 0,
        }
    values_sorted = sorted(values)
    return {
        "count": len(values_sorted),
        "mean": sum(values_sorted) / len(values_sorted),
        "min": values_sorted[0],
        "max": values_sorted[-1],
        "p50": percentile_sorted(values_sorted, 50),
        "p95": percentile_sorted(values_sorted, 95),
        "p99": percentile_sorted(values_sorted, 99),
    }


def _safe_float(value: Any) -> Optional[float]:
    """Convert values to float when possible."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _safe_int(value: Any) -> Optional[int]:
    """Convert values to int when possible."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _safe_div(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    """Safely divide two values and return None on invalid inputs."""
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def _first_not_none(*values: Any) -> Any:
    """Return the first non-None value from inputs."""
    for value in values:
        if value is not None:
            return value
    return None


def _prompt_bucket(prompt_length: Optional[float]) -> str:
    """Bucket prompt length into coarse ranges."""
    if prompt_length is None:
        return "unknown"
    if prompt_length < 1000:
        return "0-1k"
    if prompt_length < 2000:
        return "1k-2k"
    if prompt_length < 4000:
        return "2k-4k"
    if prompt_length < 8000:
        return "4k-8k"
    return "8k+"


def _gen_bucket(num_generation_tokens: Optional[float]) -> str:
    """Bucket generation token counts for grouping analysis."""
    if num_generation_tokens is None:
        return "unknown"
    if num_generation_tokens < 128:
        return "0-128"
    if num_generation_tokens < 512:
        return "128-512"
    if num_generation_tokens < 1024:
        return "512-1k"
    return "1k+"


def _tool_time_bucket(actual_pause: Optional[float]) -> str:
    """Bucket tool pause duration into user-facing ranges."""
    if actual_pause is None:
        return "unknown"
    if actual_pause < 1:
        return "0-1s"
    if actual_pause < 5:
        return "1-5s"
    if actual_pause < 30:
        return "5-30s"
    return "30s+"


def _build_pin_intervals(
        pinned_times: List[float], unpinned_times: List[float]) -> List[Tuple[float, float]]:
    """Pair pin/unpin timestamps into non-overlapping pin intervals."""
    if not pinned_times or not unpinned_times:
        return []

    sorted_pins = sorted(pinned_times)
    sorted_unpins = sorted(unpinned_times)
    intervals: List[Tuple[float, float]] = []
    unpin_idx = 0

    for pin_time in sorted_pins:
        while unpin_idx < len(sorted_unpins) and sorted_unpins[unpin_idx] < pin_time:
            unpin_idx += 1
        if unpin_idx >= len(sorted_unpins):
            break
        unpin_time = sorted_unpins[unpin_idx]
        if unpin_time >= pin_time:
            intervals.append((pin_time, unpin_time))
            unpin_idx += 1

    return intervals


def _interval_overlap_duration(
        start: Optional[float], end: Optional[float],
        intervals: List[Tuple[float, float]]) -> Optional[float]:
    """Compute overlap duration between [start, end] and a list of intervals."""
    if start is None or end is None or end < start:
        return None
    total = 0.0
    for s, e in intervals:
        overlap_start = max(start, s)
        overlap_end = min(end, e)
        if overlap_end > overlap_start:
            total += overlap_end - overlap_start
    return total


def _extract_event_time(event: Dict[str, Any], keys: List[str]) -> Optional[float]:
    """Fetch a timestamp-like value from candidate keys in one event."""
    for key in keys:
        value = event.get(key)
        if value is not None:
            return value
    return None


def _extract_optional_numeric(event: Dict[str, Any], keys: List[str]) -> Optional[float]:
    """Fetch optional numeric-like value from candidate keys in one event."""
    for key in keys:
        if key in event and event[key] is not None:
            return event[key]
    return None


def calculate_job_duration(job_history: List[Dict[str, Any]]) -> float:
    """
    Calculate duration for a single job.

    Duration = last Request_departure_time - first Request_arrival_time
    """
    arrival_times = []
    departure_times = []

    for event in job_history:
        if "Request_arrival_time" in event:
            arrival_times.append(event["Request_arrival_time"])
        elif "Request_departure_time" in event:
            departure_times.append(event["Request_departure_time"])

    if not arrival_times or not departure_times:
        return None

    first_arrival = min(arrival_times)
    last_departure = max(departure_times)

    duration = last_departure - first_arrival
    return duration


def calculate_average_duration(timestamps: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Calculate average job duration across all jobs."""
    job_durations = {}
    all_arrival_times = []
    all_departure_times = []

    for job_id, history in timestamps.items():
        duration = calculate_job_duration(history)
        if duration is not None:
            job_durations[job_id] = duration

        # Collect all arrival and departure times across all jobs
        for event in history:
            if "Request_arrival_time" in event:
                all_arrival_times.append(event["Request_arrival_time"])
            elif "Request_departure_time" in event:
                all_departure_times.append(event["Request_departure_time"])

    if not job_durations:
        return {
            "num_jobs": 0,
            "average_duration": 0,
            "total_duration": 0,
            "min_duration": 0,
            "max_duration": 0,
            "median_duration": 0,
            "percentile_95": 0,
            "percentile_99": 0,
            "job_durations": {}
        }

    durations = sorted(job_durations.values())

    # Calculate total_duration as largest departure - smallest arrival
    total_duration = max(all_departure_times) - min(all_arrival_times) if all_arrival_times and all_departure_times else 0

    # Calculate median
    n = len(durations)
    if n % 2 == 0:
        median_duration = (durations[n // 2 - 1] + durations[n // 2]) / 2
    else:
        median_duration = durations[n // 2]

    # Calculate percentiles
    percentile_95 = percentile_sorted(durations, 95)
    percentile_99 = percentile_sorted(durations, 99)

    return {
        "num_jobs": len(job_durations),
        "average_duration": sum(durations) / len(durations),
        "total_duration": total_duration,
        "min_duration": min(durations),
        "max_duration": max(durations),
        "median_duration": median_duration,
        "percentile_95": percentile_95,
        "percentile_99": percentile_99,
        "job_durations": job_durations
    }


def _extract_rounds(
        job_history: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]],
                                                    List[float], List[float]]:
    """Extract round-level timeline and scheduling context from job history."""
    rounds: List[Dict[str, Any]] = []
    pinned_times: List[float] = []
    unpinned_times: List[float] = []

    def _latest_open_round() -> Optional[Dict[str, Any]]:
        for round_obj in reversed(rounds):
            if round_obj.get("departure_time") is None:
                return round_obj
        return rounds[-1] if rounds else None

    for event in job_history:
        if "Request_arrival_time" in event:
            rounds.append({
                "arrival_time": event["Request_arrival_time"],
                "run_start": None,
                "departure_time": None,
                "prompt_length": None,
                "hit_length": None,
                "run_type": None,
                "ttl_estimate": _extract_optional_numeric(
                    event, ["ttl_estimate", "ttl", "estimated_ttl"]),
                "first_token_time": _extract_event_time(
                    event, ["first_token_time", "first_token_ts"]),
                "finish_time": _extract_event_time(
                    event, ["finish_time", "request_finish_time"]),
                "num_generation_tokens": _extract_optional_numeric(
                    event, ["num_generation_tokens", "output_tokens", "gen_tokens"]),
                "total_preempted_block_time": _extract_optional_numeric(
                    event, ["total_preempted_block_time", "preempted_block_time"]),
                "total_remote_kv_wait_time": _extract_optional_numeric(
                    event, ["total_remote_kv_wait_time", "remote_kv_wait_time"]),
                "schedule_skip_count": _extract_optional_numeric(
                    event, ["schedule_skip_count"]),
                "skip_reason_breakdown": event.get("skip_reason_breakdown"),
                "waited_for_remote_kv": event.get("waited_for_remote_kv"),
            })
        elif "waiting_to_running" in event or "evicted_to_running" in event:
            key = "waiting_to_running" if "waiting_to_running" in event else \
                "evicted_to_running"
            if rounds:
                for r in reversed(rounds):
                    if r["run_start"] is None:
                        r["run_start"] = event[key]
                        r["prompt_length"] = _first_not_none(
                            event.get("prompt_length"), r.get("prompt_length"))
                        r["hit_length"] = _first_not_none(
                            event.get("hit_length"), r.get("hit_length"))
                        r["run_type"] = key
                        r["ttl_estimate"] = _first_not_none(
                            r.get("ttl_estimate"),
                            _extract_optional_numeric(
                                event, ["ttl_estimate", "ttl", "estimated_ttl"]))
                        r["first_token_time"] = _first_not_none(
                            r.get("first_token_time"),
                            _extract_event_time(
                                event, ["first_token_time", "first_token_ts"]))
                        r["finish_time"] = _first_not_none(
                            r.get("finish_time"),
                            _extract_event_time(
                                event, ["finish_time", "request_finish_time"]))
                        r["num_generation_tokens"] = _first_not_none(
                            r.get("num_generation_tokens"),
                            _extract_optional_numeric(
                                event,
                                ["num_generation_tokens", "output_tokens", "gen_tokens"]))
                        r["total_preempted_block_time"] = _first_not_none(
                            r.get("total_preempted_block_time"),
                            _extract_optional_numeric(
                                event,
                                ["total_preempted_block_time", "preempted_block_time"]))
                        r["total_remote_kv_wait_time"] = _first_not_none(
                            r.get("total_remote_kv_wait_time"),
                            _extract_optional_numeric(
                                event,
                                ["total_remote_kv_wait_time", "remote_kv_wait_time"]))
                        r["schedule_skip_count"] = _first_not_none(
                            r.get("schedule_skip_count"),
                            _extract_optional_numeric(event, ["schedule_skip_count"]))
                        if r.get("skip_reason_breakdown") is None and \
                                event.get("skip_reason_breakdown") is not None:
                            r["skip_reason_breakdown"] = event.get(
                                "skip_reason_breakdown")
                        r["waited_for_remote_kv"] = _first_not_none(
                            r.get("waited_for_remote_kv"),
                            event.get("waited_for_remote_kv"))
                        break
        elif "Request_departure_time" in event:
            if rounds:
                for r in reversed(rounds):
                    if r["departure_time"] is None:
                        r["departure_time"] = event["Request_departure_time"]
                        r["num_generation_tokens"] = _first_not_none(
                            r.get("num_generation_tokens"),
                            _extract_optional_numeric(
                                event,
                                ["num_generation_tokens", "output_tokens", "gen_tokens"]))
                        r["finish_time"] = _first_not_none(
                            r.get("finish_time"),
                            _extract_event_time(
                                event, ["finish_time", "request_finish_time"]))
                        r["first_token_time"] = _first_not_none(
                            r.get("first_token_time"),
                            _extract_event_time(
                                event, ["first_token_time", "first_token_ts"]))
                        r["ttl_estimate"] = _first_not_none(
                            r.get("ttl_estimate"),
                            _extract_optional_numeric(
                                event, ["ttl_estimate", "ttl", "estimated_ttl"]))
                        break
        elif "pinned_time" in event:
            pinned_times.append(event["pinned_time"])
        elif "unpinned_time" in event:
            unpinned_times.append(event["unpinned_time"])
        else:
            # Handle context events that may carry TTL/first token/finish info.
            target_round = _latest_open_round()
            if target_round is not None:
                ttl_estimate = _extract_optional_numeric(
                    event, ["ttl_estimate", "ttl", "estimated_ttl"])
                if target_round.get("ttl_estimate") is None and ttl_estimate is not None:
                    target_round["ttl_estimate"] = ttl_estimate
                first_token_time = _extract_event_time(
                    event, ["first_token_time", "first_token_ts"])
                if target_round.get("first_token_time") is None and first_token_time is not None:
                    target_round["first_token_time"] = first_token_time
                finish_time = _extract_event_time(
                    event, ["finish_time", "request_finish_time"])
                if target_round.get("finish_time") is None and finish_time is not None:
                    target_round["finish_time"] = finish_time
    return rounds, pinned_times, unpinned_times


def calculate_job_round_metrics(
        timestamps: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Compute round-level metrics per job, including TTL and pause diagnostics."""
    per_job = {}
    for job_id, history in timestamps.items():
        rounds, pinned_times, unpinned_times = _extract_rounds(history)
        pin_intervals = _build_pin_intervals(pinned_times, unpinned_times)

        tool_call_times = []
        waiting_bubbles = []
        recompute_ratios = []
        kv_reuse = []
        tool_pause_kv_retained = []
        ttl_errors = []
        ttl_gap_count = 0
        ttl_theoretical_hit_count = 0
        ttl_actual_hit_count = 0
        ttl_miss_after_pin_count = 0
        ttl_theoretical_hit_but_actual_miss_count = 0
        ttl_wasted_pin_count = 0

        for idx, r in enumerate(rounds):
            if r["arrival_time"] is not None and r["run_start"] is not None:
                waiting_bubbles.append(r["run_start"] - r["arrival_time"])

            if r["prompt_length"]:
                hit_length = r["hit_length"] or 0
                recompute_ratio = max(
                    0.0,
                    (r["prompt_length"] - hit_length) / r["prompt_length"],
                )
                recompute_ratios.append(recompute_ratio)
                kv_reuse.append(hit_length > 0)

            if idx > 0:
                prev = rounds[idx - 1]
                actual_pause = None
                if prev["departure_time"] is not None and r["arrival_time"] is not None:
                    actual_pause = r["arrival_time"] - prev["departure_time"]

                if prev["departure_time"] is not None:
                    if actual_pause is not None:
                        tool_call_times.append(actual_pause)

                pause_start = prev["departure_time"]
                pause_end = r["arrival_time"]
                pinned_duration_actual = _interval_overlap_duration(
                    pause_start, pause_end, pin_intervals)
                ttl_estimate = _first_not_none(
                    r.get("ttl_estimate"), prev.get("ttl_estimate"))
                ttl_error = (actual_pause - ttl_estimate
                             if actual_pause is not None and ttl_estimate is not None
                             else None)
                ttl_relative_error = _safe_div(ttl_error, actual_pause)
                ttl_coverage_margin = (ttl_estimate - actual_pause
                                       if actual_pause is not None and ttl_estimate is not None
                                       else None)
                ttl_theoretical_hit = (actual_pause <= ttl_estimate
                                       if actual_pause is not None and ttl_estimate is not None
                                       else None)
                hit_length = r.get("hit_length") or 0
                ttl_actual_hit = ((actual_pause <= ttl_estimate) and hit_length > 0
                                  if actual_pause is not None and ttl_estimate is not None
                                  else (hit_length > 0 if actual_pause is not None else None))
                ttl_underestimated = (ttl_error > 0 if ttl_error is not None else None)
                ttl_overestimated = (ttl_error < 0 if ttl_error is not None else None)
                ttl_miss_after_pin = (pinned_duration_actual is not None and
                                      pinned_duration_actual > 0 and
                                      hit_length <= 0)
                ttl_theoretical_hit_but_actual_miss = (
                    ttl_theoretical_hit is True and hit_length <= 0)
                ttl_hit_ratio = _safe_div(r.get("hit_length") or 0,
                                          r.get("prompt_length"))
                ttl_wasted_pin_flag = (
                    pinned_duration_actual is not None and
                    pinned_duration_actual > 0 and
                    not (ttl_actual_hit is True)
                )

                r["actual_pause"] = actual_pause
                r["ttl_estimate"] = ttl_estimate
                r["ttl_error"] = ttl_error
                r["ttl_relative_error"] = ttl_relative_error
                r["ttl_coverage_margin"] = ttl_coverage_margin
                r["ttl_theoretical_hit"] = ttl_theoretical_hit
                r["ttl_actual_hit"] = ttl_actual_hit
                r["ttl_underestimated"] = ttl_underestimated
                r["ttl_overestimated"] = ttl_overestimated
                r["ttl_miss_after_pin"] = ttl_miss_after_pin
                r["ttl_theoretical_hit_but_actual_miss"] = \
                    ttl_theoretical_hit_but_actual_miss
                r["pinned_duration_actual"] = pinned_duration_actual
                r["ttl_hit_ratio"] = ttl_hit_ratio
                r["ttl_wasted_pin_flag"] = ttl_wasted_pin_flag

                if actual_pause is not None:
                    ttl_gap_count += 1
                if ttl_error is not None:
                    ttl_errors.append(ttl_error)
                if ttl_theoretical_hit is True:
                    ttl_theoretical_hit_count += 1
                if ttl_actual_hit is True:
                    ttl_actual_hit_count += 1
                if ttl_miss_after_pin:
                    ttl_miss_after_pin_count += 1
                if ttl_theoretical_hit_but_actual_miss:
                    ttl_theoretical_hit_but_actual_miss_count += 1
                if ttl_wasted_pin_flag:
                    ttl_wasted_pin_count += 1

                retained = bool(ttl_actual_hit)
                tool_pause_kv_retained.append(retained)
            else:
                r["actual_pause"] = None
                r["ttl_error"] = None
                r["ttl_relative_error"] = None
                r["ttl_coverage_margin"] = None
                r["ttl_theoretical_hit"] = None
                r["ttl_actual_hit"] = None
                r["ttl_underestimated"] = None
                r["ttl_overestimated"] = None
                r["ttl_miss_after_pin"] = None
                r["ttl_theoretical_hit_but_actual_miss"] = None
                r["pinned_duration_actual"] = None
                r["ttl_hit_ratio"] = _safe_div(r.get("hit_length") or 0,
                                                r.get("prompt_length"))
                r["ttl_wasted_pin_flag"] = None

        ttl_gap_denominator = ttl_gap_count if ttl_gap_count > 0 else 1

        per_job[job_id] = {
            "num_rounds": len(rounds),
            "rounds": rounds,
            "tool_call_times": tool_call_times,
            "waiting_bubbles": waiting_bubbles,
            "prefill_recompute_ratios": recompute_ratios,
            "kv_reuse_flags": kv_reuse,
            "tool_pause_kv_retained": tool_pause_kv_retained,
            "avg_tool_call_time": (sum(tool_call_times) / len(tool_call_times)
                                   if tool_call_times else 0),
            "avg_waiting_bubble": (sum(waiting_bubbles) / len(waiting_bubbles)
                                   if waiting_bubbles else 0),
            "avg_prefill_recompute_ratio": (sum(recompute_ratios) /
                                            len(recompute_ratios)
                                            if recompute_ratios else 0),
            "kv_reuse_rate": (sum(1 for v in kv_reuse if v) / len(kv_reuse)
                              if kv_reuse else 0),
            "tool_pause_kv_retained_rate":
                (sum(1 for v in tool_pause_kv_retained if v) /
                 len(tool_pause_kv_retained)
                 if tool_pause_kv_retained else 0),
            "ttl_gap_count": ttl_gap_count,
            "ttl_errors": ttl_errors,
            "ttl_theoretical_hit_rate": ttl_theoretical_hit_count / ttl_gap_denominator,
            "ttl_actual_hit_rate": ttl_actual_hit_count / ttl_gap_denominator,
            "ttl_miss_after_pin_rate": ttl_miss_after_pin_count / ttl_gap_denominator,
            "ttl_theoretical_hit_but_actual_miss_rate":
                ttl_theoretical_hit_but_actual_miss_count / ttl_gap_denominator,
            "ttl_wasted_pin_rate": ttl_wasted_pin_count / ttl_gap_denominator,
        }
    return per_job


def _build_monitoring_request_index(
        monitoring: Optional[Dict[str, Any]]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Build a best-effort index from monitoring request_stats keyed by (job_id, round_idx)."""
    index: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not monitoring:
        return index

    request_stats = list((monitoring.get("request_stats") or {}).values())
    for rs in request_stats:
        job_key = _first_not_none(
            rs.get("job_id"),
            rs.get("request_id"),
            rs.get("trace_id"),
            rs.get("sample_id"),
        )
        round_idx = _first_not_none(
            rs.get("round_idx"),
            rs.get("turn_idx"),
            rs.get("request_idx"),
        )
        if job_key is None or round_idx is None:
            continue
        index[(str(job_key), int(round_idx))] = rs
    return index


def _build_monitoring_arrival_fallback_index(
        job_round_metrics: Dict[str, Any],
        monitoring: Optional[Dict[str, Any]],
        max_delta_seconds: float = 1.0) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Best-effort fallback matching by arrival_time when IDs are unavailable."""
    if not monitoring:
        return {}

    request_stats = list((monitoring.get("request_stats") or {}).values())
    req_with_arrival = [
        (idx, rs.get("arrival_time"), rs)
        for idx, rs in enumerate(request_stats)
        if rs.get("arrival_time") is not None
    ]
    req_with_arrival.sort(key=lambda x: x[1])

    req_arrivals = [item[1] for item in req_with_arrival]
    req_used = set()

    rounds_with_arrival: List[Tuple[str, int, float]] = []
    for job_id, job_metrics in job_round_metrics.items():
        rounds = job_metrics.get("rounds") or []
        for idx, round_obj in enumerate(rounds):
            arrival_time = round_obj.get("arrival_time")
            if arrival_time is not None:
                rounds_with_arrival.append((str(job_id), idx, arrival_time))

    rounds_with_arrival.sort(key=lambda x: x[2])
    assignments: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for job_id, round_idx, arrival_time in rounds_with_arrival:
        pos = bisect.bisect_left(req_arrivals, arrival_time)
        candidates = []
        for candidate_pos in range(max(0, pos - 8), min(len(req_arrivals), pos + 8)):
            req_idx, req_arrival, req_obj = req_with_arrival[candidate_pos]
            if req_idx in req_used:
                continue
            delta = abs(req_arrival - arrival_time)
            if delta <= max_delta_seconds:
                candidates.append((delta, req_idx, req_obj))
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[0])
        _, matched_req_idx, matched_req_obj = candidates[0]
        req_used.add(matched_req_idx)
        assignments[(job_id, round_idx)] = matched_req_obj

    return assignments


def build_round_records(
        timestamps: Dict[str, List[Dict[str, Any]]],
        job_round_metrics: Dict[str, Any],
        monitoring: Optional[Dict[str, Any]],
        client_output: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Flatten per-job rounds into unified request/round records for diagnosis."""
    del timestamps  # Keeps signature future-proof while preserving compatibility.

    monitoring_index = _build_monitoring_request_index(monitoring)
    monitoring_arrival_fallback = _build_monitoring_arrival_fallback_index(
        job_round_metrics,
        monitoring,
    )
    client_by_response_id: Dict[str, Dict[str, Any]] = {}
    client_by_job_round: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if isinstance(client_output, dict):
        for trajectory in client_output.get("results") or []:
            traj_id = trajectory.get("traj_id")
            for round_pos, client_round in enumerate(trajectory.get("rounds") or []):
                response_id = client_round.get("response_id")
                if response_id is not None:
                    client_by_response_id[str(response_id)] = client_round
                round_idx = client_round.get("round_index", round_pos)
                if traj_id is not None and isinstance(round_idx, int):
                    client_by_job_round[(str(traj_id), round_idx)] = client_round
    records: List[Dict[str, Any]] = []

    for job_id, job_metrics in job_round_metrics.items():
        rounds = job_metrics.get("rounds") or []
        num_rounds = len(rounds)

        for idx, round_obj in enumerate(rounds):
            rs = monitoring_index.get((str(job_id), idx))
            if rs is None:
                rs = monitoring_arrival_fallback.get((str(job_id), idx), {})

            arrival_time = _first_not_none(round_obj.get("arrival_time"), rs.get("arrival_time"))
            run_start = _first_not_none(round_obj.get("run_start"), rs.get("run_start"))
            departure_time = _first_not_none(
                round_obj.get("departure_time"),
                round_obj.get("finish_time"),
                rs.get("finish_time"),
            )
            first_token_time = _first_not_none(round_obj.get("first_token_time"), rs.get("first_token_time"))

            client_key = str(rs.get("request_id") or
                             round_obj.get("request_id") or "")
            client_round = client_by_response_id.get(client_key)
            if client_round is None:
                # Monitoring request_id is not guaranteed to equal the
                # client response_id.  The trajectory id and round index are
                # stable across the client timeline and server timestamps.
                client_round = client_by_job_round.get((str(job_id), idx))
            if client_round is None:
                client_round = {}
            client_request_start = client_round.get("request_start_time")
            proxy_receive = (client_round.get("disagg_route") or {}).get(
                "proxy_req_recv_ts")

            monitored_queue = rs.get("queued_time")
            server_queue_time = (
                float(monitored_queue)
                if isinstance(monitored_queue, (int, float)) and monitored_queue >= 0
                else (run_start - arrival_time
                      if run_start is not None and arrival_time is not None else None))
            client_queue_time = (proxy_receive - client_request_start
                                 if isinstance(proxy_receive, (int, float))
                                 and isinstance(client_request_start, (int, float))
                                 and proxy_receive >= client_request_start else None)
            queue_time = ((client_queue_time or 0.0) + (server_queue_time or 0.0)
                          if client_queue_time is not None or server_queue_time is not None
                          else None)
            monitored_prefill = rs.get("prefill_time")
            prefill_duration = (
                float(monitored_prefill)
                if isinstance(monitored_prefill, (int, float)) and monitored_prefill >= 0
                else (first_token_time - run_start
                      if first_token_time is not None and run_start is not None
                      else None))
            decode_duration = (departure_time - first_token_time
                               if departure_time is not None and first_token_time is not None
                               else None)

            compute_time = _first_not_none(
                prefill_duration,
                (departure_time - run_start
                 if departure_time is not None and run_start is not None else None),
            )
            ttft = (queue_time + compute_time
                    if queue_time is not None and compute_time is not None
                    else _first_not_none(compute_time, queue_time))

            total_preempted_block_time = _first_not_none(
                round_obj.get("total_preempted_block_time"),
                rs.get("total_preempted_block_time"),
                rs.get("preempted_block_time"),
                0,
            )
            total_remote_kv_wait_time = _first_not_none(
                round_obj.get("total_remote_kv_wait_time"),
                rs.get("total_remote_kv_wait_time"),
                rs.get("remote_kv_wait_time"),
                0,
            )
            schedule_skip_count = _first_not_none(
                round_obj.get("schedule_skip_count"),
                rs.get("schedule_skip_count"),
                0,
            )
            skip_reason_breakdown = _first_not_none(
                round_obj.get("skip_reason_breakdown"),
                rs.get("skip_reason_breakdown"),
                {},
            )

            if num_rounds == 1:
                round_type = "first"
            elif idx == 0:
                round_type = "first"
            elif idx == num_rounds - 1:
                round_type = "final"
            elif round_obj.get("actual_pause") is not None:
                round_type = "tool_return"
            else:
                round_type = "middle"

            if round_obj.get("ttl_actual_hit") is True:
                ttl_state = "hit"
            elif round_obj.get("ttl_miss_after_pin") is True:
                ttl_state = "miss_after_pin"
            elif round_obj.get("actual_pause") is not None and \
                    (round_obj.get("pinned_duration_actual") in (0, 0.0, None)):
                ttl_state = "never_pinned"
            else:
                ttl_state = "unknown"

            was_preempted = (
                total_preempted_block_time is not None and total_preempted_block_time > 0
            ) or (round_obj.get("run_type") == "evicted_to_running")

            waited_for_remote_kv = (
                (total_remote_kv_wait_time is not None and total_remote_kv_wait_time > 0) or
                bool(round_obj.get("waited_for_remote_kv"))
            )

            prompt_length = _first_not_none(
                round_obj.get("prompt_length"), rs.get("num_prompt_tokens"))
            hit_length = _first_not_none(
                round_obj.get("hit_length"), rs.get("hit_length"), 0)
            num_generation_tokens = _first_not_none(
                round_obj.get("num_generation_tokens"), rs.get("num_generation_tokens"))

            record = {
                "job_id": job_id,
                "round_idx": idx,
                "arrival_time": arrival_time,
                "run_start": run_start,
                "departure_time": departure_time,
                "prompt_length": prompt_length,
                "hit_length": hit_length,
                "run_type": round_obj.get("run_type"),
                "ttft": ttft,
                "queue_time": queue_time,
                "client_queue_time": client_queue_time,
                "server_queue_time": server_queue_time,
                "compute_time": compute_time,
                "decode_duration": decode_duration,
                "total_preempted_block_time": total_preempted_block_time,
                "total_remote_kv_wait_time": total_remote_kv_wait_time,
                "schedule_skip_count": schedule_skip_count,
                "skip_reason_breakdown": skip_reason_breakdown,
                "actual_pause": round_obj.get("actual_pause"),
                "ttl_estimate": round_obj.get("ttl_estimate"),
                "ttl_error": round_obj.get("ttl_error"),
                "ttl_relative_error": round_obj.get("ttl_relative_error"),
                "ttl_coverage_margin": round_obj.get("ttl_coverage_margin"),
                "ttl_theoretical_hit": round_obj.get("ttl_theoretical_hit"),
                "ttl_actual_hit": round_obj.get("ttl_actual_hit"),
                "ttl_underestimated": round_obj.get("ttl_underestimated"),
                "ttl_overestimated": round_obj.get("ttl_overestimated"),
                "ttl_miss_after_pin": round_obj.get("ttl_miss_after_pin"),
                "ttl_theoretical_hit_but_actual_miss":
                    round_obj.get("ttl_theoretical_hit_but_actual_miss"),
                "pinned_duration_actual": round_obj.get("pinned_duration_actual"),
                "ttl_hit_ratio": _first_not_none(
                    round_obj.get("ttl_hit_ratio"),
                    _safe_div(hit_length or 0, prompt_length),
                ),
                "ttl_wasted_pin_flag": round_obj.get("ttl_wasted_pin_flag"),
                "round_type": round_type,
                "ttl_state": ttl_state,
                "was_preempted": was_preempted,
                "waited_for_remote_kv": waited_for_remote_kv,
                "prompt_bucket": _prompt_bucket(prompt_length),
                "gen_bucket": _gen_bucket(num_generation_tokens),
                "tool_time_bucket": _tool_time_bucket(round_obj.get("actual_pause")),
            }
            records.append(record)

    return records


def _build_round_record_index(
        round_records: List[Dict[str, Any]]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Index round records by (job_id, round_idx)."""
    indexed: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for record in round_records:
        job_id = record.get("job_id")
        round_idx = _safe_int(record.get("round_idx"))
        if job_id is None or round_idx is None:
            continue
        indexed[(str(job_id), round_idx)] = record
    return indexed


def build_decode_to_next_prefill_start_breakdown(
    round_records: List[Dict[str, Any]],
    client_output: Optional[Dict[str, Any]],
    decode_round_records: Optional[List[Dict[str, Any]]] = None,
    decode_monitoring: Optional[Dict[str, Any]] = None,
    allow_approximate_decode_finish: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build four-stage breakdown for decode-end -> next-prefill-start.

    Stage 1: decode finish -> client receives response end.
    Stage 2: client simulated tool call sleep.
    Stage 3: client sends next request -> proxy receives request.
    Stage 4: proxy receives request -> prefill starts running.
    """
    if not client_output:
        return None

    trajectories = client_output.get("results")
    if not isinstance(trajectories, list):
        return None

    config = client_output.get("config")
    if not isinstance(config, dict):
        config = {}
    preferred_job_id_field = config.get("job_id_field")
    if preferred_job_id_field not in ("traj_id", "instance_id"):
        preferred_job_id_field = "traj_id"

    round_record_index = _build_round_record_index(round_records)
    decode_round_record_index = _build_round_record_index(decode_round_records
                                                          or [])
    decode_finish_by_request_id: Dict[str, float] = {}
    decode_finish_by_proxy_request_id: Dict[str, float] = {}
    if isinstance(decode_monitoring, dict):
        request_stats = decode_monitoring.get("request_stats")
        if isinstance(request_stats, dict):
            for request_key, stat_obj in request_stats.items():
                if not isinstance(stat_obj, dict):
                    continue
                finish_time = _safe_float(stat_obj.get("finish_time"))
                if finish_time is None:
                    continue
                request_id = _first_not_none(stat_obj.get("request_id"),
                                             request_key)
                if request_id is not None:
                    request_id_str = str(request_id)
                    decode_finish_by_request_id[request_id_str] = finish_time
                    if request_id_str.startswith("chatcmpl-"):
                        decode_finish_by_proxy_request_id.setdefault(
                            request_id_str[len("chatcmpl-"):], finish_time)

                proxy_request_id = stat_obj.get("proxy_request_id")
                if proxy_request_id is not None:
                    decode_finish_by_proxy_request_id[str(
                        proxy_request_id)] = finish_time

        request_meta = decode_monitoring.get("request_meta")
        if isinstance(request_meta, dict):
            for request_key, meta_obj in request_meta.items():
                if not isinstance(meta_obj, dict):
                    continue
                proxy_request_id = meta_obj.get("proxy_request_id")
                if proxy_request_id is None:
                    continue
                finish_time = decode_finish_by_request_id.get(str(request_key))
                if finish_time is None:
                    request_id = meta_obj.get("request_id")
                    if request_id is not None:
                        finish_time = decode_finish_by_request_id.get(
                            str(request_id))
                if finish_time is not None:
                    decode_finish_by_proxy_request_id.setdefault(
                        str(proxy_request_id), finish_time)
    stage_values: Dict[str, List[float]] = {
        "decode_to_client_response_end_s": [],
        "client_tool_sleep_s": [],
        "client_send_to_proxy_receive_s": [],
        "proxy_receive_to_prefill_run_start_s": [],
        "total_decode_to_next_prefill_start_s": [],
        "observed_decode_to_next_prefill_start_s": [],
    }
    queue_by_next_round: Dict[int, List[float]] = {}
    transition_records: List[Dict[str, Any]] = []

    transitions_scanned = 0
    transitions_with_round_match = 0
    transitions_complete = 0
    transitions_with_stage4_queue = 0

    for trajectory in trajectories:
        if not isinstance(trajectory, dict):
            continue
        rounds = trajectory.get("rounds")
        if not isinstance(rounds, list) or len(rounds) < 2:
            continue

        job_id_candidates: List[str] = []
        for key in (preferred_job_id_field, "traj_id", "instance_id"):
            value = trajectory.get(key)
            if value is None:
                continue
            candidate = str(value)
            if candidate and candidate not in job_id_candidates:
                job_id_candidates.append(candidate)
        if not job_id_candidates:
            continue

        for idx in range(len(rounds) - 1):
            current = rounds[idx]
            nxt = rounds[idx + 1]
            if not isinstance(current, dict) or not isinstance(nxt, dict):
                continue

            transitions_scanned += 1

            from_round_idx = _safe_int(
                _first_not_none(current.get("assistant_round_index"),
                                current.get("round_index"), idx))
            to_round_idx = _safe_int(
                _first_not_none(nxt.get("assistant_round_index"),
                                nxt.get("round_index"), idx + 1))
            if from_round_idx is None or to_round_idx is None:
                continue

            matched_job_id = None
            matched_round = None
            for job_id in job_id_candidates:
                maybe_round = round_record_index.get((job_id, to_round_idx))
                if maybe_round is not None:
                    matched_job_id = job_id
                    matched_round = maybe_round
                    break

            if matched_round is None or matched_job_id is None:
                continue
            transitions_with_round_match += 1

            decode_finish = _safe_float(current.get("decode_server_finish_time"))
            decode_finish_source = None
            if decode_finish is not None:
                decode_finish_source = "client_monitoring_enrich"
            client_response_end = _safe_float(current.get("request_end_time"))
            stage_decode_to_client_end = None

            stage_client_sleep = _safe_float(current.get("actual_sleep_time_s"))
            if stage_client_sleep is None:
                stage_client_sleep = _safe_float(
                    current.get("client_inter_round_gap_to_next_request_s"))

            route = nxt.get("disagg_route")
            proxy_recv = None
            if isinstance(route, dict):
                proxy_recv = _safe_float(route.get("proxy_req_recv_ts"))
            if proxy_recv is None:
                proxy_recv = _safe_float(nxt.get("proxy_req_recv_ts"))

            stage_client_to_proxy = _safe_float(
                nxt.get("client_send_to_proxy_receive_s"))
            if stage_client_to_proxy is None:
                next_request_start = _safe_float(nxt.get("request_start_time"))
                if proxy_recv is not None and next_request_start is not None:
                    stage_client_to_proxy = proxy_recv - next_request_start

            if decode_finish is None:
                response_id = current.get("response_id")
                if response_id is not None:
                    decode_finish = decode_finish_by_request_id.get(
                        str(response_id))
                    if decode_finish is not None:
                        decode_finish_source = "decode_monitoring_request_id"

            if decode_finish is None:
                current_route = current.get("disagg_route")
                proxy_request_id = None
                if isinstance(current_route, dict):
                    proxy_request_id = current_route.get("proxy_request_id")
                if proxy_request_id is None and isinstance(route, dict):
                    proxy_request_id = route.get("proxy_request_id")
                if proxy_request_id is not None:
                    decode_finish = decode_finish_by_proxy_request_id.get(
                        str(proxy_request_id))
                    if decode_finish is not None:
                        decode_finish_source = "decode_monitoring_proxy_request_id"

            if decode_finish is None and allow_approximate_decode_finish \
                    and decode_round_record_index:
                decode_round = decode_round_record_index.get(
                    (matched_job_id, from_round_idx))
                if decode_round is not None:
                    decode_finish = _safe_float(
                        _first_not_none(
                            decode_round.get("departure_time"),
                            decode_round.get("finish_time"),
                        ))
                    if decode_finish is not None:
                        decode_finish_source = "decode_scheduler_round_departure"

            if decode_finish is not None and client_response_end is not None:
                stage_decode_to_client_end = client_response_end - decode_finish

            prefill_run_start = _safe_float(matched_round.get("run_start"))
            stage_proxy_to_prefill_start = None
            if proxy_recv is not None and prefill_run_start is not None:
                stage_proxy_to_prefill_start = prefill_run_start - proxy_recv
            if stage_proxy_to_prefill_start is None:
                proxy_to_arrival = _safe_float(
                    nxt.get("proxy_receive_to_prefill_arrival_s"))
                queue_wait = _safe_float(
                    matched_round.get("server_queue_time"))
                if proxy_to_arrival is not None and queue_wait is not None:
                    stage_proxy_to_prefill_start = proxy_to_arrival + queue_wait

            # Stage-4 queue samples can be useful even when other stages are
            # unavailable (e.g., interrupted client output without full joins).
            if (stage_proxy_to_prefill_start is not None
                    and stage_proxy_to_prefill_start >= 0):
                queue_by_next_round.setdefault(to_round_idx, []).append(
                    stage_proxy_to_prefill_start)
                transitions_with_stage4_queue += 1

            observed_total = None
            if decode_finish is not None and prefill_run_start is not None:
                observed_total = prefill_run_start - decode_finish

            segments = [
                stage_decode_to_client_end,
                stage_client_sleep,
                stage_client_to_proxy,
                stage_proxy_to_prefill_start,
            ]
            if any(seg is None for seg in segments):
                continue
            if any(seg < 0 for seg in segments):
                continue
            if observed_total is not None and observed_total < 0:
                continue

            transitions_complete += 1
            total = sum(segments)

            stage_values["decode_to_client_response_end_s"].append(
                stage_decode_to_client_end)
            stage_values["client_tool_sleep_s"].append(stage_client_sleep)
            stage_values["client_send_to_proxy_receive_s"].append(
                stage_client_to_proxy)
            stage_values["proxy_receive_to_prefill_run_start_s"].append(
                stage_proxy_to_prefill_start)
            stage_values["total_decode_to_next_prefill_start_s"].append(total)
            if observed_total is not None:
                stage_values["observed_decode_to_next_prefill_start_s"].append(
                    observed_total)

            transition_records.append({
                "job_id": matched_job_id,
                "from_round_idx": from_round_idx,
                "to_round_idx": to_round_idx,
                "decode_finish_source": decode_finish_source,
                "decode_to_client_response_end_s": stage_decode_to_client_end,
                "client_tool_sleep_s": stage_client_sleep,
                "client_send_to_proxy_receive_s": stage_client_to_proxy,
                "proxy_receive_to_prefill_run_start_s":
                    stage_proxy_to_prefill_start,
                "total_decode_to_next_prefill_start_s": total,
                "observed_decode_to_next_prefill_start_s": observed_total,
            })

    stage_distributions = {
        key: summarize_distribution(values)
        for key, values in stage_values.items()
    }

    gantt_snapshots: Dict[str, Dict[str, float]] = {}
    for metric_name in ("mean", "p50", "p95"):
        gantt_snapshots[metric_name] = {
            "decode_to_client_response_end_s":
                stage_distributions["decode_to_client_response_end_s"][metric_name],
            "client_tool_sleep_s":
                stage_distributions["client_tool_sleep_s"][metric_name],
            "client_send_to_proxy_receive_s":
                stage_distributions["client_send_to_proxy_receive_s"][metric_name],
            "proxy_receive_to_prefill_run_start_s":
                stage_distributions["proxy_receive_to_prefill_run_start_s"][metric_name],
            "total_decode_to_next_prefill_start_s":
                stage_distributions["total_decode_to_next_prefill_start_s"][metric_name],
        }

    queue_time_by_next_round = []
    for round_idx in sorted(queue_by_next_round):
        dist = summarize_distribution(queue_by_next_round[round_idx])
        queue_time_by_next_round.append({
            "next_round_idx": round_idx,
            "count": dist["count"],
            "mean": dist["mean"],
            "p50": dist["p50"],
            "p95": dist["p95"],
            "min": dist["min"],
            "max": dist["max"],
        })

    return {
        "description": (
            "Breakdown of decode-end to next-prefill-start latency into four "
            "stages: decode->client_end, client_sleep, client->proxy, "
            "proxy->prefill_start."
        ),
        "stage_order": [
            "decode_to_client_response_end_s",
            "client_tool_sleep_s",
            "client_send_to_proxy_receive_s",
            "proxy_receive_to_prefill_run_start_s",
        ],
        "transitions_scanned": transitions_scanned,
        "transitions_with_prefill_round_match": transitions_with_round_match,
        "transitions_complete": transitions_complete,
        "transitions_with_stage4_queue": transitions_with_stage4_queue,
        "client_job_id_field": preferred_job_id_field,
        "stage_distributions_seconds": stage_distributions,
        "gantt_snapshots_seconds": gantt_snapshots,
        "queue_time_by_next_round_seconds": queue_time_by_next_round,
        "records": transition_records,
    }


def summarize_records_by_group(
        records: List[Dict[str, Any]], group_key: str,
        numeric_fields: List[str]) -> Dict[str, Any]:
    """Summarize numeric fields by a categorical group key over round records."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for record in records:
        group_value = record.get(group_key)
        group_name = str(group_value) if group_value is not None else "unknown"
        if group_name not in grouped:
            grouped[group_name] = {"count": 0}
            for field in numeric_fields:
                grouped[group_name][field] = []

        grouped[group_name]["count"] += 1
        for field in numeric_fields:
            value = record.get(field)
            if isinstance(value, (int, float)):
                grouped[group_name][field].append(value)

    summary: Dict[str, Any] = {}
    for group_name, stats in grouped.items():
        summary[group_name] = {"count": stats["count"]}
        for field in numeric_fields:
            summary[group_name][field] = summarize_distribution(stats[field])
    return summary


def summarize_ttl_metrics(round_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate TTL estimation quality metrics across all round gaps."""
    ttl_error_values = [
        r["ttl_error"] for r in round_records
        if isinstance(r.get("ttl_error"), (int, float))
    ]
    ttl_gap_records = [r for r in round_records if r.get("actual_pause") is not None]
    ttl_gap_count = len(ttl_gap_records)

    def _rate(flag_key: str) -> float:
        if ttl_gap_count == 0:
            return 0.0
        return sum(1 for r in ttl_gap_records if r.get(flag_key) is True) / ttl_gap_count

    return {
        "ttl_error_distribution": summarize_distribution(ttl_error_values),
        "theoretical_hit_rate": _rate("ttl_theoretical_hit"),
        "actual_hit_rate": _rate("ttl_actual_hit"),
        "miss_after_pin_rate": _rate("ttl_miss_after_pin"),
        "theoretical_hit_but_actual_miss_rate": _rate(
            "ttl_theoretical_hit_but_actual_miss"),
        "wasted_pin_rate": _rate("ttl_wasted_pin_flag"),
        "ttl_gap_count": ttl_gap_count,
    }


def build_tail_analysis(
        round_records: List[Dict[str, Any]], top_k: int = 20) -> Dict[str, Any]:
    """Build top-k slow request diagnostics for TTFT, queue, and compute."""
    fields_to_keep = [
        "job_id",
        "round_idx",
        "ttft",
        "queue_time",
        "compute_time",
        "client_queue_time",
        "server_queue_time",
        "decode_duration",
        "actual_pause",
        "ttl_estimate",
        "ttl_error",
        "ttl_state",
        "round_type",
        "prompt_length",
        "hit_length",
        "ttl_hit_ratio",
        "run_type",
        "was_preempted",
        "waited_for_remote_kv",
        "schedule_skip_count",
    ]

    def _top_by(metric_key: str) -> List[Dict[str, Any]]:
        eligible = [
            r for r in round_records
            if isinstance(r.get(metric_key), (int, float))
        ]
        eligible.sort(key=lambda x: x.get(metric_key, 0), reverse=True)
        top = eligible[:top_k]
        return [{k: row.get(k) for k in fields_to_keep} for row in top]

    return {
        "top_ttft_requests": _top_by("ttft"),
        "top_queue_requests": _top_by("queue_time"),
        "top_compute_requests": _top_by("compute_time"),
    }


def calculate_monitoring_metrics(
    monitoring: Optional[Dict[str, Any]],
    timestamps: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    instance_role: Optional[str] = None) -> Dict[str, Any]:
    if not monitoring:
        monitoring = {}

    request_stats = list((monitoring.get("request_stats") or {}).values())
    scheduler_stats = monitoring.get("scheduler_stats") or []
    iteration_stats = monitoring.get("iteration_stats") or []

    ttft_values = []
    tbt_values = []
    total_gen_tokens = 0
    arrival_times = []
    finish_times = []

    for rs in request_stats:
        # TTFT chart semantic in this repo: prefill execution time only
        # (scheduled/run start -> first token), excluding queueing delay.
        # Decode role should not emit TTFT values.
        if instance_role != "decode" and rs.get("prefill_time") is not None:
            ttft_values.append(rs["prefill_time"])
        decode_time = rs.get("decode_time")
        num_gen = rs.get("num_generation_tokens", 0)
        if decode_time is not None and num_gen and num_gen > 1:
            tbt_values.append(decode_time / (num_gen - 1))
        if rs.get("num_generation_tokens") is not None:
            total_gen_tokens += rs["num_generation_tokens"]
        if rs.get("arrival_time") is not None:
            arrival_times.append(rs["arrival_time"])
        if rs.get("finish_time") is not None:
            finish_times.append(rs["finish_time"])

    duration = 0.0
    if arrival_times and finish_times:
        duration = max(finish_times) - min(arrival_times)

    request_throughput = (len(request_stats) / duration
                          if duration > 0 else 0)
    output_throughput = (total_gen_tokens / duration
                         if duration > 0 else 0)

    kv_usage = [s.get("kv_cache_usage", 0) for s in scheduler_stats]
    kv_usage_pct = [v * 100 for v in kv_usage]

    prefix_queries = sum(
        s.get("prefix_cache_queries", 0) for s in scheduler_stats)
    prefix_hits = sum(
        s.get("prefix_cache_hits", 0) for s in scheduler_stats)

    num_running = [s.get("num_running", 0) for s in scheduler_stats]
    num_waiting = [s.get("num_waiting", 0) for s in scheduler_stats]
    num_waiting_remote = [
        s.get("num_waiting_for_remote_kvs", 0) for s in scheduler_stats
    ]
    num_preempted = [s.get("num_preempted", 0) for s in scheduler_stats]
    num_swapped = [a + b for a, b in zip(num_waiting_remote, num_preempted)]

    result = {
        "ttft_seconds": summarize_distribution(ttft_values),
        "tbt_seconds": summarize_distribution(tbt_values),
        "request_throughput_rps": request_throughput,
        "output_throughput_tps": output_throughput,
        "kv_cache_usage_percent": summarize_distribution(kv_usage_pct),
        "prefix_cache_totals": {
            "queries": prefix_queries,
            "hits": prefix_hits,
            "hit_rate": (prefix_hits / prefix_queries
                         if prefix_queries > 0 else 0),
        },
        "num_requests_running": summarize_distribution(num_running),
        "num_requests_waiting": summarize_distribution(num_waiting),
        "num_requests_waiting_for_remote_kvs": summarize_distribution(
            num_waiting_remote),
        "num_requests_preempted": summarize_distribution(num_preempted),
        "num_requests_swapped": summarize_distribution(num_swapped),
        "scheduler_stats": scheduler_stats,
        "iteration_stats": iteration_stats,
    }

    # Fallback path for disaggregated runs where request_stats may be empty
    # in scheduler-side dump files.
    if timestamps:
        fallback_stage_latency = []
        fallback_prefill_latency = []
        fallback_decode_tbt = []
        fallback_total_gen_tokens = 0
        fallback_arrivals = []
        fallback_departures = []

        for history in timestamps.values():
            rounds, _, _ = _extract_rounds(history)
            for round_obj in rounds:
                arrival_time = round_obj.get("arrival_time")
                run_start = round_obj.get("run_start")
                first_token_time = round_obj.get("first_token_time")
                departure_time = round_obj.get("departure_time")
                num_gen = round_obj.get("num_generation_tokens")

                if arrival_time is not None:
                    fallback_arrivals.append(arrival_time)
                if departure_time is not None:
                    fallback_departures.append(departure_time)

                if arrival_time is not None and departure_time is not None:
                    stage_latency = departure_time - arrival_time
                    if stage_latency >= 0:
                        fallback_stage_latency.append(stage_latency)

                if instance_role == "prefill" and run_start is not None:
                    prefill_end = None
                    if first_token_time is not None and first_token_time >= run_start:
                        prefill_end = first_token_time
                    elif departure_time is not None and departure_time >= run_start:
                        # Legacy timestamps may miss first_token_time.
                        prefill_end = departure_time
                    if prefill_end is not None:
                        fallback_prefill_latency.append(prefill_end - run_start)

                if instance_role == "decode" and \
                        run_start is not None and departure_time is not None and \
                        departure_time >= run_start:
                    decode_duration = departure_time - run_start
                    if isinstance(num_gen, (int, float)) and num_gen > 0:
                        fallback_decode_tbt.append(decode_duration / num_gen)
                        fallback_total_gen_tokens += num_gen
                    else:
                        # Legacy files may not have num_generation_tokens.
                        # Keep chart non-empty with a conservative fallback.
                        fallback_decode_tbt.append(decode_duration)

        # TTFT fallback semantics for prefill role.
        if instance_role == "prefill" and \
                result["ttft_seconds"].get("count", 0) == 0 and fallback_prefill_latency:
            result["ttft_seconds"] = summarize_distribution(
                fallback_prefill_latency)

        # TBT fallback semantics for decode role.
        if instance_role == "decode" and \
                result["tbt_seconds"].get("count", 0) == 0 and fallback_decode_tbt:
            result["tbt_seconds"] = summarize_distribution(fallback_decode_tbt)

        # Throughput fallback if request_stats were empty.
        if result.get("request_throughput_rps", 0) == 0 and \
                fallback_arrivals and fallback_departures:
            total_window = max(fallback_departures) - min(fallback_arrivals)
            if total_window > 0:
                req_count = len(fallback_departures)
                result["request_throughput_rps"] = req_count / total_window
                if result.get("output_throughput_tps", 0) == 0 and fallback_total_gen_tokens > 0:
                    result["output_throughput_tps"] = fallback_total_gen_tokens / total_window

        result["metric_fallback"] = {
            "used_scheduler_fallback": True,
            "instance_role": instance_role,
            "ttft_semantics": "client_request_start_to_prefill_end",
            "queue_semantics": "client_queue_plus_server_queue",
            "compute_semantics": "admit_to_prefill_end",
            "tbt_semantics": (
                "decode_stage_duration_div_num_generation_tokens "
                "(or decode_stage_duration if token count missing)"),
        }

    return result


def calculate_experiment_metrics(
        client_output: Optional[Dict[str, Any]],
        prefill_monitoring: Optional[Dict[str, Any]],
        decode_monitorings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build report-facing task and end-to-end metrics for one 1P3D run."""
    if not client_output or not isinstance(client_output.get("results"), list):
        return {}

    trajectories = [r for r in client_output["results"] if isinstance(r, dict)]
    rounds = [
        row for trajectory in trajectories
        for row in (trajectory.get("rounds") or []) if isinstance(row, dict)
    ]
    if not trajectories:
        return {}

    starts = [float(r["start_time"]) for r in trajectories
              if isinstance(r.get("start_time"), (int, float))]
    ends = [float(r["end_time"]) for r in trajectories
            if isinstance(r.get("end_time"), (int, float))]
    wall_s = max(ends) - min(starts) if starts and ends else 0.0

    comparisons = [r.get("comparison") or {} for r in rounds]
    strict_matches = sum(bool(c.get("exact_match")) for c in comparisons)
    normalized_matches = sum(bool(c.get("normalized_match"))
                             for c in comparisons)
    success_count = sum(bool(r.get("success")) for r in trajectories)
    completed_rounds = sum(int(r.get("num_rounds_completed") or 0)
                           for r in trajectories)
    requested_rounds = sum(int(r.get("num_rounds_requested") or 0)
                           for r in trajectories)

    prompt_tokens = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0)
                        for r in rounds)
    completion_tokens = sum(
        int((r.get("usage") or {}).get("completion_tokens") or 0)
        for r in rounds)

    prefill_stats = list(
        ((prefill_monitoring or {}).get("request_stats") or {}).values())
    prefill_by_id = {
        str(r.get("request_id")): r for r in prefill_stats
        if r.get("request_id") is not None
    }

    decode_stats: Dict[str, Dict[str, Any]] = {}
    for monitoring in decode_monitorings:
        for request_id, row in (monitoring.get("request_stats") or {}).items():
            if isinstance(row, dict):
                decode_stats[str(request_id)] = row

    ttft_values = []
    client_queue_values = []
    server_queue_values = []
    queue_values = []
    compute_values = []
    decode_times = []
    itl_values = []
    for row in rounds:
        route = row.get("disagg_route") or {}
        proxy_recv = route.get("proxy_req_recv_ts")
        request_start = row.get("request_start_time")
        prefill = prefill_by_id.get(str(row.get("response_id") or ""), {})
        server_queue = prefill.get("queued_time")
        compute = prefill.get("prefill_time")
        if isinstance(proxy_recv, (int, float)):
            if isinstance(request_start, (int, float)):
                value = float(proxy_recv) - float(request_start)
                if value >= 0:
                    client_queue_values.append(value)
        if isinstance(server_queue, (int, float)) and server_queue >= 0:
            server_queue_values.append(float(server_queue))
        if isinstance(compute, (int, float)) and compute >= 0:
            compute_values.append(float(compute))
        if isinstance(request_start, (int, float)) and \
                isinstance(proxy_recv, (int, float)) and \
                isinstance(server_queue, (int, float)) and \
                isinstance(compute, (int, float)):
            queue = (float(proxy_recv) - float(request_start)
                     + float(server_queue))
            if queue >= 0:
                queue_values.append(queue)
                ttft_values.append(queue + float(compute))

        decode = decode_stats.get(str(row.get("response_id") or ""))
        if decode is None:
            continue
        decode_time = decode.get("decode_time")
        num_gen = decode.get("num_generation_tokens")
        if isinstance(decode_time, (int, float)) and decode_time >= 0:
            decode_times.append(float(decode_time))
            if isinstance(num_gen, (int, float)) and num_gen > 1:
                itl_values.append(float(decode_time) / (float(num_gen) - 1))

    round_latencies = [float(r["request_latency_s"]) for r in rounds
                       if isinstance(r.get("request_latency_s"), (int, float))]
    task_durations = [float(r["duration_s"]) for r in trajectories
                      if isinstance(r.get("duration_s"), (int, float))]
    count_rounds = len(rounds)
    return {
        "source_client_output": client_output.get("config", {}).get(
            "output_dir"),
        "run_status": client_output.get("run_status"),
        "workload": {
            "trace_path": client_output.get("config", {}).get("trace_path"),
            "dispatch_mode": client_output.get("config", {}).get(
                "dispatch_mode"),
            "jps": client_output.get("config", {}).get("jps"),
            "wall_time_s": wall_s,
        },
        "task": {
            "trajectories": len(trajectories),
            "successes": success_count,
            "failures": len(trajectories) - success_count,
            "success_rate": success_count / len(trajectories),
            "requested_rounds": requested_rounds,
            "completed_rounds": completed_rounds,
            "average_rounds": completed_rounds / len(trajectories),
            "duration_s": summarize_distribution(task_durations),
            "strict_output_matches": strict_matches,
            "strict_output_match_rate": (
                strict_matches / count_rounds if count_rounds else 0),
            "normalized_output_matches": normalized_matches,
            "normalized_output_match_rate": (
                normalized_matches / count_rounds if count_rounds else 0),
        },
        "service": {
            "round_requests": count_rounds,
            "request_throughput_rps": (
                count_rounds / wall_s if wall_s > 0 else 0),
            "trajectory_throughput_rps": (
                len(trajectories) / wall_s if wall_s > 0 else 0),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_throughput_tps": (
                prompt_tokens / wall_s if wall_s > 0 else 0),
            "completion_throughput_tps": (
                completion_tokens / wall_s if wall_s > 0 else 0),
            "total_token_throughput_tps": (
                (prompt_tokens + completion_tokens) / wall_s
                if wall_s > 0 else 0),
            "ttft_s": summarize_distribution(ttft_values),
            "queue_s": summarize_distribution(queue_values),
            "client_queue_s": summarize_distribution(client_queue_values),
            "server_queue_s": summarize_distribution(server_queue_values),
            "compute_s": summarize_distribution(compute_values),
            "decode_s": summarize_distribution(decode_times),
            "itl_s": summarize_distribution(itl_values),
            "decode_requests_matched": len(decode_times),
        },
    }


def calculate_storage_metrics(log_dir: Optional[Path]) -> Dict[str, Any]:
    """Parse cumulative arena/SSD counters and residual promote latency."""
    if log_dir is None or not log_dir.is_dir():
        return {}
    log_paths = sorted(log_dir.glob("*prod_[123].log"))
    prefill_path = log_dir / "prefill_prod_1.log"
    if not prefill_path.exists():
        return {}

    final_stats = []
    total_dedup_hit = 0
    total_dedup_miss = 0
    total_capture_blocks = 0
    total_ssd_writes = 0
    total_ssd_hits = 0
    for path in log_paths:
        lines = path.read_text(errors="ignore").splitlines()
        line = next((x for x in reversed(lines)
                     if "ARENA-STAT[licht_round_kv]" in x), None)
        if line is None:
            continue
        dedup = re.search(r"dedup\(hit=(\d+) miss=(\d+)\)", line)
        capture = re.search(
            r"capture\(ok=(\d+) blk=(\d+) drop=(\d+).*?"
            r"ssd\(wrote=(\d+) hit=(\d+) free=(-?\d+)\)", line)
        if dedup:
            hit, miss = map(int, dedup.groups())
            total_dedup_hit += hit
            total_dedup_miss += miss
        if capture:
            _ok, blocks, _drop, writes, hits, _free = map(
                int, capture.groups())
            total_capture_blocks += blocks
            total_ssd_writes += writes
            total_ssd_hits += hits
        final_stats.append({"log": path.name, "line": line})

    prefill_lines = prefill_path.read_text(errors="ignore").splitlines()
    cpu_utilization = []
    for line in prefill_lines:
        match = re.search(
            r"ARENA-STAT\[licht_round_kv\] free=(\d+)/(\d+)", line)
        if match:
            free, total = map(int, match.groups())
            if total > 0:
                cpu_utilization.append((1.0 - free / total) * 100.0)

    ssd_line = next((x for x in reversed(prefill_lines)
                     if "ARENA-STAT[licht_ssd_meta]" in x), None)
    ssd = {}
    if ssd_line:
        match = re.search(r"free=(\d+)/(\d+)", ssd_line)
        if match:
            free, total = map(int, match.groups())
            used = total - free
            ssd = {
                "used_blocks": used,
                "total_blocks": total,
                "utilization_percent": used / total * 100 if total else 0,
                "used_gib_assuming_8mib_blocks": used / 128.0,
                "total_gib_assuming_8mib_blocks": total / 128.0,
            }

    historical_line = next((x for x in reversed(prefill_lines)
                            if "Historical prefix reuse rate:" in x), None)
    historical_rate = None
    scheduler_rate = None
    if historical_line:
        match = re.search(r"Scheduler prefix hit rate: ([0-9.]+)%.*?"
                          r"Historical prefix reuse rate: ([0-9.]+)%",
                          historical_line)
        if match:
            scheduler_rate = float(match.group(1)) / 100.0
            historical_rate = float(match.group(2)) / 100.0

    promote_ms = []
    landing_wait_ms = []
    ssd_read_ms = []
    ssd_read_blocks = []
    for line in prefill_lines:
        match = re.search(
            r"round-kv PROMOTE ok .*? ms=(\d+).*?"
            r"landing_wait_ms=([0-9.]+).*?ssd_read_ms=([0-9.]+)"
            r"(?:.*?ssd_read_blocks=(\d+))?", line)
        if match:
            promote_ms.append(float(match.group(1)))
            landing_wait_ms.append(float(match.group(2)))
            ssd_read_ms.append(float(match.group(3)))
            ssd_read_blocks.append(int(match.group(4) or 0))

    dedup_total = total_dedup_hit + total_dedup_miss
    ssd_dedup_total = total_ssd_writes + total_ssd_hits
    shutdown_marker = next(
        (index for index, line in enumerate(prefill_lines)
         if "Shutting down FastAPI HTTP server" in line
         or "Launcher cleanup triggered" in line),
        len(prefill_lines),
    )
    runtime_lines = prefill_lines[:shutdown_marker]
    shutdown_lines = prefill_lines[shutdown_marker:]
    return {
        "source_log_dir": str(log_dir),
        "cpu_arena_utilization_percent": summarize_distribution(
            cpu_utilization),
        "content_address_dedup": {
            "hits": total_dedup_hit,
            "misses": total_dedup_miss,
            "hit_rate": total_dedup_hit / dedup_total if dedup_total else 0,
        },
        "ssd_capture_dedup": {
            "capture_blocks": total_capture_blocks,
            "unique_write_blocks": total_ssd_writes,
            "dedup_hit_blocks": total_ssd_hits,
            "hit_rate": total_ssd_hits / ssd_dedup_total
            if ssd_dedup_total else 0,
        },
        "ssd_capacity": ssd,
        "prefix_reuse": {
            "scheduler_recent_rate": scheduler_rate,
            "historical_rate": historical_rate,
        },
        "foreground_promote": {
            "operations": len(promote_ms),
            "actual_ssd_read_blocks": sum(ssd_read_blocks),
            "operation_ms": summarize_distribution(promote_ms),
            "landing_wait_ms": summarize_distribution(landing_wait_ms),
            "ssd_read_ms": summarize_distribution(ssd_read_ms),
        },
        "health": {
            "runtime_traceback_lines": sum("Traceback" in x
                                            for x in runtime_lines),
            "shutdown_traceback_lines": sum("Traceback" in x
                                              for x in shutdown_lines),
            "hitpred_slow_lines": sum("HITPRED-SLOW" in x
                                      for x in runtime_lines),
            "ensure_free_wait_lines": sum("arena ensure_free waiting" in x
                                          for x in runtime_lines),
        },
        "per_process_final_stats": final_stats,
    }


def load_shadow_metrics(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    promote = payload.get("ssd_to_cpu_promote") or {}
    lifecycle = promote.get("shadow_lifecycle") or {}
    return {
        "source": str(path),
        "stage2": {
            "n1": (payload.get("stage2") or {}).get("n1") or {},
        },
        "proxy_tokenized_ingress": {
            "n1": (payload.get("proxy_tokenized_ingress") or {}).get("n1")
            or {},
        },
        "prefetch_effectiveness": lifecycle.get("effectiveness_latest") or {},
        "intent_funnel": lifecycle.get("intent_funnel_latest") or {},
        "foreground_promote": {
            key: promote.get(key) for key in (
                "operations", "actual_ssd_read_operations",
                "actual_ssd_read_blocks", "operation_ms", "landing_wait_ms",
                "actual_ssd_read_ms", "cpu_write_ms")
        },
    }


def _ensure_shadow_analysis(
        input_dir: Path,
        client_output: Optional[Path],
        service_log_dir: Optional[Path]) -> Optional[Path]:
    """Build shadow_analysis.json from the current sidecar log if needed.

    The runtime emits two prediction files: ``shadow_sidecar_*.jsonl`` is the
    scored sidecar stream, while ``v3_shadow_predictions.jsonl`` is a compact
    scheduler snapshot and is not accepted by the scorer.  Keep that detail
    out of the normal analyze/visualize workflow.
    """
    roots = [input_dir]
    if input_dir.name.startswith("prefill_"):
        roots.insert(0, input_dir.parent)
    runtime_root = next(
        (root for root in roots
         if list(root.glob("shadow_step_events_*.jsonl")) and
         list(root.glob("shadow_sidecar_*.jsonl"))),
        None)
    if runtime_root is None or client_output is None or not client_output.exists():
        return None
    if service_log_dir is None:
        for candidate in (runtime_root, runtime_root.parent,
                          runtime_root.parent.parent):
            if (candidate / "prefill_prod_1.log").exists():
                service_log_dir = candidate
                break
    if service_log_dir is None:
        return None
    events = sorted(runtime_root.glob("shadow_step_events_*.jsonl"))[0]
    predictions = sorted(runtime_root.glob("shadow_sidecar_*.jsonl"))[0]
    prefill_log = service_log_dir / "prefill_prod_1.log"
    if not prefill_log.exists():
        return None
    output = runtime_root / "shadow_analysis.json"
    if output.exists() and output.stat().st_mtime >= max(
            events.stat().st_mtime, predictions.stat().st_mtime):
        return output
    scorer = Path(__file__).with_name("analyze_online_shadow.py")
    if not scorer.exists():
        return None
    command = [
        sys.executable, str(scorer), "--client", str(client_output),
        "--events", str(events), "--predictions", str(predictions),
        "--prefill-log", str(prefill_log), "--output", str(output),
    ]
    for monitoring in sorted(runtime_root.glob(
            "decode_*/monitoring_timestamps")):
        command.extend(("--decode-monitoring", str(monitoring)))
    try:
        completed = subprocess.run(
            command, check=False, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
    except OSError as exc:
        print(f"Warning: unable to run shadow analyzer: {exc}")
        return None
    if completed.returncode != 0 or not output.exists():
        print("Warning: shadow analyzer failed; shadow quality charts skipped")
        if completed.stderr:
            print(completed.stderr[-2000:])
        return None
    print(f"Generated shadow analysis: {output}")
    return output


def calculate_prefill_step_phase_metrics(
        monitoring: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize request-first-step and per-step prefill phase timings."""
    if not monitoring:
        return {}
    rows = [
        row for row in (monitoring.get("step_phase_log") or [])
        if isinstance(row, dict)
    ]
    if not rows:
        return {}

    phase_fields = [
        "idle_ms",
        "scheduler_ms",
        "worker_prepare_ms",
        "worker_before_kv_ms",
        "foreground_kv_ms",
        "model_host_ms",
        "model_npu_ms",
        "kv_save_wait_ms",
        "kv_finish_ms",
        "worker_postprocess_ms",
        "engine_execute_unattributed_ms",
        "update_ms",
        "execute_ms",
        "step_active_ms",
    ]
    distributions = {
        field: summarize_distribution([
            float(row[field]) for row in rows
            if isinstance(row.get(field), (int, float))
            and (field != "model_npu_ms" or float(row[field]) >= 0)
        ])
        for field in phase_fields
    }

    request_rows = []
    for stat in (monitoring.get("request_stats") or {}).values():
        phase = stat.get("prefill_phase_breakdown")
        if not isinstance(phase, dict):
            continue
        request_rows.append({
            "request_id": stat.get("request_id"),
            "job_id": stat.get("job_id"),
            "agent_round": stat.get("agent_round"),
            "queued_time_s": stat.get("queued_time"),
            "prefill_time_s": stat.get("prefill_time"),
            "first_step_id": phase.get("step_id"),
            "schedule_ms": phase.get("scheduler_ms"),
            "scheduled_to_model_ms": phase.get("foreground_prepare_ms"),
            "foreground_kv_ms": phase.get("foreground_kv_ms"),
            "model_npu_ms": phase.get("model_npu_ms"),
            "postprocess_ms": phase.get("worker_postprocess_ms"),
        })

    def request_distribution(field: str) -> Dict[str, Any]:
        return summarize_distribution([
            float(row[field]) for row in request_rows
            if isinstance(row.get(field), (int, float))
            and (field != "model_npu_ms" or float(row[field]) >= 0)
        ])

    return {
        "step_count": len(rows),
        "phase_distributions_ms": distributions,
        "request_first_step_count": len(request_rows),
        "request_first_step_distributions": {
            field: request_distribution(field)
            for field in (
                "schedule_ms", "scheduled_to_model_ms", "foreground_kv_ms",
                "model_npu_ms", "postprocess_ms")
        },
        "request_first_step_rows": request_rows,
        "step_rows": rows,
        "semantics": {
            "foreground_kv_ms": (
                "Ascend maybe_setup_kv_connector wall time; includes any "
                "foreground SSD-to-CPU and CPU-to-NPU connector work"),
            "model_npu_ms": "NPU event time around model forward",
            "scheduled_to_model_ms": (
                "worker input preparation plus foreground connector setup"),
            "overlap_note": (
                "NPU work is asynchronous and can overlap host phases; use "
                "step_active_ms for additive wall-clock totals"),
        },
    }


def save_results(results: Dict[str, Any], output_dir: str):
    """Save results to output directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / "results.json"

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_file}")

    # Also print summary to console
    print("\n=== Job Duration Statistics ===")
    print(f"Number of jobs: {results['num_jobs']}")
    print(f"Average duration: {results['average_duration']:.2f} seconds")
    print(f"Total duration: {results['total_duration']:.2f} seconds")
    print(f"Min duration: {results['min_duration']:.2f} seconds")
    print(f"Max duration: {results['max_duration']:.2f} seconds")
    print(f"Median duration: {results['median_duration']:.2f} seconds")
    print(f"95th percentile duration: {results['percentile_95']:.2f} seconds")
    print(f"99th percentile duration: {results['percentile_99']:.2f} seconds")
    monitoring_metrics = results.get("monitoring_metrics") or {}
    if monitoring_metrics:
        service_metrics = (results.get("experiment_metrics") or {}).get(
            "service") or {}
        ttft_report = service_metrics.get(
            "ttft_s", monitoring_metrics.get("ttft_seconds", {}))
        queue_report = service_metrics.get("queue_s", {})
        compute_report = service_metrics.get("compute_s", {})
        print("\n=== Monitoring Metrics ===")
        print("Client TTFT (client send -> prefill end, s) p50/p95/p99:",
              f"{ttft_report.get('p50', 0):.4f}/"
              f"{ttft_report.get('p95', 0):.4f}/"
              f"{ttft_report.get('p99', 0):.4f}")
        print("Queue (client + server, s) p50/p95/p99:",
              f"{queue_report.get('p50', 0):.4f}/"
              f"{queue_report.get('p95', 0):.4f}/"
              f"{queue_report.get('p99', 0):.4f}")
        print("Compute (admit -> prefill end, s) p50/p95/p99:",
              f"{compute_report.get('p50', 0):.4f}/"
              f"{compute_report.get('p95', 0):.4f}/"
              f"{compute_report.get('p99', 0):.4f}")
        print("Request throughput (req/s):",
              f"{monitoring_metrics['request_throughput_rps']:.2f}")
        print("Output throughput (tok/s):",
              f"{monitoring_metrics['output_throughput_tps']:.2f}")
        print("KV cache usage p50/p95/p99 (%):",
              f"{monitoring_metrics['kv_cache_usage_percent']['p50']:.2f}/"
              f"{monitoring_metrics['kv_cache_usage_percent']['p95']:.2f}/"
              f"{monitoring_metrics['kv_cache_usage_percent']['p99']:.2f}")

    ttl_summary = results.get("ttl_metrics_summary") or {}
    if ttl_summary:
        print("\n=== TTL Metrics Summary ===")
        print("TTL theoretical hit rate:",
              f"{ttl_summary.get('theoretical_hit_rate', 0.0):.4f}")
        print("TTL actual hit rate:",
              f"{ttl_summary.get('actual_hit_rate', 0.0):.4f}")
        print("TTL miss-after-pin rate:",
              f"{ttl_summary.get('miss_after_pin_rate', 0.0):.4f}")
        print("TTL theoretical-hit-but-actual-miss rate:",
              f"{ttl_summary.get('theoretical_hit_but_actual_miss_rate', 0.0):.4f}")

    grouped = (results.get("grouped_metrics") or {}).get("by_ttl_state") or {}
    if grouped:
        print("\n=== Prefill Execution by TTL State (p95/p99) ===")
        for state, stats in grouped.items():
            ttft_stats = stats.get("ttft") or {}
            print(
                f"{state}: p95={ttft_stats.get('p95', 0):.4f}, "
                f"p99={ttft_stats.get('p99', 0):.4f}, "
                f"count={stats.get('count', 0)}"
            )

    top_ttft = (results.get("tail_analysis") or {}).get("top_ttft_requests") or []
    if top_ttft:
        print("\n=== Top 5 Slow Prefill-Execution Requests ===")
        for row in top_ttft[:5]:
            print(
                f"job={row.get('job_id')}, round={row.get('round_idx')}, "
                f"ttft={row.get('ttft')}, queue={row.get('queue_time')}, "
                f"compute={row.get('compute_time')}, "
                f"ttl_state={row.get('ttl_state')}, round_type={row.get('round_type')}"
            )

    transition_breakdown = results.get("decode_to_next_prefill_start_breakdown")
    if transition_breakdown:
        print("\n=== Decode->Next Prefill Start Breakdown (s) ===")
        snapshots = transition_breakdown.get("gantt_snapshots_seconds") or {}
        for key in ("mean", "p50", "p95"):
            row = snapshots.get(key) or {}
            print(
                f"{key}: decode->client={row.get('decode_to_client_response_end_s', 0):.4f}, "
                f"sleep={row.get('client_tool_sleep_s', 0):.4f}, "
                f"client->proxy={row.get('client_send_to_proxy_receive_s', 0):.4f}, "
                f"proxy->prefill_start={row.get('proxy_receive_to_prefill_run_start_s', 0):.4f}, "
                f"total={row.get('total_decode_to_next_prefill_start_s', 0):.4f}"
            )
    print("=" * 35)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate average job duration from scheduler_timestamps"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/agentmem_exp",
        help=("Directory containing scheduler_timestamps or per-instance "
              "directories (default: examples/online_serving/"
              "disaggregated_serving_p2p_nccl_xpyd/agentmem_exp)")
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./analysis",
        help="Directory to save results (default: ./analysis)"
    )
    parser.add_argument(
        "--instance",
        type=str,
        default="",
        help=("Instance directory name under --input-dir, e.g. prefill_20003 "
              "or decode_20005")
    )
    parser.add_argument(
        "--all-instances",
        action="store_true",
        help=("Analyze all instance subdirectories under --input-dir that "
              "contain scheduler_timestamps")
    )
    parser.add_argument(
        "--client-output",
        type=str,
        default="output/multiturn_trace_client.json",
        help=("Path to multiturn_trace_client.json for task, true TTFT, "
              "E2E, token-throughput, and optional cross-stage metrics")
    )
    parser.add_argument(
        "--disable-client-breakdown",
        action="store_true",
        help=("Disable decode->next-prefill-start 4-stage breakdown "
              "that depends on client output JSON")
    )
    parser.add_argument(
        "--service-log-dir",
        type=str,
        default="",
        help=("Directory containing prefill_prod_1.log/decode_prod_*.log. "
              "If omitted, use the parent of --input-dir when available."),
    )
    parser.add_argument(
        "--shadow-analysis",
        type=str,
        default="",
        help=("Optional analyze_online_shadow.py JSON output to merge into "
              "the prefill report."),
    )
    parser.add_argument(
        "--time-limit-seconds",
        type=float,
        default=None,
        help="Keep only fully completed rounds in the initial time window.",
    )

    args = parser.parse_args()

    input_dir = resolve_input_dir(args.input_dir)
    output_dir = Path(args.output_dir)

    client_output_payload: Optional[Dict[str, Any]] = None
    client_output_path: Optional[Path] = None
    if args.client_output:
        candidate = resolve_input_path(args.client_output)
        client_output_path = candidate
        if candidate.exists():
            try:
                with candidate.open("r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    client_output_payload = loaded
                    print(f"Loaded client output: {candidate}")
                else:
                    print(
                        "Warning: client output JSON root is not an object; "
                        "skip client-derived metrics.")
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    "Warning: failed to load client output JSON "
                    f"({candidate}): {exc}; skip client-derived metrics.")
        else:
            print(
                "Warning: client output file not found "
                f"({candidate}); skip client-derived metrics.")

    if args.service_log_dir:
        service_log_dir = resolve_input_path(args.service_log_dir)
    else:
        service_log_dir = None
        for candidate in (input_dir, input_dir.parent,
                          input_dir.parent.parent):
            if (candidate / "prefill_prod_1.log").exists():
                service_log_dir = candidate
                break
    shadow_analysis_path = (resolve_input_path(args.shadow_analysis)
                            if args.shadow_analysis else None)
    if shadow_analysis_path is None:
        shadow_analysis_path = _ensure_shadow_analysis(
            input_dir, client_output_path, service_log_dir)
    shadow_metrics = load_shadow_metrics(shadow_analysis_path)

    def _run_one(instance_input_dir: Path, instance_output_dir: Path) -> None:
        print(f"Loading scheduler_timestamps from {instance_input_dir}...")
        timestamps = load_scheduler_timestamps(str(instance_input_dir))
        monitoring = load_monitoring_timestamps(str(instance_input_dir))
        timestamps, monitoring, time_origin = truncate_to_time_limit(
            timestamps, monitoring, args.time_limit_seconds)
        instance_role = detect_instance_role(instance_input_dir)
        companion_role, companion_timestamps, companion_dir = \
            load_companion_role_timestamps(instance_input_dir)
        companion_monitoring = None
        if companion_dir is not None:
            companion_monitoring = load_monitoring_timestamps(
                str(companion_dir))
        decode_monitorings = []
        if instance_role == "prefill":
            for sibling in sorted(instance_input_dir.parent.glob("decode_*")):
                sibling_monitoring = load_monitoring_timestamps(str(sibling))
                if sibling_monitoring:
                    decode_monitorings.append(sibling_monitoring)

        print(f"Calculating job durations for {len(timestamps)} jobs...")
        results = calculate_average_duration(timestamps)
        results["job_round_metrics"] = calculate_job_round_metrics(timestamps)

        # In disaggregated mode, normalize tool-call gaps to the canonical
        # decode(i) departure -> prefill(i+1) arrival definition.
        if companion_timestamps is not None and \
                {instance_role, companion_role} == {"prefill", "decode"}:
            if instance_role == "prefill":
                prefill_timestamps = timestamps
                decode_timestamps = companion_timestamps
            else:
                prefill_timestamps = companion_timestamps
                decode_timestamps = timestamps
            canonical_pauses = compute_decode_to_next_prefill_pauses(
                prefill_timestamps,
                decode_timestamps,
            )
            apply_canonical_toolcall_times(
                results["job_round_metrics"], canonical_pauses)

        results["monitoring_metrics"] = calculate_monitoring_metrics(
            monitoring,
            timestamps=timestamps,
            instance_role=instance_role,
        )
        if instance_role == "prefill":
            results["prefill_step_phase_metrics"] = (
                calculate_prefill_step_phase_metrics(monitoring))
            experiment_metrics = calculate_experiment_metrics(
                client_output_payload, monitoring, decode_monitorings)
            if experiment_metrics:
                if client_output_path is not None:
                    experiment_metrics["source_client_output"] = str(
                        client_output_path)
                results["experiment_metrics"] = experiment_metrics
                # The report-facing TTFT is client request start -> prefill
                # end.  Keep this one canonical metric in monitoring_metrics
                # for consumers that do not inspect experiment_metrics.
                service = experiment_metrics.get("service") or {}
                if service.get("ttft_s"):
                    results["monitoring_metrics"]["ttft_seconds"] = service[
                        "ttft_s"]
                results["monitoring_metrics"].pop(
                    "e2e_latency_seconds", None)
            storage_metrics = calculate_storage_metrics(service_log_dir)
            if storage_metrics:
                results["storage_metrics"] = storage_metrics
            if shadow_metrics:
                results["shadow_metrics"] = shadow_metrics
        results["source_input_dir"] = str(instance_input_dir)
        results["instance_role"] = instance_role
        if args.time_limit_seconds is not None:
            results["time_selection"] = {
                "time_origin": "first Request_arrival_time",
                "origin_timestamp": time_origin,
                "limit_seconds": args.time_limit_seconds,
            }

        round_records = build_round_records(
            timestamps,
            results["job_round_metrics"],
            monitoring,
            client_output_payload,
        )

        grouped_numeric_fields = [
            "ttft",
            "queue_time",
            "compute_time",
            "client_queue_time",
            "server_queue_time",
            "decode_duration",
            "actual_pause",
            "ttl_error",
            "ttl_hit_ratio",
        ]

        results["ttl_metrics_summary"] = summarize_ttl_metrics(round_records)
        results["round_records"] = round_records
        results["grouped_metrics"] = {
            "by_ttl_state": summarize_records_by_group(
                round_records, "ttl_state", grouped_numeric_fields),
            "by_round_type": summarize_records_by_group(
                round_records, "round_type", grouped_numeric_fields),
            "by_prompt_bucket": summarize_records_by_group(
                round_records, "prompt_bucket", grouped_numeric_fields),
            "by_tool_time_bucket": summarize_records_by_group(
                round_records, "tool_time_bucket", grouped_numeric_fields),
            "by_was_preempted": summarize_records_by_group(
                round_records, "was_preempted", grouped_numeric_fields),
        }
        results["tail_analysis"] = build_tail_analysis(round_records, top_k=20)

        decode_round_records_for_breakdown: Optional[List[Dict[str, Any]]] = None
        if instance_role == "prefill" and companion_role == "decode" \
                and companion_timestamps is not None:
            companion_job_round_metrics = calculate_job_round_metrics(
                companion_timestamps)
            decode_round_records_for_breakdown = build_round_records(
                companion_timestamps,
                companion_job_round_metrics,
                monitoring=None,
            )

        if (instance_role == "prefill" and client_output_payload is not None
                and not args.disable_client_breakdown):
            breakdown = build_decode_to_next_prefill_start_breakdown(
                round_records,
                client_output_payload,
                decode_round_records=decode_round_records_for_breakdown,
                decode_monitoring=companion_monitoring,
                allow_approximate_decode_finish=False,
            )
            if breakdown is not None:
                if client_output_path is not None:
                    breakdown["client_output_path"] = str(client_output_path)
                results["decode_to_next_prefill_start_breakdown"] = breakdown

        save_results(results, str(instance_output_dir))

    if args.all_instances:
        instance_dirs = discover_instance_dirs(input_dir)
        if not instance_dirs:
            raise FileNotFoundError(
                "No scheduler_timestamps found under "
                f"{input_dir}. Original --input-dir was {args.input_dir}.")
        print(f"Found {len(instance_dirs)} instance directories.")
        for instance_dir in instance_dirs:
            print(f"\n=== Analyzing instance: {instance_dir.name} ===")
            _run_one(instance_dir, output_dir / instance_dir.name)
        return

    if args.instance:
        selected_input_dir = input_dir / args.instance
    else:
        instance_dirs = discover_instance_dirs(input_dir)
        if not instance_dirs:
            selected_input_dir = input_dir
        elif len(instance_dirs) == 1:
            selected_input_dir = instance_dirs[0]
        elif input_dir in instance_dirs:
            selected_input_dir = input_dir
        else:
            discovered = ", ".join(d.name for d in instance_dirs)
            raise ValueError(
                "Multiple instance directories found. "
                f"Use --instance or --all-instances. Found: {discovered}")

    _run_one(selected_input_dir, output_dir)


if __name__ == "__main__":
    main()
