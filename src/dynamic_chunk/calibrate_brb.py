#!/usr/bin/env python3
"""Startup calibration of beta_r/b for dynamic_chunk, with fingerprint cache.

Runs controlled ChunkedPrefill forwards on the live engine and fits an
operationally local cost model in two stages:
  slope(c) = dT(c, D)/dD
  slope(c) = beta_r + b*c
The scheduler reads the resulting effective brb=beta_r/b via
LICHT_DYN_BRB_FILE. Small diagnostic C values are measured but excluded from
the fit because dynamic_chunk never chunks below its operational floor.

All measured C values are >1 so Ascend uses the same ChunkedPrefill attention
path instead of mixing c=1 DecodeOnly samples into the fit. Prefixes are
computed normally and reused through prefix caching, so the probe reads real
KV rather than the synthetic-history benchmark's uninitialized KV.

Usage: python calibrate_brb.py <device> [cache_dir]
  -> writes <cache_dir>/brb_<fingerprint>.json and prints its path.
"""
import asyncio
import hashlib
import json
import math
import os
import random
import sys

GPU = sys.argv[1] if len(sys.argv) > 1 else "1"
CACHE_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "brb_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = GPU
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = GPU
os.environ["VLLM_USE_V1"] = "1"

# Config MUST match the served engine (else wrong fingerprint + wrong model).
MODEL = os.environ.get(
    "LICHT_CAL_MODEL",
    "/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct")
DTYPE = os.environ.get("LICHT_CAL_DTYPE", "float16")
MAX_MODEL_LEN = int(os.environ.get("LICHT_CAL_MAXLEN", "0"))
_ROPE_SCALING_RAW = os.environ.get("LICHT_CAL_ROPE_SCALING", "").strip()
ROPE_SCALING = json.loads(_ROPE_SCALING_RAW) if _ROPE_SCALING_RAW else None
BRB_REFERENCE_FILE = os.environ.get("LICHT_CAL_BRB_REFERENCE_FILE", "").strip()
GMU = float(os.environ.get("LICHT_CAL_GMU", "0.95"))
TP = int(os.environ.get("LICHT_CAL_TP", "1"))
PP = int(os.environ.get("LICHT_CAL_PP", "1"))
def _effective_model_len():
    if MAX_MODEL_LEN > 0:
        return MAX_MODEL_LEN
    try:
        with open(os.path.join(MODEL, "config.json")) as f:
            config = json.load(f)
        for key in ("max_position_embeddings", "max_seq_len",
                    "model_max_length"):
            value = int(config.get(key, 0) or 0)
            if value > 0:
                return value
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        pass
    return 120000


_EFFLEN = _effective_model_len()
MAX_BATCHED_TOKENS = int(
    os.environ.get("LICHT_CAL_MAX_BATCHED_TOKENS", "180224"))
SPLITFUSE_MASK_MODE = (
    "direct_active_shape"
    if os.environ.get(
        "VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK") == "1"
    else "legacy_cached_index_select")
CHUNK_ATTN_MODE = os.environ.get(
    "VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN", "splitfuse")
# A zero threshold is auto-expanded by vLLM to 4% of max_model_len (5242 for
# Llama-3.1). Legacy mode keeps the one-time prefix construction in a single
# PrefillNoCache forward. The current NPU no-cache operator is unstable for
# 32K+ query shapes, so direct-mask mode uses safe setup chunks; these setup
# steps do not enter the measured (C,D) grid.
_DEFAULT_PREFIX_FILL_THRESHOLD = (
    min(8192, _EFFLEN)
    if SPLITFUSE_MASK_MODE == "direct_active_shape" else _EFFLEN)
PREFIX_FILL_THRESHOLD = int(os.environ.get(
    "LICHT_CAL_PREFIX_FILL_THRESHOLD",
    str(_DEFAULT_PREFIX_FILL_THRESHOLD)))


def _int_list_env(name, default):
    raw = os.environ.get(name)
    if not raw:
        return list(default)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


# Match production flash-prefix-v2 operation: the cached prefix and every
# dynamic chunk are 128-token aligned.
CS = sorted(set(_int_list_env(
    "LICHT_CAL_CS", [
        128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192
    ])))
def _default_context_sizes():
    # Keep five Ascend KV-block-aligned context samples below the model limit even for
    # 32K/40K Qwen models. The old fixed 16K..80K grid became invalid whenever
    # --max-model-len was left at its production default (auto).
    alignment = 128
    ceiling = _EFFLEN - max(CS) - alignment
    if ceiling <= 0:
        return []
    floor = min(8192, max(alignment, ceiling // 4))
    if ceiling <= floor:
        return [ceiling // alignment * alignment]
    return [
        int(round(x / alignment)) * alignment
        for x in (
            floor + (ceiling - floor) * i / 4
            for i in range(5)
        )
    ]


DS = sorted(set(_int_list_env("LICHT_CAL_DS", _default_context_sizes())))
DS = [d for d in DS if d + max(CS) < _EFFLEN]
REPS = int(os.environ.get("LICHT_CAL_REPS", "5"))
WARMUP_REPS = int(os.environ.get("LICHT_CAL_WARMUP_REPS", "1"))
MIN_STAGE1_R2 = float(
    os.environ.get("LICHT_CAL_MIN_STAGE1_R2", "0.90"))
MIN_SLOPE_R2 = float(os.environ.get("LICHT_CAL_MIN_SLOPE_R2", "0.90"))
FIT_MIN_C = int(os.environ.get("LICHT_CAL_FIT_MIN_C", "1024"))
# C below this boundary remains in the output diagnostics, but cannot reject
# or bias the effective BRB used in the scheduler's actual chunk-size range.
FIT_CS = [c for c in CS if c >= FIT_MIN_C]
MAX_SLOPE_REL_ERROR = float(
    os.environ.get("LICHT_CAL_MAX_SLOPE_REL_ERROR", "0.15"))
MAX_LOO_CHUNK_REL_DEV = float(
    os.environ.get("LICHT_CAL_MAX_LOO_CHUNK_REL_DEV", "0.25"))
MIN_BRB = float(os.environ.get("LICHT_CAL_MIN_BRB", "0.0"))
MAX_BRB = float(os.environ.get("LICHT_CAL_MAX_BRB", "10000.0"))
CAL_SCHEMA = ("joint_operational_fit_v6_reference_beta"
              if BRB_REFERENCE_FILE else
              "joint_operational_fit_v5_nonnegative")


def _kv_structure(model_path):
    with open(os.path.join(model_path, "config.json")) as config_file:
        config = json.load(config_file)
    return {
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "num_key_value_heads": int(config["num_key_value_heads"]),
        "head_dim": int(config.get("head_dim") or
                        config["hidden_size"] // config["num_attention_heads"]),
    }


def _reference_beta_fallback(fit):
    if not BRB_REFERENCE_FILE or fit["beta_r_ms_per_tok"] > 0:
        return None
    reference = json.load(open(BRB_REFERENCE_FILE))
    if reference.get("dtype") != DTYPE:
        raise ValueError("reference dtype does not match target")
    if reference.get("chunk_attention_mode") != CHUNK_ATTN_MODE:
        raise ValueError("reference attention operator does not match target")
    if int(reference.get("tp", 1)) != TP or int(reference.get("pp", 1)) != PP:
        raise ValueError("reference parallel configuration does not match target")
    reference_beta = float(reference["beta_r_ms_per_tok"] )
    if not math.isfinite(reference_beta) or reference_beta <= 0:
        raise ValueError("reference beta_r must be finite and positive")
    target_structure = _kv_structure(MODEL)
    reference_structure = _kv_structure(reference["model"])
    target_units = math.prod(target_structure.values())
    reference_units = math.prod(reference_structure.values())
    scale = target_units / reference_units
    beta_r = reference_beta * scale
    b = float(fit["b_ms_per_c_ctx"] )
    if not math.isfinite(b) or b <= 0:
        raise ValueError("target b must be finite and positive")
    fit["beta_r_ms_per_tok"] = beta_r
    fit["brb"] = beta_r / b
    import numpy as np
    slope_values = np.asarray([
        fit["context_slopes_ms_per_ctx_tok"][c] for c in FIT_CS
    ])
    slope_pred = np.asarray([beta_r + b * c for c in FIT_CS])
    slope_denom = float(((slope_values - slope_values.mean()) ** 2).sum())
    slope_rel_errors = {
        c: abs(fit["context_slopes_ms_per_ctx_tok"][c] - (beta_r + b * c))
        / max(abs(fit["context_slopes_ms_per_ctx_tok"][c]), 1e-12)
        for c in FIT_CS
    }
    fit["slope_fit_r2"] = float(
        1.0 - ((slope_values - slope_pred) ** 2).sum()
        / max(slope_denom, 1e-12))
    fit["slope_rel_error"] = slope_rel_errors
    fit["max_slope_rel_error"] = max(slope_rel_errors.values())
    # Leave-one-C-out cannot validate an externally identified beta. The
    # reference provenance and structure scaling are the applicable audit.
    fit["loo_max_rel_dev"] = None
    fit["loo_chunk_max_rel_dev"] = None
    fit["beta_r_source"] = "same_operator_kv_structure_scaled_reference"
    fit["beta_r_reference"] = {
        "path": os.path.abspath(BRB_REFERENCE_FILE),
        "fingerprint": reference.get("fingerprint"),
        "model": reference["model"],
        "beta_r_ms_per_tok": reference_beta,
        "structure": reference_structure,
        "target_structure": target_structure,
        "kv_structure_scale": scale,
    }
    return fit["beta_r_reference"]


def _robust_line(xs, ys):
    """Return (intercept, slope, r2) for a Theil-Sen line fit."""
    import numpy as np

    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    slopes = [
        (y[j] - y[i]) / (x[j] - x[i])
        for i in range(len(x))
        for j in range(i + 1, len(x))
        if x[j] != x[i]
    ]
    if not slopes:
        raise ValueError("need at least two distinct x values")
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    pred = intercept + slope * x
    denom = float(((y - y.mean()) ** 2).sum())
    r2 = float(1.0 - ((y - pred) ** 2).sum() / max(denom, 1e-12))
    return intercept, slope, r2


def _nonnegative_line(xs, ys):
    """Least-squares line constrained to intercept>=0 and slope>=0."""
    import numpy as np

    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    unconstrained_intercept = float(intercept)
    unconstrained_slope = float(slope)
    if intercept < 0.0:
        intercept = 0.0
        slope = float((x @ y) / max(float(x @ x), 1e-12))
    if slope < 0.0:
        slope = 0.0
        intercept = max(float(y.mean()), 0.0)
    pred = intercept + slope * x
    denom = float(((y - y.mean()) ** 2).sum())
    r2 = float(1.0 - ((y - pred) ** 2).sum() / max(denom, 1e-12))
    return (float(intercept), float(slope), r2,
            unconstrained_intercept, unconstrained_slope)


def _nonnegative_surface(cell_ms, fit_cs):
    """Fit T=a+gamma*C+beta_r*D+b*C*D with beta_r,b nonnegative."""
    import numpy as np

    rows = []
    values = []
    for c in fit_cs:
        for d in DS:
            for value in cell_ms[(c, d)]:
                rows.append([1.0, float(c), float(d), float(c * d)])
                values.append(float(value))
    x = np.asarray(rows)
    y = np.asarray(values)
    unconstrained = np.linalg.lstsq(x, y, rcond=None)[0]
    candidates = []

    if unconstrained[2] >= 0.0 and unconstrained[3] >= 0.0:
        candidates.append(unconstrained)

    beta_zero_fit = np.linalg.lstsq(x[:, [0, 1, 3]], y, rcond=None)[0]
    if beta_zero_fit[2] >= 0.0:
        candidates.append(np.asarray([
            beta_zero_fit[0], beta_zero_fit[1], 0.0, beta_zero_fit[2]
        ]))

    b_zero_fit = np.linalg.lstsq(x[:, [0, 1, 2]], y, rcond=None)[0]
    if b_zero_fit[2] >= 0.0:
        candidates.append(np.asarray([
            b_zero_fit[0], b_zero_fit[1], b_zero_fit[2], 0.0
        ]))

    both_zero_fit = np.linalg.lstsq(x[:, [0, 1]], y, rcond=None)[0]
    candidates.append(np.asarray([
        both_zero_fit[0], both_zero_fit[1], 0.0, 0.0
    ]))
    coeff = min(candidates, key=lambda value: float(((y - x @ value) ** 2).sum()))
    pred = x @ coeff
    denom = float(((y - y.mean()) ** 2).sum())
    r2 = float(1.0 - ((y - pred) ** 2).sum() / max(denom, 1e-12))
    return {
        "constant_ms": float(coeff[0]),
        "c_ms_per_tok": float(coeff[1]),
        "beta_r_ms_per_tok": float(coeff[2]),
        "b_ms_per_c_ctx": float(coeff[3]),
        "surface_fit_r2": r2,
        "unconstrained_beta_r_ms_per_tok": float(unconstrained[2]),
        "unconstrained_b_ms_per_c_ctx": float(unconstrained[3]),
        "nonnegative_constraint_active": not np.array_equal(coeff, unconstrained),
    }


def _fit_two_stage(cell_ms):
    """Fit dT/dD at each C, then fit dT/dD = beta_r + b*C."""
    import numpy as np

    medians = {}
    context_slopes = {}
    context_intercepts = {}
    context_r2 = {}
    for c in CS:
        ys = []
        for d in DS:
            medians[(c, d)] = float(np.median(cell_ms[(c, d)]))
            ys.append(medians[(c, d)])
        intercept, slope, r2 = _robust_line(DS, ys)
        context_intercepts[c] = intercept
        context_slopes[c] = slope
        context_r2[c] = r2

    surface = _nonnegative_surface(cell_ms, FIT_CS)
    beta_r = surface["beta_r_ms_per_tok"]
    b = surface["b_ms_per_c_ctx"]
    unconstrained_beta_r = surface["unconstrained_beta_r_ms_per_tok"]
    unconstrained_b = surface["unconstrained_b_ms_per_c_ctx"]
    brb = beta_r / b if b != 0 else float("nan")
    unconstrained_brb = (unconstrained_beta_r / unconstrained_b
                         if unconstrained_b != 0 else float("nan"))
    slope_rel_errors = {
        c: abs(context_slopes[c] - (beta_r + b * c))
        / max(abs(context_slopes[c]), 1e-12)
        for c in FIT_CS
    }
    slope_values = np.asarray([context_slopes[c] for c in FIT_CS])
    slope_pred = np.asarray([beta_r + b * c for c in FIT_CS])
    slope_denom = float(((slope_values - slope_values.mean()) ** 2).sum())
    slope_r2 = float(1.0 - ((slope_values - slope_pred) ** 2).sum()
                     / max(slope_denom, 1e-12))

    loo_brb = []
    for omitted in FIT_CS:
        keep = [c for c in FIT_CS if c != omitted]
        if len(keep) < 3:
            continue
        loo_surface = _nonnegative_surface(cell_ms, keep)
        loo_beta = loo_surface["beta_r_ms_per_tok"]
        loo_b = loo_surface["b_ms_per_c_ctx"]
        if loo_beta >= 0 and loo_b > 0:
            loo_brb.append(loo_beta / loo_b)
    loo_rel_dev = (
        max(abs(x - brb) / max(abs(brb), 1e-12) for x in loo_brb)
        if len(loo_brb) == len(FIT_CS) else float("inf"))
    if (len(loo_brb) == len(FIT_CS) and brb == 0.0
            and all(x == 0.0 for x in loo_brb)):
        loo_chunk_rel_dev = 0.0
    else:
        loo_chunk_rel_dev = (
            max(abs(math.sqrt(x / brb) - 1.0) for x in loo_brb)
            if len(loo_brb) == len(FIT_CS) and brb > 0 else float("inf"))

    return {
        "beta_r_ms_per_tok": beta_r,
        "b_ms_per_c_ctx": b,
        "brb": brb,
        "unconstrained_beta_r_ms_per_tok": unconstrained_beta_r,
        "unconstrained_b_ms_per_c_ctx": unconstrained_b,
        "unconstrained_brb": unconstrained_brb,
        "nonnegative_constraint_active": (
            surface["nonnegative_constraint_active"]),
        "constant_ms": surface["constant_ms"],
        "c_ms_per_tok": surface["c_ms_per_tok"],
        "surface_fit_r2": surface["surface_fit_r2"],
        "slope_fit_r2": slope_r2,
        "min_context_fit_r2": min(context_r2[c] for c in FIT_CS),
        "min_all_context_fit_r2": min(context_r2.values()),
        "max_slope_rel_error": max(slope_rel_errors.values()),
        "slope_rel_error": slope_rel_errors,
        "loo_max_rel_dev": loo_rel_dev,
        "loo_chunk_max_rel_dev": loo_chunk_rel_dev,
        "context_slopes_ms_per_ctx_tok": context_slopes,
        "context_intercepts_ms": context_intercepts,
        "context_fit_r2": context_r2,
        "cell_median_ms": {
            f"c{c}_d{d}": medians[(c, d)] for c in CS for d in DS
        },
    }


def fingerprint(device_name, n_device):
    # This is the identity of the measured BRB, not the identity of a
    # calibration run.  Scheduler limits (notably max_num_batched_tokens),
    # the sampling grid, repetitions, and fit acceptance thresholds only
    # control how a measurement is collected/checked.  They do not change
    # the model/operator cost ratio and must not force an expensive
    # recalibration of an otherwise identical serving stack.
    key = "|".join([
        MODEL,
        device_name,
        DTYPE,
        f"tp{TP}",
        f"pp{PP}",
        f"ndevice{n_device}",
        "rope_scaling=" + (
            json.dumps(ROPE_SCALING, sort_keys=True, separators=(",", ":"))
            if ROPE_SCALING else ""),
        "brb_reference=" + (
            hashlib.sha1(open(BRB_REFERENCE_FILE, "rb").read()).hexdigest()
            if BRB_REFERENCE_FILE else ""),
        f"splitfuse_mask={SPLITFUSE_MASK_MODE}",
        f"chunk_attn={CHUNK_ATTN_MODE}",
    ])
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _same_rope_scaling(cached):
    # Older records predate this metadata.  They were produced without an
    # explicit rope override, so absence is equivalent to the default here.
    return cached.get("rope_scaling") == ROPE_SCALING


def _compatible_cached_record(cached, device_name, n_device):
    """Whether an old/new cache measures the same physical execution path."""
    try:
        brb = float(cached.get("brb", float("nan")))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(brb) or brb <= 0:
        return False
    return all((
        cached.get("model") == MODEL,
        cached.get("gpu") == device_name,
        int(cached.get("n_gpu", 1)) == n_device,
        cached.get("dtype") == DTYPE,
        int(cached.get("tp", 1)) == TP,
        int(cached.get("pp", 1)) == PP,
        cached.get("splitfuse_mask_mode") == SPLITFUSE_MASK_MODE,
        cached.get("chunk_attention_mode") == CHUNK_ATTN_MODE,
        _same_rope_scaling(cached),
    ))


def _find_compatible_legacy_cache(device_name, n_device, preferred_path):
    """Reuse pre-v7 cache files whose old fingerprint included run knobs."""
    candidates = []
    for name in os.listdir(CACHE_DIR):
        if not name.startswith("brb_") or not name.endswith(".json"):
            continue
        path = os.path.join(CACHE_DIR, name)
        if path == preferred_path:
            continue
        try:
            with open(path) as cache_file:
                record = json.load(cache_file)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if _compatible_cached_record(record, device_name, n_device):
            candidates.append((os.path.getmtime(path), path, record))
    # Prefer the newest compatible measurement if several historical fits
    # exist for exactly the same physical execution path.
    return max(candidates, default=None, key=lambda item: item[0])


def _device_name():
    import subprocess

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", GPU, "--query-gpu=name",
             "--format=csv,noheader"],
            text=True).strip().splitlines()[0]
        return out.strip()
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "product", "-i", GPU.split(",")[0]],
            text=True).strip()
        for line in out.splitlines():
            if ":" in line and any(
                    key in line.lower() for key in ("name", "product", "chip")):
                return "NPU " + line.split(":", 1)[1].strip()
        if out:
            return "NPU " + hashlib.sha1(out.encode()).hexdigest()[:12]
    except Exception:
        pass
    return "unknown_accelerator"


def _validate_config():
    failures = []
    if any(c <= 1 for c in CS):
        failures.append(f"all C values must be >1; got {CS}")
    if len(FIT_CS) < 4:
        failures.append(
            f"need at least four C values >= fit minimum {FIT_MIN_C}; "
            f"got {FIT_CS}")
    if len(DS) < 3:
        failures.append(
            f"need at least three usable D values; got {DS} for maxlen {_EFFLEN}")
    if not 1 <= PREFIX_FILL_THRESHOLD <= _EFFLEN:
        failures.append(
            "prefix-fill threshold must be in [1, effective maxlen]; "
            f"got {PREFIX_FILL_THRESHOLD} for {_EFFLEN}")
    if REPS < 3 or WARMUP_REPS < 1:
        failures.append("require REPS>=3 and WARMUP_REPS>=1")
    return failures


async def main():
    config_failures = _validate_config()
    if config_failures:
        print("CALIB FAILED: " + "; ".join(config_failures), flush=True)
        return None

    device_name = _device_name()
    n_device = len([g for g in GPU.split(",") if g.strip()])
    fp = fingerprint(device_name, n_device)
    out = os.path.join(CACHE_DIR, f"brb_{fp}.json")
    if os.path.exists(out):
        cached_record = json.load(open(out))
        cached = float(cached_record.get("brb", float("nan")))
        if math.isfinite(cached) and cached > 0:
            print(
                f"CACHED brb={cached:.1f} "
                f"(fingerprint {fp}, {device_name}) -> {out}",
                flush=True)
            print("BRB_RESULT_PATH=" + out, flush=True)
            return out
        print(
            f"IGNORING invalid cached brb={cached} -> recalibrating",
            flush=True)

    legacy = _find_compatible_legacy_cache(device_name, n_device, out)
    if legacy is not None:
        _, legacy_path, legacy_record = legacy
        cached = float(legacy_record["brb"])
        print(
            f"CACHED compatible legacy brb={cached:.1f} "
            f"(runtime fingerprint {fp}, stored fingerprint "
            f"{legacy_record.get('fingerprint', 'unknown')}) -> {legacy_path}",
            flush=True)
        print("BRB_RESULT_PATH=" + legacy_path, flush=True)
        return legacy_path

    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    probe = out + ".steps.jsonl"
    open(probe, "w").close()
    os.environ["LICHT_BRB_PROBE"] = probe
    eargs = dict(
        model=MODEL,
        gpu_memory_utilization=GMU,
        tensor_parallel_size=TP,
        pipeline_parallel_size=PP,
        max_num_batched_tokens=MAX_BATCHED_TOKENS,
        enforce_eager=True,
        dtype=DTYPE,
        trust_remote_code=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        long_prefill_token_threshold=PREFIX_FILL_THRESHOLD,
        licht_v2=True,
        additional_config={
            "ascend_scheduler_config": {
                "enabled": True,
                "enable_chunked_prefill": True,
            }
        },
    )
    if MAX_MODEL_LEN > 0:
        eargs["max_model_len"] = MAX_MODEL_LEN
    if ROPE_SCALING:
        eargs["rope_scaling"] = ROPE_SCALING
    args = AsyncEngineArgs(**eargs)
    engine = AsyncLLM.from_engine_args(args)
    print(
        f"ENGINE UP calib device={GPU} ({device_name}) fingerprint={fp} "
        f"C={CS} D={DS} reps={REPS}+{WARMUP_REPS}warmup",
        flush=True)

    rng = random.Random(0)
    params = SamplingParams(max_tokens=1, temperature=0.0)
    request_no = 0

    async def run_prompt(prompt, request_id):
        async for _ in engine.generate(
                TokensPrompt(prompt_token_ids=prompt), params, request_id):
            pass
        await asyncio.sleep(0.04)

    # Fill one real, block-aligned prefix per D. Probe requests share that
    # prefix and use unique suffixes. Their measured pre-step context is D.
    d_order = list(DS)
    rng.shuffle(d_order)
    for d in d_order:
        prefix = [rng.randint(100, 30000) for _ in range(d)]
        await run_prompt(prefix, f"brb_prefix_{request_no}_d{d}")
        request_no += 1

        c_order = list(CS)
        rng.shuffle(c_order)
        for c in c_order:
            for rep in range(WARMUP_REPS + REPS):
                suffix = [rng.randint(100, 30000) for _ in range(c)]
                await run_prompt(
                    prefix + suffix,
                    f"brb_probe_{request_no}_d{d}_c{c}_r{rep}")
                request_no += 1

        # Suffix probes are intentionally unique and otherwise accumulate in
        # the prefix-cache LRU. Clear them between D groups so large models
        # with a smaller KV pool do not evict a later group's hot base prefix.
        await engine.reset_prefix_cache()

    await asyncio.sleep(0.5)
    engine.shutdown()

    rows = [json.loads(line) for line in open(probe) if line.strip()]
    rows = [
        row for row in rows
        if row["n_sched"] > 0
        and row["dt"] > 0
        and row["sum_c"] > 0
        and row["sum_ctx"] > 0
    ]

    groups = {(c, d): [] for c in CS for d in DS}
    unexpected = {}
    for row in rows:
        key = (int(row["sum_c"]), int(row["sum_ctx"]))
        if key in groups:
            groups[key].append(float(row["dt"]) * 1000.0)
        else:
            unexpected[key] = unexpected.get(key, 0) + 1

    cell_ms = {}
    missing = []
    needed = WARMUP_REPS + REPS
    for key, values in groups.items():
        if len(values) < needed:
            missing.append((key, len(values)))
            continue
        cell_ms[key] = values[WARMUP_REPS:needed]
    if missing:
        print(
            "CALIB FAILED: real prefix hits did not produce the requested "
            f"(C,D) grid; missing={missing}, unexpected={unexpected}; "
            "not caching.",
            flush=True)
        return None

    fit = _fit_two_stage(cell_ms)
    reference_fallback = _reference_beta_fallback(fit)
    beta_r = fit["beta_r_ms_per_tok"]
    b = fit["b_ms_per_c_ctx"]
    brb = fit["brb"]
    failures = []
    if not all(math.isfinite(x) for x in (beta_r, b, brb)):
        failures.append("non-finite coefficient")
    if beta_r <= 0:
        failures.append(f"beta_r={beta_r:.3e} <= 0 (not identifiable)")
    if b <= 0:
        failures.append(f"b={b:.3e} <= 0")
    if not max(MIN_BRB, 0.0) < brb <= MAX_BRB:
        failures.append(f"brb={brb:.1f} outside (0, {MAX_BRB}]")
    if fit["min_context_fit_r2"] < MIN_STAGE1_R2:
        failures.append(
            "min context-slope R2 %.3f < %.3f"
            % (fit["min_context_fit_r2"], MIN_STAGE1_R2))
    if fit["slope_fit_r2"] < MIN_SLOPE_R2:
        failures.append(
            "slope-vs-C R2 %.3f < %.3f"
            % (fit["slope_fit_r2"], MIN_SLOPE_R2))
    if fit["max_slope_rel_error"] > MAX_SLOPE_REL_ERROR:
        failures.append(
            "operational slope relative error %.2f > %.2f"
            % (fit["max_slope_rel_error"], MAX_SLOPE_REL_ERROR))
    loo_warning = (fit["loo_chunk_max_rel_dev"] is not None
                   and fit["loo_chunk_max_rel_dev"]
                   > MAX_LOO_CHUNK_REL_DEV)
    if failures:
        print(
            "CALIB FAILED: " + "; ".join(failures) + "; not caching.",
            flush=True)
        print(
            "CALIB DIAGNOSTIC beta_r=%.6e b=%.6e brb=%.3f fit_cs=%s "
            "slopes=%s context_r2=%s slope_rel_error=%s"
            % (
                beta_r,
                b,
                brb,
                json.dumps(FIT_CS),
                json.dumps(
                    fit["context_slopes_ms_per_ctx_tok"], sort_keys=True),
                json.dumps(fit["context_fit_r2"], sort_keys=True),
                json.dumps(fit["slope_rel_error"], sort_keys=True),
            ),
            flush=True)
        return None

    record = {
        **fit,
        "r2": fit["slope_fit_r2"],
        "n_steps": REPS * len(CS) * len(DS),
        "fit_method": "joint_nonnegative_least_squares",
        "brb_kind": "operational_local_fit",
        "loo_stability_warning": loo_warning,
        "fit_c_min": FIT_MIN_C,
        "fit_cs": FIT_CS,
        "calibration_schema": CAL_SCHEMA,
        "cs": CS,
        "ds": DS,
        "reps": REPS,
        "warmup_reps": WARMUP_REPS,
        "fingerprint": fp,
        "gpu": device_name,
        "n_gpu": n_device,
        "model": MODEL,
        "dtype": DTYPE,
        "max_model_len": MAX_MODEL_LEN,
        "max_num_batched_tokens": MAX_BATCHED_TOKENS,
        "rope_scaling": ROPE_SCALING,
        "reference_fallback_used": reference_fallback is not None,
        "splitfuse_mask_mode": SPLITFUSE_MASK_MODE,
        "chunk_attention_mode": CHUNK_ATTN_MODE,
        "tp": TP,
        "pp": PP,
    }
    json.dump(record, open(out, "w"), indent=2)
    print(
        "CALIB DONE slope_r2=%.3f min_context_r2=%.3f "
        "max_slope_rel=%.2f loo_chunk_rel=%.2f "
        "beta_r=%.3e b=%.3e brb=%.1f -> %s"
        % (
            fit["slope_fit_r2"],
            fit["min_context_fit_r2"],
            fit["max_slope_rel_error"],
            fit["loo_chunk_max_rel_dev"] or 0.0,
            beta_r,
            b,
            brb,
            out,
        ),
        flush=True)
    print("BRB_RESULT_PATH=" + out, flush=True)
    return out


if __name__ == "__main__":
    asyncio.run(main())
