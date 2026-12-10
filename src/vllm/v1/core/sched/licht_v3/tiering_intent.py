# SPDX-License-Identifier: Apache-2.0
"""Wire format and bounded registry for experimental KV prefetch intents."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class TieringIntent:
    action: str
    job_id: str
    agent_round: int
    source_step: int
    admit_offset: int
    predicted_need_ts: float
    generation: int
    fingerprint: str = ""
    prefix_blocks: int = 0
    # Optional exact content-address chain.  This is populated only by the
    # experimental proxy-tokenized path; ordinary LICHT-V3 intents remain
    # byte-for-byte compatible through the defaults.
    block_hashes: tuple[int, ...] = ()

    def key(self) -> tuple[str, int]:
        return self.job_id, self.agent_round


def encode_intent(intent: TieringIntent) -> bytes:
    return json.dumps(asdict(intent), ensure_ascii=True).encode("ascii")


def decode_intent(payload: bytes) -> TieringIntent:
    value = json.loads(payload.decode("utf-8"))
    return TieringIntent(
        action=str(value["action"]), job_id=str(value["job_id"]),
        agent_round=int(value["agent_round"]),
        source_step=int(value["source_step"]),
        admit_offset=int(value["admit_offset"]),
        predicted_need_ts=float(value["predicted_need_ts"]),
        generation=int(value["generation"]),
        fingerprint=str(value.get("fingerprint", "")),
        prefix_blocks=int(value.get("prefix_blocks", 0)),
        block_hashes=tuple(int(item)
                           for item in value.get("block_hashes", ())),
    )


def encode_intent_batch(intents: list[TieringIntent]) -> bytes:
    return json.dumps([asdict(intent) for intent in intents],
                      ensure_ascii=True).encode("ascii")


def decode_intent_batch(payload: bytes) -> list[TieringIntent]:
    value = json.loads(payload.decode("utf-8"))
    if isinstance(value, dict):
        value = [value]
    return [decode_intent(json.dumps(item).encode("utf-8")) for item in value]


class IntentReceiver:
    """Background SUB receiver that exposes only the latest bounded batch."""

    def __init__(self, address: str, max_entries: int = 4096,
                 on_batch: Optional[Callable[[list[TieringIntent]], None]] = None):
        self.address = address
        self.max_entries = max(int(max_entries), 1)
        self.on_batch = on_batch
        self._latest: dict[tuple[str, int], TieringIntent] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="LichtV3-IntentSub")
        self._thread.start()

    def _run(self) -> None:
        try:
            import zmq
            context = zmq.Context()
            socket = context.socket(zmq.SUB)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.RCVHWM, 2)
            socket.setsockopt_string(zmq.SUBSCRIBE, "")
            socket.connect(self.address)
            socket.setsockopt(zmq.RCVTIMEO, 200)
        except Exception:
            return
        try:
            while not self._stop.is_set():
                try:
                    intents = decode_intent_batch(socket.recv())
                except zmq.Again:
                    continue
                except Exception:
                    continue
                latest = {intent.key(): intent
                          for intent in intents[-self.max_entries:]}
                with self._lock:
                    for key, intent in latest.items():
                        self._latest.pop(key, None)
                        self._latest[key] = intent
                    while len(self._latest) > self.max_entries:
                        self._latest.pop(next(iter(self._latest)))
                if self.on_batch is not None:
                    try:
                        self.on_batch(list(latest.values()))
                    except Exception:
                        pass
        finally:
            socket.close(linger=0)
            context.term()

    def snapshot(self) -> dict[tuple[str, int], TieringIntent]:
        with self._lock:
            now = time.time()
            self._latest = {
                key: intent for key, intent in self._latest.items()
                if intent.predicted_need_ts >= now
            }
            return dict(self._latest)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


@dataclass
class StagedPrefix:
    intent: TieringIntent
    slot_ids: tuple[int, ...]
    slot_gens: tuple[int, ...]
    size_bytes: int
    payload: Any
    release: Callable[[], None]
    created_ts: float


class StagedPrefixRegistry:
    """Thread-safe byte-bounded LRU with exact slot/generation matching."""

    def __init__(self, capacity_bytes: int):
        self.capacity_bytes = max(int(capacity_bytes), 0)
        self._entries: OrderedDict[tuple[str, int], StagedPrefix] = \
            OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def put(self, entry: StagedPrefix) -> bool:
        if entry.size_bytes <= 0 or entry.size_bytes > self.capacity_bytes:
            entry.release()
            return False
        releases = []
        with self._lock:
            old = self._entries.pop(entry.intent.key(), None)
            if old is not None:
                self._bytes -= old.size_bytes
                releases.append(old.release)
            while (self._entries
                   and self._bytes + entry.size_bytes > self.capacity_bytes):
                _, victim = self._entries.popitem(last=False)
                self._bytes -= victim.size_bytes
                releases.append(victim.release)
            self._entries[entry.intent.key()] = entry
            self._bytes += entry.size_bytes
        for release in releases:
            release()
        return True

    def consume(self, *, job_id: str, agent_round: int,
                slot_ids: list[int], slot_gens: list[int],
                now_ts: Optional[float] = None) -> Optional[StagedPrefix]:
        key = (str(job_id), int(agent_round))
        now = time.time() if now_ts is None else float(now_ts)
        release = None
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return None
            self._bytes -= entry.size_bytes
            valid = (
                now <= entry.intent.predicted_need_ts
                and tuple(slot_ids) == entry.slot_ids
                and tuple(slot_gens) == entry.slot_gens)
            if valid:
                return entry
            release = entry.release
        if release is not None:
            release()
        return None

    def expire(self, now_ts: Optional[float] = None) -> int:
        now = time.time() if now_ts is None else float(now_ts)
        releases = []
        with self._lock:
            for key, entry in list(self._entries.items()):
                if now > entry.intent.predicted_need_ts:
                    self._entries.pop(key)
                    self._bytes -= entry.size_bytes
                    releases.append(entry.release)
        for release in releases:
            release()
        return len(releases)

    def clear(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._bytes = 0
        for entry in entries:
            entry.release()
