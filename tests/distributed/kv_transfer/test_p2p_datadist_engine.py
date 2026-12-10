# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import unittest

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_datadist_engine import (  # noqa: E501
    P2pDataDistEngine)


def _engine(*, producer: bool = True) -> P2pDataDistEngine:
    engine = P2pDataDistEngine.__new__(P2pDataDistEngine)
    engine.config = SimpleNamespace(is_kv_producer=producer)
    engine._block_map = "slot"
    engine._agent_metadata = {
        "server_id": "server-a",
        "device_id": "0" if producer else "1",
        "device_ip": "10.0.0.1" if producer else "10.0.0.2",
        "cluster_id": 1 if producer else 2,
    }
    return engine


class TestP2pDataDistEngine(unittest.TestCase):

    def test_pair_rank_table_same_server(self) -> None:
        engine = _engine(producer=True)
        remote = {
            "server_id": "server-a",
            "device_id": "1",
            "device_ip": "10.0.0.2",
            "cluster_id": 2,
        }

        table = engine._build_pair_rank_table(remote)

        self.assertEqual(table["server_count"], "1")
        self.assertEqual(len(table["server_list"]), 1)
        self.assertEqual(table["server_list"][0]["device"], [{
            "device_id": "0",
            "device_ip": "10.0.0.1",
            "rank_id": "0",
        }, {
            "device_id": "1",
            "device_ip": "10.0.0.2",
            "rank_id": "1",
        }])

    def test_pair_rank_table_cross_server_decode_side(self) -> None:
        engine = _engine(producer=False)
        remote = {
            "server_id": "server-b",
            "device_id": "0",
            "device_ip": "10.0.1.1",
            "cluster_id": 1,
        }

        table = engine._build_pair_rank_table(remote)

        self.assertEqual(table["server_count"], "2")
        self.assertEqual(
            [server["server_id"] for server in table["server_list"]],
            ["server-b", "server-a"])
        self.assertEqual(
            table["server_list"][0]["device"][0]["rank_id"], "0")
        self.assertEqual(
            table["server_list"][1]["device"][0]["rank_id"], "1")

    def test_validate_remote_layout(self) -> None:
        engine = _engine()
        engine._layout = {
            "layer_names": ["layer.0", "layer.1"],
            "shape": [2, 16, 64, 8, 128],
            "dtype": "torch.bfloat16",
            "block_dim": 1,
            "physical_block_size": 64,
        }

        engine._validate_remote_layout(dict(engine._layout))

        mismatch = dict(engine._layout)
        mismatch["physical_block_size"] = 128
        with self.assertRaisesRegex(RuntimeError, "physical_block_size"):
            engine._validate_remote_layout(mismatch)

    def test_expand_logical_blocks_to_physical_blocks(self) -> None:
        engine = _engine()
        cache = torch.empty((2, 32, 64, 8, 128), dtype=torch.bfloat16)

        block_ids, physical_size = engine._expand_physical_block_ids(
            cache,
            block_dim=1,
            logical_block_ids=[3, 7],
            logical_block_size=128)

        self.assertEqual(physical_size, 64)
        self.assertEqual(block_ids, [6, 7, 14, 15])


if __name__ == "__main__":
    unittest.main()
