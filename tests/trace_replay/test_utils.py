# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.trace_replay.utils import token_lcp_len


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([1, 2, 3], [1, 2, 3], 3),
        ([1, 2, 9], [1, 2, 3, 4], 2),
        ([], [1, 2], 0),
        ([1, 2], [1, 2, 3], 2),
    ],
)
def test_token_lcp_len(left, right, expected):
    assert token_lcp_len(left, right) == expected
