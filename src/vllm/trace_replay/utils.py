# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence


def token_lcp_len(left: Sequence[int], right: Sequence[int]) -> int:
    """Return the exact reusable token prefix shared by two renderings."""
    limit = min(len(left), len(right))
    for idx in range(limit):
        if left[idx] != right[idx]:
            return idx
    return limit
