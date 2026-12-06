# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Sequence

import torch

from vllm.v1.outputs import SpecDecodeStep


def collect_spec_decode_steps(
    req_ids: list[str],
    draft_lengths: Sequence[int],
    draft_ids: torch.Tensor,
    logits: torch.Tensor,
    target_rows: torch.Tensor,
    block_size: int,
    top_k: int,
) -> dict[str, SpecDecodeStep]:
    """Capture the draft rows from unmodified target logits."""
    token_ids = draft_ids.tolist()
    if top_k >= 0:
        # Keep the largest allocation bounded for long speculative batches.
        proposal_logp: list[float] = []
        top_logp: list[list[float]] = []
        top_ids: list[list[int]] = []
        for offset in range(0, draft_ids.numel(), 256):
            rows = target_rows[offset : offset + 256]
            ids = draft_ids[offset : offset + 256]
            target_logits = logits[rows].float()
            normalizer = target_logits.logsumexp(dim=-1, keepdim=True)
            proposal_logp.extend(
                (target_logits.gather(1, ids.long().clamp_min(0)[:, None]) - normalizer)
                .squeeze(1)
                .tolist()
            )
            values, indices = target_logits.topk(top_k)
            top_logp.extend((values - normalizer).tolist())
            top_ids.extend(indices.tolist())

    steps = {}
    offset = 0
    for req_id, length in zip(req_ids, draft_lengths, strict=True):
        end = offset + length
        ids = token_ids[offset:end]
        padding = block_size - length
        step = SpecDecodeStep(draft_propose_token_ids=ids + [-1] * padding)
        if top_k >= 0:
            step.target_propose_token_ids_logp = [
                value if token_id >= 0 and math.isfinite(value) else None
                for token_id, value in zip(ids, proposal_logp[offset:end])
            ] + [None] * padding
            step.target_top_k_logp = [
                [
                    value if token_id >= 0 and math.isfinite(value) else None
                    for value in values
                ]
                for token_id, values in zip(ids, top_logp[offset:end])
            ] + [[None] * top_k for _ in range(padding)]
            step.target_top_k_ids = [
                values if token_id >= 0 else [-1] * top_k
                for token_id, values in zip(ids, top_ids[offset:end])
            ] + [[-1] * top_k for _ in range(padding)]
        steps[req_id] = step
        offset = end
    return steps
