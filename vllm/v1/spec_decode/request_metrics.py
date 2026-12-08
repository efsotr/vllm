# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from vllm.v1.outputs import SpecDecodeStep


@dataclass
class TargetProbabilityRequest:
    top_k: int
    # V2 indexes the verifier's packed logits. V1 already has draft-only probabilities.
    packed_draft_rows: tuple[torch.Tensor, torch.Tensor] | None = None
    scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    include_topk_res: bool = False
    logits_dtype: torch.dtype | None = None
    include_draft_prob: bool = False
    draft_probs: torch.Tensor | None = None

    def pack_top_probs(self, top: torch.Tensor) -> torch.Tensor:
        """Pack the residual before the caller casts probabilities for export."""
        if self.include_topk_res:
            top = top.float()
            return torch.cat((top, 1 - top.sum(-1, keepdim=True)), dim=-1)
        return top


def collect_spec_decode_steps(
    req_ids: list[str],
    draft_lengths: Sequence[int],
    draft_ids: torch.Tensor,
    block_size: int,
    probability_request: TargetProbabilityRequest | None = None,
) -> dict[str, SpecDecodeStep]:
    token_ids = draft_ids.tolist()
    draft_probs = None
    if probability_request is not None and probability_request.draft_probs is not None:
        draft_probs = probability_request.draft_probs.tolist()
    if probability_request is not None and probability_request.scores is not None:
        proposal, top, indices = probability_request.scores
        proposal_probs = proposal.tolist()
        top_probs = top.tolist()
        top_ids = indices.tolist()
        top_k = probability_request.top_k
        num_probs = top_k + probability_request.include_topk_res

    steps = {}
    offset = 0
    for req_id, length in zip(req_ids, draft_lengths, strict=True):
        end = offset + length
        ids = token_ids[offset:end]
        padding = block_size - length
        step = SpecDecodeStep(draft_propose_token_ids=ids + [-1] * padding)
        if draft_probs is not None:
            step.draft_propose_token_ids_p = [
                value if token_id >= 0 and math.isfinite(value) else None
                for token_id, value in zip(ids, draft_probs[offset:end])
            ] + [None] * padding
        if probability_request is not None and probability_request.scores is not None:
            step.target_propose_token_ids_p = [
                value if token_id >= 0 and math.isfinite(value) else None
                for token_id, value in zip(ids, proposal_probs[offset:end])
            ] + [None] * padding
            step.target_top_k_p = [
                [
                    value if token_id >= 0 and math.isfinite(value) else None
                    for value in values
                ]
                for token_id, values in zip(ids, top_probs[offset:end])
            ] + [[None] * num_probs for _ in range(padding)]
            step.target_top_k_ids = [
                values if token_id >= 0 else [-1] * top_k
                for token_id, values in zip(ids, top_ids[offset:end])
            ] + [[-1] * top_k for _ in range(padding)]
        steps[req_id] = step
        offset = end
    return steps
