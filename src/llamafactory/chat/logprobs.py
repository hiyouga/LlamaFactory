# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import math
from functools import cache
from typing import TYPE_CHECKING

import torch

from .base_engine import GeneratedTokenLogprob, TokenLogprob, TokenLogprobsUnavailableError


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


def extract_token_logprobs(
    tokenizer: "PreTrainedTokenizer",
    token_ids: torch.Tensor,
    scores: tuple[torch.Tensor, ...],
    beam_indices: torch.Tensor | None,
    eos_ids: list[int],
    top_logprobs: int,
    skip_special_tokens: bool,
) -> list[list[GeneratedTokenLogprob]]:
    """Align processed generation scores with the selected token and its beam at each step."""
    step_count = token_ids.shape[1]
    if step_count == 0:
        return [[] for _ in token_ids]
    if len(scores) < step_count or (beam_indices is not None and beam_indices.shape[1] < step_count):
        raise TokenLogprobsUnavailableError("This model's generation scores do not align with its output tokens.")

    selected_logprobs, candidate_ids, candidate_logprobs = [], [], []
    for step, step_scores in enumerate(scores[:step_count]):
        if beam_indices is not None:
            # A negative beam index marks padding. Gather a valid placeholder and skip it below.
            step_scores = step_scores.index_select(0, beam_indices[:, step].clamp_min(0))

        step_scores = step_scores.float()
        log_normalizer = step_scores.logsumexp(dim=-1, keepdim=True)
        selected_logprobs.append(step_scores.gather(1, token_ids[:, step : step + 1]) - log_normalizer)
        if top_logprobs:
            values, ids = step_scores.topk(min(top_logprobs, step_scores.shape[-1]))
            candidate_ids.append(ids)
            candidate_logprobs.append(values - log_normalizer)

    tokens = token_ids.tolist()
    selected = torch.cat(selected_logprobs, dim=1).tolist()
    beams = beam_indices.tolist() if beam_indices is not None else None
    top_ids = torch.stack(candidate_ids, dim=1).tolist() if top_logprobs else None
    top_scores = torch.stack(candidate_logprobs, dim=1).tolist() if top_logprobs else None
    skipped_ids = set(tokenizer.all_special_ids) if skip_special_tokens else set()
    stop_ids = set(eos_ids)

    @cache
    def decode(token_id: int) -> tuple[str, list[int] | None]:
        token = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        return token, None if "\ufffd" in token else list(token.encode("utf-8"))

    output = []
    for row, row_tokens in enumerate(tokens):
        entries = []
        for step, token_id in enumerate(row_tokens):
            if beams is not None and beams[row][step] < 0:
                break

            if token_id not in skipped_ids:
                token, token_bytes = decode(token_id)
                logprob = selected[row][step]
                if not math.isfinite(logprob):
                    raise TokenLogprobsUnavailableError("The generated token has no finite log probability.")

                candidates = []
                if top_ids is not None:
                    for candidate_id, score in zip(top_ids[row][step], top_scores[row][step]):
                        if math.isfinite(score):
                            text, candidate_bytes = decode(candidate_id)
                            candidates.append(TokenLogprob(token=text, logprob=score, bytes=candidate_bytes))

                entries.append(
                    GeneratedTokenLogprob(token=token, logprob=logprob, bytes=token_bytes, top_logprobs=candidates)
                )

            if token_id in stop_ids:
                break

        output.append(entries)

    return output
