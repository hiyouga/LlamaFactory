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


from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..extras import logging
from ..extras.constants import DATA_CONFIG


if TYPE_CHECKING:
    from datasets import Dataset

    from .parser import DatasetAttr


logger = logging.get_logger(__name__)


def schema_error(dataset_attr: "DatasetAttr", reason: str) -> ValueError:
    return ValueError(
        f"Cannot infer the schema for dataset {dataset_attr.dataset_name!r}: {reason}. Use `{DATA_CONFIG}`."
    )


def infer_dataset_schema(dataset: "Dataset", dataset_attr: "DatasetAttr", stage: str) -> "DatasetAttr":
    r"""Resolve one supported mapping from the columns and leave row checks to conversion."""
    if not len(dataset):
        raise schema_error(dataset_attr, "the file has no examples")

    columns = set(dataset.column_names)
    if columns & {"history", "tools", "kto_tag"}:
        raise schema_error(dataset_attr, "history, tool and KTO columns require an explicit mapping")

    if stage == "pt":
        candidates = {"plain text": {"prompt": "text"}}
    elif stage == "rm":  # DPO also uses the RM data-loading stage.
        candidates = {
            "prompt preferences": {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"},
            "Alpaca preferences": {"prompt": "instruction", "chosen": "chosen", "rejected": "rejected"},
        }
    else:
        if columns & {"chosen", "rejected"}:
            raise schema_error(dataset_attr, "preference columns require a preference training stage")

        candidates = {
            "Alpaca": {"prompt": "instruction", "response": "output"},
            "prompt/response": {"prompt": "prompt", "response": "response"},
            "ShareGPT": {"messages": "conversations"},
            "OpenAI messages": {"messages": "messages"},
        }

    matches = [(name, mapping) for name, mapping in candidates.items() if columns.issuperset(mapping.values())]
    if not matches:
        raise schema_error(dataset_attr, f"no supported {stage} mapping for columns {sorted(columns)}")
    if len(matches) > 1:
        raise schema_error(dataset_attr, f"ambiguous columns match {', '.join(name for name, _ in matches)}")

    name, mapping = matches[0]
    for column in ("system", "images", "videos", "audios"):
        if column in columns:
            mapping[column] = column

    if mapping.get("prompt") == "instruction" and "input" in columns:
        mapping["query"] = "input"

    tags = {}
    formatting = "sharegpt" if "messages" in mapping else "alpaca"
    if name == "OpenAI messages":
        tags = dict(role_tag="role", content_tag="content", user_tag="user", assistant_tag="assistant")

    logger.info_rank0(f"Inferred {name} for dataset {dataset_attr.dataset_name!r} with mapping {mapping | tags}.")
    defaults = dict(prompt=None, query=None, response=None, messages=None)
    return replace(dataset_attr, formatting=formatting, ranking=stage == "rm", **(defaults | mapping | tags))


def validate_inferred_example(example: dict[str, Any], index: int, dataset_attr: "DatasetAttr") -> None:
    r"""Reject malformed rows before registered converters can coerce or drop them."""
    for column in (dataset_attr.prompt, dataset_attr.response, dataset_attr.chosen, dataset_attr.rejected):
        if column is not None and not isinstance(example[column], str):
            raise schema_error(dataset_attr, f"row {index + 1} requires a string in {column!r}")

    for column in (dataset_attr.query, dataset_attr.system):
        if column is not None and example[column] is not None and not isinstance(example[column], str):
            raise schema_error(dataset_attr, f"row {index + 1} requires a string or null in {column!r}")

    if dataset_attr.ranking and not (
        example[dataset_attr.prompt].strip() or (dataset_attr.query and (example[dataset_attr.query] or "").strip())
    ):
        raise schema_error(dataset_attr, f"row {index + 1} requires nonempty prompt text for a preference pair")

    for column in (dataset_attr.images, dataset_attr.videos, dataset_attr.audios):
        if column is not None:
            value = example[column]
            if value is not None and not isinstance(value, str):
                if not isinstance(value, list) or not all(isinstance(path, str) for path in value):
                    raise schema_error(dataset_attr, f"row {index + 1} requires media paths in {column!r}")

    if dataset_attr.messages is not None:
        column = dataset_attr.messages
        messages = example[column]
        if not isinstance(messages, list) or not messages:
            raise schema_error(dataset_attr, f"row {index + 1} requires a nonempty list in {column!r}")

        roles = []
        for message in messages:
            if (
                not isinstance(message, dict)
                or not isinstance(message.get(dataset_attr.content_tag), str)
                or message.get("tool_calls") is not None
                or message.get("function_call") is not None
            ):
                raise schema_error(dataset_attr, f"row {index + 1} requires text-only turns in {column!r}")

            roles.append(message.get(dataset_attr.role_tag))

        if roles[0] == dataset_attr.system_tag:
            if dataset_attr.system and example[dataset_attr.system]:
                raise schema_error(
                    dataset_attr, f"row {index + 1} defines a system prompt both in and outside the chat"
                )

            roles = roles[1:]

        expected_pair = [dataset_attr.user_tag, dataset_attr.assistant_tag]
        if not roles or len(roles) % 2 or roles != expected_pair * (len(roles) // 2):
            raise schema_error(
                dataset_attr, f"row {index + 1} requires alternating user/assistant turns in {column!r}"
            )
