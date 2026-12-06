# Qwen4 in v1

Install LlamaFactory with Transformers 5.26.0, `tiktoken` and `xgrammar`, then run:

```bash
pip install "transformers==5.26.0" tiktoken xgrammar
USE_V1=1 llamafactory-cli train examples/v1/train_full/train_full_qwen4.yaml
```

Choose the visible CUDA/NPU devices and process count for your machine. The example uses native FSDP2, meta initialization, eager attention, ordinary padded batches, and no kernel plugin or context/expert parallelism. Full Qwen4-35B-A3B training requires sufficient accelerator and host memory, including space to assemble the checkpoint's PLE n-gram embedding. Meta initialization shards storage before loading weights.

Qwen4 requires `trust_remote_code: true` for its official Python tokenizer and processor. The tokenizer's remote import check also requires `xgrammar`, even when training does not use grammar-constrained generation. v1 calls their `apply_chat_template(tokenize=True)` directly and preserves the resulting token IDs. A custom Jinja template is not supported. See the [official tokenizer contract](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md).

Set `chat_template_kwargs.reasoning_effort` to `xhigh`, `high`, `low`, or `off`. `preserve_thinking: false` removes reasoning from earlier user tasks according to the official encoder. Without explicit thinking controls, v1 infers thinking from the supervised assistant's reasoning blocks. Use v1 `reasoning` content blocks for reasoning; literal `<think>` strings inside a `text` block remain ordinary text. Tool calls use the existing v1 `tool_call` blocks and JSON tool schemas.

Image/video inputs use v1 `image_url`/`video_url` blocks. The native processor expands media placeholders and supplies pixel values, grid shapes and multimodal token types. Audio inputs are rejected. `data/v1_multimodal_demo.yaml` shows the v1 data format.

CPU tokenizer/processor tests use the pinned official revision in `tests_v1/core/rendering/test_qwen4.py` and do not download model weights. An existing local snapshot can be supplied with `QWEN4_TEST_MODEL`. Full-model CUDA/NPU runs, nontrivial FSDP2 topologies, LoRA, ZeRO-3, meta/rank0 initialization, CPU offload, quantization, padding-free batching, CP/EP and fused kernels require separate validation; this example does not establish their correctness or performance.
