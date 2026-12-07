# Qwen4 in v1

Install LlamaFactory with Transformers 5.26.0, `tiktoken` and `xgrammar`, then run:

```bash
pip install "transformers==5.26.0" tiktoken xgrammar
# Select idle devices with CUDA_VISIBLE_DEVICES before launching.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True USE_HUB_KERNELS=0 USE_V1=1 \
  llamafactory-cli train examples/v1/train_full/train_full_qwen4.yaml
```

Choose the visible devices and process count for your machine. The example uses native FSDP2, meta initialization, CPU offload, eager attention, ordinary padded batches, and no kernel plugin or context/expert parallelism. `USE_HUB_KERNELS=0` selects the native PyTorch baseline instead of Transformers' automatic Hub kernel downloads. Full Qwen4-35B-A3B training requires substantial accelerator and host memory, including space to assemble the checkpoint's PLE n-gram embedding. Meta initialization shards storage before loading weights.

`dist_config.reduce_dtype: bfloat16` explicitly reduces gradient communication precision and memory; FP32 master parameters and optimizer states are retained. The FSDP2 default remains `float32`. On H20-3e, the PLE embedding's FP32 reduce-scatter buffer alone is about 76 GiB, and the tested four- and six-device configurations exhausted memory. CPU offload uses Gloo for CPU gradient collectives alongside NCCL for CUDA collectives.

Qwen4 requires `trust_remote_code: true` for its official Python tokenizer and processor. The tokenizer's remote import check also requires `xgrammar`, even when training does not use grammar-constrained generation. v1 calls their `apply_chat_template(tokenize=True)` directly and preserves the resulting token IDs. A custom Jinja template is not supported. See the [official tokenizer contract](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md).

Set `chat_template_kwargs.reasoning_effort` to `xhigh`, `high`, `low`, or `"off"` (quote `off` in YAML). `preserve_thinking: false` removes reasoning from earlier user tasks according to the official encoder. Without explicit thinking controls, v1 infers thinking from the supervised assistant's reasoning blocks. Use v1 `reasoning` content blocks for reasoning; literal `<think>` strings inside a `text` block remain ordinary text. Tool calls use the existing v1 `tool_call` blocks and JSON tool schemas.

Image/video inputs use v1 `image_url`/`video_url` blocks. The native processor expands media placeholders and supplies pixel values, grid shapes and multimodal token types. Audio inputs are rejected. `data/v1_multimodal_demo.yaml` shows the v1 data format.

Tokenizer/processor tests use the pinned official revision in `tests_v1/core/rendering/test_qwen4.py` and do not download model weights. An existing local snapshot can be supplied with `QWEN4_TEST_MODEL`. `tests_v1/core/test_qwen4_model.py` also covers nested PLE wrapping and two-GPU CPU-offload training/checkpoint restoration. NPU, LoRA, ZeRO-3, rank0 initialization, quantization, padding-free batching, CP/EP and fused kernels require separate validation.

GPU validation used the complete checkpoint on four H20-3e devices with PyTorch 2.12.0+cu130 and Transformers 5.26.0: two full-tuning steps, DCP save, and a fresh-process resume through step 3. The run used a fixed 96-sample text subset, cutoff 128, micro-batch 1/global batch 4, seed 42, activation checkpointing, and the offload/reduction settings above. Peak allocated GPU memory was approximately 121 GiB per device. This establishes a short functional run; the example's longer context and longer training require their own memory/precision checks.
