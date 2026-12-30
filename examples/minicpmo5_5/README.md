# MiniCPM-o 5.5 multimodal LoRA

Fine-tune [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) with LLaMA-Factory v0 on one GPU. Train for eight steps on synthetic image, audio and video conversations, then compare text answers with and without the LoRA adapter.

本例用 LLaMA-Factory v0 在单卡上微调 [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5)。先生成 8 条包含图片、音频或视频的训练样本，训练 8 步，再对比加载 LoRA 前后的文本回答。

> **Model compatibility** — `o55_toolkit==0.2.1` cannot prepare the public revision [`b2edea7`](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/b2edea784972888c43d42ce5c76d97ea5814d4b9). If step 2 reports `unrecognized model source`, stop and wait for a compatible release. Keep the original model files and the source check intact.
>
> **模型兼容性**　`o55_toolkit==0.2.1` 还不支持公开版本 [`b2edea7`](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/b2edea784972888c43d42ce5c76d97ea5814d4b9)。如果第 2 步提示 `unrecognized model source`，请暂停并等待兼容版本。请勿修改模型文件或跳过源码检查。

## Before you start / 准备环境

- Use Linux, a fresh Python 3.12 environment and one GPU with BF16 support. The reference setup uses an H100 80 GB.
- Install CUDA-compatible builds of PyTorch 2.10.0, torchvision 0.25.0 and torchaudio 2.10.0. Generating the examples requires FFmpeg with libx264 and AAC encoders, plus ffprobe.
- Download the complete model, including its weights, configuration, tokenizer and Python files. Review the Python files first because loading the model runs this code.

- 准备 Linux、独立的 Python 3.12 环境和一张支持 BF16 的 GPU。参考配置使用 H100 80 GB。
- 安装与 CUDA 匹配的 PyTorch 2.10.0、torchvision 0.25.0 和 torchaudio 2.10.0。生成样本还需要带 libx264 和 AAC 编码器的 FFmpeg，以及 ffprobe。
- 下载完整模型，包括权重、配置、分词器和 Python 文件。加载模型会执行其中的 Python 代码，请先检查这些文件。

## 1. Install dependencies / 安装依赖

Start at the repository root and use the same Bash session throughout. Set `MODEL_DIR` to the absolute path of the downloaded model. `o55_toolkit 0.2.1` processes media, builds training labels and supplies the dependency list for this example.

从仓库根目录开始，在同一个 Bash 终端依次执行命令。把 `MODEL_DIR` 改为本地模型目录的绝对路径。下面安装的 `o55_toolkit 0.2.1` 负责处理媒体文件、生成训练标签，并提供本例的依赖清单。

```bash
REPO="$PWD"
MODEL_DIR="/absolute/path/to/MiniCPM-o-5_5"
mkdir -p work
RUN=$(mktemp -d "$REPO/work/minicpmo55.XXXXXXXX")
echo "Run directory: $RUN"
python -m pip install -r requirements/minicpmo5_5.txt
python -c 'import sys, o55_toolkit as o; o.export_framework("lf", sys.argv[1])' "$RUN/requirements"
python -m pip install -r "$RUN/requirements/lf.txt" -e .
python -m pip check
```

This recipe uses Transformers 5.24.0 and datasets 4.0.0. For reproducibility, use a clean environment without flash-linear-attention. Keep the default loss and disable label smoothing, DFT, EAFT and ASFT so the model receives the training labels. For loss evaluation during training, set `per_device_eval_batch_size: 1`. Use step 4 for generation. Cached conversations still use the current `cutoff_len` when media are expanded.

本例使用 Transformers 5.24.0 和 datasets 4.0.0。为复现实验，请使用未安装 flash-linear-attention 的独立环境。请保留默认损失函数，关闭标签平滑、DFT、EAFT 和 ASFT，以确保模型收到训练标签。训练时如需评估损失，请设置 `per_device_eval_batch_size: 1`。生成回答请参考第 4 步。即使加载缓存，展开媒体时仍按本次设置的 `cutoff_len` 检查长度。

## 2. Prepare the model and data / 准备模型和数据

`prepare_model_dir` returns the path to use for training. Keep the original directory in place because the function may create `$RUN/model-view` with links to the downloaded weights.

`prepare_model_dir` 返回训练时使用的模型路径。请保留原始模型目录，因为这个函数可能会在 `$RUN/model-view` 中创建指向原始权重的链接。

```bash
export USE_V1=0 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
export O55_SPARSE_LOGITS=1 O55_AUDIO=frozen O55_TTS=0 O55_REFERENCE_GDN=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset MODEL
MODEL=$(python -c 'import sys, o55_toolkit as o; print(o.prepare_model_dir(*sys.argv[1:]))' "$MODEL_DIR" "$RUN/model-view") &&
    export MODEL &&
    python -c 'import sys, o55_toolkit as o; o.make_examples(sys.argv[1], count=12, evaluation=True)' "$RUN/demo" &&
    cd "$RUN/demo"
```

Run this check from `$RUN/demo`. It should print **8**, the number of conversations in `mixed.jsonl`. The `count=12` argument controls a separate set of color examples in `colors.jsonl`.

在 `$RUN/demo` 下运行校验命令。预期输出为 **8**，即训练文件 `mixed.jsonl` 中的对话数。`count=12` 控制另一个文件 `colors.jsonl` 中的颜色识别样本数。

```bash
python -c 'import os, o55_toolkit as o; print(o.validate_data(os.environ["MODEL"], "mixed.jsonl")["rows"])'
```

## 3. Train the LoRA adapter / 训练 LoRA

Stay in `$RUN/demo`, where `dataset_info.json` maps `dataset=mixed` to `mixed.jsonl`. The example trains for one epoch with one conversation per step and packing disabled. It saves checkpoints at steps 4 and 8. Only assistant replies and their end tokens contribute to the loss. LoRA updates the query and value projections in the language model’s attention layers.

继续在 `$RUN/demo` 下训练。命令中的 `dataset=mixed` 会通过当前目录的 `dataset_info.json` 读取 `mixed.jsonl`。示例训练一轮，每步处理一条对话，关闭样本拼接（packing），在第 4 步和第 8 步保存检查点。只有助手回答及其结束符参与损失计算。本例只更新语言模型注意力层中查询（Q）和值（V）投影的 LoRA 参数。

```bash
llamafactory-cli train "$REPO/examples/minicpmo5_5/train.yaml" \
    model_name_or_path="${MODEL:?Run step 2 first}" dataset=mixed output_dir="$PWD/out" save_steps=4
```

## 4. Compare answers / 对比微调前后的回答

Use the 24 separate conversations in `evaluation.jsonl` to compare the base model with `out/checkpoint-8`. With `heldout=True`, the last assistant reply in each conversation is kept as a reference and hidden from the model.

用 `evaluation.jsonl` 中另外 24 条对话，对比原模型和加载 `out/checkpoint-8` 后的回答。`heldout=True` 会把每条对话的最后一轮助手回答单独保留为参考答案，生成时模型看不到它。

```bash
python - <<'PY'
import os
import o55_toolkit as o55

result = o55.predict(
    os.environ["MODEL"], "evaluation.jsonl", adapters=["out/checkpoint-8"],
    heldout=True, output="predictions.json", max_new_tokens=16,
)
for name in ("base", "adapter_0"):
    print(name, result[name]["predictions"][0])
PY
```

The command prints the first result for `base` and `adapter_0` and saves all answers to `$RUN/demo/predictions.json`. These synthetic examples check training and adapter loading. Use independent data to assess performance on your task.

终端会显示第一条样本的原模型回答（`base`）和微调后回答（`adapter_0`）。全部结果保存在 `$RUN/demo/predictions.json`。合成样本用于检查训练和加载流程，实际效果需要用自己的独立数据评估。

## Use your own data / 换成自己的数据

Start again at step 1 from the repository root to create a fresh run directory. In step 2, replace `$RUN/demo/mixed.jsonl` before validation. Write one conversation per line. An optional initial `system` message can precede alternating `user` and `assistant` turns. End with an answer. This example uses the sound in a video.

回到仓库根目录，从第 1 步开始创建新的运行目录。第 2 步进入 `$RUN/demo` 后，先替换 `mixed.jsonl`，再运行校验命令。每行写一段对话，可在开头放一条 `system` 消息，随后 `user` 和 `assistant` 交替出现，以助手回答结束。下面的样本要求模型听视频中的声音，判断音调高低。

```json
{"messages":[{"role":"user","content":"<video_audio>Is the tone high or low?"},{"role":"assistant","content":"low"}],"images":[],"audios":[],"videos":["media/clip-0.mp4"]}
```

| Marker / 标记 | Field / 字段 | Input / 输入内容 |
| --- | --- | --- |
| `<image>` | `images` | Image / 图片 |
| `<audio>` | `audios` | Audio recording / 录音 |
| `<video>` | `videos` | Video frames only / 仅视频画面 |
| `<video_audio>` | `videos` | Video frames and audio / 视频画面和声音 |

- Put markers in user messages only. For each media type, list local files in marker order. You can omit unused media columns. Relative paths start at the JSONL directory. Do not mix `<video>` and `<video_audio>` in the same row.
- Use short video clips and 0.09–30 seconds per recording. All assistant turns are supervised. Omit per-message `loss` and `loss_scale`. Media settings are fixed, so omit `chat_template_kwargs` from the row.
- Keep each conversation within 8,192 tokens after media expansion. Keep the batch size at one per GPU and packing disabled.
- In step 4, use the checkpoint you actually saved and replace `evaluation.jsonl` with separate conversations that include reference answers.

- 媒体标记只放在用户消息中。同类文件按标记出现的顺序填写，路径相对于 JSONL 所在目录。未使用的媒体列可省略。同一行不能混用 `<video>` 和 `<video_audio>`。
- 请先把长视频切成短片，每段录音为 0.09 至 30 秒。每轮助手回答都参与训练，消息中请省略 `loss` 和 `loss_scale`。媒体处理参数固定，请勿在样本中添加 `chat_template_kwargs`。
- 图片、音频和视频转换成模型输入后，每条对话的总长度不能超过 8192 个 token。保持每卡一条样本，关闭样本拼接。
- 第 4 步改用实际保存的检查点，并把 `evaluation.jsonl` 换成带参考答案的独立对话。

## Optional offline duplex training / 离线双工训练（可选）

Offline duplex records already contain aligned labels. Omit `default_system` and leave the row's `system` field empty, including any column mapped to `system` in `dataset_info.json`. In ordinary conversations, the row's system message takes precedence over `default_system`.

离线双工记录的标签已经对齐。请勿设置 `default_system`，每条记录的 `system` 字段也应省略或留空。在 `dataset_info.json` 中映射到 `system` 的自定义列同样适用。普通对话优先使用样本中的系统消息，缺省时才使用 `default_system`。

If you previously saved duplex records with `tokenized_path`, rebuild them from the original JSONL in a new directory. Loading a saved dataset skips the row checks.

如果之前用 `tokenized_path` 保存过双工数据，请从原始 JSONL 重新处理并保存到新目录。直接加载旧数据会跳过逐行检查。

After step 2, you can train the model to decide when to listen or speak. Run the following from `$RUN/demo` to export 12 labeled conversations and train a separate adapter in `duplex-out/`. Tool results provide context only. Training does not call tools or synthesize speech.

如果希望模型学习何时听、何时说，完成第 2 步后可在 `$RUN/demo` 下单独运行以下命令。示例导出 12 条带标注的对话，训练结果保存在 `duplex-out/`。工具返回值仅用作上下文，训练时不会调用真实工具或合成语音。

```bash
python - <<'PY'
import os
import o55_toolkit as o55

data = o55.export_cases("duplex")
print(o55.validate_manifest(data["manifest"]))
o55.train("lf", model=os.environ["MODEL"], manifest=data["manifest"], output="duplex-out")
PY
```
