# MiniCPM-o 5.5 multimodal LoRA

Use the v0 training CLI with an audited local snapshot of `openbmb/MiniCPM-o-5_5`. This example runs remote model code. The optional `o55_toolkit` wheel handles media expansion, labels and adapter evaluation. Only this model needs the companion package.

Start at the repository root in a new Python 3.12 environment with the appropriate PyTorch 2.10.0, torchvision 0.25.0 and torchaudio 2.10.0 builds. Install FFmpeg and ffprobe with libx264 and AAC support. The reference GPU is an H100 80 GB. Set `WHEEL` and `MODEL` to your local paths. The checked-out branch already contains the integration. Only the requirements from `export_framework` are used below.

```bash
set -e
REPO="$PWD"
WHEEL=/absolute/path/to/o55_toolkit-0.1.0rc2-py3-none-any.whl
MODEL=/absolute/path/to/MiniCPM-o-5_5
mkdir -p work/temp work/cache
export TMPDIR="$PWD/work/temp" TMP="$PWD/work/temp" TEMP="$PWD/work/temp" XDG_CACHE_HOME="$PWD/work/cache"
python -m pip install "$WHEEL"
python -c 'import o55_toolkit as o; o.export_framework("lf", "work/requirements")'
python -m pip install -r work/requirements/lf.txt -e .
python -m pip check
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO O55_SPARSE_LOGITS=1
export O55_AUDIO=frozen O55_TTS=0 O55_REFERENCE_GDN=1 PYTORCH_ALLOC_CONF=expandable_segments:True
MODEL=$(python -c 'import sys, o55_toolkit as o; print(o.prepare_model_dir(*sys.argv[1:]))' "$MODEL" "$PWD/work/model-view")
export MODEL
python -c 'import o55_toolkit as o; o.make_examples("work/demo", count=12, evaluation=True)'
cd work/demo
python -c 'import os, o55_toolkit as o; print(o.validate_data(os.environ["MODEL"], "mixed.jsonl"))'
llamafactory-cli train "$REPO/examples/minicpmo5_5/train.yaml" model_name_or_path="$MODEL" dataset=mixed output_dir="$PWD/out" save_steps=4
python - <<'PY'
import os
import o55_toolkit as o55

o55.predict(os.environ["MODEL"], "evaluation.jsonl", adapters=["out/checkpoint-8"],
            heldout=True, output="predictions.json", max_new_tokens=16)
PY
```

```json
{"messages":[{"role":"user","content":"<video_audio>Is the tone high or low?"},{"role":"assistant","content":"low"}],"images":[],"audios":[],"videos":["media/clip-0.mp4"]}
```

Each row uses ordered local media lists. Use `<image>` for images, `<audio>` for recordings, `<video>` for frames alone and `<video_audio>` for frames with sound. Use separate rows for the two video markers. Only assistant text and EOS receive labels. This example trains language attention Q/V adapters on eight synthetic rows. Use one example per device with packing disabled. Keep the original model directory in place because the compatibility view links to it.

For offline duplex training, run the following from the same environment. The exported manifest references local tensor records with their own labels. Tool responses are context. This test does not execute tools or synthesize speech.

## 中文使用说明

在已适配的仓库根目录执行，使用经过审核的本地完整模型。安装 wheel 后无需另装 O5 SDK。保留原始模型目录，兼容目录会链接其中的权重。每行按出现顺序提供本地文件，图片用 `<image>`，录音用 `<audio>`，纯画面用 `<video>`，音视频用 `<video_audio>`。两种视频标记分行使用。八条合成样本各占一步，每卡一条，关闭 packing，仅监督助手正文和结束符。默认更新语言模型全注意力 Q/V LoRA。

以下可选示例导出双工记录再训练。每个 `agent_item` 已包含准确的标签。工具返回仅用作上下文，不执行真实工具或播放语音。

```python
import os
import o55_toolkit as o55

data = o55.export_cases("duplex")
print(o55.validate_manifest(data["manifest"]))
o55.train("lf", model=os.environ["MODEL"], manifest=data["manifest"], output="duplex-out")
```
