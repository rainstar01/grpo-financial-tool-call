# ft — 金融工具调用 GRPO 微调

用 TRL + PEFT/LoRA 对 **Qwen3-1.7B** 做 GRPO 微调，训练模型在金融问题中正确发起工具调用（JSON 格式、参数、结果）。

- 工具集：`src/ft/tool_funcs/financial_tools_complex.py`（8 个金融计算工具），用法见 [tool_funcs/README.md](src/ft/tool_funcs/README.md)
- 奖励函数：`src/ft/rewards/financial_tools_reward_v2.py`（JSON 0.1 + 调用结构 0.1 + 结果 0.8），旧版说明见 [rewards/README.md](src/ft/rewards/README.md)
- 训练脚本：`src/ft/grpo_train.py`

## 环境

```bash
uv sync
```

默认从国内镜像下载依赖：

- 普通 Python 包：清华 PyPI 镜像 `https://pypi.tuna.tsinghua.edu.cn/simple`
- torch / torchvision / torchaudio：南京大学 PyTorch 镜像 `https://mirrors.nju.edu.cn/pytorch/whl/cu130`

镜像配置在 `pyproject.toml` 的 `[[tool.uv.index]]` 中，修改后执行 `uv lock` 更新 `uv.lock` 再 `uv sync`。若镜像不可用，可换成注释里的备用地址（阿里云 PyPI、上海交大 PyTorch 镜像）。

torch 固定走 **cu130** 索引。如果机器驱动较旧，把 `[[tool.uv.index]]` 和 `[tool.uv.sources]` 里的 `cu130` 改成 `cu126`（兼容面更广）或对应版本后再 `uv sync`。

内核加速按平台自动选择：

- **Linux**：自动启用 transformers Hub kernels（liger）并在检测到 `flash_attn` 时使用 FlashAttention 2（需要 Ampere 及以上 GPU）。安装 FlashAttention（可选，未安装时回退 SDPA）：
  ```bash
  uv pip install flash-attn --no-build-isolation
  ```
  如果 liger 内核与当前 GPU/triton 不兼容，设置 `USE_HUB_KERNELS=NO` 关闭。
- **Windows**：没有 triton，脚本自动设置 `use_kernels=False`，避免 `ModuleNotFoundError: No module named 'triton'`。

## 数据集

默认使用本地文件 `dataset/train.jsonl`（来源：[pranavvmurthy26/synthetic-financial-tool-calling-grpo-rlvr-1k](https://huggingface.co/datasets/pranavvmurthy26/synthetic-financial-tool-calling-grpo-rlvr-1k)）。

| 文件 | 条数 | 列 |
|---|---|---|
| `dataset/train.jsonl` | 1011 | `prompt`（messages）、`answer`（工具结果字符串）、`ground_truth`（期望调用 JSON） |
| `dataset/test.jsonl` | 101 | 同上 |

如果文件不存在，重新下载：

```bash
uv run python -c "
import os
from datasets import load_dataset
os.makedirs('dataset', exist_ok=True)
ds = load_dataset('pranavvmurthy26/synthetic-financial-tool-calling-grpo-rlvr-1k')
ds['train'].to_json('dataset/train.jsonl', force_ascii=False)
ds['test'].to_json('dataset/test.jsonl', force_ascii=False)
"
```

本地 JSONL 加载时 split 名称固定为 `train`，所以测试集也使用默认 `--split train`。

## 单卡训练

```bash
uv run python -m ft.grpo_train
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `Qwen/Qwen3-1.7B` | 基座模型 |
| `--dataset` | `dataset/train.jsonl` | JSONL 路径或 HF dataset 名 |
| `--output_dir` | `outputs/qwen3-1.7b-grpo` | LoRA adapter 输出目录 |
| `--epochs` | 4 | 训练轮数 |
| `--batch_size` | 32 | **每张卡**每步的 prompt 数 |
| `--grad_accum` | 8 | 梯度累积步数，同时决定生成批次大小 |
| `--num_generations` | 8 | 每个 prompt 采样条数（GRPO group size） |
| `--lr` | 1e-5 | 学习率 |
| `--max_completion_length` | 512 | 单条完成的最大 token 数 |

单卡命令（使用脚本默认参数）：

```powershell
# Windows
uv run python -m ft.grpo_train
```

```bash
# Linux（accelerate 启动）
uv run accelerate launch --num_processes 1 src/ft/grpo_train.py
```

## 显存说明（重要）

TRL 1.19 的 GRPO 中：

- 单步训练序列数 = `batch_size × num_generations`
- 一次生成块的序列数 = `batch_size × steps_per_generation × num_generations`，而 `steps_per_generation` 默认等于 `grad_accum`
- 也就是说 **`grad_accum` 不只是梯度累积，还会放大生成批次**

Qwen3 词表 151,936，bf16 下 16 条 512-token 序列的 logits 约 2.3 GiB，8GB 显卡很容易 OOM。调参优先级：

1. 降 `--num_generations`、`--grad_accum`（直接减少并发生成的序列数）
2. 降 `--max_completion_length`
3. 设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 减少碎片
4. 仍不够时考虑 4-bit QLoRA 或换更大显存的机器

> 脚本默认值较大（batch=32、grad_accum=8、num_generations=8，单步 256 条序列），8GB 单卡会 OOM；显存不足时请显式调小，例如 `--batch_size 1 --grad_accum 2 --num_generations 2 --max_completion_length 384`。

## 多卡训练

本机为 Windows + 单卡且无 NCCL，以下命令面向多卡机器：Windows 下 accelerate 自动回退 gloo，Linux 下使用 NCCL 加速。

```powershell
# Windows（使用本机全部 GPU，无 NCCL 时自动回退 gloo）
uv run accelerate launch src/ft/grpo_train.py
```

```bash
# Linux（使用本机全部 GPU，NCCL 加速）
uv run accelerate launch src/ft/grpo_train.py
```

不指定 `--num_processes` 时，accelerate 会自动使用本机全部 GPU；单卡机器则只启动 1 个进程。

多卡注意事项：

- 全局 batch = `batch_size × grad_accum × 卡数`，必须能被 `num_generations` 整除；脚本会读取 `WORLD_SIZE` 检查。
- **DDP 不会合并显存**：每张卡仍加载完整模型和 KV cache，多卡提升吞吐但不降低单卡显存需求。
- 只有主进程会保存 LoRA adapter（`trainer.is_world_process_zero()`）。
- 若单卡装不下模型本身，才需要使用 FSDP / DeepSpeed（`accelerate config` 配置）；Qwen3-1.7B 不需要。

## 输出与后续评估

训练结束保存 LoRA adapter 到 `outputs/qwen3-1.7b-grpo/`，加载方式：

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B")
model = PeftModel.from_pretrained(base, "outputs/qwen3-1.7b-grpo")
```

评估代码（微调前后对比 exact match、response validity、schema match）尚未实现，计划使用 `dataset/test.jsonl`。
