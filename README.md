# ft — 金融工具调用 GRPO 微调

用 TRL + PEFT/LoRA 对 **Qwen3-1.7B** 做 GRPO 微调，训练模型在金融问题中正确发起工具调用（JSON 格式、参数、结果）。

- 工具集：`src/ft/tool_funcs/financial_tools_complex.py`（8 个金融计算工具），用法见 [tool_funcs/README.md](src/ft/tool_funcs/README.md)
- 奖励函数：`src/ft/rewards/financial_tools_reward_v2.py`（JSON 0.1 + 调用结构 0.1（含参数匹配率）+ 工具结果 0.8），旧版说明见 [rewards/README.md](src/ft/rewards/README.md)
- 训练脚本：`src/ft/grpo_train.py`

## 环境

```bash
uv sync
```

也可以使用 conda + `requirements.txt`（版本已锁定）：

```bash
conda create -n ft python=3.13 -y
conda activate ft
pip install -r requirements.txt
```

> 运行前务必确认 `which accelerate` / `which python` 指向 `ft` 环境。否则 `accelerate launch` 会用系统 Python（常见为 TRL 0.29.x），在 transformers 5.x 下 rollout 阶段会报
> `AttributeError: This tokenizer does not have a response_template`。脚本启动时会打印 `[env]` 并拦截过旧的 TRL。

默认从官方 PyPI 下载普通 Python 包；`pyproject.toml` 中 torch / torchvision / torchaudio 固定走 PyTorch 官方 **cu130** 索引。

如果机器驱动较旧，把 `[[tool.uv.index]]` 和 `[tool.uv.sources]` 里的 `cu130` 改成 `cu126`（兼容面更广）或对应版本后再 `uv sync`。

内核设置：

- **所有平台**：脚本固定 `use_kernels=False`，关闭 transformers Hub kernels（liger），避免 triton / GPU 兼容问题（Windows 下会直接报 `ModuleNotFoundError: No module named 'triton'`）。
- **Attention**：仅在 CUDA 可用、检测到 `flash_attn` 且为 Ampere 及以上 GPU 时使用 FlashAttention 2，否则回退 SDPA。安装 FlashAttention（可选）：
  ```bash
  uv pip install flash-attn --no-build-isolation
  ```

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
| `--batch_size` | 1 | 每个 micro-step 的 completion 数（不是 prompt 数） |
| `--grad_accum` | 8 | 梯度累积步数；同时等于 `steps_per_generation`，决定一次生成块大小 |
| `--num_generations` | 8 | 每个 prompt 采样条数（GRPO group size） |
| `--lr` | 1e-5 | 学习率 |
| `--max_completion_length` | 1024 | 单条完成的最大 token 数（含 tool call 与工具结果后的续写） |
| `--temperature` | 1.2 | 采样温度；组内奖励方差为 0 时调高 |
| `--top_p` | 1.0 | nucleus 采样 |
| `--top_k` | 0 | top-k 采样（0 表示关闭） |

单卡命令（使用脚本默认参数）：

```powershell
# Windows
uv run python -m ft.grpo_train
```

```bash
# Linux（accelerate 启动）
uv run accelerate launch --num_processes 1 src/ft/grpo_train.py
```

## 显存与 batch 语义（重要）

TRL 1.19 中 `steps_per_generation` 默认等于 `grad_accum`：

- 一次生成块的 completion 数 = `batch_size × grad_accum × 卡数`
- 其中不同 prompt 数 = 上面的值 ÷ `num_generations`
- GRPO 的组内比较发生在"同一 prompt 的 `num_generations` 条采样"之间

注意：8 个工具的 schema 会让每条 prompt 约 **5.8k token**（实测 5777~5931）。
Qwen3-1.7B 每 token 的 KV cache 约 112 KiB：

- 1 条序列（~5820 prompt + ~400 completion）≈ 0.65 GiB KV
- 8 条 ≈ 5.2 GiB；16 条 ≈ 10.4 GiB；32 条 ≈ 21 GiB（再加权重/激活基本必 OOM）

脚本默认 `batch_size=1, grad_accum=8, num_generations=8`：一次生成 8 条（1 个 prompt × 8），约 5.2 GiB KV，24GB 卡可跑。

调参优先级：

1. 24GB 卡把 `batch_size × grad_accum` 控制在 8~12 条
2. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（脚本已默认设置）
3. 仍 OOM 时降低 `--max_completion_length` 或 `--num_generations`，或精简工具 docstring 以缩短 prompt

## 训练没有梯度（奖励方差为 0）

如果日志长期出现：

- `rewards/reward_func/std = 0`
- `frac_reward_zero_std = 1`
- `loss = 0`、`grad_norm = 0`

说明同一 prompt 的 `num_generations` 条采样拿到了相同 reward，GRPO advantage 恒为 0，参数不会更新。常见原因是模型对 tool-call JSON 过于自信（entropy 很低），组内输出几乎相同。处理：

1. 提高 `--temperature`（如 1.3~1.5），保持 `--top_p 1.0 --top_k 0`
2. reward 已用 `ground_truth` 计算参数匹配率，提供连续的结构分（0~0.1），参数有细微差异时即可产生梯度
3. 仍无方差时增大 `--num_generations`，或检查该 prompt 是否过易/过难（整组 1.0 或整组 0.2）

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
