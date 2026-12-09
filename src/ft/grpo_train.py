#!/usr/bin/env python
"""
Qwen3-1.7B GRPO 微调（TRL + PEFT/LoRA）最小实现。

默认数据: dataset/train.jsonl
    - 来源 pranavvmurthy26/synthetic-financial-tool-calling-grpo-rlvr-1k
    - train 1011 条 / test 101 条（dataset/test.jsonl）
    - 列: prompt(messages) / answer(工具结果字符串) / ground_truth(期望调用 JSON)

本地数据格式（JSONL，每行一条）:
    {"prompt": [{"role": "user", "content": "..."}], "answer": "工具应返回的字符串"}

用法:
    uv run python -m ft.grpo_train
    uv run python -m ft.grpo_train --dataset train.jsonl

说明:
    - prompt 为 messages 列表（字符串也可，会自动包装成 user 消息）。
    - answer 列会作为关键字参数传给 reward_func，用于和工具返回结果比对。
    - 工具由 TRL 在 rollout 阶段执行（GRPOTrainer 的 tools 参数），
      结果以 role="tool" 消息写回对话。
    - 训练结束后保存 LoRA adapter 与 tokenizer，便于后续评估加载。
"""

import argparse
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

# 直接以脚本方式运行（accelerate launch src/ft/grpo_train.py）时，
# sys.path 只有 src/ft，需要把 src 加进去才能导入 ft 包。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 减少 CUDA 显存碎片（必须在 torch / CUDA 初始化前设置）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import transformers
import trl
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from ft.rewards.financial_tools_reward_v2 import reward_func
from ft.tool_funcs.financial_tools_complex import TOOLS

SYSTEM_PROMPT = (
    "You are a financial assistant. For every user request, call exactly one of the "
    "provided tools with all required arguments. Do not answer in plain text."
)

MIN_TRL_VERSION = "1.19.0"


def check_environment():
    """提前拦截旧的 TRL，避免在 rollout 阶段才因 response_template 崩溃。"""
    print(
        f"[env] python={sys.version.split()[0]} "
        f"trl={trl.__version__} transformers={transformers.__version__}"
    )
    try:
        from packaging.version import Version

        too_old = Version(trl.__version__) < Version(MIN_TRL_VERSION)
    except Exception:  # 版本号无法解析时不拦截
        too_old = False
    if too_old:
        raise SystemExit(
            f"当前 TRL {trl.__version__} 太旧（需要 >= {MIN_TRL_VERSION}）。"
            "TRL 0.29.x 在 transformers >= 5 下会因 tokenizer 缺少 response_template "
            "在第一次 rollout 时崩溃。\n"
            "请先激活项目环境再运行，例如：conda activate ft && "
            "accelerate launch --num_processes 1 src/ft/grpo_train.py；"
            "或安装锁定版本：pip install -r requirements.txt"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal GRPO training for Qwen3-1.7B")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--dataset",
        default="dataset/train.jsonl",
        help="JSONL/JSON 文件路径或 HF dataset 名称",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--output_dir", default="outputs/qwen3-1.7b-grpo")
    parser.add_argument("--epochs", type=float, default=4, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_completion_length", type=int, default=1024)
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.2,
        help="采样温度；组内奖励方差为 0 时可调高（如 1.3~1.5）以增加探索",
    )
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    return parser.parse_args()


def load_train_data(path: str, split: str = "train"):
    if os.path.exists(path):
        return load_dataset("json", data_files=path, split=split)
    return load_dataset(path, split=split)


def load_model_and_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    # 无论什么系统都关闭 transformers Hub kernels（liger），
    # 避免 triton / GPU 兼容问题（Windows 下会直接 ModuleNotFoundError: triton）
    use_kernels = False
    model_kwargs = {"dtype": dtype, "use_kernels": use_kernels}
    if (
        torch.cuda.is_available()
        and importlib.util.find_spec("flash_attn") is not None
        and torch.cuda.get_device_capability(0)[0] >= 8  # FlashAttention 2 需要 Ampere 及以上
    ):
        model_kwargs["attn_implementation"] = "sdpa"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    print(f"[model] use_kernels={use_kernels}, attn={model_kwargs.get('attn_implementation', 'sdpa')}")
    return model, tokenizer


def normalize_prompt(example):
    """prompt 统一成 messages，并在缺少 system 时补上任务说明。"""
    prompt = example["prompt"]
    if isinstance(prompt, str):
        try:  # prompt 可能是序列化后的 messages
            parsed = json.loads(prompt)
            prompt = parsed if isinstance(parsed, list) else prompt
        except json.JSONDecodeError:
            pass
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if not prompt or prompt[0].get("role") != "system":
        prompt = [{"role": "system", "content": SYSTEM_PROMPT}] + prompt
    return {"prompt": prompt}


def build_config(args) -> GRPOConfig:
    config_kwargs = dict(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.epochs,
        logging_steps=1,
        save_steps=200,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        activation_checkpointing=True,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        report_to="none",
        # Qwen3 关闭 thinking，输出更稳定，便于 exact match 评估
        chat_template_kwargs={"enable_thinking": False},
        # 只执行一轮（一次）工具调用
        max_tool_calling_iterations=1,
    )

    # 兼容不同 TRL 版本：忽略当前版本 GRPOConfig 不认识的参数
    supported = set(GRPOConfig.__dataclass_fields__)
    ignored = sorted(k for k in config_kwargs if k not in supported)
    for key in ignored:
        config_kwargs.pop(key)
    if ignored:
        print(f"[warn] 当前 TRL 版本不支持这些参数，已忽略: {ignored}")
        if {"chat_template_kwargs", "max_tool_calling_iterations"} & set(ignored):
            print("[warn] 建议升级 TRL: pip install -U trl")

    return GRPOConfig(**config_kwargs)


def main():
    args = parse_args()
    check_environment()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if args.num_generations < 2:
        raise SystemExit("--num_generations 必须 >= 2，否则组内奖励方差为 0，GRPO 无法学习")
    if (args.batch_size * args.grad_accum * world_size) % args.num_generations != 0:
        raise SystemExit(
            "batch_size * grad_accum * world_size 必须能被 num_generations 整除 "
            f"(当前 {args.batch_size} * {args.grad_accum} * {world_size} vs {args.num_generations})"
        )

    block = args.batch_size * args.grad_accum * world_size
    print(
        f"[batch] 一次生成块 = {block} 条 completion "
        f"({block // args.num_generations} 个 prompt × {args.num_generations} 条采样)；"
        f"temperature={args.temperature}, max_completion_length={args.max_completion_length}"
    )

    dataset = load_train_data(args.dataset, args.split).map(normalize_prompt)
    if "answer" not in dataset.column_names:
        raise SystemExit(f"数据集缺少 answer 列，当前列: {dataset.column_names}")

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    model, tokenizer = load_model_and_tokenizer(args.model)

    trainer_kwargs = dict(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_func],
        args=build_config(args),
        train_dataset=dataset,
        peft_config=peft_config,
    )

    # 工具交给 TRL，在 rollout 时自动执行并写回 role="tool" 消息
    if "tools" in inspect.signature(GRPOTrainer.__init__).parameters:
        trainer_kwargs["tools"] = list(TOOLS.values())
    else:
        raise SystemExit("当前 TRL 的 GRPOTrainer 不支持 tools 参数，请执行: pip install -U trl")

    trainer = GRPOTrainer(**trainer_kwargs)
    trainer.train()

    if trainer.is_world_process_zero():  # 多卡时只让主进程写盘
        trainer.save_model(args.output_dir)
        print(f"LoRA adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
