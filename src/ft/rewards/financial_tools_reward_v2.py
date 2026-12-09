"""
Financial Tools Reward Function v2 (multi-dimensional) for GRPO Training

每个 completion 的奖励由三部分组成（满分 1.0）：
    0.1  模型返回的 JSON 格式正确（工具调用参数可解析为 JSON 对象）
    0.1  工具调用结构得分：有 ground_truth 时为
         0.05 × 工具名正确 + 0.05 × 参数匹配率（让组内产生梯度）；
         没有 ground_truth 时退回二值校验（工具名、字段、类型、必填项）
    0.8  工具返回结果与标准答案完全一致（忽略大小写与首尾空白）
"""

import inspect
import json
from typing import Any, Dict, List, Optional, Union, get_args, get_origin

from ft.tool_funcs.financial_tools_complex import TOOLS

JSON_REWARD = 0.1
CALL_REWARD = 0.1
RESULT_REWARD = 0.8


def _as_json_object(raw: Any) -> Optional[dict]:
    """把参数解析成 dict；不是合法 JSON 对象时返回 None。"""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _extract_tool_call(completion: List[Dict]):
    """取与被执行的工具结果配对的那次调用，返回 (name, arguments)；没有则 (None, None)。

    TRL 在 max_tool_calling_iterations=1 时，工具结果之后仍会生成一段 assistant 回复，
    其中可能包含一次未执行的 tool_call。这里以最后一条 role="tool" 消息为界，
    只在其之前查找 assistant 调用，避免误取未执行的第二次调用。
    若没有 tool 消息（例如结果因超长被回滚），退回最后一条 assistant 调用。
    """
    last_tool_idx = None
    for i, message in enumerate(completion):
        if message.get("role") == "tool":
            last_tool_idx = i

    search_end = len(completion) if last_tool_idx is None else last_tool_idx
    for message in reversed(completion[:search_end]):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            fn = message["tool_calls"][-1].get("function", message["tool_calls"][-1])
            return fn.get("name"), fn.get("arguments", {})
    return None, None


def _type_ok(value: Any, annotation: Any) -> bool:
    """检查 JSON 值的 Python 类型是否匹配函数注解（支持 Optional/List/Dict）。"""
    if annotation in (inspect.Parameter.empty, None):
        return True
    origin = get_origin(annotation)
    if origin is Union:
        return any(_type_ok(value, arg) for arg in get_args(annotation))
    if origin is list:
        return isinstance(value, list)
    if origin is dict:
        return isinstance(value, dict)
    if annotation is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if annotation is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if annotation is str:
        return isinstance(value, str)
    if annotation is bool:
        return isinstance(value, bool)
    if annotation is type(None):
        return value is None
    return True  # 未识别的注解不拦截


def _parse_ground_truth(value: Any) -> Optional[dict]:
    """把数据集里的 ground_truth 解析成 dict；无法解析时返回 None。"""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _arg_match_ratio(arguments: Any, ground_truth: Optional[dict]) -> Optional[float]:
    """计算与 ground_truth 参数的精确匹配率（0~1）；无法比较时返回 None。"""
    if not isinstance(arguments, dict) or not isinstance(ground_truth, dict):
        return None
    gt_args = ground_truth.get("arguments")
    if not isinstance(gt_args, dict):
        return None
    if not gt_args:
        return 1.0 if not arguments else 0.0
    matched = sum(1 for key, value in gt_args.items()
                  if key in arguments and arguments[key] == value)
    return matched / len(gt_args)


def _call_ok(name: Any, arguments: dict) -> bool:
    """校验工具名、参数字段、参数类型和必填项。"""
    func = TOOLS.get(name)
    if func is None:
        return False
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False

    visible = {k: p for k, p in params.items()
               if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    if set(arguments) - set(visible):  # 多余字段
        return False

    for pname, param in visible.items():
        if pname in arguments:
            if not _type_ok(arguments[pname], param.annotation):
                return False
        elif param.default is param.empty:  # 缺少必填项
            return False
    return True


def reward_func(completions: List[List[Dict]], answer: List[str], **kwargs) -> List[float]:
    """
    三维度奖励函数。

    Args:
        completions: 每个元素是一条完整的对话消息列表（含 assistant / tool 消息）
        answer: 与 completions 一一对应的标准答案（工具返回的字符串）
        **kwargs:
            - ground_truth: 数据集列，用于计算结构分中的参数匹配率（可选）
            - trainer_state: TRL 传入，用于在日志里打印 global_step

    Returns:
        List[float]，每个值 ∈ [0.0, 1.0]
    """
    trainer_state = kwargs.get("trainer_state")
    step = getattr(trainer_state, "global_step", None)
    ground_truth_values = kwargs.get("ground_truth")
    rewards = []

    for idx, (completion, ans) in enumerate(zip(completions, answer)):
        ans_str = str(ans).lower().strip()

        name, raw_arguments = _extract_tool_call(completion)
        arguments = _as_json_object(raw_arguments)

        json_ok = arguments is not None
        call_ok = json_ok and _call_ok(name, arguments)

        # 有 ground_truth 时用参数匹配率作为结构分：
        # 组内 reward 长期完全相同（frac_reward_zero_std=1）时，二值分数会让 advantage 恒为 0。
        gt_value = (
            ground_truth_values[idx]
            if isinstance(ground_truth_values, (list, tuple)) and idx < len(ground_truth_values)
            else None
        )
        ground_truth = _parse_ground_truth(gt_value)
        gt_name = ground_truth.get("name") if ground_truth else None
        name_ok = bool(json_ok and gt_name is not None and name == gt_name)
        arg_ratio = _arg_match_ratio(arguments, ground_truth) if json_ok else None
        if ground_truth is not None:
            structure = CALL_REWARD * 0.5 * float(name_ok)
            if arg_ratio is not None:
                structure += CALL_REWARD * 0.5 * float(name_ok) * arg_ratio
        else:
            structure = CALL_REWARD if call_ok else 0.0

        # 工具返回结果（取最后一条 tool 消息）
        tool_response = None
        for message in completion:
            if message.get("role") == "tool":
                tool_response = message.get("content") or ""

        # 仅在模型确实给出了合法 JSON 调用时才计入，避免"没调用也拿结果分"
        result_ok = (
            json_ok
            and tool_response is not None
            and str(tool_response).lower().strip() == ans_str
        )

        reward = 0.0
        if json_ok:
            reward += JSON_REWARD
        reward += structure
        if result_ok:
            reward += RESULT_REWARD
        reward = round(reward, 2)
        rewards.append(reward)

        args_repr = "-" if arg_ratio is None else f"{arg_ratio:.2f}"
        name_repr = "-" if ground_truth is None else str(int(name_ok))
        prefix = f"[reward] step={step}" if step is not None else "[reward]"
        print(
            f"{prefix} gen={idx} total={reward:.2f} "
            f"(json={int(json_ok)}, name={name_repr}, args={args_repr}, result={int(result_ok)}) "
            f"tool={name} resp={str(tool_response)[:60]!r} expected={ans_str[:60]!r}",
            flush=True,
        )

    if len(rewards) > 1 and len(set(rewards)) == 1:
        print(
            f"[reward] WARNING: 本批 {len(rewards)} 条奖励全为 {rewards[0]:.2f}，"
            "组内方差为 0，GRPO 无梯度；可调高 --temperature（如 1.3~1.5）",
            flush=True,
        )

    return rewards


if __name__ == "__main__":
    args = {
        "current_age": 45, "retirement_age": 67, "current_savings": 350000,
        "annual_contribution": 25000, "employer_match_percent": 0.5,
        "expected_return": 0.07, "inflation_rate": 0.03,
        "desired_retirement_income": 80000, "social_security_estimate": 28000,
        "pension_income": 15000, "healthcare_cost_annual": 12000,
        "life_expectancy": 90,
    }
    expected = "Projected Savings: $3,388,356, Annual Gap: $133,282, Readiness: 111%, Status: On Track"
    good_call = [{"role": "assistant", "tool_calls": [
        {"function": {"name": "calculate_retirement_readiness", "arguments": json.dumps(args)}}]}]
    bad_json = [{"role": "assistant", "tool_calls": [
        {"function": {"name": "calculate_retirement_readiness", "arguments": '{"current_age": 45,'}}]}]
    bad_field = [{"role": "assistant", "tool_calls": [
        {"function": {"name": "calculate_retirement_readiness", "arguments": json.dumps(
            {"age": 45, **{k: v for k, v in args.items() if k != "current_age"}})}}]}]
    tool_msg = [{"role": "tool", "content": expected}]
    error_msg = [{"role": "tool", "content": "Error: Invalid arguments"}]
    # 工具结果之后模型又输出一次未执行的调用（TRL 不会执行它），不应影响评分
    post_tool_bad_json = good_call + tool_msg + [{"role": "assistant", "tool_calls": [
        {"function": {"name": "calculate_retirement_readiness", "arguments": "{bad"}}]}]
    post_tool_wrong_args = good_call + tool_msg + [{"role": "assistant", "tool_calls": [
        {"function": {"name": "calculate_retirement_readiness", "arguments": "{}"}}]}]

    cases = [
        good_call + tool_msg,                    # 0.1 + 0.1 + 0.8 = 1.0
        good_call + error_msg,                   # 0.1 + 0.1       = 0.2
        bad_json + error_msg,                    # JSON 解析失败    = 0.0
        bad_field + error_msg,                   # 仅 JSON 正确     = 0.1（无 ground_truth 时）
        [{"role": "assistant", "content": "no call"}] + tool_msg,  # 未调用 = 0.0
        post_tool_bad_json,                      # 后续未执行调用畸形 = 1.0
        post_tool_wrong_args,                    # 后续未执行调用错参 = 1.0
    ]
    ground_truth = json.dumps(
        {"name": "calculate_retirement_readiness", "arguments": args}
    )
    print("---- 无 ground_truth（二值结构分）----")
    print(reward_func(cases, [expected] * len(cases)))
    print("---- 有 ground_truth（参数匹配率结构分，bad_field 应接近 0.2）----")
    print(reward_func(
        cases, [expected] * len(cases),
        ground_truth=[ground_truth] * len(cases),
    ))
