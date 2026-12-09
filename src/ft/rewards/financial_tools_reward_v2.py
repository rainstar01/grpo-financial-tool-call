"""
Financial Tools Reward Function v2 (multi-dimensional) for GRPO Training

每个 completion 的奖励由三部分组成（满分 1.0）：
    0.1  模型返回的 JSON 格式正确（工具调用参数可解析为 JSON 对象）
    0.1  工具调用结构正确（工具名存在，参数字段、类型、必填项符合函数签名）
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
    """只取最后一个工具调用，返回 (name, arguments)；没有则 (None, None)。"""
    for message in reversed(completion):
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

    Returns:
        List[float]，每个值 ∈ [0.0, 1.0]
    """
    rewards = []

    for completion, ans in zip(completions, answer):
        ans_str = str(ans).lower().strip()
        reward = 0.0

        name, raw_arguments = _extract_tool_call(completion)
        arguments = _as_json_object(raw_arguments)

        # 维度 1：JSON 格式正确
        if arguments is not None:
            reward += JSON_REWARD
            # 维度 2：工具名 / 字段 / 类型 / 必填项正确
            if _call_ok(name, arguments):
                reward += CALL_REWARD

        # 维度 3：工具返回结果正确（取最后一条 tool 消息）
        # 仅在模型确实给出了合法 JSON 调用时才计入，避免"没调用也拿结果分"
        tool_response = None
        for message in completion:
            if message.get("role") == "tool":
                tool_response = message.get("content") or ""
        if (arguments is not None and tool_response is not None
                and str(tool_response).lower().strip() == ans_str):
            reward += RESULT_REWARD

        rewards.append(round(reward, 2))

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

    cases = [
        good_call + tool_msg,                    # 0.1 + 0.1 + 0.8 = 1.0
        good_call + error_msg,                   # 0.1 + 0.1       = 0.2
        bad_json + error_msg,                    # JSON 解析失败    = 0.0
        bad_field + error_msg,                   # 仅 JSON 正确     = 0.1
        [{"role": "assistant", "content": "no call"}] + tool_msg,  # 未调用 = 0.0
    ]
    print(reward_func(cases, [expected] * len(cases)))
