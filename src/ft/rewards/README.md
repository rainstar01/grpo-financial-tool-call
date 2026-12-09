# Financial Tools Reward — 奖励策略说明

`financial_tools_reward.py` 为 GRPO 训练提供工具调用准确性的奖励函数，根据模型是否调用工具、工具返回内容是否与标准答案一致，给出 `0.0 / 0.1 / 1.0` 三档奖励。

## 函数签名

```python
def reward_func(
    completions: List[List[Dict]],
    answer: List[str],
    **kwargs,
) -> List[float]:
```

| 参数 | 类型 | 说明 |
|---|---|---|
| `completions` | `List[List[Dict]]` | 每个元素是一条完整对话的消息列表，消息含 `role` / `content` |
| `answer` | `List[str]` | 与 `completions` 一一对应的标准答案 |
| `**kwargs` | — | 预留，函数内未使用 |

返回与输入等长的 `List[float]`，每个值 ∈ `{0.0, 0.1, 1.0}`。

## 奖励档位

| 条件 | 奖励 | 含义 |
|---|---|---|
| 对话中没有 `role == "tool"` 的消息 | **0.0** | 模型没有发起工具调用 |
| 有工具消息，但内容与答案**不完全一致** | **0.1** | 调用了工具，但参数或输出错误 |
| 有工具消息，且内容与答案**完全一致** | **1.0** | 工具调用及结果正确 |

即：**调用行为本身值 0.1**（鼓励模型迈出调用工具的第一步），**正确结果额外 +0.9**。没有负奖励，也没有中间档，错误调用不会被重罚。

## 判定流程

对每个 `(completion, ans)` 对（`zip` 配对）：

1. **规范化标准答案**：`ans_str = str(ans).lower().strip()`
2. **遍历整条对话**，取**最后一条** `role == "tool"` 消息的 `content` 作为 `tool_response`（循环中不断覆盖，后面的覆盖前面的）
3. 按下表打分：

```python
if tool_response is None:
    reward = 0.0
elif ans_str == tool_response.lower().strip():
    reward = 1.0
else:
    reward = 0.1
```

## 判定细节与注意点

- **只认 `role == "tool"`**：assistant 文本、`tool_calls` 字段里的参数都不参与比较；模型只在文本里写答案而没有工具消息，得 0.0。
- **最后一条工具消息生效**：若一次生成里有多次工具调用，只有最后一条返回会被比较，中间调用的对错都被丢弃。
- **大小写与首尾空白不敏感**：比较前双方都做 `.lower().strip()`。
- **其余严格字符串相等**：不做数值容差、不忽略标点/货币符号/千分位/小数位。例如标准答案 `$642,215` 与模型返回 `$642215`、`642215`、`$642,215.00` 均判为不匹配，只得 0.1。这正是本模块的"简单字符串答案"设计取向。
- **`zip` 截断**：`completions` 与 `answer` 长度不一致时，多出的部分被静默忽略，返回列表可能比输入短。
- **`content` 为 `None` 时按空串处理**（`or ""`）；若 `content` 不是字符串（如多模态列表），`.lower()` 会抛 `AttributeError`。
- **无 batch 归一化**：直接返回原始分，训练侧若需均值/标准化需自行处理。

## 示例

假设标准答案为 `"Projected Savings: $3,388,356, ... Status: On Track"`：

| completion 内容 | 奖励 |
|---|---|
| 无 tool 消息 | 0.0 |
| tool 消息内容为 `"Error: Invalid arguments - ..."` | 0.1 |
| tool 消息内容与答案完全相同（可大小写/首尾空白不同） | 1.0 |

## 调试

文件末尾保留了一段注释掉的批量统计打印（batch 大小、均值、逐条奖励），排查训练曲线时取消注释即可启用：

```python
# print(f"BATCH: {len(rewards)} completions, Mean: {sum(rewards)/len(rewards):.3f}, Rewards: {rewards}")
```

## 与工具层的关系

奖励依据的是 [`tool_funcs/financial_tools_complex.py`](../tool_funcs/README.md) 中 `run_tool` 返回的字符串。由于工具在参数校验失败时也返回 `"Error: ..."` 字符串（而非抛异常），这类"调用了但失败"的情况会自然落入 0.1 档；只有完全匹配期望输出才得满分。因此奖励函数的区分度高度依赖工具输出的**格式稳定性**。
