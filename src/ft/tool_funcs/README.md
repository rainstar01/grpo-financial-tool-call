# Financial Tools Complex — 使用说明

`financial_tools_complex.py` 是一个金融计算 Mock 工具集，提供 8 个函数，供 Agent/GRPO 训练时通过统一入口调用。

- 所有工具函数**输入 Python 原生类型**（`float` / `int` / `bool` / `str` / `dict` / `list`），**没有默认值**，缺失任何一个参数都会报参数错误。
- 所有工具函数**返回纯字符串**，便于训练数据比对；参数校验失败时返回 `"Error: ..."` 而不是抛异常。
- 计算为简化模型，仅用于演示与训练，不可用于真实理财决策。

## 快速开始

在项目根目录 `ft/` 下运行：

```python
from tool_funcs.financial_tools_complex import run_tool, TOOLS, TOOL_FUNCTIONS

result = run_tool({
    "name": "calculate_retirement_readiness",
    "arguments": {
        "current_age": 45,
        "retirement_age": 67,
        "current_savings": 350000,
        "annual_contribution": 25000,
        "employer_match_percent": 0.5,
        "expected_return": 0.07,
        "inflation_rate": 0.03,
        "desired_retirement_income": 80000,
        "social_security_estimate": 28000,
        "pension_income": 15000,
        "healthcare_cost_annual": 12000,
        "life_expectancy": 90,
    },
})
print(result)
# Projected Savings: $3,388,356, Annual Gap: $133,282, Readiness: 111%, Status: On Track
```

`run_tool` 也接受 JSON 字符串：

```python
run_tool('{"name": "optimize_tax_strategy", "arguments": {...}}')
```

直接运行内置测试用例：

```bash
python -m tool_funcs.financial_tools_complex
# 或
python tool_funcs/financial_tools_complex.py
```

## 统一入口 `run_tool`

```python
run_tool(tool_call: Union[str, dict]) -> str
```

处理流程：

1. 若为 `str`，先 `json.loads` 解析；
2. 校验是 `dict` 且含 `name` 字段；
3. 在 `TOOLS` 字典中查找函数；
4. 以 `TOOLS[name](**arguments)` 调用，`arguments` 缺省为 `{}`。

各种错误输出：

| 情况 | 返回 |
|---|---|
| JSON 语法错误 | `Error: Invalid JSON - <解析器原始信息>` |
| 合法 JSON 但不是对象（如 `'[1,2]'`、`'123'`） | `Error: Tool call must be a dictionary` |
| 缺少 `name` 字段 | `Error: Tool call must have 'name' field` |
| 未注册的函数名 | `Error: Unknown tool '<name>'. Available: ...` |
| 参数名缺失/多余 | `Error: Invalid arguments - <TypeError 信息>` |
| 函数内部校验失败 | 函数返回的 `Error: ...` |

> 注意：`json.loads` 只捕获 `JSONDecodeError`；其他异常不会被包装，会直接抛给调用方。错误文本中的 `line/column/char` 措辞随 Python 版本可能不同。

## 导出对象

| 名称 | 类型 | 用途 |
|---|---|---|
| `TOOL_FUNCTIONS` | `list[Callable]` | 函数对象列表，供 GRPO trainer 动态加载 |
| `TOOLS` | `dict[str, Callable]` | 函数名 → 函数 的映射，`run_tool` 使用它分发 |
| `run_tool` | `Callable` | 统一的 JSON 工具调用入口 |

## 模块级数据表

| 常量 | 内容 | 使用方 |
|---|---|---|
| `ASSET_CLASSES` | 11 类资产的风险/收益/流动性 | 文档参考（不参与计算） |
| `TAX_BRACKETS` | single / married / head 三档累进税率 | `optimize_tax_strategy` |
| `EXCHANGE_RATES` | 10 种货币兑 USD 汇率 | `calculate_currency_exchange_arbitrage` |
| `CREDIT_TIERS` | 信用分区间 → 房贷利率 | `calculate_mortgage_affordability` |
| `LOAN_TYPES` | 4 类贷款的首付 / PMI / DTI 上限 | `calculate_mortgage_affordability` |
| `ACCOUNT_TYPES` | 6 类退休 / 税务账户限额 | `optimize_tax_strategy`（仅说明） |
| `INSURANCE_FACTORS` | 寿险 / 残障 / 长期护理费率系数 | `calculate_insurance_needs` |

---

## 1. `calculate_portfolio_allocation` — 资产配置

按风险档位给基准股/债/另类比例，再按年龄滑道与流动性需求调整，输出预期收益与风险。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `total_investment` | float | > 0 | 投资总额（USD） |
| `risk_tolerance` | str | `conservative` / `moderate_conservative` / `moderate` / `moderate_aggressive` / `aggressive` | 风险偏好 |
| `time_horizon_years` | int | 1–50 | 投资期限 |
| `current_age` | int | 18–100 | 当前年龄 |
| `retirement_age` | int | > `current_age` | 退休年龄 |
| `income_need_percentage` | float | 0.0–0.10 | 每年需从组合提取的比例 |
| `existing_allocations` | dict[str, float] | 键来自 `ASSET_CLASSES`，和 ≤ 1.0 | 当前持仓（**未参与计算**） |
| `esg_preference` | bool | — | 是否 ESG 过滤（收益 ×0.98） |
| `tax_loss_harvesting` | bool | — | 是否税损收割（**未参与计算**） |
| `rebalancing_frequency` | str | `monthly` / `quarterly` / `semi_annual` / `annual` / `threshold_based` | 再平衡频率（**仅校验**） |
| `inflation_protection` | bool | — | 是否加入通胀保护（收益 −0.5%，风险 −1%） |
| `liquidity_requirement` | str | `immediate` / `short_term` / `medium_term` / `long_term` | 流动性需求 |

返回格式：

```
Allocation: equity 78.0%, fixed_income 15.5%, alternatives 6.5%, Expected Return: 7.4%, Risk: 13.1%
```

## 2. `calculate_mortgage_affordability` — 房贷可负担性

由信用分确定利率 → 按 DTI 上限反推可贷额 → 计算最高房价与月供分项。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `annual_income` | float | > 0 | 税前年收入 |
| `monthly_debts` | float | ≥ 0 | 每月其他债务支出 |
| `down_payment` | float | ≥ 0 | 首付金额 |
| `credit_score` | int | 300–850 | FICO 分数 |
| `loan_type` | str | `conventional` / `fha` / `va` / `jumbo` | 贷款类型 |
| `property_state` | str | 两位州代码，如 `CA` | 房产所在州（**未参与计算**） |
| `property_tax_rate` | float | 0.003–0.025 | 年房产税率 |
| `hoa_fees` | float | ≥ 0 | 每月 HOA 费用 |
| `homeowners_insurance` | float | > 0 | 每月房屋保险 |
| `pmi_required` | bool | — | 是否需 PMI |
| `interest_rate_override` | float \| None | `None` 或 0.02–0.12 | 自定义利率，`None` 则按信用分 |
| `loan_term_years` | int | 15 / 20 / 30 | 贷款年限 |

返回格式：

```
Max Price: $485,000, Monthly Payment: $3,245 (P&I: $2,180, Tax: $485, Ins: $150, HOA: $250, PMI: $180), DTI: 38.0%
```

## 3. `optimize_tax_strategy` — 税务优化

计算 AGI → 扣除 → 累进税 + 长期资本利得/合格股息优惠税率 + 自雇税 − 子女抵免，并给建议。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `gross_income` | float | ≥ 0 | W-2 工资收入 |
| `filing_status` | str | `single` / `married` / `head` | 申报身份 |
| `state` | str | 两位州代码 | 州（**未参与计算**） |
| `retirement_contributions` | dict[str, float] | 键来自 `ACCOUNT_TYPES` | 各账户缴款 |
| `capital_gains_short` | float | ≥ 0 | 短期资本利得（按普通收入） |
| `capital_gains_long` | float | ≥ 0 | 长期资本利得（优惠税率） |
| `dividend_income_qualified` | float | ≥ 0 | 合格股息 |
| `dividend_income_ordinary` | float | ≥ 0 | 普通股息 |
| `itemized_deductions` | float | ≥ 0 | 分项扣除 |
| `dependents` | int | 0–10 | 受抚养人数 |
| `self_employment_income` | float | 可为负 | 自雇净收入 |
| `rental_income` | float | 可为负 | 租金净收入 |

返回格式：

```
Total Tax: $32,450, Effective Rate: 18.2%, Marginal Rate: 24%, Suggestions: Max 401k, Consider Roth conversion
```

## 4. `calculate_retirement_readiness` — 退休准备度

用未来值公式投影退休储蓄，与通胀调整后的总需求比较，给出准备度与状态。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `current_age` | int | 18–80 | 当前年龄 |
| `retirement_age` | int | > `current_age` 且 ≤ 75 | 退休年龄 |
| `current_savings` | float | ≥ 0 | 当前退休储蓄 |
| `annual_contribution` | float | ≥ 0 | 每年缴款 |
| `employer_match_percent` | float | 0.0–1.0 | 雇主匹配比例 |
| `expected_return` | float | 0.03–0.12 | 预期年化收益 |
| `inflation_rate` | float | 0.01–0.05 | 预期通胀 |
| `desired_retirement_income` | float | > 0 | 期望退休年收入（今日美元） |
| `social_security_estimate` | float | ≥ 0 | 预计社保年收入 |
| `pension_income` | float | ≥ 0 | 养老金年收入 |
| `healthcare_cost_annual` | float | > 0 | 退休年医疗支出 |
| `life_expectancy` | int | > `retirement_age` | 规划寿命 |

返回格式：

```
Projected Savings: $1,850,000, Annual Gap: $15,000, Readiness: 82%, Status: On Track
```

状态分档：`≥100%` On Track，`≥80%` Nearly There，`≥60%` Needs Improvement，否则 Behind。

## 5. `analyze_debt_payoff_strategy` — 债务清偿

按月模拟还款（最多 600 个月）直到清债，累计利息，并判断合并/余额转移是否划算。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `debts` | list[dict] | 每项含 `balance`(>0)、`rate`(0.01–0.30)、`minimum`(>0)、`type` | 债务列表 |
| `monthly_payment_budget` | float | > 0 且 ≥ 最低还款总额 | 每月还款预算 |
| `strategy` | str | `avalanche` / `snowball` / `hybrid` | 清偿策略 |
| `extra_payment_allocation` | str | `single_focus` / `proportional` / `high_interest_only` | 额外还款分配（**仅 `single_focus` 实际生效**） |
| `interest_rate_threshold` | float | 0.05–0.25 | 高息阈值 |
| `consolidation_available` | bool | — | 是否可债务合并 |
| `consolidation_rate` | float | 0.04–0.15 | 合并贷款利率 |
| `balance_transfer_fee` | float | 0.0–0.05 | 余额转移费率 |
| `credit_score_impact_weight` | float | 0.0–1.0 | 信用分影响权重（**未参与计算**） |

`debts` 示例：

```python
[{"balance": 5000, "rate": 0.18, "minimum": 150, "type": "credit_card"}]
```

返回格式：

```
Payoff Time: 38 months, Total Interest: $3,245, Strategy: Avalanche, Recommendation: Consolidate all debts, Transfer high-interest balances
```

## 6. `calculate_insurance_needs` — 保险需求

DIME 法计算寿险缺口，收入 65% 计算残障缺口，50 岁及以上增加长期护理。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `age` | int | 18–80 | 年龄 |
| `annual_income` | float | > 0 | 需替代的年收入 |
| `dependents` | int | 0–10 | 受抚养人数 |
| `mortgage_balance` | float | ≥ 0 | 未偿房贷 |
| `other_debts` | float | ≥ 0 | 其他债务 |
| `existing_coverage` | dict[str, float] | 键 `life` / `disability` / `ltc` | 已有保额 |
| `health_status` | str | `excellent` / `good` / `fair` / `poor` | 健康状况 |
| `occupation_risk` | str | `low` / `medium` / `high` | 职业风险 |
| `years_until_retirement` | int | 1–40 | 距退休年数 |
| `spouse_income` | float | ≥ 0 | 配偶年收入 |
| `college_funding_need` | float | ≥ 0 | 子女教育金需求 |
| `final_expenses` | float | > 0 | 丧葬等最终费用 |

返回格式：

```
Life: $850,000 ($95/mo), Disability: $6,250/mo ($180/mo), LTC: $4,500/mo ($220/mo), Total Premium: $495/mo
```

## 7. `calculate_education_funding` — 教育金规划

按学校类型调整成本，逐年通胀累加总费用，扣除奖助与学生自付，与 529 投影储蓄比较。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `child_current_age` | int | 0–17 | 孩子当前年龄 |
| `college_start_age` | int | > `child_current_age`，通常 18 | 入学年龄 |
| `years_of_college` | int | 2–6 | 学制年限 |
| `current_annual_cost` | float | > 0 | 当前年学费（基准） |
| `education_inflation_rate` | float | 0.03–0.08 | 教育通胀率 |
| `current_savings` | float | ≥ 0 | 当前教育储蓄 |
| `monthly_contribution` | float | ≥ 0 | 每月缴款 |
| `expected_return` | float | 0.04–0.10 | 预期年化收益 |
| `financial_aid_expected` | float | ≥ 0 | 每年奖助学金 |
| `student_contribution_percent` | float | 0.0–0.50 | 学生自付比例 |
| `state_residency` | str | 两位州代码 | 居住州（**未参与计算**） |
| `school_type` | str | `public_instate` / `public_outstate` / `private` / `community` | 学校类型（成本系数 1.0 / 1.8 / 2.2 / 0.4） |

返回格式（有缺口）：

```
Total Cost: $185,000, Projected Savings: $142,000, Gap: $43,000, Additional Monthly Needed: $285
```

或（有盈余）：

```
Total Cost: $185,000, Projected Savings: $228,000, Surplus: $43,000, On Track
```

## 8. `calculate_currency_exchange_arbitrage` — 换汇 / 三角套利

按渠道取点差，比较直兑与三角路径净额取优，再叠加远期点与对冲成本。

| 参数 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `base_currency` | str | `EXCHANGE_RATES` 中的代码 | 源货币 |
| `target_currency` | str | `EXCHANGE_RATES` 中的代码 | 目标货币 |
| `amount` | float | > 0 | 兑换金额（源货币） |
| `exchange_method` | str | `bank` / `forex_broker` / `crypto_bridge` / `wire` | 渠道（点差 2% / 0.5% / 1.5% / 1.8%） |
| `transfer_fee_percent` | float | 0.0–0.05 | 百分比手续费 |
| `transfer_fee_fixed` | float | ≥ 0 | 固定手续费（源货币） |
| `intermediate_currency` | str \| None | `EXCHANGE_RATES` 中的代码 | 中间货币，指定则比较三角路径 |
| `spot_rate_override` | float \| None | `None` 则用市场汇率 | 自定义即期汇率 |
| `forward_contract_months` | int | 0–24 | 远期合约月数，0 为即期 |
| `hedging_strategy` | str | `none` / `forward` / `option` / `collar` | 对冲策略（成本 0 / 0.2% / 1.5% / 0.8%） |
| `tax_reporting_required` | bool | — | 是否需税务申报（**未参与计算**） |

返回格式：

```
Received: €46,250, Effective Rate: 0.9250, Total Cost: $1,250 (Fee: $775, Spread: $475, Hedge: $0), Method: Direct
```

---

## 已知限制

- **部分参数仅做校验或说明，未参与计算**：`existing_allocations`、`tax_loss_harvesting`、`rebalancing_frequency`（只校验）、`property_state`、`state`、`state_residency`、`credit_score_impact_weight`、`tax_reporting_required`。
- `analyze_debt_payoff_strategy` 的 `proportional` 与 `high_interest_only` 两种额外还款分配方式未实现，模拟循环中只有 `single_focus` 生效。
- 均为简化模型：固定点差、固定长期护理 4500/月、写死的税率表与标准扣除额，未区分州税，不适用于真实决策。
- 所有函数不接受缺少的参数，也不接受未知参数；`run_tool` 的 `arguments` 缺省为 `{}`，会因此触发参数错误。
