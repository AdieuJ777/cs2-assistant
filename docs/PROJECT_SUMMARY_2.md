# CS2 决策助手：从 v1 到现阶段的功能总结

> **历史文档（2026-11-05 快照）。** 当前研究结论见 [REPORT.md](REPORT.md)，排期/状态见 [ROADMAP.md](ROADMAP.md)，交接见 [HANDOFF.md](HANDOFF.md)。文中的“LLM 在候选内选择”已被“LLM 只写解释”取代。
>
> 截至 2026-11-05。本文只概括“实现的功能和演进”，完整实验结论见 `PROJECT_SUMMARY.md`，安装说明见 `../README.zh-CN.md`。

## 一句话总结

项目从 **GSI-only 买/保教练 v1**，演进到 **雷达感知 + 转点建议 + shadow 结果评估** 的 live 原型；买/保已经可用，转点仍在真实对局校准中。

---

## 版本演进

| 阶段 | 定位 | 主要实现 |
|---|---|---|
| **v1** | 冻结期买/保教练 | GSI 监听、规则引擎、购物清单、敌人经济先验、本地网页 |
| **v2** | 中期转点 shadow | 事件驱动雷达数据集、5 秒两阶段模型、纯 Python 推理、`POST /radar`、shadow 日志 |
| **v2.1** | 屏幕雷达感知 | `mss` 截图、红点/队友点检测、1280/2560 标定、A/B 标签反解玩家位置 |
| **v2.2** | 可评估与可诊断 | +5 秒结果回填、特征分布对比、中文 UI、`seconds_since_freeze` 修复 |
| **v2.3** | 中期指令快链路（M2） | 状态卡、Dust2 CT 路线图、候选生成、计划缓存、`/plan`、网页大字与热键；该阶段为模板回退，LLM 选择在 v2.4 接入 |
| **v2.4** | LLM 选择与模型接入（M3） | Ollama + OpenAI 兼容后端、校验器、后台慢循环、失败回退模板、网页模型配置面板 |
| **v2.5** | 计划结果回填（M4） | 热键后 3/5 秒 `plan_outcome`、LLM 尝试日志、采纳率与失败率分析 |
| **当前** | 真实对局验证 | 买/保稳定；转点与中期指令可用，正在用 shadow 数据校准 |

---

## 当前功能清单

### 1. 买 / 保（可用）

- 读取官方 GSI：地图、回合、比分、阶段、自己的金钱/护甲/武器
- 输出：`全买` / `半买` / `存钱` / `手枪局购买` / `手枪局存钱` / `购买阶段结束`
- 给出购物清单、预计花费、购买后余额
- 敌方经济先验：`经济/强起`、`半买/全买`、`手枪局`、`未知`
- 中文网页，第二屏使用；也可用 always-on-top ticker，均不注入游戏
- 不读内存、不注入输入

### 2. 雷达感知（可用）

- 截取屏幕左上角雷达
- 检测敌人红点、队友彩色点
- 用 A/B 包点标签反解玩家位置和地图变换
- 支持 1280×960 和 2560×1440 标定，按屏幕分辨率自动选择
- 雷达数据超过 1.5 秒自动失效，不会拿旧数据给建议

### 3. 转 / 守（研究级）

- 5 秒两阶段模型：
  - Stage 1：`HOLD` vs `ROTATE`
  - Stage 2：转点目的地 `A / B / MID / CT`
- 输出 `保持站位` / `转 A/B/中路/回 CT`
- 附带转点概率、置信度、姿态、原因
- 没有雷达、雷达上没有可见敌人、缺少队友数据或无法定位时返回 `无雷达数据` / `缺少队友数据` / `无法定位`，不猜测

### 4. 架（仅有姿态）

- `HOLD` 时输出 `HOLD_ANGLE`（架点）姿态
- 还没有建模具体架枪角度/站位

### 5. Shadow 评估（可用）

每条建议/计划写入 `live/shadow_log.jsonl`：

- `advice`：动作、置信度、转点概率、完整特征
- `outcome`：5 秒后玩家实际动作、区域、是否匹配、状态
- `plan` / `plan_llm`：中期指令计划、来源、完整状态卡，以及每次 LLM 尝试
- `plan_outcome`：热键后 3/5 秒的实际动作、目标区域、是否采纳和状态

分析脚本：

```powershell
python live/analyze_shadow.py live/shadow_log.jsonl
```

输出：

- 建议覆盖率、动作/置信度分布
- 建议与实际动作一致率
- 转点 precision / recall / 误转率 / 漏转率
- spot-event 子集指标

### 6. 特征诊断（可用）

```powershell
uv run --with pandas --with pyarrow python live/compare_live_features.py live/shadow_log.jsonl
```

逐项对比 live 与训练集特征均值，例如：

- `ct_alive_count`
- `enemy_alive_count`
- `enemy_visible_ratio`
- `enemy_nearest_distance`
- `seconds_since_freeze`

用于定位分布漂移。

### 7. 中文网页（可用）

- 买/保卡、转点卡、字段、物品、置信度、姿态、警告均已汉化
- 后端日志和 shadow 数据保持英文，便于统计
- **模型接入** 面板可在运行时切换 Ollama / OpenAI 兼容后端、模型、URL 和 API key（key 只存内存）

### 8. 中期指令与 LLM 候选选择（可用/验证中）

- `live/midround/`：状态卡 → Dust2 CT 路线图 → 合法候选 → 计划缓存（2 秒新鲜 / 4 秒上限）；
- 模板计划始终可用；LLM（Ollama 或任意 OpenAI 兼容端点）只能在候选内选择并改写，超时/非法输出/状态变化时回退模板；
- `GET /plan`、`POST /agent/hotkey`、`POST /agent/refresh`、`GET /agent/status`、`GET/POST /agent/config`；
- `live/midround/ticker.py` 提供 always-on-top 单屏显示，`hotkey.py` 监听鼠标侧键或键盘热键，都不注入游戏输入；
- 计划与结果写入 shadow log：`plan`、`plan_llm`、`plan_outcome`（3/5 秒采纳率）。

---

## 关键设计

1. **只用官方 GSI + 屏幕读取**：不读内存、不注入、不控制游戏。
2. **统计模型/规则负责建议，LLM 只在候选内选择**：LLM 在经济推断和自由动作选择上均明显弱于树模型/随机森林；中期指令中它只能从预生成候选里选一个并改写，失败回退模板。
3. **事件驱动而非固定快照**：在“敌人首次出现在雷达”时触发决策，5 秒预测窗口。
4. **雷达 A/B 标签定位**：CS2 GSI 实战不提供玩家坐标，因此用雷达上的 A/B 包点标签每帧反解位置。
5. **先验证再上线**：shadow 记录每条建议和结果；页面/ticker 只展示缓存指令，不自动弹窗，是否正式作为游戏内提示由 shadow 数据决定。

---

## 关键数字

| 任务 | 结果 |
|---|---|
| 敌方经济推断（664 回合） | 决策树 depth 6：**74.4%** |
| 动作选择（平衡样本） | 随机森林：Top-1 **82%**，Top-2 **93%** |
| 两阶段目的地预测 | **92.1%**（离线自然分布数据） |
| 事件驱动 5 秒 Stage-1 AP | 0.478 → **0.547**（+敌人信息） |
| 事件驱动 5 秒 Stage-2 | 0.740 → **0.848** |
| 雷达验证 | 5 秒模型、1,099 事件、3,792 决策，9 场 demo |
| 测试 | **157 项 live 测试**，视觉/截图测试在缺少依赖或 fixture 时跳过 |

---

## 当前状态与限制

**已经能用的：**

- 买/保完整流程
- 真实对局中的雷达采集与转点建议
- 中期指令模板计划、计划缓存、`/plan` 与热键快路径
- 可选 LLM 候选选择与模型接入面板；失败回退模板
- always-on-top ticker 与鼠标/键盘热键（不注入输入）
- shadow 结果回填和分析（advice/plan/plan_outcome）
- 1280/2560 雷达标定
- 中文网页

**仍在验证的：**

- 转点模型偏保守：早期 shadow 数据中几乎全是 `HOLD`，漏掉真实转点
- 已修复 `seconds_since_freeze` 恒为 115 的输入 bug，需要重新采集数据确认改善
- 队友血量、敌人存活数仍是默认值（100 / 5），需要从 HUD 读取
- 阈值固定 0.6，尚未按误转/漏转成本校准
- 中期指令的 LLM 选择只在 shadow 中评估，尚未证明比模板更有用

**尚未实现：**

- 架枪角度级建议（`HOLD_ANGLE` 只是姿态字段）
- 实时 HUD 血量/存活数解析
- 旋转雷达与非默认 HUD scale 的完整实战验证
- LLM 自由决策或强 grounding 的解释层
- 胜率提升证明
- 单人排位泛化验证

---

## 下一步

1. 用修复后的版本重新打 3–5 局，收集新的 shadow 数据和特征分布
2. 补 HUD 敌人存活数/队友血量
3. 考虑只在 `newly_visible_count > 0` 时给转点建议
4. 用真实数据校准 Stage-1 阈值
5. 稳定后再决定是否开放游戏内窄提示

---

## 文件索引

- `../README.zh-CN.md` — 中文安装与使用
- `../README.md` — 英文详细说明
- `PROJECT_SUMMARY.md` — 早期阶段与实验结论
- `PROJECT_SUMMARY_2.md` — 本文
- `HANDOFF.md` — 迁移/交接上下文
- `../live/README.md` — live 架构、端点、雷达契约、限制
- `../benchmarks/economy_inference/README.md` — 敌方经济推断
- `../benchmarks/action_selection/README.md` — 动作选择与后续策略实验
- `../benchmarks/enemy_visibility/README.md` — 事件驱动雷达数据集
- `results/enemy_visibility/summary.md` — 实验指标汇总
- `MIDROUND_AGENT_DESIGN.md` / `MIDROUND_AGENT_IMPLEMENTATION_PLAN.md` — 中期指令设计与实现记录
