# CS2 决策助手（Dust2 / CT）

一个面向 **CS2 单人排位、Dust2、CT 方**的个人局内决策助手原型。

目标不是做“全自动 AI”，而是把可验证的统计模型、官方 GSI 和本地雷达感知组合起来，在冻结期给出**买/保**建议，在回合中期给出**转/守**建议，并通过 shadow 日志评估建议质量。

> 当前状态：可运行的研究原型。买/保已经可用；转点建议能跑通真实对局，但仍是研究级，不应被视为确定正确的指令。

---

## 现在能做什么

| 功能 | 状态 | 说明 |
|---|---|---|
| 买 / 保 | ✅ 可用 | 冻结期购买建议、购物清单、余额、敌方经济先验 |
| 雷达感知 | ✅ 可用 | 屏幕采集雷达，识别敌人红点、队友点，并用 A/B 标签反解玩家位置 |
| 转 / 守 | 🟡 研究级 | 5 秒两阶段模型，输出 `HOLD` / `ROTATE_A/B/MID/CT` |
| 架 | 🟡 仅有姿态 | 输出 `posture: HOLD_ANGLE`，尚未建模具体架枪角度 |
| 中期指令 | 🟡 可用/验证中 | `live/midround/` 状态卡 → 合法候选 → 模板计划；可选 LLM 只改写解释，不改变选择 |
| Shadow 评估 | ✅ 可用 | 建议/计划 3–5 秒后回填实际动作，可算一致率、误转/漏转、采纳率 |
| LLM | 🟡 只写解释（可关闭） | 不做数值推断、选择或 call；经济/动作实验均明显弱于树模型 |

---

## 快速开始

### 前置条件

- Windows + CS2
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Dust2、CT 方
- 雷达保持默认左上角；`cl_radar_always_centered 1`、`cl_radar_rotate 0`

### 1. 安装 GSI 配置（一次性）

把仓库里的配置复制到 CS2 的 `game/csgo/cfg/`：

```powershell
copy "C:\Users\22896\Desktop\TAGNet-CS2-main\cs2-assistant\live\gsi_config\gamestate_integration_cs2assistant.cfg" "C:\Program Files (x86)\Steam\steamapps\common\Counter-Strike Global Offensive\game\csgo\cfg\"
```

配置里的 token 默认是 `change-me`。改完配置后**完全重启 CS2**。

> 默认 token 是 `change-me`。如果用 launcher，改 `config.json` 后复制它生成的 `gamestate_integration_cs2assistant.local.cfg`，不要用模板；手动模式则必须让安装后的 GSI cfg、服务端 `--token`、采集端 `--token` 三处一致，否则会返回 403 或页面空白。

### 2. 一键启动

```powershell
cd C:\Users\22896\Desktop\TAGNet-CS2-main\cs2-assistant
python -m live.launcher
```

第一次运行会生成 `config.json`（模板见 `config.example.json`），自动拉起服务端、雷达采集、热键和置顶小窗，并检查端口、服务健康、Ollama 和雷达心跳；Ctrl+C 会一起停止。它还会生成 token/端口一致的 `live/gsi_config/gamestate_integration_cs2assistant.local.cfg`，只需复制到 CS2 的 cfg 目录。

常用参数：`--dry-run` 只打印命令；`--check` 检查已在运行的链路；`--server-only` 只启动服务端。

### 3. 手动启动服务端（可选）

```powershell
cd C:\Users\22896\Desktop\TAGNet-CS2-main\cs2-assistant
python live/gsi_server.py --verbose
```

默认使用 Ollama 后端；如果只想跑确定性模板，加 `--llm-backend none`。启动后会显示：

```text
Rotation model loaded: ...\live\models\rotation_policy.json
GSI listener: http://127.0.0.1:3000
```

### 4. 手动启动雷达采集（可选，第二个终端）

```powershell
cd C:\Users\22896\Desktop\TAGNet-CS2-main\cs2-assistant
uv run --with mss --with pillow --with numpy --with scipy python live/radar_capture.py
```

第一次会自动下载 `mss`、`pillow`、`numpy`、`scipy`。

正常输出：

```text
self=(80,1372) source=radar_labels enemies=1 teammates=2
```

### 5. 打开页面

```text
http://127.0.0.1:3000
```

冻结期显示买/保建议；live 回合雷达上有敌人时显示 `保持站位` / `转 A/B/中路/回 CT`，以及模板/LLM 中期指令和新鲜度。

### 分辨率与标定

已提供两套雷达标定：

- 1280×960
- 2560×1440

采集端会根据屏幕分辨率自动选择。**全屏窗口模式使用桌面分辨率**，不是游戏内设置的分辨率。改分辨率或 HUD scale 后需要重新标定：

```powershell
uv run --with pillow --with numpy --with scipy python live/radar_calibrate.py --screenshot <截图> --output live/models/radar_config_<宽>x<高>.json
```

> CS2 官方 GSI 在正常游玩时**不提供玩家位置**（只有观战模式提供）。本项目用雷达图上的 A/B 包点标签每帧反解玩家位置，因此不需要 `player_position`。

---

## 目录结构

```text
cs2-assistant/
├── benchmarks/
│   ├── economy_inference/       # 敌方经济推断基准
│   ├── action_selection/        # 动作选择 + 消融/自然分布/两阶段/时序/解释
│   └── enemy_visibility/        # 固定快照 + 事件驱动雷达数据集
├── live/                        # 局内助手
│   ├── gsi_server.py            # GSI 监听 + /radar + 中文网页 + shadow 日志
│   ├── advisor.py               # 买/保规则
│   ├── rotation_policy.py       # 5 秒两阶段模型的纯 Python 推理
│   ├── radar_calibrate.py       # 雷达截图标定
│   ├── radar_parser.py          # 红点/队友点检测 + A/B 标签定位
│   ├── radar_capture.py         # mss 屏幕采集 -> /radar
│   ├── build_area_grid.py       # 世界坐标 -> 区域
│   ├── analyze_shadow.py        # advice/plan/outcome 指标
│   ├── compare_live_features.py # live vs 训练特征分布对比
│   ├── midround/                # 状态卡、路线图、候选、缓存、LLM 选择、ticker/hotkey
│   └── models/                  # 模型、标定、区域网格
├── data/                        # 生成的基准数据
├── results/                     # 实验指标和总结
├── docs/                        # 项目文档（见 docs/README.md）
│   ├── HANDOFF.md               # 迁移/交接上下文
│   ├── PROJECT_SUMMARY.md       # 阶段与实验结论
│   ├── PROJECT_SUMMARY_2.md     # 当前功能与状态
│   ├── MIDROUND_AGENT_DESIGN.md # 中期指令设计记录
│   └── MIDROUND_AGENT_IMPLEMENTATION_PLAN.md
├── README.md                    # 英文详细说明
└── README.zh-CN.md              # 本文件
```

---

## 关键设计

### 1. 只用官方 GSI + 屏幕读取

- 不读游戏内存
- 不注入输入
- 不修改游戏
- 雷达采集只截取屏幕左上角的雷达区域

### 2. 统计模型/规则负责推断，LLM 只写解释

多次实验表明：

- LLM 做敌方经济推断：35%–67%，不如决策树（74.4%）
- LLM 做动作选择：37%，随机森林 82%，且 LLM 从不选择 HOLD
- “模型提议、LLM 解释”可行，但解释层还需要更强的 grounding

因此当前架构是：

```text
GSI + 雷达 -> 状态卡 -> 合法候选 -> 内核选中一条 -> LLM 只改写理由 -> 建议
```

LLM 不能改变 `selected_id`、`action`、`target_area` 或 `call`；它只改写 `reason_short`，自己的选择与 call 仅记录在 `llm_selected_id` / `llm_call` 供审计。超时、输出非法或状态已变化时回退模板理由。买/保完全不使用 LLM。

### 3. 事件驱动，而不是固定时间快照

固定快照下雷达敌人信息几乎全为 0。项目改为在“敌人首次出现在雷达”时触发决策：

- 5 秒预测窗口
- 1,099 个事件 / 3,792 条决策（9 场 demo）
- 用置换对照验证提升确实来自敌人信息

### 4. Shadow 评估

服务端把每条建议/计划和之后的实际动作都写进 `live/shadow_log.jsonl`：

- `advice` / `outcome`：v2 转点建议、置信度、转点概率、完整特征，以及 5 秒后的实际动作和状态；
- `plan` / `plan_outcome`：中期指令计划、来源（`template` / `llm`）、完整状态卡，以及热键后 3/5 秒的实际动作、是否采纳和状态；
- `plan_llm`：每次 LLM 尝试，包括超时、JSON 非法和校验失败。

分析：

```powershell
python live/analyze_shadow.py live/shadow_log.jsonl
```

---

## 关键结果（简要）

### 敌方经济推断（664 回合）

| 方法 | Accuracy |
|---|---:|
| 多数类 | 47.4% |
| 手写规则 | 55.1% |
| 决策树 depth 6 | **74.4%** |
| LLM zero-shot | 35.0% |

### 动作选择（13,560 个决策）

- 平衡样本随机森林：Top-1 **82%**，Top-2 **93%**
- 自然分布下会退化成只会 HOLD
- 两阶段策略：目的地预测 **92.1%**，瓶颈是“该不该转”

### 事件驱动转点（5 秒窗口）

| 指标 | base | + 敌人信息 |
|---|---:|---:|
| Stage-1 AP | 0.478 | **0.547** |
| Stage-2 准确率 | 0.740 | **0.848** |
| @0.6 精确率 / 召回 | 0.487 / 0.626 | **0.544 / 0.664** |

置换对照：真实敌人信息 AP 0.547，打乱后 0.464/0.473，随机噪声 0.479。

---

## 当前限制

- 只支持 Dust2、CT 方
- 转点模型是研究级：artifact v3 用 Platt 校准，部署阈值 0.29（OOF 代价模型）；固定切分在误转:漏转=1:2 时约 21% 误转、27% 漏转，尚未在真实对局验证
- 队友血量尚未从 HUD 读取，使用默认值并告警；敌人存活数已从顶部 HUD 读取（需匹配 `hud_alive_<宽>x<高>.json` 标定）
- 雷达标定依赖固定 HUD 布局；改分辨率/HUD scale 需重新标定；旋转雷达可借 A/B 标签推导，但尚未完整实战验证
- CS2 实战 GSI 不提供玩家坐标，定位依赖雷达 A/B 标签；标签被遮挡时会显示“无法定位”
- `HOLD_ANGLE` 只是姿态字段，没有建模具体架枪角度
- 买/保只用确定性规则；LLM 仅用于中期候选选择，可关闭
- 尚未证明胜率提升
- 不注入游戏；可用第二屏网页，或使用不注入输入的 always-on-top ticker

---

## 测试

```powershell
python -m unittest discover -s live/tests -t .
```

- 204 项 live 测试
- 其中视觉/截图相关测试需要 `pillow / numpy / scipy` 和截图 fixture；缺少时自动跳过，其余测试只用标准库

单独运行雷达测试：

```powershell
uv run --with pillow --with numpy --with scipy python -m unittest live.tests.test_radar_parser -v
```

---

## 更多文档

- [README.md](README.md)：英文详细说明
- [docs/README.md](docs/README.md)：文档索引
- [live/README.md](live/README.md)：局内助手的安装、端点、雷达契约和限制
- [docs/HANDOFF.md](docs/HANDOFF.md)：迁移/交接上下文（换电脑或换 Agent 时先看这个）
- [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md)：阶段与实验结论
- [docs/PROJECT_SUMMARY_2.md](docs/PROJECT_SUMMARY_2.md)：当前功能、版本演进和状态
- [docs/MIDROUND_AGENT_DESIGN.md](docs/MIDROUND_AGENT_DESIGN.md) / [docs/MIDROUND_AGENT_IMPLEMENTATION_PLAN.md](docs/MIDROUND_AGENT_IMPLEMENTATION_PLAN.md)：中期指令设计与实现记录
- [benchmarks/enemy_visibility/README.md](benchmarks/enemy_visibility/README.md)：事件驱动雷达实验
- [results/enemy_visibility/summary.md](results/enemy_visibility/summary.md)：实验结果汇总

---

## 免责声明

这是一个个人研究项目，不保证建议正确，也不保证提升胜率。请只在允许的范围内使用官方 GSI 和屏幕读取；不要使用任何注入、内存读取或自动操作功能。
