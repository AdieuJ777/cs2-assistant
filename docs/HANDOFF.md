# 项目迁移与交接上下文（HANDOFF）

> 用途：把 `cs2-assistant` 迁移到另一台电脑、另一个 Codex/Agent 环境，或隔一段时间重新接手时，用它快速恢复背景、决策和代码状态。
>
> 本文是"交接文档"，不是用户手册。用户手册见 `../README.md`、`../README.zh-CN.md`、`../live/README.md`；阶段总结见 `PROJECT_SUMMARY.md`、`PROJECT_SUMMARY_2.md`；实现规划见 `MIDROUND_AGENT_IMPLEMENTATION_PLAN.md`。

最后更新：2026-12-04
代码状态：`main` 分支，tag = `v0.4.0-alpha`（W0 冻结），204 项测试通过；W0–W8 中可离线完成的部分与并行 A/B/C 已实现，W1.3/W5 需要真实对局。
排期与验收标准见 [ROADMAP.md](ROADMAP.md)。

---

## 0. 三分钟速览

**这是什么**：一个 CS2 个人对局决策助手（Dust2、CT 方、solo queue），从官方 GSI + 屏幕雷达中读取状态，输出「买/保」「转/守」「中期一句可执行指令」。

**做到哪了**：买/保、转点、中期指令三条链路全部打通，有单屏置顶小窗和全局热键；204 项测试通过；但真实对局数据只有约 5 分钟、4 个回合，LLM 在游戏负载下 13 次调用全部超时。结论是 **可用的 alpha 原型，不是稳定 release**。

**技术上最值得说的三件事**：

1. **分层而不是让 LLM 全权决策**：统计模型/规则负责推断与选择，LLM 只改写理由。
2. **快反射 + 慢思考**：热键路径只读本地缓存（p95 < 1ms），LLM 在后台线程慢慢跑，失败 100% 回退模板。
3. **不知道就不说**：没有雷达、定位失败、敌人不可见时，系统明确拒绝给转点建议，而不是猜。

**下一步最重要的事**：一键启动已可用（`python -m live.launcher`，读 `config.json`，自动拉起四个进程并做健康检查）。10 场 premier Dust2 已解析并构建独立数据集（4,260 条，另合并集 8,052 条）；W7 信念特征在 premier/combined 上显著（比赛级 p=0.018 / 0.004），在职业数据上仍不显著，部署 artifact 仍是 pro-trained v3。下一步应做跨来源泛化实验（pro→premier、premier→pro），等真实影子局（W5）再决定是否训练 premier 版本。

---

## 1. 目录与仓库边界

```
C:\Users\22896\Desktop\TAGNet-CS2-main\
├── cs2-assistant\          ← 本项目主体（独立 git 仓库，main 分支）
├── TAGNet-CS2-main\        ← 上游论文仓库（TAGNet 官方代码，只读参考）
├── STP-Agent-Framework-main\  ← LLM agent 框架（早期实验用，live 不依赖）
├── CounterStrike-1K-main\  ← 早期参考仓库
├── demos\                  ← 9 场 HLTV .dem + 10 场 premier Dust2 zip + 11 个非 Dust2 zip（约 6.5 GB，不要提交）
└── *.jpg                   ← 临时截图
```

**注意**：`cs2-assistant` 是独立 git 仓库；它的父目录 `TAGNet-CS2-main` **不是** git 仓库。

### cs2-assistant 内部结构

```
cs2-assistant/
├── benchmarks/             # 离线实验：经济推断 / 动作选择 / 敌人可见性
│   ├── economy_inference/
│   ├── action_selection/
│   └── enemy_visibility/   # 事件驱动雷达数据集 + 两阶段策略导出
├── data/                   # 已提交的小数据集（parquet + 雷达截图，约 18 MB）
├── results/                # 已提交的实验结果 JSON/CSV（约 424 KB）
├── docs/                   # 项目文档（本文件所在目录，索引见 docs/README.md）
├── live/                   # ★ 实时系统，当前工作重心
│   ├── launcher.py         # 一键启动：config.json + 四进程 + 健康检查
│   ├── gsi_server.py       # HTTP 服务端（GSI 接收 + 网页 + /plan + /agent/*）
│   ├── advisor.py          # 买/保规则引擎
│   ├── decision_gate.py    # spot-only / 弃权 / 滞回 / TTL
│   ├── hud_alive.py        # 顶部 HUD 存活计数
│   ├── rotation_policy.py  # 两阶段 RF 纯 Python 推理 + Platt 校准
│   ├── radar_parser.py     # 雷达截图 → 红点/队友/A/B 标签 → 世界坐标
│   ├── radar_payload.py    # /radar payload 契约
│   ├── radar_capture.py    # mss 截屏循环，POST /radar
│   ├── radar_calibrate.py  # 雷达 ROI 标定
│   ├── area_lookup.py      # 世界坐标 → A/B/Mid/CT
│   ├── build_area_grid.py  # 从 demo 重建区域网格
│   ├── diagnose_perception.py # 定位失败分桶
│   ├── demo_radar_feeder.py# 无游戏时回放 demo 喂数据
│   ├── analyze_shadow.py   # shadow 日志评估
│   ├── midround/           # ★ 中期指令 Agent（M1–M4）
│   ├── models/             # 模型、雷达/HUD 标定 JSON
│   └── tests/              # 204 项单测
└── requirements*.txt
```

### live/midround 模块（当前核心）

| 文件 | 职责 |
|---|---|
| `state_card.py` | GSI + 雷达 + 模型输出 → 状态卡；缺失值显式标注 |
| `route_graph.py` | Dust2 CT 拓扑；Dijkstra；safe/fast 两种路线；风险惩罚 |
| `candidate_builder.py` | 状态卡 → 2–4 条合法候选；排序；grounded facts；合法性校验 |
| `plan_cache.py` | 状态指纹、2s 新鲜期、4s 上限、线程安全 |
| `agent.py` | 快循环 + 后台 LLM 慢循环；LLM 只改写理由，选择/call 由内核固定；3s/5s 结果回填 |
| `validator.py` | LLM 输出硬校验（id、长度、事实子集、区域、禁用措辞） |
| `llm_planner.py` | prompt、Ollama / OpenAI 兼容后端、超时重试 |
| `logging.py` | `plan` / `plan_llm` / `plan_outcome` JSONL 日志 |
| `hotkey.py` | 全局鼠标侧键或键盘键 → `POST /agent/hotkey` |
| `ticker.py` | 单屏置顶小窗：买/保 + 中期指令 + 详情 + 模型设置窗 |

---

## 2. 问题背景与产品定位

### 2.1 从论文出发

上游 TAGNet 论文提供了 697 个 Dust2 CT 回合数据，用于预测下一区域。但直接使用论文模型有现实障碍：

- 论文模型输入包含 `allplayers`（观战数据），实战 GSI 拿不到队友位置和敌人位置；
- 论文的 GRU/上下文模块实际未参与训练（复现时发现）；
- 自然分布下 92% 是 HOLD，单模型在真实基率下几乎只会输出 HOLD。

因此项目没有直接"跑论文模型"，而是先做可证伪实验，再逐层构建能落地的东西。

### 2.2 最终产品形态

不是"LLM 全权指挥"，而是：

```
GSI + 屏幕雷达
   ├─ 买/保：规则引擎（GSI 足够）
   ├─ 转/守：两阶段随机森林（需要雷达）
   └─ 中期指令：状态卡 → 候选 → 内核选择/缓存 → LLM 只改写理由
```

用户交互：一个置顶小窗 + 一个全局热键。按热键，100ms 内出一句话。

---

## 3. 关键决策（以及为什么）

这些决策是项目最重要的"上下文"，迁移时不要轻易推翻。

### D1. LLM 不做数值推断，也不做选择，只写解释

实验证据：经济推断中 LLM zero-shot 35%，树模型 74.4%；动作选择中 LLM 37%，RF 82%，且 LLM HOLD 召回为 0、会编敌人意图。

因此内核先产生 2–4 条合法候选并选中一条；LLM 只改写 `reason_short`，不能覆盖 `selected_id / action / target_area / call`。它的选择与 call 仅记为 `llm_selected_id / llm_call` 供审计；解释必须通过校验器，否则回退模板理由。

### D2. 快反射 + 慢思考

热键路径永远不等待 LLM：

- 快循环：状态卡 → 候选 → 模板计划 → 写入缓存
- 慢循环：后台线程调 LLM → 校验 → 状态未变才替换缓存
- 热键：只读缓存，过期就用最新状态重建模板

实测热键路径 p95 < 1ms。

### D3. 没有雷达就拒绝给转点建议

`RotationAdvisor` 在没有可见敌人时返回 `NO_RADAR`；没有队友数据时返回 `NO_TEAMMATE_DATA`；无法定位时返回 `NO_POSITION`。原因是模型训练分布包含雷达特征，缺失时会 out-of-distribution。

这条原则同样适用于中期 Agent：无雷达时候选退化为 `WAIT` + `HOLD`。

### D4. 路线图手工维护，safe / fast 双路线

`live/models/dust2_ct_routes.json`：14 节点、18 条边，含 callout 和世界坐标。

- `safe`：高暴露边重罚（20s），优先警家/队友；
- `fast`：只看时间，接受高暴露；
- 敌人所在宏区域罚 15s，相邻区域罚 2s；经过队友区域减 1.5s；
- `eta + 2s > 剩余时间` 的路线直接丢弃。

### D5. 所有输出可追溯到候选和状态卡

计划、候选、状态卡一起写进 shadow 日志。LLM 的每个事实必须逐字来自候选的 `grounded_facts`。这样可以事后审计每一条指令。

### D6. 只读，不注入

全程只读官方 GSI 和屏幕像素；热键只监听按键；不写游戏内存、不注入输入。这既是合规考虑，也是降低反作弊风险。

### D7. 单屏方案：置顶小窗优先，网页退为调试

真实使用中发现 Steam 覆盖层会压暗画面，导致雷达识别失败。因此对局中不开覆盖层，改看置顶 ticker；网页只在回合间改配置或调试时打开。

---

## 4. 数据契约

### 4.1 状态卡（`state_card.py` 输出）

关键字段：

```json
{
  "schema_version": 1,
  "round": {"number": 5, "phase": "live", "time_left": 38.0,
            "seconds_since_freeze": 77.0, "score_ct": 5, "score_t": 3, "pistol": false},
  "self": {"area": "Mid", "x": -346.0, "y": 1345.0, "health": 100, "armor": 100,
           "equip_value": 4200, "weapon": "weapon_m4a1_silencer",
           "defuse_kit": true, "utility": {"smoke": 1, "flash": 1, "he": 0, "molotov": 0},
           "alive": true},
  "team": {"alive_count": 3, "members": [...], "health_source": "radar"},
  "enemies": {"alive_count": 5, "alive_count_source": "radar",
              "visible": [...], "visible_count": 1, "unknown_count": 4,
              "nearest_area": "A", "nearest_distance": 1921.3},
  "bomb": {"state": "carried", "site": null, "timer": null},
  "model": {"action": "ROTATE_B", "available": true, "stage1_proba": 0.64, ...},
  "recent_events": [...],
  "perception": {"radar_age_s": 0.1, "self_source": "gsi",
                 "teammates_source": "radar", "warnings": []}
}
```

缺失值必须显式标注：`default_5`、`default_100`、`no_radar`、`radar_stale`、`self_position_missing`、`self_area_unknown` 等。

### 4.2 候选

```json
{
  "id": "safe",
  "action": "ROTATE_B",
  "target_area": "B",
  "route": ["Mid", "Catwalk", "MidDoors", "CTSpawn", "B_Doors", "B_Site"],
  "route_style": "safe",
  "eta_s": 12.5,
  "exposure": "medium",
  "call_hint": "转 B，走警家",
  "grounded_facts": ["剩余 38 秒", "B 点有 1 名队友"],
  "expires_s": 3
}
```

允许的 action：`HOLD / ROTATE_A / ROTATE_B / ROTATE_MID / ROTATE_CT / FALL_BACK / REGROUP / WAIT`。
允收 target_area：`A / B / Mid / CT`。`call_hint` ≤ 20 汉字。

### 4.3 计划

```json
{
  "plan_id": "5:15:safe:llm",
  "created_at": 1760000000.0,
  "fingerprint": {...},
  "source": "llm",              // llm | template
  "selected_id": "safe",
  "action": "ROTATE_B",
  "target_area": "B",
  "call": "转 B，走安全路线",
  "reason_short": "B 点有队友",
  "confidence": "high",
  "grounded_facts": [...],
  "validation": "ok",
  "cache_age_s": 0.0,
  "llm_latency_s": 3.2
}
```

### 4.4 指纹

```json
{
  "round": 5, "phase": "live", "time_bucket": 15,
  "self_area": "Mid", "self_health": 100,
  "visible_enemies": ["A"], "teammates": ["A:45", "B:80"],
  "bomb": "carried", "model_action": "ROTATE_B"
}
```

`time_bucket = floor(seconds_since_freeze / 5)`。任一字段变化 → 缓存失效。
LLM 结果回填使用去掉 `time_bucket` 的 `state_key`，避免周期性失效把慢结果全丢掉。

### 4.5 日志（`live/shadow_log.jsonl`）

| record_type | 内容 |
|---|---|
| `advice` / `outcome` | v2 转点建议及其 5 秒结果（旧链路） |
| `plan` | 计划 + 完整状态卡 + 候选 + 是否热键触发 |
| `plan_llm` | 每次 LLM 尝试：成功/失败、错误、校验、延迟、重试次数 |
| `plan_outcome` | 热键后 3s / 5s：实际动作、区域、是否采纳、状态 |

`plan_outcome.status`：`ok / died / round_changed / not_live / no_position`。
**采纳率分母只算有目标区域且位置可测的 `ok` 样本**；`no_position` 不计入，否则 WAIT 计划会拉低指标。

---

## 5. 运行方式

### 5.1 环境（当前机器实测）

- Windows 11，Python 3.14.7
- 项目 venv：`cs2-assistant\.venv`
- Steam：`C:\steam`
- **GSI 配置实际路径**：`C:\steam\steamapps\common\Counter-Strike Global Offensive\game\csgo\cfg\`（注意是 `csgo` 不是 `cs2`；README 里写的 `game/cs2/cfg` 与实际安装不符）
- Ollama：`http://127.0.0.1:11434`；当前安装过 `qwen3:8b` 与 `qwen2.5:1.5b`

### 5.2 依赖分层

| 用途 | 依赖 |
|---|---|
| live 服务端 + 单测 | 仅标准库 |
| 雷达截屏/解析 | `mss pillow numpy scipy`（`requirements-radar.txt`） |
| 离线基准 | `numpy pandas pyarrow scikit-learn`（`requirements.txt`） |
| LLM 实验脚本 | `pydantic jsonschema openai`（`requirements-llm.txt`，live 不需要） |
| LLM 运行时 | 不需要 Python 包；用 `urllib` 直连 Ollama / OpenAI 兼容接口 |

### 5.3 启动方式

推荐一键启动（读 `config.json`，自动拉起四个进程并检查健康）：

```bash
cd cs2-assistant
python -m live.launcher
```

`config.json` 首次运行自动生成（模板 `config.example.json`），token 只填这一处；launcher 会写一份 token/端口一致的 local GSI cfg。雷达依赖缺失时自动走 `uv run --with ...`；`--dry-run`、`--check`、`--server-only` 可用。

手动四终端（fallback）：

```bash
# 0. 预热模型（避免首次冷启动 12–28 秒）
ollama run qwen2.5:1.5b "hi"

# 1. 服务端
python live/gsi_server.py --token change-me --llm-backend ollama \
  --llm-model qwen2.5:1.5b --llm-timeout 10

# 2. 雷达采集
uv run --with mss --with pillow --with numpy --with scipy \
  python live/radar_capture.py --token change-me

# 3. 全局热键（鼠标上侧键；Steam 覆盖层内用 --key f8）
python -m live.midround.hotkey --button x2 --token change-me

# 4. 置顶小窗
python -m live.midround.ticker --token change-me
```

手动模式下 token 必须与 GSI cfg 中的 `auth.token` 一致；使用 launcher 时由 `config.json` 统一生成。

### 5.4 HTTP 接口

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/` | 网页（买/保 + 指令 + 模型面板） |
| GET | `/state` | GSI 连接状态、买/保建议、转点结果、雷达年龄 |
| GET | `/plan` | 计划 + 年龄 + 来源 + 候选 + LLM 状态 + `hotkey_seq` |
| GET | `/agent/status` | 缓存、LLM 统计、pending outcomes、采纳率 |
| GET | `/agent/config` | 当前 LLM 配置、可用后端、Ollama 模型列表 |
| GET | `/debug_payload` | GSI 原始字段诊断 |
| GET | `/raw_state` | 雷达客户端用 |
| POST | `/` | CS2 GSI 推送 |
| POST | `/radar` | 雷达客户端推送 |
| POST | `/agent/hotkey` | 热键请求（立即返回缓存计划） |
| POST | `/agent/refresh` | 调试：强制重建模板计划 |
| POST | `/agent/config` | 运行时切换后端/模型/地址/超时 |

### 5.5 模型接入

- 默认：Ollama `/api/chat`，`stream:false`、`think:false`、`format:json`
- 备选：任意 OpenAI 兼容 `/v1/chat/completions`（LM Studio、vLLM、llama.cpp、DeepSeek 等）
- 运行时可在网页「模型接入」或小窗右键「设置模型…」切换
- API Key 只存内存；命令行可用 `CS2_LLM_API_KEY` 环境变量

---

## 6. 测试与验证

```bash
cd cs2-assistant
python -m unittest discover -s live/tests -t .
```

当前 **204 项通过**（约 4.5 秒）。

- 雷达解析与截图集成测试需要 `pillow numpy scipy`，缺失时自动 skip；
- LLM 测试使用 fake backend，不需要 Ollama；
- Tkinter 小窗只有格式函数单测 + 手工冒烟，没有自动化 UI 测试。

关键单测文件：

```
test_state_card / test_route_graph / test_candidate_builder
test_plan_cache / test_midround_agent / test_validator / test_llm_planner
test_llm_backends / test_midround_llm_agent / test_plan_outcomes
test_midround_server / test_analyze_shadow / test_ticker / test_hotkey
test_decision_gate / test_hud_alive / test_eval_metrics / test_launcher
```

---

## 7. 当前实测结果（重要：样本很小）

### 7.1 离线基准（pilot：9 场职业 + 10 场 premier）

| 任务 | 最佳方法 | 数字 |
|---|---|---|
| 敌方经济推断（664 回合） | 决策树 depth 6 | Acc 0.744 / Macro F1 0.740 |
| 同上 | LLM zero-shot | Acc 0.350 |
| 动作选择（100 条平衡样本） | 随机森林 | Top-1 0.820 / Top-2 0.930 |
| 同上 | LLM zero-shot | Top-1 0.370，HOLD 召回 0 |
| 自然分布（13,560 决策） | 单模型 | Acc 0.934，转点召回 0.150，漏转 0.850 |
| 两阶段 | Stage 2 目的地 | 92.1% Acc / Top-2 99.4% |
| 事件驱动数据集 | 敌人信息 | Stage-1 AP 0.478 → 0.547 |
| 缺失感知重训（W2） | 5 折 GroupKFold | Stage-1 AP 0.563 完整 / 0.561 线上缺失；Stage-2 Top-1 0.846 |
| 固定切分基线（W4，pro） | 两阶段 RF | AP 0.564 / AUC 0.848 / ECE 0.184；Stage-2 Top-1 0.840 |
| Platt 校准（W6） | 验证集拟合 / 测试集评估 | ECE 0.185 → 0.039；Brier 0.162 → 0.127；阈值 0.33（OOF 部署 0.29） |
| 信念状态（W7） | 5 折 GroupKFold | pro +0.9 AP（CI 跨 0）；premier +1.2 AP（p=0.018）；combined +1.2 AP（p=0.004） |

### 7.2 实时 shadow（424 条，约 5 分钟 / 4 回合，2026-10-23）

| 指标 | 值 | 判读 |
|---|---|---|
| 转点建议精确率（spot 事件） | 0.600 | 可用但偏保守 |
| 转点建议召回 | 0.395 | 漏转较多 |
| 漏转率 | 0.605 | 同上 |
| 中期计划 | 51 条，全部 `template` | LLM 未成功 |
| 其中 WAIT | 36 条 | 23 条无雷达/定位，13 条无可见敌人 |
| LLM 调用 | 0/13 成功，全部 5s 超时 | 历史结果；LLM 现已降为只写解释 |
| 可评估采纳样本 | 4 条（全 HOLD） | 无转点样本，不能评估 |

### 7.3 性能

- 热键路径 p95 < 1ms（本地测量）
- 8B 模型：冷启动 ~28s，预热后 ~3s
- 1.5B 模型：冷启动 ~12s，预热后 ~0.7–1.1s
- 1.5B 只用于解释理由，不再影响选择；`reason_short` 失败时回退模板

---

## 8. 已知问题与坑（真实对局踩过的）

| 问题 | 原因 | 处理 |
|---|---|---|
| 页面一直「等待 GSI」 | GSI cfg token ≠ 服务端 token | 两边统一；改 cfg 后需重启 CS2 |
| 「无法定位」 | Steam 覆盖层压暗画面，雷达识别失败 | 对局中关闭覆盖层 |
| 设置模型提示 `bad token` | 页面/小窗 token 与服务端不一致，或页面未刷新 | 刷新页面；小窗启动参数对齐 |
| LLM 一直超时 | 模型未预热 / 8B 太慢 / 超时 5s | 预热；换小模型；超时 10–15s |
| 鼠标侧键无反应或触发游戏动作 | 侧键被游戏/Steam 浏览器绑定 | `unbind mouse4`、`unbind mouse5`；或改用 `--key f8` |
| 热键无响应但服务端正常 | 游戏以管理员运行而监听进程没有 | 以管理员运行热键进程 |
| 计划大量 WAIT | 雷达不可用或无可检测敌人 | 检查覆盖层、标定、`cl_radar_rotate 0` |
| 采纳率异常低 | 旧统计口径把无目标 WAIT 计入分母 | 已在 2026-10-23 修正为只算可评估样本 |
| 手机连不上 | 校园网客户端隔离 + 防火墙公用网络 | 用 Steam 覆盖层或 ticker；或手机热点 |

### 发布前已知的工程债

- CI 已有 stdlib 与 radar 两个 job，全量 204 项测试会跑；ruff 与 `pyproject.toml` 尚未接入。
- 一键启动已可用（`python -m live.launcher`）；手动四终端仍保留为 fallback。
- Tkinter 小窗没有自动化 UI 测试。
- 雷达定位失败约 45%；埋点已实现（2026-12-03），失败分桶与算法修复待采集 1–2 局。
- 队友血量按缺失处理；`team_health_missing` 指示已实现（artifact v3），HUD 上的队友血条可见但尚未解析。
- HUD 存活计数只在 1280×960 / 2560×1440 + 默认 HUD 缩放下标定；换分辨率或缩放需重标 `hud_alive_*.json`。
- 已完成（2026-12-03 W0）：影子日志移出版本控制、新增 CHANGELOG/版本号、打 tag `v0.4.0-alpha`、默认模型改为 `qwen2.5:1.5b`、GSI 路径更正为 `game/csgo/cfg`。

---

## 9. 迁移到新机器的步骤

### 9.1 必带文件

```
cs2-assistant/            整个仓库（含 data/ 与 results/，约 20 MB）
live/models/              必须完整：rotation_policy.json、area_grid.json、
                          place_centroids.json、dust2_ct_routes.json、
                          radar_config_1280x960.json、radar_config_2560x1440.json、
                          hud_alive_1280x960.json、hud_alive_2560x1440.json
```

**不要带**：
- `demos/`（约 6.5 GB，可重新下载）
- `.venv/`
- `__pycache__/`
- 个人 `shadow_log*.jsonl`（除非要做延续分析）

### 9.2 新机器 checklist

- [ ] 安装 Python ≥ 3.11（当前环境 3.14.7）
- [ ] `python -m venv .venv` 并激活
- [ ] `pip install -r requirements-radar.txt`（雷达需要）
- [ ] 如要做离线基准：`pip install -r requirements.txt`
- [ ] 安装 Ollama 并 `ollama pull qwen2.5:1.5b`（或想要的模型）
- [ ] 运行测试：`python -m unittest discover -s live/tests -t .` → 应 204 项通过
- [ ] 运行 `python -m live.launcher`：首次生成 `config.json` 和 token/端口一致的 `live/gsi_config/gamestate_integration_cs2assistant.local.cfg`
- [ ] 把该 local cfg 复制到 CS2 的 `game/csgo/cfg/`，**重启 CS2**（token 默认 `change-me`）
- [ ] 浏览器打开 `http://127.0.0.1:3000`，确认页面正常；`python -m live.launcher --check` 可检查链路
- [ ] 启动雷达采集，确认打印的 config 与屏幕分辨率匹配
- [ ] 进一张 Dust2 CT 对局，确认 `/state` 返回 `connected: true`
- [ ] 确认转点卡片不是 `NO_POSITION` / `NO_RADAR`
- [ ] 按热键，确认小窗/页面出指令
- [ ] 确认 `/agent/status` 中 LLM 调用成功（`llm.successes > 0`）

### 9.3 如果分辨率或 HUD 变了

需要重新标定：

```bash
uv run --with pillow --with numpy --with scipy \
  python live/radar_calibrate.py \
  --screenshot <新截图.png> \
  --output live/models/radar_config_<宽>x<高>.json
```

现有标定只覆盖 1280×960 与 2560×1440，且要求：`cl_radar_rotate 0`、`cl_radar_always_centered 1`、默认左上角雷达、默认 HUD 缩放。

### 9.4 无游戏时验证整条链路

用 demo 回放代替真实对局：

```bash
# 终端 1
python live/gsi_server.py --token test --verbose

# 终端 2
uv run --with numpy --with pandas --with pyarrow \
  python live/demo_radar_feeder.py \
  --match vitality-vs-furia-m2-dust2 --round 14 \
  --player 76561197973140692 --speed 20 --interval 0.05 --token test
```

注意：`demo_radar_feeder.py` 需要 `demos/` 与 awpy 数据，迁移时若没带 demo 则不可用。

---

## 10. 作品集叙事（Portfolio narrative）

### 10.1 一句话

**"从一篇论文到可用的实时决策助手：我如何用可证伪实验把'LLM 指挥游戏'这个想法拆解成能落地的系统。"**

### 10.2 故事线（为什么这个项目值得讲）

1. **先证伪，再构建**
   没有直接相信"LLM 能做 CS2 指挥"，而是做了三组对照实验：
   - 经济推断：LLM 35% vs 决策树 74%
   - 动作选择：LLM 37% vs RF 82%，且 LLM 从不 HOLD
   - 解释层：LLM 100% 不篡改推荐，但 8% 编数字

   结论直接决定了架构：LLM 不负责推断或选择，只负责改写解释理由。

2. **发现并修正了论文复现中的问题**
   - 论文 GRU/上下文模块实际未参与训练
   - 自然分布下 92% HOLD，平衡样本 82% 是假象
   - `spotted` 字段无效，必须用 FOV + LOS + 烟雾遮挡自建可见性
   - 固定快照下雷达可见敌人只有 1–10%，因此改为事件驱动数据集

3. **工程上解决"实战拿不到观战数据"**
   - 用官方 GSI 拿自己能拿到的一切
   - 用屏幕雷达补队友/敌人位置
   - 用 A/B 包点标签反解玩家世界坐标（因为 GSI 实战不提供 position）
   - 用区域网格把坐标映射成 A/B/Mid/CT

4. **系统设计上的取舍**
   - 快反射 + 慢思考：热键 <1ms，LLM 后台跑
   - 受限选择 + 校验器：LLM 不能编造动作或事实
   - 不知道就不说：无雷达拒绝给转点建议
   - 可审计：每条计划都带状态卡、候选和 3s/5s 结果

5. **端到端真实可用**
   - 四个进程 + 置顶小窗 + 全局热键
   - 真实对局验证过买/保字段和页面
   - 204 项测试，纯标准库服务端

### 10.3 可以展示的数字

- 13,560 个动作决策、697 回合、9 场 demo、3,792 个事件驱动决策
- RF Top-1 82% / Top-2 93%；两阶段 Stage-2 92.1%
- 事件驱动敌人信息 Stage-1 AP 0.478 → 0.547
- 转点建议 spot 事件精确率 0.60
- 热键 p95 < 1ms；204 tests

### 10.4 诚实的局限（面试/答辩时主动说）

- 真实对局样本只有 4 回合，不能证明模型在长期对局中的稳定性
- LLM 在游戏负载下尚未成功跑通（8B 超时，1.5B 偏保守）
- 只支持 Dust2 CT
- 路线图手工维护，未用 demo 轨迹校准
- 雷达依赖屏幕标定，HUD 改动需重标

### 10.5 简历条目草稿

> **CS2 实时决策助手（个人项目）** — 从 TAGNet 论文出发，构建 Dust2 CT 的实时决策系统。通过三组对照实验证明 LLM 不适合数值推断（35% vs 树模型 74%），据此设计"内核推断/选择 + LLM 只写解释"的分层架构；实现 GSI + 屏幕雷达 + 顶部 HUD 感知、两阶段随机森林 + Platt 校准、纯 Python 推理、模板计划缓存与结果回填评估；204 项测试，全程只读不注入。

---

## 11. 下一步路线

### 当前阻塞点

1. **LLM 真实对局可用性**：需要验证小模型在游戏负载下的成功率
2. **雷达稳定性**：51 条计划中 23 条无定位，需要确认覆盖层/标定问题已解决
3. **样本量**：需要 5 局、20 条以上可评估指令

### M5 验收（发布前必须）

- [ ] 连续 5 局无崩溃
- [ ] 20 条以上可评估指令（含转点样本）
- [ ] LLM 真实对局成功率 > 80%
- [ ] 雷达定位在正常对局中稳定
- [ ] 人工可执行性评分 ≥ 4/5
- [ ] 转点精确率 / 漏转率有可解释的变化

### 发布分层

| 版本 | 门槛 | 定位 |
|---|---|---|
| `v0.4.0-alpha` | 现在即可 | 自用/测试者；实验性；LLM 可选 |
| `v0.5.0-beta` | M5 数据达标 | 更可信的对外测试版 |
| `v1.0` | 稳定 + 一键启动 | 面向普通用户 |

### 工程改进候选（按优先级）

1. ~~一个启动脚本 + 一份 `config.json`~~ 已实现：`python -m live.launcher`
2. 把热键合并进 ticker（四个进程 → 三个）
3. 启动器健康检查：端口、雷达心跳、Ollama 可达性
4. 高置信度转点时限制 LLM 只能在转点候选里选（防止 1.5B 过度保守）
5. 用 demo 轨迹校准路线 ETA
6. 迁移后把 `shadow_log*.jsonl` 移出版本控制

---

## 12. 给接手者的提醒

1. **先跑测试**，再跑系统。204 项测试是判断"代码有没有被环境破坏"的最快方式。
2. **先看 `live/README.md`**，它比根 README 更贴近当前实现。
3. **不要为了"更聪明"直接放开 LLM**。项目的核心价值在于"受限 + 可审计 + 可回退"，放开会丢掉全部实验结论。
4. **改统计口径前先看 `analyze_shadow.py` 的过滤条件**。采纳率的分母是"有目标且位置可测"的样本，这一点很容易改错。
5. **真实对局的坑大多在环境，不在代码**：token、覆盖层、侧键绑定、模型预热、雷达标定。
6. **数据比代码更稀缺**。当前最有价值的下一步不是写新功能，而是采集 5 局真实数据。
