# 文档索引

项目文档集中在这里。安装与运行请从仓库根目录的 [README.zh-CN.md](../README.zh-CN.md)（中文）或 [README.md](../README.md)（英文）开始；局内助手的详细说明在 [live/README.md](../live/README.md)。

## 先看哪一本

| 你的目的 | 读这个 |
|---|---|
| 刚接手项目 / 换电脑 / 换 Agent | [HANDOFF.md](HANDOFF.md) |
| 想知道接下来按什么顺序做、多久、怎样算做完 | [ROADMAP.md](ROADMAP.md) |
| 看当前研究结论、实验表与限制（W8 草案） | [REPORT.md](REPORT.md) |
| 了解项目做了什么、到哪一步 | [PROJECT_SUMMARY_2.md](PROJECT_SUMMARY_2.md) |
| 看早期实验和结论数字 | [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) |
| 理解中期指令 Agent 的设计 | [MIDROUND_AGENT_DESIGN.md](MIDROUND_AGENT_DESIGN.md) |
| 看实现拆分、里程碑和当前进度 | [MIDROUND_AGENT_IMPLEMENTATION_PLAN.md](MIDROUND_AGENT_IMPLEMENTATION_PLAN.md) |

## 文档清单

| 文件 | 内容 | 状态 |
|---|---|---|
| [HANDOFF.md](HANDOFF.md) | 迁移/交接上下文：背景、关键决策、代码地图、数据契约、运行方式、实测结果、已知坑、迁移 checklist、作品集叙事 | 最新，2026-12-04 |
| [ROADMAP.md](ROADMAP.md) | 工期规划与执行状态：W0–W8 阶段拆解、依赖、验收口径、裁剪线、发布门槛、风险登记 | 最新，2026-12-04 |
| [REPORT.md](REPORT.md) | 研究报告草案：问题、系统、RQ1–RQ4 证据、W4/W6/W7 表、限制、复现 | W8 草案，2026-12-04 |
| [PROJECT_SUMMARY_2.md](PROJECT_SUMMARY_2.md) | 功能演进：买/保、雷达感知、转点、中期指令、LLM 接入、ticker | 历史（2026-11-05），当前状态见 HANDOFF/ROADMAP |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | 早期阶段与实验结论：经济推断、动作选择、解释层、事件驱动数据集 | 历史（2026-10-22） |
| [MIDROUND_AGENT_DESIGN.md](MIDROUND_AGENT_DESIGN.md) | 中期 Agent 设计：状态卡、地图拓扑、候选、缓存、日志 | 设计记录；LLM 选择已被解释层取代 |
| [MIDROUND_AGENT_IMPLEMENTATION_PLAN.md](MIDROUND_AGENT_IMPLEMENTATION_PLAN.md) | 模块拆分、接口、数据契约、测试顺序、M1–M4 完成状态 | 历史实现记录 |

## 其它位置的文档

| 位置 | 内容 |
|---|---|
| [../live/README.md](../live/README.md) | live 系统手册：端点、雷达契约、标定、LLM 接入、单屏使用、限制 |
| [../benchmarks/economy_inference/README.md](../benchmarks/economy_inference/README.md) | 敌方经济推断基准 |
| [../benchmarks/action_selection/README.md](../benchmarks/action_selection/README.md) | 动作选择与两阶段策略 |
| [../benchmarks/enemy_visibility/README.md](../benchmarks/enemy_visibility/README.md) | 事件驱动雷达数据集 |
| [../results/](../results/) | 实验指标与总结（`summary.md` / `*.json` / `*.parquet`） |
| [../data/radar_capture/README.md](../data/radar_capture/README.md) | 雷达标定截图说明 |

## 维护约定

- 新增实验结论写进 `REPORT.md`（研究叙事）和 `ROADMAP.md`（阶段状态）；`PROJECT_SUMMARY*.md` 只作为历史记录，不再追加。
- 设计变更先改当前代码与 `ROADMAP.md`；`MIDROUND_AGENT_DESIGN.md` 是实现记录，LLM 选择已被“只写解释”取代。
- 每次重大阶段收尾时更新 `HANDOFF.md` 的“最后更新/代码状态”、`ROADMAP.md` 的状态和 `REPORT.md` 的对应章节。
- 文档里的代码路径按仓库根目录写（如 `live/midround/agent.py`），文档之间的链接用相对路径。
