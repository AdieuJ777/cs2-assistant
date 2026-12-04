# CS2 Decision Assistant (working title)

> 中文简介见 [README.zh-CN.md](README.zh-CN.md)。

A player-view decision-support agent for Counter-Strike 2. The target is
**Dust2, CT side, solo queue**. The live prototype combines the official
**Game State Integration (GSI)** feed with **local radar screen capture**; it is
advisory only, never reads game memory, and never controls the game.

**Status:** working research prototype. Buy/save advice is usable; mid-round
rotation advice runs in real matches but remains research-grade. The project
started as a de-risking exercise and now has a live shadow pipeline with
outcome logging.

## Quick start

```powershell
# 1. one-time: copy the GSI config into CS2's game/csgo/cfg/ and restart CS2
#    (token defaults to "change-me")

# 2. one command: server + radar + hotkey + ticker, with health checks
cd cs2-assistant
python -m live.launcher

# 3. open http://127.0.0.1:3000
```

`live.launcher` reads `config.json` (created from the defaults on first run;
`config.example.json` is the template), starts all four processes, verifies the
server port/health, optionally checks Ollama and the radar heartbeat, and stops
them together on Ctrl+C. It also writes a token/port-matched
`live/gsi_config/gamestate_integration_cs2assistant.local.cfg` for the one-time
copy. Use `--dry-run` to print the commands, `--check` to inspect an already
running stack, or `--server-only` to skip radar/hotkey/ticker.

The manual four-terminal commands remain in
[live/README.md](live/README.md). `gsi_server.py` uses Ollama by default; set
`server.llm_backend` to `none` in the config for the deterministic template
only. The page shows buy/save advice during freeze time and, when the radar feed
shows an enemy, the cached mid-round call. The Chinese quick start is in
[README.zh-CN.md](README.zh-CN.md); radar dependencies are in
`requirements-radar.txt`.

## What the project set out to test

The core hypothesis is not "an LLM can talk about CS2". It is:

> Given only information a live player can see, can the agent make decisions
> that are measurably better than a simple rule baseline?

The project started from that question rather than from perception or overlay
work. The first benchmark was deliberately narrow: **infer the enemy (T) buy
type before a round**.

## What we learned from the data audit

The released TAGNet dataset (`TAGNet-CS2-main/data/processed/dust2_ct_5snap`)
is **CT-only**:

- 697 rounds from 33 matches; 5 CT player nodes per snapshot.
- It has CT positions, health, armor, equipment value, place labels, score,
  round metadata, team equipment totals and economy type.
- It does **not** have T-player positions, per-player money, weapon inventory,
  per-player utility inventory, kill feed, or purchase events.

Consequences:

| Planned capability | Feasible with this data? |
|---|---|
| Enemy economy / buy-type inference | **Yes**, at team level |
| Individual buy/save recommendation | **No** (no per-player money/weapons) |
| Enemy position inference | **No** (no T-player nodes) |
| Teammate utility-aware advice | **No** (no utility inventory) |
| CT setup / rotation analysis | **Yes**, at team level |

The repo now has three benchmark tracks. `economy_inference` uses the released
TAGNet CT data; `action_selection` uses the same data plus follow-up policy
fixes; `enemy_visibility` parses 9 Awpy demos to test radar-derived enemy
information. Individual buy/save is handled live by the GSI rule engine; a
benchmark on the user's own GSI logs is still missing.

## Layout

```
cs2-assistant/
├── benchmarks/
│   ├── economy_inference/
│   │   ├── run.py              # round table + baselines (GroupKFold)
│   │   ├── run_llm.py          # LLM arm through STP (zero-shot / rules / hybrid)
│   │   ├── ollama_backend.py   # native Ollama backend for STP
│   │   └── README.md
│   ├── action_selection/
│   │   ├── run.py              # 13,560 CT next-move decisions + baselines
│   │   ├── run_llm.py          # LLM next-action arm
│   │   ├── run_ablation.py     # feature-set ablation
│   │   ├── run_natural_eval.py # natural 92%-HOLD evaluation
│   │   ├── run_two_stage.py    # ROTATE/HOLD + destination policy
│   │   ├── run_temporal.py     # previous-window features
│   │   ├── run_explain.py      # model proposes, LLM explains
│   │   └── README.md
│   └── enemy_visibility/
│       ├── visibility.py       # FOV + LOS + smoke proxy
│       ├── build_dataset.py    # fixed-snapshot v1
│       ├── build_event_dataset.py  # event-driven v2 (3 s / 5 s; --belief)
│       ├── parse_premier_demos.py  # premier zip -> parsed tables
│       ├── run_enemy_features.py   # fixed-snapshot baseline
│       ├── run_event_policy.py # base vs +radar on spot events
│       ├── run_controls.py     # permutation / noise controls
│       ├── audit_labels.py     # rotation vs reposition audit
│       ├── make_splits.py      # fixed match split + hashes (W4)
│       ├── run_baselines.py    # single/two-stage/missing baseline table
│       ├── run_calibration.py  # Platt/isotonic + cost threshold (W6)
│       ├── run_belief_ablation.py  # belief-state ablation (W7)
│       ├── export_event_policy.py  # export live artifact
│       └── README.md
├── live/                    # GSI server + radar + mid-round agent
│   ├── launcher.py          # one-command stack from config.json
│   ├── advisor.py           # deterministic freeze-time rules
│   ├── gsi_server.py        # GSI + /radar + page + shadow log
│   ├── decision_gate.py     # spot-only / abstain / hysteresis (W3)
│   ├── hud_alive.py         # top-HUD team alive counts (W1.2)
│   ├── area_lookup.py       # stdlib world -> macro area
│   ├── rotation_policy.py   # stdlib inference + Platt calibration
│   ├── radar_calibrate.py   # screenshot -> world transform
│   ├── radar_parser.py      # radar dots + A/B label localization
│   ├── radar_payload.py     # radar payload contract
│   ├── radar_capture.py     # mss screen capture -> /radar
│   ├── diagnose_perception.py  # localization failure buckets
│   ├── build_area_grid.py   # world position -> macro area grid
│   ├── analyze_shadow.py    # advice/plan/outcome metrics
│   ├── compare_live_features.py  # live vs training feature drift
│   ├── demo_radar_feeder.py # end-to-end demo replay
│   ├── midround/            # state card, routes, candidates, cache, LLM
│   ├── models/              # policy, radar/HUD configs, area grid
│   ├── gsi_config/          # CS2 GSI config file
│   ├── tests/               # 204 unit tests
│   └── README.md            # setup, endpoints and limitations
├── data/                    # generated benchmark data
├── results/                 # generated metrics, predictions and summaries
├── config.example.json      # launcher template; config.json is local only
├── docs/                    # project documentation (see docs/README.md)
│   ├── HANDOFF.md           # migration / handoff context (current)
│   ├── ROADMAP.md           # W0-W8 schedule and status (current)
│   ├── REPORT.md            # W8 research report draft
│   ├── PROJECT_SUMMARY.md   # historical phase notes
│   ├── PROJECT_SUMMARY_2.md # historical feature summary
│   ├── MIDROUND_AGENT_DESIGN.md
│   └── MIDROUND_AGENT_IMPLEMENTATION_PLAN.md
├── README.zh-CN.md          # Chinese quick start
└── requirements*.txt
```

## Run the benchmarks

```bash
cd cs2-assistant
pip install -r requirements.txt

# economy inference (writes rounds.parquet + baselines.json)
python benchmarks/economy_inference/run.py

# action selection (writes decisions.parquet + the balanced sample_100)
python benchmarks/action_selection/run.py

# enemy-visibility event dataset and policy (needs the external parsed demos)
python benchmarks/enemy_visibility/build_event_dataset.py --horizon-seconds 5
python benchmarks/enemy_visibility/run_event_policy.py \
  --data data/enemy_visibility/event_decisions_5s.parquet \
  --output results/enemy_visibility/event_policy_5s.json

# W4 fixed-split baselines, W6 calibration, W7 belief ablation
python benchmarks/enemy_visibility/make_splits.py
python benchmarks/enemy_visibility/run_baselines.py
python benchmarks/enemy_visibility/run_calibration.py
python benchmarks/enemy_visibility/run_belief_ablation.py

# premier Dust2 expansion: extract the _de_dust2 zips into ../demos/premier_dem first
uv run --with awpy==2.0.2 --with pandas --with pyarrow \
  python benchmarks/enemy_visibility/parse_premier_demos.py \
  --demo-dir ../demos/premier_dem \
  --output-root ../TAGNet-CS2-main/data/parsed_premier
python benchmarks/enemy_visibility/build_event_dataset.py \
  --parsed-root ../TAGNet-CS2-main/data/parsed_premier \
  --source premier --horizon-seconds 5 --belief --suffix _5s_premier
```

The scripts read the processed TAGNet data from
`../TAGNet-CS2-main/data/processed/dust2_ct_5snap`; the enemy-visibility
scripts read `../TAGNet-CS2-main/data/parsed/` and the demo-derived files.
The LLM arms additionally need the STP framework (`kkk`) and a local Ollama
server; see `requirements-llm.txt` and the benchmark READMEs. Each benchmark
README lists its full command set and outputs.

## Economy benchmark (pilot)

664 rounds with usable lag features; 5-fold GroupKFold by match:

| Model | Accuracy | Macro F1 | Brier |
|---|---:|---:|---:|
| Majority class | 0.474 | 0.161 | 1.051 |
| Hand-written economy rule | 0.551 | 0.562 | — |
| Decision tree (depth 3) | 0.693 | 0.575 | 0.423 |
| Decision tree (depth 6) | **0.744** | **0.740** | 0.385 |
| Random forest | 0.735 | 0.702 | **0.333** |

`t_total_equip` regression MAE is ~3001, against a mean of ~20985 (~14%).

Interpretation: enemy economy is **learnable at a coarse level** from pre-round
observable information, but not precise. The assistant should output a
distribution and uncertainty, not a single number. A hand-written rule is
clearly weaker than a learned model, which supports building an inference layer.

### LLM arm (80-row balanced subset)

| Method | Accuracy | Macro F1 | Brier |
|---|---:|---:|---:|
| Hand rule | 0.600 | 0.581 | — |
| Tree depth 6 | 0.725 | 0.727 | 0.380 |
| Random forest | 0.725 | 0.701 | 0.350 |
| LLM zero-shot (qwen3:8b) | 0.350 | 0.298 | 0.888 |
| LLM rules + few-shot | 0.588 | 0.591 | 0.506 |
| LLM hybrid (tree prior) | 0.662 | 0.674 | 0.414 |
| LLM hybrid + pistol hard rule | 0.725 | 0.726 | 0.414 |

**Key finding: the LLM is not a competitive economy inferencer at this size.**
Its best result merely reproduces the tree prior; it does not improve accuracy
or calibration. The pistol fix that helped most is a deterministic rule, not
reasoning. Its role should be explanation, qualitative synthesis, action
tradeoffs, and asking for missing information — not numeric inference.

## Action-selection benchmark (C)

13,560 CT player decisions from 697 rounds; 100 balanced decisions (20 per
action), one per round. Target: the player's actual next macro area, with enemy
information explicitly unknown.

| Method | Accuracy | Balanced Acc | Macro F1 | Top-2 |
|---|---:|---:|---:|---:|
| Majority HOLD | 0.200 | 0.200 | 0.067 | — |
| Team-need rule | 0.240 | 0.240 | 0.166 | — |
| Decision tree depth 6 | 0.690 | 0.690 | 0.693 | 0.760 |
| Random forest | **0.820** | **0.820** | **0.806** | **0.930** |
| LLM zero-shot (qwen3:8b) | 0.370 | — | 0.256 | 0.620 |

The LLM **never predicted HOLD** (0/20), recommended only ROTATE_A/B/MID, and
never abstained. 19% of its recommended rationales asserted enemy intent
("the enemy is likely defending B") despite enemy information being explicitly
unknown. On the natural 92%-HOLD distribution, this behavior would be
catastrophic.

**Natural-distribution check (13,560 decisions, 92% HOLD):** the random forest's
balanced accuracy is only 0.302 and its rotation recall is 0.150; it collapses
to HOLD and misses 85% of real rotations. Feature ablation shows that removing
the features CV cannot provide costs only 3-4 points. So the bottleneck is the
action policy/calibration, not the missing CV features.

**Two-stage follow-up:** stage 1 (ROTATE vs HOLD, class-weighted) plus stage 2
(destination, trained only on true rotations) fixes the collapse. Stage 2 reaches
92.1% accuracy and 99.4% top-2 on true rotations. Stage 1 has ROC-AUC 0.923 but
needs an operating point: at threshold 0.6, rotation recall is 0.825, false
rotation rate 0.126, exact rotation accuracy 0.770; at 0.7, recall 0.556, false
rate 0.053, exact 0.519. The destination problem is solved; the remaining choice
is the false-rotation/missed-rotation trade-off.

**Temporal-feature follow-up:** adding the previous window (movement, deltas,
previous action) raises stage-1 average precision from 0.449 to 0.520, but
ROC-AUC is flat (0.9145 -> 0.9147) and the 0.6 operating point is unchanged.
Stage 1 is near its ceiling with teammate-only information; the missing signal is
enemy last-seen / communication, not more teammate history.

### Event-driven radar dataset (D)

The fixed-snapshot enemy features were mostly zero. The event-driven version
triggers on a spot event instead of a clock. The product horizon is 5 s: 9
demos, 1,099 events, 3,792 CT decisions; visibility = ±50° FOV +
walkable-mask LOS + smoke occlusion. A 3 s label is too short (43.8% of its
"rotations" move <400 units); at 5 s only 21.1% do. Base and base+enemy use
identical rows, so the comparison isolates radar value.

| Metric (seed 42, GroupKFold by match) | base | + enemy |
|---|---:|---:|
| Stage-1 ROC-AUC | 0.800 | **0.834** |
| Stage-1 AP | 0.478 | **0.547** |
| Stage-2 accuracy | 0.740 | **0.848** |
| @0.6 rotation precision | 0.487 | **0.544** |
| @0.6 exact rotation | 0.407 | **0.541** |
| @0.6 false rotation | 0.193 | **0.163** |

Negative controls confirm the gain is row-linked enemy information: real AP
0.547 vs 0.464/0.473 when the enemy block is shuffled, and 0.479 with random
noise features. Radar information helps, and the largest gain is destination
prediction. Stage 1 is still the bottleneck: at 0.6, 16.3% of HOLD decisions
become false rotations and 33.6% of rotations are missed.

The policy is exported to `live/models/rotation_policy.json` and runs in the
live server with a stdlib-only implementation. The server refuses to give a
rotation call without a fresh `/radar` feed, at least one visible enemy, and
teammate data; it does not guess from CT state.

**Conclusion:** the LLM should not freely select actions; in the mid-round agent
it is restricted to choosing among pre-generated, validated candidates. The
two-stage policy is a viable candidate for live rotation advice. The live radar
producer exists (`live/radar_capture.py`) and feeds `/radar`; the remaining gaps
are a cost-sensitive operating point and live validation.

### Model proposes, LLM explains (follow-up)

50 decisions; the random forest's top-2 is fixed and the LLM only explains it.
0 errors, 100% action match, 0% definitive enemy claims, 100% states what
information it needs. But grounding is shallow: any number 8%, area counts 0%,
distance 0%, HP 0%, model probability 6%. The deterministic template contains
all of those facts, so it is more informative, if less natural. Latency p50
6.6 s.

Wrong recommendations are still explained confidently: of the 8 rows where the
model's top-1 was wrong, 7 were labeled `medium` and 1 `high`, none `low`.
Manual review also found softer enemy speculation that the regex does not catch.

Conclusion: a constrained explanation layer is viable; it needs a grounding
requirement (at least two concrete card facts plus the model probability),
explicit low-confidence language, and a human usefulness check before it earns
a place in the product.

## Next steps

> The execution order is now maintained in
> [docs/ROADMAP.md](docs/ROADMAP.md) (W0–W8). The list below is the earlier
> product-oriented backlog; items that overlap with the roadmap are not the
> current schedule.

1. **Collect a clean shadow session.** Play 3-5 live rounds with the current
   build, then review `live/shadow_log.jsonl` with `analyze_shadow.py`. The
   first session showed a strong HOLD bias; the `seconds_since_freeze` input
   bug (constant 115) is fixed and needs re-measurement.
2. **Fix live feature drift.** Enemy alive counts now come from the top HUD;
   teammate health is still fixed at 100. Read real teammate health from the
   HUD health bars next.
3. **Spot-event gating is implemented** (default `--spot-only`, abstain band,
   two-spot hysteresis, 5 s TTL). Validate the per-round switch count in a new
   shadow session with `analyze_shadow.py`.
4. **Calibration and cost threshold are implemented** (artifact v3: Platt +
   threshold 0.29 by OOF cost model). Validate the resulting false-rotation
   rate in a new shadow session; the fixed-split report used 0.33.
5. **Improve visibility fidelity.** Add molotov/incendiary occlusion, radar dot
   persistence after sight is lost, and a height-aware LOS if possible.
6. **Grounding variant + human review.** Require at least two concrete card
   facts and the model probability in each explanation; have a player rate the
   20 rows in `human_review_explanations.csv` against the template.
7. The LLM is now explanation-only. A grounded variant and human usefulness
   review remain; if the grounded LLM does not beat the template, keep the
   template and use the LLM only for free-form questions / post-round review.
8. Collect GSI logs from the user's own matches for an individual buy/save
   benchmark (GSI gives exact self money/weapons/utility).
9. Validate the rotating-radar and HUD-scale paths in a full live session; the
   current calibration defaults assume a fixed, centred radar.
10. Only after shadow validation: present the rotation call as an in-game
    prompt rather than a shadow-only card.

## Live prototype: buy/save + mid-round agent

### v1: GSI-only buy/save coach

The first in-game prompt is deliberately narrow: Dust2, CT, freeze-time
buy/save advice from GSI-only data. It does not use the LLM or the benchmark
models, because their inputs (team economy, teammate positions) are not
available from GSI alone.

Copy `live/gsi_config/gamestate_integration_cs2assistant.cfg` into the CS2
`game/csgo/cfg/` directory, keep the token consistent, and restart CS2. The page
shows a buy recommendation, a shopping list, the enemy-economy prior (low
confidence), and warnings. The UI is in Chinese; backend logs and shadow data
stay in English.

### v2: mid-round rotation shadow

The same server has a mid-round rotation card backed by the exported 5 s policy:

- Stage 1: `HOLD` vs `ROTATE`, exported threshold 0.6;
- Stage 2: destination `A / B / MID / CT`;
- inference runs in `live/rotation_policy.py` with the standard library only.

`live/radar_capture.py` supplies the `/radar` feed from screen capture: it
detects red enemy dots and teammate dots, converts them to world coordinates,
and posts them to the server. **CS2 GSI does not expose the local player's
position during live play** (it is only available while spectating), so the
parser recovers position every frame from the two A/B bomb-site labels on the
radar. It is calibrated for 1280x960 and 2560x1440 with the default HUD scale;
the capture auto-selects a config by screen size. `demo_radar_feeder.py`
remains the offline end-to-end harness.

The shadow log records both the advice and what the player actually did 5 s
later (`record_type: advice|outcome`). `analyze_shadow.py` reports exact match
rate, binary rotate precision/recall/false/missed rates and a spot-event subset;
`compare_live_features.py` compares live feature means with the training event
dataset.

### v3: mid-round agent (template + optional LLM)

`live/midround/` turns GSI + radar into a short, cached call:

- `GET /plan` returns the latest call with age, source (`template` / `llm`) and
  freshness;
- `POST /agent/hotkey` returns the cache immediately and never waits for a
  model; `POST /agent/refresh` rebuilds the template plan; `GET /agent/status`
  exposes cache and error counters;
- the state card, Dust2 route graph, legal candidate builder, plan cache (2 s
  fresh / 4 s max age) and validator live in `live/midround/`;
- the optional LLM (Ollama or any OpenAI-compatible endpoint) may only choose
  one existing candidate and rephrase it. Invalid, timed-out or late output
  falls back to the template plan;
- `live/midround/ticker.py` is an always-on-top one-screen display, and
  `live/midround/hotkey.py` listens for a mouse/key hotkey. Neither injects
  input into the game.

The mid-round agent is implemented but still at the shadow/validation stage.
See [live/README.md](live/README.md) for the endpoint contracts and safety
rules.

Limitations:

- teammate health is not read from the HUD yet (defaults to 100 with a
  warning); enemy alive counts are read from the top HUD when a matching
  `hud_alive_<w>x<h>.json` calibration exists;
- the live policy is research-grade: the first shadow session showed a strong
  HOLD bias and missed the actual rotations; the `seconds_since_freeze` input
  bug is fixed but needs a fresh session to confirm;
- the A/B-label transform can follow a rotating radar in principle, but this has
  not been validated in a full live session; a different HUD scale still needs a
  new calibration;
- the stage-1 operating point is fixed at 0.6 and is not yet cost-optimised;
- `HOLD_ANGLE` is only a posture flag; specific hold angles are not modelled;
- buy/save uses deterministic rules only; the optional LLM is limited to the
  mid-round candidate selection;
- no teammate/enemy economy, no individual history, CT only, Dust2 only,
  prices are hand-written;
- no win-rate improvement has been demonstrated.

Tests: `python -m unittest discover -s live/tests -t .` — 204 tests. The vision
and screenshot tests need Pillow/numpy/scipy and skip when those packages or
the screenshot fixtures are missing; the rest are standard-library only.

## STP fit note

The LLM arm is built as an STP task, not an ad-hoc script:

- `TaskSpec` validates the input card and the final decision; the LLM step has
  its own JSON Schema; a function step normalizes probabilities.
- Retry policy, step/task timeouts, structured output and events are handled by
  the runtime.
- 80 calls per economy variant and 100 calls for the action arm, zero errors.
  p50 latency was 2.8 s with rules/few-shot, 4.7-4.8 s with the longer economy
  prompts, and 6.8 s for the action card.
- A native Ollama backend was needed: Ollama's OpenAI-compatible endpoint did
  not honour `think: false` for Qwen3, so the model spent the whole token budget
  on hidden reasoning and returned empty content. The native `/api/chat`
  endpoint with `think: false` and `format: json` works.
- The DAG was sufficient for a two-step decision task. The live mid-round agent
  now adds reactive triggers, cross-run match state, plan caching and
  single-flight/staleness handling; the remaining work is live validation, not
  the decision workflow itself.
- STP is used by the benchmark LLM arms only. The live mid-round LLM planner
  (`live/midround/llm_planner.py`) is a separate stdlib/`urllib` implementation
  so the server does not depend on the framework.

## Non-goals (for now)

- Reading game memory, network packets, or spectator-only `allplayers`.
- Automating input or aiming.
- A general "coach" that claims to know hidden enemy positions.
