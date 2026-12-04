# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version
number follows PEP 440.

## [Unreleased]

### Changed

- CI now has a `radar` job that installs `requirements-radar.txt` and runs the
  full 194-test suite, so the parser/HUD screenshot tests are exercised instead
  of skipped. Ruff/pyproject packaging is still pending.
- Parallel A: the LLM is now explanation-only. `MidroundAgent` keeps the
  template `selected_id/action/target_area/call` and replaces only
  `reason_short`; the LLM's own selection and call are recorded as
  `llm_selected_id/llm_call` for audit. UI source labels are now
  "内核建议 / 模型解释".

### Added

- One-command launcher (`live/launcher.py`, `python -m live.launcher`): reads
  `config.json` (template `config.example.json`), starts server/radar/hotkey/
  ticker, checks the port, `/state`, Ollama and radar heartbeat, writes a
  token/port-matched local GSI cfg, uses `uv run --with ...` for radar when its
  dependencies are missing, and stops the process tree on Ctrl+C. `--dry-run`,
  `--check`, `--server-only`, `--no-radar/hotkey/ticker`.
- W8 report draft `docs/REPORT.md`: problem, system, RQ1–RQ4 evidence, baseline,
  calibration/cost and belief tables, limitations and reproduction commands.
  W5/W1.3/W7 follow-up sections are explicitly marked unverified.
- W7 pilot belief-state features: `build_event_dataset.py --belief` adds a
  decayed last-seen area distribution (tau 8 s) plus unseen-duration features.
  `run_belief_ablation.py` evaluates four groups with GroupKFold OOF. On the 9
  professional matches the effect is not significant (+0.9 AP, match CI
  [-0.0049, 0.0199], p=0.142); on 10 premier matches and the combined 8,052
  rows it is significant (+1.2 AP, match CI [0.0030, 0.0199], p=0.004). The
  professional claim remains unproven; belief features are not deployed.
- Premier data pipeline: `parse_premier_demos.py` parses the 10 Dust2 zips in
  `demos/` into per-match tables; `build_event_dataset.py --parsed-root
  --source premier --belief` writes `event_decisions_5s_premier.parquet`
  (10 matches / 194 rounds / 4,260 decisions). `event_decisions_5s_combined.parquet`
  concatenates pro + premier with a `source` column and an audit file.
- W6 calibration and cost threshold. `run_calibration.py` evaluates raw, Platt
  and isotonic probabilities on the fixed split; Platt is selected (test ECE
  0.185 -> 0.039, Brier 0.162 -> 0.127). A cost model (false rotation 1,
  missed rotation 2) selects a validation threshold and reports a 1-3x
  sensitivity table, reliability plot and threshold-cost plot.
- Artifact version 3 stores out-of-fold Platt calibration (a, b) and the
  cost-optimal threshold 0.29; `RotationPolicy` calibrates stage-1 before the
  decision and keeps `stage1_proba_raw`. The W3 abstain band defaults to the
  one-sided `[threshold-0.10, threshold]` so it cannot raise the optimised call
  cutoff.
- W4 reproducible baseline framework: `make_splits.py` creates a fixed
  match-level 5/2/2 split with dataset and split SHA-256 hashes;
  `run_baselines.py` trains majority-HOLD, single-stage RF, two-stage RF and
  missing-aware two-stage RF on the fixed split and writes
  `results/enemy_visibility/baselines_5s.{json,md}`. Metrics cover stage-1
  AP/AUC/Brier/ECE, rotation precision/recall and stage-2 top-1/top-2, each
  with a row-bootstrap 95% CI (match-clustered CIs are not identifiable with
  two test matches).
- W3 decision gates (`live/decision_gate.py`): `--spot-only` by default, a
  0.45–0.65 abstain band, two-spot hysteresis and a 5 s spot-advice TTL.
  `decision_reason` exposes `spot`, `hold`, `model`, `no_spot`, `spot_hold`,
  `abstain`, `hysteresis` and `invalid_input`; non-call frames are logged as
  `rotation_gate` at a low rate. `analyze_shadow.py` reports gate reasons and
  per-round advice switches.
- W2 missing-aware rotation policy (artifact version 2, 43 features = 40
  original + `team_health_missing` / `enemy_alive_missing` /
  `ct_alive_missing`). Missing values are imputed with training medians;
  `live/rotation_policy.py` emits the indicators and `encode()` keeps the
  existing median fallback.
- State cards now carry a `provenance` block (`measured` / `derived` /
  `unknown`) for self position/health, team alive/health, enemy alive/positions,
  radar and HUD counts.
- `benchmarks/enemy_visibility/missing.py` simulates live missingness;
  `export_event_policy.py` trains with it by default and records the rates in
  the artifact. `run_missing_eval.py` reports complete vs live-missing
  conditions with match-level GroupKFold; results are in
  `results/enemy_visibility/missing_ablation_5s.json`.
- W1.2 top-HUD alive counts. `live/hud_alive.py` reads the ten avatar slots in
  the top bar: a living player has a bright border, a dead one is greyed out.
  The local player's `?` slot is decided from GSI health. Geometry is
  calibrated per resolution in `live/models/hud_alive_<w>x<h>.json`
  (1280×960 and 2560×1440); other resolutions return unknown.
- The `/radar` payload now carries `team_alive_count`/`enemy_alive_count` with
  `*_source: "hud"`, plus the raw `hud_alive` block. Counts are only published
  when every slot is clear of the threshold; otherwise confidence is `low` and
  the counts stay `null`. The state card surfaces `perception.hud_alive`.
- W1.1 perception instrumentation. `radar_capture.py` now posts failed
  localization frames instead of dropping them; the payload carries a
  `locate` block (`ok`, `reason`, `labels_found`, `candidates`,
  `scale_error_min`, `prior_distance`) and `dot_counts`. Reasons are
  `labels_not_found`, `scale_rejected`, `outside_grid` and
  `label_pair_rejected`.
- `/state` exposes cumulative localization counters and the last `locate`
  block; failed localizations are logged as `record_type: "perception"` at
  most once per reason per 10 s.
- `live/diagnose_perception.py` summarizes plans, failure reasons, label
  counts, scale error and detected dots; it can re-parse `--debug-dir`
  screenshots.
- State cards expose `perception.locate` and `perception.dot_counts` and add a
  `radar_locate_failed:<reason>` warning.

### Changed

- `parse_frame` returns `enemy_alive_count=None` (not `0`) when the player
  cannot be located, so "unknown" is not mistaken for "none alive".
- The live payload no longer reports the radar's visible-enemy count as
  `enemy_alive_count`; only a HUD read can set it. Without a HUD config the
  count is `null` and the state card falls back to its existing warning.
- The radar parser no longer assumes 5 enemies alive or teammate health 100;
  `enemy_alive_count` is `null` unless a separate source (HUD) supplies it and
  teammate health is `null`. The state card marks health as missing unless
  `team_health_measured` is true.
- 204 tests pass (47 new).

## [0.4.0-alpha] - 2026-12-03

W0 baseline freeze for the research roadmap in
[docs/ROADMAP.md](docs/ROADMAP.md). No model or decision logic changes.

### Added

- `docs/ROADMAP.md`: research questions RQ1–RQ4, the W0–W8 schedule,
  acceptance criteria and cut lines.
- `CHANGELOG.md` and `live.__version__ = "0.4.0a1"`.

### Changed

- Documentation now points at `game/csgo/cfg/` for the GSI config; the
  previous `game/cs2/cfg/` path was wrong for the tested installation.
- The default Ollama model is `qwen2.5:1.5b` (was `qwen3:8b`), matching the
  model installed on the reference machine and the measured latency budget.
  Pass `--llm-model qwen3:8b` to restore the old default.

### Removed

- `live/shadow_log.jsonl` and `live/shadow_log_2026-10-23_old.jsonl` are no
  longer tracked; `live/shadow_log*.jsonl` is ignored. The files stay on the
  original machine. `test_analyze_shadow` already uses synthetic records, so
  no fixture is needed.

### Known limitations

- Radar localization still fails on roughly 45% of logged plans (23/51), and
  `radar_capture.py` does not POST a frame when localization fails, so the
  server cannot distinguish a radar outage from a localization failure.
  Instrumentation is the first item of W1.
- Teammate health is treated as missing on the live path; no HUD OCR yet. The
  planned `team_health_missing` indicator is not implemented until W2.
- LLM calls in real matches remain unreliable (0/13 in the recorded session).
  The LLM is scheduled to become explanation-only.
- The regret metric is deferred to W8; no decision-quality claim depends on it
  for now.

### Verification

- `python -m unittest discover -s live/tests -t .` → 157 tests pass.
