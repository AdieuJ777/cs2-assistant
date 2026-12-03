# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version
number follows PEP 440.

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
