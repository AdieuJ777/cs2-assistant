"""One-command launcher for the live stack.

Starts the GSI server, radar capture, global hotkey and ticker from a single
``config.json``, after checking the port, the server health endpoint, optional
Ollama connectivity and the radar heartbeat.

Run from the ``cs2-assistant`` directory:

    python -m live.launcher                 # start everything
    python -m live.launcher --dry-run       # print the commands only
    python -m live.launcher --check         # check an already running stack
    python -m live.launcher --server-only   # no radar/hotkey/ticker

The launcher never writes to the game and never injects input. It only starts
local processes that talk to ``127.0.0.1``.

Radar capture needs ``mss pillow numpy scipy``. If those are missing from the
current interpreter, the launcher uses ``uv run --with ...`` when ``uv`` is
available; otherwise radar is skipped with a warning and the rest still starts.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
GSI_TEMPLATE = PROJECT_ROOT / "live" / "gsi_config" / "gamestate_integration_cs2assistant.cfg"
LOCAL_GSI_CONFIG = (
    PROJECT_ROOT
    / "live"
    / "gsi_config"
    / "gamestate_integration_cs2assistant.local.cfg"
)

DEFAULT_CONFIG: dict[str, Any] = {
    "token": "change-me",
    "host": "127.0.0.1",
    "port": 3000,
    "server": {
        "llm_backend": "ollama",
        "llm_model": "qwen2.5:1.5b",
        "llm_url": None,
        "llm_timeout": 10.0,
        "spot_only": True,
        "shadow_log": "live/shadow_log.jsonl",
        "rotation_model": None,
    },
    "radar": {
        "enabled": True,
        "interval": 0.1,
        "debug_dir": None,
        "config": None,
        "hud_config": None,
    },
    "hotkey": {
        "enabled": True,
        "button": "x2",
        "key": None,
        "debounce": 0.3,
    },
    "ticker": {
        "enabled": True,
        "font_size": 28,
        "opacity": 0.9,
    },
    "health": {
        "timeout_s": 10.0,
        "check_ollama": True,
        "check_radar": True,
        "radar_timeout_s": 15.0,
    },
}


@dataclass
class ProcessSpec:
    name: str
    argv: list[str]
    critical: bool = False


def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        path.write_text(
            json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"created default config: {path}")
    user = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(user, dict):
        raise SystemExit("config.json must contain a JSON object")
    config = deep_merge(DEFAULT_CONFIG, user)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    token = str(config.get("token") or "")
    if not token:
        raise SystemExit("token must not be empty")
    port = config.get("port")
    if not isinstance(port, int) or not 0 < port < 65536:
        raise SystemExit("port must be an integer between 1 and 65535")
    backend = str(config.get("server", {}).get("llm_backend", "ollama"))
    if backend not in {"ollama", "openai", "none"}:
        raise SystemExit("server.llm_backend must be ollama, openai or none")
    hotkey = config.get("hotkey", {})
    if hotkey.get("button") and hotkey.get("key"):
        raise SystemExit("hotkey.button and hotkey.key are mutually exclusive")
    timeout = config.get("health", {}).get("timeout_s", 10.0)
    if float(timeout) <= 0:
        raise SystemExit("health.timeout_s must be positive")


def base_url(config: dict[str, Any]) -> str:
    host = str(config["host"])
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    return f"http://{host}:{config['port']}"


def radar_deps_available(python: str) -> bool:
    try:
        result = subprocess.run(
            [python, "-c", "import mss, PIL, numpy, scipy"],
            capture_output=True,
            timeout=10,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def build_commands(
    config: dict[str, Any],
    *,
    python: str | None = None,
    use_uv_radar: bool = False,
    include_radar: bool = True,
    include_hotkey: bool = True,
    include_ticker: bool = True,
) -> list[ProcessSpec]:
    py = python or sys.executable
    host = str(config["host"])
    port = int(config["port"])
    token = str(config["token"])
    server_cfg = config.get("server", {})
    radar_cfg = config.get("radar", {})
    hotkey_cfg = config.get("hotkey", {})
    ticker_cfg = config.get("ticker", {})

    specs: list[ProcessSpec] = []
    server = [
        py,
        "-m",
        "live.gsi_server",
        "--host",
        host,
        "--port",
        str(port),
        "--token",
        token,
        "--llm-backend",
        str(server_cfg.get("llm_backend", "ollama")),
        "--llm-timeout",
        str(server_cfg.get("llm_timeout", 10.0)),
    ]
    if server_cfg.get("llm_backend") != "none":
        server += ["--llm-model", str(server_cfg.get("llm_model", "qwen2.5:1.5b"))]
    if server_cfg.get("llm_url"):
        server += ["--llm-url", str(server_cfg["llm_url"])]
    if server_cfg.get("shadow_log"):
        server += ["--shadow-log", str(server_cfg["shadow_log"])]
    if server_cfg.get("rotation_model"):
        server += ["--rotation-model", str(server_cfg["rotation_model"])]
    if not server_cfg.get("spot_only", True):
        server.append("--no-spot-only")
    specs.append(ProcessSpec("server", server, critical=True))

    if include_radar and radar_cfg.get("enabled", True):
        radar = [
            "-m",
            "live.radar_capture",
            "--host",
            host,
            "--port",
            str(port),
            "--token",
            token,
            "--interval",
            str(radar_cfg.get("interval", 0.1)),
        ]
        for key, flag in (
            ("config", "--config"),
            ("hud_config", "--hud-config"),
            ("debug_dir", "--debug-dir"),
        ):
            if radar_cfg.get(key):
                radar += [flag, str(radar_cfg[key])]
        if use_uv_radar:
            radar = [
                shutil.which("uv") or "uv",
                "run",
                "--with",
                "mss",
                "--with",
                "pillow",
                "--with",
                "numpy",
                "--with",
                "scipy",
                "python",
            ] + radar
        else:
            radar = [py] + radar
        specs.append(ProcessSpec("radar", radar))

    if include_hotkey and hotkey_cfg.get("enabled", True):
        hotkey = [
            py,
            "-m",
            "live.midround.hotkey",
            "--url",
            base_url(config),
            "--token",
            token,
            "--debounce",
            str(hotkey_cfg.get("debounce", 0.3)),
        ]
        if hotkey_cfg.get("key"):
            hotkey += ["--key", str(hotkey_cfg["key"])]
        elif hotkey_cfg.get("button"):
            hotkey += ["--button", str(hotkey_cfg["button"])]
        specs.append(ProcessSpec("hotkey", hotkey))

    if include_ticker and ticker_cfg.get("enabled", True):
        ticker = [
            py,
            "-m",
            "live.midround.ticker",
            "--url",
            base_url(config),
            "--token",
            token,
            "--font-size",
            str(ticker_cfg.get("font_size", 28)),
            "--opacity",
            str(ticker_cfg.get("opacity", 0.9)),
        ]
        specs.append(ProcessSpec("ticker", ticker))

    return specs


def http_json(url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def wait_for_server(base: str, timeout: float) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = http_json(base.rstrip("/") + "/state", timeout=1.0)
        if state is not None and "connected" in state:
            return state
        time.sleep(0.25)
    return None


def check_ollama(config: dict[str, Any]) -> bool:
    server_cfg = config.get("server", {})
    if server_cfg.get("llm_backend") != "ollama":
        return True
    tags = http_json("http://127.0.0.1:11434/api/tags", timeout=2.0)
    if tags is None:
        print("warning: Ollama is not reachable at 127.0.0.1:11434; the template plan still works")
        return False
    models = {
        str(model.get("name", "")).split(":")[0]
        for model in tags.get("models", [])
        if isinstance(model, dict)
    }
    wanted = str(server_cfg.get("llm_model", "")).split(":")[0]
    if wanted and wanted not in models and str(server_cfg.get("llm_model")) not in models:
        print(
            f"warning: Ollama is running but model {server_cfg.get('llm_model')} "
            "was not found; the template plan still works"
        )
        return False
    return True


def check_radar(base: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = http_json(base.rstrip("/") + "/state", timeout=1.0)
        if state is not None and state.get("radar_age_s") is not None:
            return True
        time.sleep(0.5)
    print("warning: no /radar heartbeat yet; check the radar capture window and calibration")
    return False


def is_port_free(host: str, port: int) -> bool:
    # Do not set SO_REUSEADDR: on Windows it can make a listening port look
    # free, which would start a second server that immediately fails.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def write_local_gsi_config(
    config: dict[str, Any], output: Path | None = None
) -> Path:
    """Write a token/port-matched GSI cfg next to the template."""
    template = GSI_TEMPLATE.read_text(encoding="utf-8")
    token = str(config["token"])
    port = int(config["port"])
    text = template.replace('"token" "change-me"', f'"token" "{token}"')
    text = text.replace(
        '"uri" "http://127.0.0.1:3000"', f'"uri" "http://127.0.0.1:{port}"'
    )
    target = output or LOCAL_GSI_CONFIG
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def start_processes(specs: list[ProcessSpec]) -> list[tuple[ProcessSpec, subprocess.Popen]]:
    started: list[tuple[ProcessSpec, subprocess.Popen]] = []
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    for spec in specs:
        print(f"starting {spec.name}: {' '.join(spec.argv)}", flush=True)
        proc = subprocess.Popen(spec.argv, cwd=PROJECT_ROOT, env=env)
        started.append((spec, proc))
    return started


def stop_all(started: list[tuple[ProcessSpec, subprocess.Popen]]) -> None:
    for spec, proc in reversed(started):
        if proc.poll() is None:
            print(f"stopping {spec.name}")
            terminate_process(proc)


def print_commands(specs: list[ProcessSpec], config_path: Path) -> None:
    print(f"config: {config_path}")
    for spec in specs:
        print(f"[{spec.name}] {' '.join(spec.argv)}")


def run(config_path: Path, args: argparse.Namespace) -> int:
    config = load_config(config_path)
    include_radar = not args.server_only and config.get("radar", {}).get("enabled", True)
    include_hotkey = not args.server_only and config.get("hotkey", {}).get("enabled", True)
    include_ticker = not args.server_only and config.get("ticker", {}).get("enabled", True)

    use_uv = False
    if include_radar:
        if not radar_deps_available(sys.executable):
            if shutil.which("uv"):
                use_uv = True
                print("radar dependencies missing; using `uv run --with ...` for radar")
            else:
                include_radar = False
                print(
                    "warning: radar dependencies missing and uv not found; "
                    "starting without radar"
                )
        if args.no_radar:
            include_radar = False

    base = base_url(config)
    local_cfg = write_local_gsi_config(config)
    print(f"GSI config for this token: {local_cfg}")
    print(
        "copy it to <CS2>/game/csgo/cfg/ (restart CS2) if you have not already; "
        f"token={config['token']!r}"
    )

    specs = build_commands(
        config,
        python=sys.executable,
        use_uv_radar=use_uv,
        include_radar=include_radar,
        include_hotkey=include_hotkey and not args.no_hotkey,
        include_ticker=include_ticker and not args.no_ticker,
    )
    if args.dry_run:
        print_commands(specs, config_path)
        return 0

    if args.check:
        state = wait_for_server(base, float(config["health"]["timeout_s"]))
        if state is None:
            print(f"server is not responding at {base}/state")
            return 1
        print(f"server ok: connected={state.get('connected')} radar_age_s={state.get('radar_age_s')}")
        if config["health"].get("check_ollama", True):
            check_ollama(config)
        if config["health"].get("check_radar", True):
            check_radar(base, float(config["health"].get("radar_timeout_s", 15.0)))
        print("check finished")
        return 0

    server_running = False
    if not is_port_free(str(config["host"]), int(config["port"])):
        if wait_for_server(base, 1.5) is not None:
            print(f"existing server detected at {base}; reusing it")
            server_running = True
            specs = [spec for spec in specs if spec.name != "server"]
        else:
            print(f"port {config['port']} is in use by another process")
            return 1

    started = start_processes(specs)
    try:
        if not server_running:
            state = wait_for_server(base, float(config["health"]["timeout_s"]))
            if state is None:
                print("server did not become healthy; stopping")
                stop_all(started)
                return 1
            print(f"server healthy at {base}")

        if config["health"].get("check_ollama", True):
            check_ollama(config)
        if include_radar and config["health"].get("check_radar", True):
            check_radar(base, float(config["health"].get("radar_timeout_s", 15.0)))

        print("launcher is running; press Ctrl+C to stop all processes")
        while True:
            for spec, proc in started:
                code = proc.poll()
                if code is None:
                    continue
                print(f"{spec.name} exited with code {code}")
                if spec.critical:
                    print("critical process exited; stopping all")
                    stop_all(started)
                    return code or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping")
        stop_all(started)
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Print commands and exit.")
    parser.add_argument("--check", action="store_true", help="Check an already running stack.")
    parser.add_argument("--server-only", action="store_true")
    parser.add_argument("--no-radar", action="store_true")
    parser.add_argument("--no-hotkey", action="store_true")
    parser.add_argument("--no-ticker", action="store_true")
    args = parser.parse_args(argv)
    return run(args.config, args)


if __name__ == "__main__":
    raise SystemExit(main())
