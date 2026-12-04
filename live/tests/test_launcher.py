"""Tests for the one-command launcher (standard library only)."""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from live.launcher import (  # noqa: E402
    DEFAULT_CONFIG,
    build_commands,
    deep_merge,
    is_port_free,
    load_config,
    validate_config,
    wait_for_server,
    write_local_gsi_config,
)


class LauncherConfigTests(unittest.TestCase):
    def test_deep_merge_keeps_defaults(self) -> None:
        merged = deep_merge(DEFAULT_CONFIG, {"server": {"llm_backend": "none"}})
        self.assertEqual(merged["server"]["llm_backend"], "none")
        self.assertEqual(merged["port"], 3000)
        self.assertEqual(merged["radar"]["interval"], 0.1)

    def test_load_partial_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"token": "abc", "port": 3111}), encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config["token"], "abc")
            self.assertEqual(config["port"], 3111)
            self.assertEqual(config["server"]["llm_model"], "qwen2.5:1.5b")

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            validate_config({**DEFAULT_CONFIG, "token": ""})
        with self.assertRaises(SystemExit):
            validate_config({**DEFAULT_CONFIG, "port": 0})
        with self.assertRaises(SystemExit):
            validate_config(
                {
                    **DEFAULT_CONFIG,
                    "hotkey": {"button": "x2", "key": "f8"},
                }
            )


class LauncherCommandTests(unittest.TestCase):
    def config(self, **overrides) -> dict:
        return deep_merge(DEFAULT_CONFIG, overrides)

    def test_default_commands(self) -> None:
        specs = build_commands(self.config(), python="python")
        names = [spec.name for spec in specs]
        self.assertEqual(names, ["server", "radar", "hotkey", "ticker"])
        server = specs[0]
        self.assertTrue(server.critical)
        self.assertIn("live.gsi_server", server.argv)
        self.assertIn("--token", server.argv)
        self.assertIn("change-me", server.argv)
        hotkey = specs[2]
        self.assertIn("--button", hotkey.argv)
        self.assertIn("x2", hotkey.argv)

    def test_disable_components_and_spot_only(self) -> None:
        specs = build_commands(
            self.config(
                server={"spot_only": False, "llm_backend": "none"},
                radar={"enabled": False},
                hotkey={"enabled": False},
                ticker={"enabled": False},
            ),
            python="python",
        )
        self.assertEqual([spec.name for spec in specs], ["server"])
        self.assertIn("--no-spot-only", specs[0].argv)
        self.assertNotIn("--llm-model", specs[0].argv)

    def test_radar_uv_and_overrides(self) -> None:
        specs = build_commands(
            self.config(
                radar={
                    "config": "live/models/radar_config_1280x960.json",
                    "debug_dir": "live/debug_frames",
                }
            ),
            python="python",
            use_uv_radar=True,
        )
        radar = specs[1]
        self.assertTrue(Path(radar.argv[0]).stem.lower() == "uv")
        self.assertIn("--config", radar.argv)
        self.assertIn("live/debug_frames", radar.argv)

    def test_hotkey_uses_key_when_set(self) -> None:
        specs = build_commands(
            self.config(hotkey={"button": None, "key": "f8"}), python="python"
        )
        hotkey = specs[2]
        self.assertIn("--key", hotkey.argv)
        self.assertNotIn("--button", hotkey.argv)

    def test_local_gsi_config_matches_token_and_port(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "gsi.cfg"
            write_local_gsi_config(
                {"token": "secret", "port": 3456}, output=target
            )
            text = target.read_text(encoding="utf-8")
            self.assertIn('"token" "secret"', text)
            self.assertIn('"uri" "http://127.0.0.1:3456"', text)


class _StateHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = json.dumps({"connected": False, "radar_age_s": None}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        return


class LauncherHealthTests(unittest.TestCase):
    def test_wait_for_server(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _StateHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            state = wait_for_server(base, 2.0)
            self.assertIsNotNone(state)
            self.assertIn("connected", state)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_port_free_detects_listener(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            self.assertFalse(is_port_free("127.0.0.1", port))
        self.assertTrue(is_port_free("127.0.0.1", port))


if __name__ == "__main__":
    unittest.main()
