"""No GPU, services, DSH profile, or real user traffic are required."""
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stats import Stats, parse
from launcher import worker_idle, worker_args
from environment import ROOT
from gateway import prepare


def event(p=1000, c=900, n=200, pf=1, dec=2, state="complete"):
    return f"[q4-phase-v1] {state} {p} {c} {n} {pf*10**9} {dec*10**9}\n".encode()


class StatsTests(unittest.TestCase):
    def setUp(self):
        self.s = Stats(None, "test")
    def all(self):
        return self.s.snapshot()["session"]["groups"]["all"]
    def test_ratios(self):
        self.s.record(event())
        self.s.record(event(p=1300,n=800,pf=2,dec=4))
        a = self.all()
        self.assertEqual(a["prefill"]["peak_tps"], 200)
        self.assertEqual(a["prefill"]["tokens"], 500)
        self.assertEqual(a["decode"]["tokens"], 1000)
        for phase in ("prefill","decode"):
            self.assertEqual(a[phase]["aggregate_tps"], 166.67)
            self.assertEqual(a[phase]["median_tps"], 150)
    def test_no_division_by_zero(self):
        self.s.record(event(c=1000,dec=0))
        for phase in ("prefill","decode"):
            row = self.all()[phase]
            self.assertIsNone(row["aggregate_tps"])
            self.assertIsNone(row["peak_tps"])
            self.assertEqual(row["skipped"],1)
    def test_exclude_failures(self):
        for state in ("invalid","error","cancelled"):
            self.s.record(event(state=state))
        self.s.record(event(p=42,c=43))
        self.assertEqual(self.all()["replies"],0)
        for key in ("invalid","error","cancelled","malformed"):
            self.assertEqual(self.s.snapshot()["session"][key],1)
    def test_strict_line(self):
        for line in [b"something",b"prefix"+event(),event().strip()+b" suffix",
                     event(n=60000),event(p=262145),event(p=262140,n=5)]:
            self.assertIsNone(parse(line))
    def test_group_boundaries(self):
        for p in (65535,65536,131071,131072,150000,190000,190001):
            self.s.record(event(p=p))
        g = self.s.snapshot()["session"]["groups"]
        self.assertEqual([v["replies"] for v in g.values()],[7,1,2,4,2,7])
    def test_reload_rotation_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = Stats(folder, "abc")
            data.record(event())
            data.record(b"[q4-phase-v1] private-message")
            data.flush(True)
            self.assertNotIn("private-message",data.path.read_text())
            again = Stats(folder,"abc")
            self.assertEqual(again.snapshot()["today"]["complete"],1)
            self.assertEqual(again.snapshot()["session"]["complete"],0)
            self.assertEqual(Stats(folder,"different").snapshot()["today"]["complete"],0)
            with patch("stats.date") as day:
                day.today.return_value = data.day + timedelta(days=1)
                data.record(event())
                self.assertEqual(data.snapshot()["today"]["complete"],1)
                self.assertEqual(data.snapshot()["session"]["complete"],2)
    def test_occupied_port(self):
        with patch("socket.socket") as sock, patch("psutil.process_iter", return_value=[]):
            sock.return_value.__enter__.return_value.bind.side_effect = OSError("busy")
            with self.assertRaises(RuntimeError):
                worker_idle()
    def test_occupied_worker(self):
        from types import SimpleNamespace
        with patch("psutil.process_iter", return_value=[SimpleNamespace(info={"name":"kvfp-256.exe"})]):
            with self.assertRaises(RuntimeError):
                worker_idle()
    def test_expert_profile_is_explicit_and_private(self):
        with patch("launcher.assets",return_value=(ROOT/"fake-a",ROOT/"fake-b")), \
             patch("launcher.dll_env",return_value={}):
            for folder in (ROOT/"runtime", ROOT/"runtime/test-one"):
                cmd, env = worker_args(18128, True, "runtime/spill-test", folder)
                self.assertEqual(ROOT/cmd[cmd.index("--expert-profile")+1], folder/"experts.bin")
                self.assertEqual(ROOT/env["EXTENSA_NPU_VISION_CACHE_DIR"], folder/"npu-cache")
                self.assertNotIn("--spec-relaxed",cmd)
                self.assertEqual(cmd[cmd.index("--kv-mode")+1],"nvfp4")
            with self.assertRaises(RuntimeError):
                worker_args(18128, True, "runtime/spill-test", ROOT.parent)
    def test_gateway_budget(self):
        req = prepare("/v1/chat/completions",{"max_tokens":70000,"chat_template_kwargs":{"enable_thinking":False}})
        self.assertEqual(req["max_tokens"],49152)
        self.assertEqual(req["reasoning_effort"],"off")
        req = prepare("/v1/responses",{"max_tokens":64,"max_output_tokens":128})
        self.assertEqual(req["max_output_tokens"],64)
