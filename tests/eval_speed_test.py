import argparse
import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from eval import speed


class Fake(BaseHTTPRequestHandler):
    """Sends 101 tokens in 11 pieces: the first after 50 ms, the others over 100 ms (`fast`) or 200 ms."""
    asked, reused, broken = [], 0, None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append((body["model"], body["messages"][0]["content"], body["max_tokens"]))
        self.send_response(200)
        self.end_headers()

        def send(x):
            self.wfile.write(b"data: " + json.dumps(x).encode() + b"\n\n")
            self.wfile.flush()
        send({"choices": [{"delta": {"role": "assistant"}}]})
        time.sleep(0.05)
        if self.broken == "error":
            return send({"error": {"message": "full"}})
        for i in range(11):
            if self.broken != "empty":
                send({"choices": [{"delta": {"reasoning_content" if i < 5 else "content": "x"}}]})
            if i < 10:
                time.sleep(0.01 if body["model"] == "fast" else 0.02)
        send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        if self.broken != "uncounted":
            send({"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 101, "prompt_tokens_details": {"cached_tokens": self.reused}}})
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_):
        pass


class NoChip(speed.Meter):
    def __init__(self):
        super().__init__(("no-such-program",))


class Speed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Fake.asked, Fake.reused, Fake.broken = [], 0, None
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def measure(self, name="a", **changes):
        a = {"url": self.url, "models": "slow,fast", "runs": 2, "tokens": 128, "streams": 3, "lengths": "300", "effort": "low", "label": "", "pids": "",
             "timeout": 20, "shared": False, "apart": False, "out": str(Path(self.folder.name) / name)} | changes
        said = io.StringIO()
        with mock.patch.object(speed, "Meter", NoChip), mock.patch.object(speed, "quiet", lambda m: None), contextlib.redirect_stdout(said):
            speed.measure(argparse.Namespace(**a))
        return json.loads(Path(a["out"]).read_text()), said.getvalue()

    def test_times(self):
        r = speed.ask(self.url, {"model": "slow", "messages": [{"content": "x"}], "max_tokens": 9}, 20)
        self.assertTrue(0.05 <= r["first"] < 0.12, r)
        self.assertTrue(0.2 <= r["last"] - r["first"] < 0.35, r)
        self.assertEqual((r["read"], r["written"], r["reused"]), (500, 101, 0))
        self.assertEqual(speed.rate({"written": 101, "first": 1, "last": 3}), 50)

    def test_no_result_without_answer_or_counts(self):
        for Fake.broken in ("error", "empty", "uncounted"):
            with self.assertRaises(ValueError, msg=Fake.broken):
                speed.ask(self.url, {"model": "slow", "messages": [{"content": "x"}], "max_tokens": 9}, 20)

    def test_run(self):
        out, said = self.measure()
        slow, fast = out["models"]["slow"], out["models"]["fast"]
        self.assertEqual(([len(p) for p in slow["alone"]], len(slow["together"]), len(slow["together"][0]["each"]), len(slow["long"]["300"])), ([2] * 8, 2, 3, 2))
        mid, low, high = speed.ratio(slow, fast)
        self.assertTrue(1.5 < low <= mid <= high < 2.2, (low, mid, high))
        self.assertIn("NOTE", said)
        alone = [m for m, _, n in Fake.asked if n == 128][:16]
        self.assertEqual((alone[:4], alone.count("slow")), (["slow", "fast", "fast", "slow"], 8))
        long = [q for _, q, n in Fake.asked if n == 1]
        self.assertEqual((len(long), len(set(long))), (4, 2))  # the same for both names, new in every run
        for text in speed.PROMPTS:
            self.assertNotIn(text, json.dumps(out, ensure_ascii=False))

    def test_apart(self):
        self.measure(apart=True, streams=1, runs=1)
        self.assertEqual(len({q for _, q, n in Fake.asked if n == 1}), 2)

    def test_refused(self):
        for changes in ({"models": "slow,slow"}, {"runs": 0}, {"streams": 0}, {"tokens": 63}, {"lengths": "0"}):
            with self.assertRaises(SystemExit, msg=changes):
                self.measure(**changes)
        self.assertEqual(Fake.asked, [])
        Fake.reused = 128
        with self.assertRaisesRegex(SystemExit, "reused"):
            self.measure(runs=1)

    def test_other_settings_are_not_compared(self):
        self.measure("a", models="slow", runs=1, streams=1, lengths="")
        self.measure("b", models="fast", runs=1, streams=1, lengths="", tokens=256)
        with self.assertRaisesRegex(SystemExit, "other settings"):
            speed.report([str(Path(self.folder.name) / x) for x in "ab"])

    def test_meter(self):
        rows = "20.0, 0, 2400, 50, 0x0\\n60.0, 90, 1200, 70, 0x20\\n[N/A], 0, 0, 0, 0x0\\n"
        meter = speed.Meter((sys.executable, "-c", f"import time; print('{rows}', end='', flush=True); time.sleep(20)"))
        start = time.monotonic()
        while len(meter.rows) < 2 and time.monotonic() < start + 10:
            time.sleep(0.02)
        got = meter.between(0, time.monotonic())
        meter.stop()
        self.assertGreater(got.pop("free_mib"), 0)
        self.assertEqual(got, {"watts": 40, "busy": 90, "slowest_mhz": 1200, "hottest": 70, "slowed": True})
        self.assertIsNone(meter.between(0, 1e-9))

    def test_long_prompts_differ_from_the_start(self):
        a, b = speed.long_prompt(500, 1), speed.long_prompt(500, 2)
        self.assertNotEqual(a[:15], b[:15])
        self.assertEqual(a, speed.long_prompt(500, 1))
        self.assertTrue(500 <= len(a.split()) <= 520)


if __name__ == "__main__":
    unittest.main()
