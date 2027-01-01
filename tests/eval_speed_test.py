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
    asked, reused, broken, length = [], 0, None, {}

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
            if self.broken != "empty" and not (self.broken == "hidden" and body["max_tokens"] == 1):
                send({"choices": [{"delta": {"reasoning_content" if i < 5 else "content": "x"}}]})
            if i < 10 and self.broken != "at once":
                time.sleep(0.01 if body["model"] == "fast" else 0.02)
        send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        if self.broken != "uncounted":
            send({"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": self.length.get(body["model"], 101) if body["max_tokens"] > 1 else 1, "prompt_tokens_details": {"cached_tokens": self.reused}}})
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
        Fake.asked, Fake.reused, Fake.broken, Fake.length = [], 0, None, {}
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
        self.assertGreaterEqual(r["first"], 0.05)  # no upper limits: the machine may be busy
        self.assertGreaterEqual(r["last"], 0.25)
        self.assertGreater(r["last"] - r["first"], 0.1)  # 0.2 when sent, less when the first token is received late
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
        (mid, low, high), prompts = speed.ratio(slow, fast)
        self.assertTrue(1 < low <= mid <= high, (low, mid, high))
        self.assertEqual(prompts, 8)
        self.assertIn("not known whether", said)
        alone = [m for m, _, n in Fake.asked if n == 128][:16]
        self.assertEqual((alone[:4], alone.count("slow")), (["slow", "fast", "fast", "slow"], 8))
        self.assertEqual([m for m, _, n in Fake.asked if n == 1], ["slow", "fast", "fast", "slow"])
        for name in ("slow", "fast"):
            starts = [" ".join(q.split()[:6]) for m, q, n in Fake.asked if n != 32 and m == name]
            self.assertEqual(len(starts), len(set(starts)))  # nothing to reuse
        self.assertEqual(*(sorted(q for m, q, n in Fake.asked if m == name) for name in ("slow", "fast")))
        for text in speed.PROMPTS:
            self.assertNotIn(text, json.dumps(out, ensure_ascii=False))

    def test_ratio(self):
        def model(rate, written=1000):
            return {"alone": [[{"first": 0, "last": (n - 1) / rate, "written": n}] for n in (written if isinstance(written, list) else [written] * 8)]}
        (mid, low, high), n = speed.ratio(model(50), model(60))
        for x in (mid, low, high):
            self.assertAlmostEqual(x, 1.2)
        self.assertEqual(speed.ratio(model(50), model(60, [1000] * 6 + [150, 950]))[1], 7)
        self.assertEqual(speed.ratio(model(50), model(60, [1000] * 4 + [150] * 4)), (None, 4))

    def test_hidden_first_token(self):
        Fake.broken = "hidden"
        self.assertEqual(len(self.measure(models="slow", runs=1, streams=1)[0]["models"]["slow"]["long"]["300"]), 1)

    def test_what_cannot_be_timed(self):
        for Fake.length, Fake.broken in (({"slow": 30}, None), ({}, "at once")):
            with self.assertRaisesRegex(SystemExit, "cannot be timed"):
                self.measure(models="slow", runs=1)
            self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    def test_doubtful(self):
        chip = {"watts": 40, "busy": 90, "slowest_mhz": 1, "hottest": 50, "slowed": False, "free_mib": 9}
        def say(quiet, slowed):
            row = {"first": 0, "last": 10, "written": 1000, "chip": chip | {"slowed": slowed}}
            f = {"settings": {"code": "x"}, "label": "", "quiet": quiet, "memory": None, "models": {n: {"alone": [[row]] * 8, "together": [], "long": {}} for n in "ab"}}
            path = Path(self.folder.name) / "r"
            path.write_text(json.dumps(f))
            with contextlib.redirect_stdout(io.StringIO()) as said:
                speed.report([str(path)])
            return "DOUBTFUL" in said.getvalue()
        self.assertEqual([say([True, True], False), say([True, False], False), say([True, True], True), say([None, None], False)], [False, True, True, False])

    def test_doubt_stays_with_its_model(self):
        def say(*quiet):
            row = {"first": 0, "last": 10, "written": 1000, "chip": None}
            for i, q in enumerate(quiet):
                f = {"settings": {"code": "x"}, "label": str(i), "quiet": [True, q], "memory": None, "models": {"a": {"alone": [[row]] * 8, "together": [], "long": {}}}}
                (Path(self.folder.name) / str(i)).write_text(json.dumps(f))
            with contextlib.redirect_stdout(io.StringIO()) as said:
                speed.report([str(Path(self.folder.name) / str(i)) for i in range(len(quiet))])
            return ["DOUBTFUL" in line for line in said.getvalue().splitlines() if "times as fast" in line]
        self.assertEqual(say(True, False, True), [True, False])
        self.assertEqual(say(False, True, True), [True, True])

    def test_server_ends_early(self):
        with mock.patch.object(speed, "held", side_effect=[{"process_mib": 1, "driver_mib": 1}, FileNotFoundError()]):
            self.assertIsNone(self.measure(models="slow", runs=1, streams=1, lengths="")[0]["memory"])

    def test_refused(self):
        for changes in ({"models": "slow,slow"}, {"runs": 0}, {"streams": 0}, {"tokens": 63}, {"lengths": "0"}, {"runs": 3}, {"pids": "999999999"}):
            with self.assertRaises((SystemExit, OSError), msg=changes):
                self.measure(**changes)
        self.assertEqual(Fake.asked, [])
        Fake.reused = 128
        with self.assertRaisesRegex(SystemExit, "reused"):
            self.measure(models="slow", runs=1)
        Fake.reused = 64
        self.assertEqual(self.measure(models="slow", runs=1, streams=1)[0]["models"]["slow"]["long"]["300"][0]["reused"], 64)
        self.assertEqual(speed.summary({"alone": [[{"first": 1, "last": 2, "written": 9, "chip": None}]], "together": [], "long": {"9": [{"read": 500, "reused": 100, "first": 2}]}})["reading 9, tokens/s"], [200])

    def test_apart(self):
        self.measure(apart=True, streams=1)
        questions = [q for _, q, n in Fake.asked if n != 32]
        self.assertEqual(len(questions), len(set(questions)))

    def test_other_settings_are_not_compared(self):
        self.measure("a", models="slow", runs=1, streams=1, lengths="")
        self.measure("b", models="fast", runs=1, streams=1, lengths="", tokens=256)
        with self.assertRaisesRegex(SystemExit, "other settings"):
            speed.report([str(Path(self.folder.name) / x) for x in "ab"])

    def test_meter(self):
        rows = "20.0, 0, 2400, 50, 0x0\\n60.0, 90, 1200, 70, 0x20\\n"
        meter = speed.Meter((sys.executable, "-c", f"import time; print('{rows}', end='', flush=True); time.sleep(20)"))
        start = time.monotonic()
        while len(meter.rows) < 2 and time.monotonic() < start + 10:
            time.sleep(0.02)
        got = meter.between(0, time.monotonic())
        meter.stop()
        self.assertGreater(got.pop("free_mib"), 0)
        self.assertEqual(got, {"watts": 40, "busy": 90, "slowest_mhz": 1200, "hottest": 70, "slowed": True})
        self.assertIsNone(meter.between(0, 1e-9))

    def test_meter_without_some_values(self):
        meter = NoChip()
        meter.rows = [(1.0, speed.number("[N/A]", float), 90.0, None, None, None, 7)]
        self.assertEqual(meter.between(0, 2), {"watts": None, "busy": 90, "slowest_mhz": None, "hottest": None, "slowed": None, "free_mib": 7})

    def test_long_prompts_differ_from_the_start(self):
        a, b = speed.long_prompt(500, 1), speed.long_prompt(500, 2)
        self.assertNotEqual(a.split()[:3], b.split()[:3])
        self.assertEqual(a, speed.long_prompt(500, 1))
        self.assertTrue(500 <= len(a.split()) <= 520)


if __name__ == "__main__":
    unittest.main()
