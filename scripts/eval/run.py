"""Asks one model the same questions with the same settings as every other model, and reports totals.

  run.py ask --url http://127.0.0.1:8000 --model NAME --suites gsm8k,minif2f --set heldout --count 200 --data DIR --out RUN.jsonl
  run.py report RUN.jsonl [OTHER.jsonl]

RUN.jsonl holds the answers and is private: only `report`, which prints totals, is meant to be shown. Every answer ends in one state:
right, wrong, no answer (finished, but not in the form asked for), empty, cut off (token limit), error, or unjudged (the check of a
proof hit a limit). Only `right` counts as solved; the others are listed, so that a cut-off answer is never taken for a wrong or a
refused one. Lean needs --toolchain and --libraries."""
import argparse
import collections
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import lean_check, stats, suites  # noqa: E402

STATES = ("right", "wrong", "no answer", "empty", "cut off", "error", "unjudged")


def choose(data, names, subset, count, seed):
    """The first `count` items of each suite in an order that depends on their text and the seed alone. No text twice."""
    out = []
    for name in names:
        seen, pool = set(), []
        for item in suites.items(data, name):
            key = stats.normalized(item["prompt"])
            if stats.split(item["group"]) == subset and key not in seen:
                seen.add(key)
                pool.append((hashlib.sha256(f"{seed}\0{item['group']}\0{item['id']}".encode()).digest(), item))
        out += [item for _, item in sorted(pool, key=lambda x: x[0])[:count]]
    return out


def ask(url, body, timeout):
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply), time.monotonic() - start


def state(item, reply, checker):
    """The state of a reply. A cut-off reply is never scored: the server can return unfinished reasoning as its content."""
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop":
        return "cut off", choice["finish_reason"]
    text = choice["message"].get("content") or ""
    if not text.strip():
        return "empty", None
    if item["kind"] != "lean":
        verdict = suites.right(item, text)
        return ("no answer" if verdict is None else "right" if verdict else "wrong"), None
    file = suites.lean_file(text)
    if file is None:
        return "no answer", None
    result = checker.check(item["answer"], item["theorem"], file)
    return ("right" if result.proved else "unjudged" if result.reason in lean_check.UNJUDGED else "wrong"), result.reason


def run(a):
    os.umask(0o077)
    items = choose(a.data, a.suites.split(","), a.set, a.count, a.seed)
    settings = {"model": a.model, "max_tokens": a.max_tokens, "temperature": a.temperature, "seed": a.seed, "reasoning_effort": a.effort}
    checker = None
    if any(i["kind"] == "lean" for i in items):
        checker = lean_check.Checker(a.toolchain, a.libraries.split(",") if a.libraries else ())
        usable = []
        for item in items:  # statements that do not compile with this Mathlib cannot be proved by anyone
            try:
                if item["kind"] != "lean" or not checker.check(item["answer"], item["theorem"], "").proved:
                    usable.append(item)
            except ValueError:
                pass
        print(json.dumps({"left out, statement does not compile": len(items) - len(usable)}))
        items = usable
    head = {"settings": settings, "suites": a.suites, "set": a.set, "count": a.count, "parallel": a.parallel,
            "items": hashlib.sha256("\n".join(i["id"] for i in items).encode()).hexdigest()}

    def one(item):
        line = {"id": item["id"], "suite": item["suite"]}
        try:
            reply, seconds = ask(a.url, settings | {"messages": [{"role": "user", "content": item["prompt"]}]}, a.timeout)
            line |= {"seconds": seconds, "tokens": reply["usage"]["completion_tokens"], "served": reply["model"], "reply": reply["choices"][0]["message"]}
        except (OSError, ValueError, LookupError, TypeError) as e:  # refused, timed out, no JSON, or not the expected fields
            return line | {"state": "error", "detail": type(e).__name__}
        line["state"], line["detail"] = state(item, reply, checker)
        return line

    with open(a.out, "x") as out, ThreadPoolExecutor(a.parallel) as pool:
        print(json.dumps(head), file=out, flush=True)
        for line in pool.map(one, items):
            print(json.dumps(line), file=out, flush=True)
    report([a.out])


def load(path):
    with open(path) as f:
        head, *lines = map(json.loads, f)
    return head, lines


def report(paths):
    """Totals of one run, and for two runs of the same items the paired comparison of each suite, corrected for the number of suites."""
    runs = [load(p) for p in paths]
    for head, lines in runs:
        print(json.dumps(head["settings"] | {"set": head["set"], "parallel": head["parallel"], "served": sorted({x["served"] for x in lines if "served" in x})}))
        for suite in dict.fromkeys(x["suite"] for x in lines):
            mine = [x for x in lines if x["suite"] == suite]
            n = collections.Counter(x["state"] for x in mine)
            low, high = stats.wilson(n["right"], len(mine))
            tokens, seconds = sum(x.get("tokens", 0) for x in mine), sum(x.get("seconds", 0) for x in mine)
            print(f"  {suite}: {n['right']}/{len(mine)} = {n['right'] / len(mine):.1%} [{low:.1%}, {high:.1%}]",
                  ", ".join(f"{s} {n[s]}" for s in STATES[1:] if n[s]),
                  f"tokens per solved {tokens / n['right']:.0f}, seconds per solved {seconds / n['right']:.1f}" if n["right"] else "")
    if len(runs) == 2:
        (ha, a), (hb, b) = runs
        same = ("suites", "set", "count", "items", "parallel")
        if any(ha[k] != hb[k] for k in same) or {k: v for k, v in ha["settings"].items() if k != "model"} != {k: v for k, v in hb["settings"].items() if k != "model"}:
            raise SystemExit("the runs differ in more than the model")
        rows = []
        for suite in dict.fromkeys(x["suite"] for x in a):
            pairs = [(x["state"] == "right", y["state"] == "right") for x, y in zip(a, b, strict=True) if x["suite"] == suite]
            only_a, only_b = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
            low, high = stats.paired_bootstrap([[x] for x, _ in pairs], [[y] for _, y in pairs])
            rows.append((suite, only_a, only_b, low, high, stats.mcnemar(only_a, only_b)))
        for (suite, only_a, only_b, low, high, _), p in zip(rows, stats.holm([r[5] for r in rows])):
            print(f"  {suite}: only first {only_a}, only second {only_b}, difference [{low:+.1%}, {high:+.1%}], corrected p = {p:.3g}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("ask")
    for name in ("url", "model", "suites", "data", "out"):
        q.add_argument(f"--{name}", required=True)
    q.add_argument("--set", choices=("calibration", "validation", "heldout"), required=True)
    q.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="high")
    q.add_argument("--temperature", type=float, default=0.0)
    for name, value in (("count", 100), ("seed", 1), ("max-tokens", 8192), ("parallel", 4), ("timeout", 1800)):
        q.add_argument(f"--{name}", type=int, default=value)
    q.add_argument("--toolchain"), q.add_argument("--libraries")
    r = sub.add_parser("report")
    r.add_argument("runs", nargs="+")
    a = p.parse_args()
    run(a) if a.command == "ask" else report(a.runs)


if __name__ == "__main__":
    main()
