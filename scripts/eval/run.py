"""Asks one model the same questions with the same settings as every other model, and reports totals.

  run.py ask --url http://127.0.0.1:8000 --model NAME --suites gsm8k,minif2f --set heldout --count 200 --data DIR --out RUN.jsonl
  run.py report RUN.jsonl [OTHER.jsonl]

RUN.jsonl holds the answers and is private: only `report`, which prints totals, is meant to be shown. Every answer ends in one state:
right, wrong, no answer (finished, but not in the form asked for), empty, cut off (token limit), error, or unjudged (the check of a
proof hit a limit). An interrupted run goes on with the same command and --resume. Only `right` counts as solved; the others are listed, so that a cut-off answer is never taken for a wrong or a
refused one. Lean needs --toolchain and --libraries, code needs numpy; both need Linux with systemd, and root or sudo."""
import argparse
import collections
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import code_check, ifeval, lean_check, stats, suites  # noqa: E402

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
    """The answer's text, its token count, the name the server gives itself, and why it ended. ValueError if the reply has another form."""
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        reply = json.load(answer)
    try:
        choice = reply["choices"][0]
        text, tokens, served, end = choice["message"].get("content"), reply["usage"]["completion_tokens"], reply["model"], choice["finish_reason"]
    except (LookupError, TypeError, AttributeError):
        raise ValueError("unexpected reply") from None
    if not isinstance(text, str | None) or type(tokens) is not int or not isinstance(served, str) or end not in ("stop", "length"):
        raise ValueError("unexpected reply")
    return text or "", tokens, served, end


def state(item, text, end, checkers):
    """The state of a reply. A cut-off reply is never scored: the server can return unfinished reasoning as its content."""
    if end != "stop":
        return "cut off", None
    if not text.strip():
        return "empty", None
    if item["kind"] == "rules":
        kept = ifeval.followed(text, item["rules"])
        return ("right" if all(kept) else "wrong"), f"{sum(kept)} of {len(kept)}"
    if item["kind"] == "code":
        program = suites.program(text, item["entry"])
        if program is None:
            return "no answer", None
        how = checkers["code"].check(item, program)
        return ("right" if how == "passed" else "wrong"), how
    if item["kind"] != "lean":
        verdict = suites.right(item, text)
        return ("no answer" if verdict is None else "right" if verdict else "wrong"), None
    file = suites.lean_file(text)
    if file is None:
        return "no answer", None
    result = checkers["lean"].check(item["answer"], item["theorem"], file)
    return ("right" if result.proved else "unjudged" if result.reason in lean_check.UNJUDGED else "wrong"), result.reason


def digest(parts):
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def provable(items, checker):
    """Without the statements that do not compile with this Mathlib: nobody can prove them."""
    out = []
    for item in items:
        try:
            if item["kind"] == "lean":
                checker.check(item["answer"], item["theorem"], "")
            out.append(item)
        except ValueError:
            pass
    return out


def run(a):
    os.umask(0o077)
    chosen = choose(a.data, a.suites.split(","), a.set, a.count, a.seed)
    lean = any(i["kind"] == "lean" for i in chosen)
    checkers = {"lean": lean_check.Checker(a.toolchain, a.libraries.split(",") if a.libraries else ())} if lean else {}
    if any(i["kind"] == "code" for i in chosen):
        checkers["code"] = code_check.Runner()
        if not checkers["code"].ready():
            raise SystemExit("the code tests need numpy, installed system-wide")
    if any(i["kind"] == "rules" for i in chosen):
        ifeval.followed("One. Two.", [(n, {"relation": "at least", "num_sentences": 2, "language": "en"}) for n in
                                      ("length_constraints:number_sentences", "language:response_language")])  # stops here if nltk's data or langdetect is missing
    items = provable(chosen, checkers.get("lean"))
    here = Path(__file__).parent
    head = {"settings": {"model": a.model, "max_tokens": a.max_tokens, "temperature": a.temperature, "seed": a.seed, "reasoning_effort": a.effort},
            "suites": a.suites, "set": a.set, "count": a.count, "parallel": a.parallel, "timeout": a.timeout, "left out": len(chosen) - len(items),
            "ids": digest(i["id"] for i in items), "questions": digest(x for i in items for x in (i["prompt"], i["answer"])),
            "lean": [a.toolchain, a.libraries] if lean else None,
            "code": digest((here / f).read_text() for f in ("run.py", "suites.py", "lean_check.py", "verdict.lean", "code_check.py", "sandbox.py", "ifeval.py")), "url": a.url}
    done = 0
    if a.resume:
        old, lines, whole = load(a.out)
        if old != head or [x["id"] for x in lines] != [i["id"] for i in items[:len(lines)]]:
            raise SystemExit("this file belongs to another run")
        done = len(lines)
        os.truncate(a.out, whole)

    def one(item):
        line, start = {"id": item["id"], "suite": item["suite"], "start": time.time()}, time.monotonic()
        try:
            text, tokens, served, end = ask(a.url, head["settings"] | {"messages": [{"role": "user", "content": item["prompt"]}]}, a.timeout)
        except (OSError, ValueError, http.client.HTTPException) as e:  # refused, timed out, no JSON, or not the expected fields
            return line | {"seconds": time.monotonic() - start, "tokens": 0, "state": "error", "detail": type(e).__name__}
        line |= {"seconds": time.monotonic() - start, "tokens": tokens, "served": served, "text": text}
        line["state"], line["detail"] = state(item, text, end, checkers)
        return line

    with open(a.out, "a" if a.resume else "x") as out, ThreadPoolExecutor(a.parallel) as pool:
        if not a.resume:
            print(json.dumps(head), file=out, flush=True)
        for line in pool.map(one, items[done:]):
            print(json.dumps(line), file=out, flush=True)
    report([a.out])


def load(path):
    """The head, the finished lines, and the length of the file up to the last of them: an interruption can leave half a line."""
    data = Path(path).read_bytes()
    whole = data.rfind(b"\n") + 1
    head, *lines = map(json.loads, data[:whole].splitlines())
    return head, lines, whole


def busy(lines):
    """Seconds during which at least one of these requests was running."""
    total, until = 0.0, 0.0
    for start, end in sorted((x["start"], x["start"] + x["seconds"]) for x in lines):
        total += max(0.0, end - max(start, until))
        until = max(until, end)
    return total


def report(paths):
    """Totals of one run, and for two runs of the same items the paired comparison of each suite, corrected for the number of suites."""
    runs = [load(p)[:2] for p in paths]
    for head, lines in runs:
        if digest(x["id"] for x in lines) != head["ids"]:
            raise SystemExit("a run is not finished")
        served = sorted({x["served"] for x in lines if "served" in x})
        print(json.dumps(head["settings"] | {k: head[k] for k in ("set", "parallel", "left out")} | {"served": served}))
        if len(served) > 1:
            raise SystemExit("more than one model answered")
        for suite in dict.fromkeys(x["suite"] for x in lines):
            mine = [x for x in lines if x["suite"] == suite]
            n = collections.Counter(x["state"] for x in mine)
            low, high = stats.wilson(n["right"], len(mine))
            print(f"  {suite}: {n['right']}/{len(mine)} = {n['right'] / len(mine):.1%} [{low:.1%}, {high:.1%}]",
                  ", ".join(f"{s} {n[s]}" for s in STATES[1:] if n[s]),
                  f"per solved: {sum(x['tokens'] for x in mine) / n['right']:.0f} tokens, {busy(mine) / n['right']:.1f} s of the server" if n["right"] else "")
    if len(runs) == 2:
        (ha, a), (hb, b) = runs
        plain = [{k: v for k, v in h.items() if k not in ("settings", "url")} | {k: v for k, v in h["settings"].items() if k != "model"} for h in (ha, hb)]
        if plain[0] != plain[1]:
            raise SystemExit("the runs differ in more than the model: " + ", ".join(k for k in plain[0] if plain[0][k] != plain[1].get(k)))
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
    q.add_argument("--toolchain"), q.add_argument("--libraries"), q.add_argument("--resume", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("runs", nargs="+")
    a = p.parse_args()
    if a.command == "report" and len(a.runs) > 2:
        p.error("report takes one run or two")
    run(a) if a.command == "ask" else report(a.runs)


if __name__ == "__main__":
    main()
