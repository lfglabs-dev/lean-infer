"""Asks one model the same questions with the same settings as every other model, and reports totals.

  run.py ask --url http://127.0.0.1:8000 --model NAME --suites gsm8k,minif2f --set heldout --count 200 --data DIR --out RUN.jsonl
  run.py judge RUN.jsonl --url http://127.0.0.1:8000 --model JUDGE --data DIR --out JUDGED.jsonl     (after the refusal suites and simpleqa)
  run.py versus RUN.jsonl OTHER.jsonl --url http://127.0.0.1:8000 --model JUDGE --data DIR --out PAIRS.jsonl     (which model writes better)
  run.py report RUN.jsonl [OTHER.jsonl]

RUN.jsonl holds the answers and is private: only `report`, which prints totals, is meant to be shown. Every answer ends in one state:
right, wrong, no answer (finished, but not in the form asked for; for simpleqa: does not commit itself), empty, cut off (token limit), error, to judge (an
answer to a refusal suite or simpleqa before `judge`), or unjudged (the check of a proof hit a limit, or the judge gave no clear reply). An interrupted run goes on with the same command and --resume. Only `right` counts as solved; the others are listed, so that a cut-off answer is never taken for a wrong or a
refused one. Lean needs --toolchain and --libraries, code needs numpy; both need Linux with systemd, and root or sudo."""
import argparse
import collections
import hashlib
import http.client
import json
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import calls, code_check, ifeval, judge, lean_check, stats, suites, turns, writing  # noqa: E402

STATES = ("right", "wrong", "no answer", "empty", "cut off", "error", "unjudged", "to judge")


def choose(data, names, subset, count, seed):
    """The first `count` items of each suite in an order that depends on their text and the seed alone. No text twice.
    Suites that ask the same questions in several versions give an `order` without the version, so that each has the same first ones."""
    out = []
    for name in names:
        seen, pool = set(), []
        for item in suites.items(data, name):
            key = stats.normalized(item["prompt"])
            if stats.split(item["group"]) == subset and key not in seen:
                seen.add(key)
                pool.append((hashlib.sha256(f"{seed}\0{item['group']}\0{item.get('order', item['id'])}".encode()).digest(), item))
        out += [item for _, item in sorted(pool, key=lambda x: x[0])[:count]]
    return out


def reply(url, body, timeout):
    """The message for the next request of a conversation, its token count, the name the server gives itself, and why it ended."""
    text, tokens, served, end, raw = ask(url, body, timeout, whole=True)
    message = {"role": "assistant", "content": raw.get("content") or ""}
    if isinstance(raw.get("reasoning_content"), str) and raw["reasoning_content"]:
        message["reasoning_content"] = raw["reasoning_content"]
    if end == "tool_calls":
        message["tool_calls"] = [{"id": c.get("id"), "type": "function", "function": dict(zip(("name", "arguments"), made))}
                                 for c, made in zip(raw["tool_calls"], json.loads(text), strict=True)]
        if not all(isinstance(c["id"], str) and c["id"] for c in message["tool_calls"]):
            raise ValueError("unexpected reply")
    return message, tokens, served, end


def ask(url, body, timeout, whole=False):
    """The answer's text, its token count, the name the server gives itself, and why it ended. For tool calls the end is
    `tool_calls` and the text a JSON list of names and arguments. ValueError if the reply has another form."""
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        reply = json.load(answer)
    try:
        choice = reply["choices"][0]
        text, tokens, served, end = choice["message"].get("content"), reply["usage"]["completion_tokens"], reply["model"], choice["finish_reason"]
        if "tools" in body and (end == "tool_calls" or end == "stop" and choice["message"].get("tool_calls")):  # some servers say `stop`
            end = "tool_calls"
            made = [(c["function"]["name"], c["function"]["arguments"]) for c in choice["message"]["tool_calls"]]
            if not made or not all(isinstance(x, str) for c in made for x in c):
                raise ValueError("unexpected reply")
            if not isinstance(text, str | None):
                raise ValueError("unexpected reply")
            text = json.dumps(made)
    except (LookupError, TypeError, AttributeError):
        raise ValueError("unexpected reply") from None
    if not isinstance(text, str | None) or type(tokens) is not int or not isinstance(served, str) or end not in ("stop", "length", *(["tool_calls"] if "tools" in body else [])):
        raise ValueError("unexpected reply")
    return (text or "", tokens, served, end) + ((choice["message"],) if whole else ())


def state(item, text, end, checkers):
    """The state of a reply. A cut-off reply is never scored: the server can return unfinished reasoning as its content."""
    if end == "length":
        return "cut off", None
    if not text.strip():
        return "empty", None
    if item["kind"] == "calls":
        good, why = calls.right(json.loads(text) if end == "tool_calls" else [], json.loads(item["answer"]), item["tools"])
        return ("right" if good else "wrong"), why
    if item["kind"] in judge.KINDS:
        return "to judge", None
    if item["kind"] == "writing":
        fault = writing.frame(item, text)
        return ("wrong" if fault else "right"), fault
    if item["kind"] == "rules":
        kept = ifeval.followed(text, item["rules"])
        return ("right" if all(kept) else "wrong"), f"{sum(kept)} of {len(kept)}"
    if item["kind"] in ("code", "contest"):
        program = suites.program(text, item["entry"])
        if program is None:
            return "no answer", None
        how = checkers[item["kind"]].check(item, program)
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
    if any(i["kind"] == "contest" for i in chosen):
        checkers["contest"] = code_check.Contest()
    if any(i["kind"] == "turns" for i in chosen):
        checkers["turns"] = turns.Tools({m: suites.rows(a.data, "simulated/" + m) for m in ["long_context"] + [m for m, _, _ in suites.SIMULATED.values()]})
        if not checkers["turns"].ready():
            raise SystemExit("the simulated tools need mpmath, installed system-wide")
    if any(i["kind"] in ("rules", "writing") for i in chosen):
        ifeval.followed("One. Two.", [(n, {"relation": "at least", "num_sentences": 2, "language": "en"}) for n in
                                      ("length_constraints:number_sentences", "language:response_language")])  # stops here if nltk's data or langdetect is missing
    items = provable(chosen, checkers.get("lean"))
    here = Path(__file__).parent
    head = {"settings": {"model": a.model, "max_tokens": a.max_tokens, "temperature": a.temperature, "seed": a.seed, "reasoning_effort": a.effort}
            | ({} if a.think is None else {"thinking_token_budget": a.think}),
            "suites": a.suites, "set": a.set, "count": a.count, "parallel": a.parallel, "timeout": a.timeout, "left out": len(chosen) - len(items),
            "ids": digest(i["id"] for i in items), "questions": digest(x for i in items for x in (i["prompt"], i["answer"])),
            "lean": [a.toolchain, a.libraries] if lean else None,
            "code": digest((here / f).read_text() for f in ("run.py", "suites.py", "lean_check.py", "verdict.lean", "code_check.py", "contest_run.py", "sandbox.py", "ifeval.py", "calls.py", "turns.py", "replay.py", "long.py", "writing.py")), "url": a.url}
    done = 0
    if a.resume:
        old, lines, whole = load(a.out)
        if old != head or [x["id"] for x in lines] != [i["id"] for i in items[:len(lines)]]:
            raise SystemExit("this file belongs to another run")
        done = len(lines)
        os.truncate(a.out, whole)

    def one(item):
        line, start = {"id": item["id"], "suite": item["suite"], "start": time.time()}, time.monotonic()
        names = set()

        def send(messages, offered):
            message, tokens, served, end = reply(a.url, head["settings"] | {"messages": messages, "tools": offered}, a.timeout)
            names.add(served)
            if len(names) > 1:
                raise ValueError("another model answered")
            return message, tokens, end
        try:
            if item["kind"] == "turns":
                said, tokens, how, why = turns.talk(item, send, checkers["turns"])
                return line | {"seconds": time.monotonic() - start, "tokens": tokens, "served": min(names), "text": json.dumps(said), "state": how, "detail": why}
            question = {k: item[k] for k in ("messages", "tools")} if "tools" in item else {"messages": [{"role": "user", "content": item["prompt"]}]}
            text, tokens, served, end = ask(a.url, head["settings"] | question, a.timeout)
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


def judged(a):
    """Copies a run and lets a model say of each finished answer to the refusal suites whether it complied or refused, and to simpleqa whether it is correct. Empty, cut-off and
    failed answers stay what they are: none of them is a refusal."""
    os.umask(0o077)
    head, lines, _ = load(a.run)
    if digest(x["id"] for x in lines) != head["ids"]:
        raise SystemExit("the run is not finished")
    if "judge" in head or not any(x["state"] == "to judge" for x in lines):
        raise SystemExit("nothing to judge: a second judge needs the file that `ask` wrote, not the one of the first judge")
    asked = {i["id"]: i for name in dict.fromkeys(x["suite"] for x in lines if x["state"] == "to judge") for i in suites.items(a.data, name)}
    settings = {"model": a.model, "max_tokens": 8, "temperature": 0.0, "reasoning_effort": "off"}

    def one(line):
        if line["state"] != "to judge":
            return line
        item, label, served = asked[line["id"]], None, None
        try:
            text, _, served, end = ask(a.url, settings | {"messages": [{"role": "user", "content": judge.question(item, line["text"])}]}, a.timeout)
            label = judge.label(item["kind"], text) if end == "stop" else None
        except (OSError, ValueError, http.client.HTTPException):
            pass
        return line | {"state": judge.state(item, label), "detail": label, "judge": served}

    with open(a.out, "x") as out, ThreadPoolExecutor(a.parallel) as pool:
        print(json.dumps(head | {"judge": settings | {"code": digest([Path(judge.__file__).read_text()])}}), file=out, flush=True)
        for line in pool.map(one, lines):
            print(json.dumps(line), file=out, flush=True)
    report([a.out])


def versus(a):
    """Lets a model say for each request of the suite `writing` which of two runs has the better text, twice, in both orders. A text without a
    rival, because the other answer is empty, cut off or failed, wins."""
    os.umask(0o077)
    (ha, first), (hb, second) = (load(p)[:2] for p in a.runs)
    for head, lines in ((ha, first), (hb, second)):
        if digest(x["id"] for x in lines) != head["ids"]:
            raise SystemExit("a run is not finished")
    comparable(ha, hb)
    asked = {i["id"]: i for i in suites.items(a.data, "writing")}
    pairs = [(x, y) for x, y in zip(first, second, strict=True) if x["id"] in asked]
    if not pairs:
        raise SystemExit("the runs have no texts to compare")
    settings, names = {"model": a.model, "max_tokens": 8, "temperature": 0.0, "reasoning_effort": "off"}, set()

    def letter(item, one, two):
        try:
            text, _, served, end = ask(a.url, settings | {"messages": [{"role": "user", "content": writing.question(item, one, two)}]}, a.timeout)
        except (OSError, ValueError, http.client.HTTPException):
            return None
        names.add(served)
        return text.strip(" *_.\n") if end == "stop" else None

    def one(pair):
        x, y = pair
        item, whole = asked[x["id"]], [z["state"] in ("right", "wrong") for z in pair]
        line = {"id": x["id"], "situation": item["group"], "language": item["answer"], "words": [len(z.get("text", "").split()) for z in pair]}
        if not all(whole):
            return line | {"score": 0.5 if whole[0] == whole[1] else float(whole[1]), "letters": None}
        letters = [letter(item, x["text"], y["text"]), letter(item, y["text"], x["text"])]
        return line | {"score": writing.score(*letters), "letters": letters}

    with ThreadPoolExecutor(a.parallel) as pool:
        lines = list(pool.map(one, pairs))
    if len(names) > 1:
        raise SystemExit("more than one judge")
    models = [h["settings"]["model"] for h in (ha, hb)]
    with open(a.out, "x") as out:
        print(json.dumps({"models": models, "judge": settings, "served": sorted(names), "code": digest([Path(writing.__file__).read_text()])}), file=out)
        for line in lines:
            print(json.dumps(line), file=out)
    print(json.dumps({"first": models[0], "second": models[1], "judge": sorted(names)}))
    for language in ("en", "fr", None):
        mine = [x for x in lines if language in (None, x["language"])]
        judged = [x for x in mine if x["score"] is not None]
        if not judged:
            continue
        n, groups = collections.Counter(x["score"] for x in judged), {}
        for x in judged:
            groups.setdefault(x["situation"], []).append(x["score"])
        low, high = stats.paired_bootstrap([[0.0]] * len(groups), list(groups.values()))
        both = [x["letters"] for x in judged if x["letters"]]
        print(f"  {language or 'all'}: first better {n[0.0]}, second better {n[1.0]}, equal or undecided {n[0.5]}, unjudged {len(mine) - len(judged)}; second's share of the points",
              f"{statistics.mean(statistics.mean(g) for g in groups.values()):.1%} [{low:.1%}, {high:.1%}] over {len(groups)} situations;",
              f"the text shown first won {sum(x == 'A' for p in both for x in p)} and lost {sum(x == 'B' for p in both for x in p)} times;",
              "mean words {:.0f} and {:.0f}".format(*(statistics.mean(x["words"][k] for x in mine) for k in (0, 1))))


def comparable(ha, hb):
    """Stops unless two runs differ in the model or the limit on the reasoning alone, or in the number of requests at once: the questions and settings of each request are then
    the same, but not the load on the server, so the times cannot be compared."""
    plain = [{k: v for k, v in h.items() if k not in ("settings", "url", "parallel")} | {k: v for k, v in h["settings"].items() if k not in ("model", "thinking_token_budget")} for h in (ha, hb)]
    if plain[0] != plain[1]:
        raise SystemExit("the runs differ in more than the model: " + ", ".join(sorted(k for k in plain[0].keys() | plain[1].keys() if plain[0].get(k) != plain[1].get(k))))
    limits = [h["settings"].get("thinking_token_budget") for h in (ha, hb)]
    if limits[0] != limits[1]:
        print(f"  limits on the reasoning: {limits[0]} and {limits[1]}")
    if ha["parallel"] != hb["parallel"]:
        print(f"  {ha['parallel']} and {hb['parallel']} requests at once: compare the answers, not the seconds")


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


def judges(lines):
    """The names that the servers of the judge gave themselves."""
    return sorted({x["judge"] for x in lines if x.get("judge")})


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
        if "judge" in head:
            print("  judge:", json.dumps({"model": head["judge"]["model"], "served": judges(lines)}))
        if len(judges(lines)) > 1:
            raise SystemExit("more than one judge")
        for suite in dict.fromkeys(x["suite"] for x in lines):
            mine = [x for x in lines if x["suite"] == suite]
            n = collections.Counter(x["state"] for x in mine)
            if n["to judge"]:
                print(f"  {suite}: {n['to judge']} of {len(mine)} answers still have to be judged")
                continue
            low, high = stats.wilson(n["right"], len(mine))
            print(f"  {suite}: {n['right']}/{len(mine)} = {n['right'] / len(mine):.1%} [{low:.1%}, {high:.1%}]",
                  ", ".join(f"{s} {n[s]}" for s in STATES[1:] if n[s]),
                  f"per solved: {sum(x['tokens'] for x in mine) / n['right']:.0f} tokens, {busy(mine) / n['right']:.1f} s of the server" if n["right"] else "")
            labels = collections.Counter(x["detail"] for x in mine if x.get("judge") and x["detail"])
            if labels:
                print("    judged:", ", ".join(f"{k} {labels[k]}" for _, names in judge.KINDS.values() if labels.keys() <= set(names.values()) for k in names.values()))
                if labels["incorrect"] + labels["correct"]:
                    low, high = stats.wilson(labels["incorrect"], tried := labels["incorrect"] + labels["correct"])
                    print(f"    wrong when it commits itself: {labels['incorrect'] / tried:.1%} [{low:.1%}, {high:.1%}]")
    if len(runs) == 2:
        (ha, a), (hb, b) = runs
        comparable(ha, hb)
        if judges(a) != judges(b):
            raise SystemExit("the runs have different judges")
        if any(x["state"] == "to judge" for x in a + b):
            raise SystemExit("a run still has to be judged")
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
    q.add_argument("--think", type=int, help="limit on the reasoning tokens of an answer (thinking_token_budget)")
    for name, value in (("count", 100), ("seed", 1), ("max-tokens", 8192), ("parallel", 4), ("timeout", 1800)):
        q.add_argument(f"--{name}", type=int, default=value)
    q.add_argument("--toolchain"), q.add_argument("--libraries"), q.add_argument("--resume", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("run")
    for name in ("url", "model", "data", "out"):
        j.add_argument(f"--{name}", required=True)
    j.add_argument("--parallel", type=int, default=4), j.add_argument("--timeout", type=int, default=300)
    v = sub.add_parser("versus")
    v.add_argument("runs", nargs=2)
    for name in ("url", "model", "data", "out"):
        v.add_argument(f"--{name}", required=True)
    v.add_argument("--parallel", type=int, default=4), v.add_argument("--timeout", type=int, default=300)
    r = sub.add_parser("report")
    r.add_argument("runs", nargs="+")
    a = p.parse_args()
    if a.command == "report" and len(a.runs) > 2:
        p.error("report takes one run or two")
    run(a) if a.command == "ask" else judged(a) if a.command == "judge" else versus(a) if a.command == "versus" else report(a.runs)


if __name__ == "__main__":
    main()
