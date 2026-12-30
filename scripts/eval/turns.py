"""Conversations of several questions with tools that answer: the multi-turn problems of the Berkeley Function-Calling Leaderboard, version 4
(Apache 2.0). The tools are the leaderboard's own simulations, for example of a file system or a travel agency. The rules are the
official ones, except that arguments which are not a JSON object give the model an error to read, where the official program ends the turn."""
import json
import os
import tempfile
from pathlib import Path

from eval.sandbox import Sandbox, put

STEPS = 21  # replies with calls to one question, after which the official program gives up


class Tools(Sandbox):
    def __init__(self, sources, seconds=60, memory="2G"):
        """`sources`: {module: Python text} of the simulations."""
        self.sources = tempfile.TemporaryDirectory()
        folder = Path(self.sources.name)
        folder.chmod(0o755)
        for part in ("bfcl_eval", "eval_checker", "multi_turn_eval", "func_source_code"):
            folder = folder / part
            folder.mkdir()
            folder.chmod(0o755)
        for name, text in sources.items():
            put(folder, f"{name}.py", text.encode())
        super().__init__({"/tools": self.sources.name}, {"PYTHONHASHSEED": "0"}, seconds, memory, 1 << 23)

    def replay(self, item, turns, last=0, truth=None):
        """(ok, the results or the verdict), or (how the sandbox ended, None): a call can take forever or all memory, or say too much."""
        job = {k: item[k] for k in ("classes", "config", "long")} | {"turns": turns, "last": last, "truth": truth}
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            put(tmp, "job", json.dumps(job).encode())
            put(tmp, "replay.py", Path(__file__).with_name("replay.py").read_bytes())
            how, out = self.run(tmp, "python3 -s -P -B /in/replay.py 2>/dev/null")  # -I would ignore PYTHONHASHSEED
        if how == "ok" and len(out) > self.limit:
            how = "too much output"
        return how, json.loads(out) if how == "ok" else None

    def ready(self):
        """Whether the simulations can run: one of them needs mpmath."""
        item = {"classes": {"MathAPI": "math_api"}, "config": {}, "long": False}
        return self.replay(item, [[["add", '{"a": 1, "b": 2}']]], 1) == ("ok", ['{"result": 3}'])


def talk(item, send, tools):
    """Asks the questions one after the other and carries out the calls. `send`: (messages, offered tools) to (message, tokens, end).
    Returns the conversation, the tokens of all replies, the state and its reason."""
    messages, turns, tokens = [], [], 0
    for question, offered in zip(item["questions"], item["offered"], strict=True):
        messages += question
        turns.append([])
        for _ in range(STEPS):
            message, n, end = send(messages, offered)
            tokens += n
            messages = messages + [message]
            if end == "length":
                return messages, tokens, "cut off", None
            if end != "tool_calls":
                break
            calls = message["tool_calls"]
            turns[-1] += [[c["function"]["name"], c["function"]["arguments"]] for c in calls]
            how, results = tools.replay(item, turns, len(calls))
            if how != "ok":
                return messages, tokens, "wrong", f"a tool ended with {how}"
            messages = messages + [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": r} for c, r in zip(calls, results, strict=True)]
        else:
            return messages, tokens, "wrong", "too many steps"
    how, verdict = tools.replay(item, turns, truth=json.loads(item["answer"]))
    if how != "ok":
        return messages, tokens, "wrong", f"a tool ended with {how}"
    return messages, tokens, *(("right", None) if verdict == "right" else ("wrong", verdict))
