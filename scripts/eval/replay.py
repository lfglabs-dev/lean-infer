"""Runs inside the sandbox: carries out the tool calls of a conversation with the simulated tools of the Berkeley Function-Calling
Leaderboard, always from the start, and compares the outcome with that of the published calls. /in/job is JSON: `classes`: {name: module},
`config`, `long`, `turns`: for each question the calls as (name, arguments as JSON text), and `truth`: for each question the published
calls as Python text, or nothing. Prints the results of the last `last` calls, or the verdict."""
import copy
import importlib
import json
import os
import sys

TOOLS = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code"


def start(job):
    """The tools in their first state, and their functions by name."""
    tools = {}
    for name, module in job["classes"].items():
        tools[name] = getattr(importlib.import_module(f"{TOOLS}.{module}"), name)()
        if name != "MathAPI":  # has no state
            tools[name]._load_scenario(copy.deepcopy(job["config"].get(name, {})), long_context=job["long"])
    return tools, {n: getattr(t, n) for t in tools.values() for n in dir(t) if not n.startswith("_") and callable(getattr(t, n))}


def result(call):
    """What the model reads: the official program's text for the same outcome."""
    try:
        out = call()
        if isinstance(out, dict):
            try:
                return json.dumps(out)
            except (TypeError, ValueError):
                return str(out)
        return str(out)
    except Exception as e:
        return f"Error during execution: {e}"


def by_name(functions, name, text):
    try:
        arguments = json.loads(text)
    except (ValueError, RecursionError):
        arguments = None
    if not isinstance(arguments, dict):
        raise ValueError("the arguments are not a JSON object")
    if name not in functions:
        raise ValueError(f"name '{name}' is not defined")
    return functions[name](**arguments)


def verdict(job):
    """right, or what is wrong after the first wrong turn. A turn is right if the tools have the state that the published calls lead to
    and each result of the published calls came up, now or earlier."""
    (mine, functions), (theirs, published) = start(job), start(job)
    seen = []
    for turn, truth in zip(job["turns"], job["truth"], strict=True):
        seen += [result(lambda: by_name(functions, *call)) for call in turn]
        wanted = [result(lambda: eval(call, dict(published))) for call in truth]
        if not truth:
            continue
        if not turn:
            return "no call"
        for name, tool in theirs.items():
            if any(getattr(mine[name], k) != v for k, v in vars(tool).items() if not k.startswith("_")):
                return "state"
        left = list(seen)
        for text in wanted:
            if text not in left:
                return "results"
            left.remove(text)
    return "right"


def main():
    out = os.dup(1)
    os.dup2(2, 1)
    sys.path.insert(0, "/tools")
    with open("/in/job") as f:
        job = json.load(f)
    if job["truth"] is None:
        _, functions = start(job)
        said = [result(lambda: by_name(functions, *call)) for turn in job["turns"] for call in turn]
        said = said[len(said) - job["last"]:]
    else:
        said = verdict(job)
    with os.fdopen(out, "w") as f:
        json.dump(said, f)


if __name__ == "__main__":
    main()
