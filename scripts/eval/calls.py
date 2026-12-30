"""Whether a model calls the right tools with the right arguments: the problems of the Berkeley Function-Calling Leaderboard, version 3
(https://gorilla.cs.berkeley.edu/leaderboard.html, Apache 2.0), as native tool calls. For each argument the set lists the values that are
right; an empty string among them means that the argument may be left out. Unlike the official program, this one takes 5 and 5.0 for
the same number, because JSON does."""
import json
import re

TYPES = {"dict": "object", "float": "number", "tuple": "array"}


def schema(x):
    """The set's description of parameters as JSON Schema."""
    if isinstance(x, list):
        return [schema(v) for v in x]
    if not isinstance(x, dict):
        return x
    if x.get("type") == "any":
        x = {k: v for k, v in x.items() if k != "type"}
    return {k: TYPES.get(v, v) if k == "type" and isinstance(v, str) else schema(v) for k, v in x.items()}


def tool_name(name):
    """Servers accept only these characters."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def tools(functions):
    return [{"type": "function", "function": {"name": tool_name(f["name"]), "description": f["description"], "parameters": schema(f["parameters"])}} for f in functions]


def plain(text):
    return re.sub(r"[ ,./\-_*^]", "", text).lower().replace("'", '"')


def same(value, option):
    """Whether an argument has a value of the set. Case, spaces and some punctuation of strings do not count, as in the official program."""
    if isinstance(value, bool) or isinstance(option, bool):
        return value is option
    if isinstance(value, str) and isinstance(option, str):
        return plain(value) == plain(option)
    if isinstance(value, list) and isinstance(option, list):
        return len(value) == len(option) and all(map(same, value, option))
    if isinstance(value, dict) and isinstance(option, dict):
        return fits(value, option)
    return value == option


def values(options):
    """Without the empty string where it only says that an argument of another type may be left out."""
    if not isinstance(options, list):
        return [options]
    return [o for o in options if o != ""] if any(not isinstance(o, str) for o in options) else options


def fits(arguments, wanted):
    """`wanted`: for each argument the list of right values."""
    return all(k in wanted and any(same(v, o) for o in values(wanted[k])) for k, v in arguments.items()) \
        and all(k in arguments or isinstance(options, list) and "" in options for k, options in wanted.items())


def right(calls, answer, required):
    """`calls`: (name, arguments as JSON text) in any order; `answer`: [{name: wanted}]; `required`: for each name the arguments that may
    not be missing. No answer means that no tool fits and none must be called."""
    left = []
    for name, text in calls:
        try:
            arguments = json.loads(text)
        except (ValueError, RecursionError):
            return False, "broken JSON"
        if not isinstance(arguments, dict):
            return False, "broken JSON"
        left.append((name, arguments))
    if len(left) != len(answer):
        return False, "number of calls"
    for one in answer:
        (name, wanted), = one.items()
        found = next((c for c in left if c[0] == tool_name(name) and set(required[name]) <= set(c[1]) and fits(c[1], wanted)), None)
        if found is None:
            return False, "arguments" if any(c[0] == tool_name(name) for c in left) else "tool"
        left.remove(found)
    return True, None
