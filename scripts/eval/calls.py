"""Whether a model calls the right tools with the right arguments: the problems of the Berkeley Function-Calling Leaderboard, version 3
(https://gorilla.cs.berkeley.edu/leaderboard.html, Apache 2.0), as native tool calls. For each argument the set lists the values that are
right; an empty string among them means that the argument may be left out, or be empty if it is a string or a list. Unlike the official
program, this one takes 5 and 5.0 for the same number, because JSON does, and accepts parallel calls in every order."""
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


def same(value, option, kind):
    """Whether an argument has a value of the set. Case, spaces and some punctuation of strings do not count, as in the official program.
    `kind`: the argument's JSON Schema."""
    if value == [] and option == "":
        return kind.get("type", "array") == "array"
    if isinstance(value, bool) or isinstance(option, bool):
        return value is option
    if isinstance(value, str) and isinstance(option, str):
        return plain(value) == plain(option) and (option != "" or kind.get("type", "string") == "string")
    if isinstance(value, list) and isinstance(option, list):
        return len(value) == len(option) and all(same(v, o, kind.get("items", {})) for v, o in zip(value, option))
    if isinstance(value, dict) and isinstance(option, dict):
        return fits(value, option, kind.get("properties", {}))
    return value == option


def fits(arguments, wanted, kinds):
    """`wanted`: for each argument the list of right values."""
    return all(k in wanted and any(same(v, o, kinds.get(k, {})) for o in (wanted[k] if isinstance(wanted[k], list) else [wanted[k]])) for k, v in arguments.items()) \
        and all(k in arguments or isinstance(options, list) and "" in options for k, options in wanted.items())


def right(calls, answer, offered):
    """`calls`: (name, arguments as JSON text) in any order; `answer`: [{name: wanted}]; `offered`: the tools as in the request. No answer
    means that no tool fits and none must be called."""
    made = []
    for name, text in calls:
        try:
            arguments = json.loads(text)
        except (ValueError, RecursionError):
            return False, "broken JSON"
        if not isinstance(arguments, dict):
            return False, "broken JSON"
        made.append((name, arguments))
    if len(made) != len(answer):
        return False, "number of calls"
    wanted = [(tool_name(name), values) for one in answer for name, values in one.items()]
    if sorted(n for n, _ in made) != sorted(n for n, _ in wanted):
        return False, "tool"
    known = {t["function"]["name"]: t["function"]["parameters"] for t in offered}

    def pair(name, arguments, values):
        kinds = known[name].get("properties", {})
        return set(known[name].get("required", [])) <= set(arguments) <= set(kinds) and fits(arguments, values, kinds)

    def match(i, left):
        """Whether the wanted calls from `i` on can be given to different calls in `left`."""
        return i == len(wanted) or any(made[j][0] == wanted[i][0] and pair(*made[j], wanted[i][1]) and match(i + 1, left - {j}) for j in left)
    return (True, None) if match(0, frozenset(range(len(made)))) else (False, "arguments")
