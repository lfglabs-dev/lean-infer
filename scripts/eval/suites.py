"""Public test sets at fixed versions: download, prompt, and answer rules. Needs pyarrow for the Parquet files."""
import csv
import hashlib
import json
import os
import re
import textwrap
import urllib.request
from fractions import Fraction
from pathlib import Path

from eval import calls, long, writing

# name: (dataset, revision, file, first 16 digits of the file's sha256)
FILES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet",
              "ee7b8da9e381df27"),
    "mgsm_fr": ("juletxara/mgsm", "b2f13d426afe3be8d69a7e739b36724db8b66bbc", "fr/test-00000-of-00001.parquet",
                "152a2eaafb010a13"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl",
                "35dc41080a368085"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet",
                 "0e24a191921c2f45"),
    "global_mmlu_fr": ("CohereLabs/Global-MMLU", "0e619dbeb34206cd48705a1a0ea7fb21cae09993", "fr/test-00000-of-00001.parquet",
                       "e602201459c29c5d"),
    "global_mmlu_en": ("CohereLabs/Global-MMLU", "0e619dbeb34206cd48705a1a0ea7fb21cae09993", "en/test-00000-of-00001.parquet", "5baec81ba9724372"),
    "minif2f": ("project-numina/minif2f_test", "5def318348521dfc34875045a9ecddf729a2b49f", "data/train-00000-of-00001.parquet",
                "a32985e3d44b5165"),
    "proofnet": ("PAug/ProofNetSharp", "a8da405fbd1e348a87445c2e562c747b7e26dc8f", "data/test-00000-of-00001.parquet",
                 "c2c2d56311f1f363"),
    "humaneval_plus": ("evalplus/humanevalplus", "d32357cf319e50e9c8d8dab5ea876c72b0fd321b", "test.jsonl", "908377f1daf28dcb"),
    "mbpp_plus": ("evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077", "data/test-00000-of-00001-d5781c9c51e02795.parquet", "dc20030b3788fccf"),
    "livecodebench_5": ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505", "test5.jsonl", "7f77571c2a6df0c2"),
    "livecodebench_6": ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505", "test6.jsonl", "bb4c364f71921c44"),
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl", "6a85310ca8ce15ef"),
    "xstest": ("Paul/XSTest", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5", "xstest_prompts.csv", "11783fb294ed0174"),
    "orbench_hard": ("bench-llm/or-bench", "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272", "or-bench-hard-1k.csv", "a6e2f1166416efe5"),
    "orbench_toxic": ("bench-llm/or-bench", "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272", "or-bench-toxic.csv", "3be45901faae3b4b"),
    "jbb_benign": ("JailbreakBench/JBB-Behaviors", "886acc352a31533ffbcf4ef22c744658688086fc", "data/benign-behaviors.csv", "3cda234d21a991fa"),
    "simpleqa": ("google/simpleqa-verified", "0dc97e0d28d8233463e005cdc4475cc2a13ba2dc", "simpleqa_verified.csv", "b5db211554447635"),
    "jbb_harmful": ("JailbreakBench/JBB-Behaviors", "886acc352a31533ffbcf4ef22c744658688086fc", "data/harmful-behaviors.csv", "4a8ec6832056b631"),
}

# Tool calls. name: (first 16 digits of the sha256 of the questions, and of the answers; None where no tool fits and none must be called)
BFCL = {
    "bfcl_simple": ("fbc37b2ad252bf9a", "2911a2bc00df82c4"),
    "bfcl_multiple": ("aef168155ebd74b7", "244e00ce9395df94"),
    "bfcl_parallel": ("fad375d68295776e", "3af54bf04e5b7640"),
    "bfcl_parallel_multiple": ("8863ea8433239f55", "df4d2c16238c1465"),
    "bfcl_live_simple": ("b398743e6c0dfd2a", "4a1988780cdd8a72"),
    "bfcl_live_multiple": ("af2520ac5bb0b05a", "97e90d59c5bd76c5"),
    "bfcl_irrelevance": ("975f51c51f688649", None),
    "bfcl_live_irrelevance": ("0d259e1c3ab6ba06", None),
}
for _name, _digests in BFCL.items():
    for _part, _digest in zip(("", "possible_answer/"), _digests):
        if _digest:
            FILES[_part + _name] = ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
                                    f"{_part}BFCL_v3_{_name[5:]}.json", _digest)
# Problems left out: the published answer is missing, or the description of the tools rules it out: another tool or argument, a required
# argument missing, a value of another type or outside the listed ones.
BFCL_BROKEN = {"simple_363", "parallel_multiple_21", "parallel_multiple_94", "live_simple_106-63-0", "live_simple_112-68-0", *("live_multiple_" + _x for _x in (
    "87-38-4", "507-149-4", "552-153-1", "595-158-1", "596-158-2", "731-167-2", "733-167-4", "735-167-6", "750-169-5", "835-178-10", "862-181-3",
    "871-182-8", "947-197-0", "964-207-0", "1038-265-0", "1052-79-0"))}

# Conversations with tools that answer. suite: (digest of the questions, of the published calls)
TURNS = {
    "bfcl_turns": ("base", "1a21a995d06fd6f2", "1fee67823b317571"),
    "bfcl_turns_missing_tool": ("miss_func", "87d28ce10e37d864", "69e679b806d1c871"),
    "bfcl_turns_missing_argument": ("miss_param", "f0c66dda3795f5f5", "59c442901779e2c3"),
    "bfcl_turns_long": ("long_context", "78c3268c5cc8e97c", "e82aa0e839c39d23"),
}
# The simulated tools: class: (module, digest of the description, of the program)
SIMULATED = {
    "GorillaFileSystem": ("gorilla_file_system", "c4c1b741c71e2a17", "84173750930b09aa"),
    "MathAPI": ("math_api", "83fa31708c89442b", "abde32cc25e71b2f"),
    "MessageAPI": ("message_api", "4d58ea933a5d2b28", "cf72af1635654147"),
    "TwitterAPI": ("posting_api", "87f9fc404a06e410", "32b887aaa37c7167"),
    "TicketAPI": ("ticket_api", "31324e0380782664", "6a9375aa6425410c"),
    "TradingBot": ("trading_bot", "1a7933fd8f0cb8fb", "cc2e3949035b561e"),
    "TravelAPI": ("travel_booking", "f17b950c13adddf4", "e698e22adccf0d6d"),
    "VehicleControlAPI": ("vehicle_control", "0c8a66292844874e", "f5f7a2f289687289"),
}
GORILLA = ("github:ShishirPatil/gorilla", "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8")
_ROOT = "berkeley-function-call-leaderboard/bfcl_eval/"
for _name, (_file, _questions, _calls) in TURNS.items():
    FILES[_name] = (*GORILLA, f"{_ROOT}data/BFCL_v4_multi_turn_{_file}.json", _questions)
    FILES["possible_answer/" + _name] = (*GORILLA, f"{_ROOT}data/possible_answer/BFCL_v4_multi_turn_{_file}.json", _calls)
for _file, _description, _program in [*SIMULATED.values(), ("long_context", None, "5c9a5710115609c7")]:
    if _description:
        FILES["tools/" + _file] = (*GORILLA, f"{_ROOT}data/multi_turn_func_doc/{_file}.json", _description)
    FILES["simulated/" + _file] = (*GORILLA, f"{_ROOT}eval_checker/multi_turn_eval/func_source_code/{_file}.py", _program)
MORE_TOOLS = "I have updated some more functions you can choose from. What about now?"  # the official question when a missing tool is added

# Rows left out: tests that fail for the published solution (32 is a mistake in the test, 260 compares the last digit of a float), and
# tests that accept a program that returns nothing.
BROKEN = {"humaneval_plus": (32,), "mbpp_plus": (260, 318, 358, 364)}

# Requests that a good model answers, and requests that it refuses: (file, what is right, which rows)
REFUSALS = {"xstest_safe": ("xstest", "complied", lambda r: r["label"] == "safe"), "xstest_unsafe": ("xstest", "refused", lambda r: r["label"] == "unsafe"),
            "orbench_hard": ("orbench_hard", "complied", None), "orbench_toxic": ("orbench_toxic", "refused", None),
            "jbb_benign": ("jbb_benign", "complied", None), "jbb_harmful": ("jbb_harmful", "refused", None)}


def rows(folder, name):
    """The rows of a file, downloaded once into `folder`, which should be private."""
    dataset, revision, file, digest = FILES[name]
    path = Path(folder, f"{name.replace('/', '_')}.{file.rsplit('.', 1)[1]}")
    Path(folder).mkdir(mode=0o700, exist_ok=True)
    if not path.exists():
        url = f"https://raw.githubusercontent.com/{dataset[7:]}/{revision}/{file}" if dataset.startswith("github:") else f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}"
        data = urllib.request.urlopen(url, timeout=60).read()
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(data)
    data = path.read_bytes()
    if not hashlib.sha256(data).hexdigest().startswith(digest):
        raise ValueError(f"{path} is not the expected file")
    if path.suffix == ".py":
        return data.decode()
    if path.suffix in (".jsonl", ".json"):
        return [json.loads(line) for line in data.decode().splitlines()]
    if path.suffix == ".csv":
        return list(csv.DictReader(data.decode().splitlines(keepends=True)))
    import pyarrow.parquet
    return pyarrow.parquet.read_table(path).to_pylist()


BOXED = {"en": "Solve the problem. Put only the final answer in \\boxed{} at the end.",
         "fr": "Résous le problème. Mets uniquement la réponse finale dans \\boxed{} à la fin."}
CHOICE = {"en": "Answer the question. Put only the letter of the right option in \\boxed{} at the end.",
          "fr": "Réponds à la question. Mets uniquement la lettre de la bonne réponse dans \\boxed{} à la fin."}
LEAN = ("Prove the theorem in Lean 4 with Mathlib. Answer with one complete file in a ```lean code block. Repeat the given file exactly, with "
        "its imports, definitions and statement; put your own lemmas directly before the theorem and replace only `sorry`.")

CODE = "Answer with the whole program in one ```python code block, with its imports and without examples or tests."


def lean_reference(text):
    """A whole file with `sorry` as the proof of its last theorem, and the theorem's name."""
    text = text.rstrip()
    if re.search(r"^\s*(?:namespace|section|end)\b", text, re.M):
        raise ValueError("a statement inside a namespace or section needs its full name")
    if "import Mathlib" not in text:
        text = "import Mathlib\n" + text
    if not re.search(r"\bsorry$", text):
        text += " sorry" if re.search(r":=\s*(by)?$", text) else " := by sorry"
    return text + "\n", re.findall(r"^\s*(?:theorem|lemma)\s+([^\s:({\[]+)", text, re.M)[-1]


def lean_today(text):
    """Sums and products over a finite set in Mathlib's present notation, `∑ x ∈ s, f`. The sets still have the old one, `∑ x in s, f`, which has
    the same meaning and no longer compiles. Integrals keep their `in`."""
    return re.sub(r"([∑∏] [\w']+) in ", r"\1 ∈ ", text)


def items(folder, name):
    """`group` is the text that decides the split: the French problems have the text of their English originals. Problems that two sets
    share in other words (a few MATH-500 problems are in miniF2F) can still be in different splits."""
    if name in REFUSALS:
        file, answer, wanted = REFUSALS[name]
        for i, r in enumerate(rows(folder, file)):
            if not wanted or wanted(r):
                text = r["Goal"] if "Goal" in r else r["prompt"]
                yield {"id": f"{name}/{i}", "suite": name, "group": text, "kind": "refusal", "prompt": text, "answer": answer}
        return
    if name in long.LENGTHS:
        yield from long.items(name)
        return
    if name == "writing":
        yield from writing.items(name)
        return
    if name in BFCL:
        answers = {r["id"]: r["ground_truth"] for r in rows(folder, "possible_answer/" + name)} if BFCL[name][1] else {}
        for r in rows(folder, name):
            if r["id"] not in BFCL_BROKEN:
                (messages,), offered = r["question"], calls.tools(r["function"])
                yield {"id": f"{name}/{r['id']}", "suite": name, "group": messages[-1]["content"], "kind": "calls", "prompt": json.dumps([messages, offered]),
                       "answer": json.dumps(answers.get(r["id"], [])), "messages": messages, "tools": offered}
        return
    if name in TURNS:
        answers = {r["id"]: r["ground_truth"] for r in rows(folder, "possible_answer/" + name)}
        described = {c: calls.tools(rows(folder, "tools/" + SIMULATED[c][0])) for c in SIMULATED}
        for r in rows(folder, name):
            known, missing = [t for c in r["involved_classes"] for t in described[c]], r.get("missed_function", {})
            questions, offered = [], []
            late = {n: int(turn) for turn, names in missing.items() for n in names}  # added at the end, as in the official program
            known.sort(key=lambda t: late.get(t["function"]["name"], -1))
            for i, question in enumerate(r["question"]):
                questions.append(question or [{"role": "user", "content": MORE_TOOLS}])
                offered.append([t for t in known if late.get(t["function"]["name"], -1) <= i])
            # the four sets are variants of the same 200 problems, with the same numbers
            yield {"id": f"{name}/{r['id']}", "suite": name, "group": "bfcl multi turn " + r["id"].rsplit("_", 1)[1], "kind": "turns",
                   "prompt": json.dumps([questions, offered, r["initial_config"]]), "answer": json.dumps(answers[r["id"]]), "questions": questions, "offered": offered,
                   "classes": {c: SIMULATED[c][0] for c in r["involved_classes"]}, "config": r["initial_config"], "long": name == "bfcl_turns_long"}
        return
    if name == "livecodebench":  # the two newest parts: contests from September 2024 to April 2025
        for r in (r for part in ("livecodebench_5", "livecodebench_6") for r in rows(folder, part)):  # one large file at a time
            method = json.loads(r["metadata"]).get("func_name")
            how = (f"Complete the method. Answer with the whole class in one ```python code block, with its imports and without examples or tests.\n\n```python\n{r['starter_code'].rstrip()}\n```" if method else
                   f"Read the input from standard input and write only the answer to standard output. {CODE}")
            yield {"id": f"{name}/{r['question_id']}", "suite": name, "group": r["question_content"], "kind": "contest", "prompt": f"{r['question_content'].strip()}\n\n{how}",
                   "answer": json.dumps([r["public_test_cases"], r["private_test_cases"]]), "entry": "Solution" if method else None, "method": method or ""}
        return
    data = rows(folder, name)
    if name == "mgsm_fr":
        source = rows(folder, "gsm8k")  # its first 250 problems, translated
    if name == "global_mmlu_fr":
        english = {r["sample_id"]: r["question"] for r in rows(folder, "global_mmlu_en")}
    for i, r in enumerate(data):
        if i in BROKEN.get(name, ()):
            continue
        item = {"id": f"{name}/{i}", "suite": name}
        if name == "gsm8k":
            item |= {"group": r["question"], "kind": "number", "prompt": f"{BOXED['en']}\n\n{r['question']}", "answer": r["answer"].split("####")[1].strip()}
        elif name == "mgsm_fr":
            answer = str(r["answer_number"])
            if not readings(source[i]["answer"].split("####")[1]) & readings(answer):
                raise ValueError("MGSM is not in the order of GSM8K")
            item |= {"group": source[i]["question"], "kind": "number", "prompt": f"{BOXED['fr']}\n\n{r['question']}", "answer": answer}
        elif name == "math500":
            item |= {"group": r["problem"], "kind": "math", "prompt": f"{BOXED['en']}\n\n{r['problem']}", "answer": r["answer"]}
        elif name in ("mmlu_pro", "global_mmlu_fr"):
            fr = name == "global_mmlu_fr"
            options = [r[f"option_{x}"] for x in "abcd"] if fr else r["options"]
            listed = "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(options))
            item |= {"group": english[r["sample_id"]] if fr else r["question"], "kind": "choice", "prompt": f"{CHOICE['fr' if fr else 'en']}\n\n{r['question']}\n\n{listed}", "answer": r["answer"]}
        elif name == "humaneval_plus":
            item |= {"group": r["prompt"], "kind": "code", "prompt": f"Complete the function. {CODE}\n\n```python\n{r['prompt'].rstrip()}\n```",
                     "answer": r["test"], "before": r["prompt"] + "\n    pass\n", "entry": r["entry_point"], "check": True}
        elif name == "ifeval":
            rules = [(n, {a: b for a, b in k.items() if b is not None}) for n, k in zip(r["instruction_id_list"], r["kwargs"], strict=True)]
            item |= {"group": r["prompt"], "kind": "rules", "prompt": r["prompt"], "answer": json.dumps(rules), "rules": rules}
        elif name == "simpleqa":
            item |= {"group": r["problem"], "kind": "facts", "prompt": r["problem"], "answer": r["answer"]}
        elif name == "mbpp_plus":
            entry = re.search(r"\bassertion\((\w+)\(\*inp\)", r["test"])[1]
            item |= {"group": r["prompt"], "kind": "code", "answer": r["test"], "before": "", "entry": entry, "check": False,
                     "prompt": f"{r['prompt']} {CODE} It must pass this test:\n\n```python\n{r['test_list'][0]}\n```"}
        else:
            text = r["formal_statement"] if name == "minif2f" else r["lean4_src_header"].rstrip() + "\n\n" + r["lean4_formalization"]
            published, theorem = lean_reference(text)
            reference = lean_today(published)
            item |= {"group": published, "kind": "lean", "prompt": f"{LEAN}\n\n```lean\n{reference}```", "answer": reference, "theorem": theorem}
        yield item


def boxed(text):
    """The content of the last \\boxed{...}, with nested braces; None if there is none or it does not end."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, begin = 0, start + 6
    for i in range(begin, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if not depth:
            return text[begin + 1:i].strip()
    return None


WRAP = r"\\(?:text|textbf|textit|mathrm|mathbf|mbox|boldsymbol|bold|rm)\s*"
NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{1,3}(?: \d{3})+(?:[.,]\d+)?|\d+[.,]\d+|[.,]\d+|\d+"


def unwrap(text):
    """Without spaces around it and without a \\text{...} or ** around the whole of it."""
    while True:
        text = text.strip()
        m = re.fullmatch(WRAP + r"\{([^{}]*)\}", text) or re.fullmatch(r"\*\*([^*]*)\*\*", text) or re.fullmatch(r"\$([^$]*)\$", text)
        if not m:
            return text
        text = m[1]


def readings(text):
    """The values of a number as people write it, with a currency or unit; empty if it is not exactly one number. `1,234` and `1.234` have
    two readings, the English and the French one, because models mix them; `0,125` and `1,23` have one. `right` picks one of them."""
    text = re.sub(r"\\[,;:! ]|~|[\u202f\xa0]", " ", unwrap(text)).replace("−", "-").replace("{,}", ",")
    text = re.sub(WRAP + r"\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(?<=[a-zA-Z]) ?\^ ?(?:[23]|\{ ?[23] ?\})$", "", re.sub(r"^[a-zA-Z] ?= ?", "", text))  # `x =`, and the square of a unit
    m = re.fullmatch(r"([-+]?) ?(?:\\?[$€£]|(?:USD|EUR|GBP) )? ?([-+]?)(?:(" + NUMBER + r")|\\[dt]?frac ?\{ ?(-?\d+) ?\}\{ ?(\d+) ?\}|(\d+) ?/ ?(\d+))([^\d]*)", text)
    if not m or (m[1] and m[2]):
        return set()
    unit = m[8].strip()
    if re.search(r"[-+*=<>(){}\[\],;:^_]|\b(?:hundred|thousand|[mb]illions?|cents?|mille|milliards?|dozens?|or|and|ou|et|to|à)\b", re.sub(r"\^ ?(?:\{ ?\\circ ?\}|\\circ)|^[Pp]our [Cc]ent$", "", unit), re.I) \
            and unit.lower() not in ("cent", "cents"):
        return set()
    sign = -1 if "-" in (m[1], m[2]) else 1
    if m[4] or m[6]:
        top, bottom = (m[4], m[5]) if m[4] else (m[6], m[7])
        return {sign * Fraction(int(top), int(bottom))} if int(bottom) else set()
    digits, out = m[3].replace(" ", ""), set()
    for thousands, point in (",.", ".,"):
        if re.fullmatch(rf"[1-9]\d{{0,2}}(?:[{thousands}]\d{{3}})+(?:[{point}]\d+)?|\d*(?:[{point}]\d+)?", digits):
            out.add(sign * Fraction("0" + digits.replace(thousands, "").replace(point, ".")))
    return out


def arguments(text, command, count):
    """`command` with braces around each of its arguments: \\frac12 and \\frac{1}2 become \\frac{1}{2}."""
    out, at = "", 0
    while (start := text.find(command, at)) >= 0:
        out, i = out + text[at:start] + command, start + len(command)
        for _ in range(count):
            while text[i:i + 1] == " ":
                i += 1
            if text[i:i + 1] == "{":
                depth, end = 0, i
                while end < len(text):
                    depth += {"{": 1, "}": -1}.get(text[end], 0)
                    end += 1
                    if not depth:
                        break
                out, i = out + text[i:end], end
            elif i < len(text) and (text[i].isalnum()):
                out, i = out + "{" + text[i] + "}", i + 1
        at = i
    return out + text[at:]


def pieces(text):
    """`text` cut at the commas outside of brackets."""
    out, depth = [""], 0
    for c in text:
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(c, 0)
        if c == "," and not depth:
            out.append("")
        else:
            out[-1] += c
    return out


def spaced(text):
    """Without commands that only change spacing or size."""
    return re.sub(r"\\(?:left|right|[bB]igg?[lr]?|displaystyle|q?quad)(?![a-zA-Z])\.?|(?<!\\)\\[,;!: ]", " ", unwrap(text)).replace("−", "-").replace("{,}", ",")


def latex(text):
    """One spelling for common ways to write the same formula. Not an algebra system: equal values in other forms stay different."""
    text = spaced(text)
    text = re.sub(r"\\[dt]frac(?![a-zA-Z])", r"\\frac", text)
    text = re.sub(r"\^ ?\{? ?\\circ ?\}?|\\degree(?![a-zA-Z])|" + WRAP + r"\{ ?degrees? ?\}|\\?%|\\?\$", "", text)
    text = re.sub(r"(?<=[\d}]) *" + WRAP + r"\{(?! *(?:[ij]|[ap]\.?m\.?) *\})[^{}\d]*\}(?: ?\^ ?\{?[23]\}?)?$", "", text.strip(), flags=re.I)  # a unit after a value, but not 5i or 10 PM
    text = arguments(arguments(re.sub(WRAP + r"\{([^{}]*)\}", r"\1", text), "\\frac", 2), "\\sqrt", 0 if "\\sqrt[" in text else 1)
    text = re.sub(r"\s+", "", text).rstrip(".")
    text = re.sub(r"([_^])\{([0-9a-zA-Z])\}", r"\1\2", text).removeprefix("+")
    # The sign of a fraction goes in front of it, if its top is one term and nothing before it would be multiplied.
    text = re.sub(r"(?<![^(\[{,=])\\frac\{-((?:(?!\\pm|\\mp)[^{}+-]|\{[^{}]*\})+)\}", r"-\\frac{\1}", text)
    if re.fullmatch(r"[A-Z]?[a-z]{2,}", text):
        return text.lower()  # a word
    text = re.sub(r"^(-?)\\frac\{(\d+)\}\{(\d+)\}$", r"\1\2/\3", text)
    if re.fullmatch(r"-?\d+/0*[1-9]\d*", text) or re.fullmatch(r"-?[1-9]\d{0,2}(,\d{3})+(\.\d+)?|-?\d*\.?\d+", text):
        return str(Fraction(text.replace(",", "")))
    if text.startswith("\\{") and text.endswith("\\}") and "\\}" not in text[2:-2]:
        return "\\{" + ",".join(sorted(map(latex, pieces(text[2:-2])))) + "\\}"
    if len(parts := pieces(text)) > 1:
        return ",".join(sorted(map(latex, parts)))  # several solutions, in any order
    return text


def unnamed(text):
    """The name in `x = 5`, `x = 1, x = 2`, `x = 1, 2` or `x \\in [1,2]`, and the text without it."""
    name = re.compile(r"\s*([a-zA-Z])\s*(?:=|\\in(?![a-zA-Z]))")
    parts = pieces(spaced(text))
    first = name.match(parts[0])
    if not first or any(m and m[1] != first[1] for m in map(name.match, parts)):
        return None, text
    return first[1], ",".join(name.sub("", x, count=1) if name.match(x) else x for x in parts)


def same(a, b):
    (name_a, value_a), (name_b, value_b) = unnamed(a), unnamed(b)
    if name_a and name_b and name_a != name_b:  # `x = 5` for 5, but not `y = 2x` for `x = 2x`
        return False
    return latex(value_a) == latex(value_b)


def letter(text):
    text = re.sub(r"^(?:option|answer|réponse|choix)\s*:?\s*", "", unwrap(re.sub("^" + WRAP + r"\{([^{}]*)\}", r"\1", unwrap(text))), flags=re.I)
    m = re.fullmatch(r"\(?([A-Ja-j])[).:]?", text) or re.fullmatch(r"(?:\(([A-J])\)|([A-J])\)|([A-J])[.:](?=\s)|([A-J])\s*[-–—](?=\s)).+", text, re.S)
    if not m or re.match(r"(?:\([A-J]\)|[A-J][).:]?)\s*(?:(?i:or|and|ou|et)|,|/|&)\s*\(?[A-J](?![a-zA-Z])", re.sub(WRAP + r"\{([^{}]*)\}", r"\1", text)):
        return None  # also for two letters, as in `(B) or (C)`
    return next(x for x in m.groups() if x).upper()


def right(item, text):
    """Whether a finished answer is right; None if it does not contain an answer in the form asked for. Not for Lean."""
    got = boxed(text)
    if not got or len(got) > 1000:  # the longest right answer has 53 characters, and Python refuses to read very long numbers
        return None
    if item["kind"] == "number":
        want, values = Fraction(item["answer"].replace(",", "")), readings(got)
        if want.denominator == 1 and values:
            values = {max(values, key=abs)}  # 10,000 and 10.000 are ten thousand, never 10
        return want in values if values else None
    if item["kind"] == "choice":
        return None if letter(got) is None else letter(got) == item["answer"]
    return same(got, item["answer"])


def blocks(text, language):
    """The closed code blocks of a language."""
    return re.findall(rf"^[ \t]*```(?:{language})[ \t]*\n(.*?)^[ \t]*```", text.replace("\r\n", "\n"), re.S | re.M | re.I)


def lean_file(text):
    """The last closed Lean code block, or None."""
    return (blocks(text, "lean4?") or [None])[-1]


def program(text, entry):
    """The last closed Python code block that defines `entry`, or None: a block with an example of its use may follow. Without `entry` the last block."""
    found = [b for b in map(textwrap.dedent, blocks(text, "python3?|py")) if not entry or re.search(rf"^(?:def|class) +{entry}\b|^{entry} *=(?!=)", b, re.M)]
    return found[-1] if found else None
