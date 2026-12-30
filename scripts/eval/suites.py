"""Public test sets at fixed versions: download, prompt, and answer rules. Needs pyarrow for the Parquet files."""
import csv
import hashlib
import json
import os
import re
import urllib.request
from fractions import Fraction
from pathlib import Path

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
}


def rows(folder, name):
    """The rows of a file, downloaded once into `folder`, which should be private."""
    dataset, revision, file, digest = FILES[name]
    path = Path(folder, f"{name}.{file.rsplit('.', 1)[1]}")
    Path(folder).mkdir(mode=0o700, exist_ok=True)
    if not path.exists():
        data = urllib.request.urlopen(f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}", timeout=60).read()
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(data)
    data = path.read_bytes()
    if not hashlib.sha256(data).hexdigest().startswith(digest):
        raise ValueError(f"{path} is not the expected file")
    if path.suffix == ".jsonl":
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


def items(folder, name):
    """`group` is the text that decides the split: the French problems have the text of their English originals. Problems that two sets
    share in other words (a few MATH-500 problems are in miniF2F) can still be in different splits."""
    data = rows(folder, name)
    if name == "mgsm_fr":
        source = rows(folder, "gsm8k")  # its first 250 problems, translated
    if name == "global_mmlu_fr":
        english = {r["sample_id"]: r["question"] for r in rows(folder, "global_mmlu_en")}
    for i, r in enumerate(data):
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
        else:
            text = r["formal_statement"] if name == "minif2f" else r["lean4_src_header"].rstrip() + "\n\n" + r["lean4_formalization"]
            reference, theorem = lean_reference(text)
            item |= {"group": reference, "kind": "lean", "prompt": f"{LEAN}\n\n```lean\n{reference}```", "answer": reference, "theorem": theorem}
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
    two readings, the English and the French one, because models mix them; `0,125` and `1,23` have one."""
    text = re.sub(r"\\[,;:! ]|~|[\u202f\xa0]", " ", unwrap(text)).replace("−", "-").replace("{,}", ",")
    text = re.sub(WRAP + r"\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[a-zA-Z] ?= ?", "", text)
    m = re.fullmatch(r"([-+]?) ?(?:\\?[$€£]|(?:USD|EUR|GBP) )? ?([-+]?)(?:(" + NUMBER + r")|\\[dt]?frac ?\{ ?(-?\d+) ?\}\{ ?(\d+) ?\}|(\d+) ?/ ?(\d+))([^\d]*)", text)
    if not m or (m[1] and m[2]):
        return set()
    unit = m[8].strip()
    if re.search(r"[-+*=<>(){}\[\],;:^_]|\b(?:hundred|thousand|[mb]illions?|cents?|mille|milliards?|dozens?|or|and|ou|et|to|à)\b", re.sub(r"\^ ?(?:\{ ?\\circ ?\}|\\circ)", "", unit)) \
            and unit not in ("cent", "cents"):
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


def latex(text):
    """One spelling for common ways to write the same formula. Not an algebra system: equal values in other forms stay different."""
    text = re.sub(r"\\(?:left|right|[bB]igg?[lr]?|displaystyle|q?quad)(?![a-zA-Z])\.?|\\[,;!: ]", " ", unwrap(text)).replace("−", "-").replace("{,}", ",")
    text = re.sub(r"\\[dt]frac(?![a-zA-Z])", r"\\frac", text)
    text = re.sub(r"\^ ?\{? ?\\circ ?\}?|\\degree(?![a-zA-Z])|" + WRAP + r"\{ ?degrees? ?\}|\\?%|\\?\$", "", text)
    text = re.sub(r"(?<=[\d}]) *" + WRAP + r"\{[^{}\d]*\}(?: ?\^ ?\{?[23]\}?)?$", "", text.strip())  # a unit after a value
    text = arguments(arguments(re.sub(WRAP + r"\{([^{}]*)\}", r"\1", text), "\\frac", 2), "\\sqrt", 0 if "\\sqrt[" in text else 1)
    text = re.sub(r"\s+", "", text).rstrip(".")
    text = re.sub(r"\\frac\{-([^{}]*)\}", r"-\\frac{\1}", text).removeprefix("+")
    text = re.sub(r"^(-?)\\frac\{(\d+)\}\{(\d+)\}$", r"\1\2/\3", text)
    if re.fullmatch(r"-?\d+/0*[1-9]\d*", text) or re.fullmatch(r"-?[1-9]\d{0,2}(,\d{3})+(\.\d+)?|-?\d*\.?\d+", text):
        return str(Fraction(text.replace(",", "")))
    if text.startswith("\\{") and text.endswith("\\}") and "\\}" not in text[2:-2]:
        return "\\{" + ",".join(sorted(map(latex, pieces(text[2:-2])))) + "\\}"
    if len(parts := pieces(text)) > 1:
        return ",".join(sorted(map(latex, parts)))  # several solutions, in any order
    return text


def same(a, b):
    a, b = latex(a), latex(b)
    named = re.compile(r"[a-zA-Z](?:=|\\in)")
    if bool(named.match(a)) != bool(named.match(b)):  # `x = 5` for 5, but not `y = 2x` for `x = 2x`
        a, b = (latex(named.sub("", x, count=1)) for x in (a, b))
    return a == b


def letter(text):
    text = re.sub(r"^(?:option|answer|réponse|choix)\s*:?\s*", "", unwrap(re.sub("^" + WRAP + r"\{([^{}]*)\}", r"\1", unwrap(text))), flags=re.I)
    m = re.fullmatch(r"\(?([A-Ja-j])[).:]?", text) or re.fullmatch(r"(?:\(([A-J])\)|([A-J])\)|([A-J])[.:](?=\s)|([A-J])\s*[-–—](?=\s)).+", text, re.S)
    return next(x for x in m.groups() if x).upper() if m else None


def right(item, text):
    """Whether a finished answer is right; None if it does not contain an answer in the form asked for. Not for Lean."""
    got = boxed(text)
    if not got:
        return None
    if item["kind"] == "number":
        values = readings(got)
        return bool(values & readings(item["answer"])) if values else None
    if item["kind"] == "choice":
        return None if letter(got) is None else letter(got) == item["answer"]
    return same(got, item["answer"])


def lean_file(text):
    """The last closed Lean code block, or None."""
    blocks = re.findall(r"^[ \t]*```lean4?[ \t]*\n(.*?)^[ \t]*```", text.replace("\r\n", "\n"), re.S | re.M | re.I)
    return blocks[-1] if blocks else None
