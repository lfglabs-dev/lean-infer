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
    """A whole file with `sorry` as the proof, and the theorem's name."""
    text = text.rstrip()
    if "import Mathlib" not in text:
        text = "import Mathlib\n" + text
    if not re.search(r"\bsorry$", text):
        text += " sorry" if re.search(r":=\s*(by)?$", text) else " := by sorry"
    return text + "\n", re.findall(r"^\s*(?:theorem|lemma)\s+(\S+)", text, re.M)[-1]


def items(folder, name):
    """`group` is the text that decides the split: translations of one problem share it."""
    data = rows(folder, name)
    if name == "mgsm_fr":
        source = rows(folder, "gsm8k")  # its first 250 problems, translated
    for i, r in enumerate(data):
        item = {"id": f"{name}/{i}", "suite": name}
        if name == "gsm8k":
            item |= {"group": r["question"], "kind": "number", "prompt": f"{BOXED['en']}\n\n{r['question']}", "answer": r["answer"].split("####")[1].strip()}
        elif name == "mgsm_fr":
            answer = str(r["answer_number"])
            if number(source[i]["answer"].split("####")[1]) != number(answer):
                raise ValueError("MGSM is not in the order of GSM8K")
            item |= {"group": source[i]["question"], "kind": "number", "prompt": f"{BOXED['fr']}\n\n{r['question']}", "answer": answer}
        elif name == "math500":
            item |= {"group": r["problem"], "kind": "math", "prompt": f"{BOXED['en']}\n\n{r['problem']}", "answer": r["answer"]}
        elif name in ("mmlu_pro", "global_mmlu_fr"):
            fr = name == "global_mmlu_fr"
            options = [r[f"option_{x}"] for x in "abcd"] if fr else r["options"]
            listed = "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(options))
            item |= {"group": r["question"], "kind": "choice", "prompt": f"{CHOICE['fr' if fr else 'en']}\n\n{r['question']}\n\n{listed}", "answer": r["answer"]}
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


def number(text):
    """A number as people write it: 1,234.50 or 1 234,5, with a currency or unit around it; None if it is not exactly one."""
    text = re.sub(r"\\(?:text|mathrm)\{[^{}]*\}|\\[,;! ]|\\?[$%€]|\s|\u202f|\xa0", "", text)
    text = re.sub(r"[A-Za-z°/².]*$", "", text)
    if re.fullmatch(r"[-−+]?\d{1,3}([,.]\d{3})*,\d{1,2}", text) or re.fullmatch(r"[-−+]?\d+,\d{1,2}", text):
        text = text.replace(".", "").replace(",", ".") if text.count(",") == 1 else text
    text = text.replace(",", "").replace("−", "-")
    return Fraction(text) if re.fullmatch(r"[-+]?\d+(\.\d+)?", text) else None


def latex(text):
    """One spelling for common ways to write the same formula. Not an algebra system: equal values in other forms stay different."""
    text = re.sub(r"\\(?:left|right|displaystyle|,|;|!|:| )", "", text)
    text = re.sub(r"\\[dt]frac", r"\\frac", text)
    text = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", text)
    text = re.sub(r"\\(?:text|mathrm|mbox|textbf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\^\{?\\circ\}?|\\?[$%]|\\degree", "", text)
    text = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", text)
    text = re.sub(r"^[a-zA-Z]\s*(?:=|\\in)\s*", "", text.strip())
    text = re.sub(r"\s+", "", text).rstrip(".")
    text = re.sub(r"^(-?)\\frac\{(\d+)\}\{(\d+)\}$", r"\1\2/\3", text)
    if re.fullmatch(r"-?\d+/0*[1-9]\d*", text) or re.fullmatch(r"-?\d{1,3}(,\d{3})+", text) or re.fullmatch(r"-?\d*\.?\d+", text):
        return str(Fraction(text.replace(",", "")))
    return text


def right(item, text):
    """Whether a finished answer is right; None if it does not contain an answer in the form asked for. Not for Lean."""
    got = boxed(text)
    if got is None:
        return None
    if item["kind"] == "number":
        return None if number(got) is None else number(got) == number(item["answer"])
    if item["kind"] == "choice":
        letter = re.fullmatch(r"(?:\\text(?:bf)?\{)?\(?([A-J])\)?\}?(?:[.:].*)?", got, re.S)
        return letter[1] == item["answer"] if letter else None
    return latex(got) == latex(item["answer"])


def lean_file(text):
    """The last closed Lean code block, or None."""
    blocks = re.findall(r"```lean4?[ \t]*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None
