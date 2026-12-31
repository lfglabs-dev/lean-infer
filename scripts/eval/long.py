"""Questions about long texts, made up from a number: nothing to download, no license, and no model has seen them in training.

Each text is the log of a warehouse. Question i has the same relevant entries, in the same order, at every length; only the number of other
entries grows, so a difference between two lengths of one model is due to the length. The other entries have the same form as the relevant ones, and
some name crates whose number differs in one digit. Four tasks, in the spirit of RULER (Hsieh et al., https://arxiv.org/abs/2404.06654):

lookup  the weight of a crate that was weighed once
latest  the last weight of a crate that was weighed several times
follow  the weight of the outermost crate, through several crates packed into one another
count   how often a crate was moved: 3 to 12 times, so always giving one number is right in about one case of ten

Even questions are in English, odd ones in French."""
import random

# suite: characters of the log. The name is the length of the prompt in tokens of Mistral 5, about 2.9 characters each; long_64k has only
# about 56,000 so that an answer still fits into a context of 65,536. Other tokenizers can need more: Qwen4's takes about 30% more, and its server a larger
# context (LINFER_MAX_CONTEXT=90112) for long_64k. A server that refuses the length gives `error`, not `wrong`.
LENGTHS = {"long_2k": 5_700, "long_8k": 23_000, "long_32k": 92_000, "long_64k": 160_000}
QUESTIONS = 320
TASKS = ("lookup", "latest", "follow", "count")
PEOPLE = ("Adèle", "Bruno", "Chloé", "Denis", "Elsa", "Farid", "Greta", "Hugo", "Irène", "Jonas", "Karim", "Lena", "Malik", "Nora", "Oscar", "Paula")
FORMS = {
    "en": {"weigh": "{who} weighed crate {a}: {n} kg.", "move": "{who} moved crate {a} to hall {n}.", "pack": "{who} packed crate {a} into crate {b}."},
    "fr": {"weigh": "{who} a pesé la caisse {a} : {n} kg.", "move": "{who} a déplacé la caisse {a} vers le hall {n}.", "pack": "{who} a mis la caisse {a} dans la caisse {b}."},
}
ASK = {
    "en": {"lookup": "How many kilograms did crate {a} weigh?",
           "latest": "Crate {a} was weighed several times. How many kilograms did it weigh the last time?",
           "follow": "Crate {a} was packed into another crate, that one into another, and so on. How many kilograms did the outermost of these crates weigh?",
           "count": "How many times was crate {a} moved to a hall?"},
    "fr": {"lookup": "Combien de kilogrammes pesait la caisse {a} ?",
           "latest": "La caisse {a} a été pesée plusieurs fois. Combien de kilogrammes pesait-elle la dernière fois ?",
           "follow": "La caisse {a} a été mise dans une autre caisse, celle-ci dans une autre, et ainsi de suite. Combien de kilogrammes pesait la plus grande, celle qui contient toutes les autres ?",
           "count": "Combien de fois la caisse {a} a-t-elle été déplacée vers un hall ?"},
}
TELL = {"en": ("Below is the log of a warehouse, in the order of time. Answer the question after it. Put only the final number in \\boxed{} at the end.", "Question: "),
        "fr": ("Voici le journal d'un entrepôt, dans l'ordre du temps. Réponds à la question qui le suit. Mets uniquement le nombre final dans \\boxed{} à la fin.", "Question : ")}


def crate(rng, taken):
    """A number that no other crate of this log has."""
    while (name := f"{rng.choice('BCDFGHKLMNPRSTVX')}{rng.choice('BCDFGHKLMNPRSTVX')}-{rng.randrange(1000, 10000)}") in taken:
        pass
    taken.add(name)
    return name


def similar(rng, name, taken):
    """`name` with another digit in one place."""
    while True:
        at = rng.randrange(3, 7)
        other = name[:at] + rng.choice([d for d in "123456789" if d != name[at]]) + name[at + 1:]
        if other not in taken:
            taken.add(other)
            return other


def entry(rng, kind, a, b=None, n=None):
    return kind, {"who": rng.choice(PEOPLE), "a": a, "b": b, "n": n if n is not None else rng.randrange(1, 30) if kind == "move" else rng.randrange(100, 1000)}


def relevant(rng, task, taken):
    """The crate in question, the entries that decide the answer, in order, and the answer."""
    a = crate(rng, taken)
    if task == "lookup":
        made = [entry(rng, "weigh", a)]
        return a, made, made[0][1]["n"]
    if task == "latest":
        made = [entry(rng, "weigh", a, n=n) for n in rng.sample(range(100, 1000), rng.randrange(3, 7))]
        return a, made, made[-1][1]["n"]
    if task == "count":
        made = [entry(rng, "move", a) for _ in range(rng.randrange(3, 13))]
        return a, made, len(made)
    chain = [a] + [crate(rng, taken) for _ in range(rng.randrange(2, 5))]
    weights = rng.sample(range(100, 1000), len(chain))  # every crate on the way was weighed too
    made = [entry(rng, "weigh", c, n=n) for c, n in zip(chain, weights)] + [entry(rng, "pack", x, y) for x, y in zip(chain, chain[1:])]
    rng.shuffle(made)
    return a, made, weights[-1]


def question(i, length):
    """Question i with a log of about `length` characters: its task, language, prompt and answer."""
    task, lang = TASKS[i // 2 % 4], ("en", "fr")[i % 2]
    rng, taken = random.Random(f"lean-infer long 1 {i}"), set()
    a, needles, answer = relevant(rng, task, taken)
    near = [similar(rng, a, taken) for _ in range(3)]
    needles_at = [rng.random() for _ in needles]
    others = [(rng.random(), entry(rng, "move" if task == "count" else "weigh", c)) for c in near for _ in range(2)]
    form = FORMS[lang]

    def size(e):
        return len(form[e[0]].format(**e[1])) + 1
    room = length - sum(map(size, needles)) - sum(size(e) for _, e in others)
    crates = []
    while room > 0:
        if not crates or rng.random() < 0.3:  # an old crate comes back about twice, as those in question do
            crates.append(crate(rng, taken))
        kind = rng.choice(("weigh", "move", "pack"))
        inner = rng.choice(crates)
        e = entry(rng, kind, inner, crate(rng, taken) if kind == "pack" else None)
        others.append((rng.random(), e))
        room -= size(e)
    log = [e for _, e in sorted([*zip(sorted(needles_at), needles), *others], key=lambda x: x[0])]
    before, asked = TELL[lang]
    text = "\n".join(form[k].format(**e) for k, e in log)
    return task, lang, f"{before}\n\n{text}\n\n{asked}{ASK[lang][task].format(a=a)}", str(answer)


def items(name):
    for i in range(QUESTIONS):
        task, lang, prompt, answer = question(i, LENGTHS[name])
        # the group is the same at every length, so that a question is in the same set at all of them
        yield {"id": f"{name}/{task}-{lang}-{i}", "suite": name, "group": f"long text question {i}", "order": str(i), "kind": "number", "prompt": prompt, "answer": answer}
