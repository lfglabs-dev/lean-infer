"""Statistics for paired model comparisons: exact McNemar test, Wilson and paired bootstrap intervals, Holm correction,
and a split of items into calibration, validation and held-out sets that depends only on their content."""
import hashlib
import math
import random
import re
import statistics


def wilson(successes, total, z=1.959963984540054):
    """95% interval of a proportion."""
    if not 0 <= successes <= total or not 0 < z < math.inf or total == math.inf:
        raise ValueError("successes must be between 0 and total, z positive")
    if not total:
        return (0.0, 1.0)
    p, d = successes / total, 1 + z * z / total
    mid, half = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (max(0.0, (mid - half) / d), min(1.0, (mid + half) / d))


def mcnemar(only_a, only_b):
    """Two-sided exact p-value from the numbers of items that only one of the two models solved."""
    if only_a < 0 or only_b < 0:
        raise ValueError("counts cannot be negative")
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired_bootstrap(a, b, rounds=10000, seed=1):
    """95% interval of mean(b) - mean(a). `a[i]` and `b[i]` are lists of scores of item i, one per seed; items are resampled,
    not runs, because several runs of one item are not independent."""
    if len(a) != len(b) or not a or not all(a) or not all(b):
        raise ValueError("both models need at least one score for every item")
    if not all(math.isfinite(x) for item in [*a, *b] for x in item):
        raise ValueError("scores must be finite")
    if rounds < 1:
        raise ValueError("rounds must be positive")
    d = [sum(y) / len(y) - sum(x) / len(x) for x, y in zip(a, b)]
    rng, n = random.Random(seed), len(d)
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(rounds))
    return (means[int(0.025 * rounds)], means[min(rounds - 1, int(0.975 * rounds))])


def holm(p):
    """Adjusted p-values for a family of tests, in the order given."""
    if not all(0 <= x <= 1 for x in p):
        raise ValueError("p-values must be between 0 and 1")
    order, out, worst = sorted(range(len(p)), key=p.__getitem__), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = out[i] = max(worst, min(1.0, (len(p) - rank) * p[i]))
    return out


def detectable(total, discordant, power=0.8):
    """Smallest difference in success rate that a paired test at the 5% level finds with this power (normal approximation, Connor
    1987), or None if even a difference on all discordant items is not found."""
    if not 0 < discordant <= 1 or not 1 <= total < math.inf or not 0.5 <= power < 1:
        raise ValueError("discordant is the share of items on which the models differ, total their number, power at least 0.5")
    z = statistics.NormalDist().inv_cdf(power)
    # x = 1.96 sqrt(p/n) + z sqrt((p - x^2)/n), solved for x
    c, q = 1.959963984540054 * math.sqrt(discordant / total), z * z / total
    x = (c + math.sqrt(max(0.0, c * c - (1 + q) * (c * c - q * discordant)))) / (1 + q)
    return x if c <= x <= discordant else None


def normalized(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def split(text, calibration=0.2, validation=0.2):
    """The set of an item. Texts that differ only in case, spaces or punctuation always land in the same set."""
    if calibration < 0 or validation < 0 or not calibration + validation <= 1:
        raise ValueError("the shares must be positive and leave room for the held-out set")
    x = int.from_bytes(hashlib.sha256(b"lean-infer-eval-1\0" + normalized(text).encode()).digest()[:8], "big") / 2**64
    return "calibration" if x < calibration else "validation" if x < calibration + validation else "heldout"


def near_duplicates(a, b, n=8, share=0.5):
    """Indices of texts in `a` that share at least `share` of their word n-grams with one text of `b`. Texts without words match nothing."""
    if not n >= 1 or not 0 < share <= 1:
        raise ValueError("n must be positive, share between 0 and 1")
    def grams(text):
        w = normalized(text).split()
        return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))} if w else set()

    index = {}
    for j, text in enumerate(b):
        for g in grams(text):
            index.setdefault(g, set()).add(j)
    out = []
    for i, text in enumerate(a):
        g, hits = grams(text), {}
        for x in g:
            for j in index.get(x, ()):
                hits[j] = hits.get(j, 0) + 1
        if hits and max(hits.values()) >= share * len(g):
            out.append(i)
    return out
