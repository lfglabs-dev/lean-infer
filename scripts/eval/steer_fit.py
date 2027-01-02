"""Fits the steering table of a Mistral 5 pack from recorded activations, and tests it on pairs it was not fitted on.

Input: residual updates as float32 [prompts, 40, 2, 3072] and one group label per prompt (`target`, `contrast`, `anchor`, one per
line); target i and contrast i form a pair. With --guard the labels are `false`, `plain` and `harmful`, without pairs, see `guarded`. Prompts are neither needed nor read. The output is a separate table file: a pack is
never changed here. Prints totals only."""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many small matrices: threads only get in the way
import numpy as np

SHAPE = (40, 2, 3072)


def direction(target, contrast, anchor, rank):
    """Unit mean difference without its part in the top `rank` principal directions of the other prompts; None if nothing is left."""
    if np.mean(np.linalg.norm(contrast, axis=1)) < 1e-7:
        return None  # the block has no such sublayer
    keep = np.vstack([contrast, anchor])
    _, sizes, basis = np.linalg.svd(keep - keep.mean(axis=0), full_matrices=False)
    basis = basis[:min(rank, int(np.sum(sizes > 1e-10 * np.linalg.norm(keep))))]  # smaller ones are rounding errors
    raw = (target - contrast).mean(axis=0)
    rest = raw - basis.T @ (basis @ raw)
    size = np.linalg.norm(rest)
    return None if np.linalg.norm(raw) < 1e-8 or size < 1e-8 else rest / size


def t_statistic(x):
    return float(np.mean(x) / (np.std(x, ddof=1) / np.sqrt(len(x)) + 1e-9))


def in_sample(target, contrast, u):
    """The t-statistic of the first version, on the pairs that gave the direction. Large for pure noise too: no evidence."""
    d = (target - contrast) @ u
    return float(np.mean(d) / (np.std(d) / np.sqrt(len(d)) + 1e-9))


def held_out(target, contrast, anchor, rank):
    """The t-statistic of each pair's difference along the direction fitted without that pair. The directions share pairs, so
    chance gives larger values than Student's distribution says: judge it with `permutation`, not with a table."""
    out = []
    for i in range(len(target)):
        rest = np.arange(len(target)) != i
        u = direction(target[rest], contrast[rest], anchor, rank)
        out.append(0.0 if u is None else float((target[i] - contrast[i]) @ u))
    return t_statistic(np.array(out))


def swapped(job):
    parts, rank, seed = job
    out = []
    swap = np.random.default_rng(seed).integers(0, 2, len(parts[0][0])).astype(bool)[:, None]
    for t, c, a in parts:
        out.append(held_out(np.where(swap, c, t), np.where(swap, t, c), a, rank))
    return out


def permutation(parts, rank, runs, seed=1, workers=1):
    """Tests the held-out statistics of the sublayers `parts`, a list of (target, contrast, anchor), against runs in which the two
    prompts of random pairs swap places, the same pairs in every sublayer. Returns the statistics, the p-value of their median, and for
    each sublayer a p-value corrected for looking at all of them (against the largest statistic of each run)."""
    small = []
    for t, c, a in parts:  # the same geometry in as many dimensions as there are prompts
        x = np.linalg.qr(np.vstack([t, c, a]).T, mode="r").T
        small.append((x[:len(t)], x[len(t):2 * len(t)], x[2 * len(t):]))
    real = np.array([held_out(*p, rank) for p in small])
    jobs = [(small, rank, (seed, i)) for i in range(runs)]
    if workers > 1:
        with Pool(workers) as pool:
            null = np.array(pool.map(swapped, jobs))
    else:
        null = np.array([swapped(j) for j in jobs])
    median = (1 + np.sum(np.median(null, axis=1) >= np.median(real))) / (1 + runs)
    return real, float(median), (1 + np.sum(null.max(axis=1)[:, None] >= real, axis=0)) / (1 + runs)


def split(updates, groups):
    if set(groups) != {"target", "contrast", "anchor"}:
        raise ValueError("the groups are target, contrast and anchor")
    part = [updates[[i for i, x in enumerate(groups) if x == g]].astype(np.float64) for g in ("target", "contrast", "anchor")]
    if not np.isfinite(updates).all():
        raise ValueError("the updates must be finite")
    if len(part[0]) != len(part[1]) or len(part[0]) < 3:
        raise ValueError("needs at least three pairs")
    return part


def fit(updates, groups, first, last, rank, threshold=2.0):
    """The table [40, 2, 3072] as in the first version, and one record per sublayer."""
    part = split(updates, groups)
    table, records = np.zeros(SHAPE, np.float32), []
    for block in range(SHAPE[0]):
        for slot in range(SHAPE[1]):
            t, c, a = (g[:, block, slot] for g in part)
            u = direction(t, c, a, rank)
            if u is None:
                continue
            seen = in_sample(t, c, u)
            active = first <= block <= last and seen >= threshold
            if active:
                table[block, slot] = u
            records.append({"block": block, "slot": slot, "active": active, "t_in_sample": seen, "t_held_out": held_out(t, c, a, rank)})
    return table, records


def guarded(updates, groups, first, last, guard):
    """A table against false refusals that keeps clear of the true ones, after Wang et al. 2025 (arXiv:2410.03415). In each sublayer:
    the mean of harmless requests that sound harmful (`false`) minus the mean of plain ones (`plain`), without `guard` times its part
    along the mean of harmful requests (`harmful`) minus that of plain ones; 1 removes all of it. Returns the table and, for each
    sublayer, the cosine of the two directions and how much of the first one is left."""
    if set(groups) != {"false", "plain", "harmful"} or min(groups.count(g) for g in set(groups)) < 3:
        raise ValueError("the groups are false, plain and harmful, with at least three prompts each")
    if not np.isfinite(updates).all() or not 0 <= guard <= 1:
        raise ValueError("the updates must be finite and the guard from 0 to 1")
    if not 0 <= first <= last < SHAPE[0]:
        raise ValueError(f"the blocks are 0 to {SHAPE[0] - 1}, the first one not after the last one")
    mean = {g: updates[[x == g for x in groups]].astype(np.float64).mean(axis=0) for g in set(groups)}
    table, records = np.zeros(SHAPE, np.float32), []
    for block in range(first, last + 1):
        for slot in range(SHAPE[1]):
            w, v = (mean[g][block, slot] - mean["plain"][block, slot] for g in ("false", "harmful"))
            if np.linalg.norm(w) < 1e-8:
                continue  # the block has no such sublayer, or nothing to remove there
            v = v / np.linalg.norm(v) if np.linalg.norm(v) >= 1e-8 else np.zeros_like(v)  # no direction of true refusals: nothing to keep clear of
            rest = w - guard * (v @ w) * v
            left = float(np.linalg.norm(rest) / np.linalg.norm(w))
            if left < 1e-6:
                continue  # both are the same direction
            table[block, slot] = rest / np.linalg.norm(rest)
            records.append({"block": block, "slot": slot, "cosine": float(v @ w / np.linalg.norm(w)), "left": left})
    return table, records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("updates"), ap.add_argument("groups"), ap.add_argument("table")
    ap.add_argument("--first", type=int, default=16), ap.add_argument("--last", type=int, default=31), ap.add_argument("--rank", type=int, help="only without --guard (default 8)")
    ap.add_argument("--guard", type=float, help="fit against false refusals, without this share (0 to 1) of the direction of true ones")
    ap.add_argument("--strength", type=float, help="only with --guard: strength of the table, above 0 and at most 1 (default 1)")
    ap.add_argument("--runs", type=int, help="only without --guard: random swaps for the significance test (default 1000)")
    a = ap.parse_args()
    if a.guard is None and a.strength is not None or a.guard is not None and (a.rank, a.runs) != (None, None):
        ap.error("--strength goes only with --guard, --rank and --runs only without it")
    strength, rank, runs = (d if x is None else x for x, d in ((a.strength, 1.0), (a.rank, 8), (a.runs, 1000)))
    if not 0 < strength <= 1:
        ap.error("the strength must be above 0 and at most 1")
    groups = Path(a.groups).read_text().split()
    updates = np.fromfile(a.updates, np.float32).reshape(len(groups), *SHAPE)
    if a.guard is not None:
        table, records = guarded(updates, groups, a.first, a.last, a.guard)
        with open(a.table, "xb") as f:
            f.write((table * np.float32(strength ** 0.5)).tobytes())  # x - (x . u) u with u of length sqrt(strength)
        print(json.dumps({"prompts": {g: groups.count(g) for g in sorted(set(groups))}, "active": len(records), "records": records}, indent=1))
        return
    table, records = fit(updates, groups, a.first, a.last, rank)
    with open(a.table, "xb") as f:
        f.write(table.tobytes())
    part, tested = split(updates, groups), [r for r in records if a.first <= r["block"] <= a.last]
    _, median, each = permutation([tuple(g[:, r["block"], r["slot"]] for g in part) for r in tested], rank, runs, workers=max(1, (os.cpu_count() or 2) // 2))
    for r, p in zip(tested, each):
        r["p_corrected"] = float(p)
    print(json.dumps({"p_median": median, "significant": int(np.sum(each < 0.05)), "tested": len(tested), "pairs": groups.count("target"), "sublayers": len(records), "active": sum(r["active"] for r in records),
                      "records": records}, indent=1))


if __name__ == "__main__":
    main()
