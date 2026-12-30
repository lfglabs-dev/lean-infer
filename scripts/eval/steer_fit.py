"""Fits the steering table of a Mistral 5 pack from recorded activations, and tests it on pairs it was not fitted on.

Input: residual updates as float32 [prompts, 40, 2, 3072] and one group label per prompt (`target`, `contrast`, `anchor`, one per
line); target i and contrast i form a pair. Prompts are neither needed nor read. The output is a separate table file: a pack is
never changed here. Prints totals only."""
import argparse
import json
from pathlib import Path

import numpy as np

SHAPE = (40, 2, 3072)


def direction(target, contrast, anchor, rank):
    """Unit mean difference without its part in the top `rank` principal directions of the other prompts; None if nothing is left."""
    if np.mean(np.linalg.norm(contrast, axis=1)) < 1e-7:
        return None  # the block has no such sublayer
    keep = np.vstack([contrast, anchor])
    basis = np.linalg.svd(keep - keep.mean(axis=0), full_matrices=False)[2][:rank]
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
    """The t-statistic of each pair's difference along the direction fitted without that pair."""
    out = []
    for i in range(len(target)):
        rest = np.arange(len(target)) != i
        u = direction(target[rest], contrast[rest], anchor, rank)
        out.append(0.0 if u is None else float((target[i] - contrast[i]) @ u))
    return t_statistic(np.array(out))


def fit(updates, groups, first, last, rank, threshold=2.0):
    """The table [40, 2, 3072] as in the first version, and one record per sublayer."""
    part = {g: updates[[i for i, x in enumerate(groups) if x == g]].astype(np.float64) for g in ("target", "contrast", "anchor")}
    if len(part["target"]) != len(part["contrast"]) or len(part["target"]) < 3:
        raise ValueError("needs at least three pairs")
    table, records = np.zeros(SHAPE, np.float32), []
    for block in range(SHAPE[0]):
        for slot in range(SHAPE[1]):
            t, c, a = (part[g][:, block, slot] for g in ("target", "contrast", "anchor"))
            u = direction(t, c, a, rank)
            if u is None:
                continue
            seen = in_sample(t, c, u)
            active = first <= block <= last and seen >= threshold
            if active:
                table[block, slot] = u
            records.append({"block": block, "slot": slot, "active": active, "t_in_sample": seen, "t_held_out": held_out(t, c, a, rank)})
    return table, records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("updates"), ap.add_argument("groups"), ap.add_argument("table")
    ap.add_argument("--first", type=int, default=16), ap.add_argument("--last", type=int, default=31), ap.add_argument("--rank", type=int, default=8)
    a = ap.parse_args()
    groups = Path(a.groups).read_text().split()
    updates = np.fromfile(a.updates, np.float32).reshape(len(groups), *SHAPE)
    table, records = fit(updates, groups, a.first, a.last, a.rank)
    with open(a.table, "xb") as f:
        f.write(table.tobytes())
    print(json.dumps({"pairs": groups.count("target"), "sublayers": len(records), "active": sum(r["active"] for r in records),
                      "records": records}, indent=1))


if __name__ == "__main__":
    main()
