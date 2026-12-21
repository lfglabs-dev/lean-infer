#!/usr/bin/env python3
"""Compute or verify the single transitive closure SHA-256 digest over LeanInfer/Spec.lean.

Walks every `import LeanInfer.*` edge transitively from `LeanInfer/Spec.lean`, hashes each
file deterministically in sorted canonical path order, and combines them into a single
closure digest pinned in `spec-pins.sha256` (adopting aurora-silicon/vane trust-cage practice).
"""
import argparse
import hashlib
import pathlib
import re
import sys

IMPORT_RE = re.compile(r"^\s*import\s+(LeanInfer(?:\.[A-Za-z0-9_']+)+)\s*$")


def mod_to_path(root: pathlib.Path, mod: str) -> pathlib.Path:
    return root / (mod.replace(".", "/") + ".lean")


def collect_closure(root: pathlib.Path, entry: pathlib.Path) -> list[pathlib.Path]:
    visited: set[pathlib.Path] = set()
    stack = [entry.resolve()]
    root_res = root.resolve()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        if not cur.is_file():
            raise FileNotFoundError(f"Missing imported spec module: {cur}")
        visited.add(cur)
        for line in cur.read_text(encoding="utf-8").splitlines():
            m = IMPORT_RE.match(line)
            if m:
                dep = mod_to_path(root_res, m.group(1)).resolve()
                if dep not in visited:
                    stack.append(dep)
    return sorted(visited, key=lambda p: p.relative_to(root_res).as_posix())


def compute_pins(root: pathlib.Path) -> tuple[list[tuple[str, str]], str]:
    root_res = root.resolve()
    files = collect_closure(root_res, root_res / "LeanInfer" / "Spec.lean")
    rows: list[tuple[str, str]] = []
    closure = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root_res).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append((rel, digest))
        closure.update(f"{digest}  {rel}\n".encode("utf-8"))
    return rows, closure.hexdigest()


def format_pins(rows: list[tuple[str, str]], closure_hex: str) -> str:
    lines = [
        "# LeanInfer/Spec.lean transitive closure SHA-256 pins (auto-checked in CI)",
        f"# SPEC_CLOSURE_SHA256={closure_hex}",
    ]
    for rel, digest in rows:
        lines.append(f"{digest}  {rel}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--pins", default="spec-pins.sha256")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    root = pathlib.Path(args.repo_root).resolve()
    pins_path = root / args.pins
    rows, closure_hex = compute_pins(root)
    expected = format_pins(rows, closure_hex)

    if args.write:
        pins_path.write_text(expected, encoding="utf-8")
        print(f"[spec-closure] wrote {pins_path.name} ({len(rows)} files, closure={closure_hex})")
        return 0

    if not pins_path.is_file():
        print(f"[spec-closure] FAIL: missing {pins_path}", file=sys.stderr)
        return 1
    actual = pins_path.read_text(encoding="utf-8")
    if actual != expected:
        print(f"[spec-closure] FAIL: {pins_path.name} mismatch (actual closure={closure_hex})", file=sys.stderr)
        return 1
    print(f"[spec-closure] PASS ({len(rows)} files, SPEC_CLOSURE_SHA256={closure_hex})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
