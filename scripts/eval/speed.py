"""Speed of a running chat server, measured from outside in the same way for every engine, and comparison of such measurements.

  speed.py measure --url http://127.0.0.1:8001 --models NAME[,NAME] --out FILE   # several names of one server take turns
  speed.py report FILE [FILE ...]                                               # every further model against the first

Prompts are fixed or made up from a seed; nothing of them or of the answers is stored. Times are those of the client. A server
may send several tokens at once, so tokens are counted by the server's own `usage`, never by the pieces that arrive."""
import argparse
import hashlib
import http.client
import json
import math
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import stats  # noqa: E402

PROMPTS = (
    "Write a Python module with a binary search tree: insertion, deletion, iteration in order, and a balanced rebuild. Explain each function at length.",
    "Explain step by step, with a full proof, why there are infinitely many primes of the form 4k + 3. Then discuss why the same argument fails for 4k + 1.",
    "Écris une longue nouvelle qui se passe dans un phare breton pendant une tempête, avec des dialogues entre trois personnages.",
    "Write a detailed essay on how container shipping changed port cities in the twentieth century.",
    "Rédige un guide complet pour préparer un déménagement entre deux pays européens, semaine par semaine.",
    "Produce a JSON array with 40 objects that describe invented books. Every object has the keys title, author, year, genre and a summary of two sentences.",
    "Compare B-trees and log-structured merge trees for a storage engine: writes, reads, space, recovery, and when to choose which. Be thorough.",
    "State and prove in Lean 4 with Mathlib several elementary lemmas on divisibility of natural numbers, and comment every step.",
)
WORDS = ("river table quiet signal garden metal window letter winter engine paper mountain silver market bridge morning music "
         "doctor yellow harbor island planet camera forest number animal bottle circle dinner valley").split()
SLOWED = 0x4 | 0x8 | 0x20 | 0x40 | 0x80  # power cap, hardware slowdown, too hot (software, hardware), power brake
FIELDS = "power.draw.instant,utilization.gpu,clocks.sm,temperature.gpu,clocks_event_reasons.active"


def long_prompt(length, seed):
    """About `length` tokens that share no beginning with the prompt of another seed, so that nothing can be reused."""
    rng = random.Random(f"{length} {seed}")
    return " ".join(rng.choice(WORDS) for _ in range(length)) + "\n\nWhich word comes first in this list? Answer in one word."


def fresh(prompt, seed):
    """The prompt after a line that differs from the first word on, so that a server cannot reuse what it read before."""
    rng = random.Random(f"fresh {seed}")
    return " ".join(rng.choice(WORDS) for _ in range(6)) + " (ignore this line)\n\n" + prompt


def ask(url, body, timeout):
    """Seconds to the first piece of the answer and to the last one, and the tokens read, reused and written."""
    data = json.dumps(body | {"stream": True, "stream_options": {"include_usage": True}}).encode()
    first = last = usage = None
    start = time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", data, {"Content-Type": "application/json"}), timeout=timeout) as answer:
        for line in answer:
            now = time.monotonic()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            piece = json.loads(line[5:])
            if "error" in piece:
                raise ValueError("the server reports an error")
            usage = piece.get("usage") or usage
            for choice in piece.get("choices") or ():
                delta = choice.get("delta") or {}
                if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    first, last = first or now, now
        ended = time.monotonic()
    if not usage:
        raise ValueError("no token counts")
    if first is None:  # the only token can be one that the server does not show, such as the start of the reasoning
        if body["max_tokens"] > 1 or usage["completion_tokens"] != 1:
            raise ValueError("no answer")
        first = last = ended
    return {"first": first - start, "last": last - start, "read": usage["prompt_tokens"], "written": usage["completion_tokens"],
            "reused": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0}


class Meter:
    """Readings of the graphics chip five times a second, and the least free memory. Without nvidia-smi there are no chip readings."""

    def __init__(self, command=("nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits", "-lms", "200", "-i", "0")):
        self.rows = []
        try:
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        except OSError:
            self.process = None
            return
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        for line in self.process.stdout:
            fields = [x.strip() for x in line.split(",")]
            if len(fields) == 5:
                self.rows.append((time.monotonic(), *(number(x, float) for x in fields[:4]), number(fields[4], lambda x: int(x, 16)), available()))

    def between(self, start, end):
        rows = [r for r in list(self.rows) if start <= r[0] <= end]
        if not rows:
            return None

        def over(i, how):  # None if the chip does not report this value
            values = [r[i] for r in rows if r[i] is not None]
            return how(values) if values else None
        return {"watts": over(1, statistics.mean), "busy": over(2, max), "slowest_mhz": over(3, min), "hottest": over(4, max),
                "slowed": over(5, lambda xs: any(x & SLOWED for x in xs)), "free_mib": over(6, min)}

    def stop(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.reader.join(5)
            self.process.stdout.close()


def number(text, kind):
    try:
        return kind(text)
    except ValueError:  # such as [N/A]
        return None


def available():
    return next(int(x.split()[1]) // 1024 for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable"))


def held(pids):
    """MiB that these processes hold: as seen by the system, and as seen by the graphics driver. On a chip that shares its memory with
    the processor the two can overlap, so they must not be added."""
    if not pids:
        return None
    own = 0
    for p in set(pids):
        own += next((int(x.split()[1]) // 1024 for x in Path(f"/proc/{p}/status").read_text().splitlines() if x.startswith("VmRSS")), 0)
    try:
        rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        chip = sum(int(m) for p, m in (r.split(",") for r in rows.splitlines() if r.strip()) if int(p) in pids)
    except (OSError, ValueError, subprocess.CalledProcessError):
        chip = None
    return {"process_mib": own, "driver_mib": chip}


def quiet(meter, seconds=2):
    """Whether nobody else uses the chip. None if that cannot be seen. The first wait is for our own last request to leave the readings."""
    time.sleep(seconds)
    start = time.monotonic()
    time.sleep(seconds)
    seen = meter.between(start, time.monotonic())
    return None if seen is None or seen["busy"] is None else seen["busy"] <= 5


def measure(a):
    names, lengths = a.models.split(","), [int(x) for x in a.lengths.split(",") if x]
    if len(set(names)) != len(names) or min(a.runs, a.streams, a.tokens - 63, *lengths, 1) < 1:
        raise SystemExit("names must differ, and there must be at least one run and stream and 64 tokens")
    if a.runs % len(names):
        raise SystemExit("with several names, the number of runs must be a multiple of theirs, so that each goes first equally often")
    pids = [int(p) for p in a.pids.split(",") if p]
    held(pids)  # stops here if one of them does not exist
    file = open(a.out, "x")
    meter = Meter()
    out = {n: {"alone": [[] for _ in PROMPTS], "together": [], "long": {str(x): [] for x in lengths}} for n in names}

    def body(name, prompt, tokens):
        return {"model": name, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0, "reasoning_effort": a.effort}

    def timed(work):
        start = time.monotonic()
        result = work()
        end = time.monotonic()
        return result, end - start, meter.between(start, end)

    def unused(r):  # the first tokens of the chat format are the same in all prompts
        if r["reused"] > 64:
            raise SystemExit("the server reused part of an earlier prompt; with several names of one server use --apart")

    def own(n):
        return names.index(n) if a.apart else ""

    def answered(rs):
        for r in rs:
            unused(r)
            if r["written"] < 64 or r["last"] - r["first"] < 0.05:
                raise SystemExit("an answer has fewer than 64 tokens or came in one piece: it cannot be timed")
        return rs

    def turns(k):  # every model goes first equally often
        return names[k % len(names):] + names[:k % len(names)]

    try:
        calm = quiet(meter)
        if calm is False and not a.shared:
            raise SystemExit("someone else is using the chip; try later, or measure anyway with --shared")
        for n in names:
            ask(a.url, body(n, "Count from 1 to 20.", 32), a.timeout)
        for k in range(a.runs):
            for i, prompt in enumerate(PROMPTS):
                for n in turns(k + i):
                    r, _, chip = timed(lambda: ask(a.url, body(n, fresh(prompt, f"{k} {i} {own(n)}"), a.tokens), a.timeout))
                    out[n]["alone"][i].append(answered([r])[0] | {"chip": chip})
            for x in lengths:
                for n in turns(k):
                    r, _, chip = timed(lambda: ask(a.url, body(n, long_prompt(x, f"{k} {own(n)}"), 1), a.timeout))
                    unused(r)
                    out[n]["long"][str(x)].append(r | {"chip": chip})
            if a.streams > 1:
                for n in turns(k):
                    with ThreadPoolExecutor(a.streams) as pool:
                        rs, seconds, chip = timed(lambda: list(pool.map(lambda j: ask(a.url, body(n, fresh(PROMPTS[j % len(PROMPTS)], f"{k} s{j} {own(n)}"), a.tokens), a.timeout), range(a.streams))))
                    out[n]["together"].append({"seconds": seconds, "each": answered(rs), "chip": chip})
        calm_after = quiet(meter)
    except BaseException:
        file.close()
        Path(a.out).unlink()  # made above, still empty
        raise
    finally:
        meter.stop()
    here = Path(__file__)
    try:
        memory = held(pids)
    except (OSError, ValueError, IndexError):
        memory = None  # the server has ended since; the measurements are still good
    head = {"settings": {"runs": a.runs, "tokens": a.tokens, "streams": a.streams, "lengths": lengths, "effort": a.effort, "code": hashlib.sha256(here.read_bytes()).hexdigest()},
            "label": a.label, "quiet": [calm, calm_after], "memory": memory, "time": time.time()}
    with file:
        json.dump(head | {"models": out}, file)
    report([a.out])


def rate(r):
    """Tokens a second after the first piece. That piece may hold more than one token, which makes the rate of a short answer too high."""
    return (r["written"] - 1) / max(1e-9, r["last"] - r["first"])


def summary(m):
    """The numbers of one model, each a list with one value per run."""
    rows = {"alone, tokens/s": [statistics.mean(rate(p[k]) for p in m["alone"]) for k in range(len(m["alone"][0]))],
            "alone, first piece after ms": [1000 * statistics.median(p[k]["first"] for p in m["alone"]) for k in range(len(m["alone"][0]))]}
    if m["together"]:
        rows["together, tokens/s in all"] = [sum(r["written"] for r in t["each"]) / t["seconds"] for t in m["together"]]
    for x, rs in m["long"].items():
        rows[f"reading {x}, tokens/s"] = [(r["read"] - r["reused"]) / r["first"] for r in rs]
    chips = [[p[k] for p in m["alone"]] for k in range(len(m["alone"][0]))]
    if all(r["chip"] and r["chip"]["watts"] is not None for run in chips for r in run):
        rows["alone, chip watts"] = [statistics.mean(r["chip"]["watts"] for r in run) for run in chips]
        rows["alone, chip joules/token"] = [sum(r["chip"]["watts"] * r["last"] for r in run) / sum(r["written"] for r in run) for run in chips]
    if m["together"] and all(t["chip"] and t["chip"]["watts"] is not None for t in m["together"]):
        rows["together, chip joules/token"] = [t["chip"]["watts"] * t["seconds"] / sum(r["written"] for r in t["each"]) for t in m["together"]]
    return rows


def ratio(a, b):
    """How much faster b writes than a on the same prompts: geometric mean and 95% interval over the prompts, and how many prompts
    count. A prompt whose answers differ by more than a tenth in length in one of the runs is left out: later tokens are slower."""
    kept = [(p, q) for p, q in zip(a["alone"], b["alone"]) if all(abs(x["written"] - y["written"]) <= 0.1 * max(x["written"], y["written"]) for x, y in zip(p, q))]
    if len(kept) < 5:
        return None, len(kept)
    logs = [[[math.log(rate(r)) for r in pair[k]] for pair in kept] for k in (0, 1)]
    low, high = stats.paired_bootstrap(*logs)
    mid = statistics.mean(statistics.mean(y) - statistics.mean(x) for x, y in zip(*logs))
    return tuple(math.exp(x) for x in (mid, low, high)), len(kept)


def report(paths):
    files = [json.loads(Path(p).read_text()) for p in paths]
    if any(f["settings"] != files[0]["settings"] for f in files):
        raise SystemExit("these files were measured with other settings or another version of this script")
    print("settings", json.dumps(files[0]["settings"] | {"code": files[0]["settings"]["code"][:12]}))
    base, base_doubt = None, False
    for f in files:
        for name, m in f["models"].items():
            chips = [r["chip"] for r in [*(r for p in m["alone"] for r in p), *m["together"], *(r for x in m["long"].values() for r in x)] if r["chip"]]
            title = f"{f['label']}: {name}" if f["label"] else name
            print(f"\n{title}\n  least and most tokens in an answer: {min(r['written'] for p in m['alone'] for r in p)}, {max(r['written'] for p in m['alone'] for r in p)}")
            for what, xs in summary(m).items():
                print(f"  {what:32} median {statistics.median(xs):9.2f}   runs {min(xs):.2f} to {max(xs):.2f}")
            known = {k: [c[k] for c in chips if c[k] is not None] for k in ("free_mib", "hottest", "slowed")}
            if known["free_mib"]:
                print(f"  least free memory {min(known['free_mib'])} MiB")
            if known["hottest"]:
                print(f"  hottest {max(known['hottest']):.0f} °C")
            if any(known["slowed"]):
                print(f"  NOTE: slowed by heat or power in {sum(known['slowed'])} of {len(known['slowed'])} measurements")
            if f["memory"]:
                print(f"  held by the server: {f['memory']['process_mib']} MiB (process), {f['memory']['driver_mib']} MiB (driver); these overlap")
            if False in f["quiet"]:
                print("  NOTE: somebody else used the chip before or after")
            elif None in f["quiet"]:
                print("  NOTE: it is not known whether somebody else used the chip")
            doubt = False in f["quiet"] or any(known["slowed"])
            if base is None:
                base, base_doubt = m, doubt
                continue
            times, prompts = ratio(base, m)
            if times is None:
                print(f"  no comparison: only {prompts} prompts got answers of similar length from both models")
            else:
                print("  writes %.3f times as fast as the first model (95%% interval over %d prompts: %.3f to %.3f)" % (times[0], prompts, *times[1:]) + (" - DOUBTFUL, see the notes" if doubt or base_doubt else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    m = sub.add_parser("measure")
    for name in ("url", "models", "out"):
        m.add_argument(f"--{name}", required=True)
    m.add_argument("--runs", type=int, default=4), m.add_argument("--tokens", type=int, default=1024), m.add_argument("--streams", type=int, default=8)
    m.add_argument("--lengths", default="2048,8192"), m.add_argument("--effort", default="low"), m.add_argument("--label", default="")
    m.add_argument("--pids", default="", help="processes of the server, for its memory"), m.add_argument("--timeout", type=int, default=900)
    m.add_argument("--shared", action="store_true", help="measure although others use the chip")
    m.add_argument("--apart", action="store_true", help="give every name its own prompts, if the server reuses text across names")
    r = sub.add_parser("report")
    r.add_argument("files", nargs="+")
    a = p.parse_args()
    try:
        measure(a) if a.do == "measure" else report(a.files)
    except (OSError, ValueError, LookupError, http.client.HTTPException) as e:
        raise SystemExit(f"stopped: {type(e).__name__}: {e}") from None


if __name__ == "__main__":
    main()
