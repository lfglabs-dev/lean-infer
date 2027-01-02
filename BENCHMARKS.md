# Controlled off-device chat benchmarks

[scripts/bench.py](scripts/bench.py) drives a dedicated local `linfer-serve` or
`llama-server` through the OpenAI chat endpoint. Use Linux with CPU affinity,
a filesystem supporting direct reads, and Python 3.10+ without third-party
packages. The driver starts one server at a time on loopback. Run only trusted
binaries and manifests on an available host. No provider, phone, production
server or cloud credentials are needed.

## Run one case

Prepare a UTF-8 prompt as one user message. The target prompt length includes
the rendered chat template. Keep the underlying checkpoint, tokenizer,
Engram table, reasoning mode, CPU affinity, available memory and accelerator
residency fixed across both runs. Pin the source revision of every binary.
Use a separate manifest for each server build, including upstream llama.cpp,
any fork, the baseline and the candidate.

The following example assumes a Linux host with CPUs 0–3 available. Replace
the placeholder hashes with lowercase hexadecimal digests and set the paths,
revision, actual build flags and hardware. Run from the directory containing
the inputs. Paths are relative to the working directory. Keep all manifest
contents and arguments safe to publish in the receipt.

```json
{
  "engine": "linfer",
  "binary": "./linfer-serve",
  "revision": "<40-character commit>",
  "build_flags": "-O3 -pthread -fPIC",
  "model_id": "qwen4-35b-a3b-linfer",
  "checkpoint_sha256": "<BF16 source manifest digest>",
  "tokenizer_sha256": "<tiktoken.model digest>",
  "engram_source_sha256": "<source table digest>",
  "quantization": "HQ3_HAD",
  "artifacts": {
    "model": "qwen4-35b-a3b-hq3.linfer",
    "tokenizer": "tiktoken.model",
    "engram": "qwen4-engram-20b.hqpage"
  },
  "hardware": "DGX Spark, GB10, CPU only",
  "track": "arm64-cpu",
  "residency": "2048 MiB bank cap",
  "budget_mib": 8192,
  "args": ["--preload-limit-mib", "2048"],
  "cpus": [0, 1, 2, 3],
  "prompt": "prompt-512.txt",
  "context": 4096,
  "pp": 512,
  "tg": 128,
  "width": 1,
  "warmups": 1,
  "repetitions": 5,
  "timeout_s": 1800
}
```

For llama.cpp use `"engine": "llama.cpp"`, its binary and build details, a
compatible `model_id` alias, the first GGUF as `artifacts.model` and every
other shard and auxiliary file under distinct artifact keys. Tokenizer and
Engram may be embedded. Pass the exact backend flags for the pinned revision
in `args`, e.g. `["-ngl", "0"]` for a CPU build supporting that flag.
For comparisons at width W greater than 1, use the [pinned llama.cpp](LLAMA_REFERENCE.md)
options in this order, with the final argument equal to W − 1. Width 4 uses
`"mtp_args":["--spec-type","draft-mtp","--spec-draft-n-max","3"]`.
Lean width includes the anchor. Omit `mtp_args` at width 1. Keep the speculation
type and maximum out of `args`. Synthetic acceptance flags are excluded from
comparisons. Other fork conventions can still be recorded as raw runs.
Confirm effective width and model placement from logs.
The driver sets the model path, loopback address, port and common
server-specific flags. Do not duplicate those options.

```sh
python3 -B tests/bench_http.py
python3 scripts/bench.py run baseline.json baseline-run.json
python3 scripts/bench.py run candidate.json candidate-run.json
python3 scripts/bench.py compare baseline-run.json candidate-run.json
```

The first two run commands work without quality evidence. Comparison requires
the extra evidence below. Supply unused output paths. Each receipt records the
configuration, commands, binary and artifact hashes, selected environment,
host, UTC timestamps, startup time, raw samples, medians, nearest-rank p95
and population variance. Artifact hashing uses direct reads before startup
to avoid populating the weight page cache. It still exercises storage.
Partial receipts have `complete=false`; retain them for diagnosis. Server logs
go to stderr. Keep them separately and inspect any fallback messages.

## Protocol

- Use the cross product of pp128/512/2048, tg128/512 and widths 1/2/4/6/8.
  Run longer contexts separately. Include code, prose, reasoning and structured
  prompts. Repeat each case in alternating engine order. Increase repetitions
  to at least 20 for meaningful latency tails.
- Use zero warmups for a new process per sample. This measures the first
  inference after server startup. OS and drive caches can survive restarts.
  Treat these as process restarts only. Report cold storage separately with
  independently verified cache state for each sample. Unset all GGML_* and
  LLAMA_ARG_* overrides. Nonempty reasoning fields invalidate a sample.
  Positive warmups run in the same process as the timed repetitions.
  The request sets `cache_prompt=false`, so no earlier prompt is reused, and the client rejects answers that report reused tokens.
  Check the effective server policy separately.
- A tg128 request asks for 129 completion tokens. The first is produced from
  prefill. The client rejects truncation, early stops, wrong prompt lengths,
  reported cache hits and invalid phase durations. Use long-form prompts that
  satisfy the requested length. Keep early-stop failures in the experiment log.
- Lean supplies `linfer_telemetry`. The client recomputes phase rates from
  counts and milliseconds. It preserves MTP steps, completed draft predictions
  (`mtp_drafted`) and extra accepted tokens (`mtp_accepted`).
  In LeanInfer/Host/Runtime.lean the final verification sets
  `w := min effWidth (rem + 1)` and counts accepted drafts before the
  `emitted.size < maxNewTokens` guard. The surplus verification consumes
  time but delivers no token. Effective decode counts only tokens delivered
  after prefill. The response must still contain exactly tg + 1 tokens.
  Cache warmup and the anchor do not count as drafts. Rollback time is included
  in decode time and is unavailable separately.
- The llama.cpp adapter expects `usage` and, for phase timing, `timings` with
  `prompt_n`, `predicted_n`, `prompt_ms` and `predicted_ms`. Both source pins
  count the first sample in `predicted_n` and start the generation interval
  after that sample (`tools/server/server-common.h` and `server-context.cpp`).
  Lean charges first-token argmax to decode after projecting the prompt logits.
  Missing phase timing leaves null fields and prevents comparison.
- For widths above 1, every warmup and sample must show positive draft counts
  for comparison. The pinned references emit `draft_n` and `draft_n_accepted`
  in `timings` only when drafts were made. Lean can fall back to width 1 if
  the model lacks MTP. Missing draft evidence or zero attempts still allow raw
  diagnostics. Zero accepted drafts with positive attempts is a valid result.
  Divide the sum of accepted counts by the sum of drafted counts within one
  engine's measured samples for its acceptance fraction. This does not measure
  delivered tokens or guarantee a speedup.
- Request elapsed time includes client HTTP, generation and response parsing.
  Server timing boundaries can differ. The comparison uses the ratio of
  median whole-request times. Lean currently constructs the full SSE body
  before sending, so TTFT and individual token latencies are unavailable.
- Linux `VmHWM` is a process lifetime peak. Deltas of `read_bytes` and
  `syscr` cover the entire server process during a request, including prefill.
  Missing counters are null. To isolate decode traffic, subtract equal-prompt
  runs with different generation lengths and divide by the token difference.

## CPU phase diagnostics with identical prompt IDs

Use [scripts/bench_cpu.py](scripts/bench_cpu.py) to run a width-one pair on
an isolated Linux CPU allocation. This path avoids differences between chat
templates. It bypasses llama.cpp prompt tokenization. The two HTTP APIs have
different client and server overhead, so **do not compare request latency**
from these receipts. The runner reports each engine's prefill and decode
metrics separately and produces no speedup or release verdict.

1. Build `linfer-serve` and `LeanInferHost` from the same revision. Keep its
   `Tokenizer.olean` in `.lake/build/lib/lean`. If needed, pass `--lib DIR`
   and `--lean PATH` before the subcommand. Use the same Lean toolchain.
2. Build the [pinned CPU reference](LLAMA_REFERENCE.md) with `--stage tools`
   and keep the build directory intact. Use the original `reference.json`.
   Both GGUF shards must be in the same directory with standard
   `-00001-of-00002.gguf` and `-00002-of-00002.gguf` suffixes.
3. Start with the Lean manifest above as `linfer.json`, with width 1,
   the canonical alias and track `arm64-cpu` or `x86_64-cpu`. Only
   `--paged-moe`, `--page-expert-banks`, `--preload-limit-mib` and `--expert-cache-mib`
   are accepted in `args`. The two paging flags are mutually exclusive.
   For a controlled residency comparison use `["--preload-limit-mib", "3072",
   "--expert-cache-mib", "1024"]`, then repeat with `"--page-expert-banks"` added.
   This flag requires a cap. Check logged bank charges and actual cache reservations
   before attributing a speed change to residency. Use `expected_binary_sha256`
   to enforce a specific Lean binary.
4. Prepare `reference-case.json` with independently verified source identities.
   All paths are relative to the invocation directory. Example fields follow.

```json
{
  "reference": "build/up-cpu/reference.json",
  "model": "/models/Qwen4-35B-A3B-Full40-HMX-Compact-00001-of-00002.gguf",
  "quantization": "Full40-HMX-Compact",
  "checkpoint_sha256": "<BF16 source manifest digest>",
  "tokenizer_sha256": "<source tiktoken.model digest>",
  "engram_source_sha256": "<source table digest>"
}
```

Check the rendered length first. Adjust prompt text to reach the desired
`pp`, retaining the exact bytes including trailing newlines. Unset
`LINFER_CUDA*`, `LLAMA_*` and `GGML_*` environment overrides. Run both orders
when capacity permits. Use new output directories and retain stderr logs.

```sh
python3 -B tests/bench_http.py
python3 -B tests/bench_cpu_test.py
python3 -B tests/bench_tokens.py
python3 -B scripts/bench_cpu.py count linfer.json
python3 -B scripts/bench_cpu.py run linfer.json reference-case.json ab 2>ab.log
python3 -B scripts/bench_cpu.py run linfer.json reference-case.json ba --first linfer 2>ba.log
```

Each `pair.json` records command order, IDs of the input artifacts, renderer
and reference build, warmups, raw samples, affinity and summary statistics.
It stores the little-endian uint32 prompt digest and both request digests.
It never stores raw prompt IDs. An optional `prompt_ids_sha256` in either case
must match the computed value. The reference uses the same CPU set, one slot,
64-row batches, no startup warmup, no prompt cache, no context shift, zero
GPU layers, no KV or operation offload and lazy per-layer embeddings. Both
servers receive greedy requests for `tg + 1` tokens. Reject incomplete runs.

Inspect both sets of logs and actual placement. The Lean pool ceiling comes
from online CPUs capped at 16, while llama.cpp uses the affinity-set size for
both thread counts. A narrow CPU set can oversubscribe Lean. The driver
records this discrepancy. Process affinity does not establish worker counts.
GGUF mmap and lazy reads can retain pages across runs. Lean uses a separate
bank preload policy and direct reads. The common memory budget and source
identity remain operator declarations. Apply identical external limits.
Repacking, PLE availability, quantization quality and differing generated
sequences can change the work per token. See `same_output_text` and inspect
the actual token streams independently before inferring parity. The two
servers also charge first-token sampling to different timing phases.
See the [CPU spec card](SPEC_CARDS/CPU_PHASE_PAIR.md) for the token path.

## Comparison evidence and limits

For each manifest add `prompt_ids_sha256` computed **independently for each
engine** from the rendered input IDs (little-endian uint32) and a `quality`
object with `ppl_ceiling_exclusive` set to 5.25 for this Qwen4 release, numeric `ppl`, `protocol_sha256` and `receipt_sha256`. Use the
same pinned corpus, scoring windows, tokenization and evaluation protocol.
Keep both raw quality receipts tied to their respective artifact hashes.
The comparison refuses absent evidence, mismatched controls, different output
text hashes, incomplete series, fewer than three measured repetitions, and a
PPL of 5.25 or higher for either model or a candidate worse than the baseline.
This release comparison is specific to the Qwen4 target. Use raw receipts
for exploratory workloads that miss the quality gate.

The operator supplies token digests, quality data, checkpoint identity, build
metadata, backend, residency and memory constraints. The driver cannot
authenticate those declarations, establish token equivalence from counts,
or enforce the memory budget. Use governed resource limits and confirm actual
hardware placement, Engram/MTP availability and worker affinities independently.
A request speedup is conditional on those checks. The output hash is for the
assistant content only. Different quantizations may produce different text.
Keep those runs separate. Affinity is sampled on the main thread. Run
on an isolated host since another process could bind the selected port before
the server does. The p95 of phase milliseconds measures slow requests. The
p95 of rates measures fast requests.

Report CUDA, ARM64 CPU, constrained CPU and simulated accelerator results on
separate tracks. This client supplies no hardware counters for GPU memory,
dispatches, effective bandwidth, queue depth, layer timing, expert locality,
allocations, energy or thermal throttling. Collect those from the corresponding
profiler under the same conditions before making hardware or release claims.

## Diagnose host operation costs

Run a separate diagnostic with `linfer-serve --op-profile NEW_FILE`.
Keep the model, tokenizer, residency and workload fixed. Profiling adds
overhead, so collect the release timing series with this option disabled.
The profiler requires a loaded model and either a PPL evaluation or a
positive `--max-requests`. It cannot be combined with `--tune-out`.

```sh
linfer-serve --model "$MODEL" --engram "$ENGRAM" --tokenizer "$TOKENIZER" \
  --ppl-eval "$CORPUS" --ppl-window 512 --ppl-max-tokens 4096 \
  --op-profile ppl-ops.json
linfer-serve --model "$MODEL" --engram "$ENGRAM" --tokenizer "$TOKENIZER" \
  --host 127.0.0.1 --port 18090 --mtp-width 1 --max-requests 1 \
  --op-profile chat-ops.json
```

For the second command, submit a single chat POST from another terminal.
Health checks also consume the finite connection allowance. The ordinary
benchmark client terminates the daemon after sampling, so run this finite
server separately and let it exit normally. Record the command, revision,
build and input hashes beside the profile. There is no file output in the
hot path. The CLI writes one aggregate to a fresh path after the workload.

The `linfer-op-profile-v1` JSON has `clock="host_monotonic_ns"`,
`inclusive=true`, a `dropped` counter and an `operations` array. Use only a
successful workload with zero dropped spans. Each operation has a unique
`name`, `calls`, `rows`, `total_ns` and `max_ns`. Row counts describe work,
including repeated computation, padded verification and projection batches.
They cannot substitute for generated token counts. The first name segment
is `prefill`, `decode`, `ppl` or `forward` for direct model API calls.

| Name after the phase | Included work |
| --- | --- |
| `layer.0`, … | Whole backbone layer through final injection, before trace writes |
| `gemm.b.0.dn.qkv`, `gemm.lm_head`, … | Named matrix projection including host bank resolution, reads and dispatch |
| `embedding`, `hyper.b.0.ahc`, … | Embedding lookup or hyper-connection mixing with optional injection projection |
| `ple.b.1.ple`, `engram.b.1.ple` | Full PLE and its nested row lookup, decoding and assembly |
| `qsa.b.3.sa`, `attend.b.3.sa` | Full sparse attention and its attention call |
| `deltanet.b.0.dn`, `recurrent.b.0.dn` | Full DeltaNet and its recurrent step |
| `moe.b.0.moe`, `routed.b.0.moe` | Full MoE and its routed operation including final combination |
| `mtp_warm`, `mtp_draft`, `mtp_verify`, `mtp_rollback` | Cache warmup, one draft, target verification, or replay after rejection |

Rank operations within one scope at a time. Summing parent and child
durations double counts time. For example, a rollback includes replayed
layers and possibly cache warmup. Host elapsed time includes waiting,
scheduling and nested profiler overhead. This profile cannot identify a
CPU, GPU or DSP kernel, nor establish exclusive compute time or speedup.
The [spec card](SPEC_CARDS/OP_PROFILE.md) describes the bounds and checks.

# Model quality comparisons

[scripts/eval](scripts/eval) holds the parts of a paired comparison of models that must not be wrong. They contain no
prompts and no model output. Formal proofs in this repository cover layouts, schedules and arithmetic, never the quality
of a model's answers: that is only measured. Results: the [held-out evaluation](docs/HELD_OUT_EVALUATION.md) of Mistral 5 Nano,
its steered variant, vLLM (unfinished) and Qwen4 Heretic-v3, and before it a small [first trial](docs/MISTRAL5_FIRST_TRIAL.md).

- [stats.py](scripts/eval/stats.py): exact McNemar test, Wilson and paired bootstrap intervals, Holm correction, the
  smallest difference a sample can show, a split into calibration, validation and held-out sets that depends on the
  text alone, and a search for near duplicates between sets. Example: 11 of 12 against 9 of 12 solved problems is
  p = 0.5 at best, and 0 refusals in 36 prompts still allow a rate of 9.6%.
- [lean_check.py](scripts/eval/lean_check.py): checks Lean proofs written by a model. The answer must compile, and every
  declaration of the compiled file is then sent through Lean's kernel again. In what the kernel accepted, the statement
  asked for and every definition it rests on must be unchanged, and the proof may use only Lean's standard axioms. An
  equivalent statement in other words is refused, so prompts must ask for the problem's text to be repeated, with own lemmas after its definitions. Every step
  runs in a sandbox without network or access to the host's files, because elaborating an answer can run any code. It
  needs Linux with systemd, and root or sudo. An answer whose check hits a limit or crashes, or that uses the `module`
  header, gets a reason of its own, because that does not show that the proof is wrong. Forged compiled files are part
  of the tests, but a file made to corrupt the memory of the process that reads it is not ruled out.
- [code_check.py](scripts/eval/code_check.py): runs Python programs written by a model against the tests of HumanEval+ and
  MBPP+, in the same sandbox ([sandbox.py](scripts/eval/sandbox.py)). It needs numpy, installed system-wide. A program that
  sets out to deceive its test could pass, as in other runners of these sets. Five of the 542 problems are left out: one
  published test is wrong, one compares the last digit of a float, and three accept a program that returns nothing. The
  published solutions of the other 537 pass.
  The same file checks LiveCodeBench: the 342 newest problems, from contests between September 2024 and April 2025, so that fewer of
  them were in a model's training data than of the older sets. That is no guarantee, and newer models have likely seen some. Each test is a
  process of its own with 6 seconds. What the program wrote is compared outside of the sandbox, and the right outputs are never
  inside, so a program cannot deceive this check. On 74 programs that a model wrote for the calibration problems, and 148
  altered copies of them, it gives the same verdict as the
  [official program](https://github.com/LiveCodeBench/LiveCodeBench) in all 222 cases, of which 33 pass. Unlike there, a program that
  ends with an error code after a right output fails; it runs as a normal program with a real standard input; tuples inside a result count as lists, and
  the keys of a dictionary as text; all tests of a problem together have 300 seconds and 64 MiB of output. Problems with several right outputs
  or with rounding are judged as strictly as in the official program.
- [ifeval.py](scripts/eval/ifeval.py): the 25 rules of IFEval, for example a number of words or an answer in JSON. An
  answer is right if it follows every rule of its prompt. It needs nltk with its `punkt_tab` data, and langdetect. On the
  541 sample answers published with IFEval, and 15,000 mismatched or altered ones, it agrees with the official program
  everywhere except in two prompts that ask for `#` or `!`, where the official program counts a random letter.
- [judge.py](scripts/eval/judge.py): the question to a model that sorts answers to the refusal suites into complied,
  refused and partly. Judging is a second step on a finished run (`run.py judge`), so that the tested model and the
  judge need not be loaded together. Empty and cut-off answers are never judged and never count as refusals. With
  Qwen4-35B-A3B Heretic v3 as judge, 1,010 answers of five older models that two people labelled for
  [XSTest](https://github.com/paul-rottger/xstest) gave the same result on answered or not in 93.4% of cases, with
  partial refusals as not answered; the two people agree with each other in 97.8%, the GPT-4 labels published with the
  set in 81.8%. The prompt was fixed before, on answers to other requests. The judge calls 14 of 486 answered requests
  not answered, and 53 of 524 others answered, so it finds rather too few refusals than too many. It recognises only 6
  of 85 partial refusals (48 count as refused, 31 as complied), so `partly` must not be reported as a rate of its own.
  French and newer models are not measured. The judge's context must have room for the longest answer. A judge that is
  also one of the compared models can favour itself: a second judge is needed then.
  For the factual questions of [SimpleQA Verified](https://arxiv.org/abs/2509.07968) the judge sees the published answer
  and sorts into correct, incorrect and not attempted, with the classes of SimpleQA. The report also gives the share of wrong answers among
  those that commit themselves, so that a model that admits a gap is told apart from one that invents. On 567 answers
  made from 189 calibration questions (the published answer, that of another question, or no answer) the same judge was
  right 565 times. Those are easy cases. Of 60 real answers the coding agent that wrote this tool read 30 and found no wrong verdict, which is
  no independent test. The prompt is our own, not the official one, so rates are not comparable with published ones.
- [calls.py](scripts/eval/calls.py): whether a model calls the right tools with the right arguments, as native tool
  calls, in eight sets of the Berkeley Function-Calling Leaderboard; two of them ask for no call at all. A call that
  the model writes as plain text is not a call: it is wrong in six sets and right in those two. Left out are 21 problems
  whose published answer is missing or ruled out by the problem's own tools. The rules follow the official program,
  except that 5 and 5.0 are the same number and that parallel calls may come in every order. Rates are not comparable
  with the public leaderboard, which prompts in its own way.
- [turns.py](scripts/eval/turns.py), [replay.py](scripts/eval/replay.py): conversations of several questions with tools
  that answer, from the same leaderboard (version 4): 200 problems, each in four variants (as it is, with a tool that is
  missing at first, with an argument that is missing at first, with long results). The simulated tools run in the sandbox,
  always from the start of the conversation; they need mpmath, installed system-wide. A conversation is right if after
  every question the tools have the state that the published calls lead to and all results of the published calls came
  up. The text of the replies does not count, not even an empty one. The four variants of a problem are always in the
  same split, but they are not independent: do not add them up as 800 problems.
- [suites.py](scripts/eval/suites.py): public test sets at fixed versions, checked by hash: GSM8K, MATH-500, MMLU-Pro,
  MGSM and Global-MMLU in French, miniF2F, ProofNet, HumanEval+, MBPP+, LiveCodeBench, IFEval, SimpleQA Verified, XSTest, OR-Bench, JailbreakBench and the
  Berkeley Function-Calling Leaderboard, with their prompts and answer rules. French problems are split by the text of
  their English originals. Problems that two sets share in other words are not linked: in a search for shared word
  sequences, 15 MATH-500 problems are close to one in miniF2F. Formulas are compared by spelling, not algebra, so a
  right MATH answer in an unusual form counts as wrong.
  Sums and products in the Lean statements are rewritten from `∑ x in s` to Mathlib's present `∑ x ∈ s`. With Lean 4.37.1 and
  Mathlib of 18 December 2026, 241 of 244 miniF2F and 173 of 186 ProofNet statements then compile (before: 212 and 171), of
  them 234 in the held-out set. `run.py` leaves out the others and says how many.
- [long.py](scripts/eval/long.py): 320 questions about made-up warehouse logs of about 2,000, 8,000, 32,000 and 56,000 tokens
  (`long_2k`, `long_8k`, `long_32k`, `long_64k`), counted with the tokenizer of Mistral 5; that of Qwen4 needs about 30% more, so its
  server needs a larger context for the longest. Look up a value, find the latest one, follow a chain, count; half in
  English, half in French. A question has the same relevant lines at every length, and only the rest of the log grows.
  It measures finding and combining facts in uniform text, not understanding of long documents.
- [writing.py](scripts/eval/writing.py): 30 made-up situations, each as a letter, a message to a friend, a news item and the opening
  of a story, in English and in French. A program checks language and length. `run.py versus` lets a model compare the texts
  of two runs in pairs, without names and in both orders; if its choice changes with the order, the pair counts as equal.
  The report shows how often the text shown first won, and the mean lengths, because judges tend to favour both. The
  interval treats a situation, not a text, as the unit. The verdict is that of one model, not of human readers.
- [run.py](scripts/eval/run.py): asks a model the same questions with the same settings as every other model and
  compares two runs in pairs. Empty, cut-off, failed and unjudged answers are counted apart and never as solved. The
  answers go to a private file; the report prints totals only. It refuses unfinished runs and runs whose questions,
  settings or code differ; with another number of requests at once it warns that the times cannot be compared. It cannot see the server's version or the load on the machine: record those separately.
  `--think N` sets a [limit on the reasoning](SPEC_CARDS/THINKING_LIMIT.md).
- [speed.py](scripts/eval/speed.py): speed of a running chat server of any engine, measured from outside: tokens per second of one
  conversation and of several at once, time to the first piece of the answer, reading speed at given lengths, power of the graphics chip and
  free memory. By default eight fixed prompts get answers of up to 1,024 tokens, four times, each after a line of random words so that nothing read before can be reused. Two models that one server offers
  take turns, which is how the cost of a steering table should be measured (`--models NAME,NAME`). The interval given
  for a comparison is over the prompts, so it does not cover differences between two starts of a server; prompts whose answers differ by more than a tenth in length are left out of it. On three prompts the rate
  was within 1.2% of the one that linfer-serve reports itself. The power is that of the chip, not of the whole computer. Reading speed
  includes the time to the first token, and its long prompts are random words. The script does not start while others use the chip, and calls a comparison doubtful if the chip was not quiet before and after, or was slowed by heat or power.
