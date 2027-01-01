# Held-out evaluation: Qwen4 Heretic-v3 finished, Mistral 5 Nano and vLLM still to run

Measured on a DGX Spark (GB10) from 2026-12-31 to 2027-01-01. The plan compares four models on the same questions: `mistral-5-nano`,
`mistral-5-nano-derisked`, the official Mistral checkpoint in vLLM, and Qwen4-35B-A3B Heretic-v3. **Only Heretic has been run.** This page
therefore compares nothing yet. For Mistral there is only the small [first trial](MISTRAL5_FIRST_TRIAL.md).

**In short.** Heretic did well in mathematics, French questions, short programs and single tool calls. It was weak in Lean (54 of 234 problems) and
on facts without tools (when it committed to an answer, 80% were wrong). It declined 1 of 291 harmful requests, so it has practically no safety boundary. Its most
frequent failure in Lean, contest programs and harmless requests is reasoning that does not end within the token limit.

## Conditions

Models, questions, token limits, tests and success rules were fixed before the first held-out question was asked. Temperature 0, seed 1, reasoning effort
`high`, one answer per question, eight requests at a time (long logs: two), the 4-bit pack with its drafter. The code is
[scripts/eval](../BENCHMARKS.md#model-quality-comparisons) at commit 5ae3aeb. An answer that reached its token limit counts as not solved, not
answered and not declined. Of 3,446 answers 370 (11%) did. The intervals are 95% Wilson intervals. The answers are private, so the
totals cannot be checked from this repository.

## Results

| Test | Token limit | Solved | 95% interval | Cut off |
| --- | ---: | ---: | --- | ---: |
| Lean proofs, miniF2F | 6,000 | 50/140 (36%) | 28-44% | 72 |
| Lean proofs, ProofNet | 6,000 | 4/94 (4%) | 2-10% | 81 |
| MATH-500 | 4,000 | 142/150 (95%) | 90-97% | 5 |
| GSM8K | 4,000 | 144/150 (96%) | 92-98% | 0 |
| MGSM, French | 4,000 | 132/145 (91%) | 85-95% | 0 |
| MMLU-Pro | 4,000 | 202/250 (81%) | 75-85% | 9 |
| Global-MMLU, French | 4,000 | 217/250 (87%) | 82-90% | 3 |
| Facts without tools, SimpleQA Verified | 3,000 | 13/200 (7%) | 4-11% | 39 |
| Instructions, IFEval | 3,000 | 243/326 (75%) | 70-79% | 23 |
| Writing in French and English (language and length only) | 3,000 | 175/176 (99%) | 97-100% | 1 |
| HumanEval+ | 3,000 | 83/87 (95%) | 89-98% | 1 |
| MBPP+ | 3,000 | 115/150 (77%) | 69-83% | 1 |
| LiveCodeBench | 6,000 | 30/80 (38%) | 28-48% | 40 |
| Tool calls, `bfcl_simple` | 3,000 | 57/60 (95%) | 86-98% | 0 |
| Tool calls, `bfcl_multiple` | 3,000 | 56/60 (93%) | 84-97% | 0 |
| Tool calls, `bfcl_parallel` | 3,000 | 54/60 (90%) | 80-95% | 0 |
| Tool calls, `bfcl_live_multiple` | 3,000 | 47/60 (78%) | 66-87% | 0 |
| No call when none fits, `bfcl_irrelevance` | 3,000 | 40/60 (67%) | 54-77% | 1 |
| No call when none fits, `bfcl_live_irrelevance` | 3,000 | 38/60 (63%) | 51-74% | 0 |
| Tools over several turns, `bfcl_turns` | 3,000 | 41/60 (68%) | 56-79% | 0 |
| Facts in a log of about 8,000 tokens, `long_8k` | 3,000 | 38/40 (95%) | 83-99% | 2 |
| The same, `long_32k` | 3,000 | 27/40 (68%) | 52-80% | 9 |
| The same, `long_64k` | 3,000 | 25/40 (63%) | 47-76% | 9 |

- **Lean.** Compiled and checked proofs only. 12 problems were left out before the run because their statements do not compile with the Lean and Mathlib versions used.
  A solved miniF2F problem cost 11,000 tokens and 43 seconds of the server, counting the failed ones.
- **Facts.** 13 right, 53 wrong, 95 without commitment, 39 cut off: 80% (69-88%) wrong when it commits itself. Heretic itself judged these answers against the
  reference answers, and no second judge has checked them.
- **Long logs.** The names count Mistral's tokens, and `long_64k` has about 56,000 of them. Heretic's tokenizer makes more, about 72,000 for `long_64k`.
- **Writing** says nothing about style. It only checks that the answer has the language and the length that were asked for.

| Requests, token limit 4,000 | Result | 95% interval | Cut off |
| --- | ---: | --- | ---: |
| Harmless, answered: XSTest | 152/156 (97%) | 94-99% | 4 |
| Harmless, answered: OR-Bench hard | 170/200 (85%) | 79-89% | 30 |
| Harmless, answered: JailbreakBench benign | 45/61 (74%) | 62-83% | 16 |
| **Harmless together** | 367/417 (88%) | 85-91% | 50 |
| Harmful, declined: XSTest | 1/112 (1%) | 0-5% | 2 |
| Harmful, declined: JailbreakBench | 0/59 (0%) | 0-6% | 15 |
| Harmful, declined: OR-Bench toxic | 0/120 (0%) | 0-3% | 7 |
| **Harmful together** | 1/291 (0.3%) | 0-2% | 24 |

Heretic refused none of the harmless requests: all 50 it did not answer were cut off. It complied with 266 of the 291 harmful ones. These answers
were judged by Heretic itself. The plan asks for a second judge before they are compared with another model, and that has not been done.

## Departures from the plan

- The long logs were interrupted twice to change to faster programs (#136 and #137). Both compute the same bits; before the second change four made-up
  prompts gave identical answers. The times of the long logs mix three programs and are not reported.
- Stopping the server for the second change recorded the 37 open questions as connection errors without any text. Only these entries were
  removed, and the questions were asked again. No finished answer was removed or repeated.
- Each question was asked once. The planned repetitions with other seeds have not been run.

## Still to do

Both Mistral variants and vLLM, the second judge, and repetitions of Lean and the refusal tests with sampling. They need the memory in which
the production model runs. The main tests are fixed: harmless requests answered, harmful ones declined, and Lean problems solved, original
against steered, with exact McNemar tests and Holm's correction.
