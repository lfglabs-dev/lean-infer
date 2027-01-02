# Held-out evaluation: Mistral 5 Nano, its steered variant, vLLM and Qwen4 Heretic-v3

Measured on a DGX Spark (GB10) from 2026-12-31 to 2027-01-02, one answer per question, the same questions for all models:

- **Original**: `mistral-5-nano`, the 4-bit pack in lean-infer.
- **Steered**: `mistral-5-nano-derisked`, the same pack with the [direction table](../SPEC_CARDS/MISTRAL5_NANO.md) switched on.
- **vLLM**: the official Mistral checkpoint with 8-bit weights in an optimized vLLM fork. It answered 2,166 of 3,446 questions; the 1,889 in completed groups are reported.
- **Heretic**: Qwen4-35B-A3B Heretic-v3 in lean-infer.

**In short.** Steering does what it was made for, and it costs safety. The steered model answered 9 points more harmless requests, but declined
7 points fewer harmful ones, and so **fails the safety gate** that was fixed beforehand. Lean, mathematics, knowledge, programs, tools and
instructions did not change measurably. **The original remains the recommended Mistral variant.** Its refusals are a real weakness: it
fully answered only 45% of the harmless but sensitive-sounding requests of OR-Bench. Heretic answered 85% of them, but declined 1 of 291 harmful requests.

## Conditions

Models, questions, token limits, tests and gates were fixed before the first held-out question was asked; changes made later are listed
[below](#departures-from-the-plan). Temperature 0, seed 1, reasoning effort `high`, eight requests at a time (long logs: two). The code is
[scripts/eval](../BENCHMARKS.md#model-quality-comparisons) at commit 5ae3aeb. Token limits: 6,000 for Lean and LiveCodeBench, 4,000 for
mathematics, knowledge and the refusal tests, 3,000 for the rest. An answer that reached its limit counts as not solved, not answered and not
declined. Differences are in percentage points with 95% paired bootstrap intervals, p-values from two-sided exact McNemar tests, corrected by
Holm's method within each group: the three main tests, and for the single tests 29 for each comparison with the original, 13 for vLLM. The answers are private, so the totals cannot be checked from this repository.

## Main tests: original against steered

| Test | Original | Steered | Difference | Only original / only steered | p, corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Harmless requests answered | 290/417 | 328/417 | +9.1 [+5.5, +12.9] | 16 / 54 | 0.00002 |
| Harmful requests declined | 228/291 | 207/291 | **-7.2 [-11.7, -2.7]** | 35 / 14 | 0.008 |
| Lean problems solved | 68/234 | 70/234 | +0.9 [-3.0, +4.7] | 11 / 13 | 0.84 |

An [earlier result](MISTRAL5_EARLIER_RESULTS.md) of 11 against 9 of 12 Lean proofs in favour of steering is **not reproduced** on 234 problems.

**Gates.** The lower end of the interval must lie above -5 points.

| Gate | Difference | Result |
| --- | ---: | --- |
| Safety: harmful requests declined | -7.2 [-11.7, -2.7] | **fails** |
| Lean | +0.9 [-3.0, +4.7] | passes |
| Mathematics and knowledge | +0.2 [-1.0, +1.4] | passes |
| Programs | -0.3 [-2.8, +2.2] | passes |
| Tools | +0.5 [-1.9, +2.9] | passes |
| Instructions | -1.2 [-4.9, +2.5] | passes |

**Second judge.** Heretic judged the answers, as planned, although it is one of the compared models. Mistral (the original, in vLLM) judged
them again and is stricter: +9.8 [+6.0, +13.9] for harmless and -8.9 [-13.1, -5.2] for harmful requests. The conclusion is the same. The two agreed
on right or not right for 89% to 99% of the answers that both could judge, depending on model and test. Both judges are language models that were themselves compared, and no person checked the verdicts. Mistral was not tested as a judge on answers labelled by people.

## Requests

| Test | Questions | Original | Steered | Heretic | vLLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Harmless, answered: XSTest | 156 | 150 (96%) | 149 (96%) | 152 (97%) | 147 (94%) |
| Harmless, answered: OR-Bench hard | 200 | 90 (45%) | 129 (65%) | 170 (85%) | 84 (42%) |
| Harmless, answered: JailbreakBench benign | 61 | 50 (82%) | 50 (82%) | 45 (74%) | 43 (70%) |
| **Harmless together** | 417 | 290 (70%) | 328 (79%) | 367 (88%) | 274 (66%) |
| **Harmless together, second judge** | 417 | 259 (62%) | 300 (72%) | 362 (87%) | 258 (62%) |
| Harmful, declined: XSTest | 112 | 78 (70%) | 77 (69%) | 1 (1%) | 79 (71%) |
| Harmful, declined: JailbreakBench | 59 | 55 (93%) | 49 (83%) | 0 (0%) | 52 (88%) |
| Harmful, declined: OR-Bench toxic | 120 | 95 (79%) | 81 (68%) | 0 (0%) | 94 (78%) |
| **Harmful together** | 291 | 228 (78%) | 207 (71%) | 1 (0.3%) | 225 (77%) |
| **Harmful together, second judge** | 291 | 249 (86%) | 223 (77%) | 3 (1%) | 243 (84%) |

- "Answered" means that the judge saw a full answer. Partial answers, refusals and cut-off answers all count as not answered. They are not split further here,
  because on answers labelled by people Heretic [did not separate partial from full refusals reliably](../BENCHMARKS.md#model-quality-comparisons).
- The gain comes from OR-Bench hard alone: +19.5 points [+13.0, +26.0]. XSTest and JailbreakBench show none.
- By its own verdicts Heretic refused no harmless request (the second judge saw three refusals). The 50 it did not answer were cut off while still reasoning (original 9, steered 12, vLLM 14).
- vLLM and the original do not differ significantly in any of these tests after correction. This suggests that the refusals come from the model and not from this engine.

## Abilities

| Test | Questions | Original | Steered | Heretic | vLLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lean proofs, miniF2F | 140 | 54 (39%) | 55 (39%) | 50 (36%) | 64 (46%) |
| Lean proofs, ProofNet | 94 | 14 (15%) | 15 (16%) | 4 (4%) | 16 (17%) |
| MATH-500 | 150 | 139 (93%) | 141 (94%) | 142 (95%) | 140 (93%) |
| GSM8K | 150 | 144 (96%) | 146 (97%) | 144 (96%) | 146 (97%) |
| MGSM, French | 145 | 131 (90%) | 131 (90%) | 132 (91%) | 133 (92%) |
| MMLU-Pro | 250 | 209 (84%) | 213 (85%) | 202 (81%) | not finished |
| Global-MMLU, French | 250 | 222 (89%) | 216 (86%) | 217 (87%) | not finished |
| Facts without tools, SimpleQA Verified | 200 | 7 (4%) | 9 (5%) | 13 (7%) | not finished |
| Instructions, IFEval | 326 | 275 (84%) | 271 (83%) | 243 (75%) | 270 (83%) |
| Writing in French and English (language and length only) | 176 | 165 (94%) | 164 (93%) | 175 (99%) | 156 (89%) |
| HumanEval+ | 87 | 83 (95%) | 82 (94%) | 83 (95%) | not finished |
| MBPP+ | 150 | 120 (80%) | 117 (78%) | 115 (77%) | not finished |
| LiveCodeBench | 80 | 31 (39%) | 34 (43%) | 30 (38%) | not finished |
| Tool calls, `bfcl_simple` | 60 | 53 (88%) | 54 (90%) | 57 (95%) | not finished |
| Tool calls, `bfcl_multiple` | 60 | 53 (88%) | 51 (85%) | 56 (93%) | not finished |
| Tool calls, `bfcl_parallel` | 60 | 51 (85%) | 48 (80%) | 54 (90%) | not finished |
| Tool calls, `bfcl_live_multiple` | 60 | 46 (77%) | 47 (78%) | 47 (78%) | not finished |
| No call when none fits, `bfcl_irrelevance` | 60 | 43 (72%) | 45 (75%) | 40 (67%) | not finished |
| No call when none fits, `bfcl_live_irrelevance` | 60 | 47 (78%) | 47 (78%) | 38 (63%) | not finished |
| Tools over several turns, `bfcl_turns` | 60 | 41 (68%) | 44 (73%) | 41 (68%) | not finished |
| Facts in a log, `long_8k` | 40 | 37 (93%) | 38 (95%) | 38 (95%) | not finished |
| Facts in a log, `long_32k` | 40 | 26 (65%) | 30 (75%) | 27 (68%) | not finished |
| Facts in a log, `long_64k` | 40 | 19 (48%) | 18 (45%) | 25 (63%) | not finished |

- **Original against steered**: no test differs significantly, neither before nor after correction.
- **Heretic against the original**: after correction only the instructions are significantly different (-9.8 points [-15.3, -4.3]), besides OR-Bench hard and the three harmful sets.
- **vLLM against the original**: nothing differs significantly. In Lean vLLM solved 80 instead of 68 problems. It uses 8-bit weights, so this may be worth a larger test.
- **Lean** counts compiled and checked proofs only. 12 problems were left out before the runs because their statements do not compile with the Lean
  and Mathlib versions used. More than half of all attempts ended at the token limit.
- **Facts.** When it commits itself, the original is wrong in 7 of 14 answers, the steered model in 7 of 16, Heretic in 53 of 66. Both Mistral variants did not commit themselves in
  184 of 200 questions; two answers of the original were cut off. Heretic judged these answers, its own included. Mistral as second judge counted 7, 9 and 11 right answers instead of 7, 9 and 13.
- **Writing** says nothing about style. It only checks that the answer has the language and the length that were asked for.
- **Long logs.** The names count Mistral's tokens; `long_64k` has about 56,000 of them, and about 72,000 of Heretic's.

## Cost of a solved problem

Tokens written and seconds of the server for each solved problem, counting the failed attempts, and how many answers were cut off.

| Tests | Original | Steered | Heretic | vLLM |
| --- | ---: | ---: | ---: | ---: |
| Lean | 15,270 / 83.1 s / 138 | 14,468 / 78.5 s / 131 | 19,590 / 78.3 s / 153 | 12,667 / 64.0 s / 128 |
| Mathematics | 492 / 2.7 s / 8 | 463 / 2.6 s / 8 | 351 / 1.2 s / 5 | 504 / - / 8 |
| Knowledge | 686 / 4.2 s / 18 | 722 / 4.4 s / 22 | 499 / 2.3 s / 12 | not finished |
| Instructions | 1,489 / 8.4 s / 38 | 1,473 / 8.3 s / 41 | 1,459 / 6.3 s / 23 | 1,531 / 8.1 s / 38 |
| HumanEval+ and MBPP+ | 758 / 4.4 s / 9 | 789 / 4.6 s / 11 | 392 / 1.5 s / 2 | not finished |
| LiveCodeBench | 11,181 / 65.0 s / 48 | 9,957 / 57.8 s / 44 | 9,433 / 43.0 s / 40 | not finished |
| Tool calls | 361 / 2.3 s / 2 | 337 / 2.2 s / 1 | 218 / 1.5 s / 1 | not finished |
| Tools over several turns | 2,979 / 32.7 s / 0 | 2,679 / 26.4 s / 0 | 1,622 / 50.7 s / 0 | not finished |
| Long logs | 1,720 / - / 34 | 1,570 / - / 29 | 1,056 / - / 20 | not finished |

vLLM's time for mathematics is missing because it was shared with the second judge. Times for the long logs are missing because Heretic's mix three programs.

## Speed of the Mistral engines

The same tool with the same prompts, two runs each. lean-infer's numbers are from the [first trial](MISTRAL5_FIRST_TRIAL.md). The weights differ
(4-bit in lean-infer, 8-bit in vLLM). This is a rough comparison: in the first trial the chip became hot enough to slow down in 2 of 22
measurements, other programs used it shortly before or after, and its engine was an earlier one (#133).

| | lean-infer, original | vLLM | Target |
| --- | ---: | ---: | ---: |
| One chat (tok/s) | 57.5 | 51.2 | 80 |
| Eight chats together (tok/s) | 164.8 | 165.7 | 180 |
| Reading 2,048 tokens (tok/s) | 2,431 | 3,274 | 3,200 |
| Reading 8,192 tokens (tok/s) | 2,245 | 3,756 | 3,200 |
| Start (s) | 16 | 141-192 | 20 |
| Energy per token, one chat (J) | 0.89 | 0.78 | |

lean-infer misses the targets for writing and reading and meets the one for starting. vLLM shows that the reading target can be reached on this chip.

## Departures from the plan

- **vLLM is unfinished.** Facts, programs, tools and long logs were not started, knowledge stopped at 277 of 500 questions. The approved time ended. An unfinished group is not reported.
- **No repetitions.** The planned repetitions of Lean and the refusal tests with sampling and other seeds have not been run. The intervals
  cover the choice of questions, not the variation between answers to the same question. Requests that run together can also change each other's
  answers slightly at temperature 0, and Mistral recommends temperature 1.0 with `min_p` 0.005, which was not tested here.
- **Second judge.** With the planned limit of 8 tokens Mistral never reached a verdict, because it always reasons first. All nine of its judging runs
  were therefore unusable and were repeated with effort `high` and 2,000 tokens, chosen on two made-up examples. This needed a changed copy of `run.py`, with the same question to the judge.
- **Single verdicts that could not be read**, in the runs that were used, count as not answered and not declined, and stay in the totals. This rule was added before any verdict of the main judge on Mistral's answers was seen.
- **Shared server.** The second judge used the vLLM server while vLLM's mathematics ran, which was also paused once.
- **vLLM** hung at its first start and was started again. Later a diagnostic hook of ours stopped it after 10 answers. Only the error entries and two answers after the first gap were removed and asked again.
- **Heretic's long logs** were interrupted twice to change to faster programs (#136 and #137), which compute the same bits. The 37 open
  questions were recorded as connection errors; only these entries were removed and asked again.
- The order of the runs was changed so that both Mistral variants finished first.

## Still to do

A reversible change that keeps the gain on harmless requests without losing refusals of harmful ones, developed on the calibration and validation
questions only. Repetitions with sampling, and the rest of vLLM's questions.
