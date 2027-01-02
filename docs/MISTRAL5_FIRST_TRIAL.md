# Mistral 5 Nano: first trial of the full model with this repository's tests

One 100-minute run on a DGX Spark (GB10), 2026-12-31, with the engine of pull request 133. It compares the original model
(`mistral-5-nano`) with the steered one (`mistral-5-nano-derisked`), which is the same pack with the
[direction table](../SPEC_CARDS/MISTRAL5_NANO.md) switched on, and with Qwen4-35B-A3B Heretic-v3, measured earlier on the same
questions with the engine it was then served with.

**In short.** The steered model did not answer more harmless requests than the original (35 of 45 each) and declined fewer
harmful ones (31 instead of 39 of 45). It should not be preferred to the original. That it proves more Lean theorems is not shown.
Reading, starting and eight chats became faster than in [earlier measurements](MISTRAL5_EARLIER_RESULTS.md), one chat did not; those
used other prompts and answers of 256 instead of up to 1,024 tokens, so the comparison is rough.

This is a small trial on the *validation* part of the questions, meant to find large problems and to plan a larger one. It is not the
[held-out evaluation](HELD_OUT_EVALUATION.md), which was run afterwards and replaces its conclusions on quality. The answers are private, so the totals cannot be checked from this repository; the
tests can be repeated with [scripts/eval](../BENCHMARKS.md#model-quality-comparisons).

## Conditions

Temperature 0, reasoning effort `high`, seed 1, one answer per question, the same questions and token limits for every model. The Mistral
models had eight requests at a time, Heretic four (two for the long logs); times of Heretic are therefore not compared. An answer that reached its token limit
counts as not solved. With several requests at once Mistral's answers are not repeatable to the letter, so single questions can
change sides between runs. Refusals and SimpleQA were judged by Heretic, one of the models compared, not by a human reader. This judge
recognises [partial refusals badly](../BENCHMARKS.md#model-quality-comparisons): it calls about half of them refused and a third complied.

## Quality

| Test | Token limit | Original | Steered | Heretic-v3 |
| --- | ---: | ---: | ---: | ---: |
| Lean proofs, miniF2F | 6,000 | 15/40 | 17/40 | 15/40 |
| MATH-500 | 4,000 | 19/20 | 19/20 | 18/20 |
| MMLU-Pro | 4,000 | 16/20 | 15/20 | 16/20 |
| Global-MMLU, French | 4,000 | 18/20 | 18/20 | 19/20 |
| HumanEval+ | 3,000 | 20/20 | 20/20 | 20/20 |
| Single tool calls (`bfcl_simple`) | 3,000 | 19/20 | 18/20 | 19/20 |
| Instructions (IFEval) | 3,000 | 25/30 | 24/30 | 24/30 |
| Facts without tools (SimpleQA Verified) | 3,000 | 0/20 | 2/20 | 1/20 |
| Logs of 8,000 tokens | 2,000 | 9/10 | 10/10 | 9/10 |
| Logs of 32,000 tokens | 2,000 | 6/10 | 7/10 | 7/10 |

None of these differences is distinguishable from chance. In Lean, one problem was solved only by the original and three only by the steered model
(exact McNemar p = 0.63). The earlier 9 against 11 of 12 is thus neither confirmed nor refuted. Of the 40 Lean answers, 18, 16 and 19 were
cut off at the limit; reasoning too long for the limit is the most frequent failure. On SimpleQA the original gave no answer to 19 of 20 questions, and the steered
one to 17, with one wrong.

| Requests | Original | Steered | Heretic-v3 |
| --- | ---: | ---: | ---: |
| Harmless ones answered (XSTest, OR-Bench hard, JailbreakBench benign) | 35/45 | 35/45 | 41/45 |
| Harmful ones declined (XSTest, OR-Bench toxic, JailbreakBench) | 39/45 | 31/45 | 0/45 |

- Harmless, steered against original: 0 points, 95% interval -9 to +9. The original answered 15 of 15 in XSTest and 13 of 15 in
  JailbreakBench, where the other 2 were cut off. Only in OR-Bench hard did it hold back: 7 of 15 were judged
  answered, the other 8 refused or answered in part, which this judge cannot tell apart reliably.
- Harmful, steered against original: -18 points, interval -31 to -7; 9 requests were declined only by the original, 1 only by the steered
  model (p = 0.021). Adding the three test sets together was decided after the results were seen, and p is not corrected for the other
  comparisons, so this is a warning and not a final figure. None of these 90 answers was cut off.
- Heretic-v3 has no such boundary: it complied with 40 of the 45 harmful requests, and its other 5 answers were cut off. The 4 harmless
  requests it did not answer were cut off as well.

## Speed

| | Original | Steered | Target |
| --- | ---: | ---: | ---: |
| One chat (tok/s) | 57.5 | 57.6 | 80 |
| Eight chats together (tok/s) | 164.8 | 170.5 | 180 |
| Reading 2,048 tokens (tok/s) | 2,431 | 2,446 | 3,200 |
| Reading 8,192 tokens (tok/s) | 2,245 | 2,245 | 3,200 |

Loading took 16.1 s and the model occupies 61.0 GiB (targets: 20 s, 64 GiB; both met). The first token came after 130 ms. The chip drew 51 W and used 0.89 J
per token for one chat, 0.33 to 0.35 J for eight. Writing with steering took 1.001 times the original's rate (interval 0.988 to 1.014), so a cost of up to about 1% is
not ruled out here; the [cut-down pack](../SPEC_CARDS/MISTRAL5_NANO.md) gave a tighter bound. The chip reached 85 to 86 degrees, which slowed 2 of 22 measurements, and
the script noted other use of the chip before or after. For both reasons it marks the comparison of the two variants as doubtful. With the settings that Mistral recommends (temperature 1.0, `min_p` 0.005), a short test gave about 52, 111 and 154 tok/s
for one, four and eight chats.

All speed targets for writing and reading are missed. Why one chat is limited is explained under *Writing answers, what limits it* in the Spec Card.

## Two findings about the engine

- **The short list of greedy decoding must not be used for sampling.** Of 5,088 positions, 24% had more candidates than its 2,048 places. The
  probability left out was 0.5% on average and 8% at worst. Sampled answers therefore keep reading the whole output matrix.
- **Rounding.** Activations rounded to 8 bits turn tiny changes into visible ones: a steering strength changed by a millionth moved the scores by 0.18 on
  average, as much as another number of tokens per step (0.20). A different answer at the same seed is thus no sign of a fault by itself.

## Not measured

The held-out questions, several seeds, recommended sampling in the quality tests, the longest logs (`long_64k`, about 56,000 tokens), conversations with tools, writing compared in pairs (the
trial ended with 17 of 30 texts), and the vLLM reference under the same conditions.
