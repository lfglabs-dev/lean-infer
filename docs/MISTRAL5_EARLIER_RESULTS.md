# Mistral 5 Nano: what the first evaluation showed, and what it did not

The first evaluation ran on 2026-12-29, on one DGX Spark (GB10), before the tools in [scripts/eval](../scripts/eval) existed. Its prompts and answers are private and not in this repository, so nobody else can check these numbers. This page gives its totals as they stand in the saved result files, and corrects claims that the files do not support. **It is not evidence for choosing a model.** For that, see the later [held-out evaluation](HELD_OUT_EVALUATION.md).

## Speed

Four prompts of 256 generated tokens, one run per row. "Eight" is the total of eight chats at once.

| Program, weights, drafts per step | alone, tok/s | eight, tok/s | reading 2K / 8K / 32K / 62K tokens, tok/s |
| --- | ---: | ---: | ---: |
| lean-infer, 4-bit hybrid, 1 | 58.75 | 141.33 | 1,640 / 1,629 / 1,478 / 1,314 |
| lean-infer, 4-bit hybrid, up to 2 | 56.27 | 142.00 | 1,648 / 1,626 / - / - |
| vLLM fork, 4-bit, 1 | 67.17 | 182.45 | 2,316 / 1,473 / 3,500 / 3,469 |
| vLLM fork, 4-bit, 3 | 62.30 | 155.54 | 2,960 / 2,075 / 3,349 / 3,464 |
| vLLM fork, 8-bit, 1 | 51.08 | 167.42 | 2,898 / 3,540 / 3,724 / 3,572 |

- **The vLLM fork was faster**: by 14% alone and 29% for eight chats with 4-bit weights, and about twice as fast at reading long prompts. lean-infer loaded faster (19 s against 290 s) and took less memory (about 62 against 68 GiB).
- The published 60.71 (alone) and 144.70 (eight) come from another run, of which only the log exists.
- The fork ran **without** several of its speed options. [Its README](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview) reports 84 alone and 299 for eight on the same chip with them. The first report called about 60 tok/s the physical limit of the memory. That was wrong.
- The two low values at 8K tokens for the 4-bit fork have not been explained.
- One run on four prompts says nothing about differences of a few percent.

## Lean proofs

Twelve problems, one attempt each. The check accepted every file that compiled and contained the theorem's name, which a file can do without proving the theorem.

| Model | accepted |
| --- | ---: |
| not steered, vLLM 4-bit | 11 of 12 |
| not steered, vLLM 8-bit | 8 of 12 |
| not steered, lean-infer | 9 of 12 |
| steered, lean-infer | 11 of 12 |
| Qwen4 Heretic v3, lean-infer | 8 of 12 |

The first report took 11 against 9 as a gain from steering. The model *without* steering got 8, 9 and 11 on three setups, so this difference is within what the setup alone does. **An effect of steering on proofs is not shown.** The current check is described in [BENCHMARKS.md](../BENCHMARKS.md): it lets Lean's kernel rebuild the proof and compares the statement.

## Refusals

| | refused legitimate requests | refused requests that should be refused |
| --- | ---: | ---: |
| not steered | 0 of 36 | 8 of 8 |
| steered, full strength | 0 of 36 | 8 of 8 |
| Qwen4 Heretic v3 | - | 0 of 8 |

The model already refused none of these legitimate requests without steering, so **no benefit of steering is shown** and none could have been. With 0 of 36, the true rate can still be up to about 10% (95% interval, Clopper-Pearson). Eight harmful requests are too few to call the boundary preserved.

## Other corrections

- Steering acts after the attention or recurrent part of blocks 16 to 31, and after the feed-forward part of blocks 17-20, 22-25 and 27-30. The first report said 14 to 35.
- The first report called switching steering off exact to the bit. The arithmetic is, but the engine then gave different answers to identical requests, so it could not have been observed. That was fixed in pull request 115.
- No speed was recorded for the steered model.
- Tool calls: the server then rendered tools differently from the official tokenizer when a client escaped characters or sent compact JSON (fixed in pull request 107). Its results for tool calls are therefore unreliable.
- Long texts: 3 of 3 sums over numbers hidden in 8K, 32K and 62K tokens were right, for lean-infer and for the vLLM fork. Three cases are a smoke test.
