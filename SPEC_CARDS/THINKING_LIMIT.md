# Spec Card: a limit on the reasoning of an answer

`"thinking_token_budget": N` in a chat request (the name [vLLM](https://docs.vllm.ai/en/latest/features/reasoning_outputs/) uses) lets the
model write at most `N` reasoning tokens. Then the server writes "I have to give the solution based on the reasoning directly now." and the token
that ends the reasoning, and the model goes on with its answer. Without the field, with `null` or with a negative number, nothing changes. Anything else than a whole number is
refused with status 400.

- **Files**: `LeanInfer/Contracts/ThinkCap.lean` (the rule), `LeanInfer/Proofs/ThinkCapProofs.lean`, `residentLoop` in
  `LeanInfer/Host/Runtime.lean`, `requestThinkCap` in `LeanInfer/Host/Serve.lean`.
- **Intent & violation harm**: an answer that reaches `max_tokens` while still reasoning contains nothing for the user. If a step kept drafts behind a
  replaced token, the text would continue something that was never written, and the model's state would no longer belong to the answer.
- **Proved** (any token proposed by the model, any limit):
  - `thinkCap_ends`: while the model reasons, every token lowers `remaining`, so the reasoning ends after at most `N` tokens, the
    sentence and its end token.
  - `thinkCap_unchanged`: a step no longer than what is left of the limit is kept as it is.
  - `thinkCap_keeps_prefix`, `thinkCap_length`: of a step, all of it is kept, or a shorter beginning and one token of the server; never
    nothing, so decoding goes on.
  - `thinkCap_append`: until a token is replaced, the division into steps does not matter.
- **Tested**: with a made-up model, answers with limits of 0, 1, 4 and 9 are the same for steps of 1, 2, 3 and 5 tokens, also when tokens are drawn
  at random (`linfer-host-test`). On a GB10 with Qwen4 Heretic-v3, eight chats at once with different limits gave the same answers as one at a time, and a limit that is not reached gave
  the answer without a limit.
  With Mistral 5 the engine was tested on the cut-down pack, which never starts reasoning by itself: a test build that took it to be reasoning placed the
  sentence correctly, greedy, sampled and with eight chats at once. The full Mistral model has not been run with a limit.
- **Not proved**: that the engine's state after a shortened step belongs to the kept tokens (the same `accept` and `keep` calls as for refused drafts), and anything about the quality of the answers.
- **Limits**: it counts all reasoning of an answer, not each block. The sentence is English whatever the language of the chat, counts towards `max_tokens` and is part of the reasoning returned.
  It needs `LINFER_RESIDENT`; otherwise such a request is refused with status 400. The drafter of Qwen4 must see every step, so drafts are
  made and thrown away while the server writes the sentence.

## Does it solve more? Not shown; it saves tokens

Lean problems for Qwen4 Heretic-v3, 2026-12-31, on a GB10: temperature 0, effort `high`, 6,000 tokens in all, proofs checked by
[lean_check.py](../scripts/eval/lean_check.py). None are from the held-out set, and Mistral has not been measured with a limit.

| | No limit | 4,000 | 2,000 |
| --- | ---: | ---: | ---: |
| First sample, 40 of miniF2F: solved | 15 | 19 | 18 |
| Second sample, 135 of miniF2F and ProofNet: solved | 31 | 34 | 33 |
| - solved only with / only without the limit | | 3 / 0 | 4 / 2 |
| - cut off at 6,000 tokens | 94 | 32 | 20 |
| - tokens used | 100% | 88% | 64% |
| - tokens per solved problem | 21,061 | 16,819 | 12,590 |

The comparison of 4,000 with no limit on the second sample was fixed before it was run: +2.2 points, 95% interval 0 to +5.2, exact p = 0.25. So
the gain of the first sample, which led to that choice, is **not confirmed**. Most answers that are no longer cut off contain a proof that does
not compile. The limit makes a model finish and saves tokens; it does not make a hard problem easy. Each answer that ended below the limit without one was the same, letter for letter, with it.
