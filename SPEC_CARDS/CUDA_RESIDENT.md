# GPU-resident Qwen4 engine

This card covers `cuda/resident.cu`, `cuda/resident.h`, `cuda/share.h`, the `linfer_resident_session_*`
exports of the host shim and the resident paths of `generateTokens` and `evalPerplexity`.

## Invocation

Generate the PTX headers and build with `-R -KlinferCuda=1` as in the
[projection card](CUDA_PROJECTION.md). Then set `LINFER_RESIDENT=cuda` (or the older `LINFER_CUDA_RESIDENT=1`) and start
`linfer-serve` with `--model` and `--engram` as usual. Unset or `0` keeps the previous
engine, any other value is an error. There is no fallback to the CPU: a failed driver
call ends the session, and every later call reports the first cause. A refused request (too
long, bad token, call out of order) launches nothing and leaves the session usable.

The engine supports one model shape: Qwen4-35B-A3B with the 20B Engram and one MTP
layer. Experts are stored at 2 or 3 bits, one width per layer. The projections of DeltaNet,
attention and the shared expert have 3 or 4 bits each, other dense projections have 4,
and the small gate matrices 8. Hyper-connection matrices have 8 bits, except that each
`down` and `up` matrix may have 4. Matrices below 8 bits must be stored in the Hadamard-64
basis. The 8-bit ones, a 4-bit `down` and the embedding table must not. A pack with other shapes or formats is rejected by tensor name.

## Data flow

All weights, the Engram shard, caches, recurrent states and activations stay on the
device, about 28 GB. One step stages its tokens, 16 Engram row numbers per token and a
position, replays one captured graph and reads back the greedy tokens. The host CPU does no
tensor arithmetic. Prompts run in chunks of 128 tokens. In a
chunk of more than 8 tokens, up to 16 tokens that picked the same expert share one read of
its weights.

- **Long prompts.** Every token looks at all earlier ones, so the time per token grows with the prompt. In prompt chunks one
  block per token and key head reads the 8-bit keys and values once for its 8 query heads, and synchronizes its threads in rounds of 256
  positions (`k_attnw_i8`). It adds in the order of the single-token kernel, so the bits are the same (`tests/cuda_attention.sh`, up to
  position 32,128). On a GB10 a chunk at position 32,001 takes 13 ms per layer instead of 100 ms with the kernel before, which read them
  for 4 heads at a time and waited every 32 positions. Whole prompts of 2,000, 8,000 and 12,000 tokens are read at 1,430, 1,260 and
  1,160 tokens/s instead of 1,250, 830 and 670 (one run each), and one of 42,000 tokens at 740.
- **Writing in long chats.** The single-token kernel (`k_attn_i8`, also for parallel chats) scores a whole position per thread and
  synchronizes in rounds of 256 positions instead of 32. The bits are those of the kernel before: 450 cases of 1 to 9 tokens up to position
  32,009, with plain and quantized outputs, compared while both were in the tree. On a GB10 300 tokens after a prompt of 335, 2,535,
  10,035 and 20,035 tokens are written at 98, 93, 59 and 49 tokens/s instead of 94, 81, 40 and 29 (one run each, drafts on), with
  the same text.
- **Rejected drafts.** Keys, values and convolution inputs are stored by position, so a
  rejected token is overwritten later. Recurrent updates wait in a list and enter the state
  every 16 tokens. Accepting `n` tokens only shortens that list.
- **Drafting.** The MTP layer drafts one token at a time, up to `--mtp-width`. Drafting
  stops when the product of the draft probabilities falls below 0.5, and the last
  draft is dropped below 0.25. Drafts come from the first 65,536 token ids and from the
  high four bits of the output matrix. This affects speed only.
- **Acceptance** is decided in Lean by `verifyMtpDraft`, from the greedy token after
  each verified position.
- **Sampled requests** use the same drafts and shared steps. The engine returns the best 256 tokens after
  every token of a step, the host draws one after each, and a draft stays only if it is what was drawn
  (`drawAfterChain`). The k-th token of an answer gets the k-th random number whatever was drafted. On the
  real model (GB10, 35B-A3B, 4-bit), 12 requests of 60 tokens with fixed seeds and `top_k` 50 gave the answers of the old
  one-token loop, all 12: without drafts, with drafts, and with 4, 6 or 12 requests at once. One, four and
  eight chats write 85, 142 and 194 tokens/s in total (means of three runs) instead of 52 (one run each). A
  step with sampled rows reads the whole output matrix once more for every 8 rows. Tokens beyond the best 256
  are never drawn (the old loop: 64, or `top_k` up to 128). A presence or frequency penalty, a prompt of one
  token and one that ends with an image select the old loop, one token per step and one chat at a time.
- **Greedy token without full logits.** A scan of the high four bits gives every row a
  logit estimate and an upper bound on its error (Cauchy-Schwarz over the dropped bits).
  Rows that could still win are recomputed from all eight bits. The bound includes float
  rounding, and a row with a NaN or infinite estimate is always recomputed. The result equals
  the argmax of the full output matrix.

## Kept starts of prompts

The next request of a conversation begins with the text of the one before. The session therefore keeps
its state (caches, recurrent state, last convolution inputs, the drafter's cache) at two places of a prompt:
at the last whole chunk that ends at least 16 tokens before the end, and where the prompt leaves
an earlier one, for example after a shared system prompt. A later prompt that begins with exactly the same
tokens, and one more after them, loads the longest such state and runs only the rest.

- **Same bits.** A kept state ends on a multiple of 128 tokens, so the rest of the prompt runs in the same chunks,
  with the same kernels, as without it. States are copies. Tokens are compared one by one, not by a hash.
  The one token more is needed because the drafter's last entry is made from it.
- **Memory.** A state takes about 66 MB plus 11 KB per token. At most 16 are kept, and at most `LINFER_REUSE_MIB` MiB
  in all (default 1024; 0 keeps none). The least recently used one goes first. If the device has no memory left, nothing is kept.
- **Not used** for prompts with images, with the DFlash drafter (without `--parallel`), or if the request says `"cache_prompt": false`.
- `usage.prompt_tokens_details.cached_tokens` counts the tokens that were not run again. `prefill_tok_s` counts only the others.
- The time of an answer tells a client whether another one sent the same start before. Set `LINFER_REUSE_MIB=0`
  if clients must not learn that about each other.

## Parallel chats

`--parallel N` (1 to 64, default 1) lets N completions run at the same time. Each chat may get a
slot with its own caches and states, about 200 MB. The slots are allocated at the start.

- A chat that is alone keeps the session and decodes with drafts, as without the option.
- When another request arrives, the chat moves to a slot after its current step and stays there
  until it ends.
- A shared step runs the next token of every chat in a slot. With up to 8 chats it also runs
  drafts: the drafter extends all chains together, one token per pass. The probability that a
  chain is right must reach `0.2 + 0.05 n` with `n` chats for a draft to join, and 1.3 times that
  for the chain to grow on. After a step with more than 8 chats, those chats stay without drafts
  until they end. Lean accepts drafts with `verifyMtpDraft`, as for a single chat.
- Rejected rows leave no trace: positions and pending updates count only accepted tokens, and the
  rings of older convolution inputs are long enough that no row replaces one still in use.
- A shared step starts when every chat in a slot has asked for its next token.
- New prompts run on the session, one at a time. After each prompt chunk the slots get one step.
- The lock is first come, first served, so no request waits for another one to finish unless
  all N places are taken.
- A bad token or a full context fails only its own request. A driver error ends all.

Shared steps use the kernels of steps of 1 to 8 tokens, or others with the same order of sums. The
text of a chat must therefore not depend on the other chats. The tensor-core kernels of prompt chunks add
in another order, so shared steps never use them, not even with more than 8 rows.

## Limits

- 65,536 positions for prompt and output together, or `LINFER_MAX_CONTEXT` from 2,048 to 131,072, also for each parallel
  chat. A longer request is an error.
- One session per process. One request at a time unless `--parallel` is set.
- Engram page checksums are not verified on this path. The CPU path verifies them.
- `evalPerplexity` writes no trace on this path.

## Evidence boundary

The kernels, the driver JIT and the address arithmetic are trusted. No Lean theorem covers
them. The output is **not bit-identical to the CPU engine**: rounding differs, and a changed
last bit can move an 8-bit activation code. Within this engine, the tokens and
logits after a prompt must not depend on the number of tokens per step (1 to 8), on rejected
drafts or on when recurrent updates are applied. Prompt chunks of more than 8 tokens use
other kernels with a different order of sums, so the chunk size can change a last bit.

`tests/cuda_resident.sh` runs the host logic under ASan and UBSan against a scripted
driver: malformed containers, positions, rejected drafts, staging reuse, refused requests,
sticky driver errors, kept prompt starts (every buffer, both cache formats) and parallel chats. Twelve threads that share the session also run under TSan.
It executes no kernel. `tests/cuda_head.sh` needs a GPU: it compares the two-stage output head
with the argmax of the full product on 202 random and crafted cases (NaN and infinite scales
and activations, huge scores, ties, large terms that cancel). `tests/cuda_attention.sh` also needs a
GPU: it checks that the attention kernels of prompt chunks (four query heads per block, eight with
8-bit keys and values) give the same bits as the usual ones in 354 cases. It also compares the 8-bit
kernel for written tokens, for one chat and for parallel chats, with plain C in double precision (180 cases: plain, quantized and
rotated outputs). `tests/cuda_experts.sh` does the same for the expert
kernels of prompt chunks (up to 16 tokens per expert, two weight rows per thread) in 40 cases.
`tests/cuda_parallel.sh` runs five chats at different
positions for 24 steps of 1 to 8 rows per chat, of which a part is rejected, and compares every output and state of the four slot kernels with the
single-chat kernels. It does the same for a step of 64 rows through the hyper-connection kernels
and checks that nothing is written past their buffer. CI runs none of the four. Other kernel evidence is recorded with
each change.
