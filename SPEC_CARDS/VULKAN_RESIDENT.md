# Resident Vulkan session for Qwen4

This card covers `vulkan/`, the Vulkan side of the `linfer_resident_session_*` exports of
the host shim, and the `LINFER_RESIDENT` switch. The session logic in Lean is shared with
[the CUDA engine](CUDA_RESIDENT.md): same exports, same `generateTokens` and
`evalPerplexity` paths, drafts accepted by `verifyMtpDraft` alone.

## Invocation

    python3 -B vulkan/embed.py .lake/build/vulkan      # needs glslangValidator, or GLSLANG=path
    lake build -R -KlinferVulkan=1 linfer-serve        # needs the Vulkan headers

| variable | meaning |
|---|---|
| `LINFER_RESIDENT` | `vulkan` or `cuda`. Unset keeps the CPU engine; any other value is an error. `LINFER_CUDA_RESIDENT=1` still means `cuda` |
| `LINFER_VULKAN_GUARD` | path of the thermal status file, or `off` for no guard at all. Required |
| `LINFER_VULKAN_CACHE_MIB` | expert cache, 384 to 2047, default 1024 |
| `LINFER_VULKAN_DRIVER` | loader or driver library, default `libvulkan.so.1`. The first device it reports is used |
| `LINFER_VULKAN_QUEUE_AHEAD` | `1` turns on queue-ahead, below. Default `0` |
| `LINFER_VULKAN_PREFETCH` | `1` reads experts before they are asked for, below. Default `0` |

There is no fallback to the CPU. A failed driver call, a failed read or a memory stop ends
the session: the first cause is kept, reported by every later call, and the GPU memory is
given back. Two failures keep the memory until the process exits, because something may still
write to it: a GPU that is lost or does not answer within 60 s, and reads that the kernel never finishes.

A refused request (too long, bad token, call out of order, hot device) submits nothing and
leaves the session usable. One case differs: a prompt is checked again before each chunk of 32
tokens. If the device got hot, the earlier chunks have run, the session is reset to empty and the
prompt must be sent again.

## Data flow

The device shares memory with the CPU. Dense weights (about 1.7 GB), caches and states stay in GPU
buffers. Experts are read from the model file with direct reads into a cache that
evicts the least recently used one. Embedding rows and Engram pages are read per token.

A step is one submission per layer. The GPU computes the router logits and signals an
event; the CPU picks the eight experts, reads the missing ones and submits the next
layer, which starts with those experts. By default no submission waits for the CPU, so a
process that dies leaves no waiting work on the GPU.

**Queue-ahead** submits the next layer before its experts are read; it waits for an event
that the CPU sets. The GPU queue never drains, so its clock stays up. **This breaks a rule of the
Vulkan specification**: VUID-vkSetEvent-event-09543 forbids the host to set an event that a
pending command buffer waits for. It is therefore off by default and refused on every driver but
Mesa's Adreno driver, which implements the wait as a memory poll. If the process
is killed in the middle of a step, the GPU waits until the kernel driver resets it.

**Prefetch** guesses experts in verify steps, not in prompts or drafts. From layer 1 on, the state
that enters layer `l` also goes through the router paths of layers `l` and `l + 1`, with the
high four bits of their `mhc.down` matrices. Per token, the best eight of the first guess and
the best six of the second are read while the CPU waits for the real router logits, two experts at
a time. A guess only decides what is in the cache: the experts that run are always
chosen by the exact router, and a layer waits for all of its own. Wrong guesses cost flash reads
and may evict an expert that is needed later.

**Output head.** The 8-bit output matrix is stored with the high four bits of its weights
apart from the low four, plus one rounded-up norm per row and group for the part that the high bits
leave out (1.5 % more bytes). Greedy decoding needs the best token, not all logits. The GPU scores
every row from the high bits and bounds the error by Cauchy-Schwarz. It then scores exactly only the rows
whose upper bound reaches the exact score of the best coarse row. The result is the greedy
token of the full product, the lowest index among equals. NaN never wins, and a row or threshold
that is not finite excludes nothing. The slack for rounding is relative to the sum of the absolute
terms, so it also holds for large and cancelling scores. How many rows remain depends on the
input, so that pass is an indirect dispatch whose size the GPU writes. A request for logits runs the full
product. Drafts use the high bits of the first 65,536 rows without a correction: a draft may be
wrong, the verified text may not.

Prompts run in chunks of 32 tokens. Convolution inputs live in rings of 64 positions,
recurrent updates of up to 16 tokens wait in a list, so a rejected draft leaves no trace.

## Guards

A thread samples the kernel's counters every 0.2 s and never signals another process. It
stops the session when, within one second, all tasks stalled on memory for over 150 ms.
Outside the load it also stops when some task stalled for over 100 ms in one second,
under 1850 MiB are available, or swap-out goes on for over 5 s. An idle session is freed at
once, a running one before its next submission.

The thermal file is rewritten every few seconds by a process that can ask Android; its first number
is the thermal status. Status 3 or more, or a file older than 20 s, refuses requests.

Before the GPU buffers are allocated, the engine frees that much memory slowly. Where the
driver allows it, buffers are built from 2 MiB memories: one large memory
needs a large contiguous page table, and searching for one stalls every process.

## Limits

- One model shape: Qwen4-35B-A3B with the 20B Engram and one MTP layer. Every tensor's name,
  format, shape, alignment and file span is checked before the driver is loaded.
- Experts have 2 or 3 bits per layer (`exp_gu` and `exp_dn` within a layer must share one width). When
  widths vary across layers or differ in the drafter, 32 slots of the cache are reserved for the drafter.
  Hyper-connection `up` matrices have 4 or 8
  bits. The token embedding has 4 bits and may be stored in the Hadamard-64 basis or not. Every other
  matrix below 8 bits must be stored in that basis, 8-bit matrices must not.
- 2,048 positions, one session per process, one request at a time (`--parallel` is refused). Speculative
  MTP decoding is greedy; non-zero `temperature` requests decode one token per step from exact `V_LOGITS`.
- Vulkan 1.3 with integer dot products, 22 storage buffers per stage, workgroups of 512 x 1 and
  8 x 32, and a compute queue in queue family 0. All of it is checked. Linux with `io_uring`, direct reads and memory pressure counters.
- Engram page checksums are not verified on this path. The CPU path verifies them.

## Evidence boundary

The shaders, the GLSL compiler, the driver and the address arithmetic are trusted. The error
bound of the output head and its margin for rounding are part of the shaders. No
Lean theorem covers any of this. The output is **not bit-identical to the CPU or CUDA
engine**: rounding differs. Within this engine, the text must not depend on the draft width,
on the cache size, on prefetch or on rejected drafts.

`tests/vulkan_resident.sh` runs the host side under ASan and UBSan against a scripted driver:
malformed containers, wrong shapes, direct reads, reads that never finish, eviction, routing with NaN
logits, step positions, refused requests, driver errors, a lost device and every guard rule. It checks
the weight and destination span of each matrix product. It executes no shader.
`tests/vulkan_head.sh DRIVER` needs a Vulkan device: it compares the two-stage head with the full product
on random and crafted matrices with NaN, infinities, ties and large terms that cancel.
Other shader evidence is recorded with each change.
