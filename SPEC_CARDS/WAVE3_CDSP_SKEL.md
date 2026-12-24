# Spec Card — Wave 3 (CDSP Skeleton): Hexagon v79 Unsigned-PD FastRPC, HVX GEMV & Doorbell

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/cdsp-hvx-fast` off `origin/main` at `7620411`.
- **Files:**
   - `c/linfer_cdsp_skel.c` (326 LOC, `-Wall -Wextra -Werror`, line + FNV-1a-64 locked in `TRUSTED.md`)
   - `c/hexagon_skel.lds` (25 LOC, classic 3-PHDR QuRT linker script, line + FNV-1a-64 locked in `TRUSTED.md`)
   - `c/linfer_host_shim.c` (204 LOC, host `dlopen("libcdsprpc.so")` FastRPC bindings, line + FNV-1a-64 locked in `TRUSTED.md`)
   - `LeanInfer/Host/OdirectFfi.lean` (the only `@[extern]` module; also binds `linfer_cdsp_{open,probe,gemv,close}`)
   - `LeanInfer/Host/CdspFastrpc.lean` (`CdspHandle`, `CdspProbeReceipt`, `openCdsp`, `probeCdsp`, `gemvCdsp`, `closeCdsp`)
   - `TRUSTED.md`

### Spec Card: Hexagon v79 Unsigned-PD Skeleton (`c/linfer_cdsp_skel.c`, `c/hexagon_skel.lds`)

- **Intent & violation harm:** Links the Lean-emitted freestanding `hexagon-unknown-none-elf` LLVM IR (`moe.o`, `deltanet.o`, `qsa.o`) into a loadable Qualcomm Hexagon v79 (`Flags: 0x79`) FastRPC unsigned-PD shared object (`liblinfer_cdsp_skel.so`) using pure open-source LLVM 23 (`--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b`) with zero Qualcomm Hexagon SDK headers or libraries. Without the 3-PHDR `FILEHDR PHDRS` layout QuRT's `fastrpc_shell_unsigned_3` refuses to load the skel. Without bounds validation on `pra[]`, `rows`/`cols`/`fmt`, and Method 2 arena offsets, a malformed invocation could read out of bounds.
- **Requirement mapping:**
  - `R1` (3-PHDR QuRT ELF layout: `PT_LOAD R E` at offset `0`, `PT_LOAD RW`, `PT_DYNAMIC`; zero `NEEDED` libraries; only weak HAP/QuRT imports) → `c/hexagon_skel.lds`, `c/linfer_cdsp_skel.c`
  - `R2` (Method `0`: acquires 8 MB VTCM via `HAP_request_VTCM`, queries `qurt_hvx_get_units`, invokes Lean-emitted `linfer_cdsp_moe_pingpong`, `linfer_cdsp_deltanet_chunk`, `linfer_cdsp_qsa_block4_flash`, releases VTCM, returns call-count receipt) → `linfer_cdsp_skel_handle_invoke`
   - `R3` (Method `1`: validates `fmt ≤ 3`, `0 < rows, cols ≤ 65536`, multiples of 64, and `w_len`/`x_len`/`y_len`; stages `x` in 8 MB VTCM; runs `FWHT_64` for `HQ3_HAD`/`HQ2_HAD`; quantizes each column tile once into a 128 B `xb` (bytes `0..31` even lanes, `32..63` odd lanes, `64..127` zero) in VTCM only when `((uintptr_t)vtcm & 127) == 0`, or in `.bss` when `col_tiles ≤ 64`, else returns `-4`; non-finite activations quantize as `0` and a non-finite `amax` is clamped; executes HVX only when `qurt_hvx_lock` and `qurt_hvx_unlock` both resolve and `qurt_hvx_lock(1)` (`QURT_HVX_MODE_128B`) returns `0`, otherwise returns `-10` and never issues `vrmpy`. HQ4 splits nibbles with `vlsrw` by 4 and `& 0x0F` (`((uint32_t)w >> 4) & 0x0F0F0F0F`), then `vrmpybusv(lo, xb) + vrmpybusv(hi, vror(xb, 96))` with no shuffle. Bit-plane codes stay a 128 B `idx` passed to `vrmpybusv` with no `vlut` rewrite. `hvx_sum_words` is a 4-step `vror`+`vaddw` tree (`32, 16, 8, 4` bytes) and one `V6_extractw_128B` at byte offset `0`. Single-threaded: `qurt_thread_attr_t` is SDK-layout-specific and is not guessed) → `gemv_supertiles`
   - `R4` (Method `2`: one shared 64 B `DoorbellState` (56 B payload + `pad[2]`) plus one uncached `rpcmem` arena (`RPCMEM_FLAG_UNCACHED`); acquires 8 MB VTCM once for the loop and releases it on every exit; initializes `seen` from the current `seq` so a stale value cannot fire on re-entry; polls `seq` with `dmpause` until `cmd == 0xFFFFFFFF` or the idle-spin cap; reads `fmt`/`rows`/`cols`/`had_block`/`w_off`/`x_off`/`y_off` once; `cmd == 1` dispatches `gemv_supertiles`, any other `cmd` returns `-11`; every offset and length checked in `uint64_t` with 4 B alignment; `done_seq` is stored with `__ATOMIC_RELEASE` on the shutdown, unknown-cmd, bad-offset, and success paths) → `doorbell_loop`
   - `R5` (host FastRPC: `dlopen("libcdsprpc.so", RTLD_NOW)` by bare name; `remote_session_control(2, {3, 1}, 8)` then `remote_handle64_open`; Method 0 probe into 32 bytes; Method 1 GEMV with `rows` a positive multiple of 64 and at most 65536, `y` of `rows * 4` bytes; empty URI and a missing library are `IO.userError`, never a crash) → `linfer_cdsp_open`, `linfer_cdsp_probe`, `linfer_cdsp_gemv`, `linfer_cdsp_close`, `LeanInfer.Host.CdspFastrpc`
- **HVX numerical check:** `LeanInfer.Cpu.testHvxGemvCosine` (`linfer-cpu-test`) models the same int8 `vrmpy` group dot. Measured cosine against the scalar FP32 group dot: `HQ4 0.999978`, `HQ8 0.999995`, `HQ3_HAD 0.999990`, `HQ2_HAD 0.999994` (gate `>= 0.9999`). The same test requires the `vlsrw >> 4 & 0x0F0F0F0F` even/odd HQ4 formula to match `hvxGroup` with `Δ = 0` over 64 groups.
- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** The Lean-emitted schedules (`moe.o`, `deltanet.o`, `qsa.o`) are lowered from proved contracts (`0 sorryAx`).
  - **Unchecked (TCB):** `c/linfer_cdsp_skel.c`, `c/hexagon_skel.lds`, and the host FastRPC exports in `c/linfer_host_shim.c` / `LeanInfer/Host/OdirectFfi.lean` (locked in `TRUSTED.md` by line count + FNV-1a-64 hash; host shim compiled with `-Wall -Wextra -Werror`). The HVX path quantizes activations to int8, so it matches the scalar FP32 GEMV only up to the cosine gate above, not bit-exactly. On a host without `libcdsprpc.so`, `linfer-host-test` only checks the negative paths (`openCdsp ""` and `openCdsp "file:///..."`).

### Reversed Hexagon v79 HMX Instruction Set & QuRT Resource Protocol (`reversed`)

Upstream open-source LLVM (`clang 18..23`, `--target=hexagon-unknown-none-elf -mcpu=hexagonv79`) omits Qualcomm's undocumented HMX (Hexagon Matrix eXtensions) coprocessor opcodes. The encodings and QuRT lifecycle below are **reversed** from `SM8750` Hexagon v79 CDSP binaries (`libggml-htp-v79.so` and `/vendor/dsp/cdsp/fastrpc_shell_unsigned_3`) and gated behind dynamic weak-symbol resolution in Method 5 (`hmx_v79_fp16_crouton_reversed` / `hmx_v79_probe_and_bench`):

1. **Power Rail & QuRT `compute_resource` Lifecycle (`reversed`):**
   - `HAP_power_set(&ctx, req)` request type `req[0] = 0x0E` (`HAP_power_set_HMX`): `req[0x08] = 1`, `req[0x09] = 1`, `req[0x0A] = 1`, `req[0x0E] = 2`.
   - `compute_resource_attr_init_v2(attr, 0xA0, 0x300)` (fallback `compute_resource_attr_init(attr)` on a 256-byte `attr` buffer), `compute_resource_attr_set_serialize(attr, 0)`, `compute_resource_attr_set_vtcm_param_v2(attr, bytes, bytes, bytes)`, `compute_resource_attr_set_hmx_param(attr, 1)`. **Critical invariant (`reversed` from `fastrpc_shell_unsigned_3 @ 0x8e178`):** `attr[0x16]` (`cache_mode`) **must remain `0`**; setting `cache_mode = 1` causes `compute_resource_acquire` to skip writing `g_active_hmx_ctx_id` (`0x14e2c0`), making `compute_resource_hmx_lock` reject with `1`.
   - `ctx = compute_resource_acquire(attr, 1000000)` (`!= 0`), `compute_resource_attr_get_vtcm_ptr_v2(attr, &vtcm_ptr, &vtcm_sz)` (`== 0`).
   - Per HMX burst: `compute_resource_hmx_lock(ctx) == 0` (invoking `qurt_hmx_lock` -> `trap0(#0x1d)` with `r5=0`) -> issue HMX opcodes -> `syncht` (`0xa840c000`) -> `compute_resource_hmx_unlock(ctx)` (`trap0(#0x1d)` with `r5=1`) -> `compute_resource_release(ctx)`.
   - **Live SM8750 CDSP v79 unsigned-PD verification receipt (Method 5):** `exact_5c00 = 1024/1024`, `2048` iterations of `32×32×1024` FP16 MAC in `21,655` XO ticks (`1,127.9 us`, **`3,808.05 GFLOPS` / `3.81 TFLOPS`** sustained FP16), `0 adsp_ssr`.
2. **256-Byte VTCM Scale/Bias Descriptor (`reversed`):**
   - 256-byte aligned VTCM block: bytes `0..127` hold `32 × uint32_t` per-column FP16 scale words (`0x00003C00` = `1.0` in IEEE binary16); bytes `128..255` hold `32 × uint32_t` bias words (`0x00000000`). Low 2 bits of `Rs` select descriptor slot `0..3`.
3. **32-Bit Hexagon v79 HMX Instruction Encodings (`reversed`):**

| Mnemonic (`reversed`) | FP16 Encoding | INT8 (`w8a8_sm`) Encoding | Semantics |
| --- | --- | --- | --- |
| `hmx.bias.ld(Rs)` | `0x9200c3fe \| (Rs << 16)` | `0x9200c3fe \| (Rs << 16)` | Load 256 B scale/bias block at `Rs & ~0xFF` into slot `Rs & 3` (`0x9203c3fe` for `r3`). |
| `hmx.acc.clr` | `0xa6e0c013` | `0xa6e0c011` | Zero the internal 32×32 HMX accumulator (`hmacc := 0`). |
| `hmx.act.ld(Rs, Rt)` | `0x920040e2 \| (Rs << 16) \| (Rt << 8)` | `0x920040e1 \| (Rs << 16) \| (Rt << 8)` | Stream `K` (`1..32`) 2048 B activation croutons from VTCM `[Rs .. Rs + Rt]`, `Rt = (K << 11) - 1` (`0x920e49e2` for `r14, r9`). |
| `hmx.wgt.mac(Rs, Rt)` | `0x9200e0ef \| (Rs << 16) \| (Rt << 8)` | `0x9200e0e8 \| (Rs << 16) \| (Rt << 8)` | Stream `K` (`1..32`) 2048 B weight croutons from VTCM `[Rs .. Rs + Rt]` and multiply-accumulate (`0x920de9ef` for `r13, r9`). |
| `hmx.scale.sel(Rs, Rt)` | *(implicit in FP16)* | `0xa6e0c010 \| (Rs << 16) \| (Rt << 8)` | Select sub-tile scale bank (`0x8001, 0x9002, 0xA001, 0xB002`) prior to INT8->FP16 drain. |
| `hmx.out.st(Rs, Rt)` | `0xa6e0e004 \| (Rs << 16) \| (Rt << 8)` | `0xa6e0c019 \| (Rs << 16) \| (Rt << 8)` | Drain 2048 B (`32×32` FP16) output crouton to VTCM `Rs` (`0xa6ece804` for `r12, r8=0`). |

