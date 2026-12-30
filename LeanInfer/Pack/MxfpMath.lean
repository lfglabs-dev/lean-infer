import LeanInfer.Pack.Nvfp4Math

/-!
# `LeanInfer.Pack.MxfpMath` — Pure Integer/Dyadic Model of OCP `MXFP4` / `MXFP8` (`UE8M0`), Blackwell `sm_121a` `kind::mxf4` MMA & Reversible Wide-Residual Orthogonal Projection

Total, `Float`-free mathematical model (`0 import Lean`, `0 sorryAx`, `0 native_decide`) of:
1. **OCP `UE8M0` 8-bit unsigned power-of-two block-32 scale (`0x00..0xFE`, `0xFF` NaN fail-closed)**:
   - Exact `2^127`-scaled dyadic integer decode `decodeUe8m0Dyadic e = 2^e` (`e = 127 ↦ 2^127` = `1.0`,
     strictly positive for every `e < 255`, exact power-of-two ratio `decodeUe8m0Dyadic (e + 1) = 2 * decodeUe8m0Dyadic e`).
2. **OCP `FP8 E4M3` signed 8-bit float (`0x00..0xFE` excluding `0x7F` / `0xFF` NaN)**:
   - Exact `2^9`-scaled (`512×`) signed dyadic integer decode `decodeE4m3SignedDyadic`:
     `+0` (`0x00`) and `-0` (`0x80`) decode to `0 : Int`; max normal `0x7E` / `0xFE` decode to
     `±448 × 512 = ±229376`; sign-flipping `b ↦ b + 128` (`b < 127`) negates the decoded value.
3. **`2176 B` (`17 × 128 B`) `mxfp4Tile` & `4224 B` (`33 × 128 B`) `mxfp8Tile` `64 × 64` Super-Tiles**:
   - `mxfp4Tile`: `[0, 2048)` packed `E2M1` nibbles + `[2048, 2176)` (`128 B`) `64 × 2` block-32 `UE8M0` scales.
   - `mxfp8Tile`: `[0, 4096)` `FP8 E4M3` bytes + `[4096, 4224)` (`128 B`) `64 × 2` block-32 `UE8M0` scales.
   - Zero alignment-padding waste (`2176 % 128 = 0`, `4224 % 128 = 0`).
4. **GB10 Blackwell `sm_121a` `mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`**:
   - Uses the exact same `sm121aMmaFp4` 32-lane warp register order on nibbles (`row = 16·tileM + 8·mHalf + gid`,
     `col = 32·kHalf + 8·tid + nib`), with block-32 `UE8M0` scale index `kHalf ∈ Fin 2` (`col / 32 = kHalf`).
5. **Reversible Zero-Requantization Orthogonal Projection (`Phase 3` refusal-direction adapter)**:
   - Integer/fixed-point model `projectOutScaled scale x u alpha` of $P_{u,\alpha}(x) = x - \alpha \frac{\langle x, u \rangle}{\|u\|^2} u$:
     * At $\alpha = 0$, $P_{u,0}(x) = x$ identically (bit-exact immutable base model recovery).
     * At full strength ($\alpha = \text{scale} = \|u\|^2$), $\langle P_{u,\text{scale}}(x), u \rangle = 0$ (exact direction annihilation).
     * For every vector orthogonal to $u$ ($\langle v, u \rangle = 0$), $P_{u,\alpha}(v) = v$ for all $\alpha$ (zero collateral perturbation on orthogonal features).
-/

namespace LeanInfer.Pack

/-- Total byte size of one `64 × 64` `mxfp4Tile` super-tile (`17 × 128 = 2176 B`). -/
def mxfp4SuperTileBytes : Nat := 2176

/-- Total byte size of one `64 × 64` `mxfp8Tile` super-tile (`33 × 128 = 4224 B`). -/
def mxfp8SuperTileBytes : Nat := 4224

/-- Block-32 `UE8M0` scale section byte size per `64 × 64` super-tile (`64 × 2 = 128 B`). -/
def mxfpUe8m0ScaleBytes : Nat := 128

/-- Fail-closed recognizer for valid non-NaN OCP `UE8M0` exponent scale bytes (`0x00..0xFE`; `0xFF` is NaN). -/
def validUe8m0ScaleByte (b : Nat) : Bool :=
  decide (b < 255)

/-- Exact `2^127`-scaled dyadic integer value of an OCP `UE8M0` scale byte `e ∈ 0..254`:
    represents `2^(e - 127) × 2^127 = 2^e` (`e = 127 ↦ 2^127`, corresponding to `1.0`). -/
def decodeUe8m0Dyadic (e : Nat) : Nat :=
  2 ^ e

/-- Exact `2^9`-scaled (`512×`) signed integer value of a non-NaN OCP `FP8 E4M3` byte (`b % 128 < 127`). -/
def decodeE4m3SignedDyadic (b : Nat) : Int :=
  let mag := Int.ofNat (decodeUe4m3Dyadic (b % 128))
  if (b % 256) < 128 then mag else -mag

/-- Bit offset `[bitOff, bitOff + 4)` of `E2M1` nibble `(r, c)` inside a `2176 B` `mxfp4Tile` super-tile. -/
def mxfp4NibbleBitOffset (r c : Fin 64) : Nat :=
  (r.val * 64 + c.val) * 4

/-- Byte offset of block-32 `UE8M0` scale `(r, blk32)` (`blk32 ∈ Fin 2`) inside a `2176 B` `mxfp4Tile` super-tile. -/
def mxfp4ScaleByteOffset (r : Fin 64) (blk32 : Fin 2) : Nat :=
  2048 + r.val * 2 + blk32.val

/-- Byte offset of `FP8 E4M3` element `(r, c)` inside a `4224 B` `mxfp8Tile` super-tile. -/
def mxfp8ElemByteOffset (r c : Fin 64) : Nat :=
  r.val * 64 + c.val

/-- Byte offset of block-32 `UE8M0` scale `(r, blk32)` (`blk32 ∈ Fin 2`) inside a `4224 B` `mxfp8Tile` super-tile. -/
def mxfp8ScaleByteOffset (r : Fin 64) (blk32 : Fin 2) : Nat :=
  4096 + r.val * 2 + blk32.val

/-- Mathematical row-major block-32 scaled dot product for row `r : Fin 64` of an `mxfp4Tile` super-tile:
    `∑_{c < 64} decodeE2m1Twice(code[r, c]) * blockScale[r, c / 32] * x[c]`. -/
def mxfp4SuperTileRowDot
    (codes : Fin 64 → Fin 64 → Fin 16)
    (blockScale : Fin 64 → Fin 2 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  sumFin 64 (fun c =>
    let blk32 : Fin 2 := ⟨c.val / 32, by omega⟩
    decodeE2m1Twice (codes r c) * blockScale r blk32 * x c)

/-- GB10 Blackwell `sm_121a` `kind::mxf4` (`m16n8k64 ... scale_vec::2X ... ue8m0`) warp-quad dot product
    for row `r : Fin 64`, reading physical register-order nibbles via `layoutEncode .sm121aMmaFp4`
    and applying block-32 scale `blockScale r kHalf`. -/
def sm121aMxfp4WarpStorageRowDot
    (physCodes : Fin 4096 → Fin 16)
    (blockScale : Fin 64 → Fin 2 → Int)
    (x : Fin 64 → Int)
    (r : Fin 64) : Int :=
  let tileM : Nat := r.val / 16
  let mHalf : Nat := (r.val % 16) / 8
  let gid   : Nat := r.val % 8
  sumFin 2 (fun kHalf =>
    blockScale r kHalf *
      sumFin 4 (fun tid =>
        sumFin 8 (fun nib =>
          let physIdx : Fin 4096 :=
            ⟨tileM * 1024 + (4 * gid + tid.val) * 32 + (2 * kHalf.val + mHalf) * 8 + nib.val, by omega⟩
          let col : Fin 64 := ⟨32 * kHalf.val + 8 * tid.val + nib.val, by omega⟩
          decodeE2m1Twice (physCodes physIdx) * x col)))

/-- Integer dot product over `Fin n`. -/
def intVecDot (n : Nat) (x y : Fin n → Int) : Int :=
  sumFin n (fun i => x i * y i)

/-- Reversible zero-requantization directional projection over `Fin n` (scaled by `normSq = ‖u‖²`):
    `(normSq * x_i) - alpha * (⟨x, u⟩ * u_i)` where `alpha = 0` yields `normSq * x` (exact identity)
    and `alpha = 1` with unit-scaled `normSq = ⟨u, u⟩` yields exact orthogonality to `u`. -/
def projectOutDirectionScaled (n : Nat) (normSq alpha : Int) (x u : Fin n → Int) : Fin n → Int :=
  let xu := intVecDot n x u
  fun i => normSq * x i - alpha * xu * u i

/-- A batch of `M` rows from different chats, each projected with the strength `alpha m` of its own chat. -/
def projectOutRows (M n : Nat) (normSq : Int) (alpha : Fin M → Int) (x : Fin M → Fin n → Int)
    (u : Fin n → Int) : Fin M → Fin n → Int :=
  fun m => projectOutDirectionScaled n normSq (alpha m) (x m) u

/-- 3-stream Wide Residual retention factor in integer basis points (`scale = 1000`, `maxForgetBp ≤ 1000`,
    `sigNegBp ∈ [0, 1000]` representing `1000 · σ(-retention_logit)`):
    `retentionBp = 1000 * 1000 - maxForgetBp * sigNegBp ∈ [(1000 - maxForgetBp) * 1000, 1000000]`. -/
def wideResidualRetentionMillionths (maxForgetBp sigNegBp : Nat) : Nat :=
  1000000 - maxForgetBp * sigNegBp

end LeanInfer.Pack
