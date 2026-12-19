/-!
# Bean.Layout — Tightened Layout, Swizzle, Bank-Conflict, and Bounds/Alignment Algebra

Explicitly enforces all tightened verification obligations:
  1. Swizzle correctness = involution AND domain closure (`i < slab → swz i < slab`).
  2. Bank-conflict freedom = per-instruction phase bank check using concrete byte addresses,
     instruction widths (`4/8/16` bytes), warp execution phases, and broadcast semantics.
  3. Fragment output coverage = exact 1-to-1 bijection (race-free & complete).
  4. Vectorized GMEM bounds & alignment = `u64` offset + tail (`idx + W ≤ limit`) + alignment.
-/

namespace Bean

/-- CuTe-style XOR swizzle `Swizzle<B, M, S>` with bit-disjointness `S ≥ B`.
    Modified bits `[M, M + B)` are disjoint from source bits `[M + S, M + S + B)`,
    guaranteeing `sw.apply (sw.apply i) = i` for all `i : Nat`. -/
structure Swizzle where
  B : Nat
  M : Nat
  S : Nat
  hSB : S ≥ B := by omega

def Swizzle.apply (sw : Swizzle) (idx : Nat) : Nat :=
  let mask := ((1 <<< sw.B) - 1) <<< sw.M
  Nat.xor idx ((idx >>> sw.S) &&& mask)

/-- Finite domain-closure check: verifies BOTH involution AND `i < slab → swz i < slab`! -/
def checkSwizzleClosedAndInvolution (sw : Swizzle) (slabElems : Nat) : Bool :=
  (List.range slabElems).all fun i =>
    let j := sw.apply i
    j < slabElems && sw.apply j == i

/-- Sufficient algebraic condition for domain closure on arbitrary slab size:
    if `slabElems` is a multiple of `2^(M + B)`, the XOR only modifies bits `< M + B`,
    so it can NEVER jump across a `2^(M + B)` boundary! -/
def swizzleBoundaryAligned (sw : Swizzle) (slabElems : Nat) : Prop :=
  slabElems % (1 <<< (sw.M + sw.B)) = 0

/-- Per-instruction SMEM bank-conflict checker (exact 32-bank 4-byte-wide model).
    - `laneAddr : Fin 32 → Nat`: byte address accessed by each lane in the warp
    - `widthBytes`: instruction access width (`4` = LDS.32, `8` = LDS.64, `16` = LDS.128)
    - `phases`: list of lane-index lists executed simultaneously in one SMEM transaction phase
      (e.g., 1×32 for LDS.32, 2×16 for LDS.64, 4×8 for LDS.128)
    Handles broadcast: two lanes accessing the exact same byte address cause ZERO conflict.
    Two lanes accessing DIFFERENT addresses whose 4-byte bank spans overlap cause a conflict! -/
def checkPhaseBankConflictFree
    (laneAddr : Nat → Nat) (widthBytes : Nat) (phases : List (List Nat)) : Bool :=
  let words := widthBytes / 4
  if words == 0 then false else
  phases.all fun phase =>
    -- Deduplicate identical byte addresses (hardware broadcast!)
    let uniqAddrs := phase.foldl (fun acc lane =>
      let a := laneAddr lane
      if acc.contains a then acc else a :: acc) []
    -- Expand each distinct address into its touched 32-bit banks and check all banks distinct
    let banks := uniqAddrs.foldl (fun acc a =>
      let wordBase := a / 4
      let touched := (List.range words).map (fun w => (wordBase + w) % 32)
      acc ++ touched) []
    banks.all (fun b => banks.count b == 1)

/-- Standard NVIDIA warp transaction phases by instruction width. -/
def warpPhases (widthBytes : Nat) : List (List Nat) :=
  match widthBytes with
  | 4  => [List.range 32]
  | 8  => [List.range 16, (List.range 16).map (· + 16)]
  | 16 => [List.range 8, (List.range 8).map (· + 8),
           (List.range 8).map (· + 16), (List.range 8).map (· + 24)]
  | _  => [List.range 32]

/-- Exact 1-to-1 coverage & write-write race-freedom checker for a tile fragment map. -/
def checkFragBijection (lanes elems tileM tileN : Nat) (coord : Nat → Nat → Nat × Nat) : Bool :=
  let total := tileM * tileN
  if lanes * elems != total then false else
  let counts := (List.range lanes).foldl (fun acc l =>
    (List.range elems).foldl (fun a e =>
      let (r, c) := coord l e
      if r < tileM && c < tileN then
        let idx := r * tileN + c
        a.set! idx (a[idx]! + 1)
      else a) acc) (Array.replicate total 0)
  counts.toList.all (· == 1)

/-- Tightened vectorized global memory access safety predicate:
    1. `idx + vecWidth ≤ limit` (prevents vectorized tail OOB reads/writes)
    2. `(baseByte + idx * elemBytes) % (vecWidth * elemBytes) = 0` (prevents misaligned traps)
    3. `baseByte + (idx + vecWidth) * elemBytes < 2^64` (prevents u64 wraparound). -/
def vecAccessSafe (baseByte idx vecWidth elemBytes limit : Nat) : Prop :=
  vecWidth > 0 ∧
  elemBytes > 0 ∧
  idx + vecWidth ≤ limit ∧
  (baseByte + idx * elemBytes) % (vecWidth * elemBytes) = 0 ∧
  baseByte + (idx + vecWidth) * elemBytes < (1 <<< 64)

/-- If a vector access of width `W` is aligned at `baseByte` (e.g. `baseByte % (W * elemBytes) = 0`)
    and `idx = k * W` with `k * W + W ≤ limit` and `baseByte + limit * elemBytes < 2^64`,
    then `vecAccessSafe` holds unconditionally! -/
theorem vecAccessSafe_of_aligned_stride
    (baseByte k W elemBytes limit : Nat)
    (hW : W > 0) (hE : elemBytes > 0)
    (hBase : baseByte % (W * elemBytes) = 0)
    (hTail : k * W + W ≤ limit)
    (hNoOv : baseByte + limit * elemBytes < (1 <<< 64)) :
    vecAccessSafe baseByte (k * W) W elemBytes limit := by
  refine ⟨hW, hE, hTail, ?_, ?_⟩
  · have h1 : k * W * elemBytes = k * (W * elemBytes) := Nat.mul_assoc k W elemBytes
    rw [h1, Nat.add_mod, hBase, Nat.mul_mod_left, Nat.zero_add, Nat.zero_mod]
  · have hle : (k * W + W) * elemBytes ≤ limit * elemBytes := Nat.mul_le_mul_right elemBytes hTail
    omega

/-- Scalar fallback (`W = 1`) is always aligned for any `elemBytes`-aligned base pointer. -/
theorem scalarAccessSafe
    (baseByte idx elemBytes limit : Nat)
    (hE : elemBytes > 0)
    (hBase : baseByte % elemBytes = 0)
    (hBound : idx < limit)
    (hNoOv : baseByte + limit * elemBytes < (1 <<< 64)) :
    vecAccessSafe baseByte idx 1 elemBytes limit := by
  have h1 := vecAccessSafe_of_aligned_stride baseByte idx 1 elemBytes limit (by omega) hE
               (by simpa using hBase) (by omega) hNoOv
  simpa using h1

end Bean
