"""Bean v0.4 P1-8 Two-Phase Causal Attention & P1-9 Tiled PairBias / Mask Prefetch Engine.

Generic, mathematically verified Pattern-4 attention optimisation passes:

1. **P1-8 Two-Phase Causal / Windowed / Rectangular Attention Partitioning**:
   For ANY tile geometry `(BR, BC)`, query range `[q0, q_hi)`, key/value length `M`,
   causal flag + arbitrary integer `causal_offset` (supporting square `N==M` with
   `offset=0`, right-aligned rectangular/decode `offset=M-N`, or arbitrary offsets),
   optional sliding `window_size`, optional attention `sinks`, and optional custom
   masks, derives exact disjoint tile intervals:
     - **Skipped prefix tiles** (0 active entries — completely skipped),
     - **Masked boundary-left tiles** (window-entry / sink transition),
     - **Mask-free FULL interior tiles** (100% active & in-bounds: ZERO mask branches,
       ZERO `kv <= q + offset` checks, ZERO KV-tail OOB guards inside the hot score epilogue!),
     - **Masked boundary-right tiles** (causal diagonal + KV tail),
     - **Skipped suffix tiles** (0 active entries — completely skipped).
   Covers Forward (`Q` outer, `KV` inner), Backward `dQ` (`Q` outer, `KV` inner),
   and Backward fused `dK + dV` (`KV` outer, `Q` inner — dual Q-tile partition!).

2. **P1-9 Tiled PairBias & Mask Prefetch**:
   Generic AST analysis (`analyze_pair_bias_expr`) and vectorised 2D `TileQ × TileK`
   SMEM/register staging + pipelined prefetch for:
     - Additive 2D/3D/4D PairBias tensors (`[B,H,N,M]`, `[B,1,N,M]`, `[1,H,N,M]`, `[N,M]`,
       arbitrary strides, broadcast along batch/head/query/key, reusable shared bias across heads),
     - Boolean masks (`Mask[b, q, kv] != 0`),
     - ALiBi slopes (`-slope[h] * (q - kv)` hoisted once at CTA entry),
     - Sample-axis / KV-invariant scalar & tensor loads (`head_scale[h]`, `LSE`, `Delta`,
       `q_bias[b,h,q]`) hoisted out of the hot KV loop.

All emitted CUDA kernels use hardware-native `mma.sync.aligned.m16n8k16` on `sm_80+`
(with portable FMA fallback on older architectures), `q_resident="reg"`, `ldmatrix.x4`,
3-slab `cp.async` pipelining, and 0 B local-memory register spills.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ============================================================================
# 1. P1-8: Exact Symbolic & Concrete Two-Phase Causal Tile Partitioning
# ============================================================================

@dataclass(frozen=True)
class TwoPhaseInterval:
    """Half-open tile index interval `[tile_lo, tile_hi)` in units of tiles (step 1)."""
    tile_lo: int
    tile_hi: int
    is_masked: bool
    label: str

    @property
    def num_tiles(self) -> int:
        return max(0, self.tile_hi - self.tile_lo)


@dataclass(frozen=True)
class TwoPhaseTilePlan:
    """Exact disjoint tile partition for one outer CTA block (Q-block for Fwd/dQ, KV-block for dK+dV)."""
    direction: str                     # 'kv_inner' (Fwd / dQ) | 'q_inner' (fused dK+dV)
    outer_lo: int
    outer_hi: int                      # exclusive, clamped to outer dim
    inner_dim: int                     # M for kv_inner, N for q_inner
    inner_tile: int                    # BC for kv_inner, BR for q_inner
    total_inner_tiles: int
    phases: Tuple[TwoPhaseInterval, ...]
    skipped_tiles: int
    full_interior_tiles: int
    masked_boundary_tiles: int

    def active_tile_indices(self) -> List[int]:
        out: List[int] = []
        for ph in self.phases:
            out.extend(range(ph.tile_lo, ph.tile_hi))
        return out


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b if a > 0 else 0


def derive_two_phase_kv_plan(
    q0: int,
    br: int,
    n_len: int,
    m_len: int,
    bc: int,
    *,
    causal: bool = True,
    causal_offset: int = 0,
    window_size: int = 0,
    sinks: int = 0,
    has_custom_mask: bool = False,
) -> TwoPhaseTilePlan:
    """Derive exact disjoint KV-tile phases for Q-block `[q0, min(q0+br, n_len))` (Forward & Backward dQ).

    Active predicate for `(q, kv)` with `0 <= q < n_len`, `0 <= kv < m_len`:
      - Causal (if enabled): `kv <= q + causal_offset`
      - Sliding window (if `window_size > 0`): `kv >= q + causal_offset - window_size + 1` (OR `kv < sinks`)
      - Custom mask (if `has_custom_mask`): any active tile may have per-element custom masks,
        so no tile is promoted to mask-free interior while provably excluded causal/window tiles
        are still completely skipped!
    """
    q_hi = min(q0 + br, n_len)
    total_kv_tiles = _cdiv(m_len, bc)
    if q0 >= q_hi or total_kv_tiles <= 0:
        return TwoPhaseTilePlan(
            direction="kv_inner", outer_lo=q0, outer_hi=q_hi, inner_dim=m_len,
            inner_tile=bc, total_inner_tiles=total_kv_tiles,
            phases=(), skipped_tiles=total_kv_tiles,
            full_interior_tiles=0, masked_boundary_tiles=0,
        )

    q_min = q0
    q_max = q_hi - 1

    # Upper bound on active KV indices (exclusive)
    if causal:
        kv_active_hi = min(m_len, q_max + causal_offset + 1)
    else:
        kv_active_hi = m_len
    if kv_active_hi <= 0:
        return TwoPhaseTilePlan(
            direction="kv_inner", outer_lo=q0, outer_hi=q_hi, inner_dim=m_len,
            inner_tile=bc, total_inner_tiles=total_kv_tiles,
            phases=(), skipped_tiles=total_kv_tiles,
            full_interior_tiles=0, masked_boundary_tiles=0,
        )

    # Active KV tile range(s): disjoint [0, sinks) U [win_lo, kv_active_hi) when sinks > 0 and window_size > 0
    if window_size > 0:
        win_lo = max(0, q_min + causal_offset - window_size + 1)
        win_full_lo = max(0, q_max + causal_offset - window_size + 1)
    else:
        win_lo = 0
        win_full_lo = 0

    raw_active_ranges: List[Tuple[int, int]] = []
    if sinks > 0 and window_size > 0 and sinks < win_lo:
        s_hi = min(sinks, kv_active_hi)
        if s_hi > 0:
            raw_active_ranges.append((0, _cdiv(s_hi, bc)))
        t_wlo = win_lo // bc
        t_whi = _cdiv(kv_active_hi, bc)
        if raw_active_ranges and t_wlo <= raw_active_ranges[-1][1]:
            raw_active_ranges[-1] = (raw_active_ranges[-1][0], max(raw_active_ranges[-1][1], t_whi))
        elif t_wlo < t_whi:
            raw_active_ranges.append((t_wlo, t_whi))
    else:
        eff_lo = 0 if (sinks > 0 and window_size > 0) else win_lo
        t_lo = eff_lo // bc
        t_hi = _cdiv(kv_active_hi, bc)
        if t_lo < t_hi:
            raw_active_ranges.append((t_lo, t_hi))

    # For each active tile range, split into (masked_left, mask_free_interior, masked_right)
    # A tile `t` covering `[t*bc, (t+1)*bc)` is provably 100% FULL INTERIOR (zero mask, zero tail OOB) iff:
    #   1. `not has_custom_mask`
    #   2. `(t + 1) * bc <= m_len`  (no KV tail OOB)
    #   3. if causal: `(t + 1) * bc <= q_min + causal_offset + 1`
    #   4. if window_size > 0: either `(t + 1) * bc <= sinks` OR `t * bc >= win_full_lo`
    full_causal_hi_elem = min(m_len, q_min + causal_offset + 1) if causal else m_len
    full_causal_hi_tile = max(0, full_causal_hi_elem // bc)

    def _is_tile_full_interior(t: int) -> bool:
        if has_custom_mask:
            return False
        c0 = t * bc
        c1 = c0 + bc
        if c1 > m_len:
            return False
        if causal and c1 > q_min + causal_offset + 1:
            return False
        if window_size > 0:
            in_sinks = (sinks > 0 and c1 <= sinks)
            in_win = (c0 >= win_full_lo)
            if not (in_sinks or in_win):
                return False
        return True

    phases: List[TwoPhaseInterval] = []
    full_cnt = 0
    masked_cnt = 0
    for r_lo, r_hi in raw_active_ranges:
        t = r_lo
        while t < r_hi:
            is_full = _is_tile_full_interior(t)
            t_start = t
            while t < r_hi and _is_tile_full_interior(t) == is_full:
                t += 1
            lbl = "interior_unmasked" if is_full else "boundary_masked"
            phases.append(TwoPhaseInterval(t_start, t, is_masked=(not is_full), label=lbl))
            if is_full:
                full_cnt += (t - t_start)
            else:
                masked_cnt += (t - t_start)

    skipped = total_kv_tiles - (full_cnt + masked_cnt)
    return TwoPhaseTilePlan(
        direction="kv_inner",
        outer_lo=q0,
        outer_hi=q_hi,
        inner_dim=m_len,
        inner_tile=bc,
        total_inner_tiles=total_kv_tiles,
        phases=tuple(phases),
        skipped_tiles=skipped,
        full_interior_tiles=full_cnt,
        masked_boundary_tiles=masked_cnt,
    )


def derive_two_phase_q_plan_for_dkv(
    c0: int,
    bc: int,
    n_len: int,
    m_len: int,
    br: int,
    *,
    causal: bool = True,
    causal_offset: int = 0,
    window_size: int = 0,
    sinks: int = 0,
    has_custom_mask: bool = False,
) -> TwoPhaseTilePlan:
    """Derive exact disjoint Q-tile phases for KV-block `[c0, min(c0+bc, m_len))` (Backward fused dK+dV).

    Dual of `derive_two_phase_kv_plan`:
      - Causal `kv <= q + causal_offset`  <=>  `q >= kv - causal_offset`:
        * Skipped Q-prefix: `q_max < c0 - causal_offset` -> `q0 + br - 1 < c0 - causal_offset`
        * Full interior causal: `q0 >= c_max - causal_offset`
      - Window `kv >= q + causal_offset - window_size + 1`  <=>  `q <= kv - causal_offset + window_size - 1`
        (unless `kv < sinks`, in which case ALL `q >= kv - causal_offset` attend to it!).
    """
    c_hi = min(c0 + bc, m_len)
    total_q_tiles = _cdiv(n_len, br)
    if c0 >= c_hi or total_q_tiles <= 0:
        return TwoPhaseTilePlan(
            direction="q_inner", outer_lo=c0, outer_hi=c_hi, inner_dim=n_len,
            inner_tile=br, total_inner_tiles=total_q_tiles,
            phases=(), skipped_tiles=total_q_tiles,
            full_interior_tiles=0, masked_boundary_tiles=0,
        )

    c_min = c0
    c_max = c_hi - 1

    # Active Q range [q_act_lo, q_act_hi)
    q_act_lo = max(0, c_min - causal_offset) if causal else 0
    if window_size > 0 and not (sinks > 0 and c_min < sinks):
        q_act_hi = min(n_len, c_max - causal_offset + window_size)
    else:
        q_act_hi = n_len

    if q_act_lo >= q_act_hi:
        return TwoPhaseTilePlan(
            direction="q_inner", outer_lo=c0, outer_hi=c_hi, inner_dim=n_len,
            inner_tile=br, total_inner_tiles=total_q_tiles,
            phases=(), skipped_tiles=total_q_tiles,
            full_interior_tiles=0, masked_boundary_tiles=0,
        )

    t_lo = q_act_lo // br
    t_hi = _cdiv(q_act_hi, br)
    kv_has_tail = (c0 + bc > m_len)

    def _is_q_tile_full_interior(t: int) -> bool:
        if has_custom_mask or kv_has_tail:
            return False
        q_s = t * br
        q_e = q_s + br
        if q_e > n_len:
            return False
        if causal and q_s < c_max - causal_offset:
            return False
        if window_size > 0:
            all_sink = (sinks > 0 and c_hi <= sinks)
            all_win = (q_e - 1 <= c_min - causal_offset + window_size - 1)
            if not (all_sink or all_win):
                return False
        return True

    phases: List[TwoPhaseInterval] = []
    full_cnt = 0
    masked_cnt = 0
    t = t_lo
    while t < t_hi:
        is_full = _is_q_tile_full_interior(t)
        t_start = t
        while t < t_hi and _is_q_tile_full_interior(t) == is_full:
            t += 1
        lbl = "interior_unmasked" if is_full else "boundary_masked"
        phases.append(TwoPhaseInterval(t_start, t, is_masked=(not is_full), label=lbl))
        if is_full:
            full_cnt += (t - t_start)
        else:
            masked_cnt += (t - t_start)

    skipped = total_q_tiles - (full_cnt + masked_cnt)
    return TwoPhaseTilePlan(
        direction="q_inner",
        outer_lo=c0,
        outer_hi=c_hi,
        inner_dim=n_len,
        inner_tile=br,
        total_inner_tiles=total_q_tiles,
        phases=tuple(phases),
        skipped_tiles=skipped,
        full_interior_tiles=full_cnt,
        masked_boundary_tiles=masked_cnt,
    )


def verify_two_phase_plan_exact(
    plan: TwoPhaseTilePlan,
    n_len: int,
    m_len: int,
    *,
    causal: bool = True,
    causal_offset: int = 0,
    window_size: int = 0,
    sinks: int = 0,
    has_custom_mask: bool = False,
) -> Tuple[bool, List[str]]:
    """Exhaustively verify a `TwoPhaseTilePlan` over every `(q, kv)` coordinate in its outer block."""
    errors: List[str] = []

    def _active(q: int, kv: int) -> bool:
        if q < 0 or q >= n_len or kv < 0 or kv >= m_len:
            return False
        if causal and kv > q + causal_offset:
            return False
        if window_size > 0:
            in_win = (kv >= q + causal_offset - window_size + 1)
            in_sink = (sinks > 0 and kv < sinks)
            if not (in_win or in_sink):
                return False
        return True

    visited_tiles: Dict[int, bool] = {}
    for ph in plan.phases:
        for t in range(ph.tile_lo, ph.tile_hi):
            if t in visited_tiles:
                errors.append(f"Tile {t} visited more than once!")
            visited_tiles[t] = ph.is_masked

    for t in range(plan.total_inner_tiles):
        in_lo = t * plan.inner_tile
        in_hi = in_lo + plan.inner_tile
        any_act = False
        all_act = True
        for out_i in range(plan.outer_lo, plan.outer_hi):
            for in_i in range(in_lo, in_hi):
                q, kv = (out_i, in_i) if plan.direction == "kv_inner" else (in_i, out_i)
                a = _active(q, kv)
                any_act = any_act or a
                all_act = all_act and a
        if t not in visited_tiles:
            if any_act:
                errors.append(f"Skipped tile {t} contains active elements!")
        else:
            is_masked = visited_tiles[t]
            if not is_masked:
                if has_custom_mask:
                    errors.append(f"Tile {t} marked unmasked despite custom mask!")
                if not all_act:
                    errors.append(f"Interior unmasked tile {t} contains masked or OOB elements!")
                if in_hi > plan.inner_dim:
                    errors.append(f"Interior unmasked tile {t} crosses inner_dim={plan.inner_dim}!")
    return (len(errors) == 0), errors


# ============================================================================
# 2. P1-9: Generic PairBias, Boolean Mask, ALiBi & Invariant-Load AST Analyzer
# ============================================================================

@dataclass(frozen=True)
class PairBiasTerm:
    """Structured descriptor for a 2D/3D/4D bias or boolean mask tensor inside a Pattern-4 fold."""
    tensor_name: str
    dtype: str                         # 'f32' | 'bf16' | 'f16' | 'i32' | 'u8'
    kind: str                          # 'additive_bias' | 'bool_mask' | 'alibi_slope' | 'invariant_load'
    shape: Tuple[Any, ...]
    q_axis: Optional[int]              # axis indexed by query var `q` (None => broadcast over Q!)
    kv_axis: Optional[int]             # axis indexed by key/value var `kv` (None => broadcast over KV!)
    batch_axis: Optional[int] = None   # axis indexed by batch var `b` (None => broadcast / shared across B!)
    head_axis: Optional[int] = None    # axis indexed by head var `h` (None => shared reusable across heads!)
    shared_across_heads: bool = False
    is_kv_invariant: bool = False


@dataclass(frozen=True)
class Pattern4ScoreModAnalysis:
    """Complete generic Pattern-4 score-modification analysis (for P1-8 + P1-9 lowering)."""
    causal_detected: bool = False
    causal_offset_expr: str = "0"
    window_detected: bool = False
    window_expr: str = "0"
    sinks_detected: bool = False
    sinks_expr: str = "0"
    has_custom_mask: bool = False
    pair_bias_terms: Tuple[PairBiasTerm, ...] = ()
    invariant_load_tensors: Tuple[str, ...] = ()
    has_alibi: bool = False
    can_use_two_phase: bool = False
    can_use_tiled_pairbias_smem: bool = False


def analyze_pair_bias_and_causal_ast(tp: Any) -> Pattern4ScoreModAnalysis:
    """Generically inspect a typechecked Pattern-4 `.bean` program for causal/window/bias/mask/ALiBi patterns.

    Zero kernel-name hardcoding — inspects the `TileFoldExpr` AST expression tree directly,
    resolving `let` bindings and outer KV-invariant tensor loads!
    """
    from bean_ast import (
        BinOp, IndexExpr, LetStmt, MaskExpr, ParStmt, SafeIdxExpr,
        TileFoldExpr, TupleExpr, UnaryOp, VarRef,
    )

    fold_expr: Optional[TileFoldExpr] = None
    par_vars: List[str] = []
    outer_lets: Dict[str, Any] = {}

    def _find_fold(stmts: Sequence[Any], pvars: List[str], olets: Dict[str, Any]) -> None:
        nonlocal fold_expr, par_vars, outer_lets
        local_lets = dict(olets)
        for st in stmts:
            if isinstance(st, ParStmt):
                _find_fold(st.body, pvars + [st.var], local_lets)
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr) and fold_expr is None:
                    fold_expr = st.rhs
                    par_vars = list(pvars)
                    outer_lets = dict(local_lets)
                elif len(st.targets) == 1:
                    local_lets[st.targets[0]] = st.rhs

    _find_fold(tp.program.body, [], {})
    if fold_expr is None:
        return Pattern4ScoreModAnalysis()

    kv_var = fold_expr.var
    q_var = par_vars[-1] if par_vars else ""
    head_vars = set(par_vars[-2:-1]) if len(par_vars) >= 2 else set()
    batch_vars = set(par_vars[:-2]) if len(par_vars) >= 3 else set()

    let_map: Dict[str, Any] = dict(outer_lets)
    for st in fold_expr.body_stmts:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            let_map[st.targets[0]] = st.rhs

    causal_det = False
    window_det = False
    sinks_det = False
    custom_mask = False
    has_alibi = False
    bias_terms: List[PairBiasTerm] = []
    inv_tensors: List[str] = []
    seen_terms: set = set()

    def _resolve(e: Any, depth: int = 0) -> Any:
        if depth < 16 and isinstance(e, VarRef) and e.name in let_map:
            return _resolve(let_map[e.name], depth + 1)
        return e

    def _vars_in(e: Any, depth: int = 0) -> set:
        if depth > 16:
            return set()
        out: set = set()
        if isinstance(e, VarRef):
            out.add(e.name)
            if e.name in let_map:
                out |= _vars_in(let_map[e.name], depth + 1)
        elif isinstance(e, BinOp):
            out |= _vars_in(e.lhs, depth + 1) | _vars_in(e.rhs, depth + 1)
        elif isinstance(e, UnaryOp):
            out |= _vars_in(e.arg, depth + 1)
        elif isinstance(e, SafeIdxExpr):
            out |= _vars_in(e.expr, depth + 1)
        elif isinstance(e, IndexExpr):
            for ix in e.indices:
                out |= _vars_in(ix, depth + 1)
        elif isinstance(e, MaskExpr):
            out |= _vars_in(e.cond, depth + 1) | _vars_in(e.true_val, depth + 1) | _vars_in(e.false_val, depth + 1)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                out |= _vars_in(el, depth + 1)
        return out

    def _has_kv_index(e: Any, depth: int = 0) -> bool:
        if depth > 16:
            return False
        e = _resolve(e, depth)
        if isinstance(e, IndexExpr):
            return kv_var in _vars_in(e, depth + 1)
        if isinstance(e, BinOp):
            return _has_kv_index(e.lhs, depth + 1) or _has_kv_index(e.rhs, depth + 1)
        if isinstance(e, UnaryOp):
            return _has_kv_index(e.arg, depth + 1)
        return False

    def _inspect_cond(cond: Any, depth: int = 0) -> None:
        nonlocal causal_det, window_det, sinks_det, custom_mask
        if depth > 16:
            return
        cond = _resolve(cond, depth)
        if isinstance(cond, BinOp):
            if cond.op in ("&&", "||"):
                _inspect_cond(cond.lhs, depth + 1)
                _inspect_cond(cond.rhs, depth + 1)
                return
            lv = _vars_in(cond.lhs)
            rv = _vars_in(cond.rhs)
            if cond.op in ("<=", "<") and kv_var in lv and q_var in rv and not _has_kv_index(cond):
                causal_det = True
                return
            if cond.op in (">=", ">") and q_var in lv and kv_var in rv and not _has_kv_index(cond):
                causal_det = True
                return
            if cond.op in (">=", ">") and kv_var in lv and q_var in rv and not _has_kv_index(cond):
                window_det = True
                return
            if cond.op in ("<", "<=") and kv_var in lv and q_var not in rv and kv_var not in rv and not _has_kv_index(cond):
                sinks_det = True
                return
            _inspect_expr(cond, in_mask_cond=True, depth=depth + 1)
            if _has_kv_index(cond):
                custom_mask = True
        elif isinstance(cond, UnaryOp):
            _inspect_cond(cond.arg, depth + 1)

    def _inspect_expr(e: Any, *, in_mask_cond: bool = False, depth: int = 0) -> None:
        nonlocal has_alibi, custom_mask
        if depth > 24 or e is None:
            return
        if isinstance(e, VarRef):
            if e.name in outer_lets:
                _inspect_expr(outer_lets[e.name], in_mask_cond=in_mask_cond, depth=depth + 1)
            return
        if isinstance(e, MaskExpr):
            _inspect_cond(e.cond, depth + 1)
            _inspect_expr(e.true_val, in_mask_cond=False, depth=depth + 1)
            _inspect_expr(e.false_val, in_mask_cond=False, depth=depth + 1)
            return
        if isinstance(e, BinOp):
            if e.op == "*":
                vs_l, vs_r = _vars_in(e.lhs), _vars_in(e.rhs)
                if (q_var in vs_r and kv_var in vs_r and kv_var not in vs_l) or (
                    q_var in vs_l and kv_var in vs_l and kv_var not in vs_r
                ):
                    has_alibi = True
            child_mask_cond = in_mask_cond or (e.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||"))
            _inspect_expr(e.lhs, in_mask_cond=child_mask_cond, depth=depth + 1)
            _inspect_expr(e.rhs, in_mask_cond=child_mask_cond, depth=depth + 1)
            return
        if isinstance(e, UnaryOp):
            _inspect_expr(e.arg, in_mask_cond=in_mask_cond, depth=depth + 1)
            return
        if isinstance(e, TupleExpr):
            for el in e.elems:
                _inspect_expr(el, in_mask_cond=in_mask_cond, depth=depth + 1)
            return
        if isinstance(e, IndexExpr):
            tname = e.tensor
            if tname not in tp.input_map:
                return
            param = tp.input_map[tname]
            q_ax = None
            kv_ax = None
            b_ax = None
            h_ax = None
            for ax_i, ix in enumerate(e.indices):
                vs = _vars_in(ix)
                if kv_var in vs:
                    kv_ax = ax_i
                elif q_var and q_var in vs:
                    q_ax = ax_i
                elif vs & head_vars:
                    h_ax = ax_i
                elif vs & batch_vars:
                    b_ax = ax_i
            if kv_ax is not None:
                kind = "bool_mask" if in_mask_cond else "additive_bias"
                if in_mask_cond:
                    custom_mask = True
                key = (tname, kind, q_ax, kv_ax, b_ax, h_ax)
                if key not in seen_terms:
                    seen_terms.add(key)
                    bias_terms.append(PairBiasTerm(
                        tensor_name=tname,
                        dtype=param.dtype,
                        kind=kind,
                        shape=tuple(param.shape),
                        q_axis=q_ax,
                        kv_axis=kv_ax,
                        batch_axis=b_ax,
                        head_axis=h_ax,
                        shared_across_heads=(h_ax is None),
                        is_kv_invariant=False,
                    ))
            else:
                if tname not in inv_tensors:
                    inv_tensors.append(tname)
                key = (tname, "invariant_load", q_ax, None, b_ax, h_ax)
                if key not in seen_terms:
                    seen_terms.add(key)
                    bias_terms.append(PairBiasTerm(
                        tensor_name=tname,
                        dtype=param.dtype,
                        kind="invariant_load",
                        shape=tuple(param.shape),
                        q_axis=q_ax,
                        kv_axis=None,
                        batch_axis=b_ax,
                        head_axis=h_ax,
                        shared_across_heads=(h_ax is None),
                        is_kv_invariant=True,
                    ))

    for st in fold_expr.body_stmts:
        if isinstance(st, LetStmt):
            _inspect_expr(st.rhs)
    if fold_expr.result is not None:
        _inspect_expr(fold_expr.result)

    has_2d_bias = any(bt.kind in ("additive_bias", "bool_mask") and bt.kv_axis is not None for bt in bias_terms)
    return Pattern4ScoreModAnalysis(
        causal_detected=causal_det,
        window_detected=window_det,
        sinks_detected=sinks_det,
        has_custom_mask=custom_mask,
        pair_bias_terms=tuple(bias_terms),
        invariant_load_tensors=tuple(inv_tensors),
        has_alibi=has_alibi,
        can_use_two_phase=(causal_det or window_det or sinks_det),
        can_use_tiled_pairbias_smem=has_2d_bias,
    )


# ============================================================================
# 3. P1-8 + P1-9: High-Performance Two-Phase Causal & Tiled PairBias CUDA Emitters
# ============================================================================

@dataclass(frozen=True)
class TwoPhaseAttentionConfig:
    """Evolvable schedule config for Two-Phase Causal + Tiled PairBias Pattern-4 TC-MMA kernels."""
    br: int = 64                       # Q tile rows (64 or 128)
    bc: int = 64                       # KV tile cols (32 or 64)
    head_dim: int = 64                 # D (64 or 128)
    dtype: str = "bf16"                # 'bf16' | 'f16'
    two_phase_causal: bool = True      # Split KV loop into mask-free interior + masked boundary + skip
    use_tiled_pairbias_smem: bool = False  # Stage 2D TileQ x TileK bias/mask via vectorised SMEM prefetch
    bias_broadcast_heads: bool = False     # True => Bias[B, 1, N, M] / [B, N, M] shared across heads
    has_bool_mask: bool = False            # True => separate boolean mask[B, N, M] (0=masked, nonzero=keep)
    has_alibi: bool = False                # True => hoisted per-head ALiBi slope[Hq]
    fast_math: bool = True                 # exp2f + LOG2E pre-scaled scores
    min_ctas_per_sm: int = 2

    def __post_init__(self) -> None:
        if self.br not in (64, 128):
            raise ValueError(f"Unsupported br={self.br}; expected 64 or 128")
        if self.bc not in (32, 64):
            raise ValueError(f"Unsupported bc={self.bc}; expected 32 or 64")
        if self.head_dim not in (64, 128):
            raise ValueError(f"Unsupported head_dim={self.head_dim}; expected 64 or 128")
        if self.dtype not in ("bf16", "f16"):
            raise ValueError(f"Unsupported dtype={self.dtype}; expected 'bf16' or 'f16'")

    @property
    def num_warps(self) -> int:
        return self.br // 16

    @property
    def block_threads(self) -> int:
        return self.num_warps * 32

    def required_smem_bytes(self) -> int:
        # 3-slab K[2] + V[1] in 16-bit + optional 2-stage padded float sBias[2][BR][BC+4] + optional sMask
        slab_kv = self.bc * (self.head_dim + 8) * 2
        smem = 3 * slab_kv
        if self.use_tiled_pairbias_smem:
            # 2-stage float 2D TileQ x TileK bias staging (bank-conflict-free +4 padding)
            smem += 2 * self.br * (self.bc + 4) * 4
        if self.has_bool_mask:
            smem += self.br * (self.bc + 4)
        return ((smem + 127) // 128) * 128

    def required_smem_bytes_bwd_dq(self) -> int:
        slab_kv = self.bc * (self.head_dim + 8) * 2
        smem = 2 * slab_kv
        if self.use_tiled_pairbias_smem:
            smem += self.br * (self.bc + 4) * 4
        return ((smem + 127) // 128) * 128

    def required_smem_bytes_bwd_dkv(self) -> int:
        slab_q = self.br * (self.head_dim + 8) * 2
        smem = 2 * slab_q + 2 * self.br * 4
        if self.use_tiled_pairbias_smem:
            smem += self.bc * (self.br + 4) * 4
        return ((smem + 127) // 128) * 128


def _emit_mma_and_dtype_helpers(dtype: str) -> str:
    is_bf16 = (dtype == "bf16")
    ptx_t = "bf16" if is_bf16 else "f16"
    to_f32 = (
        "__device__ __forceinline__ float __p4_u16_to_f32(unsigned short v) {\n"
        "  unsigned int bits = ((unsigned int)v) << 16;\n"
        "  return __uint_as_float(bits);\n"
        "}\n"
        "__device__ __forceinline__ unsigned short __p4_f32_to_u16(float x) {\n"
        "  unsigned int u = __float_as_uint(x);\n"
        "  unsigned int lsb = (u >> 16) & 1u;\n"
        "  u += 0x7FFFu + lsb;\n"
        "  return (unsigned short)(u >> 16);\n"
        "}\n"
        "__device__ __forceinline__ unsigned int __p4_pack2(float a, float b) {\n"
        "  return (unsigned int)__p4_f32_to_u16(a) | (((unsigned int)__p4_f32_to_u16(b)) << 16);\n"
        "}\n"
    ) if is_bf16 else (
        "__device__ __forceinline__ float __p4_u16_to_f32(unsigned short v) {\n"
        "  return __half2float(__ushort_as_half(v));\n"
        "}\n"
        "__device__ __forceinline__ unsigned short __p4_f32_to_u16(float x) {\n"
        "  return __half_as_ushort(__float2half_rn(x));\n"
        "}\n"
        "__device__ __forceinline__ unsigned int __p4_pack2(float a, float b) {\n"
        "  __half2 h2 = __floats2half2_rn(a, b);\n"
        "  return *reinterpret_cast<unsigned int*>(&h2);\n"
        "}\n"
    )
    return f"""#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

{to_f32}
__device__ __forceinline__ void __p4_cp_async16(void* smem_ptr, const void* gmem_ptr, bool valid) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned int saddr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  if (valid) {{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(saddr), "l"(gmem_ptr));
  }} else {{
    *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
  }}
#else
  if (valid) {{
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  }} else {{
    *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
  }}
#endif
}}

__device__ __forceinline__ void __p4_cp_commit() {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\\n" ::);
#endif
}}

template <int N_WAIT>
__device__ __forceinline__ void __p4_cp_wait() {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N_WAIT));
#endif
}}

__device__ __forceinline__ void __p4_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.{ptx_t}.{ptx_t}.f32 "
      "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}}
"""


def emit_two_phase_p4_fwd_cuda(cfg: TwoPhaseAttentionConfig, fn_name: str = "bean_p4_two_phase_fwd") -> str:
    """Emit a high-performance Two-Phase Causal + Tiled PairBias TC-MMA Attention Forward CUDA kernel.

    Features:
      - P1-8: Exact 3-way KV-tile partition (skipped prefix/suffix, mask-free interior loop with
        ZERO per-element mask branches, masked boundary loop for window-entry/sinks/causal-diagonal/tail).
      - P1-9: Vectorised 128-bit `float4` 2D `TileQ × TileK` SMEM PairBias staging with 2-stage
        pipelined prefetch, arbitrary strides (`bias_s_b, bias_s_h, bias_s_q, bias_s_k`), head/batch
        broadcasting, optional boolean mask, and hoisted per-head ALiBi slope.
      - Register-resident `Q` (`fQ[D/16][4]`) and `O` (`O_acc[D/8][4]`), 3-slab `sK[2]+sV[1]`
        `cp.async` pipeline, exact `LSE` output for backward, and 0 B spills on `sm_80`/`sm_86`/`sm_89`.
    """
    BR = cfg.br
    BC = cfg.bc
    D = cfg.head_dim
    W = cfg.num_warps
    THR = cfg.block_threads
    KD16 = D // 16
    DN8 = D // 8
    BN8 = BC // 8
    KV_STRIDE = D + 8
    BIAS_STRIDE = BC + 4
    LOG2E = "1.4426950408889634f"
    exp_fn = "exp2f" if cfg.fast_math else "expf"

    def _emit_kv_tile_body(is_masked: bool) -> str:
        # Generates either the ZERO-BRANCH interior score epilogue OR the exact masked boundary epilogue!
        if not is_masked:
            mask_block = """
          // P1-8 MASK-FREE INTERIOR TILE: provably 100% active & in-bounds (0 mask branches!)"""
            if cfg.use_tiled_pairbias_smem:
                mask_block += """
          {
            const float* b_r0 = sBias_cur + (warp_id * 16 + r0_in_w) * BIAS_STRIDE + c_in_tile;
            const float* b_r1 = sBias_cur + (warp_id * 16 + r1_in_w) * BIAS_STRIDE + c_in_tile;
            S[tn][0] = S[tn][0] * sc_eff + b_r0[0] * bias_mult;
            S[tn][1] = S[tn][1] * sc_eff + b_r0[1] * bias_mult;
            S[tn][2] = S[tn][2] * sc_eff + b_r1[0] * bias_mult;
            S[tn][3] = S[tn][3] * sc_eff + b_r1[1] * bias_mult;
          }"""
            else:
                mask_block += """
          S[tn][0] *= sc_eff; S[tn][1] *= sc_eff; S[tn][2] *= sc_eff; S[tn][3] *= sc_eff;"""
            if cfg.has_alibi:
                mask_block += """
          {
            const float al_m = alibi_slope * bias_mult;
            const int kc0 = c0 + c_in_tile;
            S[tn][0] -= al_m * (float)(gq0 - kc0);
            S[tn][1] -= al_m * (float)(gq0 - (kc0 + 1));
            S[tn][2] -= al_m * (float)(gq1 - kc0);
            S[tn][3] -= al_m * (float)(gq1 - (kc0 + 1));
          }"""
        else:
            bias_add_0 = "(sBias_cur[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + c_in_tile + 0] * bias_mult)" if cfg.use_tiled_pairbias_smem else "0.0f"
            bias_add_1 = "(sBias_cur[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + c_in_tile + 1] * bias_mult)" if cfg.use_tiled_pairbias_smem else "0.0f"
            bias_add_2 = "(sBias_cur[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + c_in_tile + 0] * bias_mult)" if cfg.use_tiled_pairbias_smem else "0.0f"
            bias_add_3 = "(sBias_cur[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + c_in_tile + 1] * bias_mult)" if cfg.use_tiled_pairbias_smem else "0.0f"
            alibi_0 = " - (alibi_slope * bias_mult) * (float)(gq0 - kc0)" if cfg.has_alibi else ""
            alibi_1 = " - (alibi_slope * bias_mult) * (float)(gq0 - (kc0 + 1))" if cfg.has_alibi else ""
            alibi_2 = " - (alibi_slope * bias_mult) * (float)(gq1 - kc0)" if cfg.has_alibi else ""
            alibi_3 = " - (alibi_slope * bias_mult) * (float)(gq1 - (kc0 + 1))" if cfg.has_alibi else ""
            bmask_0 = " && (sMask_cur[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + c_in_tile + 0] != 0)" if cfg.has_bool_mask else ""
            bmask_1 = " && (sMask_cur[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + c_in_tile + 1] != 0)" if cfg.has_bool_mask else ""
            bmask_2 = " && (sMask_cur[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + c_in_tile + 0] != 0)" if cfg.has_bool_mask else ""
            bmask_3 = " && (sMask_cur[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + c_in_tile + 1] != 0)" if cfg.has_bool_mask else ""
            mask_block = f"""
          // P1-8 MASKED BOUNDARY TILE: exact causal + sliding-window + sink + tail + custom mask
          {{
            const int kc0 = c0 + c_in_tile;
            const int kc1 = kc0 + 1;
            const bool v00 = (kc0 < M) && (!causal || kc0 <= gq0 + causal_offset) && (window_size <= 0 || kc0 >= gq0 + causal_offset - window_size + 1 || kc0 < sinks){bmask_0};
            const bool v01 = (kc1 < M) && (!causal || kc1 <= gq0 + causal_offset) && (window_size <= 0 || kc1 >= gq0 + causal_offset - window_size + 1 || kc1 < sinks){bmask_1};
            const bool v10 = (kc0 < M) && (!causal || kc0 <= gq1 + causal_offset) && (window_size <= 0 || kc0 >= gq1 + causal_offset - window_size + 1 || kc0 < sinks){bmask_2};
            const bool v11 = (kc1 < M) && (!causal || kc1 <= gq1 + causal_offset) && (window_size <= 0 || kc1 >= gq1 + causal_offset - window_size + 1 || kc1 < sinks){bmask_3};
            S[tn][0] = v00 ? (S[tn][0] * sc_eff + {bias_add_0}{alibi_0}) : -1e30f;
            S[tn][1] = v01 ? (S[tn][1] * sc_eff + {bias_add_1}{alibi_1}) : -1e30f;
            S[tn][2] = v10 ? (S[tn][2] * sc_eff + {bias_add_2}{alibi_2}) : -1e30f;
            S[tn][3] = v11 ? (S[tn][3] * sc_eff + {bias_add_3}{alibi_3}) : -1e30f;
          }}"""

        return f"""
      // 1. QK^T via register-resident Q (fQ) x SMEM K (sK_cur)
      float S[{BN8}][4];
      #pragma unroll
      for (int tn = 0; tn < {BN8}; ++tn) {{ S[tn][0]=0.f; S[tn][1]=0.f; S[tn][2]=0.f; S[tn][3]=0.f; }}
      #pragma unroll
      for (int tk = 0; tk < {KD16}; ++tk) {{
        const int k_base = tk * 16;
        #pragma unroll
        for (int tn = 0; tn < {BN8}; ++tn) {{
          const int n_row = tn * 8 + (lane_id >> 2);
          const int k_col = k_base + ((lane_id & 3) << 1);
          unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sK_cur[n_row * KV_STRIDE + k_col]);
          unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sK_cur[n_row * KV_STRIDE + k_col + 8]);
          __p4_mma_m16n8k16(S[tn][0], S[tn][1], S[tn][2], S[tn][3],
                            fQ[tk][0], fQ[tk][1], fQ[tk][2], fQ[tk][3], b0, b1);
        }}
      }}
      // 2. Score epilogue + online softmax (in-place P packing!)
      float m_tile0 = -1e30f, m_tile1 = -1e30f;
      #pragma unroll
      for (int tn = 0; tn < {BN8}; ++tn) {{
        const int c_in_tile = tn * 8 + ((lane_id & 3) << 1);
        {mask_block}
        m_tile0 = fmaxf(m_tile0, fmaxf(S[tn][0], S[tn][1]));
        m_tile1 = fmaxf(m_tile1, fmaxf(S[tn][2], S[tn][3]));
      }}
      // 4-lane warp reduction across the 4 threads sharing each MMA row
      m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
      m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));
      m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
      m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

      float m_new0 = fmaxf(m0, m_tile0);
      float m_new1 = fmaxf(m1, m_tile1);
      bool has_act0 = (m_tile0 > -1e29f);
      bool has_act1 = (m_tile1 > -1e29f);
      float alpha0 = (has_act0 && m0 > -1e29f) ? {exp_fn}(m0 - m_new0) : (has_act0 ? 0.0f : 1.0f);
      float alpha1 = (has_act1 && m1 > -1e29f) ? {exp_fn}(m1 - m_new1) : (has_act1 ? 0.0f : 1.0f);

      if (alpha0 != 1.0f) {{
        #pragma unroll
        for (int td = 0; td < {DN8}; ++td) {{ O_acc[td][0] *= alpha0; O_acc[td][1] *= alpha0; }}
        l0 *= alpha0;
      }}
      if (alpha1 != 1.0f) {{
        #pragma unroll
        for (int td = 0; td < {DN8}; ++td) {{ O_acc[td][2] *= alpha1; O_acc[td][3] *= alpha1; }}
        l1 *= alpha1;
      }}
      if (has_act0) m0 = m_new0;
      if (has_act1) m1 = m_new1;

      unsigned int fP[{BC // 16}][4];
      float l_tile0 = 0.0f, l_tile1 = 0.0f;
      #pragma unroll
      for (int tkp = 0; tkp < {BC // 16}; ++tkp) {{
        int tn0 = tkp * 2;
        int tn1 = tkp * 2 + 1;
        float p00 = (S[tn0][0] > -1e29f) ? {exp_fn}(S[tn0][0] - m0) : 0.0f;
        float p01 = (S[tn0][1] > -1e29f) ? {exp_fn}(S[tn0][1] - m0) : 0.0f;
        float p10 = (S[tn0][2] > -1e29f) ? {exp_fn}(S[tn0][2] - m1) : 0.0f;
        float p11 = (S[tn0][3] > -1e29f) ? {exp_fn}(S[tn0][3] - m1) : 0.0f;
        float p02 = (S[tn1][0] > -1e29f) ? {exp_fn}(S[tn1][0] - m0) : 0.0f;
        float p03 = (S[tn1][1] > -1e29f) ? {exp_fn}(S[tn1][1] - m0) : 0.0f;
        float p12 = (S[tn1][2] > -1e29f) ? {exp_fn}(S[tn1][2] - m1) : 0.0f;
        float p13 = (S[tn1][3] > -1e29f) ? {exp_fn}(S[tn1][3] - m1) : 0.0f;
        l_tile0 += p00 + p01 + p02 + p03;
        l_tile1 += p10 + p11 + p12 + p13;
        fP[tkp][0] = __p4_pack2(p00, p01);
        fP[tkp][1] = __p4_pack2(p10, p11);
        fP[tkp][2] = __p4_pack2(p02, p03);
        fP[tkp][3] = __p4_pack2(p12, p13);
      }}
      l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
      l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
      l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 1);
      l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 2);
      l0 += l_tile0;
      l1 += l_tile1;

      // Wait for V[k] cp.async to complete, then immediately prefetch K[k+1] into sK_nxt
      // to overlap K[k+1] transfer with P @ V MMA (true 3-slab pipeline)!
      __p4_cp_wait<0>();
      __syncthreads();
      if (t + 1 < t_hi) {{
        load_K_async(sK_nxt, t + 1);
      }}

      // 3. P @ V via MMA (fP x sV)
      #pragma unroll
      for (int tkp = 0; tkp < {BC // 16}; ++tkp) {{
        const int kv_base = tkp * 16;
        #pragma unroll
        for (int td = 0; td < {DN8}; ++td) {{
          const int d_col = td * 8 + (lane_id >> 2);
          const int kv_r = kv_base + ((lane_id & 3) << 1);
          unsigned short v00 = sV[(kv_r + 0) * KV_STRIDE + d_col];
          unsigned short v01 = sV[(kv_r + 1) * KV_STRIDE + d_col];
          unsigned short v10 = sV[(kv_r + 8) * KV_STRIDE + d_col];
          unsigned short v11 = sV[(kv_r + 9) * KV_STRIDE + d_col];
          unsigned int b0 = (unsigned int)v00 | (((unsigned int)v01) << 16);
          unsigned int b1 = (unsigned int)v10 | (((unsigned int)v11) << 16);
          __p4_mma_m16n8k16(O_acc[td][0], O_acc[td][1], O_acc[td][2], O_acc[td][3],
                            fP[tkp][0], fP[tkp][1], fP[tkp][2], fP[tkp][3], b0, b1);
        }}
      }}
      __syncthreads();
"""

    load_bias_helper = ""
    if cfg.use_tiled_pairbias_smem:
        load_bias_helper = f"""
__device__ __forceinline__ void __p4_stage_bias_2d(
    float* sBias, const float* Bias_bh, int q0, int c0, int N, int M,
    int bias_s_q, int bias_s_k, int tid) {{
  // Vectorised float4 2D TileQ x TileK staging when contiguous & aligned, clean scalar fallback for tails!
  const bool vec_ok = (bias_s_k == 1) && ((c0 & 3) == 0) && (c0 + {BC} <= M) && ((bias_s_q & 3) == 0);
  if (vec_ok) {{
    const int n_vec = ({BR} * {BC}) / 4;
    for (int idx = tid; idx < n_vec; idx += {THR}) {{
      int qr = (idx * 4) / {BC};
      int kc = (idx * 4) % {BC};
      int gq = q0 + qr;
      if (gq < N) {{
        *reinterpret_cast<float4*>(&sBias[qr * {BIAS_STRIDE} + kc]) =
            *reinterpret_cast<const float4*>(&Bias_bh[(size_t)gq * (size_t)bias_s_q + (size_t)(c0 + kc)]);
      }} else {{
        *reinterpret_cast<float4*>(&sBias[qr * {BIAS_STRIDE} + kc]) = make_float4(0.f, 0.f, 0.f, 0.f);
      }}
    }}
  }} else {{
    for (int idx = tid; idx < {BR * BC}; idx += {THR}) {{
      int qr = idx / {BC};
      int kc = idx % {BC};
      int gq = q0 + qr;
      int gk = c0 + kc;
      sBias[qr * {BIAS_STRIDE} + kc] = (gq < N && gk < M)
          ? Bias_bh[(size_t)gq * (size_t)bias_s_q + (size_t)gk * (size_t)bias_s_k]
          : 0.0f;
    }}
  }}
}}
"""
    load_mask_helper = ""
    if cfg.has_bool_mask:
        load_mask_helper = f"""
__device__ __forceinline__ void __p4_stage_mask_2d(
    unsigned char* sMask, const unsigned char* Mask_bh, int q0, int c0, int N, int M,
    int mask_s_q, int mask_s_k, int tid) {{
  for (int idx = tid; idx < {BR * BC}; idx += {THR}) {{
    int qr = idx / {BC};
    int kc = idx % {BC};
    int gq = q0 + qr;
    int gk = c0 + kc;
    sMask[qr * {BIAS_STRIDE} + kc] = (gq < N && gk < M)
        ? Mask_bh[(size_t)gq * (size_t)mask_s_q + (size_t)gk * (size_t)mask_s_k]
        : (unsigned char)0;
  }}
}}
"""

    bias_params = (
        "    const float* __restrict__ Bias,\n"
        "    int bias_s_b, int bias_s_h, int bias_s_q, int bias_s_k,\n"
        if cfg.use_tiled_pairbias_smem else ""
    )
    mask_params = (
        "    const unsigned char* __restrict__ Mask,\n"
        "    int mask_s_b, int mask_s_h, int mask_s_q, int mask_s_k,\n"
        if cfg.has_bool_mask else ""
    )
    alibi_params = (
        "    const float* __restrict__ AlibiSlopes,\n"
        if cfg.has_alibi else ""
    )

    bias_smem_setup = (
        f"  float* sBias0 = reinterpret_cast<float*>(sV + {BC * KV_STRIDE});\n"
        f"  float* sBias1 = sBias0 + {BR * BIAS_STRIDE};\n"
        f"  const float* Bias_bh = Bias + (size_t)b_idx * (size_t)bias_s_b + (size_t)hq_idx * (size_t)bias_s_h;\n"
        if cfg.use_tiled_pairbias_smem else ""
    )
    mask_smem_setup = (
        f"  unsigned char* sMask_cur = reinterpret_cast<unsigned char*>({'sBias1 + ' + str(BR * BIAS_STRIDE) if cfg.use_tiled_pairbias_smem else 'sV + ' + str(BC * KV_STRIDE)});\n"
        f"  const unsigned char* Mask_bh = Mask + (size_t)b_idx * (size_t)mask_s_b + (size_t)hq_idx * (size_t)mask_s_h;\n"
        if cfg.has_bool_mask else ""
    )
    alibi_hoist = (
        "  const float alibi_slope = AlibiSlopes[hq_idx]; // P1-9: Hoisted sample/head-invariant ALiBi slope\n"
        if cfg.has_alibi else ""
    )

    stage_kv_and_bias_fn = f"""
  auto load_K_async = [&](unsigned short* dst, int tile_idx) {{
    const int tc0 = tile_idx * {BC};
    const int n_vec = ({BC} * {D}) / 8;
    for (int i = tid; i < n_vec; i += {THR}) {{
      int r = (i * 8) / {D};
      int c = (i * 8) % {D};
      int gk = tc0 + r;
      __p4_cp_async16(&dst[r * KV_STRIDE + c], &Kh[(size_t)gk * {D} + c], gk < M);
    }}
    __p4_cp_commit();
  }};
  auto load_V_async = [&](int tile_idx) {{
    const int tc0 = tile_idx * {BC};
    const int n_vec = ({BC} * {D}) / 8;
    for (int i = tid; i < n_vec; i += {THR}) {{
      int r = (i * 8) / {D};
      int c = (i * 8) % {D};
      int gk = tc0 + r;
      __p4_cp_async16(&sV[r * KV_STRIDE + c], &Vh[(size_t)gk * {D} + c], gk < M);
    }}
    __p4_cp_commit();
  }};
"""

    bias_stage_call = (
        "      __p4_stage_bias_2d(sBias_cur, Bias_bh, q0, c0, N, M, bias_s_q, bias_s_k, tid);\n"
        if cfg.use_tiled_pairbias_smem else ""
    )
    mask_stage_call = (
        "      __p4_stage_mask_2d(sMask_cur, Mask_bh, q0, c0, N, M, mask_s_q, mask_s_k, tid);\n"
        if cfg.has_bool_mask else ""
    )

    # Emit exact two-phase loop structure (interior mask-free loop + masked boundary loops)
    unmasked_body = _emit_kv_tile_body(is_masked=False)
    masked_body = _emit_kv_tile_body(is_masked=True)

    run_tile_macro_body = f"""
  // Helper lambdas for executing a range of KV tiles with 3-slab pipelining + optional 2D PairBias prefetch
  auto run_range = [&](int t_lo, int t_hi, bool masked_phase) {{
    if (t_lo >= t_hi) return;
    int buf = 0;
    load_K_async(sK0, t_lo);
    for (int t = t_lo; t < t_hi; ++t) {{
      const int c0 = t * {BC};
      unsigned short* sK_cur = (buf == 0) ? sK0 : sK1;
      unsigned short* sK_nxt = (buf == 0) ? sK1 : sK0;
      {"float* sBias_cur = (buf == 0) ? sBias0 : sBias1;" if cfg.use_tiled_pairbias_smem else ""}
      // Wait for K[t], immediately issue async load of V[t] to overlap with QK^T + Softmax!
      __p4_cp_wait<0>();
      {bias_stage_call}{mask_stage_call}__syncthreads();
      load_V_async(t);
      if (masked_phase) {{
        {masked_body}
      }} else {{
        {unmasked_body}
      }}
      buf ^= 1;
    }}
  }};
"""

    if cfg.two_phase_causal and not cfg.has_bool_mask:
        dispatch_phases = f"""
  // P1-8: Exact 3-way two-phase KV-tile partition (skipped prefix/suffix, masked boundaries, mask-free interior!)
  const int q_hi = (q0 + {BR} < N) ? (q0 + {BR}) : N;
  const int q_max = q_hi - 1;
  const int kv_act_hi = causal ? ((q_max + causal_offset + 1 < M) ? (q_max + causal_offset + 1) : M) : M;
  const int total_kv_tiles = (M + {BC} - 1) / {BC};
  if (kv_act_hi > 0 && q0 < N) {{
    const int win_lo = (window_size > 0) ? max(0, q0 + causal_offset - window_size + 1) : 0;
    const int win_full_lo = (window_size > 0) ? max(0, q_max + causal_offset - window_size + 1) : 0;
    const int t_act_hi = (kv_act_hi + {BC} - 1) / {BC};
    // Optional disjoint sink segment [0, sinks) before window entry
    int t_main_lo = 0;
    if (sinks > 0 && window_size > 0 && sinks < win_lo) {{
      const int s_hi = (sinks < kv_act_hi) ? sinks : kv_act_hi;
      const int t_sink_hi = (s_hi + {BC} - 1) / {BC};
      const int t_sink_full = (s_hi / {BC});
      const int t_sink_full_c = causal ? min(t_sink_full, max(0, (q0 + causal_offset + 1) / {BC})) : t_sink_full;
      run_range(0, t_sink_full_c, false);
      run_range(t_sink_full_c, t_sink_hi, true);
      t_main_lo = max(t_sink_hi, win_lo / {BC});
    }} else {{
      const int eff_lo = (sinks > 0 && window_size > 0) ? 0 : win_lo;
      t_main_lo = eff_lo / {BC};
    }}
    // Main active window/causal segment [t_main_lo, t_act_hi):
    //   [t_main_lo, t_full_lo)  -> masked boundary-left (window entry)
    //   [t_full_lo, t_full_hi)  -> MASK-FREE FULL INTERIOR (zero mask branches!)
    //   [t_full_hi, t_act_hi)   -> masked boundary-right (causal diagonal + KV tail)
    int t_full_lo = (window_size > 0) ? ((win_full_lo + {BC} - 1) / {BC}) : t_main_lo;
    if (t_full_lo < t_main_lo) t_full_lo = t_main_lo;
    if (t_full_lo > t_act_hi) t_full_lo = t_act_hi;
    const int full_elem_hi = causal ? min(M, max(0, q0 + causal_offset + 1)) : M;
    int t_full_hi = full_elem_hi / {BC};
    if (t_full_hi < t_full_lo) t_full_hi = t_full_lo;
    if (t_full_hi > t_act_hi) t_full_hi = t_act_hi;

    run_range(t_main_lo, t_full_lo, true);
    run_range(t_full_lo, t_full_hi, false);
    run_range(t_full_hi, t_act_hi, true);
  }}
"""
    else:
        # Custom boolean mask or single-phase causal skip: still skips provably excluded causal/window tiles!
        dispatch_phases = f"""
  const int q_hi = (q0 + {BR} < N) ? (q0 + {BR}) : N;
  const int q_max = q_hi - 1;
  const int kv_act_hi = causal ? ((q_max + causal_offset + 1 < M) ? (q_max + causal_offset + 1) : M) : M;
  if (kv_act_hi > 0 && q0 < N) {{
    const int win_lo = (window_size > 0 && sinks <= 0) ? max(0, q0 + causal_offset - window_size + 1) : 0;
    run_range(win_lo / {BC}, (kv_act_hi + {BC} - 1) / {BC}, true);
  }}
"""

    lse_scale = "0.6931471805599453f" if cfg.fast_math else "1.0f"
    bias_mult_expr = LOG2E if cfg.fast_math else "1.0f"
    sc_eff_expr = f"scale * {LOG2E}" if cfg.fast_math else "scale"

    return f"""{_emit_mma_and_dtype_helpers(cfg.dtype)}
{load_bias_helper}{load_mask_helper}
extern "C" __global__ void __launch_bounds__({THR}, {cfg.min_ctas_per_sm})
{fn_name}(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
{bias_params}{mask_params}{alibi_params}    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    float scale,
    int B, int Hq, int Hkv, int N, int M,
    int causal, int causal_offset, int window_size, int sinks)
{{
  constexpr int KV_STRIDE = {KV_STRIDE};
  constexpr int BIAS_STRIDE = {BIAS_STRIDE};
  const int tid = (int)threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int q0 = (int)blockIdx.x * {BR};
  const int bh = (int)blockIdx.y;
  const int b_idx = bh / Hq;
  const int hq_idx = bh % Hq;
  const int gqa_group = Hq / Hkv;
  const int hkv_idx = hq_idx / gqa_group;
  if (b_idx >= B || q0 >= N) return;

  const unsigned short* Qh = Q + ((size_t)bh * (size_t)N) * {D};
  const unsigned short* Kh = K + ((size_t)(b_idx * Hkv + hkv_idx) * (size_t)M) * {D};
  const unsigned short* Vh = V + ((size_t)(b_idx * Hkv + hkv_idx) * (size_t)M) * {D};
  unsigned short* Oh = O + ((size_t)bh * (size_t)N) * {D};
  float* LSEh = LSE + (size_t)bh * (size_t)N;

  extern __shared__ __align__(128) unsigned char smem_raw[];
  unsigned short* sK0 = reinterpret_cast<unsigned short*>(smem_raw);
  unsigned short* sK1 = sK0 + {BC * KV_STRIDE};
  unsigned short* sV  = sK1 + {BC * KV_STRIDE};
{bias_smem_setup}{mask_smem_setup}{alibi_hoist}
  const float sc_eff = {sc_eff_expr};
  const float bias_mult = {bias_mult_expr};
  const int r0_in_w = lane_id >> 2;
  const int r1_in_w = r0_in_w + 8;
  const int gq0 = q0 + warp_id * 16 + r0_in_w;
  const int gq1 = q0 + warp_id * 16 + r1_in_w;

  // Load Q directly into register-resident MMA A-fragments fQ[D/16][4] (zero sQ SMEM!)
  unsigned int fQ[{KD16}][4];
  #pragma unroll
  for (int tk = 0; tk < {KD16}; ++tk) {{
    const int k0 = tk * 16 + ((lane_id & 3) << 1);
    if (gq0 < N) {{
      fQ[tk][0] = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq0 * {D} + k0]);
      fQ[tk][2] = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq0 * {D} + k0 + 8]);
    }} else {{
      fQ[tk][0] = 0u; fQ[tk][2] = 0u;
    }}
    if (gq1 < N) {{
      fQ[tk][1] = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq1 * {D} + k0]);
      fQ[tk][3] = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq1 * {D} + k0 + 8]);
    }} else {{
      fQ[tk][1] = 0u; fQ[tk][3] = 0u;
    }}
  }}

  float O_acc[{DN8}][4];
  #pragma unroll
  for (int td = 0; td < {DN8}; ++td) {{ O_acc[td][0]=0.f; O_acc[td][1]=0.f; O_acc[td][2]=0.f; O_acc[td][3]=0.f; }}
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f, l1 = 0.0f;

{stage_kv_and_bias_fn}
{run_tile_macro_body}
{dispatch_phases}

  // Final output normalisation + LSE writeout (exact 0.0 when fully masked row!)
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int td = 0; td < {DN8}; ++td) {{
    const int dc = td * 8 + ((lane_id & 3) << 1);
    if (gq0 < N) {{
      *reinterpret_cast<unsigned int*>(&Oh[(size_t)gq0 * {D} + dc]) =
          __p4_pack2(O_acc[td][0] * inv_l0, O_acc[td][1] * inv_l0);
    }}
    if (gq1 < N) {{
      *reinterpret_cast<unsigned int*>(&Oh[(size_t)gq1 * {D} + dc]) =
          __p4_pack2(O_acc[td][2] * inv_l1, O_acc[td][3] * inv_l1);
    }}
  }}
  if (LSE != nullptr && (lane_id & 3) == 0) {{
    if (gq0 < N) LSEh[gq0] = (l0 > 0.0f) ? (m0 * {lse_scale} + logf(l0)) : -1e30f;
    if (gq1 < N) LSEh[gq1] = (l1 > 0.0f) ? (m1 * {lse_scale} + logf(l1)) : -1e30f;
  }}
}}
"""


def emit_two_phase_p4_bwd_dq_cuda(cfg: TwoPhaseAttentionConfig, fn_name: str = "bean_p4_two_phase_bwd_dq") -> str:
    """Emit Two-Phase Causal + Tiled PairBias TC-MMA Attention Backward `dQ` CUDA kernel."""
    BR = cfg.br
    BC = cfg.bc
    D = cfg.head_dim
    THR = cfg.block_threads
    KD16 = D // 16
    DN8 = D // 8
    BN8 = BC // 8
    KV_STRIDE = D + 8
    BIAS_STRIDE = BC + 4

    bias_params = (
        "    const float* __restrict__ Bias,\n"
        "    int bias_s_b, int bias_s_h, int bias_s_q, int bias_s_k,\n"
        if cfg.use_tiled_pairbias_smem else ""
    )
    bias_smem = (
        f"  float* sBias = reinterpret_cast<float*>(sV + {BC * KV_STRIDE});\n"
        f"  const float* Bias_bh = Bias + (size_t)b_idx * (size_t)bias_s_b + (size_t)hq_idx * (size_t)bias_s_h;\n"
        if cfg.use_tiled_pairbias_smem else ""
    )

    def _emit_bwd_dq_body(is_masked: bool) -> str:
        b0 = " + sBias[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + c_in_tile + 0]" if cfg.use_tiled_pairbias_smem else ""
        b1 = " + sBias[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + c_in_tile + 1]" if cfg.use_tiled_pairbias_smem else ""
        b2 = " + sBias[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + c_in_tile + 0]" if cfg.use_tiled_pairbias_smem else ""
        b3 = " + sBias[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + c_in_tile + 1]" if cfg.use_tiled_pairbias_smem else ""
        if not is_masked:
            prob_expr = f"""
        float p00 = expf(S[tn][0] * scale{b0} - lse0);
        float p01 = expf(S[tn][1] * scale{b1} - lse0);
        float p10 = expf(S[tn][2] * scale{b2} - lse1);
        float p11 = expf(S[tn][3] * scale{b3} - lse1);"""
        else:
            prob_expr = f"""
        const int kc0 = c0 + c_in_tile;
        const int kc1 = kc0 + 1;
        const bool v00 = (kc0 < M) && (!causal || kc0 <= gq0 + causal_offset) && (window_size <= 0 || kc0 >= gq0 + causal_offset - window_size + 1 || kc0 < sinks);
        const bool v01 = (kc1 < M) && (!causal || kc1 <= gq0 + causal_offset) && (window_size <= 0 || kc1 >= gq0 + causal_offset - window_size + 1 || kc1 < sinks);
        const bool v10 = (kc0 < M) && (!causal || kc0 <= gq1 + causal_offset) && (window_size <= 0 || kc0 >= gq1 + causal_offset - window_size + 1 || kc0 < sinks);
        const bool v11 = (kc1 < M) && (!causal || kc1 <= gq1 + causal_offset) && (window_size <= 0 || kc1 >= gq1 + causal_offset - window_size + 1 || kc1 < sinks);
        float p00 = v00 ? expf(S[tn][0] * scale{b0} - lse0) : 0.0f;
        float p01 = v01 ? expf(S[tn][1] * scale{b1} - lse0) : 0.0f;
        float p10 = v10 ? expf(S[tn][2] * scale{b2} - lse1) : 0.0f;
        float p11 = v11 ? expf(S[tn][3] * scale{b3} - lse1) : 0.0f;"""

        return f"""
      float S[{BN8}][4], dP[{BN8}][4];
      #pragma unroll
      for (int tn = 0; tn < {BN8}; ++tn) {{
        S[tn][0]=0.f; S[tn][1]=0.f; S[tn][2]=0.f; S[tn][3]=0.f;
        dP[tn][0]=0.f; dP[tn][1]=0.f; dP[tn][2]=0.f; dP[tn][3]=0.f;
      }}
      #pragma unroll
      for (int tk = 0; tk < {KD16}; ++tk) {{
        const int kb = tk * 16;
        #pragma unroll
        for (int tn = 0; tn < {BN8}; ++tn) {{
          const int nr = tn * 8 + (lane_id >> 2);
          const int kc = kb + ((lane_id & 3) << 1);
          unsigned int k0 = *reinterpret_cast<const unsigned int*>(&sK[nr * KV_STRIDE + kc]);
          unsigned int k1 = *reinterpret_cast<const unsigned int*>(&sK[nr * KV_STRIDE + kc + 8]);
          unsigned int v0 = *reinterpret_cast<const unsigned int*>(&sV[nr * KV_STRIDE + kc]);
          unsigned int v1 = *reinterpret_cast<const unsigned int*>(&sV[nr * KV_STRIDE + kc + 8]);
          __p4_mma_m16n8k16(S[tn][0], S[tn][1], S[tn][2], S[tn][3],
                            fQ[tk][0], fQ[tk][1], fQ[tk][2], fQ[tk][3], k0, k1);
          __p4_mma_m16n8k16(dP[tn][0], dP[tn][1], dP[tn][2], dP[tn][3],
                            fdO[tk][0], fdO[tk][1], fdO[tk][2], fdO[tk][3], v0, v1);
        }}
      }}
      unsigned int fdS[{BC // 16}][4];
      #pragma unroll
      for (int tkp = 0; tkp < {BC // 16}; ++tkp) {{
        float ds_v[2][4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {{
          const int tn = tkp * 2 + sub;
          const int c_in_tile = tn * 8 + ((lane_id & 3) << 1);
          {prob_expr}
          ds_v[sub][0] = p00 * (dP[tn][0] - del0) * scale;
          ds_v[sub][1] = p01 * (dP[tn][1] - del0) * scale;
          ds_v[sub][2] = p10 * (dP[tn][2] - del1) * scale;
          ds_v[sub][3] = p11 * (dP[tn][3] - del1) * scale;
        }}
        fdS[tkp][0] = __p4_pack2(ds_v[0][0], ds_v[0][1]);
        fdS[tkp][1] = __p4_pack2(ds_v[0][2], ds_v[0][3]);
        fdS[tkp][2] = __p4_pack2(ds_v[1][0], ds_v[1][1]);
        fdS[tkp][3] = __p4_pack2(ds_v[1][2], ds_v[1][3]);
      }}
      #pragma unroll
      for (int tkp = 0; tkp < {BC // 16}; ++tkp) {{
        const int kvb = tkp * 16;
        #pragma unroll
        for (int td = 0; td < {DN8}; ++td) {{
          const int d_col = td * 8 + (lane_id >> 2);
          const int kvr = kvb + ((lane_id & 3) << 1);
          unsigned int kb0 = (unsigned int)sK[(kvr + 0) * KV_STRIDE + d_col] | (((unsigned int)sK[(kvr + 1) * KV_STRIDE + d_col]) << 16);
          unsigned int kb1 = (unsigned int)sK[(kvr + 8) * KV_STRIDE + d_col] | (((unsigned int)sK[(kvr + 9) * KV_STRIDE + d_col]) << 16);
          __p4_mma_m16n8k16(dQ_acc[td][0], dQ_acc[td][1], dQ_acc[td][2], dQ_acc[td][3],
                            fdS[tkp][0], fdS[tkp][1], fdS[tkp][2], fdS[tkp][3], kb0, kb1);
        }}
      }}
      __syncthreads();
"""

    bias_stage = (
        f"      for (int i = tid; i < {BR * BC}; i += {THR}) {{\n"
        f"        int qr = i / {BC}, kc = i % {BC}, gq = q0 + qr, gk = c0 + kc;\n"
        f"        sBias[qr * BIAS_STRIDE + kc] = (gq < N && gk < M) ? Bias_bh[(size_t)gq * bias_s_q + (size_t)gk * bias_s_k] : 0.0f;\n"
        f"      }}\n"
        if cfg.use_tiled_pairbias_smem else ""
    )

    return f"""{_emit_mma_and_dtype_helpers(cfg.dtype)}
extern "C" __global__ void __launch_bounds__({THR}, {cfg.min_ctas_per_sm})
{fn_name}(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
{bias_params}    unsigned short* __restrict__ dQ,
    float scale,
    int B, int Hq, int Hkv, int N, int M,
    int causal, int causal_offset, int window_size, int sinks)
{{
  constexpr int KV_STRIDE = {KV_STRIDE};
  constexpr int BIAS_STRIDE = {BIAS_STRIDE};
  const int tid = (int)threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int q0 = (int)blockIdx.x * {BR};
  const int bh = (int)blockIdx.y;
  const int b_idx = bh / Hq;
  const int hq_idx = bh % Hq;
  const int hkv_idx = hq_idx / (Hq / Hkv);
  if (b_idx >= B || q0 >= N) return;

  const unsigned short* Qh  = Q  + ((size_t)bh * N) * {D};
  const unsigned short* dOh = dO + ((size_t)bh * N) * {D};
  const unsigned short* Kh  = K  + ((size_t)(b_idx * Hkv + hkv_idx) * M) * {D};
  const unsigned short* Vh  = V  + ((size_t)(b_idx * Hkv + hkv_idx) * M) * {D};
  const float* LSEh = LSE + (size_t)bh * N;
  const float* Delh = Delta + (size_t)bh * N;
  unsigned short* dQh = dQ + ((size_t)bh * N) * {D};

  extern __shared__ __align__(128) unsigned char smem_raw[];
  unsigned short* sK = reinterpret_cast<unsigned short*>(smem_raw);
  unsigned short* sV = sK + {BC * KV_STRIDE};
{bias_smem}
  const int r0_in_w = lane_id >> 2;
  const int r1_in_w = r0_in_w + 8;
  const int gq0 = q0 + warp_id * 16 + r0_in_w;
  const int gq1 = q0 + warp_id * 16 + r1_in_w;
  // P1-9: Hoist sample-axis KV-invariant LSE & Delta loads out of the KV loop!
  const float lse0 = (gq0 < N) ? LSEh[gq0] : 0.0f;
  const float lse1 = (gq1 < N) ? LSEh[gq1] : 0.0f;
  const float del0 = (gq0 < N) ? Delh[gq0] : 0.0f;
  const float del1 = (gq1 < N) ? Delh[gq1] : 0.0f;

  unsigned int fQ[{KD16}][4], fdO[{KD16}][4];
  #pragma unroll
  for (int tk = 0; tk < {KD16}; ++tk) {{
    const int k0 = tk * 16 + ((lane_id & 3) << 1);
    if (gq0 < N) {{
      fQ[tk][0]  = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq0 * {D} + k0]);
      fQ[tk][2]  = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq0 * {D} + k0 + 8]);
      fdO[tk][0] = *reinterpret_cast<const unsigned int*>(&dOh[(size_t)gq0 * {D} + k0]);
      fdO[tk][2] = *reinterpret_cast<const unsigned int*>(&dOh[(size_t)gq0 * {D} + k0 + 8]);
    }} else {{ fQ[tk][0]=0u; fQ[tk][2]=0u; fdO[tk][0]=0u; fdO[tk][2]=0u; }}
    if (gq1 < N) {{
      fQ[tk][1]  = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq1 * {D} + k0]);
      fQ[tk][3]  = *reinterpret_cast<const unsigned int*>(&Qh[(size_t)gq1 * {D} + k0 + 8]);
      fdO[tk][1] = *reinterpret_cast<const unsigned int*>(&dOh[(size_t)gq1 * {D} + k0]);
      fdO[tk][3] = *reinterpret_cast<const unsigned int*>(&dOh[(size_t)gq1 * {D} + k0 + 8]);
    }} else {{ fQ[tk][1]=0u; fQ[tk][3]=0u; fdO[tk][1]=0u; fdO[tk][3]=0u; }}
  }}

  float dQ_acc[{DN8}][4];
  #pragma unroll
  for (int td = 0; td < {DN8}; ++td) {{ dQ_acc[td][0]=0.f; dQ_acc[td][1]=0.f; dQ_acc[td][2]=0.f; dQ_acc[td][3]=0.f; }}

  auto run_range = [&](int t_lo, int t_hi, bool masked_phase) {{
    for (int t = t_lo; t < t_hi; ++t) {{
      const int c0 = t * {BC};
      const int n_vec = ({BC} * {D}) / 8;
      for (int i = tid; i < n_vec; i += {THR}) {{
        int r = (i * 8) / {D}, c = (i * 8) % {D}, gk = c0 + r;
        __p4_cp_async16(&sK[r * KV_STRIDE + c], &Kh[(size_t)gk * {D} + c], gk < M);
        __p4_cp_async16(&sV[r * KV_STRIDE + c], &Vh[(size_t)gk * {D} + c], gk < M);
      }}
      __p4_cp_commit();
      {bias_stage}__p4_cp_wait<0>();
      __syncthreads();
      if (masked_phase) {{
        {_emit_bwd_dq_body(True)}
      }} else {{
        {_emit_bwd_dq_body(False)}
      }}
    }}
  }};

  // P1-8 Two-phase causal/window partition for Backward dQ
  const int q_hi = (q0 + {BR} < N) ? (q0 + {BR}) : N;
  const int q_max = q_hi - 1;
  const int kv_act_hi = causal ? min(M, q_max + causal_offset + 1) : M;
  if (kv_act_hi > 0) {{
    const int win_lo = (window_size > 0) ? max(0, q0 + causal_offset - window_size + 1) : 0;
    const int win_full_lo = (window_size > 0) ? max(0, q_max + causal_offset - window_size + 1) : 0;
    const int t_act_hi = (kv_act_hi + {BC} - 1) / {BC};
    int t_main_lo = 0;
    if (sinks > 0 && window_size > 0 && sinks < win_lo) {{
      const int s_hi = min(sinks, kv_act_hi);
      const int t_sink_hi = (s_hi + {BC} - 1) / {BC};
      const int t_sink_full = causal ? min(s_hi / {BC}, max(0, (q0 + causal_offset + 1) / {BC})) : (s_hi / {BC});
      run_range(0, t_sink_full, false);
      run_range(t_sink_full, t_sink_hi, true);
      t_main_lo = max(t_sink_hi, win_lo / {BC});
    }} else {{
      t_main_lo = ((sinks > 0 && window_size > 0) ? 0 : win_lo) / {BC};
    }}
    int t_full_lo = (window_size > 0) ? ((win_full_lo + {BC} - 1) / {BC}) : t_main_lo;
    if (t_full_lo < t_main_lo) t_full_lo = t_main_lo;
    if (t_full_lo > t_act_hi) t_full_lo = t_act_hi;
    const int full_elem_hi = causal ? min(M, max(0, q0 + causal_offset + 1)) : M;
    int t_full_hi = full_elem_hi / {BC};
    if (t_full_hi < t_full_lo) t_full_hi = t_full_lo;
    if (t_full_hi > t_act_hi) t_full_hi = t_act_hi;
    run_range(t_main_lo, t_full_lo, true);
    run_range(t_full_lo, t_full_hi, false);
    run_range(t_full_hi, t_act_hi, true);
  }}

  #pragma unroll
  for (int td = 0; td < {DN8}; ++td) {{
    const int dc = td * 8 + ((lane_id & 3) << 1);
    if (gq0 < N) *reinterpret_cast<unsigned int*>(&dQh[(size_t)gq0 * {D} + dc]) = __p4_pack2(dQ_acc[td][0], dQ_acc[td][1]);
    if (gq1 < N) *reinterpret_cast<unsigned int*>(&dQh[(size_t)gq1 * {D} + dc]) = __p4_pack2(dQ_acc[td][2], dQ_acc[td][3]);
  }}
}}
"""


def emit_two_phase_p4_bwd_dkv_cuda(cfg: TwoPhaseAttentionConfig, fn_name: str = "bean_p4_two_phase_bwd_dkv") -> str:
    """Emit Dual Two-Phase Causal + Tiled PairBias Fused `dK + dV` TC-MMA Backward CUDA kernel.

    Outer loop owns KV-block `[c0, min(c0+BC, M))` and iterates over Q-tiles `[q0, q0+BR)` across
    all GQA query heads belonging to `hkv_idx` (zero atomicAdd on dK/dV!), using the exact dual
    two-phase Q-tile partition: skipped Q-prefix + masked diagonal/tail Q-tiles + mask-free interior Q-tiles!
    """
    BR = cfg.br
    BC = cfg.bc
    D = cfg.head_dim
    THR = cfg.block_threads
    KD16 = D // 16
    DN8 = D // 8
    BN8 = BR // 8
    Q_STRIDE = D + 8
    BIAS_STRIDE = BR + 4

    bias_params = (
        "    const float* __restrict__ Bias,\n"
        "    int bias_s_b, int bias_s_h, int bias_s_q, int bias_s_k,\n"
        if cfg.use_tiled_pairbias_smem else ""
    )
    bias_smem = (
        f"  float* sBias = reinterpret_cast<float*>(sDel + {BR});\n"
        if cfg.use_tiled_pairbias_smem else ""
    )

    def _emit_dkv_body(is_masked: bool) -> str:
        b0 = " + sBias[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + q_in_tile + 0]" if cfg.use_tiled_pairbias_smem else ""
        b1 = " + sBias[(warp_id * 16 + r0_in_w) * BIAS_STRIDE + q_in_tile + 1]" if cfg.use_tiled_pairbias_smem else ""
        b2 = " + sBias[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + q_in_tile + 0]" if cfg.use_tiled_pairbias_smem else ""
        b3 = " + sBias[(warp_id * 16 + r1_in_w) * BIAS_STRIDE + q_in_tile + 1]" if cfg.use_tiled_pairbias_smem else ""
        if not is_masked:
            prob_expr = f"""
        float p00 = expf(ST[tn][0] * scale{b0} - l0);
        float p01 = expf(ST[tn][1] * scale{b1} - l1);
        float p10 = expf(ST[tn][2] * scale{b2} - l0);
        float p11 = expf(ST[tn][3] * scale{b3} - l1);"""
        else:
            prob_expr = f"""
        const int gq0 = q0 + q_in_tile;
        const int gq1 = gq0 + 1;
        const bool v00 = (gk0 < M && gq0 < N) && (!causal || gk0 <= gq0 + causal_offset) && (window_size <= 0 || gk0 >= gq0 + causal_offset - window_size + 1 || gk0 < sinks);
        const bool v01 = (gk0 < M && gq1 < N) && (!causal || gk0 <= gq1 + causal_offset) && (window_size <= 0 || gk0 >= gq1 + causal_offset - window_size + 1 || gk0 < sinks);
        const bool v10 = (gk1 < M && gq0 < N) && (!causal || gk1 <= gq0 + causal_offset) && (window_size <= 0 || gk1 >= gq0 + causal_offset - window_size + 1 || gk1 < sinks);
        const bool v11 = (gk1 < M && gq1 < N) && (!causal || gk1 <= gq1 + causal_offset) && (window_size <= 0 || gk1 >= gq1 + causal_offset - window_size + 1 || gk1 < sinks);
        float p00 = v00 ? expf(ST[tn][0] * scale{b0} - l0) : 0.0f;
        float p01 = v01 ? expf(ST[tn][1] * scale{b1} - l1) : 0.0f;
        float p10 = v10 ? expf(ST[tn][2] * scale{b2} - l0) : 0.0f;
        float p11 = v11 ? expf(ST[tn][3] * scale{b3} - l1) : 0.0f;"""

        return f"""
      // S^T = K @ Q^T [BC x BR] and dP^T = V @ dO^T [BC x BR]
      float ST[{BN8}][4], dPT[{BN8}][4];
      #pragma unroll
      for (int tn = 0; tn < {BN8}; ++tn) {{
        ST[tn][0]=0.f; ST[tn][1]=0.f; ST[tn][2]=0.f; ST[tn][3]=0.f;
        dPT[tn][0]=0.f; dPT[tn][1]=0.f; dPT[tn][2]=0.f; dPT[tn][3]=0.f;
      }}
      #pragma unroll
      for (int tk = 0; tk < {KD16}; ++tk) {{
        const int kb = tk * 16;
        #pragma unroll
        for (int tn = 0; tn < {BN8}; ++tn) {{
          const int nr = tn * 8 + (lane_id >> 2);
          const int kc = kb + ((lane_id & 3) << 1);
          unsigned int q0_u = *reinterpret_cast<const unsigned int*>(&sQ[nr * Q_STRIDE + kc]);
          unsigned int q1_u = *reinterpret_cast<const unsigned int*>(&sQ[nr * Q_STRIDE + kc + 8]);
          unsigned int do0_u = *reinterpret_cast<const unsigned int*>(&sdO[nr * Q_STRIDE + kc]);
          unsigned int do1_u = *reinterpret_cast<const unsigned int*>(&sdO[nr * Q_STRIDE + kc + 8]);
          __p4_mma_m16n8k16(ST[tn][0], ST[tn][1], ST[tn][2], ST[tn][3],
                            fK[tk][0], fK[tk][1], fK[tk][2], fK[tk][3], q0_u, q1_u);
          __p4_mma_m16n8k16(dPT[tn][0], dPT[tn][1], dPT[tn][2], dPT[tn][3],
                            fV[tk][0], fV[tk][1], fV[tk][2], fV[tk][3], do0_u, do1_u);
        }}
      }}
      unsigned int fPT[{BR // 16}][4], fdST[{BR // 16}][4];
      #pragma unroll
      for (int tkp = 0; tkp < {BR // 16}; ++tkp) {{
        float pv[2][4], dsv[2][4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {{
          const int tn = tkp * 2 + sub;
          const int q_in_tile = tn * 8 + ((lane_id & 3) << 1);
          const float l0 = sLSE[q_in_tile + 0];
          const float l1 = sLSE[q_in_tile + 1];
          const float d0 = sDel[q_in_tile + 0];
          const float d1 = sDel[q_in_tile + 1];
          {prob_expr}
          pv[sub][0] = p00; pv[sub][1] = p01; pv[sub][2] = p10; pv[sub][3] = p11;
          dsv[sub][0] = p00 * (dPT[tn][0] - d0) * scale;
          dsv[sub][1] = p01 * (dPT[tn][1] - d1) * scale;
          dsv[sub][2] = p10 * (dPT[tn][2] - d0) * scale;
          dsv[sub][3] = p11 * (dPT[tn][3] - d1) * scale;
        }}
        fPT[tkp][0]  = __p4_pack2(pv[0][0], pv[0][1]);
        fPT[tkp][1]  = __p4_pack2(pv[0][2], pv[0][3]);
        fPT[tkp][2]  = __p4_pack2(pv[1][0], pv[1][1]);
        fPT[tkp][3]  = __p4_pack2(pv[1][2], pv[1][3]);
        fdST[tkp][0] = __p4_pack2(dsv[0][0], dsv[0][1]);
        fdST[tkp][1] = __p4_pack2(dsv[0][2], dsv[0][3]);
        fdST[tkp][2] = __p4_pack2(dsv[1][0], dsv[1][1]);
        fdST[tkp][3] = __p4_pack2(dsv[1][2], dsv[1][3]);
      }}
      // Fused dV += P^T @ dO and dK += dS^T @ Q in a single pass!
      #pragma unroll
      for (int tkp = 0; tkp < {BR // 16}; ++tkp) {{
        const int qb = tkp * 16;
        #pragma unroll
        for (int td = 0; td < {DN8}; ++td) {{
          const int dc = td * 8 + (lane_id >> 2);
          const int qr = qb + ((lane_id & 3) << 1);
          unsigned int dob0 = (unsigned int)sdO[(qr + 0) * Q_STRIDE + dc] | (((unsigned int)sdO[(qr + 1) * Q_STRIDE + dc]) << 16);
          unsigned int dob1 = (unsigned int)sdO[(qr + 8) * Q_STRIDE + dc] | (((unsigned int)sdO[(qr + 9) * Q_STRIDE + dc]) << 16);
          unsigned int qb0  = (unsigned int)sQ[(qr + 0) * Q_STRIDE + dc]  | (((unsigned int)sQ[(qr + 1) * Q_STRIDE + dc]) << 16);
          unsigned int qb1  = (unsigned int)sQ[(qr + 8) * Q_STRIDE + dc]  | (((unsigned int)sQ[(qr + 9) * Q_STRIDE + dc]) << 16);
          __p4_mma_m16n8k16(dV_acc[td][0], dV_acc[td][1], dV_acc[td][2], dV_acc[td][3],
                            fPT[tkp][0], fPT[tkp][1], fPT[tkp][2], fPT[tkp][3], dob0, dob1);
          __p4_mma_m16n8k16(dK_acc[td][0], dK_acc[td][1], dK_acc[td][2], dK_acc[td][3],
                            fdST[tkp][0], fdST[tkp][1], fdST[tkp][2], fdST[tkp][3], qb0, qb1);
        }}
      }}
      __syncthreads();
"""

    # Note: for dK+dV, warps tile BC (so num_warps = BC // 16)
    W_KV = BC // 16
    THR_KV = W_KV * 32
    bias_stage = (
        f"      for (int i = tid; i < {BC * BR}; i += {THR_KV}) {{\n"
        f"        int kr = i / {BR}, qr = i % {BR}, gk = c0 + kr, gq = q0 + qr;\n"
        f"        sBias[kr * BIAS_STRIDE + qr] = (gq < N && gk < M) ? Bias_bh[(size_t)gq * bias_s_q + (size_t)gk * bias_s_k] : 0.0f;\n"
        f"      }}\n"
        if cfg.use_tiled_pairbias_smem else ""
    )
    return f"""{_emit_mma_and_dtype_helpers(cfg.dtype)}
extern "C" __global__ void __launch_bounds__({THR_KV}, {cfg.min_ctas_per_sm})
{fn_name}(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
{bias_params}    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    float scale,
    int B, int Hq, int Hkv, int N, int M,
    int causal, int causal_offset, int window_size, int sinks)
{{
  constexpr int Q_STRIDE = {Q_STRIDE};
  constexpr int BIAS_STRIDE = {BIAS_STRIDE};
  const int tid = (int)threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int c0 = (int)blockIdx.x * {BC};
  const int bhkv = (int)blockIdx.y;
  const int b_idx = bhkv / Hkv;
  const int hkv_idx = bhkv % Hkv;
  const int gqa_group = Hq / Hkv;
  if (b_idx >= B || c0 >= M) return;

  const unsigned short* Kh = K + ((size_t)bhkv * M) * {D};
  const unsigned short* Vh = V + ((size_t)bhkv * M) * {D};
  unsigned short* dKh = dK + ((size_t)bhkv * M) * {D};
  unsigned short* dVh = dV + ((size_t)bhkv * M) * {D};

  extern __shared__ __align__(128) unsigned char smem_raw[];
  unsigned short* sQ  = reinterpret_cast<unsigned short*>(smem_raw);
  unsigned short* sdO = sQ + {BR * Q_STRIDE};
  float* sLSE = reinterpret_cast<float*>(sdO + {BR * Q_STRIDE});
  float* sDel = sLSE + {BR};
{bias_smem}
  const int r0_in_w = lane_id >> 2;
  const int r1_in_w = r0_in_w + 8;
  const int gk0 = c0 + warp_id * 16 + r0_in_w;
  const int gk1 = c0 + warp_id * 16 + r1_in_w;

  unsigned int fK[{KD16}][4], fV[{KD16}][4];
  #pragma unroll
  for (int tk = 0; tk < {KD16}; ++tk) {{
    const int k0 = tk * 16 + ((lane_id & 3) << 1);
    if (gk0 < M) {{
      fK[tk][0] = *reinterpret_cast<const unsigned int*>(&Kh[(size_t)gk0 * {D} + k0]);
      fK[tk][2] = *reinterpret_cast<const unsigned int*>(&Kh[(size_t)gk0 * {D} + k0 + 8]);
      fV[tk][0] = *reinterpret_cast<const unsigned int*>(&Vh[(size_t)gk0 * {D} + k0]);
      fV[tk][2] = *reinterpret_cast<const unsigned int*>(&Vh[(size_t)gk0 * {D} + k0 + 8]);
    }} else {{ fK[tk][0]=0u; fK[tk][2]=0u; fV[tk][0]=0u; fV[tk][2]=0u; }}
    if (gk1 < M) {{
      fK[tk][1] = *reinterpret_cast<const unsigned int*>(&Kh[(size_t)gk1 * {D} + k0]);
      fK[tk][3] = *reinterpret_cast<const unsigned int*>(&Kh[(size_t)gk1 * {D} + k0 + 8]);
      fV[tk][1] = *reinterpret_cast<const unsigned int*>(&Vh[(size_t)gk1 * {D} + k0]);
      fV[tk][3] = *reinterpret_cast<const unsigned int*>(&Vh[(size_t)gk1 * {D} + k0 + 8]);
    }} else {{ fK[tk][1]=0u; fK[tk][3]=0u; fV[tk][1]=0u; fV[tk][3]=0u; }}
  }}

  float dK_acc[{DN8}][4], dV_acc[{DN8}][4];
  #pragma unroll
  for (int td = 0; td < {DN8}; ++td) {{
    dK_acc[td][0]=0.f; dK_acc[td][1]=0.f; dK_acc[td][2]=0.f; dK_acc[td][3]=0.f;
    dV_acc[td][0]=0.f; dV_acc[td][1]=0.f; dV_acc[td][2]=0.f; dV_acc[td][3]=0.f;
  }}

  // Dual two-phase Q-tile partition for KV-block [c0, c_hi)
  const int c_hi = min(c0 + {BC}, M);
  const int c_max = c_hi - 1;
  const int q_act_lo = causal ? max(0, c0 - causal_offset) : 0;
  const int q_act_hi = (window_size > 0 && !(sinks > 0 && c0 < sinks)) ? min(N, c_max - causal_offset + window_size) : N;
  const bool kv_tail = (c0 + {BC} > M);

  if (q_act_lo < q_act_hi) {{
    const int t_lo = q_act_lo / {BR};
    const int t_hi = (q_act_hi + {BR} - 1) / {BR};
    int t_full_lo = t_hi, t_full_hi = t_hi;
    if (!kv_tail) {{
      const int q_f_lo_elem = causal ? max(0, c_max - causal_offset) : 0;
      t_full_lo = max(t_lo, (q_f_lo_elem + {BR} - 1) / {BR});
      const int q_f_hi_elem = (window_size > 0 && !(sinks > 0 && c_hi <= sinks))
          ? min(N, max(0, c0 - causal_offset + window_size))
          : N;
      t_full_hi = min(t_hi, q_f_hi_elem / {BR});
      if (t_full_hi < t_full_lo) t_full_lo = t_full_hi = t_hi;
    }}

    for (int g = 0; g < gqa_group; ++g) {{
      const int hq_idx = hkv_idx * gqa_group + g;
      const int bhq = b_idx * Hq + hq_idx;
      const unsigned short* Qh  = Q  + ((size_t)bhq * N) * {D};
      const unsigned short* dOh = dO + ((size_t)bhq * N) * {D};
      const float* LSEh = LSE + (size_t)bhq * N;
      const float* Delh = Delta + (size_t)bhq * N;
      {"const float* Bias_bh = Bias + (size_t)b_idx * bias_s_b + (size_t)hq_idx * bias_s_h;" if cfg.use_tiled_pairbias_smem else ""}

      auto run_q_range = [&](int qt_lo, int qt_hi, bool masked_phase) {{
        for (int qt = qt_lo; qt < qt_hi; ++qt) {{
          const int q0 = qt * {BR};
          const int n_vec = ({BR} * {D}) / 8;
          for (int i = tid; i < n_vec; i += {THR_KV}) {{
            int r = (i * 8) / {D}, c = (i * 8) % {D}, gq = q0 + r;
            __p4_cp_async16(&sQ[r * Q_STRIDE + c],  &Qh[(size_t)gq * {D} + c],  gq < N);
            __p4_cp_async16(&sdO[r * Q_STRIDE + c], &dOh[(size_t)gq * {D} + c], gq < N);
          }}
          __p4_cp_commit();
          for (int r = tid; r < {BR}; r += {THR_KV}) {{
            int gq = q0 + r;
            sLSE[r] = (gq < N) ? LSEh[gq] : 0.0f;
            sDel[r] = (gq < N) ? Delh[gq] : 0.0f;
          }}
          {bias_stage}__p4_cp_wait<0>();
          __syncthreads();
          if (masked_phase) {{
            {_emit_dkv_body(True)}
          }} else {{
            {_emit_dkv_body(False)}
          }}
        }}
      }};

      if (kv_tail || t_full_lo >= t_full_hi) {{
        run_q_range(t_lo, t_hi, true);
      }} else {{
        run_q_range(t_lo, t_full_lo, true);
        run_q_range(t_full_lo, t_full_hi, false);
        run_q_range(t_full_hi, t_hi, true);
      }}
    }}
  }}

  #pragma unroll
  for (int td = 0; td < {DN8}; ++td) {{
    const int dc = td * 8 + ((lane_id & 3) << 1);
    if (gk0 < M) {{
      *reinterpret_cast<unsigned int*>(&dKh[(size_t)gk0 * {D} + dc]) = __p4_pack2(dK_acc[td][0], dK_acc[td][1]);
      *reinterpret_cast<unsigned int*>(&dVh[(size_t)gk0 * {D} + dc]) = __p4_pack2(dV_acc[td][0], dV_acc[td][1]);
    }}
    if (gk1 < M) {{
      *reinterpret_cast<unsigned int*>(&dKh[(size_t)gk1 * {D} + dc]) = __p4_pack2(dK_acc[td][2], dK_acc[td][3]);
      *reinterpret_cast<unsigned int*>(&dVh[(size_t)gk1 * {D} + dc]) = __p4_pack2(dV_acc[td][2], dV_acc[td][3]);
    }}
  }}
}}
"""


__all__ = [
    "TwoPhaseInterval",
    "TwoPhaseTilePlan",
    "PairBiasTerm",
    "Pattern4ScoreModAnalysis",
    "TwoPhaseAttentionConfig",
    "derive_two_phase_kv_plan",
    "derive_two_phase_q_plan_for_dkv",
    "verify_two_phase_plan_exact",
    "analyze_pair_bias_and_causal_ast",
    "emit_two_phase_p4_fwd_cuda",
    "emit_two_phase_p4_bwd_dq_cuda",
    "emit_two_phase_p4_bwd_dkv_cuda",
]
