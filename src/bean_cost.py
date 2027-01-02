"""Bean v0.6 Part 4 — Backend-Independent Symbolic Computational Cost Algebra (`bean_cost.py`).

Provides symbolic, GPU-free computational cost analysis, comparison, and
Lean-4-checked cost-reduction certification.

Explicitly distinguishes four cost layers (`CostLayer`):
  - `ABSTRACT_LOGICAL`: Symbolic cost extracted directly from typed Bean AST
  - `LOWERED_IR`: Cost extracted from lowered `KernelModule` (loops, vector packs, MMA, sync)
  - `ESTIMATED_PHYSICAL`: Bandwidth / packed-byte / alignment analytical traffic estimate
  - `MEASURED_HARDWARE`: Optional actual hardware timing / counters (never fabricated!)

Supports:
  - Symbolic multivariate polynomial expressions (`SymCost`) over symbolic dims & sparsity vars
  - Arithmetic ops by class (`fp_add_sub`, `fp_mul`, `fp_div`, `fp_special`, `int_arith`, `bit_ops`, `cmp`)
  - Memory reads & writes by memory space (`gmem`, `smem`, `reg`), plus packed storage bytes
  - Peak live memory (`peak_live_bytes`)
  - Parallel critical path (`critical_path_ops`) vs total work (`total_ops`)
  - Synchronization & communication counts (`cta_barriers`, `warp_shuffles`, `atomics`, `comm_bytes`)
  - Data-dependent `[lower, expected, upper]` bounds (sparsity / early termination)
  - Offline preparation & amortization (`amortized_cost(num_uses)`)
  - Joint Lean 4 machine-checked Equivalence + Strict Cost Reduction certificates
    (`certify_cost_reduction_lean` -> `Bean.Verified.CostAlgebra.validateEquivCostReduction_sound`).

Zero external dependencies (100% Python stdlib core).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import bean_ast as ast
import bean_equiv as eq
from bean_kir import (
    KAsyncCopyG2S,
    KBinOp,
    KBlockReduce,
    KCtaBarrier,
    KDeclSmem,
    KernelModule,
    KFma,
    KIf,
    KLoadGmem,
    KLoop,
    KStoreGmem,
    KTcMmaGrid,
    KUnOp,
    KVecLoadPack,
    KWarpReduce,
)
from bean_typecheck import TypedProgram, typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS, _run_lean_certificate


class CostLayer(str, Enum):
    ABSTRACT_LOGICAL = "abstract_logical"
    LOWERED_IR = "lowered_ir"
    ESTIMATED_PHYSICAL = "estimated_physical"
    MEASURED_HARDWARE = "measured_hardware"


# ---------------------------------------------------------------------------
# 1. Exact Symbolic Multivariate Polynomial Cost Expression (`SymCost`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SymCost:
    """Exact non-negative multivariate polynomial over symbolic dimensions:
    maps sorted variable-name tuples (monomials) to integer/float coefficients."""

    terms: Tuple[Tuple[Tuple[str, ...], Union[int, float]], ...] = ()

    @classmethod
    def const(cls, v: Union[int, float]) -> "SymCost":
        return cls(()) if v == 0 else cls((((), v),))

    @classmethod
    def var(cls, name: str) -> "SymCost":
        if str(name).isdigit():
            return cls.const(int(name))
        return cls((((str(name),), 1),))

    def _to_map(self) -> Dict[Tuple[str, ...], Union[int, float]]:
        out: Dict[Tuple[str, ...], Union[int, float]] = {}
        for m, c in self.terms:
            nv = out.get(m, 0) + c
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
        return out

    @classmethod
    def _from_map(cls, mp: Mapping[Tuple[str, ...], Union[int, float]]) -> "SymCost":
        items = sorted(((m, c) for m, c in mp.items() if c != 0), key=lambda kv: (len(kv[0]), kv[0]))
        return cls(tuple(items))

    def __add__(self, other: "SymCost") -> "SymCost":
        mp = self._to_map()
        for m, c in other.terms:
            nv = mp.get(m, 0) + c
            if nv == 0:
                mp.pop(m, None)
            else:
                mp[m] = nv
        return SymCost._from_map(mp)

    def __mul__(self, other: "SymCost") -> "SymCost":
        if not self.terms or not other.terms:
            return SymCost(())
        mp: Dict[Tuple[str, ...], Union[int, float]] = {}
        for m1, c1 in self.terms:
            for m2, c2 in other.terms:
                mk = tuple(sorted(m1 + m2))
                nv = mp.get(mk, 0) + c1 * c2
                if nv == 0:
                    mp.pop(mk, None)
                else:
                    mp[mk] = nv
        return SymCost._from_map(mp)

    def scale(self, factor: Union[int, float]) -> "SymCost":
        return self * SymCost.const(factor)

    def eval(self, dims: Mapping[str, Union[int, float]]) -> Union[int, float]:
        total: Union[int, float] = 0
        for m, c in self.terms:
            p: Union[int, float] = c
            for v in m:
                if v not in dims:
                    raise KeyError(f"Missing symbolic dimension {v!r} for SymCost evaluation")
                p *= dims[v]
            total += p
        return total

    def dominates_le(self, other: "SymCost") -> bool:
        """Sufficient symbolic proof that `self <= other` for ALL non-negative dims."""
        m1 = self._to_map()
        m2 = other._to_map()
        all_keys = set(m1.keys()) | set(m2.keys())
        return all(m1.get(k, 0) <= m2.get(k, 0) for k in all_keys)

    def dominates_lt(self, other: "SymCost") -> bool:
        """Sufficient symbolic proof that `self < other` for ALL strictly positive dims (`>= 1`)."""
        m1 = self._to_map()
        m2 = other._to_map()
        all_keys = set(m1.keys()) | set(m2.keys())
        return all(m1.get(k, 0) <= m2.get(k, 0) for k in all_keys) and any(
            m1.get(k, 0) < m2.get(k, 0) for k in all_keys
        )

    def format(self) -> str:
        if not self.terms:
            return "0"
        parts: List[str] = []
        for m, c in self.terms:
            if not m:
                parts.append(str(c))
            else:
                vstr = "*".join(m)
                parts.append(vstr if c == 1 else f"{c}*{vstr}")
        return " + ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {"expr": self.format(), "terms": [[list(m), c] for m, c in self.terms]}


ZERO_COST = SymCost.const(0)
ONE_COST = SymCost.const(1)

_DTYPE_BYTES: Dict[str, float] = {
    "f32": 4.0, "i32": 4.0, "u32": 4.0, "f16": 2.0, "bf16": 2.0,
    "f8e4m3": 1.0, "f8e5m2": 1.0, "i8": 1.0, "u8": 1.0,
    "i4x2": 1.0, "f4e2m1x2": 1.0, "u64": 8.0, "bool": 1.0,
}


@dataclass(frozen=True)
class DataDependentCostBounds:
    """Explicit `[lower, expected, upper]` bounds for data-dependent / sparse workloads."""

    lower: SymCost
    expected: SymCost
    upper: SymCost

    def eval(self, dims: Mapping[str, Union[int, float]]) -> Tuple[float, float, float]:
        return (float(self.lower.eval(dims)), float(self.expected.eval(dims)), float(self.upper.eval(dims)))


@dataclass(frozen=True)
class SymbolicCostReport:
    """Complete multi-dimensional symbolic computational cost report."""

    program_name: str
    layer: CostLayer
    # Arithmetic counts by class
    fp_add_sub: SymCost = ZERO_COST
    fp_mul: SymCost = ZERO_COST
    fp_div: SymCost = ZERO_COST
    fp_special: SymCost = ZERO_COST
    int_arith: SymCost = ZERO_COST
    bit_ops: SymCost = ZERO_COST
    comparisons: SymCost = ZERO_COST
    # Memory ops & traffic by space
    gmem_reads: SymCost = ZERO_COST
    gmem_writes: SymCost = ZERO_COST
    gmem_bytes: SymCost = ZERO_COST
    smem_reads: SymCost = ZERO_COST
    smem_writes: SymCost = ZERO_COST
    reg_ops: SymCost = ZERO_COST
    packed_storage_bytes: SymCost = ZERO_COST
    peak_live_bytes: SymCost = ZERO_COST
    # Parallelism, synchronization & communication
    critical_path_ops: SymCost = ZERO_COST
    cta_barriers: SymCost = ZERO_COST
    warp_shuffles: SymCost = ZERO_COST
    atomic_ops: SymCost = ZERO_COST
    comm_bytes: SymCost = ZERO_COST
    # Data-dependent bounds & offline amortization
    work_bounds: Optional[DataDependentCostBounds] = None
    offline_prep_ops: SymCost = ZERO_COST
    assumptions: Tuple[str, ...] = ()

    @property
    def total_fp_ops(self) -> SymCost:
        return self.fp_add_sub + self.fp_mul + self.fp_div + self.fp_special

    @property
    def total_arith_ops(self) -> SymCost:
        return self.total_fp_ops + self.int_arith + self.bit_ops + self.comparisons

    def amortized_ops(self, num_uses: int) -> SymCost:
        if num_uses <= 0:
            raise ValueError("num_uses must be positive")
        return self.total_arith_ops + self.offline_prep_ops.scale(1.0 / float(num_uses))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_name": self.program_name,
            "layer": self.layer.value,
            "total_fp_ops": self.total_fp_ops.format(),
            "total_arith_ops": self.total_arith_ops.format(),
            "fp_add_sub": self.fp_add_sub.format(),
            "fp_mul": self.fp_mul.format(),
            "fp_div": self.fp_div.format(),
            "fp_special": self.fp_special.format(),
            "int_arith": self.int_arith.format(),
            "bit_ops": self.bit_ops.format(),
            "comparisons": self.comparisons.format(),
            "gmem_reads": self.gmem_reads.format(),
            "gmem_writes": self.gmem_writes.format(),
            "gmem_bytes": self.gmem_bytes.format(),
            "smem_reads": self.smem_reads.format(),
            "smem_writes": self.smem_writes.format(),
            "packed_storage_bytes": self.packed_storage_bytes.format(),
            "peak_live_bytes": self.peak_live_bytes.format(),
            "critical_path_ops": self.critical_path_ops.format(),
            "cta_barriers": self.cta_barriers.format(),
            "warp_shuffles": self.warp_shuffles.format(),
            "atomic_ops": self.atomic_ops.format(),
            "offline_prep_ops": self.offline_prep_ops.format(),
            "assumptions": list(self.assumptions),
        }


# ---------------------------------------------------------------------------
# 2. Abstract Logical Cost Analyzer (AST -> SymbolicCostReport, Zero GPU!)
# ---------------------------------------------------------------------------

def _shape_prod_sym(shape: Sequence[Union[int, str]]) -> SymCost:
    acc = ONE_COST
    for s in shape:
        acc = acc * SymCost.var(str(s))
    return acc


def analyze_program_cost(
    program: Union[str, ast.BeanProgram, TypedProgram],
    *,
    sparsity_density_bounds: Optional[Tuple[float, float, float]] = None,
    offline_prep_ops: SymCost = ZERO_COST,
    packed_bytes_override: Optional[Mapping[str, float]] = None,
) -> SymbolicCostReport:
    """Backend-independent symbolic cost analysis directly on a Bean program AST."""
    if isinstance(program, str):
        tp = typecheck_program(ast.parse_bean_source(program))
    elif isinstance(program, ast.BeanProgram):
        tp = typecheck_program(program)
    else:
        tp = program
    prog = tp.program
    pb_map = dict(packed_bytes_override or {})

    in_b = {p.name: pb_map.get(p.name, _DTYPE_BYTES.get(p.dtype, 4.0)) for p in prog.inputs}
    out_b = {p.name: pb_map.get(p.name, _DTYPE_BYTES.get(p.dtype, 4.0)) for p in prog.outputs}

    def _expr_cost(e: ast.Expr) -> Dict[str, SymCost]:
        c = {k: ZERO_COST for k in (
            "fp_add_sub", "fp_mul", "fp_div", "fp_special", "int_arith",
            "bit_ops", "comparisons", "gmem_reads", "gmem_bytes", "crit",
        )}
        if isinstance(e, (ast.NumLit, ast.VarRef, ast.AbsentExpr)):
            return c
        if isinstance(e, (ast.IndexExpr, ast.GatherExpr)):
            b = in_b.get(e.tensor, 4.0)
            c["gmem_reads"] = ONE_COST
            c["gmem_bytes"] = SymCost.const(b)
            c["crit"] = ONE_COST
            for ix in e.indices:
                if ix is not None:
                    sub = _expr_cost(ix)
                    for k in c:
                        c[k] = c[k] + sub[k]
            return c
        if isinstance(e, ast.UnaryOp):
            sub = _expr_cost(e.arg)
            for k in c:
                c[k] = sub[k]
            if e.op in ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "sin", "cos"):
                c["fp_special"] = c["fp_special"] + ONE_COST
            elif e.op in ("-", "abs"):
                c["fp_add_sub"] = c["fp_add_sub"] + ONE_COST
            elif e.op in ("i32", "u32", "f32", "f16", "bf16", "f4e2m1", "unpack_f4_lo", "unpack_f4_hi", "stop_grad", "lift_lse"):
                c["bit_ops"] = c["bit_ops"] + ONE_COST
            else:
                c["fp_special"] = c["fp_special"] + ONE_COST
            c["crit"] = c["crit"] + ONE_COST
            return c
        if isinstance(e, ast.BitOpExpr):
            for a in e.args:
                sub = _expr_cost(a)
                for k in c:
                    c[k] = c[k] + sub[k]
            c["bit_ops"] = c["bit_ops"] + ONE_COST
            c["crit"] = c["crit"] + ONE_COST
            return c
        if isinstance(e, ast.BinOp):
            sl, sr = _expr_cost(e.lhs), _expr_cost(e.rhs)
            for k in c:
                if k == "crit":
                    c[k] = sl[k] + sr[k] + ONE_COST
                else:
                    c[k] = sl[k] + sr[k]
            if e.op in ("+", "-"):
                c["fp_add_sub"] = c["fp_add_sub"] + ONE_COST
            elif e.op == "*":
                c["fp_mul"] = c["fp_mul"] + ONE_COST
            elif e.op == "/":
                c["fp_div"] = c["fp_div"] + ONE_COST
            elif e.op in ("<", "<=", ">", ">=", "==", "!=", "&&", "||"):
                c["comparisons"] = c["comparisons"] + ONE_COST
            elif e.op in ("%", "floordiv"):
                c["int_arith"] = c["int_arith"] + ONE_COST
            elif e.op in ("bit_and", "bit_or", "bit_xor", "shl", "shr", "pack_i4x2", "pack_f4e2m1x2"):
                c["bit_ops"] = c["bit_ops"] + ONE_COST
            else:
                c["fp_add_sub"] = c["fp_add_sub"] + ONE_COST
            return c
        if isinstance(e, ast.MaskExpr):
            sc, st_, sf = _expr_cost(e.cond), _expr_cost(e.true_val), _expr_cost(e.false_val)
            for k in c:
                c[k] = sc[k] + st_[k] + sf[k]
            c["comparisons"] = c["comparisons"] + ONE_COST
            c["crit"] = c["crit"] + ONE_COST
            return c
        if isinstance(e, ast.SafeIdxExpr):
            sub = _expr_cost(e.expr)
            for k in c:
                c[k] = sub[k]
            c["int_arith"] = c["int_arith"] + ONE_COST
            c["crit"] = c["crit"] + ONE_COST
            return c
        if isinstance(e, ast.ContractExpr):
            ci = tp.contracts[e.node_id]
            k_sym = SymCost.var(str(ci.k_dim))
            # Check constant slice width (`k0..k0+B`) -> exact sparse slice cost `B`, NOT full `K`!
            if ci.lhs_slice_range is not None and ci.lhs_slice_range.stop is not None and ci.lhs_slice_range.start is not None:
                st_e, sp_e = ci.lhs_slice_range.start, ci.lhs_slice_range.stop
                if isinstance(sp_e, ast.BinOp) and sp_e.op == "+" and sp_e.lhs == st_e and isinstance(sp_e.rhs, ast.NumLit):
                    k_sym = SymCost.const(int(sp_e.rhs.value))
            lb = in_b.get(ci.lhs_tensor, 4.0)
            rb = in_b.get(ci.rhs_tensor, 4.0)
            # Also account for index expressions in lhs/rhs tensor subscripts (matches Lean CostAlgebra!)
            for side_e in (e.lhs, e.rhs):
                if isinstance(side_e, (ast.IndexExpr, ast.GatherExpr)):
                    for ix in side_e.indices:
                        if ix is not None and not isinstance(ix, ast.SliceRange):
                            sub = _expr_cost(ix)
                            for k in c:
                                c[k] = c[k] + sub[k]
            c["fp_mul"] = c["fp_mul"] + k_sym
            c["fp_add_sub"] = c["fp_add_sub"] + k_sym
            c["gmem_reads"] = c["gmem_reads"] + k_sym.scale(2)
            c["gmem_bytes"] = c["gmem_bytes"] + k_sym.scale(lb + rb)
            c["crit"] = c["crit"] + k_sym.scale(2)
            return c
        if isinstance(e, ast.ClampExpr):
            sa, slo, shi = _expr_cost(e.arg), _expr_cost(e.lo), _expr_cost(e.hi)
            for k in c:
                c[k] = sa[k] + slo[k] + shi[k]
            c["comparisons"] = c["comparisons"] + SymCost.const(2)
            c["crit"] = c["crit"] + SymCost.const(2)
            return c
        if isinstance(e, ast.LetExpr):
            for _, brhs in e.bindings:
                sub = _expr_cost(brhs)
                for k in c:
                    c[k] = c[k] + sub[k]
            sr = _expr_cost(e.result)
            for k in c:
                c[k] = c[k] + sr[k]
            return c
        if isinstance(e, ast.TupleExpr):
            for el in e.elems:
                sub = _expr_cost(el)
                for k in c:
                    c[k] = c[k] + sub[k]
            return c
        return c

    def _stmts_cost(stmts: Sequence[ast.Stmt]) -> Dict[str, SymCost]:
        tot = {k: ZERO_COST for k in (
            "fp_add_sub", "fp_mul", "fp_div", "fp_special", "int_arith",
            "bit_ops", "comparisons", "gmem_reads", "gmem_writes",
            "gmem_bytes", "crit", "atomics",
        )}
        for st in stmts:
            if isinstance(st, ast.ParStmt):
                sub = _stmts_cost(st.body)
                bd = SymCost.var(str(st.bound))
                for k in tot:
                    if k == "crit":
                        # Parallel loop: critical path does NOT multiply by parallel bound!
                        tot[k] = tot[k] + sub[k]
                    else:
                        tot[k] = tot[k] + (sub[k] * bd)
            elif isinstance(st, ast.ForStmt):
                sub = _stmts_cost(st.body)
                bd = SymCost.var(str(st.bound))
                for k in tot:
                    tot[k] = tot[k] + (sub[k] * bd)
            elif isinstance(st, ast.IfStmt):
                ec = _expr_cost(st.cond)
                tb = _stmts_cost(st.then_body)
                eb = _stmts_cost(st.else_body)
                for k in tot:
                    tot[k] = tot[k] + ec.get(k, ZERO_COST) + tb[k] + eb[k]
            elif isinstance(st, ast.LetStmt):
                if isinstance(st.rhs, ast.TileFoldExpr):
                    tf = st.rhs
                    bd = SymCost.var(str(tf.bound))
                    b_sub = _stmts_cost(tf.body_stmts)
                    r_sub = _expr_cost(tf.result)
                    for k in tot:
                        step_k = b_sub[k] + r_sub.get(k, ZERO_COST)
                        if k == "fp_add_sub":
                            step_k = step_k + ONE_COST  # monoid combine op
                        elif k == "crit":
                            step_k = step_k + ONE_COST
                        tot[k] = tot[k] + (step_k * bd)
                elif isinstance(st.rhs, ast.ScanFoldExpr):
                    sf = st.rhs
                    bd = SymCost.var(str(sf.bound))
                    b_sub = _stmts_cost(sf.body_stmts)
                    r_sub = _expr_cost(sf.result)
                    for k in tot:
                        step_k = b_sub[k] + r_sub.get(k, ZERO_COST)
                        if k == "fp_add_sub":
                            step_k = step_k + ONE_COST
                        tot[k] = tot[k] + (step_k * bd)
                else:
                    ec = _expr_cost(st.rhs)
                    for k in tot:
                        tot[k] = tot[k] + ec.get(k, ZERO_COST)
            elif isinstance(st, ast.StoreStmt):
                for ix in st.indices:
                    ixc = _expr_cost(ix)
                    for k in tot:
                        tot[k] = tot[k] + ixc.get(k, ZERO_COST)
                ec = _expr_cost(st.rhs)
                for k in tot:
                    tot[k] = tot[k] + ec.get(k, ZERO_COST)
                tot["gmem_writes"] = tot["gmem_writes"] + ONE_COST
                tot["gmem_bytes"] = tot["gmem_bytes"] + SymCost.const(out_b.get(st.target, 4.0))
                if st.is_atomic:
                    tot["atomics"] = tot["atomics"] + ONE_COST
        return tot

    sc = _stmts_cost(prog.body)
    packed_bytes = ZERO_COST
    peak_bytes = ZERO_COST
    for p in list(prog.inputs) + list(prog.states) + list(prog.outputs):
        eb = pb_map.get(p.name, _DTYPE_BYTES.get(p.dtype, 4.0))
        sz = _shape_prod_sym(p.shape).scale(eb)
        packed_bytes = packed_bytes + sz
        peak_bytes = peak_bytes + sz

    total_arith = (
        sc["fp_add_sub"] + sc["fp_mul"] + sc["fp_div"] + sc["fp_special"]
        + sc["int_arith"] + sc["bit_ops"] + sc["comparisons"]
    )
    bounds: Optional[DataDependentCostBounds] = None
    if sparsity_density_bounds is not None:
        lo_r, exp_r, hi_r = sparsity_density_bounds
        bounds = DataDependentCostBounds(
            lower=total_arith.scale(lo_r),
            expected=total_arith.scale(exp_r),
            upper=total_arith.scale(hi_r),
        )

    assump = tuple(f"{d} >= 1" for d in sorted(tp.dims))
    return SymbolicCostReport(
        program_name=prog.name,
        layer=CostLayer.ABSTRACT_LOGICAL,
        fp_add_sub=sc["fp_add_sub"],
        fp_mul=sc["fp_mul"],
        fp_div=sc["fp_div"],
        fp_special=sc["fp_special"],
        int_arith=sc["int_arith"],
        bit_ops=sc["bit_ops"],
        comparisons=sc["comparisons"],
        gmem_reads=sc["gmem_reads"],
        gmem_writes=sc["gmem_writes"],
        gmem_bytes=sc["gmem_bytes"],
        packed_storage_bytes=packed_bytes,
        peak_live_bytes=peak_bytes,
        critical_path_ops=sc["crit"],
        atomic_ops=sc["atomics"],
        work_bounds=bounds,
        offline_prep_ops=offline_prep_ops,
        assumptions=assump,
    )


def analyze_lowered_cost(km: KernelModule) -> SymbolicCostReport:
    """Extract lowered-IR cost metrics (`CostLayer.LOWERED_IR`) directly from `KernelModule`."""
    counts = {
        "fp_add_sub": 0, "fp_mul": 0, "fp_div": 0, "fp_special": 0,
        "gmem_reads": 0, "gmem_writes": 0, "cta_barriers": 0,
        "warp_shuffles": 0, "atomics": 0, "smem_bytes": int(km.launch.dynamic_smem_bytes),
    }

    def _walk_e(e: Any) -> None:
        if isinstance(e, KLoadGmem):
            counts["gmem_reads"] += 1
        elif isinstance(e, KFma):
            counts["fp_mul"] += 1
            counts["fp_add_sub"] += 1
            _walk_e(e.a); _walk_e(e.b); _walk_e(e.c)
        elif isinstance(e, KBinOp):
            if e.op in ("+", "-"):
                counts["fp_add_sub"] += 1
            elif e.op == "*":
                counts["fp_mul"] += 1
            elif e.op == "/":
                counts["fp_div"] += 1
            _walk_e(e.lhs); _walk_e(e.rhs)
        elif isinstance(e, KUnOp):
            if e.op in ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh"):
                counts["fp_special"] += 1
            _walk_e(e.arg)

    def _walk_s(stmts: Sequence[Any]) -> None:
        for st in stmts:
            if isinstance(st, KStoreGmem):
                counts["gmem_writes"] += 1
                if st.is_atomic:
                    counts["atomics"] += 1
                _walk_e(st.val)
            elif isinstance(st, (KVecLoadPack, KAsyncCopyG2S)):
                counts["gmem_reads"] += 1
            elif isinstance(st, KCtaBarrier):
                counts["cta_barriers"] += 1
            elif isinstance(st, (KWarpReduce, KBlockReduce)):
                counts["warp_shuffles"] += 1
            elif isinstance(st, KTcMmaGrid):
                counts["fp_mul"] += 16 * 8 * 16
                counts["fp_add_sub"] += 16 * 8 * 16
            elif isinstance(st, KLoop):
                _walk_s(st.body)
            elif isinstance(st, KIf):
                _walk_s(st.then_body)
                _walk_s(st.else_body)
            else:
                val = getattr(st, "val", None) or getattr(st, "init", None) or getattr(st, "rhs", None)
                if val is not None:
                    _walk_e(val)

    _walk_s(km.body)
    return SymbolicCostReport(
        program_name=km.name,
        layer=CostLayer.LOWERED_IR,
        fp_add_sub=SymCost.const(counts["fp_add_sub"]),
        fp_mul=SymCost.const(counts["fp_mul"]),
        fp_div=SymCost.const(counts["fp_div"]),
        fp_special=SymCost.const(counts["fp_special"]),
        gmem_reads=SymCost.const(counts["gmem_reads"]),
        gmem_writes=SymCost.const(counts["gmem_writes"]),
        peak_live_bytes=SymCost.const(counts["smem_bytes"]),
        cta_barriers=SymCost.const(counts["cta_barriers"]),
        warp_shuffles=SymCost.const(counts["warp_shuffles"]),
        atomic_ops=SymCost.const(counts["atomics"]),
    )


@dataclass(frozen=True)
class CostComparison:
    ref_total_ops: str
    cand_total_ops: str
    cand_strictly_cheaper_symbolically: bool
    cand_le_symbolically: bool
    concrete_ref_ops: Optional[float] = None
    concrete_cand_ops: Optional[float] = None
    concrete_speedup_ratio: Optional[float] = None


def compare_costs(
    ref_cost: SymbolicCostReport,
    cand_cost: SymbolicCostReport,
    dims: Optional[Mapping[str, Union[int, float]]] = None,
) -> CostComparison:
    r_tot = ref_cost.total_arith_ops
    c_tot = cand_cost.total_arith_ops
    c_ref = float(r_tot.eval(dims)) if dims is not None else None
    c_cnd = float(c_tot.eval(dims)) if dims is not None else None
    ratio = (c_ref / c_cnd) if (c_ref is not None and c_cnd is not None and c_cnd > 0) else None
    return CostComparison(
        ref_total_ops=r_tot.format(),
        cand_total_ops=c_tot.format(),
        cand_strictly_cheaper_symbolically=c_tot.dominates_lt(r_tot),
        cand_le_symbolically=c_tot.dominates_le(r_tot),
        concrete_ref_ops=c_ref,
        concrete_cand_ops=c_cnd,
        concrete_speedup_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# 3. Joint Lean-4-Checked Equivalence + Strict Cost Reduction Certificate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CostReductionCertResult:
    ok: bool
    equiv_result: eq.EquivalenceResult
    cost_comparison: CostComparison
    axioms: List[str] = field(default_factory=list)
    error: str = ""
    lean_source: str = ""


def certify_cost_reduction_lean(
    reference: eq.ProgramInput,
    candidate: eq.ProgramInput,
    arithmetic_model: Union[eq.ArithmeticModel, str] = eq.ArithmeticModel.REAL_ALGEBRAIC,
    assumptions: Optional[eq.EquivalenceAssumptions] = None,
    *,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: int = 90,
) -> CostReductionCertResult:
    """Jointly certify in Lean 4 (`Bean.Verified.CostAlgebra.validateEquivCostReduction_sound`)
    that `candidate` is mathematically equivalent to `reference` AND executes strictly fewer
    symbolic operations than `reference` for ALL positive dimensions (`∀ v, env v ≥ 1`)!"""
    eq_res = eq.prove_equivalence(
        reference, candidate, arithmetic_model, assumptions, lean_dir=lean_dir, timeout_s=timeout_s
    )
    ref_norm = eq._normalize_input(reference)
    cand_norm = eq._normalize_input(candidate)
    ref_cost = analyze_program_cost(ref_norm.typed)
    cand_cost = analyze_program_cost(cand_norm.typed)
    cmp = compare_costs(ref_cost, cand_cost)

    if not eq_res.ok or eq_res.certificate is None:
        return CostReductionCertResult(
            ok=False,
            equiv_result=eq_res,
            cost_comparison=cmp,
            error=f"Programs were not proven equivalent: {eq_res.error}",
        )
    if eq_res.certificate.program_domain != "ml":
        return CostReductionCertResult(
            ok=False,
            equiv_result=eq_res,
            cost_comparison=cmp,
            error="Joint Lean cost-reduction certificate currently supports ML programs",
        )

    cert = eq_res.certificate
    hops = cert.proof_witness["hops"]
    mids = cert.proof_witness["mid_lean_srcs"]
    chain_lean = eq._build_chain_lean(hops, mids)
    thm = "bean_equiv_cost_reduction_sound"
    lean_src = "\n".join([
        "import Bean.Verified.CostAlgebra",
        "set_option maxRecDepth 4096",
        "open Bean.Verified",
        "open Bean.Verified.EquivCert",
        "open Bean.Verified.CostAlgebra",
        "",
        f"def costRefSrc : SrcMLProg := {ref_norm.lean_src}",
        f"def costCandSrc : SrcMLProg := {cand_norm.lean_src}",
        "def costEquivCert : MLEquivCertificate := {",
        f"  model := {cert.arithmetic_model.to_lean()},",
        f"  relation := {cert.relation_kind.to_lean()},",
        f"  assumptions := {cert.assumptions.to_lean()},",
        "  refSrc := costRefSrc,",
        "  candSrc := costCandSrc,",
        f"  chain := {chain_lean}",
        "}",
        "",
        "theorem costReduction_valid : validateEquivCostReduction costEquivCert = true := by decide",
        "",
        f"def {thm} := validateEquivCostReduction_sound costEquivCert costReduction_valid",
        "",
        f"#print axioms {thm}",
        "",
    ])
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return CostReductionCertResult(
        ok=ok,
        equiv_result=eq_res,
        cost_comparison=cmp,
        axioms=axioms,
        error=err,
        lean_source=lean_src,
    )


__all__ = [
    "CostLayer",
    "SymCost",
    "ZERO_COST",
    "ONE_COST",
    "DataDependentCostBounds",
    "SymbolicCostReport",
    "analyze_program_cost",
    "analyze_lowered_cost",
    "CostComparison",
    "compare_costs",
    "CostReductionCertResult",
    "certify_cost_reduction_lean",
]
