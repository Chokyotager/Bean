"""Node-addressed ScheduleSchema with automatic inactive-knob elimination & canonicalization.

Key properties:
  1. Zero operator-name checks: candidate knobs are derived purely from TypedProgram AST nodes.
  2. Automatic dead-knob elimination: every candidate knob is tested by lowering to executable
     KernelIR; any coordinate that has zero effect on the lowered KernelIR is automatically pruned!
  3. Genome canonicalization (`canonicalize(q)`): collapses equivalent schedules (e.g. clamped
     swz_B > log2(tile_k), snake order when vpl == 1) to a unique canonical `q` vector.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
from bean_ast import (
    BeanCompileError, ContractExpr, LetStmt, ParStmt, Stmt, StoreStmt,
    TileFoldExpr,
)
from bean_typecheck import TypedProgram
from bean_lower import find_contracts_in_expr, find_contracts_in_stmt, lower_typed_program
from bean_analyze import kernel_ir_fingerprint


@dataclass
class KnobSpec:
    node_id: str
    field: str
    values: List[Any]
    default_idx: int = 0
    scope: str = "shared"

    @property
    def key(self) -> str:
        return f"{self.node_id}.{self.field}"

    @property
    def limit(self) -> int:
        return len(self.values)


@dataclass
class ScheduleSchema:
    program_name: str
    target: str
    knobs: List[KnobSpec]
    pruned_knobs: List[str] = field(default_factory=list)

    @property
    def dim(self) -> int:
        return len(self.knobs)

    def default_vector(self) -> List[int]:
        return [k.default_idx for k in self.knobs]

    def unpack(self, q: List[int]) -> Dict[str, Any]:
        if len(q) != len(self.knobs):
            raise ValueError(f"Schedule vector length {len(q)} != schema dim {len(self.knobs)}")
        return {k.key: k.values[idx % k.limit] for idx, k in zip(q, self.knobs)}

    def pack(self, sched: Dict[str, Any]) -> List[int]:
        q: List[int] = []
        for k in self.knobs:
            if k.key in sched:
                val = sched[k.key]
                if val not in k.values:
                    raise ValueError(f"Value {val!r} not in domain {k.values} for {k.key}")
                q.append(k.values.index(val))
            else:
                q.append(k.default_idx)
        return q

    def canonicalize(self, q: List[int]) -> List[int]:
        """Map any schedule vector `q` to a unique canonical representative of its equivalence class."""
        s = self.unpack(q)
        key_idx = {k.key: i for i, k in enumerate(self.knobs)}
        out = list(q)

        # Rule 1: If `c*.swz_B` exceeds log2(`c*.tile_k`), clamp to effective max bit width
        for k in self.knobs:
            if k.field == "swz_B":
                tk_key = f"{k.node_id}.tile_k"
                if tk_key in s:
                    log2_bk = int(s[tk_key]).bit_length() - 1
                    eff_b = min(int(s[k.key]), log2_bk)
                    # Snap to largest value <= eff_b in domain
                    valid = [v for v in k.values if v <= eff_b]
                    if valid:
                        out[key_idx[k.key]] = k.values.index(max(valid))

        # Rule 2: If `c*.mma_order` only takes effect when `vpl = ceil(tile_chunk / 32) > 1`,
        # canonicalize to 'row' (idx 0) whenever `tile_chunk <= 32`!
        chunk_vals = [int(v) for k_name, v in s.items() if k_name.endswith(".tile_chunk")]
        max_chunk = max(chunk_vals) if chunk_vals else 32
        if max_chunk <= 32:
            for k in self.knobs:
                if k.field == "mma_order":
                    out[key_idx[k.key]] = 0

        return out

    def summary(self, q: List[int]) -> str:
        s = self.unpack(q)
        return " ".join(f"{k}={v}" for k, v in s.items())


def _candidate_knobs(tp: TypedProgram, target: str) -> List[KnobSpec]:
    """Generate candidate per-node knobs strictly from TypedProgram AST structure."""
    prog = tp.program
    if len(prog.body) != 1 or not isinstance(prog.body[0], ParStmt):
        raise BeanCompileError("Top-level Bean body must be a single `par` region")

    p0 = prog.body[0]
    knobs: List[KnobSpec] = []

    # Pattern 3: 2D nested par m { par n { ... } }
    if len(p0.body) == 1 and isinstance(p0.body[0], ParStmt):
        p1 = p0.body[0]
        contracts = find_contracts_in_stmt(p1)
        if target == "cuda":
            knobs.append(KnobSpec(p0.node_id, "tile_m", [8, 16, 32], default_idx=1, scope="cuda"))
            knobs.append(KnobSpec(p1.node_id, "tile_n", [8, 16, 32], default_idx=1, scope="cuda"))
            knobs.append(KnobSpec(p1.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cuda"))
            for c in contracts:
                knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64], default_idx=1, scope="cuda"))
                knobs.append(KnobSpec(c.node_id, "swz_B", [0, 2, 3, 4, 5], default_idx=4, scope="cuda"))
                knobs.append(KnobSpec(c.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cuda"))
        else:
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            knobs.append(KnobSpec(p0.node_id, "tile_m", [8, 16, 32], default_idx=1, scope="cpu"))
            knobs.append(KnobSpec(p1.node_id, "tile_n", [8, 16, 32], default_idx=1, scope="cpu"))
            knobs.append(KnobSpec(p1.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
            for c in contracts:
                knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64, 128], default_idx=2, scope="cpu"))
                knobs.append(KnobSpec(c.node_id, "simd_width", [1, 8], default_idx=1, scope="cpu"))
        return knobs

    # Pattern 2: 1D par with a contracting tile_fold
    all_contracts = find_contracts_in_stmt(p0)
    if all_contracts:
        contract_folds = [
            st.rhs for st in p0.body
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and find_contracts_in_expr(st.rhs)
        ]
        if target == "cuda":
            knobs.append(KnobSpec(p0.node_id, "warps", [2, 4, 8], default_idx=1, scope="cuda"))
            knobs.append(KnobSpec(p0.node_id, "tile_m", [16, 32, 64], default_idx=1, scope="cuda"))
            for f in contract_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64], default_idx=1, scope="cuda"))
                knobs.append(KnobSpec(f.node_id, "pipe_stages", [1, 2], default_idx=1, scope="cuda"))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cuda"))
            for c in all_contracts:
                knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64], default_idx=1, scope="cuda"))
                knobs.append(KnobSpec(c.node_id, "swz_B", [0, 2, 3, 4, 5], default_idx=4, scope="cuda"))
                knobs.append(KnobSpec(c.node_id, "mma_order", ["row", "snake"], default_idx=0, scope="cuda"))
                knobs.append(KnobSpec(c.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cuda"))
        else:
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            knobs.append(KnobSpec(p0.node_id, "tile_m", [4, 8, 16, 32], default_idx=2, scope="cpu"))
            for f in contract_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64, 128], default_idx=2, scope="cpu"))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
            for c in all_contracts:
                knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64, 128], default_idx=2, scope="cpu"))
                knobs.append(KnobSpec(c.node_id, "simd_width", [1, 8], default_idx=1, scope="cpu"))
                knobs.append(KnobSpec(c.node_id, "prefetch", [0, 1], default_idx=1, scope="cpu"))
        return knobs

    # Pattern 1: 1D Row-Block (0+ non-contract tile_folds + 0+ inner par loops)
    if target == "cuda":
        knobs.append(KnobSpec(p0.node_id, "block_size", [64, 128, 256, 512], default_idx=2, scope="cuda"))
        knobs.append(KnobSpec(p0.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cuda"))
        for st in p0.body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                knobs.append(KnobSpec(f.node_id, "reduce_mode", ["warp_shfl", "smem_tree"], default_idx=0, scope="cuda"))
                knobs.append(KnobSpec(f.node_id, "vec_width", [1, 2, 4], default_idx=2, scope="cuda"))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cuda"))
                knobs.append(KnobSpec(f.node_id, "unroll", [1, 2, 4], default_idx=1, scope="cuda"))
            elif isinstance(st, ParStmt):
                knobs.append(KnobSpec(st.node_id, "vec_width", [1, 2, 4], default_idx=2, scope="cuda"))
                knobs.append(KnobSpec(st.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cuda"))
                knobs.append(KnobSpec(st.node_id, "unroll", [1, 2, 4], default_idx=1, scope="cuda"))
    else:
        knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
        for st in p0.body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                knobs.append(KnobSpec(f.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cpu"))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
            elif isinstance(st, ParStmt):
                knobs.append(KnobSpec(st.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cpu"))
    return knobs


def derive_schedule_schema(tp: TypedProgram, target: str = "cuda", prune_inactive: bool = True) -> ScheduleSchema:
    """Derive a per-node ScheduleSchema and automatically eliminate inactive coordinates!"""
    raw_knobs = _candidate_knobs(tp, target)
    if not prune_inactive:
        return ScheduleSchema(tp.program.name, target, raw_knobs)

    # Probe every knob across its domain against lowered executable KernelIR!
    # Also test at a non-default probe point (e.g. max values) so conditionally active knobs
    # (like `mma_order` when `tile_chunk == 64`) are retained while genuinely dead knobs are pruned!
    base_default = {k.key: k.values[k.default_idx] for k in raw_knobs}
    base_max = {k.key: k.values[-1] for k in raw_knobs}

    active: List[KnobSpec] = []
    pruned: List[str] = []

    for k in raw_knobs:
        if k.limit <= 1:
            pruned.append(k.key)
            continue
        is_active = False
        for base in (base_default, base_max):
            fps = set()
            for v in k.values:
                s = dict(base)
                s[k.key] = v
                km = lower_typed_program(tp, target, s, [0] * len(raw_knobs))
                fps.add(kernel_ir_fingerprint(km))
            if len(fps) > 1:
                is_active = True
                break
        if is_active:
            active.append(k)
        else:
            pruned.append(k.key)

    return ScheduleSchema(tp.program.name, target, active, pruned_knobs=pruned)
