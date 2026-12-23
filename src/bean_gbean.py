"""100% Total Evolvable `.gbean` Byte-Genome Machine + Lossless `.bean` Formatter.

Every finite byte sequence `genes: List[int]` (including empty `[]`, truncated, mutated,
or completely random bytes in `0..255`) paired with a tensor signature deterministically
decodes to a well-typed, shape-checked, terminating `BeanProgram` that passes
`typecheck_program()`, lowers to executable `KernelIR`, and compiles cleanly to
Lean 4 (0 sorry), CUDA (NVRTC), and CPU (g++).

File format (`.gbean`):
    sig name(In0:f32[R,D], ...) -> (Out0:f32[R,D], ...)
    gene b0 b1 b2 ...
    @cuda q0 q1 ...   // optional schedule bytes (modulo-wrapped to active schema)
    @cpu  q0 q1 ...   // optional schedule bytes (modulo-wrapped to active schema)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from bean_ast import (
    AbsentExpr, AssumeClause, BeanCompileError, BeanProgram, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr,
    ContractExpr, ContractSp24Expr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    OracleDecl, OuterExpr, Param, ParStmt, PermuteExpr, PopOpExpr, RandExpr, SafeIdxExpr,
    ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef, WhileTileStmt,
    parse_assume_clauses_source, parse_bean_source,
)

# Curated numeric constant pool for total byte decoding (index 0 is always 0.0!)
CONST_POOL: List[float] = [
    0.0, 1.0, -1.0, 0.5, 2.0, 0.79788456, 0.044715, 1e-5,
]

LEGAL_MONOIDS: List[Tuple[str, int, int]] = [
    ("Sum", 1, 1),
    ("Max", 1, 1),
    ("OnlineLSE", 2, 1),
    ("Product(OnlineLSE, Sum)", 3, 2),
]

NUM_SSA_OPS = 16


from bean_gbean_v2 import (
    CANONICAL_V2_BANKS, DEFAULT_V2_F_CONSTS, DEFAULT_V2_I_CONSTS, DictMutationConfig,
    ISADictEntry, ISADictionary, UNIVERSAL_ISA_V2, V14_WIDE_V2_BANKS, V2_WORD_BYTES,
    count_neutral_v2_words, decode_gbean_v2, encode_bean_to_gbean_v2, mutate_v2_genome,
)


@dataclass
class GBeanFile:
    name: str
    inputs: List[Param]
    outputs: List[Param]
    genes: List[int]
    schedules: Dict[str, List[int]] = field(default_factory=dict)
    states: List[Param] = field(default_factory=list)
    oracles: List[OracleDecl] = field(default_factory=list)
    version: int = 1
    isa_dict: Optional[ISADictionary] = None
    const_pool: Optional[List[float]] = None
    int_const_pool: Optional[List[int]] = None
    reg_banks: Optional[Tuple[int, int, int]] = None
    assumptions: Tuple[AssumeClause, ...] = ()

    @property
    def program(self) -> BeanProgram:
        if self.version == 2:
            return decode_gbean_v2(
                self.name, self.inputs, self.outputs, self.genes,
                isa_dict=self.isa_dict,
                const_pool=self.const_pool,
                int_const_pool=self.int_const_pool,
                states=self.states, oracles=self.oracles,
                reg_banks=self.reg_banks,
                assumptions=self.assumptions,
            )
        prog = decode_total_genome(
            self.name, self.inputs, self.outputs, self.genes,
            states=self.states, oracles=self.oracles,
        )
        if self.assumptions:
            prog.assumptions = list(self.assumptions)
        return prog

    @classmethod
    def from_program_v2(
        cls,
        prog: BeanProgram,
        *,
        schedules: Optional[Dict[str, List[int]]] = None,
        use_full_dict: bool = False,
        reg_banks: Optional[Tuple[int, int, int]] = None,
    ) -> GBeanFile:
        enc = encode_bean_to_gbean_v2(
            prog, schedules=schedules, use_full_dict=use_full_dict, reg_banks=reg_banks
        )
        return cls(
            name=prog.name,
            inputs=list(prog.inputs),
            outputs=list(prog.outputs),
            genes=list(enc["genes"]),
            schedules=dict(enc["schedules"]),
            states=list(prog.states),
            oracles=list(prog.oracles),
            version=2,
            isa_dict=enc["isa_dict"],
            const_pool=list(enc["const_pool"]),
            int_const_pool=list(enc["int_const_pool"]),
            reg_banks=enc.get("reg_banks"),
            assumptions=tuple(prog.assumptions),
        )

    def optimize(self, config: Optional[object] = None):
        """Return an `OptimizedGBean` (DCE, constant folding, unreachable branch elim, canonicalisation)
        while preserving `self.genes` and `self.schedules` bit-for-bit."""
        from bean_opt import OptConfig, optimize_gbean
        cfg = config if isinstance(config, OptConfig) else None
        return optimize_gbean(self, config=cfg)

    def canonical_hash(self, config: Optional[object] = None) -> str:
        """Semantic canonical hash of the decoded program without mutating this genome."""
        return self.optimize(config=config).canonical_hash


# ============================================================================
# Total Typed Byte-Genome Decoder (Literally ANY Byte Sequence Compiles!)
# ============================================================================

class _ByteReader:
    def __init__(self, data: List[int]):
        self.data = [int(b) & 0xFF for b in data]
        self.pos = 0

    def next_byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0


FLOAT_DTYPES = ("f32", "f16", "bf16")


def _find_contract_pairs(
    inputs: List[Param], row_dim: str, col_dim: str
) -> List[Tuple[str, str, str]]:
    """Find all legal (lhs_tensor, rhs_tensor, k_dim) pairs where lhs:[row_dim, K], rhs:[col_dim, K]."""
    pairs: List[Tuple[str, str, str]] = []
    for a in inputs:
        if len(a.shape) == 2 and a.dtype in FLOAT_DTYPES and a.shape[0] == row_dim:
            k_dim = a.shape[1]
            for b in inputs:
                if len(b.shape) == 2 and b.dtype == a.dtype and b.shape[0] == col_dim and b.shape[1] == k_dim:
                    if (a.name, b.name, k_dim) not in pairs:
                        pairs.append((a.name, b.name, k_dim))
    return pairs


def _find_contract_fold_candidates(
    inputs: List[Param], row_dim: str
) -> List[Tuple[str, List[Tuple[str, str, str]]]]:
    """Find candidate fold dims `V` that support >= 1 legal contraction with `row_dim`."""
    by_v: Dict[str, List[Tuple[str, str, str]]] = {}
    for a in inputs:
        if len(a.shape) == 2 and a.dtype in FLOAT_DTYPES and a.shape[0] == row_dim:
            k_dim = a.shape[1]
            for b in inputs:
                if len(b.shape) == 2 and b.dtype == a.dtype and b.shape[1] == k_dim and b.name != a.name:
                    v_dim = b.shape[0]
                    by_v.setdefault(v_dim, [])
                    if (a.name, b.name, k_dim) not in by_v[v_dim]:
                        by_v[v_dim].append((a.name, b.name, k_dim))
    return list(by_v.items())


def _seed_pools(
    inputs: List[Param],
    dims: List[str],
    active_vars: Dict[str, str],  # var_name -> dim_symbol
    extra_f32: List[Expr],
) -> Tuple[List[Expr], List[Expr]]:
    """Build deterministic initial (f32_regs, i32_regs) pools strictly well-typed for active_vars."""
    f32_regs: List[Expr] = [NumLit(c) for c in CONST_POOL]
    i32_regs: List[Expr] = []

    # Active loop vars
    for vname in active_vars:
        i32_regs.append(VarRef(vname))

    # Scalar inputs & dim casts
    for p in inputs:
        if not p.shape:
            if p.dtype in FLOAT_DTYPES:
                f32_regs.append(VarRef(p.name))
            else:
                i32_regs.append(VarRef(p.name))
    for d in dims:
        f32_regs.append(UnaryOp("f32", VarRef(d)))

    # Indexed tensor inputs matching currently active loop variables (1D..4D + static dims)
    dim_to_vars: Dict[str, List[str]] = {}
    for vname, dsym in active_vars.items():
        dim_to_vars.setdefault(dsym, []).append(vname)

    for p in inputs:
        if not p.shape:
            continue
        if len(p.shape) == 1 and p.shape[0] in dim_to_vars:
            for vn in dim_to_vars[p.shape[0]]:
                ex = IndexExpr(p.name, [VarRef(vn)])
                (f32_regs if p.dtype in FLOAT_DTYPES else i32_regs).append(ex)
        elif len(p.shape) == 2 and p.shape[0] in dim_to_vars and p.shape[1] in dim_to_vars:
            for v0 in dim_to_vars[p.shape[0]]:
                for v1 in dim_to_vars[p.shape[1]]:
                    ex = IndexExpr(p.name, [VarRef(v0), VarRef(v1)])
                    (f32_regs if p.dtype in FLOAT_DTYPES else i32_regs).append(ex)
        elif len(p.shape) >= 3:
            # Build axis choices (loop vars for symbolic dims, 0..k-1 for small static dims)
            axis_opts: List[List[Expr]] = []
            ok_nd = True
            for dsym in p.shape:
                if dsym.isdigit():
                    axis_opts.append([NumLit(float(k)) for k in range(min(int(dsym), 4))])
                elif dsym in dim_to_vars:
                    axis_opts.append([VarRef(dim_to_vars[dsym][0])])
                else:
                    ok_nd = False
                    break
            if ok_nd:
                combos: List[List[Expr]] = [[]]
                for opts in axis_opts:
                    combos = [c + [o] for c in combos for o in opts]
                for idxs in combos:
                    ex = IndexExpr(p.name, list(idxs))
                    (f32_regs if p.dtype in FLOAT_DTYPES else i32_regs).append(ex)

    f32_regs.extend(extra_f32)
    if not i32_regs:
        i32_regs.append(NumLit(0.0))
    return f32_regs, i32_regs


def _decode_ssa_block(
    rd: _ByteReader,
    prefix: str,
    max_ops: int,
    f32_regs: List[Expr],
    i32_regs: List[Expr],
    contract_specs: List[Tuple[str, str, str]],
    row_var: Optional[str],
    col_var: Optional[str],
    c_counter: List[int],
) -> Tuple[List[Stmt], List[Expr]]:
    """Decode `n_ops = b % (max_ops + 1)` total SSA instructions (4 bytes each)."""
    n_ops = rd.next_byte() % (max_ops + 1)
    stmts: List[Stmt] = []
    regs = list(f32_regs)

    for i in range(n_ops):
        op_b = rd.next_byte() % NUM_SSA_OPS
        a_b = rd.next_byte()
        b_b = rd.next_byte()
        c_b = rd.next_byte()

        n_f = len(regs)
        n_i = len(i32_regs)
        f1 = regs[a_b % n_f]
        f2 = regs[b_b % n_f]
        f3 = regs[c_b % n_f]

        if op_b == 0:
            rhs: Expr = BinOp("+", f1, f2)
        elif op_b == 1:
            rhs = BinOp("-", f1, f2)
        elif op_b == 2:
            rhs = BinOp("*", f1, f2)
        elif op_b == 3:
            rhs = BinOp("/", f1, f2)
        elif op_b == 4:
            rhs = UnaryOp("-", f1)
        elif op_b == 5:
            rhs = UnaryOp("exp", f1)
        elif op_b == 6:
            rhs = UnaryOp("log", f1)
        elif op_b == 7:
            rhs = UnaryOp("sqrt", f1)
        elif op_b == 8:
            rhs = UnaryOp("rsqrt", f1)
        elif op_b == 9:
            rhs = UnaryOp("tanh", f1)
        elif op_b == 10:
            rhs = UnaryOp("abs", f1)
        elif op_b == 11:
            rhs = BinOp("max", f1, f2)
        elif op_b == 12:
            rhs = BinOp("min", f1, f2)
        elif op_b == 13:
            i1 = i32_regs[a_b % n_i]
            i2 = i32_regs[b_b % n_i]
            rhs = MaskExpr(BinOp("==", i1, i2), f3, NumLit(0.0))
        elif op_b == 14 and contract_specs and row_var is not None and col_var is not None:
            lhs_t, rhs_t, _ = contract_specs[a_b % len(contract_specs)]
            cid = f"c{c_counter[0]}"
            c_counter[0] += 1
            rhs = ContractExpr(
                cid,
                IndexExpr(lhs_t, [VarRef(row_var), None]),
                IndexExpr(rhs_t, [VarRef(col_var), None], transposed=True),
            )
        else:
            rhs = NumLit(CONST_POOL[a_b % len(CONST_POOL)])

        vname = f"{prefix}{i}"
        stmts.append(LetStmt([vname], rhs))
        regs.append(VarRef(vname))

    return stmts, regs


def _decode_algorithmic_genome(
    name: str,
    inputs: List[Param],
    outputs: List[Param],
    states: List[Param],
    oracles: List[OracleDecl],
    genes: List[int],
) -> BeanProgram:
    """100% compositional, structurally valid bytecode decoder (no predefined search strategies, no fixed length truncation)."""
    from bean_alg_isa import bytecode_to_bean_program
    return bytecode_to_bean_program(name, inputs, outputs, states, oracles, genes)


def decode_total_genome(
    name: str,
    inputs: List[Param],
    outputs: List[Param],
    genes: List[int],
    states: Optional[List[Param]] = None,
    oracles: Optional[List[OracleDecl]] = None,
) -> BeanProgram:
    """100% TOTAL decoder: ANY finite list of bytes -> valid, type-checked, compilable BeanProgram!"""
    if not outputs:
        raise BeanCompileError("Signature must declare at least one output tensor")
    if states or oracles:
        return _decode_algorithmic_genome(name, inputs, outputs, list(states or []), list(oracles or []), genes)

    dims: List[str] = []
    for p in inputs + outputs:
        for d in p.shape:
            if not d.isdigit() and d not in dims:
                dims.append(d)

    primary_out = max(outputs, key=lambda o: len(o.shape))
    out_rank = len(primary_out.shape)
    same_shape = all(o.shape == primary_out.shape for o in outputs)

    rd = _ByteReader(genes)
    c_counter = [0]
    f_counter = [0]
    s_counter = [0]

    def _emit_out_store(out_p: Param, reg_pool: List[Expr], dim_vars: Dict[str, str], all_par_dims: List[str]) -> List[Stmt]:
        """Emit dimension-safe StoreStmt(s) for any output (including mixed-shape scatter_add & static dims)."""
        axis_opts: List[List[Expr]] = []
        used_sym_dims: List[str] = []
        for dsym in out_p.shape:
            if dsym.isdigit():
                axis_opts.append([NumLit(float(k)) for k in range(int(dsym))])
            elif dsym in dim_vars:
                axis_opts.append([VarRef(dim_vars[dsym])])
                used_sym_dims.append(dsym)
            else:
                raise BeanCompileError(f"Output {out_p.name} dim {dsym!r} not covered by active par dims {list(dim_vars.keys())}")
        # If an output covers a strict subset of active parallel dims (e.g., dW[D] inside par r:R { par d:D }), use scatter_add!
        needs_atomic = any(d not in used_sym_dims for d in all_par_dims)
        combos: List[List[Expr]] = [[]]
        for opts in axis_opts:
            combos = [c + [o] for c in combos for o in opts]
        res_stmts: List[Stmt] = []
        for idxs in combos:
            sel = rd.next_byte() % len(reg_pool)
            sid = f"s{s_counter[0]}"; s_counter[0] += 1
            res_stmts.append(StoreStmt(sid, out_p.name, idxs, reg_pool[len(reg_pool) - 1 - sel], is_atomic=needs_atomic))
        return res_stmts

    # ------------------------------------------------------------------
    # Case A: 1D Outputs `[R]` (e.g. FLCE Forward, row reductions)
    # ------------------------------------------------------------------
    if out_rank == 1:
        r_dim = outputs[0].shape[0]
        r_var = "t"
        cf_cands = _find_contract_fold_candidates(inputs, r_dim)
        # Also find any non-contracting 2D input `[R, D]` for row-reduce fallback
        red_dims = [p.shape[1] for p in inputs if len(p.shape) == 2 and p.shape[0] == r_dim]

        skels: List[str] = []
        if cf_cands:
            skels.append("contract_fold")
        if red_dims:
            skels.append("row_reduce")
        if not skels:
            skels.append("pointwise_1d")

        skel = skels[rd.next_byte() % len(skels)]
        p0_body: List[Stmt] = []
        outer_f32: List[Expr] = []

        if skel == "contract_fold":
            v_dim, c_pairs = cf_cands[rd.next_byte() % len(cf_cands)]
            v_var = "v"
            mon_name, st_arity, in_arity = LEGAL_MONOIDS[rd.next_byte() % len(LEGAL_MONOIDS)]
            f32_f, i32_f = _seed_pools(inputs, dims, {r_var: r_dim, v_var: v_dim}, [])
            f_stmts, f_regs = _decode_ssa_block(rd, "fv", 8, f32_f, i32_f, c_pairs, r_var, v_var, c_counter)
            # Guarantee at least 1 contract node inside a contract_fold skeleton!
            has_c = any(isinstance(st, LetStmt) and isinstance(st.rhs, ContractExpr) for st in f_stmts)
            if not has_c:
                lhs_t, rhs_t, _ = c_pairs[0]
                cid = f"c{c_counter[0]}"; c_counter[0] += 1
                f_stmts.insert(0, LetStmt(["fc0"], ContractExpr(
                    cid, IndexExpr(lhs_t, [VarRef(r_var), None]), IndexExpr(rhs_t, [VarRef(v_var), None], transposed=True)
                )))
                f_regs.append(VarRef("fc0"))
            # Result selectors (reverse-indexed so 0 = last SSA value!)
            if mon_name == "OnlineLSE":
                sel = rd.next_byte() % len(f_regs)
                f_res: Expr = UnaryOp("lift_lse", f_regs[len(f_regs) - 1 - sel])
            elif mon_name == "Product(OnlineLSE, Sum)":
                s0 = rd.next_byte() % len(f_regs)
                s1 = rd.next_byte() % len(f_regs)
                f_res = TupleExpr([
                    UnaryOp("lift_lse", f_regs[len(f_regs) - 1 - s0]),
                    f_regs[len(f_regs) - 1 - s1],
                ])
            else:
                sel = rd.next_byte() % len(f_regs)
                f_res = f_regs[len(f_regs) - 1 - sel]
            fid = f"f{f_counter[0]}"; f_counter[0] += 1
            tgts = ["m", "l", "z_tgt"][:st_arity] if st_arity > 1 else ["f_acc"]
            p0_body.append(LetStmt(tgts, TileFoldExpr(fid, v_var, v_dim, mon_name, f_stmts, f_res)))
            outer_f32.extend(VarRef(t) for t in tgts)

        elif skel == "row_reduce":
            d_dim = red_dims[rd.next_byte() % len(red_dims)]
            d_var = "d"
            mon_name, st_arity, _ = LEGAL_MONOIDS[rd.next_byte() % len(LEGAL_MONOIDS)]
            f32_f, i32_f = _seed_pools(inputs, dims, {r_var: r_dim, d_var: d_dim}, [])
            f_stmts, f_regs = _decode_ssa_block(rd, "fv", 6, f32_f, i32_f, [], None, None, c_counter)
            if mon_name == "OnlineLSE":
                f_res = UnaryOp("lift_lse", f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))])
            elif mon_name == "Product(OnlineLSE, Sum)":
                f_res = TupleExpr([
                    UnaryOp("lift_lse", f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))]),
                    f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))],
                ])
            else:
                f_res = f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))]
            fid = f"f{f_counter[0]}"; f_counter[0] += 1
            tgts = ["m", "l", "s_acc"][:st_arity] if st_arity > 1 else ["f_acc"]
            p0_body.append(LetStmt(tgts, TileFoldExpr(fid, d_var, d_dim, mon_name, f_stmts, f_res)))
            outer_f32.extend(VarRef(t) for t in tgts)

        f32_p, i32_p = _seed_pools(inputs, dims, {r_var: r_dim}, outer_f32)
        p_stmts, p_regs = _decode_ssa_block(rd, "sv", 8, f32_p, i32_p, [], None, None, c_counter)
        p0_body.extend(p_stmts)
        for out_p in outputs:
            sel = rd.next_byte() % len(p_regs)
            sid = f"s{s_counter[0]}"; s_counter[0] += 1
            p0_body.append(StoreStmt(sid, out_p.name, [VarRef(r_var)], p_regs[len(p_regs) - 1 - sel]))

        return BeanProgram(name=name, inputs=inputs, outputs=outputs, body=[ParStmt("p0", r_var, r_dim, p0_body)])

    # ------------------------------------------------------------------
    # Case B: 2D Primary Outputs `[R, D]` (supports mixed-shape secondary outputs like `dW: f32[D]`)
    # ------------------------------------------------------------------
    if out_rank == 2:
        r_dim, d_dim = primary_out.shape[0], primary_out.shape[1]
        r_var, d_var = "r", "d"
        c_pairs_2d = _find_contract_pairs(inputs, r_dim, d_dim)

        skels = ["row_block_1f", "row_block_2f"]
        if c_pairs_2d and same_shape:
            skels.append("par2d")
        skel = skels[rd.next_byte() % len(skels)]

        if skel == "par2d":
            f32_2, i32_2 = _seed_pools(inputs, dims, {r_var: r_dim, d_var: d_dim}, [])
            s2, r2 = _decode_ssa_block(rd, "v", 10, f32_2, i32_2, c_pairs_2d, r_var, d_var, c_counter)
            for out_p in outputs:
                s2.extend(_emit_out_store(out_p, r2, {r_dim: r_var, d_dim: d_var}, [r_dim, d_dim]))
            p1 = ParStmt("p1", d_var, d_dim, s2)
            return BeanProgram(name=name, inputs=inputs, outputs=outputs, body=[ParStmt("p0", r_var, r_dim, [p1])])

        # Row-block with 1 or 2 sequential tile_folds over `d_dim` + scalar mid SSA + inner `par d:D`
        n_folds = 1 if skel == "row_block_1f" else 2
        p0_body = []
        outer_f32 = []

        for fi in range(n_folds):
            mon_name, st_arity, _ = LEGAL_MONOIDS[rd.next_byte() % len(LEGAL_MONOIDS)]
            f32_f, i32_f = _seed_pools(inputs, dims, {r_var: r_dim, d_var: d_dim}, outer_f32)
            f_stmts, f_regs = _decode_ssa_block(rd, f"f{fi}_", 6, f32_f, i32_f, [], None, None, c_counter)
            if mon_name == "OnlineLSE":
                f_res = UnaryOp("lift_lse", f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))])
            elif mon_name == "Product(OnlineLSE, Sum)":
                f_res = TupleExpr([
                    UnaryOp("lift_lse", f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))]),
                    f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))],
                ])
            else:
                f_res = f_regs[len(f_regs) - 1 - (rd.next_byte() % len(f_regs))]
            fid = f"f{f_counter[0]}"; f_counter[0] += 1
            tgts = [f"m{fi}", f"l{fi}", f"s{fi}"][:st_arity] if st_arity > 1 else [f"red{fi}"]
            p0_body.append(LetStmt(tgts, TileFoldExpr(fid, d_var, d_dim, mon_name, f_stmts, f_res)))
            outer_f32.extend(VarRef(t) for t in tgts)

            # Scalar post-fold SSA (e.g., `mu = red0 / f32(D)` or `inv_rms = rsqrt(red0 / f32(D) + eps)`)
            f32_m, i32_m = _seed_pools(inputs, dims, {r_var: r_dim}, outer_f32)
            m_stmts, m_regs = _decode_ssa_block(rd, f"mid{fi}_", 6, f32_m, i32_m, [], None, None, c_counter)
            p0_body.extend(m_stmts)
            outer_f32.extend(VarRef(st.targets[0]) for st in m_stmts if isinstance(st, LetStmt))

        # Inner pointwise `par d in 0..D`
        f32_in, i32_in = _seed_pools(inputs, dims, {r_var: r_dim, d_var: d_dim}, outer_f32)
        in_stmts, in_regs = _decode_ssa_block(rd, "iv", 10, f32_in, i32_in, [], None, None, c_counter)
        for out_p in outputs:
            in_stmts.extend(_emit_out_store(out_p, in_regs, {r_dim: r_var, d_dim: d_var}, [r_dim, d_dim]))
        p0_body.append(ParStmt("p1", d_var, d_dim, in_stmts))
        return BeanProgram(name=name, inputs=inputs, outputs=outputs, body=[ParStmt("p0", r_var, r_dim, p0_body)])

    # ------------------------------------------------------------------
    # Case C: 3D/4D Outputs (e.g., GroupNorm `[N, G, M]`, RoPE `[BH, T, 2, Dh]`)
    # ------------------------------------------------------------------
    sym_dims = [d for d in primary_out.shape if not d.isdigit()]
    if len(sym_dims) >= 2:
        outer_dims = sym_dims[:-1]
        inner_dim = sym_dims[-1]
        var_names = [f"i{k}" for k in range(len(outer_dims))]
        in_var = f"i{len(outer_dims)}"
        active = {vn: d for vn, d in zip(var_names, outer_dims)}
        active[in_var] = inner_dim
        dim_vars = {d: vn for vn, d in active.items()}
        f32_nd, i32_nd = _seed_pools(inputs, dims, active, [])
        in_stmts, in_regs = _decode_ssa_block(rd, "nv", 10, f32_nd, i32_nd, [], None, None, c_counter)
        for out_p in outputs:
            in_stmts.extend(_emit_out_store(out_p, in_regs, dim_vars, sym_dims))
        cur_stmt: Stmt = ParStmt(f"p{len(outer_dims)}", in_var, inner_dim, in_stmts)
        for k in range(len(outer_dims) - 1, -1, -1):
            cur_stmt = ParStmt(f"p{k}", var_names[k], outer_dims[k], [cur_stmt])
        return BeanProgram(name=name, inputs=inputs, outputs=outputs, body=[cur_stmt])

    raise BeanCompileError(f"Unsupported output rank {out_rank} for total .gbean decoder")


# ============================================================================
# `.gbean` File Parser & Formatter
# ============================================================================

def _parse_sig_line(
    sig_line: str,
) -> Tuple[str, List[Param], List[Param], List[Param], List[OracleDecl], List[AssumeClause]]:
    # Reuse BeanParser by wrapping `sig ...` as a stub `bean ... { }`!
    stub = "bean " + sig_line[len("sig"):].strip() + " { }"
    p = parse_bean_source(stub)
    return p.name, p.inputs, p.outputs, p.states, p.oracles, p.assumptions


def _parse_banks_directive(rest: str) -> Tuple[int, int, int]:
    vals = {"f": CANONICAL_V2_BANKS[0], "b": CANONICAL_V2_BANKS[1], "opt": CANONICAL_V2_BANKS[2]}
    for tok in rest.split():
        if "=" not in tok:
            raise BeanCompileError(f"Invalid `banks` token {tok!r}: expected f=<N>, b=<N>, or opt=<N>")
        k, v = tok.split("=", 1)
        if k not in vals:
            raise BeanCompileError(f"Unknown `banks` field {k!r}: expected one of f, b, opt")
        iv = int(v)
        if not (1 <= iv <= 256):
            raise BeanCompileError(f"Invalid `banks` width {k}={iv}: must be in 1..256")
        vals[k] = iv
    return (vals["f"], vals["b"], vals["opt"])


def parse_gbean_source(
    src: str,
    *,
    default_v2_banks: Optional[Tuple[int, int, int]] = None,
) -> GBeanFile:
    version = 1
    sig_line = ""
    header_assumptions: List[AssumeClause] = []
    isa_dict_parts: List[str] = []
    const_pool: Optional[List[float]] = None
    int_const_pool: Optional[List[int]] = None
    reg_banks: Optional[Tuple[int, int, int]] = None
    genes: List[int] = []
    schedules: Dict[str, List[int]] = {}
    for raw in src.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("version "):
            version = int(line.split()[1])
            if version not in (1, 2):
                raise BeanCompileError(f"Unsupported .gbean version {version}")
        elif line.startswith("sig "):
            sig_line = line
        elif line == "assume" or line.startswith("assume "):
            rest = line[len("assume"):].strip()
            header_assumptions.extend(parse_assume_clauses_source(rest))
        elif line.startswith("isa_dict"):
            rest = line[len("isa_dict"):].strip()
            if rest:
                isa_dict_parts.append(rest)
        elif line.startswith("banks "):
            reg_banks = _parse_banks_directive(line[len("banks"):].strip())
        elif line.startswith("consts"):
            rest = line[len("consts"):].strip()
            if const_pool is None:
                const_pool = []
            if rest:
                const_pool.extend(float(x) for x in rest.split())
        elif line.startswith("iconsts"):
            rest = line[len("iconsts"):].strip()
            if int_const_pool is None:
                int_const_pool = []
            if rest:
                int_const_pool.extend(int(x) for x in rest.split())
        elif line.startswith("gene"):
            parts = line.split()[1:]
            genes.extend(int(x) & 0xFF for x in parts)
        elif line.startswith("@"):
            parts = line[1:].split()
            schedules[parts[0]] = [int(x) & 0xFF for x in parts[1:]]
        else:
            raise BeanCompileError(f"Invalid .gbean directive: {line!r}")
    if not sig_line:
        raise BeanCompileError("Missing `sig name(...) -> (...)` header in .gbean file")
    name, ins, outs, sts, ors, sig_assumptions = _parse_sig_line(sig_line)
    idict = ISADictionary.from_header_str(" ".join(isa_dict_parts)) if isa_dict_parts else None
    if version == 1 and (idict is not None or const_pool is not None or int_const_pool is not None or reg_banks is not None):
        raise BeanCompileError("v2 directives (`isa_dict`/`banks`/`consts`/`iconsts`) require `version 2` header")
    effective_banks = reg_banks if reg_banks is not None else (default_v2_banks if version == 2 else None)
    all_assumptions = tuple(sig_assumptions) + tuple(header_assumptions)
    return GBeanFile(
        name=name, inputs=ins, outputs=outs, genes=genes, schedules=schedules,
        states=sts, oracles=ors, version=version, isa_dict=idict,
        const_pool=const_pool, int_const_pool=int_const_pool, reg_banks=effective_banks,
        assumptions=all_assumptions,
    )


def parse_gbean_file(
    path: str,
    *,
    default_v2_banks: Optional[Tuple[int, int, int]] = None,
) -> GBeanFile:
    with open(path, "r", encoding="utf-8") as f:
        return parse_gbean_source(f.read(), default_v2_banks=default_v2_banks)


def parse_gbean_any(
    text: str,
    *,
    default_v2_banks: Optional[Tuple[int, int, int]] = None,
):
    """Unified parser for `.gbean` (v1/v2) leaf genomes and `.cbean` operator capsules."""
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line == "cbean 1" or line.startswith("cbean 1 "):
            from bean_cbean import parse_cbean_text
            return parse_cbean_text(text)
        break
    return parse_gbean_source(text, default_v2_banks=default_v2_banks)


def parse_gbean_any_file(
    path: str,
    *,
    default_v2_banks: Optional[Tuple[int, int, int]] = None,
):
    """Read and parse a `.gbean` (v1/v2) or `.cbean` file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return parse_gbean_any(f.read(), default_v2_banks=default_v2_banks)


def _fmt_oracle(o: OracleDecl) -> str:
    return f"{o.name}(x: {o.arg_dtype}[{o.arg_dim}]) -> {o.ret_dtype}"


def format_gbean_file(gf: GBeanFile) -> str:
    ins = ", ".join(_fmt_param(p, False) for p in gf.inputs)
    outs = ", ".join(_fmt_param(p, False) for p in gf.outputs)
    extra = ""
    if gf.states:
        extra += " state (" + ", ".join(_fmt_param(p, False) for p in gf.states) + ")"
    if gf.oracles:
        extra += " oracle (" + ", ".join(_fmt_oracle(o) for o in gf.oracles) + ")"
    lines: List[str] = []
    if gf.version == 2:
        lines.append("version 2")
    lines.append(f"sig {gf.name}({ins}){extra} -> ({outs})")
    if gf.assumptions:
        lines.append("assume " + ", ".join(c.format_clause() for c in gf.assumptions))
    if gf.version == 2:
        if gf.reg_banks is not None and tuple(gf.reg_banks) != CANONICAL_V2_BANKS:
            mf, mb, mo = gf.reg_banks
            lines.append(f"banks f={mf} b={mb} opt={mo}")
        if gf.isa_dict is not None:
            lines.append("isa_dict " + gf.isa_dict.to_header_str())
        if gf.const_pool is not None:
            lines.append("consts " + " ".join(repr(float(x)) for x in gf.const_pool))
        if gf.int_const_pool is not None:
            lines.append("iconsts " + " ".join(str(int(x)) for x in gf.int_const_pool))
    lines.append("gene " + " ".join(str(b & 0xFF) for b in gf.genes))
    for tgt, vec in gf.schedules.items():
        lines.append(f"@{tgt} " + " ".join(str(b & 0xFF) for b in vec))
    return "\n".join(lines) + "\n"


# ============================================================================
# Exact Precedence-Aware Lossless `.bean` Pretty-Printer
# ============================================================================

def _op_prec(op: str) -> int:
    if op == "||":
        return 0
    if op == "&&":
        return 1
    if op in ("==", "!=", "<", "<=", ">", ">="):
        return 2
    if op in ("+", "-"):
        return 3
    if op in ("*", "/"):
        return 4
    return 10


_FUNC_BINOPS = {
    "max", "min", "floordiv", "mod", "pow",
    "quant_i8", "quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1",
    "dequant", "dequant_mxfp4", "dequant_nvfp4",
    "pack_i4x2", "pack_f4e2m1x2",
    "straight_through",
    "bit_and", "bit_or", "bit_xor", "shl", "shr",
}


def _needs_parens_lhs(parent_op: str, child: Expr) -> bool:
    if isinstance(child, BinOp):
        if child.op in _FUNC_BINOPS:
            return False
        pp, cp = _op_prec(parent_op), _op_prec(child.op)
        return cp < pp or (pp == 1 and cp == 1)
    return False


def _needs_parens_rhs(parent_op: str, child: Expr) -> bool:
    if isinstance(child, BinOp):
        if child.op in _FUNC_BINOPS:
            return False
        return _op_prec(child.op) <= _op_prec(parent_op)
    return False


def _fmt_expr(e: Expr, ind: int = 0) -> str:
    if isinstance(e, AbsentExpr):
        return "absent"
    if isinstance(e, NumLit):
        return repr(e.value)
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, SliceRange):
        s_lo = _fmt_expr(e.start) if e.start is not None else "0"
        s_hi = _fmt_expr(e.stop) if e.stop is not None else ""
        if e.step is not None:
            return f"{s_lo}..{s_hi}:{_fmt_expr(e.step)}"
        return f"{s_lo}..{s_hi}"
    if isinstance(e, IndexExpr):
        idxs = ", ".join(":" if x is None else _fmt_expr(x) for x in e.indices)
        return f"{e.tensor}[{idxs}]" + ("^T" if e.transposed else "")
    if isinstance(e, UnaryOp):
        if e.op in ("-", "!"):
            inner = _fmt_expr(e.arg)
            if isinstance(e.arg, (BinOp, UnaryOp)) and not (
                isinstance(e.arg, BinOp) and e.arg.op in _FUNC_BINOPS
            ) and not (isinstance(e.arg, UnaryOp) and e.arg.op not in ("-", "!")):
                return f"{e.op}({inner})"
            return f"{e.op}{inner}"
        return f"{e.op}({_fmt_expr(e.arg)})"
    if isinstance(e, ClampExpr):
        return f"clamp({_fmt_expr(e.expr)}, {_fmt_expr(e.lo)}, {_fmt_expr(e.hi)})"
    if isinstance(e, OuterExpr):
        return f"outer({_fmt_expr(e.lhs)}, {_fmt_expr(e.rhs)})"
    if isinstance(e, PermuteExpr):
        axes = ", ".join(str(a) for a in e.perm)
        return f"permute({e.tensor}, {axes})"
    if isinstance(e, SortExpr):
        return f"{e.op}({_fmt_expr(e.expr)})"
    if isinstance(e, RandExpr):
        if e.bound_dim is not None:
            return f"{e.op}({_fmt_expr(e.seed)}, {_fmt_expr(e.stream)}, {_fmt_expr(e.step)}, {e.bound_dim})"
        return f"{e.op}({_fmt_expr(e.seed)}, {_fmt_expr(e.stream)}, {_fmt_expr(e.step)})"
    if isinstance(e, SafeIdxExpr):
        return f"{e.op}({_fmt_expr(e.expr)}, {e.bound_dim})"
    if isinstance(e, GatherExpr):
        idxs = ", ".join(_fmt_expr(x) for x in e.indices)
        return f"gather({e.tensor}, {idxs})"
    if isinstance(e, PopOpExpr):
        if e.arg is not None:
            return f"{e.op}({e.tensor}, {_fmt_expr(e.arg)})"
        return f"{e.op}({e.tensor})"
    if isinstance(e, OracleCallExpr):
        return f"{e.oracle}({_fmt_expr(e.arg)})"
    if isinstance(e, BitOpExpr):
        args_s = ", ".join(_fmt_expr(a, ind) for a in e.args)
        return f"{e.op}({args_s})"
    if isinstance(e, BinOp):
        if e.op in _FUNC_BINOPS:
            return f"{e.op}({_fmt_expr(e.lhs)}, {_fmt_expr(e.rhs)})"
        l = _fmt_expr(e.lhs)
        r = _fmt_expr(e.rhs)
        if _needs_parens_lhs(e.op, e.lhs):
            l = f"({l})"
        if _needs_parens_rhs(e.op, e.rhs):
            r = f"({r})"
        return f"{l} {e.op} {r}"
    if isinstance(e, MaskExpr):
        return f"mask({_fmt_expr(e.cond, ind)}, {_fmt_expr(e.true_val, ind)}, {_fmt_expr(e.false_val, ind)})"
    if isinstance(e, LetExpr):
        pad = " " * ind
        inner_pad = " " * (ind + 2)
        out = ["{"]
        for st in e.stmts:
            out.append(_fmt_stmt_bean(st, ind + 2))
        out.append(f"{inner_pad}{_fmt_expr(e.result, ind + 2)}")
        out.append(f"{pad}}}")
        return "\n".join(out)
    if isinstance(e, BlockScaleExpr):
        return f"block_scale({_fmt_expr(e.expr)}, {_fmt_expr(e.scale)}, {e.block_size})"
    if isinstance(e, ContractSp24Expr):
        return f"contract_sp24({_fmt_expr(e.a_nz)}, {_fmt_expr(e.a_meta)}, {_fmt_expr(e.b)})"
    if isinstance(e, ContractExpr):
        return f"contract({_fmt_expr(e.lhs)}, {_fmt_expr(e.rhs)})"
    if isinstance(e, TupleExpr):
        return "(" + ", ".join(_fmt_expr(x) for x in e.elems) + ")"
    if isinstance(e, TileFoldExpr):
        pad = " " * ind
        inner_pad = " " * (ind + 2)
        out = [f"tile_fold {e.var} in 0..{e.bound} using {e.monoid} {{"]
        for st in e.body_stmts:
            out.append(_fmt_stmt_bean(st, ind + 2))
        out.append(f"{inner_pad}{_fmt_expr(e.result, ind + 2)}")
        out.append(f"{pad}}}")
        return "\n".join(out)
    if isinstance(e, ScanFoldExpr):
        pad = " " * ind
        inner_pad = " " * (ind + 2)
        mods: List[str] = []
        if not e.inclusive:
            mods.append("exclusive")
        if e.reverse:
            mods.append("reverse")
        mod_str = (" " + " ".join(mods)) if mods else ""
        rst = f" reset {_fmt_expr(e.reset_cond)}" if e.reset_cond is not None else ""
        kw = "tile_scan" if (not e.inclusive or e.reverse) else "scan_fold"
        out = [f"{kw}{mod_str} {e.var} in 0..{e.bound}{rst} using {e.monoid} {{"]
        for st in e.body_stmts:
            out.append(_fmt_stmt_bean(st, ind + 2))
        out.append(f"{inner_pad}{_fmt_expr(e.result, ind + 2)}")
        out.append(f"{pad}}}")
        return "\n".join(out)
    raise TypeError(f"Unknown expr {type(e)}")


def _fmt_stmt_bean(st: Stmt, ind: int) -> str:
    pad = " " * ind
    if isinstance(st, ParStmt):
        lines = [f"{pad}par {st.var} in 0..{st.bound} {{"]
        for sub in st.body:
            lines.append(_fmt_stmt_bean(sub, ind + 2))
        lines.append(f"{pad}}}")
        return "\n".join(lines)
    if isinstance(st, ForStmt):
        lines = [f"{pad}for {st.var} in 0..{st.bound} {{"]
        for sub in st.body:
            lines.append(_fmt_stmt_bean(sub, ind + 2))
        lines.append(f"{pad}}}")
        return "\n".join(lines)
    if isinstance(st, IfStmt):
        lines = [f"{pad}if {_fmt_expr(st.cond, ind)} {{"]
        for sub in st.then_body:
            lines.append(_fmt_stmt_bean(sub, ind + 2))
        if st.else_body:
            lines.append(f"{pad}}} else {{")
            for sub in st.else_body:
                lines.append(_fmt_stmt_bean(sub, ind + 2))
        lines.append(f"{pad}}}")
        return "\n".join(lines)
    if isinstance(st, WhileTileStmt):
        carry_s = ""
        if st.carry_inits:
            inits_str = ", ".join(f"{cn} = {_fmt_expr(ce, ind)}" for cn, ce in st.carry_inits)
            carry_s = f" carry ({inits_str})"
        if st.iter_var is not None:
            hdr = f"{pad}while_tile {st.iter_var} in 0..{st.max_iters}{carry_s} ({_fmt_expr(st.cond, ind)}) {{"
        else:
            hdr = f"{pad}while_tile ({_fmt_expr(st.cond, ind)}) max_iters {st.max_iters}{carry_s} {{"
        lines = [hdr]
        for sub in st.body:
            lines.append(_fmt_stmt_bean(sub, ind + 2))
        if st.carry_updates:
            upds_str = ", ".join(_fmt_expr(ue, ind + 2) for _, ue in st.carry_updates)
            lines.append(f"{' ' * (ind + 2)}continue_with ({upds_str})")
        lines.append(f"{pad}}}")
        return "\n".join(lines)
    if isinstance(st, LetStmt):
        lhs = st.targets[0] if len(st.targets) == 1 else "(" + ", ".join(st.targets) + ")"
        return f"{pad}let {lhs} = {_fmt_expr(st.rhs, ind)}"
    if isinstance(st, StoreStmt):
        idxs = ", ".join(_fmt_expr(x) for x in st.indices)
        op = "+=" if st.is_atomic else ":="
        prefix = "scatter_add " if st.is_atomic else ""
        return f"{pad}{prefix}{st.target}[{idxs}] {op} {_fmt_expr(st.rhs, ind)}"
    raise TypeError(f"Unknown stmt {type(st)}")


def _fmt_param(p: Param, compact: bool = False) -> str:
    sep = "," if compact else ", "
    colon = ":" if compact else ": "
    if p.shape:
        return f"{p.name}{colon}{p.dtype}[{sep.join(p.shape)}]"
    return f"{p.name}{colon}{p.dtype}"


def format_bean(prog: BeanProgram) -> str:
    ins = ",\n    ".join(_fmt_param(p, False) for p in prog.inputs)
    outs = ", ".join(_fmt_param(p, False) for p in prog.outputs)
    extra = ""
    if prog.states:
        extra += " state (" + ", ".join(_fmt_param(p, False) for p in prog.states) + ")"
    if prog.oracles:
        extra += " oracle (" + ", ".join(_fmt_oracle(o) for o in prog.oracles) + ")"
    assume_str = ""
    if prog.assumptions:
        assume_str = " assume " + ", ".join(c.format_clause() for c in prog.assumptions)
    lines = [f"bean {prog.name}(", f"    {ins}", f"){extra} -> ({outs}){assume_str} {{"]
    for st in prog.body:
        lines.append(_fmt_stmt_bean(st, 2))
    lines.append("}")
    return "\n".join(lines) + "\n"
