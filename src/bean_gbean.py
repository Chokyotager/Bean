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
    BeanCompileError, BeanProgram, BinOp, ContractExpr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    OracleDecl, Param, ParStmt, PopOpExpr, RandExpr, SafeIdxExpr, Stmt,
    StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef, parse_bean_source,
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


@dataclass
class GBeanFile:
    name: str
    inputs: List[Param]
    outputs: List[Param]
    genes: List[int]
    schedules: Dict[str, List[int]] = field(default_factory=dict)
    states: List[Param] = field(default_factory=list)
    oracles: List[OracleDecl] = field(default_factory=list)

    @property
    def program(self) -> BeanProgram:
        return decode_total_genome(
            self.name, self.inputs, self.outputs, self.genes,
            states=self.states, oracles=self.oracles,
        )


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
    """100% TOTAL decoder for composable bounded stateful/population/oracle Bean algorithms.

    Composes ONLY generic language primitives (`for`, persistent `state`, `if`, counter PRNG,
    safe dynamic indexing `clamp_idx`/`wrap_idx`/`rand_idx`, `gather`/`scatter`, population ops
    `argmin`/`argmax`/`reduce_*`/`rank_of`, and read-only `oracle` calls) from arbitrary bytes
    `0..255` without embedding any fixed optimization algorithm or search strategy.
    """
    rd = _ByteReader(genes)
    s_counter = [0]
    l_counter = [0]
    if_counter = [0]

    def fresh_s() -> str:
        sid = f"s{s_counter[0]}"; s_counter[0] += 1; return sid

    def fresh_l() -> str:
        lid = f"l{l_counter[0]}"; l_counter[0] += 1; return lid

    def fresh_if() -> str:
        iid = f"if{if_counter[0]}"; if_counter[0] += 1; return iid

    # Discover generic structural handles from the signature (by shape/dtype only, zero name dispatch!)
    all_params = inputs + states + outputs
    dims: List[str] = []
    for p in all_params:
        for d in p.shape:
            if not d.isdigit() and d not in dims:
                dims.append(d)

    i32_scalars = [p.name for p in inputs if not p.shape and p.dtype == "i32"]
    f32_scalars = [p.name for p in inputs if not p.shape and p.dtype in FLOAT_DTYPES]
    seed_expr: Expr = VarRef(i32_scalars[-1]) if i32_scalars else NumLit(1.0)
    step_bound: str = i32_scalars[0] if len(i32_scalars) >= 2 else (dims[0] if dims else "16")

    # Classify state buffers purely by rank & shape
    st_2d = [p for p in states if len(p.shape) == 2 and p.dtype in FLOAT_DTYPES]
    st_1d_f = [p for p in states if len(p.shape) == 1 and p.dtype in FLOAT_DTYPES and not p.shape[0].isdigit()]
    st_scalar_f = [p for p in states if len(p.shape) == 1 and p.shape[0] == "1" and p.dtype in FLOAT_DTYPES]
    in_2d = [p for p in inputs if len(p.shape) == 2 and p.dtype in FLOAT_DTYPES]

    # Identify population dim P and vector dim D from signature geometry
    vec_dim = oracles[0].arg_dim if oracles else (st_2d[0].shape[1] if st_2d else (st_1d_f[0].shape[0] if st_1d_f else dims[0]))
    pop_state = next((p for p in st_2d if p.shape[1] == vec_dim), st_2d[0] if st_2d else None)
    pop_dim = pop_state.shape[0] if pop_state is not None else (st_1d_f[0].shape[0] if st_1d_f else vec_dim)
    fit_state = next((p for p in st_1d_f if p.shape[0] == pop_dim and p.shape[0] != vec_dim), None)
    if fit_state is None:
        fit_state = next((p for p in st_1d_f if p.shape[0] == pop_dim), None)
    vec_states = [p for p in st_1d_f if p.shape[0] == vec_dim and p is not fit_state]
    trial_state = vec_states[0] if len(vec_states) >= 1 else None
    best_x_state = vec_states[1] if len(vec_states) >= 2 else trial_state
    best_f_state = st_scalar_f[0] if st_scalar_f else None
    init_pop_in = next((p for p in in_2d if pop_state is not None and p.shape == pop_state.shape), None)

    body: List[Stmt] = []

    # 1. Generic typed state initialization (copy matching 2D input if present, evaluate initial oracle)
    if pop_state is not None and init_pop_in is not None:
        init_d = ForStmt(fresh_l(), "d", vec_dim, [
            StoreStmt(fresh_s(), pop_state.name, [VarRef("p"), VarRef("d")], IndexExpr(init_pop_in.name, [VarRef("p"), VarRef("d")]))
        ])
        init_p_body: List[Stmt] = [init_d]
        if fit_state is not None and oracles:
            init_p_body.append(StoreStmt(
                fresh_s(), fit_state.name, [VarRef("p")],
                OracleCallExpr(oracles[0].name, IndexExpr(pop_state.name, [VarRef("p"), None])),
            ))
        body.append(ForStmt(fresh_l(), "p", pop_dim, init_p_body))

    if best_x_state is not None and pop_state is not None:
        idx0_expr: Expr = PopOpExpr("argmin", fit_state.name) if fit_state is not None else SafeIdxExpr("clamp_idx", NumLit(0.0), pop_dim)
        body.append(LetStmt(["_init_b"], idx0_expr))
        body.append(ForStmt(fresh_l(), "d", vec_dim, [
            StoreStmt(fresh_s(), best_x_state.name, [VarRef("d")], GatherExpr(pop_state.name, [VarRef("_init_b"), VarRef("d")]))
        ]))
        if best_f_state is not None and fit_state is not None:
            body.append(StoreStmt(fresh_s(), best_f_state.name, [NumLit(0.0)], GatherExpr(fit_state.name, [VarRef("_init_b")])))

    # 2. Bounded sequential loop `for s in 0..step_bound` composing generic primitives from bytes!
    step_body: List[Stmt] = []
    # Build generic dynamic index selector helper over pop_dim
    def decode_pop_idx(vname: str, stream_salt: int) -> None:
        mode = rd.next_byte() % 6
        offset = (rd.next_byte() % 7) - 3
        if mode == 0 and fit_state is not None:
            ix: Expr = PopOpExpr("argmin", fit_state.name)
        elif mode == 1 and fit_state is not None:
            ix = PopOpExpr("argmax", fit_state.name)
        elif mode == 2:
            ix = RandExpr("rand_idx", seed_expr, NumLit(float(stream_salt)), VarRef("s"), pop_dim)
        elif mode == 3:
            ix = SafeIdxExpr("wrap_idx", BinOp("+", VarRef("s"), NumLit(float(offset))), pop_dim)
        elif mode == 4:
            ix = SafeIdxExpr("clamp_idx", BinOp("+", VarRef("s"), NumLit(float(offset))), pop_dim)
        else:
            ix = RandExpr("rand_idx", seed_expr, NumLit(float(stream_salt + 13)), BinOp("+", VarRef("s"), NumLit(float(offset + 5))), pop_dim)
        step_body.append(LetStmt([vname], ix))

    if pop_state is not None:
        decode_pop_idx("ix_t", 11)
        decode_pop_idx("ix_a", 23)
        decode_pop_idx("ix_b", 37)
        decode_pop_idx("ix_dst", 53)

    # Generic scalar feature pool at step `s`
    step_f32: List[Expr] = [
        NumLit(c) for c in [0.0, 1.0, -1.0, 0.5, 0.25, 0.1, 0.05, 2.0]
    ] + [
        UnaryOp("f32", VarRef("s")),
        BinOp("/", UnaryOp("f32", VarRef("s")), BinOp("max", UnaryOp("f32", VarRef(step_bound)), NumLit(1.0))),
        RandExpr("rand_u01", seed_expr, NumLit(71.0), VarRef("s")),
        RandExpr("rand_norm", seed_expr, NumLit(83.0), VarRef("s")),
    ]
    for sc in f32_scalars:
        step_f32.append(VarRef(sc))
    if fit_state is not None:
        step_f32.extend([
            PopOpExpr("reduce_min", fit_state.name),
            PopOpExpr("reduce_max", fit_state.name),
            PopOpExpr("reduce_mean", fit_state.name),
            GatherExpr(fit_state.name, [VarRef("ix_t")]),
            GatherExpr(fit_state.name, [VarRef("ix_dst")]),
            UnaryOp("f32", PopOpExpr("rank_of", fit_state.name, VarRef("ix_t"))),
        ])
    if best_f_state is not None:
        step_f32.append(IndexExpr(best_f_state.name, [NumLit(0.0)]))

    # Decode 4 generic step-level scalar SSA ops (no fixed schedule or formula!)
    alg_ops_map = ["+", "-", "*", "max", "min"]
    step_regs = list(step_f32)
    for k in range(4):
        op_b = rd.next_byte() % 9
        a = step_regs[rd.next_byte() % len(step_regs)]
        b = step_regs[rd.next_byte() % len(step_regs)]
        if op_b < 5:
            rhs: Expr = BinOp(alg_ops_map[op_b], a, b)
        elif op_b == 5:
            rhs = UnaryOp("tanh", a)
        elif op_b == 6:
            rhs = UnaryOp("abs", a)
        elif op_b == 7:
            rhs = UnaryOp("exp", BinOp("min", BinOp("max", a, NumLit(-8.0)), NumLit(2.0)))
        else:
            rhs = BinOp("/", a, BinOp("+", UnaryOp("abs", b), NumLit(1.0)))
        vn = f"sc{k}"
        step_body.append(LetStmt([vn], rhs))
        step_regs.append(VarRef(vn))

    # Decode vector update loop over `d in 0..vec_dim` into `trial_state` (or `pop_state[ix_dst, d]`)
    coeff_w0 = step_regs[len(step_regs) - 1 - (rd.next_byte() % len(step_regs))]
    coeff_w1 = step_regs[len(step_regs) - 1 - (rd.next_byte() % len(step_regs))]
    coeff_w2 = step_regs[len(step_regs) - 1 - (rd.next_byte() % len(step_regs))]
    noise_scale = BinOp("*", NumLit(0.25), UnaryOp("tanh", step_regs[len(step_regs) - 1 - (rd.next_byte() % len(step_regs))]))
    d_mode = rd.next_byte() % 4

    if pop_state is not None and trial_state is not None:
        va = GatherExpr(pop_state.name, [VarRef("ix_a"), VarRef("d")])
        vb = GatherExpr(pop_state.name, [VarRef("ix_b"), VarRef("d")])
        vt = GatherExpr(pop_state.name, [VarRef("ix_t"), VarRef("d")])
        vbest = GatherExpr(best_x_state.name, [VarRef("d")]) if best_x_state is not None else va
        rn = RandExpr("rand_norm", seed_expr, BinOp("+", VarRef("d"), NumLit(101.0)), VarRef("s"))
        ru = RandExpr("rand_u01", seed_expr, BinOp("+", VarRef("d"), NumLit(211.0)), VarRef("s"))
        p_keep = BinOp("+", NumLit(0.25), BinOp("*", NumLit(0.5), UnaryOp("tanh", coeff_w2)))
        if d_mode == 0:
            prop_e: Expr = BinOp("+", va, BinOp("*", noise_scale, rn))
        elif d_mode == 1:
            prop_e = BinOp("+", va, BinOp("+", BinOp("*", UnaryOp("tanh", coeff_w0), BinOp("-", vb, vt)), BinOp("*", noise_scale, rn)))
        elif d_mode == 2:
            prop_e = BinOp("+", BinOp("*", NumLit(0.5), BinOp("+", vbest, va)), BinOp("*", noise_scale, rn))
        else:
            prop_e = MaskExpr(BinOp("<", ru, p_keep), BinOp("+", vbest, BinOp("*", noise_scale, rn)), vt)
        step_body.append(ForStmt(fresh_l(), "d", vec_dim, [
            StoreStmt(fresh_s(), trial_state.name, [VarRef("d")], prop_e)
        ]))

        # Evaluate read-only external oracle on `trial_state`
        if oracles:
            step_body.append(LetStmt(["f_tr"], OracleCallExpr(oracles[0].name, VarRef(trial_state.name))))
            # Byte-selected conditional acceptance gate (generic comparisons!)
            cmp_mode = rd.next_byte() % 4
            f_dst_e: Expr = GatherExpr(fit_state.name, [VarRef("ix_dst")]) if fit_state is not None else NumLit(0.0)
            u_acc = RandExpr("rand_u01", seed_expr, NumLit(307.0), VarRef("s"))
            if cmp_mode == 0:
                cond_e: Expr = BinOp("<", VarRef("f_tr"), f_dst_e)
            elif cmp_mode == 1:
                temp_e = BinOp("+", NumLit(0.05), UnaryOp("abs", coeff_w1))
                delta_e = BinOp("min", BinOp("max", BinOp("/", BinOp("-", f_dst_e, VarRef("f_tr")), temp_e), NumLit(-10.0)), NumLit(0.0))
                cond_e = BinOp("||", BinOp("<", VarRef("f_tr"), f_dst_e), BinOp("<", u_acc, UnaryOp("exp", delta_e)))
            elif cmp_mode == 2 and fit_state is not None:
                cond_e = BinOp("<", VarRef("f_tr"), PopOpExpr("reduce_mean", fit_state.name))
            else:
                cond_e = BinOp("<=", VarRef("f_tr"), f_dst_e)

            acc_then: List[Stmt] = [
                ForStmt(fresh_l(), "d", vec_dim, [
                    StoreStmt(fresh_s(), pop_state.name, [VarRef("ix_dst"), VarRef("d")], IndexExpr(trial_state.name, [VarRef("d")]))
                ])
            ]
            if fit_state is not None:
                acc_then.append(StoreStmt(fresh_s(), fit_state.name, [VarRef("ix_dst")], VarRef("f_tr")))
            step_body.append(IfStmt(fresh_if(), cond_e, acc_then, []))

            # Conditional global-best update into persistent state
            if best_x_state is not None and best_f_state is not None:
                upd_best: List[Stmt] = [
                    StoreStmt(fresh_s(), best_f_state.name, [NumLit(0.0)], VarRef("f_tr")),
                    ForStmt(fresh_l(), "d", vec_dim, [
                        StoreStmt(fresh_s(), best_x_state.name, [VarRef("d")], IndexExpr(trial_state.name, [VarRef("d")]))
                    ]),
                ]
                step_body.append(IfStmt(fresh_if(), BinOp("<", VarRef("f_tr"), IndexExpr(best_f_state.name, [NumLit(0.0)])), upd_best, []))

    body.append(ForStmt(fresh_l(), "s", step_bound, step_body))

    # 3. Write every declared output tensor from persistent state (guaranteed total output coverage!)
    for out_p in outputs:
        if len(out_p.shape) == 1 and out_p.shape[0] == "1":
            val_e: Expr = IndexExpr(best_f_state.name, [NumLit(0.0)]) if best_f_state is not None else (
                PopOpExpr("reduce_min", fit_state.name) if fit_state is not None else NumLit(0.0)
            )
            body.append(StoreStmt(fresh_s(), out_p.name, [NumLit(0.0)], val_e))
        elif len(out_p.shape) == 1 and out_p.shape[0] == vec_dim and best_x_state is not None:
            body.append(ForStmt(fresh_l(), "d", vec_dim, [
                StoreStmt(fresh_s(), out_p.name, [VarRef("d")], IndexExpr(best_x_state.name, [VarRef("d")]))
            ]))
        elif len(out_p.shape) == 1 and out_p.shape[0] == pop_dim and fit_state is not None:
            body.append(ForStmt(fresh_l(), "p", pop_dim, [
                StoreStmt(fresh_s(), out_p.name, [VarRef("p")], IndexExpr(fit_state.name, [VarRef("p")]))
            ]))
        elif len(out_p.shape) == 2 and pop_state is not None and out_p.shape == pop_state.shape:
            body.append(ForStmt(fresh_l(), "p", pop_dim, [
                ForStmt(fresh_l(), "d", vec_dim, [
                    StoreStmt(fresh_s(), out_p.name, [VarRef("p"), VarRef("d")], IndexExpr(pop_state.name, [VarRef("p"), VarRef("d")]))
                ])
            ]))
        else:
            # Generic fallback for any other output shape
            def make_fill(ax: int, idxs: List[Expr]) -> List[Stmt]:
                if ax == len(out_p.shape):
                    return [StoreStmt(fresh_s(), out_p.name, idxs, NumLit(0.0))]
                ds = out_p.shape[ax]
                if ds.isdigit():
                    res: List[Stmt] = []
                    for k in range(int(ds)):
                        res.extend(make_fill(ax + 1, idxs + [NumLit(float(k))]))
                    return res
                vn = f"ox{ax}"
                return [ForStmt(fresh_l(), vn, ds, make_fill(ax + 1, idxs + [VarRef(vn)]))]
            body.extend(make_fill(0, []))

    return BeanProgram(name=name, inputs=inputs, outputs=outputs, body=body, states=states, oracles=oracles)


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

def _parse_sig_line(sig_line: str) -> Tuple[str, List[Param], List[Param], List[Param], List[OracleDecl]]:
    # Reuse BeanParser by wrapping `sig ...` as a stub `bean ... { }`!
    stub = "bean " + sig_line[len("sig"):].strip() + " { }"
    p = parse_bean_source(stub)
    return p.name, p.inputs, p.outputs, p.states, p.oracles


def parse_gbean_source(src: str) -> GBeanFile:
    sig_line = ""
    genes: List[int] = []
    schedules: Dict[str, List[int]] = {}
    for raw in src.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("sig "):
            sig_line = line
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
    name, ins, outs, sts, ors = _parse_sig_line(sig_line)
    return GBeanFile(name=name, inputs=ins, outputs=outs, genes=genes, schedules=schedules, states=sts, oracles=ors)


def parse_gbean_file(path: str) -> GBeanFile:
    with open(path, "r", encoding="utf-8") as f:
        return parse_gbean_source(f.read())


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
    lines = [
        f"sig {gf.name}({ins}){extra} -> ({outs})",
        "gene " + " ".join(str(b & 0xFF) for b in gf.genes),
    ]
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


def _needs_parens_lhs(parent_op: str, child: Expr) -> bool:
    if isinstance(child, BinOp):
        if child.op in ("max", "min"):
            return False
        pp, cp = _op_prec(parent_op), _op_prec(child.op)
        return cp < pp or (pp == 1 and cp == 1)
    return False


def _needs_parens_rhs(parent_op: str, child: Expr) -> bool:
    if isinstance(child, BinOp):
        if child.op in ("max", "min"):
            return False
        return _op_prec(child.op) <= _op_prec(parent_op)
    return False


def _fmt_expr(e: Expr, ind: int = 0) -> str:
    if isinstance(e, NumLit):
        return repr(e.value)
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, IndexExpr):
        idxs = ", ".join(":" if x is None else _fmt_expr(x) for x in e.indices)
        return f"{e.tensor}[{idxs}]" + ("^T" if e.transposed else "")
    if isinstance(e, UnaryOp):
        if e.op in ("-", "!"):
            inner = _fmt_expr(e.arg)
            if isinstance(e.arg, (BinOp, UnaryOp)) and not (
                isinstance(e.arg, BinOp) and e.arg.op in ("max", "min")
            ) and not (isinstance(e.arg, UnaryOp) and e.arg.op not in ("-", "!")):
                return f"{e.op}({inner})"
            return f"{e.op}{inner}"
        return f"{e.op}({_fmt_expr(e.arg)})"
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
    if isinstance(e, BinOp):
        if e.op in ("max", "min"):
            return f"{e.op}({_fmt_expr(e.lhs)}, {_fmt_expr(e.rhs)})"
        l = _fmt_expr(e.lhs)
        r = _fmt_expr(e.rhs)
        if _needs_parens_lhs(e.op, e.lhs):
            l = f"({l})"
        if _needs_parens_rhs(e.op, e.rhs):
            r = f"({r})"
        return f"{l} {e.op} {r}"
    if isinstance(e, MaskExpr):
        return f"mask({_fmt_expr(e.cond)}, {_fmt_expr(e.true_val)}, {_fmt_expr(e.false_val)})"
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
    lines = [f"bean {prog.name}(", f"    {ins}", f"){extra} -> ({outs}) {{"]
    for st in prog.body:
        lines.append(_fmt_stmt_bean(st, 2))
    lines.append("}")
    return "\n".join(lines) + "\n"
