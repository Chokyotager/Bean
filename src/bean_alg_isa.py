"""Bean Compositional Algorithmic Bytecode ISA — Single Source of Truth for AST & CUDA VM.

Replaces any hardcoded algorithmic template with a 100% compositional, structurally valid,
algorithm-agnostic bytecode representation where:
  - Every 4-byte instruction word in `genes` is parsed with no fixed genome-length truncation
    (individual operand bytes, modulo-collapsed selectors, or dead SSA registers may still
    be syntactically or semantically neutral; measure empirically via `audit_genome_neutrality`).
  - ZERO predefined optimization strategies or search templates are embedded.
  - Structured block scoping (`ENTER_FOR`, `ENTER_IF`, `ELSE`, `END_BLOCK`) guarantees
    well-bracketed control flow, bounded termination, and dimension-safe indexing for
    LITERALLY ANY byte sequence `0..255`.
  - A single `CompiledBytecode` (`List[VMInstr]`) lowers deterministically to BOTH:
      1. A standard type-checked `BeanProgram` AST (for Lean 4 `0 sorry`, FP64 interpreter, C++17)
      2. A flat `uint32_t` device bytecode stream for the compile-once CUDA-resident VM
    ensuring 1-to-1 instruction parity across CPU/FP64 and GPU execution!
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bean_ast import (
    BeanCompileError, BeanProgram, BinOp, Expr, ForStmt, GatherExpr, IfStmt,
    IndexExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr, OracleDecl, Param,
    PopOpExpr, RandExpr, SafeIdxExpr, Stmt, StoreStmt, UnaryOp, VarRef,
)

# ============================================================================
# Compositional Bytecode ISA Constants (Shared Bit-for-Bit with CUDA VM!)
# ============================================================================

OP_BINOP_F     = 0   # dst_f = f[a] <+,-,*,/,max,min> f[b]
OP_UNOP_F      = 1   # dst_f = <-,exp,log,sqrt,rsqrt,tanh,abs,sin,cos,erf>(f[a])
OP_CMP_B       = 2   # dst_b = f[a] <<,<=,>,>=,==,!=> f[b]
OP_LOGIC_MASK  = 3   # dst_b = logic(b[a], b[b]) OR dst_f = mask(b[a], f[b], f[c])
OP_RAND_F      = 4   # dst_f = rand_u01/rand_norm(seed, i[a]+salt, i[b])
OP_SAFE_IDX    = 5   # dst_idx[dim] = clamp_idx/wrap_idx/rand_idx(..., dim)
OP_POP_OP      = 6   # argmin/argmax/reduce_min/max/mean/sum/rank_of on 1D float tensor
OP_GATHER      = 7   # dst_f = gather(tensor, idx...)
OP_SCATTER     = 8   # state[idx...] := f[a] (or += if atomic)
OP_ORACLE_EVAL = 9   # dst_f = eval_obj(slice_or_1d_tensor)
OP_ENTER_FOR   = 10  # bounded `for v in 0..bound {`
OP_ENTER_IF    = 11  # conditional `if b[a] {`
OP_ELSE        = 12  # `} else {`
OP_END_BLOCK   = 13  # `}`
OP_CAST_CONST  = 14  # f32(i[a]) | i32(f[a]) | byte-encoded float constant
OP_STORE_OUT   = 15  # out[idx...] := f[a]

BINOP_NAMES = ("+", "-", "*", "/", "max", "min")
UNOP_NAMES  = ("-", "exp", "log", "sqrt", "rsqrt", "tanh", "abs", "sin", "cos", "erf")
CMP_NAMES   = ("<", "<=", ">", ">=", "==", "!=")
POP_NAMES   = ("argmin", "argmax", "reduce_min", "reduce_max", "reduce_mean", "reduce_sum", "rank_of")

INIT_F_CONSTS: Tuple[float, ...] = (0.0, 1.0, -1.0, 0.5, 0.25, 0.1, 2.0, -0.5)

MAX_F_REGS   = 32
MAX_I_REGS   = 16
MAX_B_REGS   = 8
MAX_IDX_REGS = 8
MAX_NESTING  = 3
VM_INSTR_WORDS = 4
MAX_VM_JUMP_PC = 0x7FFFFFFF

# Canonical tensor slot IDs (discovered structurally from signature — zero name dispatch!)
T_INIT_POP = 0  # 2D input [P, D]
T_POP      = 1  # 2D state [P, D]
T_FIT      = 2  # 1D state [P]
T_TRIAL    = 3  # 1D state [D]
T_BEST_X   = 4  # 1D state [D]
T_BEST_F   = 5  # 1D state [1]
T_OUT_X    = 6  # 1D output [D]
T_OUT_F    = 7  # 1D output [1]

# Bound IDs for ENTER_FOR / SAFE_IDX
BOUND_STEPS = 0
BOUND_P     = 1
BOUND_D     = 2

FLOAT_DTYPES = ("f32", "f16", "bf16")


@dataclass(frozen=True)
class VMInstr:
    """Single resolved, structurally valid instruction shared by Bean AST and CUDA VM."""

    op: int
    subop: int
    dst: int
    a: int
    b: int
    c: int
    imm_f: float = 0.0
    jump_pc: int = 0  # resolved control-flow target for CUDA VM


@dataclass
class TensorLayout:
    """Structural mapping from signature params to canonical VM tensor slots."""

    pop_dim: str
    vec_dim: str
    step_bound: str
    seed_var: Optional[str]
    slot_param: Dict[int, Param]
    readable_slots: List[int]
    state_slots: List[int]
    pop1d_slots: List[int]
    oracle_vec_slots: List[int]
    output_slots: List[int]
    oracle_name: Optional[str]


@dataclass
class CompiledBytecode:
    """Single source of truth for both `BeanProgram` AST lowering and CUDA VM execution."""

    instrs: List[VMInstr]
    layout: TensorLayout
    consumed_bytes: int
    raw_gene_len: int


def encode_alg_instr(op: int, subop: int, a: int, b: int, c: int) -> List[int]:
    """Encode a single 4-byte compositional bytecode instruction."""
    b0 = ((subop & 0x0F) << 4) | (op & 0x0F)
    return [b0 & 0xFF, a & 0xFF, b & 0xFF, c & 0xFF]


def discover_tensor_layout(
    inputs: List[Param],
    outputs: List[Param],
    states: List[Param],
    oracles: List[OracleDecl],
) -> TensorLayout:
    """Discover structural tensor slots purely by capability, rank, and shape (zero name checks)."""
    all_params = inputs + states + outputs
    dims: List[str] = []
    for p in all_params:
        for d in p.shape:
            if not d.isdigit() and d not in dims:
                dims.append(d)

    i32_scalars = [p.name for p in inputs if not p.shape and p.dtype == "i32"]
    seed_var = i32_scalars[-1] if i32_scalars else None
    step_bound = i32_scalars[0] if len(i32_scalars) >= 2 else (dims[0] if dims else "16")

    st_2d = [p for p in states if len(p.shape) == 2 and p.dtype in FLOAT_DTYPES]
    st_1d_f = [p for p in states if len(p.shape) == 1 and p.dtype in FLOAT_DTYPES and not p.shape[0].isdigit()]
    st_1d_1 = [p for p in states if len(p.shape) == 1 and p.shape[0] == "1" and p.dtype in FLOAT_DTYPES]
    in_2d = [p for p in inputs if len(p.shape) == 2 and p.dtype in FLOAT_DTYPES]

    vec_dim = oracles[0].arg_dim if oracles else (st_2d[0].shape[1] if st_2d else (st_1d_f[0].shape[0] if st_1d_f else dims[0]))
    pop_st = next((p for p in st_2d if p.shape[1] == vec_dim), st_2d[0] if st_2d else None)
    pop_dim = pop_st.shape[0] if pop_st is not None else (st_1d_f[0].shape[0] if st_1d_f else vec_dim)

    fit_st = next((p for p in st_1d_f if p.shape[0] == pop_dim and p.shape[0] != vec_dim), None)
    if fit_st is None:
        fit_st = next((p for p in st_1d_f if p.shape[0] == pop_dim), None)
    vec_sts = [p for p in st_1d_f if p.shape[0] == vec_dim and p is not fit_st]
    trial_st = vec_sts[0] if len(vec_sts) >= 1 else None
    best_x_st = vec_sts[1] if len(vec_sts) >= 2 else None
    best_f_st = st_1d_1[0] if st_1d_1 else None
    init_in = next((p for p in in_2d if pop_st is not None and p.shape == pop_st.shape), in_2d[0] if in_2d else None)

    out_x = next((p for p in outputs if len(p.shape) == 1 and p.shape[0] == vec_dim), None)
    out_f = next((p for p in outputs if len(p.shape) == 1 and p.shape[0] == "1"), None)

    slot_param: Dict[int, Param] = {}
    if init_in is not None:
        slot_param[T_INIT_POP] = init_in
    if pop_st is not None:
        slot_param[T_POP] = pop_st
    if fit_st is not None:
        slot_param[T_FIT] = fit_st
    if trial_st is not None:
        slot_param[T_TRIAL] = trial_st
    if best_x_st is not None:
        slot_param[T_BEST_X] = best_x_st
    if best_f_st is not None:
        slot_param[T_BEST_F] = best_f_st
    if out_x is not None:
        slot_param[T_OUT_X] = out_x
    if out_f is not None:
        slot_param[T_OUT_F] = out_f

    readable = [s for s in (T_INIT_POP, T_POP, T_FIT, T_TRIAL, T_BEST_X, T_BEST_F) if s in slot_param]
    mut_states = [s for s in (T_POP, T_FIT, T_TRIAL, T_BEST_X, T_BEST_F) if s in slot_param]
    pop1d = [s for s in (T_FIT, T_TRIAL, T_BEST_X) if s in slot_param]
    oracle_vecs = [s for s in (T_POP, T_TRIAL, T_BEST_X, T_INIT_POP) if s in slot_param]
    out_slots = [s for s in (T_OUT_X, T_OUT_F) if s in slot_param]

    return TensorLayout(
        pop_dim=pop_dim,
        vec_dim=vec_dim,
        step_bound=step_bound,
        seed_var=seed_var,
        slot_param=slot_param,
        readable_slots=readable,
        state_slots=mut_states,
        pop1d_slots=pop1d,
        oracle_vec_slots=oracle_vecs,
        output_slots=out_slots,
        oracle_name=oracles[0].name if oracles else None,
    )


def decode_algorithmic_bytecode(
    inputs: List[Param],
    outputs: List[Param],
    states: List[Param],
    oracles: List[OracleDecl],
    genes: List[int],
) -> CompiledBytecode:
    """Decode ANY raw byte array `genes` into a 100% structurally valid `CompiledBytecode`.

    Parses every 4-byte instruction word in `genes` without fixed length truncation and embeds
    ZERO predefined search strategies. Note that individual operand bytes (e.g., unused operand
    slots on control-flow opcodes or modulo-collapsed selectors) and dead SSA registers may still
    be syntactically or semantically neutral; use `audit_genome_neutrality()` to measure neutrality.
    Guarantees balanced bounded control flow, valid register/index slots, and total output coverage.
    """
    layout = discover_tensor_layout(inputs, outputs, states, oracles)
    raw = [int(x) & 0xFF for x in genes]
    n_bytes = len(raw)

    # Pad trailing 1..3 bytes with 0 only to complete the final 4-byte instruction word
    padded = list(raw)
    if len(padded) % 4 != 0:
        padded.extend([0] * (4 - (len(padded) % 4)))

    f_cnt = len(INIT_F_CONSTS)
    i_cnt = 6  # i[0]=0, i[1]=1, i[2]=steps, i[3]=seed, i[4]=P, i[5]=D
    b_cnt = 2  # b[0]=true, b[1]=false
    idx_cnt = {BOUND_P: 1, BOUND_D: 1}  # idx_P[0]=clamp_idx(0,P), idx_D[0]=clamp_idx(0,D)
    rot = {"f": 0, "i": 0, "b": 0, BOUND_P: 0, BOUND_D: 0}

    def alloc_f() -> int:
        nonlocal f_cnt
        if f_cnt < MAX_F_REGS:
            r = f_cnt; f_cnt += 1; return r
        r = len(INIT_F_CONSTS) + (rot["f"] % (MAX_F_REGS - len(INIT_F_CONSTS)))
        rot["f"] += 1
        return r

    def alloc_i() -> int:
        nonlocal i_cnt
        if i_cnt < MAX_I_REGS:
            r = i_cnt; i_cnt += 1; return r
        r = 6 + (rot["i"] % (MAX_I_REGS - 6))
        rot["i"] += 1
        return r

    def alloc_b() -> int:
        nonlocal b_cnt
        if b_cnt < MAX_B_REGS:
            r = b_cnt; b_cnt += 1; return r
        r = 2 + (rot["b"] % (MAX_B_REGS - 2))
        rot["b"] += 1
        return r

    def alloc_idx(dim_id: int) -> int:
        c = idx_cnt[dim_id]
        if c < MAX_IDX_REGS:
            idx_cnt[dim_id] = c + 1
            return c
        r = 1 + (rot[dim_id] % (MAX_IDX_REGS - 1))
        rot[dim_id] += 1
        return r

    # Block stack entries: (kind='for'|'if', enter_pc, else_pc_or_neg1, saved_counts)
    block_stack: List[List] = []
    instrs: List[VMInstr] = []
    written_outs_top: set[int] = set()

    pos = 0
    while pos < len(padded):
        b0, b1, b2, b3 = padded[pos], padded[pos + 1], padded[pos + 2], padded[pos + 3]
        pos += 4
        op = b0 & 0x0F
        sub = (b0 >> 4) & 0x0F

        # Structural fallbacks when a control-flow/oracle opcode isn't applicable at this exact PC
        # (rewrites the word into an executable fallback opcode instead of dropping the word)
        if op == OP_ENTER_FOR and len(block_stack) >= MAX_NESTING:
            op = OP_BINOP_F
        elif op == OP_ENTER_IF and len(block_stack) >= MAX_NESTING:
            op = OP_CMP_B
        elif op == OP_ELSE and (not block_stack or block_stack[-1][0] != "if" or block_stack[-1][2] != -1):
            op = OP_LOGIC_MASK
        elif op == OP_END_BLOCK and not block_stack:
            op = OP_SCATTER if layout.state_slots else OP_BINOP_F
        elif op == OP_ORACLE_EVAL and (layout.oracle_name is None or not layout.oracle_vec_slots):
            op = OP_BINOP_F
        elif op == OP_POP_OP and not layout.pop1d_slots:
            op = OP_BINOP_F
        elif op == OP_GATHER and not layout.readable_slots:
            op = OP_CAST_CONST
        elif op == OP_SCATTER and not layout.state_slots:
            op = OP_BINOP_F
        elif op == OP_STORE_OUT and not layout.output_slots:
            op = OP_BINOP_F

        if op == OP_BINOP_F:
            sa = b1 % f_cnt
            sb = b2 % f_cnt
            sop = (sub + b3) % len(BINOP_NAMES)
            dst = alloc_f()
            instrs.append(VMInstr(OP_BINOP_F, sop, dst, sa, sb, 0))

        elif op == OP_UNOP_F:
            sa = b1 % f_cnt
            sop = (sub + b2 + b3) % len(UNOP_NAMES)
            dst = alloc_f()
            instrs.append(VMInstr(OP_UNOP_F, sop, dst, sa, 0, 0))

        elif op == OP_CMP_B:
            sa = b1 % f_cnt
            sb = b2 % f_cnt
            sop = (sub + b3) % len(CMP_NAMES)
            dst = alloc_b()
            instrs.append(VMInstr(OP_CMP_B, sop, dst, sa, sb, 0))

        elif op == OP_LOGIC_MASK:
            if (sub & 1) == 0:
                sop = (sub >> 1) % 3  # 0=&&, 1=||, 2=!
                sa = b1 % b_cnt
                sb = b2 % b_cnt
                dst = alloc_b()
                instrs.append(VMInstr(OP_LOGIC_MASK, sop, dst, sa, sb, 0))
            else:
                sa = b1 % b_cnt
                sb = b2 % f_cnt
                sc = b3 % f_cnt
                dst = alloc_f()
                instrs.append(VMInstr(OP_LOGIC_MASK, 3, dst, sa, sb, sc))

        elif op == OP_RAND_F:
            sop = sub & 1  # 0=rand_u01, 1=rand_norm
            sa = b1 % i_cnt
            sb = b2 % i_cnt
            salt = b3 & 0x7F
            dst = alloc_f()
            instrs.append(VMInstr(OP_RAND_F, sop, dst, sa, sb, salt))

        elif op == OP_SAFE_IDX:
            dim_id = BOUND_P if ((sub & 1) == 0) else BOUND_D
            mode = (sub >> 1) % 3  # 0=clamp, 1=wrap, 2=rand_idx
            sa = b1 % i_cnt
            sb = b2 % i_cnt
            off_or_salt = (b3 % 15) - 7 if mode < 2 else (b3 & 0x7F)
            dst = alloc_idx(dim_id)
            instrs.append(VMInstr(OP_SAFE_IDX, (dim_id << 2) | mode, dst, sa, sb, off_or_salt))

        elif op == OP_POP_OP:
            tslot = layout.pop1d_slots[b1 % len(layout.pop1d_slots)]
            pdim_id = BOUND_P if (tslot == T_FIT) else BOUND_D
            sop = (sub + b2) % len(POP_NAMES)
            if sop in (0, 1):  # argmin / argmax -> idx[pdim_id]
                dst = alloc_idx(pdim_id)
                instrs.append(VMInstr(OP_POP_OP, sop, dst, tslot, pdim_id, 0))
            elif sop == 6:  # rank_of -> i_reg
                ix_slot = b3 % idx_cnt[pdim_id]
                dst = alloc_i()
                instrs.append(VMInstr(OP_POP_OP, sop, dst, tslot, pdim_id, ix_slot))
            else:  # reduce_min/max/mean/sum -> f_reg
                dst = alloc_f()
                instrs.append(VMInstr(OP_POP_OP, sop, dst, tslot, pdim_id, 0))

        elif op == OP_GATHER:
            tslot = layout.readable_slots[b1 % len(layout.readable_slots)]
            if tslot in (T_INIT_POP, T_POP):
                ia = b2 % idx_cnt[BOUND_P]
                ib = b3 % idx_cnt[BOUND_D]
            elif tslot == T_FIT:
                ia = b2 % idx_cnt[BOUND_P]
                ib = 0
            elif tslot in (T_TRIAL, T_BEST_X):
                ia = b2 % idx_cnt[BOUND_D]
                ib = 0
            else:  # T_BEST_F [1]
                ia, ib = 0, 0
            dst = alloc_f()
            instrs.append(VMInstr(OP_GATHER, tslot, dst, ia, ib, 0))

        elif op == OP_SCATTER:
            tslot = layout.state_slots[b1 % len(layout.state_slots)]
            is_add = sub & 1
            val_r = b3 % f_cnt
            if tslot == T_POP:
                ia = b2 % idx_cnt[BOUND_P]
                ib = (b2 >> 3) % idx_cnt[BOUND_D]
            elif tslot == T_FIT:
                ia = b2 % idx_cnt[BOUND_P]
                ib = 0
            elif tslot in (T_TRIAL, T_BEST_X):
                ia = b2 % idx_cnt[BOUND_D]
                ib = 0
            else:
                ia, ib = 0, 0
            instrs.append(VMInstr(OP_SCATTER, (is_add << 4) | tslot, 0, ia, ib, val_r))

        elif op == OP_ORACLE_EVAL:
            tslot = layout.oracle_vec_slots[b1 % len(layout.oracle_vec_slots)]
            ia = (b2 % idx_cnt[BOUND_P]) if tslot in (T_POP, T_INIT_POP) else 0
            dst = alloc_f()
            instrs.append(VMInstr(OP_ORACLE_EVAL, tslot, dst, ia, 0, 0))

        elif op == OP_ENTER_FOR:
            # Choose bound among {steps, P, D}
            bound_id = (sub + b1) % 3
            saved = (f_cnt, i_cnt, b_cnt, dict(idx_cnt), dict(rot))
            iv_dst = alloc_i()
            idx_dst = alloc_idx(bound_id) if bound_id in (BOUND_P, BOUND_D) else 0
            enter_pc = len(instrs)
            instrs.append(VMInstr(OP_ENTER_FOR, bound_id, iv_dst, idx_dst, 0, 0))
            block_stack.append(["for", enter_pc, -1, saved])

        elif op == OP_ENTER_IF:
            cond_b = b1 % b_cnt
            saved = (f_cnt, i_cnt, b_cnt, dict(idx_cnt), dict(rot))
            enter_pc = len(instrs)
            instrs.append(VMInstr(OP_ENTER_IF, 0, 0, cond_b, 0, 0))
            block_stack.append(["if", enter_pc, -1, saved])

        elif op == OP_ELSE:
            top = block_stack[-1]
            # Pop then-branch registers and rotation watermarks back to parent scope for clean else branch
            f_cnt, i_cnt, b_cnt, saved_idx, saved_rot = top[3]
            idx_cnt = dict(saved_idx)
            rot = dict(saved_rot)
            else_pc = len(instrs)
            top[2] = else_pc
            instrs.append(VMInstr(OP_ELSE, 0, 0, 0, 0, 0))

        elif op == OP_END_BLOCK:
            top = block_stack.pop()
            kind, enter_pc, else_pc, saved = top
            f_cnt, i_cnt, b_cnt, saved_idx, saved_rot = saved
            idx_cnt = dict(saved_idx)
            rot = dict(saved_rot)
            end_pc = len(instrs)
            if kind == "for":
                en = instrs[enter_pc]
                instrs[enter_pc] = VMInstr(en.op, en.subop, en.dst, en.a, en.b, en.c, en.imm_f, jump_pc=end_pc)
                instrs.append(VMInstr(OP_END_BLOCK, 1, 0, 0, 0, 0, jump_pc=enter_pc))
            else:
                en = instrs[enter_pc]
                has_else = 1 if else_pc != -1 else 0
                false_target = (else_pc + 1) if else_pc != -1 else (end_pc + 1)
                instrs[enter_pc] = VMInstr(en.op, has_else, en.dst, en.a, en.b, en.c, en.imm_f, jump_pc=false_target)
                if else_pc != -1:
                    el = instrs[else_pc]
                    instrs[else_pc] = VMInstr(el.op, el.subop, el.dst, el.a, el.b, el.c, el.imm_f, jump_pc=end_pc + 1)
                instrs.append(VMInstr(OP_END_BLOCK, 0, 0, 0, 0, 0, jump_pc=0))

        elif op == OP_CAST_CONST:
            mode = sub % 3
            if mode == 0:
                sa = b1 % i_cnt
                dst = alloc_f()
                instrs.append(VMInstr(OP_CAST_CONST, 0, dst, sa, 0, 0))
            elif mode == 1:
                sa = b1 % f_cnt
                dst = alloc_i()
                instrs.append(VMInstr(OP_CAST_CONST, 1, dst, sa, 0, 0))
            else:
                # Continuous finite float constant in [-4.0, +3.96875] from bytes (b1, b2)
                cval = ((b1 - 128) + ((b2 & 0x0F) - 8) / 16.0) / 32.0
                dst = alloc_f()
                instrs.append(VMInstr(OP_CAST_CONST, 2, dst, 0, 0, 0, imm_f=float(cval)))

        elif op == OP_STORE_OUT:
            tslot = layout.output_slots[b1 % len(layout.output_slots)]
            val_r = b3 % f_cnt
            if tslot == T_OUT_X:
                ia = b2 % idx_cnt[BOUND_D]
            else:
                ia = 0
            if not block_stack:
                written_outs_top.add(tslot)
            instrs.append(VMInstr(OP_STORE_OUT, tslot, 0, ia, 0, val_r))

    # Auto-close any open blocks at end of byte stream (guarantees balanced well-bracketed AST!)
    while block_stack:
        top = block_stack.pop()
        kind, enter_pc, else_pc, saved = top
        f_cnt, i_cnt, b_cnt, saved_idx, saved_rot = saved
        idx_cnt = dict(saved_idx)
        rot = dict(saved_rot)
        end_pc = len(instrs)
        if kind == "for":
            en = instrs[enter_pc]
            instrs[enter_pc] = VMInstr(en.op, en.subop, en.dst, en.a, en.b, en.c, en.imm_f, jump_pc=end_pc)
            instrs.append(VMInstr(OP_END_BLOCK, 1, 0, 0, 0, 0, jump_pc=enter_pc))
        else:
            en = instrs[enter_pc]
            has_else = 1 if else_pc != -1 else 0
            false_target = (else_pc + 1) if else_pc != -1 else (end_pc + 1)
            instrs[enter_pc] = VMInstr(en.op, has_else, en.dst, en.a, en.b, en.c, en.imm_f, jump_pc=false_target)
            if else_pc != -1:
                el = instrs[else_pc]
                instrs[else_pc] = VMInstr(el.op, el.subop, el.dst, el.a, el.b, el.c, el.imm_f, jump_pc=end_pc + 1)
            instrs.append(VMInstr(OP_END_BLOCK, 0, 0, 0, 0, 0, jump_pc=0))

    # Minimal output-coverage epilogue for any output not written at top-level
    for oslot in layout.output_slots:
        if oslot in written_outs_top:
            continue
        if oslot == T_OUT_X:
            src_slot = T_BEST_X if T_BEST_X in layout.slot_param else (T_TRIAL if T_TRIAL in layout.slot_param else None)
            iv_d = alloc_i()
            idx_d = alloc_idx(BOUND_D)
            enter_pc = len(instrs)
            instrs.append(VMInstr(OP_ENTER_FOR, BOUND_D, iv_d, idx_d, 0, 0))
            if src_slot is not None:
                vf = alloc_f()
                instrs.append(VMInstr(OP_GATHER, src_slot, vf, idx_d, 0, 0))
            else:
                vf = 0  # f[0] == 0.0
            instrs.append(VMInstr(OP_STORE_OUT, T_OUT_X, 0, idx_d, 0, vf))
            end_pc = len(instrs)
            en = instrs[enter_pc]
            instrs[enter_pc] = VMInstr(en.op, en.subop, en.dst, en.a, en.b, en.c, en.imm_f, jump_pc=end_pc)
            instrs.append(VMInstr(OP_END_BLOCK, 1, 0, 0, 0, 0, jump_pc=enter_pc))
        elif oslot == T_OUT_F:
            if T_BEST_F in layout.slot_param:
                vf = alloc_f()
                instrs.append(VMInstr(OP_GATHER, T_BEST_F, vf, 0, 0, 0))
            else:
                vf = 0
            instrs.append(VMInstr(OP_STORE_OUT, T_OUT_F, 0, 0, 0, vf))

    return CompiledBytecode(
        instrs=instrs,
        layout=layout,
        consumed_bytes=n_bytes,
        raw_gene_len=n_bytes,
    )


def bytecode_to_bean_program(
    name: str,
    inputs: List[Param],
    outputs: List[Param],
    states: List[Param],
    oracles: List[OracleDecl],
    genes: List[int],
) -> BeanProgram:
    """Lower a `CompiledBytecode` 1-to-1 into a type-checked, terminating `BeanProgram` AST."""
    cb = decode_algorithmic_bytecode(inputs, outputs, states, oracles, genes)
    layout = cb.layout
    seed_expr: Expr = VarRef(layout.seed_var) if layout.seed_var is not None else NumLit(1.0)
    bound_names = {
        BOUND_STEPS: layout.step_bound,
        BOUND_P: layout.pop_dim,
        BOUND_D: layout.vec_dim,
    }

    # Register slot -> current AST Expr
    f_slots: List[Expr] = [NumLit(c) for c in INIT_F_CONSTS] + [NumLit(0.0)] * (MAX_F_REGS - len(INIT_F_CONSTS))
    i_slots: List[Expr] = [
        NumLit(0.0),
        NumLit(1.0),
        VarRef(layout.step_bound) if not layout.step_bound.isdigit() else NumLit(float(layout.step_bound)),
        seed_expr,
        VarRef(layout.pop_dim),
        VarRef(layout.vec_dim),
    ] + [NumLit(0.0)] * (MAX_I_REGS - 6)
    b_slots: List[Expr] = [
        BinOp("<", NumLit(0.0), NumLit(1.0)),
        BinOp("<", NumLit(1.0), NumLit(0.0)),
    ] + [BinOp("<", NumLit(0.0), NumLit(1.0))] * (MAX_B_REGS - 2)
    idx_slots: Dict[int, List[Expr]] = {
        BOUND_P: [SafeIdxExpr("clamp_idx", NumLit(0.0), layout.pop_dim)] * MAX_IDX_REGS,
        BOUND_D: [SafeIdxExpr("clamp_idx", NumLit(0.0), layout.vec_dim)] * MAX_IDX_REGS,
    }

    # No phantom prelude LetStmts: idx_slots[BOUND_P/D][0] inline `clamp_idx(0, dim)` so AST
    # statements match VM bytecode instructions 1-to-1 for unified logical step accounting!
    root_stmts: List[Stmt] = []

    # Block stack: (kind, node_id, header_info, cur_stmts, then_stmts_if_else, saved_slots)
    cur_body: List[Stmt] = root_stmts
    bstack: List[List] = []
    s_cnt = [0]
    l_cnt = [0]
    if_cnt = [0]

    def fresh_s() -> str:
        s = f"s{s_cnt[0]}"; s_cnt[0] += 1; return s

    for pc, ins in enumerate(cb.instrs):
        op, sub = ins.op, ins.subop

        if op == OP_BINOP_F:
            vn = f"f_{pc}"
            cur_body.append(LetStmt([vn], BinOp(BINOP_NAMES[sub], f_slots[ins.a], f_slots[ins.b])))
            f_slots[ins.dst] = VarRef(vn)

        elif op == OP_UNOP_F:
            vn = f"f_{pc}"
            cur_body.append(LetStmt([vn], UnaryOp(UNOP_NAMES[sub], f_slots[ins.a])))
            f_slots[ins.dst] = VarRef(vn)

        elif op == OP_CMP_B:
            vn = f"b_{pc}"
            cur_body.append(LetStmt([vn], BinOp(CMP_NAMES[sub], f_slots[ins.a], f_slots[ins.b])))
            b_slots[ins.dst] = VarRef(vn)

        elif op == OP_LOGIC_MASK:
            if sub == 0:
                vn = f"b_{pc}"
                cur_body.append(LetStmt([vn], BinOp("&&", b_slots[ins.a], b_slots[ins.b])))
                b_slots[ins.dst] = VarRef(vn)
            elif sub == 1:
                vn = f"b_{pc}"
                cur_body.append(LetStmt([vn], BinOp("||", b_slots[ins.a], b_slots[ins.b])))
                b_slots[ins.dst] = VarRef(vn)
            elif sub == 2:
                vn = f"b_{pc}"
                cur_body.append(LetStmt([vn], UnaryOp("!", b_slots[ins.a])))
                b_slots[ins.dst] = VarRef(vn)
            else:
                vn = f"f_{pc}"
                cur_body.append(LetStmt([vn], MaskExpr(b_slots[ins.a], f_slots[ins.b], f_slots[ins.c])))
                f_slots[ins.dst] = VarRef(vn)

        elif op == OP_RAND_F:
            vn = f"f_{pc}"
            rop = "rand_u01" if sub == 0 else "rand_norm"
            stream_e: Expr = BinOp("+", i_slots[ins.a], NumLit(float(ins.c))) if ins.c != 0 else i_slots[ins.a]
            cur_body.append(LetStmt([vn], RandExpr(rop, seed_expr, stream_e, i_slots[ins.b])))
            f_slots[ins.dst] = VarRef(vn)

        elif op == OP_SAFE_IDX:
            dim_id = (sub >> 2) & 3
            mode = sub & 3
            dsym = bound_names[dim_id]
            vn = f"x_{pc}"
            if mode == 0:
                ex: Expr = SafeIdxExpr("clamp_idx", BinOp("+", i_slots[ins.a], NumLit(float(ins.c))), dsym)
            elif mode == 1:
                ex = SafeIdxExpr("wrap_idx", BinOp("+", i_slots[ins.a], NumLit(float(ins.c))), dsym)
            else:
                st_e: Expr = BinOp("+", i_slots[ins.a], NumLit(float(ins.c))) if ins.c != 0 else i_slots[ins.a]
                ex = RandExpr("rand_idx", seed_expr, st_e, i_slots[ins.b], dsym)
            cur_body.append(LetStmt([vn], ex))
            idx_slots[dim_id][ins.dst] = VarRef(vn)

        elif op == OP_POP_OP:
            pname = layout.slot_param[ins.a].name
            pdim_id = ins.b
            op_name = POP_NAMES[sub]
            if sub in (0, 1):
                vn = f"x_{pc}"
                cur_body.append(LetStmt([vn], PopOpExpr(op_name, pname)))
                idx_slots[pdim_id][ins.dst] = VarRef(vn)
            elif sub == 6:
                vn = f"i_{pc}"
                cur_body.append(LetStmt([vn], PopOpExpr("rank_of", pname, idx_slots[pdim_id][ins.c])))
                i_slots[ins.dst] = VarRef(vn)
            else:
                vn = f"f_{pc}"
                cur_body.append(LetStmt([vn], PopOpExpr(op_name, pname)))
                f_slots[ins.dst] = VarRef(vn)

        elif op == OP_GATHER:
            tname = layout.slot_param[sub].name
            vn = f"f_{pc}"
            if sub in (T_INIT_POP, T_POP):
                cur_body.append(LetStmt([vn], GatherExpr(tname, [idx_slots[BOUND_P][ins.a], idx_slots[BOUND_D][ins.b]])))
            elif sub == T_FIT:
                cur_body.append(LetStmt([vn], GatherExpr(tname, [idx_slots[BOUND_P][ins.a]])))
            elif sub in (T_TRIAL, T_BEST_X):
                cur_body.append(LetStmt([vn], GatherExpr(tname, [idx_slots[BOUND_D][ins.a]])))
            else:
                cur_body.append(LetStmt([vn], IndexExpr(tname, [NumLit(0.0)])))
            f_slots[ins.dst] = VarRef(vn)

        elif op == OP_SCATTER:
            is_add = bool((sub >> 4) & 1)
            tslot = sub & 0x0F
            tname = layout.slot_param[tslot].name
            val_e = f_slots[ins.c]
            if tslot == T_POP:
                idxs = [idx_slots[BOUND_P][ins.a], idx_slots[BOUND_D][ins.b]]
            elif tslot == T_FIT:
                idxs = [idx_slots[BOUND_P][ins.a]]
            elif tslot in (T_TRIAL, T_BEST_X):
                idxs = [idx_slots[BOUND_D][ins.a]]
            else:
                idxs = [NumLit(0.0)]
            cur_body.append(StoreStmt(fresh_s(), tname, idxs, val_e, is_atomic=is_add))

        elif op == OP_ORACLE_EVAL:
            assert layout.oracle_name is not None
            tname = layout.slot_param[sub].name
            vn = f"f_{pc}"
            if sub in (T_POP, T_INIT_POP):
                arg_e: Expr = IndexExpr(tname, [idx_slots[BOUND_P][ins.a], None])
            else:
                arg_e = VarRef(tname)
            cur_body.append(LetStmt([vn], OracleCallExpr(layout.oracle_name, arg_e)))
            f_slots[ins.dst] = VarRef(vn)

        elif op == OP_ENTER_FOR:
            saved = (list(f_slots), list(i_slots), list(b_slots), {k: list(v) for k, v in idx_slots.items()})
            lid = f"l{l_cnt[0]}"; l_cnt[0] += 1
            vname = f"v_{pc}"
            bsym = bound_names[sub]
            child_body: List[Stmt] = []
            bstack.append(["for", lid, (vname, bsym), cur_body, None, saved])
            i_slots[ins.dst] = VarRef(vname)
            if sub in (BOUND_P, BOUND_D):
                idx_slots[sub][ins.a] = VarRef(vname)
            cur_body = child_body

        elif op == OP_ENTER_IF:
            saved = (list(f_slots), list(i_slots), list(b_slots), {k: list(v) for k, v in idx_slots.items()})
            iid = f"if{if_cnt[0]}"; if_cnt[0] += 1
            cond_e = b_slots[ins.a]
            then_body: List[Stmt] = []
            bstack.append(["if", iid, cond_e, cur_body, None, saved])
            cur_body = then_body

        elif op == OP_ELSE:
            top = bstack[-1]
            top[4] = cur_body  # save then_body
            sf, si, sb, sx = top[5]
            f_slots, i_slots, b_slots = list(sf), list(si), list(sb)
            idx_slots = {k: list(v) for k, v in sx.items()}
            cur_body = []

        elif op == OP_END_BLOCK:
            top = bstack.pop()
            kind, nid, hdr, parent_body, saved_then, saved = top
            sf, si, sb, sx = saved
            f_slots, i_slots, b_slots = list(sf), list(si), list(sb)
            idx_slots = {k: list(v) for k, v in sx.items()}
            if kind == "for":
                vname, bsym = hdr
                parent_body.append(ForStmt(nid, vname, bsym, cur_body))
            else:
                if saved_then is None:
                    parent_body.append(IfStmt(nid, hdr, cur_body, []))
                else:
                    parent_body.append(IfStmt(nid, hdr, saved_then, cur_body))
            cur_body = parent_body

        elif op == OP_CAST_CONST:
            if sub == 0:
                vn = f"f_{pc}"
                cur_body.append(LetStmt([vn], UnaryOp("f32", i_slots[ins.a])))
                f_slots[ins.dst] = VarRef(vn)
            elif sub == 1:
                vn = f"i_{pc}"
                cur_body.append(LetStmt([vn], UnaryOp("i32", f_slots[ins.a])))
                i_slots[ins.dst] = VarRef(vn)
            else:
                vn = f"f_{pc}"
                cur_body.append(LetStmt([vn], NumLit(ins.imm_f)))
                f_slots[ins.dst] = VarRef(vn)

        elif op == OP_STORE_OUT:
            tname = layout.slot_param[sub].name
            val_e = f_slots[ins.c]
            idxs = [idx_slots[BOUND_D][ins.a]] if sub == T_OUT_X else [NumLit(0.0)]
            cur_body.append(StoreStmt(fresh_s(), tname, idxs, val_e, is_atomic=False))

    return BeanProgram(
        name=name, inputs=inputs, outputs=outputs, body=root_stmts,
        states=states, oracles=oracles,
    )


def pack_vm_instrs_u32(cb: CompiledBytecode) -> List[int]:
    """Pack `CompiledBytecode` into 4 × uint32_t words per instruction for the CUDA VM.

    Layout per instruction (16 bytes, 16-byte aligned, full 32-bit jump_pc with overflow rejection):
      word0: op (bits 0..7) | subop (8..15) | dst (16..23) | a (24..31)
      word1: b (bits 0..7) | c_signed_i8 (8..15) | reserved (16..31)
      word2: IEEE-754 float32 bit pattern of `imm_f`
      word3: uint32_t `jump_pc` (explicitly validated in [0, min(len(instrs), MAX_VM_JUMP_PC)])
    """
    import struct
    n_instrs = len(cb.instrs)
    if n_instrs > MAX_VM_JUMP_PC:
        raise BeanCompileError(f"Program length {n_instrs} exceeds MAX_VM_JUMP_PC ({MAX_VM_JUMP_PC})")
    words: List[int] = []
    for pc, ins in enumerate(cb.instrs):
        if not (0 <= ins.op <= 255 and 0 <= ins.subop <= 255 and 0 <= ins.dst <= 255 and 0 <= ins.a <= 255 and 0 <= ins.b <= 255):
            raise BeanCompileError(f"VM instruction field out of 8-bit range at pc={pc}: {ins}")
        if not (-128 <= ins.c <= 255):
            raise BeanCompileError(f"VM instruction c field out of range at pc={pc}: {ins.c}")
        if ins.jump_pc < 0 or ins.jump_pc > MAX_VM_JUMP_PC:
            raise BeanCompileError(f"VM jump_pc overflow at pc={pc}: {ins.jump_pc} not in [0, {MAX_VM_JUMP_PC}]")
        if ins.op in (OP_ENTER_FOR, OP_ENTER_IF, OP_ELSE, OP_END_BLOCK) and ins.jump_pc > n_instrs:
            raise BeanCompileError(
                f"VM jump_pc out of bounds at pc={pc} (op={ins.op}): jump_pc={ins.jump_pc} > prog_len={n_instrs}"
            )
        w0 = (ins.op & 0xFF) | ((ins.subop & 0xFF) << 8) | ((ins.dst & 0xFF) << 16) | ((ins.a & 0xFF) << 24)
        w1 = (ins.b & 0xFF) | ((ins.c & 0xFF) << 8)
        w2 = struct.unpack("<I", struct.pack("<f", float(ins.imm_f)))[0]
        w3 = int(ins.jump_pc)
        words.extend([w0, w1, w2, w3])
    return words


@dataclass(frozen=True)
class NeutralityAudit:
    """Empirical per-byte syntactic and (optional) semantic neutrality report for a genome."""

    total_bytes: int
    syntactically_active_bytes: int
    syntactically_neutral_bytes: int
    syntactic_neutrality_rate: float
    syntactically_neutral_positions: Tuple[int, ...]
    semantically_active_bytes: Optional[int] = None
    semantically_neutral_bytes: Optional[int] = None
    semantic_neutrality_rate: Optional[float] = None
    semantically_neutral_positions: Optional[Tuple[int, ...]] = None


def audit_genome_neutrality(
    genes: Sequence[int],
    sig_inputs: List[Param],
    sig_outputs: List[Param],
    sig_states: List[Param],
    sig_oracles: List[OracleDecl],
    eval_fn: Optional[Callable[[List[int]], Any]] = None,
    deltas: Sequence[int] = (1, 2, 3, 7, 16, 64, 128),
) -> NeutralityAudit:
    """Measure per-byte syntactic and (optional) semantic neutrality across all positions in `genes`.

    A byte position `i` is:
      - *syntactically neutral* if none of the additive probes `((genes[i] + d) & 0xFF)` alters
        the decoded `BeanProgram` AST (e.g. unused operand bytes on `OP_ENTER_FOR`, `OP_END_BLOCK`,
        or selectors modulo-wrapped to a singleton set).
      - *semantically neutral* (when `eval_fn` is provided) if none of the probes alters the
        observable output returned by `eval_fn(mut_genes)` (captures dead SSA registers / introns).
    """
    raw = [int(x) & 0xFF for x in genes]
    n = len(raw)
    if n == 0:
        return NeutralityAudit(
            total_bytes=0,
            syntactically_active_bytes=0,
            syntactically_neutral_bytes=0,
            syntactic_neutrality_rate=0.0,
            syntactically_neutral_positions=(),
            semantically_active_bytes=0 if eval_fn is not None else None,
            semantically_neutral_bytes=0 if eval_fn is not None else None,
            semantic_neutrality_rate=0.0 if eval_fn is not None else None,
            semantically_neutral_positions=() if eval_fn is not None else None,
        )

    base_prog = bytecode_to_bean_program("audit", sig_inputs, sig_outputs, sig_states, sig_oracles, raw)
    base_val = eval_fn(list(raw)) if eval_fn is not None else None

    syn_neutral: List[int] = []
    sem_neutral: List[int] = []

    for i in range(n):
        orig = raw[i]
        syn_changed = False
        sem_changed = False
        mut = list(raw)
        for d in deltas:
            cand_b = (orig + d) & 0xFF
            if cand_b == orig:
                continue
            mut[i] = cand_b
            mp = bytecode_to_bean_program("audit", sig_inputs, sig_outputs, sig_states, sig_oracles, mut)
            if mp != base_prog:
                syn_changed = True
                if eval_fn is not None:
                    if eval_fn(list(mut)) != base_val:
                        sem_changed = True
                        break
                else:
                    break
        if not syn_changed:
            syn_neutral.append(i)
            if eval_fn is not None:
                sem_neutral.append(i)
        elif eval_fn is not None and not sem_changed:
            sem_neutral.append(i)

    syn_n = len(syn_neutral)
    syn_a = n - syn_n
    if eval_fn is not None:
        sem_n = len(sem_neutral)
        sem_a = n - sem_n
        return NeutralityAudit(
            total_bytes=n,
            syntactically_active_bytes=syn_a,
            syntactically_neutral_bytes=syn_n,
            syntactic_neutrality_rate=syn_n / float(n),
            syntactically_neutral_positions=tuple(syn_neutral),
            semantically_active_bytes=sem_a,
            semantically_neutral_bytes=sem_n,
            semantic_neutrality_rate=sem_n / float(n),
            semantically_neutral_positions=tuple(sem_neutral),
        )
    return NeutralityAudit(
        total_bytes=n,
        syntactically_active_bytes=syn_a,
        syntactically_neutral_bytes=syn_n,
        syntactic_neutrality_rate=syn_n / float(n),
        syntactically_neutral_positions=tuple(syn_neutral),
    )
