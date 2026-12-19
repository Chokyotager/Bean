"""Strict static type, shape, capability, and semantic validator for Bean ASTs.

Enforces immutable mathematical and numerical contracts BEFORE lowering:
  - Inputs are strictly read-only; outputs are strictly write-only / atomic-accum.
  - All tensor ranks, index expressions, and contraction inner dimensions match.
  - Only explicitly supported scalar ops, monoids, and combinators are accepted;
    anything unsupported fails fast with a clear `BeanCompileError`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from bean_ast import (
    BeanCompileError, BeanProgram, BinOp, ContractExpr, Expr, IndexExpr,
    LetStmt, MaskExpr, NumLit, Param, ParStmt, Stmt, StoreStmt,
    TileFoldExpr, TupleExpr, UnaryOp, VarRef,
)

SUPPORTED_DTYPES = {"f32", "f16", "bf16", "i32"}
FLOAT_DTYPES = {"f32", "f16", "bf16"}
SUPPORTED_UNARY_OPS = {
    "-", "exp", "log", "sqrt", "rsqrt", "tanh", "abs", "erf", "sin", "cos",
    "f32", "f16", "bf16", "lift_lse",
}
SUPPORTED_BIN_OPS = {"+", "-", "*", "/", "==", "!=", "<", "<=", ">", ">=", "max", "min"}


def _is_int_type(t: str) -> bool:
    return t == "i32" or t.startswith("idx:")


def _is_float_type(t: str) -> bool:
    return t in FLOAT_DTYPES


def _is_numeric_type(t: str) -> bool:
    return _is_float_type(t) or _is_int_type(t)


@dataclass(frozen=True)
class MonoidInfo:
    name: str                   # 'Sum', 'Max', 'OnlineLSE', 'OnlineSoftmax(D)', 'SumVec(D)', 'Product(...)'
    components: Tuple[str, ...] # e.g. ('OnlineLSE', 'Sum') or ('OnlineSoftmax',) or ('SumVec',)
    state_arity: int            # Sum->1, Max->1, OnlineLSE->2, OnlineSoftmax->3, SumVec->1, Product->sum
    input_arity: int            # number of tuple inputs in fold result
    vec_dim: Optional[str] = None


def parse_monoid_info(monoid: str) -> MonoidInfo:
    m = monoid.strip()
    if m == "Sum":
        return MonoidInfo("Sum", ("Sum",), state_arity=1, input_arity=1)
    if m == "Max":
        return MonoidInfo("Max", ("Max",), state_arity=1, input_arity=1)
    if m == "OnlineLSE":
        return MonoidInfo("OnlineLSE", ("OnlineLSE",), state_arity=2, input_arity=1)
    if m.startswith("OnlineSoftmax(") and m.endswith(")"):
        vdim = m[len("OnlineSoftmax("):-1].strip()
        if not vdim:
            raise BeanCompileError(f"OnlineSoftmax requires a vector dimension, got {monoid!r}")
        return MonoidInfo(f"OnlineSoftmax({vdim})", ("OnlineSoftmax",), state_arity=3, input_arity=2, vec_dim=vdim)
    if m.startswith("SumVec(") and m.endswith(")"):
        vdim = m[len("SumVec("):-1].strip()
        if not vdim:
            raise BeanCompileError(f"SumVec requires a vector dimension, got {monoid!r}")
        return MonoidInfo(f"SumVec({vdim})", ("SumVec",), state_arity=1, input_arity=1, vec_dim=vdim)
    if m.startswith("Product(") and m.endswith(")"):
        inner = m[len("Product("):-1]
        parts = [p.strip() for p in inner.split(",")]
        if len(parts) != 2:
            raise BeanCompileError(f"Product monoid requires 2 arguments, got {monoid!r}")
        m1 = parse_monoid_info(parts[0])
        m2 = parse_monoid_info(parts[1])
        if m1.vec_dim is not None or m2.vec_dim is not None:
            raise BeanCompileError(f"Vector monoids inside Product() are not supported: {monoid!r}")
        return MonoidInfo(
            f"Product({m1.name}, {m2.name})",
            m1.components + m2.components,
            state_arity=m1.state_arity + m2.state_arity,
            input_arity=m1.input_arity + m2.input_arity,
        )
    raise BeanCompileError(f"Unsupported monoid {monoid!r}")


@dataclass
class ContractInfo:
    node_id: str
    lhs_tensor: str
    lhs_row_expr: Expr
    rhs_tensor: str
    rhs_row_expr: Expr
    k_dim: str
    rhs_transposed: bool


@dataclass
class TypedProgram:
    program: BeanProgram
    input_map: Dict[str, Param]
    output_map: Dict[str, Param]
    dims: List[str]
    contracts: Dict[str, ContractInfo] = field(default_factory=dict)
    monoids: Dict[str, MonoidInfo] = field(default_factory=dict)


def typecheck_program(prog: BeanProgram) -> TypedProgram:
    if not prog.outputs:
        raise BeanCompileError(f"Program {prog.name!r} must declare at least one output tensor")

    in_map: Dict[str, Param] = {}
    out_map: Dict[str, Param] = {}
    for p in prog.inputs:
        if p.dtype not in SUPPORTED_DTYPES:
            raise BeanCompileError(f"Unsupported input dtype {p.dtype!r} on {p.name!r}")
        if p.name in in_map:
            raise BeanCompileError(f"Duplicate input parameter {p.name!r}")
        in_map[p.name] = p
    for p in prog.outputs:
        if p.dtype not in SUPPORTED_DTYPES:
            raise BeanCompileError(f"Unsupported output dtype {p.dtype!r} on {p.name!r}")
        if not p.shape:
            raise BeanCompileError(f"Output {p.name!r} must be a tensor, not a scalar")
        if p.name in in_map or p.name in out_map:
            raise BeanCompileError(f"Duplicate parameter {p.name!r}")
        out_map[p.name] = p

    dims = prog.dim_symbols()
    dim_set = set(dims)
    contracts: Dict[str, ContractInfo] = {}
    monoids: Dict[str, MonoidInfo] = {}
    written_outputs: Set[str] = set()

    # env maps var_name -> dtype ('f32' | 'i32' | 'idx:<Dim>' | 'vec:<Dim>' | 'bool' | 'lse_item' | 'tuple:N')
    base_env: Dict[str, str] = {}
    for p in prog.inputs:
        if not p.shape:
            base_env[p.name] = "f32" if p.dtype in FLOAT_DTYPES else p.dtype
    for d in dims:
        base_env[d] = "i32"

    def check_dim_index(
        idx_expr: Expr, expected_dim: str, tensor_name: str, axis: int, env: Dict[str, str]
    ) -> None:
        if expected_dim.isdigit():
            lim = int(expected_dim)
            if isinstance(idx_expr, NumLit) and idx_expr.value == int(idx_expr.value):
                ival = int(idx_expr.value)
                if 0 <= ival < lim:
                    return
                raise BeanCompileError(
                    f"Static index out of bounds on {tensor_name}[axis {axis}]: {ival} not in [0, {lim})"
                )
            raise BeanCompileError(
                f"Static dimension {expected_dim} on {tensor_name}[axis {axis}] requires an integer literal in [0, {lim})"
            )
        idx_t = check_expr(idx_expr, env, allow_fold=False)
        expected_t = f"idx:{expected_dim}"
        if idx_t != expected_t:
            raise BeanCompileError(
                f"Index dimension mismatch on {tensor_name}[axis {axis}]: "
                f"expected index over dimension {expected_dim!r} ({expected_t}), got {idx_t!r}"
            )

    def check_expr(e: Expr, env: Dict[str, str], allow_fold: bool) -> str:
        if isinstance(e, NumLit):
            return "f32"
        if isinstance(e, VarRef):
            if e.name in out_map:
                raise BeanCompileError(f"Capability violation: cannot read write-only output {e.name!r}")
            if e.name not in env:
                raise BeanCompileError(f"Undefined variable {e.name!r}")
            return env[e.name]
        if isinstance(e, IndexExpr):
            # Indexing a local vector accumulator (e.g. O_vec[d] from OnlineSoftmax(D) / SumVec(D))
            if e.tensor in env and env[e.tensor].startswith("vec:"):
                vdim = env[e.tensor][4:]
                if e.transposed:
                    raise BeanCompileError(f"Cannot transpose vector accumulator {e.tensor!r}")
                if len(e.indices) != 1 or e.indices[0] is None:
                    raise BeanCompileError(f"Vector accumulator {e.tensor!r} requires 1 scalar index over {vdim!r}")
                check_dim_index(e.indices[0], vdim, e.tensor, 0, env)
                return "f32"
            if e.tensor in out_map:
                raise BeanCompileError(f"Capability violation: cannot read write-only output {e.tensor!r}")
            if e.tensor not in in_map:
                raise BeanCompileError(f"Unknown input tensor {e.tensor!r}")
            param = in_map[e.tensor]
            if not param.shape:
                raise BeanCompileError(f"Cannot index scalar parameter {e.tensor!r}")
            if len(e.indices) != len(param.shape):
                raise BeanCompileError(
                    f"Rank mismatch indexing {e.tensor!r}: expected {len(param.shape)} indices, got {len(e.indices)}"
                )
            if e.transposed:
                raise BeanCompileError(f"Transpose `^T` on {e.tensor!r} is only valid inside contract()")
            # Allow trailing row slice `T[i0, ..., :]` as a `vec:<last_dim>` value!
            if e.indices[-1] is None and len(e.indices) >= 2 and all(ix is not None for ix in e.indices[:-1]):
                if param.dtype not in FLOAT_DTYPES:
                    raise BeanCompileError(f"Row slice `:` requires float tensor, got {param.dtype}")
                for axis, (idx, expected_dim) in enumerate(zip(e.indices[:-1], param.shape[:-1])):
                    assert idx is not None
                    check_dim_index(idx, expected_dim, e.tensor, axis, env)
                return f"vec:{param.shape[-1]}"
            if any(idx is None for idx in e.indices):
                raise BeanCompileError(
                    f"Slice `:` on {e.tensor!r} is only valid on the last axis or inside contract()"
                )
            for axis, (idx, expected_dim) in enumerate(zip(e.indices, param.shape)):
                assert idx is not None
                check_dim_index(idx, expected_dim, e.tensor, axis, env)
            return "f32" if param.dtype in FLOAT_DTYPES else param.dtype
        if isinstance(e, UnaryOp):
            if e.op not in SUPPORTED_UNARY_OPS:
                raise BeanCompileError(f"Unsupported unary operator {e.op!r}")
            arg_t = check_expr(e.arg, env, allow_fold=False)
            if e.op == "lift_lse":
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"lift_lse() expects scalar numeric arg, got {arg_t}")
                return "lse_item"
            if e.op in ("f32", "f16", "bf16"):
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"{e.op}() expects numeric arg, got {arg_t}")
                return "f32"
            if not _is_numeric_type(arg_t):
                raise BeanCompileError(f"Unary op {e.op!r} expects numeric arg, got {arg_t}")
            return "f32"
        if isinstance(e, BinOp):
            if e.op not in SUPPORTED_BIN_OPS:
                raise BeanCompileError(f"Unsupported binary operator {e.op!r}")
            lt = check_expr(e.lhs, env, allow_fold=False)
            rt = check_expr(e.rhs, env, allow_fold=False)
            # Vector scaling & elementwise vector arithmetic (e.g., `p * W[v, :]`, `v1 + v2`)
            if lt.startswith("vec:") or rt.startswith("vec:"):
                if e.op == "*" and lt.startswith("vec:") and _is_numeric_type(rt):
                    return lt
                if e.op == "*" and _is_numeric_type(lt) and rt.startswith("vec:"):
                    return rt
                if e.op == "/" and lt.startswith("vec:") and _is_numeric_type(rt):
                    return lt
                if e.op in ("+", "-") and lt == rt and lt.startswith("vec:"):
                    return lt
                raise BeanCompileError(f"Invalid vector binary op {e.op!r} on ({lt}, {rt})")
            if not _is_numeric_type(lt) or not _is_numeric_type(rt):
                raise BeanCompileError(f"Binary op {e.op!r} requires numeric operands, got ({lt}, {rt})")
            if e.op in ("==", "!=", "<", "<=", ">", ">="):
                return "bool"
            return "f32"
        if isinstance(e, MaskExpr):
            ct = check_expr(e.cond, env, allow_fold=False)
            if ct != "bool":
                raise BeanCompileError(f"mask() condition must be boolean comparison, got {ct}")
            tt = check_expr(e.true_val, env, allow_fold=False)
            ft = check_expr(e.false_val, env, allow_fold=False)
            if tt != ft:
                raise BeanCompileError(f"mask() branch type mismatch: {tt} vs {ft}")
            return tt
        if isinstance(e, ContractExpr):
            if not isinstance(e.lhs, IndexExpr) or not isinstance(e.rhs, IndexExpr):
                raise BeanCompileError("contract() arguments must be indexed 2D tensor slices A[i, :], B[j, :]^T")
            for side, idx_e in (("lhs", e.lhs), ("rhs", e.rhs)):
                if idx_e.tensor in out_map:
                    raise BeanCompileError(f"Capability violation: cannot read output {idx_e.tensor!r} in contract()")
                if idx_e.tensor not in in_map:
                    raise BeanCompileError(f"Unknown tensor {idx_e.tensor!r} in contract() {side}")
                tp = in_map[idx_e.tensor]
                if tp.dtype not in FLOAT_DTYPES:
                    raise BeanCompileError(f"contract() {side} tensor {idx_e.tensor!r} must be float, got {tp.dtype}")
                if len(tp.shape) != 2 or len(idx_e.indices) != 2:
                    raise BeanCompileError(f"contract() {side} tensor {idx_e.tensor!r} must be 2D [M, K]")
                if idx_e.indices[0] is None or idx_e.indices[1] is not None:
                    raise BeanCompileError(f"contract() {side} must slice inner dim: {idx_e.tensor}[row, :]")
                check_dim_index(idx_e.indices[0], tp.shape[0], idx_e.tensor, 0, env)
            if in_map[e.lhs.tensor].dtype != in_map[e.rhs.tensor].dtype:
                raise BeanCompileError(
                    f"contract() operand dtype mismatch: {e.lhs.tensor}:{in_map[e.lhs.tensor].dtype} vs "
                    f"{e.rhs.tensor}:{in_map[e.rhs.tensor].dtype}"
                )
            lhs_k = in_map[e.lhs.tensor].shape[1]
            rhs_k = in_map[e.rhs.tensor].shape[1]
            if lhs_k != rhs_k:
                raise BeanCompileError(
                    f"contract() inner dimension mismatch: {e.lhs.tensor} has K={lhs_k}, {e.rhs.tensor} has K={rhs_k}"
                )
            assert e.lhs.indices[0] is not None and e.rhs.indices[0] is not None
            contracts[e.node_id] = ContractInfo(
                node_id=e.node_id,
                lhs_tensor=e.lhs.tensor,
                lhs_row_expr=e.lhs.indices[0],
                rhs_tensor=e.rhs.tensor,
                rhs_row_expr=e.rhs.indices[0],
                k_dim=lhs_k,
                rhs_transposed=e.rhs.transposed,
            )
            return "f32"
        if isinstance(e, TupleExpr):
            ts = [check_expr(el, env, allow_fold=False) for el in e.elems]
            return "tuple:" + ",".join(ts)
        if isinstance(e, TileFoldExpr):
            if not allow_fold:
                raise BeanCompileError("tile_fold must appear directly as the RHS of a let-binding")
            if e.bound not in dim_set:
                raise BeanCompileError(f"tile_fold bound {e.bound!r} is not a declared tensor dimension")
            minfo = parse_monoid_info(e.monoid)
            if minfo.vec_dim is not None and minfo.vec_dim not in dim_set:
                raise BeanCompileError(f"Vector monoid dimension {minfo.vec_dim!r} is not a declared tensor dimension")
            monoids[e.node_id] = minfo
            fenv = dict(env)
            fenv[e.var] = f"idx:{e.bound}"
            for st in e.body_stmts:
                if not isinstance(st, LetStmt):
                    raise BeanCompileError("Only let-bindings are permitted inside tile_fold body")
                check_stmt(st, fenv, depth=99)
            rt = check_expr(e.result, fenv, allow_fold=False)
            if minfo.components == ("OnlineSoftmax",):
                expected_vec = f"vec:{minfo.vec_dim}"
                if rt != f"tuple:lse_item,{expected_vec}":
                    raise BeanCompileError(
                        f"{minfo.name} tile_fold result must be (lift_lse(score), {expected_vec}), got {rt}"
                    )
                return f"monoid_vec:3:{minfo.vec_dim}"
            if minfo.components == ("SumVec",):
                expected_vec = f"vec:{minfo.vec_dim}"
                if rt != expected_vec:
                    raise BeanCompileError(f"{minfo.name} tile_fold result must be {expected_vec}, got {rt}")
                return f"monoid_vec:1:{minfo.vec_dim}"
            if minfo.input_arity == 1:
                if minfo.components[0] == "OnlineLSE" and rt != "lse_item":
                    raise BeanCompileError("OnlineLSE tile_fold result must be lift_lse(...)")
                if minfo.components[0] in ("Sum", "Max") and not _is_numeric_type(rt):
                    raise BeanCompileError(f"{minfo.name} tile_fold result must be numeric, got {rt}")
            else:
                if not rt.startswith("tuple:"):
                    raise BeanCompileError(f"{minfo.name} expects a {minfo.input_arity}-tuple result, got {rt}")
                parts = rt[len("tuple:"):].split(",")
                if len(parts) != minfo.input_arity:
                    raise BeanCompileError(f"{minfo.name} tuple arity mismatch: expected {minfo.input_arity}, got {len(parts)}")
                for comp, pt in zip(minfo.components, parts):
                    if comp == "OnlineLSE" and pt != "lse_item":
                        raise BeanCompileError("Product OnlineLSE component must be lift_lse(...)")
                    if comp in ("Sum", "Max") and not _is_numeric_type(pt):
                        raise BeanCompileError(f"Product {comp} component must be numeric, got {pt}")
            return f"monoid:{minfo.state_arity}"
        raise BeanCompileError(f"Unsupported expression node {type(e).__name__}")

    def check_stmt(st: Stmt, env: Dict[str, str], depth: int) -> None:
        if isinstance(st, ParStmt):
            if st.bound not in dim_set:
                raise BeanCompileError(f"par bound {st.bound!r} is not a declared tensor dimension")
            penv = dict(env)
            penv[st.var] = f"idx:{st.bound}"
            for sub in st.body:
                check_stmt(sub, penv, depth + 1)
            return
        if isinstance(st, LetStmt):
            rhs_t = check_expr(st.rhs, env, allow_fold=True)
            if rhs_t.startswith("monoid_vec:"):
                _, ar_s, vdim = rhs_t.split(":", 2)
                arity = int(ar_s)
                if len(st.targets) != arity:
                    raise BeanCompileError(
                        f"Vector tile_fold monoid state arity mismatch: expected {arity} targets, got {len(st.targets)}"
                    )
                for i_t, tgt in enumerate(st.targets):
                    env[tgt] = f"vec:{vdim}" if (i_t == arity - 1) else "f32"
            elif rhs_t.startswith("monoid:"):
                arity = int(rhs_t.split(":", 1)[1])
                if len(st.targets) != arity:
                    raise BeanCompileError(
                        f"tile_fold monoid state arity mismatch: expected {arity} targets, got {len(st.targets)}"
                    )
                for tgt in st.targets:
                    env[tgt] = "f32"
            else:
                if len(st.targets) != 1:
                    raise BeanCompileError(f"Expected 1 let target for scalar RHS, got {len(st.targets)}")
                env[st.targets[0]] = rhs_t
            return
        if isinstance(st, StoreStmt):
            if st.target in in_map:
                raise BeanCompileError(f"Capability violation: cannot write to read-only input {st.target!r}")
            if st.target not in out_map:
                raise BeanCompileError(f"Unknown output tensor {st.target!r}")
            op = out_map[st.target]
            if len(st.indices) != len(op.shape):
                raise BeanCompileError(
                    f"Rank mismatch storing {st.target!r}: expected {len(op.shape)} indices, got {len(st.indices)}"
                )
            for axis, (idx, expected_dim) in enumerate(zip(st.indices, op.shape)):
                check_dim_index(idx, expected_dim, st.target, axis, env)
            vt = check_expr(st.rhs, env, allow_fold=False)
            if not _is_numeric_type(vt):
                raise BeanCompileError(f"Store RHS for {st.target!r} must be numeric, got {vt}")
            written_outputs.add(st.target)
            return
        raise BeanCompileError(f"Unsupported statement node {type(st).__name__}")

    if not prog.body:
        raise BeanCompileError(f"Program {prog.name!r} has an empty body")
    for st in prog.body:
        check_stmt(st, dict(base_env), depth=0)

    missing = set(out_map.keys()) - written_outputs
    if missing:
        raise BeanCompileError(f"Output tensor(s) never written: {sorted(missing)}")

    return TypedProgram(
        program=prog,
        input_map=in_map,
        output_map=out_map,
        dims=dims,
        contracts=contracts,
        monoids=monoids,
    )


def check_signature_match(cand_tp: TypedProgram, spec_tp: TypedProgram) -> Optional[str]:
    """Verify candidate program signature matches frozen task spec (inputs, outputs, dtypes, shapes)."""
    c_in, s_in = cand_tp.program.inputs, spec_tp.program.inputs
    c_out, s_out = cand_tp.program.outputs, spec_tp.program.outputs
    if len(c_in) != len(s_in):
        return f"input arity mismatch: candidate has {len(c_in)}, spec has {len(s_in)}"
    for cp, sp in zip(c_in, s_in):
        if (cp.name, cp.dtype, cp.shape) != (sp.name, sp.dtype, sp.shape):
            return f"input mismatch: candidate {cp.name}:{cp.dtype}{cp.shape} != spec {sp.name}:{sp.dtype}{sp.shape}"
    if len(c_out) != len(s_out):
        return f"output arity mismatch: candidate has {len(c_out)}, spec has {len(s_out)}"
    for cp, sp in zip(c_out, s_out):
        if (cp.name, cp.dtype, cp.shape) != (sp.name, sp.dtype, sp.shape):
            return f"output mismatch: candidate {cp.name}:{cp.dtype}{cp.shape} != spec {sp.name}:{sp.dtype}{sp.shape}"
    return None
