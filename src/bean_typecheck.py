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
    BeanCompileError, BeanProgram, BinOp, ContractExpr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    OracleDecl, Param, ParStmt, PopOpExpr, RandExpr, SafeIdxExpr, Stmt,
    StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef,
)

SUPPORTED_DTYPES = {"f32", "f16", "bf16", "i32"}
FLOAT_DTYPES = {"f32", "f16", "bf16"}
SUPPORTED_UNARY_OPS = {
    "-", "!", "exp", "log", "sqrt", "rsqrt", "tanh", "abs", "erf", "sin", "cos",
    "f32", "f16", "bf16", "i32", "lift_lse",
}
SUPPORTED_BIN_OPS = {
    "+", "-", "*", "/", "floordiv", "mod",
    "==", "!=", "<", "<=", ">", ">=", "&&", "||", "max", "min",
}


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
    lhs_prefix_exprs: List[Expr]
    rhs_tensor: str
    rhs_prefix_exprs: List[Expr]
    k_dim: str
    rhs_transposed: bool

    @property
    def lhs_row_expr(self) -> Expr:
        return self.lhs_prefix_exprs[-1]

    @property
    def rhs_row_expr(self) -> Expr:
        return self.rhs_prefix_exprs[-1]

    @property
    def lhs_rank(self) -> int:
        return len(self.lhs_prefix_exprs) + 1

    @property
    def rhs_rank(self) -> int:
        return len(self.rhs_prefix_exprs) + 1


@dataclass
class TypedProgram:
    program: BeanProgram
    input_map: Dict[str, Param]
    output_map: Dict[str, Param]
    dims: List[str]
    contracts: Dict[str, ContractInfo] = field(default_factory=dict)
    monoids: Dict[str, MonoidInfo] = field(default_factory=dict)
    state_map: Dict[str, Param] = field(default_factory=dict)
    oracle_map: Dict[str, OracleDecl] = field(default_factory=dict)


def typecheck_program(prog: BeanProgram) -> TypedProgram:
    if not prog.outputs:
        raise BeanCompileError(f"Program {prog.name!r} must declare at least one output tensor")

    in_map: Dict[str, Param] = {}
    state_map: Dict[str, Param] = {}
    out_map: Dict[str, Param] = {}
    oracle_map: Dict[str, OracleDecl] = {}

    for p in prog.inputs:
        if p.dtype not in SUPPORTED_DTYPES:
            raise BeanCompileError(f"Unsupported input dtype {p.dtype!r} on {p.name!r}")
        if p.name in in_map:
            raise BeanCompileError(f"Duplicate input parameter {p.name!r}")
        in_map[p.name] = p
    for p in prog.states:
        if p.dtype not in SUPPORTED_DTYPES:
            raise BeanCompileError(f"Unsupported state dtype {p.dtype!r} on {p.name!r}")
        if not p.shape:
            raise BeanCompileError(f"State {p.name!r} must be a typed tensor (e.g. f32[1] for scalar state)")
        if p.name in in_map or p.name in state_map:
            raise BeanCompileError(f"Duplicate parameter {p.name!r}")
        state_map[p.name] = p
    for p in prog.outputs:
        if p.dtype not in SUPPORTED_DTYPES:
            raise BeanCompileError(f"Unsupported output dtype {p.dtype!r} on {p.name!r}")
        if not p.shape:
            raise BeanCompileError(f"Output {p.name!r} must be a tensor, not a scalar")
        if p.name in in_map or p.name in state_map or p.name in out_map:
            raise BeanCompileError(f"Duplicate parameter {p.name!r}")
        out_map[p.name] = p

    dims = prog.dim_symbols()
    dim_set = set(dims)
    scalar_i32_inputs = {p.name for p in prog.inputs if not p.shape and p.dtype == "i32"}

    for o in prog.oracles:
        if o.arg_dtype not in FLOAT_DTYPES or o.ret_dtype != "f32":
            raise BeanCompileError(f"Oracle {o.name!r} must have float vector arg and f32 return")
        if o.name in oracle_map or o.name in in_map or o.name in state_map or o.name in out_map:
            raise BeanCompileError(f"Duplicate oracle name {o.name!r}")
        if not o.arg_dim.isdigit() and o.arg_dim not in dim_set:
            raise BeanCompileError(f"Oracle {o.name!r} arg dim {o.arg_dim!r} is undeclared")
        oracle_map[o.name] = o

    read_map: Dict[str, Param] = {**in_map, **state_map}
    write_map: Dict[str, Param] = {**out_map, **state_map}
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
            if e.name in read_map and len(read_map[e.name].shape) == 1 and read_map[e.name].dtype in FLOAT_DTYPES:
                return f"vec:{read_map[e.name].shape[0]}"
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
            if e.tensor not in read_map:
                raise BeanCompileError(f"Unknown input/state tensor {e.tensor!r}")
            param = read_map[e.tensor]
            if not param.shape:
                raise BeanCompileError(f"Cannot index scalar parameter {e.tensor!r}")
            if len(e.indices) != len(param.shape):
                raise BeanCompileError(
                    f"Rank mismatch indexing {e.tensor!r}: expected {len(param.shape)} indices, got {len(e.indices)}"
                )
            if e.transposed:
                raise BeanCompileError(f"Transpose `^T` on {e.tensor!r} is only valid inside contract()")
            # Allow trailing row slice `T[i0, ..., :]` as a `vec:<last_dim>` value (including 1D `T[:]`)!
            if e.indices[-1] is None and all(ix is not None for ix in e.indices[:-1]):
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
        if isinstance(e, GatherExpr):
            if e.tensor in out_map:
                raise BeanCompileError(f"Capability violation: cannot gather from write-only output {e.tensor!r}")
            if e.tensor not in read_map:
                raise BeanCompileError(f"Unknown tensor {e.tensor!r} in gather()")
            param = read_map[e.tensor]
            if len(e.indices) != len(param.shape):
                raise BeanCompileError(
                    f"Rank mismatch in gather({e.tensor}): expected {len(param.shape)} indices, got {len(e.indices)}"
                )
            for axis, (idx, expected_dim) in enumerate(zip(e.indices, param.shape)):
                check_dim_index(idx, expected_dim, e.tensor, axis, env)
            return "f32" if param.dtype in FLOAT_DTYPES else param.dtype
        if isinstance(e, RandExpr):
            for sub in (e.seed, e.stream, e.step):
                st_t = check_expr(sub, env, allow_fold=False)
                if not _is_numeric_type(st_t):
                    raise BeanCompileError(f"{e.op}() args must be numeric, got {st_t}")
            if e.op == "rand_idx":
                assert e.bound_dim is not None
                if e.bound_dim not in dim_set:
                    raise BeanCompileError(f"rand_idx() target dim {e.bound_dim!r} is not a declared tensor dimension")
                return f"idx:{e.bound_dim}"
            return "f32"
        if isinstance(e, SafeIdxExpr):
            et = check_expr(e.expr, env, allow_fold=False)
            if not _is_numeric_type(et):
                raise BeanCompileError(f"{e.op}() arg must be numeric, got {et}")
            if e.bound_dim not in dim_set:
                raise BeanCompileError(f"{e.op}() target dim {e.bound_dim!r} is not a declared tensor dimension")
            return f"idx:{e.bound_dim}"
        if isinstance(e, PopOpExpr):
            if e.tensor in out_map:
                raise BeanCompileError(f"Capability violation: cannot run {e.op}() on write-only output {e.tensor!r}")
            if e.tensor not in read_map:
                raise BeanCompileError(f"Unknown tensor {e.tensor!r} in {e.op}()")
            param = read_map[e.tensor]
            if len(param.shape) != 1 or param.dtype not in FLOAT_DTYPES:
                raise BeanCompileError(f"{e.op}() requires a 1D float tensor, got {e.tensor}:{param.dtype}{param.shape}")
            pdim = param.shape[0]
            if e.op in ("argmin", "argmax"):
                return f"idx:{pdim}"
            if e.op == "rank_of":
                assert e.arg is not None
                check_dim_index(e.arg, pdim, e.tensor, 0, env)
                return "i32"
            return "f32"
        if isinstance(e, OracleCallExpr):
            if e.oracle not in oracle_map:
                raise BeanCompileError(f"Undeclared external oracle {e.oracle!r}")
            odecl = oracle_map[e.oracle]
            at = check_expr(e.arg, env, allow_fold=False)
            expected = f"vec:{odecl.arg_dim}"
            if at != expected:
                raise BeanCompileError(f"Oracle {e.oracle}() expects read-only {expected}, got {at}")
            return "f32"
        if isinstance(e, UnaryOp):
            if e.op not in SUPPORTED_UNARY_OPS:
                raise BeanCompileError(f"Unsupported unary operator {e.op!r}")
            arg_t = check_expr(e.arg, env, allow_fold=False)
            if e.op == "!":
                if arg_t != "bool":
                    raise BeanCompileError(f"Logical `!` expects bool arg, got {arg_t}")
                return "bool"
            if e.op == "lift_lse":
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"lift_lse() expects scalar numeric arg, got {arg_t}")
                return "lse_item"
            if e.op == "i32":
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"i32() expects numeric arg, got {arg_t}")
                return "i32"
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
            if e.op in ("&&", "||"):
                if lt != "bool" or rt != "bool":
                    raise BeanCompileError(f"Logical op {e.op!r} requires bool operands, got ({lt}, {rt})")
                return "bool"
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
            if e.op == "floordiv":
                # Dimension-safe integer floor division:
                # 0 <= idx:D < D and positive integer literal k >= 1 ==> 0 <= floordiv(idx:D, k) < D
                if (
                    lt.startswith("idx:")
                    and isinstance(e.rhs, NumLit)
                    and e.rhs.value == int(e.rhs.value)
                    and int(e.rhs.value) >= 1
                ):
                    return lt
                return "i32"
            if e.op == "mod":
                # Dimension-safe Euclidean modulo: for any runtime dim D > 0, 0 <= mod(x, D) < D
                if isinstance(e.rhs, VarRef) and e.rhs.name in dim_set:
                    return f"idx:{e.rhs.name}"
                return "i32"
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
                raise BeanCompileError("contract() arguments must be indexed tensor slices A[..., :], B[..., :]^T")
            for side, idx_e in (("lhs", e.lhs), ("rhs", e.rhs)):
                if idx_e.tensor in out_map:
                    raise BeanCompileError(f"Capability violation: cannot read output {idx_e.tensor!r} in contract()")
                if idx_e.tensor not in in_map:
                    raise BeanCompileError(f"Unknown tensor {idx_e.tensor!r} in contract() {side}")
                tp = in_map[idx_e.tensor]
                if tp.dtype not in FLOAT_DTYPES:
                    raise BeanCompileError(f"contract() {side} tensor {idx_e.tensor!r} must be float, got {tp.dtype}")
                if len(tp.shape) < 2 or len(idx_e.indices) != len(tp.shape):
                    raise BeanCompileError(
                        f"contract() {side} tensor {idx_e.tensor!r} must have rank >= 2 and {len(tp.shape)} indices, "
                        f"got {len(idx_e.indices)}"
                    )
                if idx_e.indices[-1] is not None or any(ix is None for ix in idx_e.indices[:-1]):
                    raise BeanCompileError(
                        f"contract() {side} must slice only the trailing contraction dim: {idx_e.tensor}[..., :]"
                    )
                for axis, (ix, expected_dim) in enumerate(zip(idx_e.indices[:-1], tp.shape[:-1])):
                    assert ix is not None
                    check_dim_index(ix, expected_dim, idx_e.tensor, axis, env)
            if in_map[e.lhs.tensor].dtype != in_map[e.rhs.tensor].dtype:
                raise BeanCompileError(
                    f"contract() operand dtype mismatch: {e.lhs.tensor}:{in_map[e.lhs.tensor].dtype} vs "
                    f"{e.rhs.tensor}:{in_map[e.rhs.tensor].dtype}"
                )
            lhs_k = in_map[e.lhs.tensor].shape[-1]
            rhs_k = in_map[e.rhs.tensor].shape[-1]
            if lhs_k != rhs_k:
                raise BeanCompileError(
                    f"contract() inner dimension mismatch: {e.lhs.tensor} has K={lhs_k}, {e.rhs.tensor} has K={rhs_k}"
                )
            lhs_pref = [ix for ix in e.lhs.indices[:-1] if ix is not None]
            rhs_pref = [ix for ix in e.rhs.indices[:-1] if ix is not None]
            contracts[e.node_id] = ContractInfo(
                node_id=e.node_id,
                lhs_tensor=e.lhs.tensor,
                lhs_prefix_exprs=lhs_pref,
                rhs_tensor=e.rhs.tensor,
                rhs_prefix_exprs=rhs_pref,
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
        if isinstance(st, ForStmt):
            if st.bound.isdigit():
                if int(st.bound) <= 0:
                    raise BeanCompileError(f"Bounded `for` requires positive bound, got {st.bound}")
            elif st.bound not in dim_set and st.bound not in scalar_i32_inputs:
                raise BeanCompileError(
                    f"Bounded `for` bound {st.bound!r} must be a declared dimension, scalar i32 input, or positive integer"
                )
            fenv = dict(env)
            fenv[st.var] = f"idx:{st.bound}"
            for sub in st.body:
                check_stmt(sub, fenv, depth + 1)
            return
        if isinstance(st, IfStmt):
            ct = check_expr(st.cond, env, allow_fold=False)
            if ct != "bool":
                raise BeanCompileError(f"`if` condition must be boolean, got {ct}")
            tenv = dict(env)
            for sub in st.then_body:
                check_stmt(sub, tenv, depth + 1)
            eenv = dict(env)
            for sub in st.else_body:
                check_stmt(sub, eenv, depth + 1)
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
            if st.target not in write_map:
                raise BeanCompileError(f"Unknown output/state tensor {st.target!r}")
            op = write_map[st.target]
            if len(st.indices) != len(op.shape):
                raise BeanCompileError(
                    f"Rank mismatch storing {st.target!r}: expected {len(op.shape)} indices, got {len(st.indices)}"
                )
            for axis, (idx, expected_dim) in enumerate(zip(st.indices, op.shape)):
                check_dim_index(idx, expected_dim, st.target, axis, env)
            vt = check_expr(st.rhs, env, allow_fold=False)
            if not _is_numeric_type(vt):
                raise BeanCompileError(f"Store RHS for {st.target!r} must be numeric, got {vt}")
            if st.target in out_map:
                written_outputs.add(st.target)
            return
        raise BeanCompileError(f"Unsupported statement node {type(st).__name__}")

    if not prog.body:
        raise BeanCompileError(f"Program {prog.name!r} has an empty body")
    root_env = dict(base_env)
    for st in prog.body:
        check_stmt(st, root_env, depth=0)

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
        state_map=state_map,
        oracle_map=oracle_map,
    )


def check_signature_match(cand_tp: TypedProgram, spec_tp: TypedProgram) -> Optional[str]:
    """Verify candidate program signature matches frozen task spec (inputs, states, oracles, outputs)."""
    c_in, s_in = cand_tp.program.inputs, spec_tp.program.inputs
    c_st, s_st = cand_tp.program.states, spec_tp.program.states
    c_or, s_or = cand_tp.program.oracles, spec_tp.program.oracles
    c_out, s_out = cand_tp.program.outputs, spec_tp.program.outputs
    if len(c_in) != len(s_in):
        return f"input arity mismatch: candidate has {len(c_in)}, spec has {len(s_in)}"
    for cp, sp in zip(c_in, s_in):
        if (cp.name, cp.dtype, cp.shape) != (sp.name, sp.dtype, sp.shape):
            return f"input mismatch: candidate {cp.name}:{cp.dtype}{cp.shape} != spec {sp.name}:{sp.dtype}{sp.shape}"
    if len(c_st) != len(s_st):
        return f"state arity mismatch: candidate has {len(c_st)}, spec has {len(s_st)}"
    for cp, sp in zip(c_st, s_st):
        if (cp.name, cp.dtype, cp.shape) != (sp.name, sp.dtype, sp.shape):
            return f"state mismatch: candidate {cp.name}:{cp.dtype}{cp.shape} != spec {sp.name}:{sp.dtype}{sp.shape}"
    if len(c_or) != len(s_or):
        return f"oracle arity mismatch: candidate has {len(c_or)}, spec has {len(s_or)}"
    for co, so in zip(c_or, s_or):
        if co != so:
            return f"oracle mismatch: candidate {co} != spec {so}"
    if len(c_out) != len(s_out):
        return f"output arity mismatch: candidate has {len(c_out)}, spec has {len(s_out)}"
    for cp, sp in zip(c_out, s_out):
        if (cp.name, cp.dtype, cp.shape) != (sp.name, sp.dtype, sp.shape):
            return f"output mismatch: candidate {cp.name}:{cp.dtype}{cp.shape} != spec {sp.name}:{sp.dtype}{sp.shape}"
    return None
