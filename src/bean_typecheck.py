"""Strict static type, shape, capability, and semantic validator for Bean ASTs.

Enforces immutable mathematical and numerical contracts BEFORE lowering:
  - Inputs are strictly read-only; outputs are strictly write-only / atomic-accum.
  - All tensor ranks, index expressions, and contraction inner dimensions match.
  - Only explicitly supported scalar ops, monoids, and combinators are accepted;
    anything unsupported fails fast with a clear `BeanCompileError`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from bean_ast import (
    AbsentExpr, AssumeClause, BeanCompileError, BeanProgram, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr,
    ContractExpr, ContractSp24Expr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    OracleDecl, OuterExpr, Param, ParStmt, PermuteExpr, PopOpExpr, RandExpr, SafeIdxExpr,
    ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef, WhileTileStmt,
)


class BeanTypeError(BeanCompileError):
    """Raised on static type, shape, capability, or assume-contract violations."""


def deduce_dim_divisibility(assumptions: Sequence[AssumeClause], dim_name: str, divisor: int) -> bool:
    """Return True iff `assumptions` statically prove `dim_name % divisor == 0`."""
    if divisor <= 0:
        return False
    if divisor == 1:
        return True
    return any(
        c.dim == dim_name and c.op == "mod" and c.value >= 1 and (c.value % divisor) == 0
        for c in assumptions
    )


def deduce_dim_lower_bound(assumptions: Sequence[AssumeClause], dim_name: str) -> int:
    """Return the sharpest static lower bound `c` from `dim_name >= c` clauses, or 0."""
    return max((c.value for c in assumptions if c.dim == dim_name and c.op == "ge"), default=0)

@dataclass(frozen=True)
class DTypeSpec:
    """Explicit separation of storage, arithmetic, accumulator, and packing semantics.

    Designed to be extensible to future packed sub-byte formats (e.g. FP4 `f4x2` / E2M1)
    without breaking existing dtypes or schedules.
    """
    name: str
    byte_size: int
    is_float: bool
    is_signed: bool
    is_packed: bool
    lanes_per_elem: int
    arith_dtype: str            # scalar type after load ('f32' | 'i32')
    default_accum_dtype: str    # default contraction accumulator ('f32' | 'i32')
    max_finite: float
    min_finite: float
    c_storage_type: str
    ptx_mma_type: Optional[str] = None


DTYPE_SPECS: Dict[str, DTypeSpec] = {
    "f32":    DTypeSpec("f32",    4, True,  True,  False, 1, "f32", "f32", 3.4028235e38, -3.4028235e38, "float",          None),
    "f16":    DTypeSpec("f16",    2, True,  True,  False, 1, "f32", "f32", 65504.0,      -65504.0,      "unsigned short", "f16"),
    "bf16":   DTypeSpec("bf16",   2, True,  True,  False, 1, "f32", "f32", 3.3895314e38, -3.3895314e38, "unsigned short", "bf16"),
    "f8e4m3": DTypeSpec("f8e4m3", 1, True,  True,  False, 1, "f32", "f32", 448.0,        -448.0,        "unsigned char",  "e4m3"),
    "f8e5m2": DTypeSpec("f8e5m2", 1, True,  True,  False, 1, "f32", "f32", 57344.0,      -57344.0,      "unsigned char",  "e5m2"),
    "i8":     DTypeSpec("i8",     1, False, True,  False, 1, "i32", "i32", 127.0,        -128.0,        "signed char",    "s8"),
    "u8":     DTypeSpec("u8",     1, False, False, False, 1, "i32", "i32", 255.0,        0.0,           "unsigned char",  None),
    "i4x2":     DTypeSpec("i4x2",     1, False, True,  True,  2, "i32", "i32", 7.0,          -8.0,          "unsigned char",  None),
    "f4e2m1x2": DTypeSpec("f4e2m1x2", 1, False, True,  True,  2, "i32", "f32", 6.0,          -6.0,          "unsigned char",  "e2m1"),
    "i32":      DTypeSpec("i32",      4, False, True,  False, 1, "i32", "i32", 2147483647.0, -2147483648.0, "int",            None),
    "u32":      DTypeSpec("u32",      4, False, False, False, 1, "i32", "i32", 4294967295.0, 0.0,           "unsigned int",   None),
}

SUPPORTED_DTYPES = set(DTYPE_SPECS.keys())
FLOAT_DTYPES = {k for k, v in DTYPE_SPECS.items() if v.is_float}
LOW_PREC_DTYPES = {"f8e4m3", "f8e5m2", "i8", "u8", "i4x2", "f4e2m1x2"}
CONTRACT_DTYPES = {"f32", "f16", "bf16", "f8e4m3", "f8e5m2", "i8"}
SUPPORTED_UNARY_OPS = {
    "-", "!", "bit_not",
    "exp", "log", "log1p", "expm1", "sqrt", "rsqrt",
    "tanh", "sigmoid", "softplus", "logsigmoid",
    "abs", "erf", "sin", "cos",
    "floor", "ceil", "round", "trunc",
    "isfinite", "isnan", "isinf",
    "f32", "f16", "bf16", "f8e4m3", "f8e5m2", "f4e2m1", "i8", "u8", "i32", "u32", "popc",
    "e8m0_scale", "unpack_i4_lo", "unpack_i4_hi", "unpack_f4_lo", "unpack_f4_hi",
    "lift_lse", "stop_grad",
}
SUPPORTED_BIN_OPS = {
    "+", "-", "*", "/", "floordiv", "mod", "pow",
    "quant_i8", "quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1",
    "dequant", "dequant_mxfp4", "dequant_nvfp4",
    "pack_i4x2", "pack_f4e2m1x2",
    "straight_through",
    "bit_and", "bit_or", "bit_xor", "shl", "shr",
    "==", "!=", "<", "<=", ">", ">=", "&&", "||", "max", "min",
}
BOOL_UNARY_OPS = {"!", "isfinite", "isnan", "isinf"}
BITWISE_BIN_OPS = {"bit_and", "bit_or", "bit_xor", "shl", "shr"}


def _loaded_scalar_type(dtype: str) -> str:
    spec = DTYPE_SPECS.get(dtype)
    return spec.arith_dtype if spec is not None else dtype


def _is_int_type(t: str) -> bool:
    return t == "i32" or t.startswith("idx:")


def _is_float_type(t: str) -> bool:
    return t in FLOAT_DTYPES


def _is_numeric_type(t: str) -> bool:
    return _is_float_type(t) or _is_int_type(t)


def _split_top_level_commas(s: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


@dataclass(frozen=True)
class MonoidInfo:
    name: str
    components: Tuple[str, ...]
    state_arity: int
    input_arity: int
    vec_dim: Optional[str] = None
    state_types: Tuple[str, ...] = ()
    topk_k: Optional[int] = None


def parse_monoid_info(monoid: str) -> MonoidInfo:
    m = monoid.strip()
    if m == "Sum":
        return MonoidInfo("Sum", ("Sum",), state_arity=1, input_arity=1, state_types=("f32",))
    if m == "Prod":
        return MonoidInfo("Prod", ("Prod",), state_arity=1, input_arity=1, state_types=("f32",))
    if m == "Max":
        return MonoidInfo("Max", ("Max",), state_arity=1, input_arity=1, state_types=("f32",))
    if m == "Min":
        return MonoidInfo("Min", ("Min",), state_arity=1, input_arity=1, state_types=("f32",))
    if m == "LinearRecurrence":
        return MonoidInfo("LinearRecurrence", ("LinearRecurrence",), state_arity=2, input_arity=2, state_types=("f32", "f32"))
    if m == "GRNDecay":
        return MonoidInfo("GRNDecay", ("GRNDecay",), state_arity=2, input_arity=2, state_types=("f32", "f32"))
    if m == "OnlineLSE":
        return MonoidInfo("OnlineLSE", ("OnlineLSE",), state_arity=2, input_arity=1, state_types=("f32", "f32"))
    if m == "Welford":
        return MonoidInfo("Welford", ("Welford",), state_arity=3, input_arity=1, state_types=("f32", "f32", "f32"))
    if m == "ArgMin":
        return MonoidInfo("ArgMin", ("ArgMin",), state_arity=2, input_arity=1, state_types=("f32", "i32"))
    if m == "ArgMax":
        return MonoidInfo("ArgMax", ("ArgMax",), state_arity=2, input_arity=1, state_types=("f32", "i32"))
    if m == "Entropy":
        return MonoidInfo("Entropy", ("Entropy",), state_arity=3, input_arity=1, state_types=("f32", "f32", "f32"))
    if m.startswith("OnlineSoftmax(") and m.endswith(")"):
        vdim = m[len("OnlineSoftmax("):-1].strip()
        if not vdim:
            raise BeanCompileError(f"OnlineSoftmax requires a vector dimension, got {monoid!r}")
        return MonoidInfo(
            f"OnlineSoftmax({vdim})", ("OnlineSoftmax",),
            state_arity=3, input_arity=2, vec_dim=vdim, state_types=("f32", "f32", f"vec:{vdim}"),
        )
    if m.startswith("SumVec(") and m.endswith(")"):
        vdim = m[len("SumVec("):-1].strip()
        if not vdim:
            raise BeanCompileError(f"SumVec requires a vector dimension, got {monoid!r}")
        return MonoidInfo(
            f"SumVec({vdim})", ("SumVec",),
            state_arity=1, input_arity=1, vec_dim=vdim, state_types=(f"vec:{vdim}",),
        )
    if m.startswith("TopK(") and m.endswith(")"):
        k_str = m[len("TopK("):-1].strip()
        if not k_str.isdigit() or int(k_str) < 1 or int(k_str) > 64:
            raise BeanCompileError(f"TopK(K) requires static integer K in [1, 64], got {monoid!r}")
        k_val = int(k_str)
        return MonoidInfo(
            f"TopK({k_val})", (f"TopK({k_val})",),
            state_arity=2, input_arity=1, vec_dim=None,
            state_types=(f"vec:{k_val}", f"ivec:{k_val}"), topk_k=k_val,
        )
    if m.startswith("Product(") and m.endswith(")"):
        inner = m[len("Product("):-1]
        parts = _split_top_level_commas(inner)
        if len(parts) < 2:
            raise BeanCompileError(f"Product monoid requires >= 2 arguments, got {monoid!r}")
        subs = [parse_monoid_info(p) for p in parts]
        vec_dims = [s.vec_dim for s in subs if s.vec_dim is not None]
        if len(set(vec_dims)) > 1:
            raise BeanCompileError(f"Product monoid cannot mix distinct vector dimensions {vec_dims}")
        vdim = vec_dims[0] if vec_dims else None
        comps: Tuple[str, ...] = tuple(c for s in subs for c in s.components)
        st_types: Tuple[str, ...] = tuple(t for s in subs for t in s.state_types)
        return MonoidInfo(
            f"Product({', '.join(s.name for s in subs)})",
            comps,
            state_arity=sum(s.state_arity for s in subs),
            input_arity=sum(s.input_arity for s in subs),
            vec_dim=vdim,
            state_types=st_types,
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
    lhs_k_axis: int = -1           # Axis of `:` in LHS tensor (0 <= axis < lhs_rank); -1 => trailing
    rhs_k_axis: int = -1           # Axis of `:` in RHS tensor (0 <= axis < rhs_rank); -1 => trailing
    lhs_transposed: bool = False
    # Bean v0.5.2: Explicit sub-K slices, k_gather, operand views, K-mask, and 2:4 sparse contractions
    lhs_slice_range: Optional[SliceRange] = None
    rhs_slice_range: Optional[SliceRange] = None
    lhs_k_gather: Optional[Tuple[str, str]] = None             # (idx_tensor, bound_dim)
    rhs_k_gather: Optional[Tuple[str, str]] = None             # (idx_tensor, bound_dim)
    lhs_cast_dtype: Optional[str] = None                       # explicit cast view ('f8e4m3'|'f8e5m2'|'i8'|'bf16'|'f16')
    rhs_cast_dtype: Optional[str] = None
    lhs_block_scale: Optional[Tuple[str, List[Expr], int, int]] = None  # (scale_tensor, scale_pref, scale_k_axis, block_size)
    rhs_block_scale: Optional[Tuple[str, List[Expr], int, int]] = None
    lhs_linear_view: Optional[Expr] = None                     # original AST expr for strided/linear K-fold view
    rhs_linear_view: Optional[Expr] = None
    k_mask_pred: Optional[Expr] = None                         # explicit `mask(k_pred, ..., absent)` condition
    k_mask_tensor: Optional[str] = None
    k_mask_prefix_exprs: List[Expr] = field(default_factory=list)
    k_mask_k_axis: int = -1
    k_mask_dim: Optional[str] = None                           # K-axis dim of mask tensor (K for elem-mask, K_blk for block-mask)
    is_sp24: bool = False
    sp24_meta_tensor: Optional[str] = None
    sp24_meta_prefix_exprs: List[Expr] = field(default_factory=list)
    sp24_meta_k_axis: int = -1
    sp24_k_half_dim: Optional[str] = None
    sp24_k_meta_dim: Optional[str] = None
    all_slice_ranges: Tuple[Tuple[SliceRange, str], ...] = ()

    @property
    def has_operand_view(self) -> bool:
        return bool(
            self.lhs_cast_dtype or self.rhs_cast_dtype
            or self.lhs_block_scale or self.rhs_block_scale
            or self.lhs_linear_view is not None or self.rhs_linear_view is not None
        )

    @property
    def has_sub_k(self) -> bool:
        return bool(
            self.lhs_slice_range is not None or self.rhs_slice_range is not None
            or len(self.all_slice_ranges) > 0
            or self.k_mask_pred is not None
        )

    @property
    def has_k_gather(self) -> bool:
        return bool(self.lhs_k_gather is not None or self.rhs_k_gather is not None)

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

    @property
    def lhs_k_axis_resolved(self) -> int:
        return self.lhs_k_axis if self.lhs_k_axis >= 0 else self.lhs_rank - 1

    @property
    def rhs_k_axis_resolved(self) -> int:
        return self.rhs_k_axis if self.rhs_k_axis >= 0 else self.rhs_rank - 1

    @property
    def lhs_is_k_trailing(self) -> bool:
        return self.lhs_k_axis_resolved == self.lhs_rank - 1

    @property
    def rhs_is_k_trailing(self) -> bool:
        return self.rhs_k_axis_resolved == self.rhs_rank - 1

    @property
    def layout_2d(self) -> str:
        """Standard BLAS-style 2-letter contraction layout based on whether K is trailing."""
        l_ch = "N" if self.lhs_is_k_trailing else "T"
        r_ch = "T" if self.rhs_is_k_trailing else "N"
        return l_ch + r_ch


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
    assumptions: Tuple[AssumeClause, ...] = ()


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
    scalar_i32_inputs = {p.name for p in prog.inputs if not p.shape and p.dtype in ("i32", "u32")}

    for clause in prog.assumptions:
        if clause.dim not in dim_set:
            raise BeanTypeError(
                f"Assume clause references undeclared dimension {clause.dim!r} (declared dims: {dims})"
            )
        if clause.op not in ("mod", "ge"):
            raise BeanTypeError(
                f"Unsupported assume operator {clause.op!r} on dimension {clause.dim!r} (expected 'mod' or 'ge')"
            )
        if not isinstance(clause.value, int) or isinstance(clause.value, bool) or clause.value < 1:
            raise BeanTypeError(
                f"Assume clause constant on {clause.dim!r} must be an integer >= 1, got {clause.value!r}"
            )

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
            base_env[p.name] = _loaded_scalar_type(p.dtype)
    for d in dims:
        base_env[d] = "i32"

    # Track statically bounded integer iteration variables (e.g. `while_tile it in 0..8` or `for k in 0..8`)
    # so indexing static dimensions `X[i, it]` is accepted iff bound <= static_dim.
    static_iter_bounds: Dict[str, int] = {}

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
            if isinstance(idx_expr, VarRef) and idx_expr.name in static_iter_bounds:
                sb = static_iter_bounds[idx_expr.name]
                if 0 < sb <= lim:
                    return
                raise BeanCompileError(
                    f"Static index variable {idx_expr.name!r} (0..{sb}) exceeds static dimension {lim} on {tensor_name}[axis {axis}]"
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
        if isinstance(e, AbsentExpr):
            return "absent"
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
            # Indexing a local vector accumulator (`vec:D` or `ivec:D`)
            if e.tensor in env and (env[e.tensor].startswith("vec:") or env[e.tensor].startswith("ivec:")):
                is_ivec = env[e.tensor].startswith("ivec:")
                vdim = env[e.tensor][5:] if is_ivec else env[e.tensor][4:]
                if e.transposed:
                    raise BeanCompileError(f"Cannot transpose vector accumulator {e.tensor!r}")
                if len(e.indices) != 1 or e.indices[0] is None:
                    raise BeanCompileError(f"Vector accumulator {e.tensor!r} requires 1 scalar index over {vdim!r}")
                check_dim_index(e.indices[0], vdim, e.tensor, 0, env)
                return "i32" if is_ivec else "f32"
            # Indexing a local 2D outer-product matrix (`mat:D1:D2`)
            if e.tensor in env and env[e.tensor].startswith("mat:"):
                _, d1, d2 = env[e.tensor].split(":", 2)
                if e.transposed or len(e.indices) != 2 or any(ix is None for ix in e.indices):
                    raise BeanCompileError(f"Matrix value {e.tensor!r} requires 2 scalar indices over ({d1}, {d2})")
                assert e.indices[0] is not None and e.indices[1] is not None
                check_dim_index(e.indices[0], d1, e.tensor, 0, env)
                check_dim_index(e.indices[1], d2, e.tensor, 1, env)
                return "f32"
            # Indexing a permuted tensor view (`view:Tensor:a0,a1,...`)
            if e.tensor in env and env[e.tensor].startswith("view:"):
                _, base_tn, perm_s = env[e.tensor].split(":", 2)
                perm = [int(x) for x in perm_s.split(",")]
                base_p = read_map[base_tn]
                perm_shape = [base_p.shape[a] for a in perm]
                if len(e.indices) != len(perm_shape):
                    raise BeanCompileError(f"Rank mismatch indexing permuted view {e.tensor!r}")
                if e.indices[-1] is None and all(ix is not None for ix in e.indices[:-1]):
                    for axis, (idx, expected_dim) in enumerate(zip(e.indices[:-1], perm_shape[:-1])):
                        assert idx is not None
                        check_dim_index(idx, expected_dim, e.tensor, axis, env)
                    return f"vec:{perm_shape[-1]}"
                if any(idx is None for idx in e.indices):
                    raise BeanCompileError(f"Slice `:` on permuted view {e.tensor!r} only valid on last axis")
                for axis, (idx, expected_dim) in enumerate(zip(e.indices, perm_shape)):
                    assert idx is not None
                    check_dim_index(idx, expected_dim, e.tensor, axis, env)
                return _loaded_scalar_type(base_p.dtype)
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
                if param.dtype not in CONTRACT_DTYPES and param.dtype != "u8":
                    raise BeanCompileError(f"Row slice `:` requires numeric tensor, got {param.dtype}")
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
            return _loaded_scalar_type(param.dtype)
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
            return _loaded_scalar_type(param.dtype)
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
            if e.op in ("isfinite", "isnan", "isinf"):
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"{e.op}() expects numeric arg, got {arg_t}")
                return "bool"
            if e.op == "bit_not":
                if not _is_int_type(arg_t):
                    raise BeanCompileError(f"bit_not() expects integer arg, got {arg_t}")
                return "i32"
            if e.op == "lift_lse":
                if arg_t == "opt:f32" or (arg_t.startswith("opt:") and _is_numeric_type(arg_t[4:])):
                    return "opt:lse_item"
                if arg_t == "absent":
                    return "absent"
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"lift_lse() expects scalar numeric arg, got {arg_t}")
                return "lse_item"
            if e.op in ("i32", "u32", "i8", "u8", "popc", "unpack_i4_lo", "unpack_i4_hi"):
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"{e.op}() expects numeric arg, got {arg_t}")
                return "i32"
            if e.op == "stop_grad":
                if _is_numeric_type(arg_t) or arg_t.startswith("vec:"):
                    return "f32" if _is_numeric_type(arg_t) else arg_t
                raise BeanCompileError(f"stop_grad() expects numeric or vec arg, got {arg_t}")
            # Elementwise unary ops on vec:D
            if arg_t.startswith("vec:") and e.op not in ("lift_lse", "i32", "u32", "i8", "u8", "popc", "unpack_i4_lo", "unpack_i4_hi", "!", "bit_not", "isfinite", "isnan", "isinf"):
                return arg_t
            if e.op in ("f32", "f16", "bf16", "f8e4m3", "f8e5m2", "f4e2m1", "e8m0_scale", "unpack_f4_lo", "unpack_f4_hi"):
                if not _is_numeric_type(arg_t):
                    raise BeanCompileError(f"{e.op}() expects numeric arg, got {arg_t}")
                return "f32"
            if not _is_numeric_type(arg_t):
                raise BeanCompileError(f"Unary op {e.op!r} expects numeric arg, got {arg_t}")
            return "f32"
        if isinstance(e, BitOpExpr):
            if e.op in ("bfe", "fshl", "fshr"):
                if len(e.args) != 3:
                    raise BeanCompileError(f"{e.op}() requires 3 arguments, got {len(e.args)}")
                for a in e.args:
                    at = check_expr(a, env, allow_fold=False)
                    if not _is_numeric_type(at):
                        raise BeanCompileError(f"{e.op}() expects numeric/int args, got {at}")
                return "i32"
            if e.op == "bfi":
                if len(e.args) != 4:
                    raise BeanCompileError(f"bfi() requires 4 arguments, got {len(e.args)}")
                for a in e.args:
                    at = check_expr(a, env, allow_fold=False)
                    if not _is_numeric_type(at):
                        raise BeanCompileError(f"bfi() expects numeric/int args, got {at}")
                return "i32"
            if e.op == "warp_lut":
                if len(e.args) != 2:
                    raise BeanCompileError(f"warp_lut() requires 2 arguments, got {len(e.args)}")
                vt = check_expr(e.args[0], env, allow_fold=False)
                lt = check_expr(e.args[1], env, allow_fold=False)
                if not _is_numeric_type(vt):
                    raise BeanCompileError(f"warp_lut() val arg must be numeric, got {vt}")
                if not _is_numeric_type(lt):
                    raise BeanCompileError(f"warp_lut() lane arg must be numeric/int, got {lt}")
                return "f32" if _is_float_type(vt) else "i32"
            raise BeanCompileError(f"Unsupported BitOpExpr op {e.op!r}")
        if isinstance(e, ClampExpr):
            xt = check_expr(e.expr, env, allow_fold=False)
            lt = check_expr(e.lo, env, allow_fold=False)
            ht = check_expr(e.hi, env, allow_fold=False)
            if xt.startswith("vec:") and _is_numeric_type(lt) and _is_numeric_type(ht):
                return xt
            if _is_numeric_type(xt) and _is_numeric_type(lt) and _is_numeric_type(ht):
                return "i32" if (_is_int_type(xt) and _is_int_type(lt) and _is_int_type(ht)) else "f32"
            raise BeanCompileError(f"clamp() expects numeric/vec operands, got ({xt}, {lt}, {ht})")
        if isinstance(e, OuterExpr):
            lt = check_expr(e.lhs, env, allow_fold=False)
            rt = check_expr(e.rhs, env, allow_fold=False)
            if not (lt.startswith("vec:") and rt.startswith("vec:")):
                raise BeanCompileError(f"outer(u, v) requires two vector operands, got ({lt}, {rt})")
            return f"mat:{lt[4:]}:{rt[4:]}"
        if isinstance(e, PermuteExpr):
            if e.tensor in out_map:
                raise BeanCompileError(f"Capability violation: cannot permute write-only output {e.tensor!r}")
            if e.tensor not in read_map:
                raise BeanCompileError(f"Unknown tensor {e.tensor!r} in permute()")
            rk = len(read_map[e.tensor].shape)
            if len(e.perm) != rk or sorted(e.perm) != list(range(rk)):
                raise BeanCompileError(f"permute({e.tensor}) requires a bijection of 0..{rk - 1}, got {e.perm}")
            return f"view:{e.tensor}:" + ",".join(str(a) for a in e.perm)
        if isinstance(e, SortExpr):
            vt = check_expr(e.expr, env, allow_fold=False)
            if not vt.startswith("vec:"):
                raise BeanCompileError(f"{e.op}() requires a vec:<Dim> operand, got {vt}")
            vdim = vt[4:]
            return f"ivec:{vdim}" if e.op.startswith("argsort") else f"vec:{vdim}"
        if isinstance(e, BinOp):
            if e.op not in SUPPORTED_BIN_OPS:
                raise BeanCompileError(f"Unsupported binary operator {e.op!r}")
            lt = check_expr(e.lhs, env, allow_fold=False)
            rt = check_expr(e.rhs, env, allow_fold=False)
            if e.op in ("&&", "||"):
                if lt != "bool" or rt != "bool":
                    raise BeanCompileError(f"Logical op {e.op!r} requires bool operands, got ({lt}, {rt})")
                return "bool"
            if e.op in BITWISE_BIN_OPS:
                l_ok = _is_int_type(lt) or (isinstance(e.lhs, NumLit) and e.lhs.value == int(e.lhs.value))
                r_ok = _is_int_type(rt) or (isinstance(e.rhs, NumLit) and e.rhs.value == int(e.rhs.value))
                if not (l_ok and r_ok):
                    raise BeanCompileError(f"Bitwise op {e.op!r} requires integer operands, got ({lt}, {rt})")
                return "i32"
            # Full elementwise vector arithmetic & vector-scalar broadcasting
            if lt.startswith("vec:") or rt.startswith("vec:"):
                if e.op in ("+", "-", "*", "/", "max", "min", "pow", "quant_i8", "quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1", "dequant", "dequant_mxfp4", "dequant_nvfp4", "straight_through"):
                    if lt.startswith("vec:") and rt == lt:
                        return lt
                    if lt.startswith("vec:") and _is_numeric_type(rt):
                        return lt
                    if _is_numeric_type(lt) and rt.startswith("vec:"):
                        return rt
                raise BeanCompileError(f"Invalid vector binary op {e.op!r} on ({lt}, {rt})")
            if not _is_numeric_type(lt) or not _is_numeric_type(rt):
                raise BeanCompileError(f"Binary op {e.op!r} requires numeric operands, got ({lt}, {rt})")
            if e.op in ("pack_i4x2", "pack_f4e2m1x2"):
                return "i32"
            if e.op in ("==", "!=", "<", "<=", ">", ">="):
                return "bool"
            if e.op == "floordiv":
                if (
                    lt.startswith("idx:")
                    and isinstance(e.rhs, NumLit)
                    and e.rhs.value == int(e.rhs.value)
                    and int(e.rhs.value) >= 1
                ):
                    return lt
                return "i32"
            if e.op == "mod":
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
            if tt == ft:
                return tt
            if ft == "absent":
                return tt if tt.startswith("opt:") else f"opt:{tt}"
            if tt == "absent":
                return ft if ft.startswith("opt:") else f"opt:{ft}"
            if tt.startswith("opt:") and tt[4:] == ft:
                return tt
            if ft.startswith("opt:") and ft[4:] == tt:
                return ft
            raise BeanCompileError(f"mask() branch type mismatch: {tt} vs {ft}")
        if isinstance(e, ContractSp24Expr):
            if not isinstance(e.a_nz, IndexExpr) or not isinstance(e.a_meta, IndexExpr) or not isinstance(e.b, IndexExpr):
                raise BeanCompileError("contract_sp24(A_nz, A_meta, B) arguments must be indexed tensor slices")
            def _check_sp24_slice(idx_e: IndexExpr, role: str, req_u32: bool = False) -> Tuple[str, List[Expr], int, str, str]:
                if idx_e.tensor in out_map:
                    raise BeanCompileError(f"Capability violation: cannot read output {idx_e.tensor!r} in contract_sp24()")
                if idx_e.tensor not in in_map:
                    raise BeanCompileError(f"Unknown tensor {idx_e.tensor!r} in contract_sp24() {role}")
                tp_p = in_map[idx_e.tensor]
                if req_u32:
                    if tp_p.dtype != "u32":
                        raise BeanCompileError(f"contract_sp24() metadata tensor {idx_e.tensor!r} must have dtype u32, got {tp_p.dtype}")
                elif tp_p.dtype not in CONTRACT_DTYPES:
                    raise BeanCompileError(f"contract_sp24() {role} tensor {idx_e.tensor!r} must be contract-capable, got {tp_p.dtype}")
                if len(tp_p.shape) < 2 or len(idx_e.indices) != len(tp_p.shape):
                    raise BeanCompileError(f"contract_sp24() {role} rank mismatch on {idx_e.tensor!r}")
                s_axes = [ax for ax, ix in enumerate(idx_e.indices) if ix is None]
                if len(s_axes) != 1:
                    raise BeanCompileError(f"contract_sp24() {role} must have exactly one `:` slice")
                k_ax = s_axes[0]
                for axis, (ix, exp_d) in enumerate(zip(idx_e.indices, tp_p.shape)):
                    if axis == k_ax:
                        continue
                    assert ix is not None
                    check_dim_index(ix, exp_d, idx_e.tensor, axis, env)
                non_k = [ix for ax, ix in enumerate(idx_e.indices) if ax != k_ax and ix is not None]
                return idx_e.tensor, non_k, k_ax, tp_p.shape[k_ax], tp_p.dtype

            anz_t, anz_pref, anz_kax, anz_kdim, anz_dt = _check_sp24_slice(e.a_nz, "A_nz")
            am_t, am_pref, am_kax, am_kdim, _am_dt = _check_sp24_slice(e.a_meta, "A_meta", req_u32=True)
            b_t, b_pref, b_kax, b_kdim, b_dt = _check_sp24_slice(e.b, "B")
            if anz_dt != b_dt and not ({anz_dt, b_dt} <= {"f8e4m3", "f8e5m2"}):
                raise BeanCompileError(f"contract_sp24() operand dtype mismatch: {anz_t}:{anz_dt} vs {b_t}:{b_dt}")
            if len(anz_pref) != len(am_pref):
                raise BeanCompileError(f"contract_sp24() A_nz and A_meta must have matching prefix rank")
            contracts[e.node_id] = ContractInfo(
                node_id=e.node_id,
                lhs_tensor=anz_t,
                lhs_prefix_exprs=anz_pref,
                rhs_tensor=b_t,
                rhs_prefix_exprs=b_pref,
                k_dim=b_kdim,
                rhs_transposed=e.b.transposed,
                lhs_k_axis=anz_kax,
                rhs_k_axis=b_kax,
                lhs_transposed=e.a_nz.transposed,
                is_sp24=True,
                sp24_meta_tensor=am_t,
                sp24_meta_prefix_exprs=am_pref,
                sp24_meta_k_axis=am_kax,
                sp24_k_half_dim=anz_kdim,
                sp24_k_meta_dim=am_kdim,
            )
            return "f32"
        if isinstance(e, ContractExpr):
            _VIEW_CAST_OPS = ("f8e4m3", "f8e5m2", "i8", "bf16", "f16")

            def _is_kg_expr(ix: Optional[Expr]) -> bool:
                return (
                    isinstance(ix, SafeIdxExpr)
                    and ix.op == "clamp_idx"
                    and isinstance(ix.expr, IndexExpr)
                    and len(ix.expr.indices) == 1
                    and ix.expr.indices[0] is None
                )

            def _check_idx_slice_core(idx_e: IndexExpr, side: str) -> Dict[str, Any]:
                if idx_e.tensor in env and env[idx_e.tensor].startswith("view:"):
                    _, base_tn, perm_s = env[idx_e.tensor].split(":", 2)
                    perm = [int(x) for x in perm_s.split(",")]
                    if base_tn in out_map:
                        raise BeanCompileError(f"Capability violation: cannot read output {base_tn!r} in contract()")
                    if base_tn not in in_map:
                        raise BeanCompileError(f"Unknown tensor {base_tn!r} in contract() {side}")
                    tp_p = in_map[base_tn]
                    view_shape = [tp_p.shape[a] for a in perm]
                    if tp_p.dtype not in CONTRACT_DTYPES:
                        raise BeanCompileError(
                            f"contract() {side} tensor {base_tn!r} must be contract-capable ({sorted(CONTRACT_DTYPES)}), got {tp_p.dtype}"
                        )
                    if len(view_shape) < 2 or len(idx_e.indices) != len(view_shape):
                        raise BeanCompileError(
                            f"contract() {side} tensor {idx_e.tensor!r} must have rank >= 2 and {len(view_shape)} indices, got {len(idx_e.indices)}"
                        )
                    slice_axes = [ax for ax, ix in enumerate(idx_e.indices) if ix is None or isinstance(ix, SliceRange) or _is_kg_expr(ix)]
                    if len(slice_axes) != 1:
                        raise BeanCompileError(f"contract() {side} must have exactly one contraction slice, got {len(slice_axes)} on {idx_e.tensor!r}")
                    p_k_axis = slice_axes[0]
                    k_ix = idx_e.indices[p_k_axis]
                    for axis, (ix, expected_dim) in enumerate(zip(idx_e.indices, view_shape)):
                        if axis == p_k_axis:
                            continue
                        assert ix is not None
                        check_dim_index(ix, expected_dim, idx_e.tensor, axis, env)
                    orig_indices: List[Optional[Expr]] = [None] * len(perm)
                    for p_ax, ix in enumerate(idx_e.indices):
                        orig_indices[perm[p_ax]] = ix
                    orig_k_axis = perm[p_k_axis]
                    orig_non_k = [ix for ax, ix in enumerate(orig_indices) if ax != orig_k_axis and ix is not None]
                    k_dim_res = tp_p.shape[orig_k_axis]
                    sl_rng = k_ix if isinstance(k_ix, SliceRange) else None
                    kg_info: Optional[Tuple[str, str]] = None
                    if sl_rng is not None:
                        if sl_rng.start is not None:
                            check_expr(sl_rng.start, env, allow_fold=False)
                        if sl_rng.stop is not None:
                            check_expr(sl_rng.stop, env, allow_fold=False)
                        if sl_rng.step is not None:
                            check_expr(sl_rng.step, env, allow_fold=False)
                    elif _is_kg_expr(k_ix):
                        assert isinstance(k_ix, SafeIdxExpr) and isinstance(k_ix.expr, IndexExpr)
                        kg_t = k_ix.expr.tensor
                        if kg_t not in in_map or len(in_map[kg_t].shape) != 1 or in_map[kg_t].dtype != "i32":
                            raise BeanCompileError(f"k_gather index tensor {kg_t!r} must be 1D i32 input")
                        k_dim_res = in_map[kg_t].shape[0]
                        kg_info = (kg_t, k_ix.bound_dim)
                    return {
                        "tensor": base_tn, "pref": orig_non_k, "k_axis": orig_k_axis,
                        "k_dim": k_dim_res, "dtype": tp_p.dtype, "transposed": idx_e.transposed,
                        "slice_range": sl_rng, "k_gather": kg_info,
                    }

                if idx_e.tensor in out_map:
                    raise BeanCompileError(f"Capability violation: cannot read output {idx_e.tensor!r} in contract()")
                if idx_e.tensor not in in_map:
                    raise BeanCompileError(f"Unknown tensor {idx_e.tensor!r} in contract() {side}")
                tp_p = in_map[idx_e.tensor]
                if tp_p.dtype not in CONTRACT_DTYPES:
                    raise BeanCompileError(
                        f"contract() {side} tensor {idx_e.tensor!r} must be contract-capable ({sorted(CONTRACT_DTYPES)}), got {tp_p.dtype}"
                    )
                if len(tp_p.shape) < 2 or len(idx_e.indices) != len(tp_p.shape):
                    raise BeanCompileError(
                        f"contract() {side} tensor {idx_e.tensor!r} must have rank >= 2 and {len(tp_p.shape)} indices, got {len(idx_e.indices)}"
                    )
                slice_axes = [ax for ax, ix in enumerate(idx_e.indices) if ix is None or isinstance(ix, SliceRange) or _is_kg_expr(ix)]
                if len(slice_axes) != 1:
                    raise BeanCompileError(
                        f"contract() {side} must have exactly one contraction slice, got {len(slice_axes)} on {idx_e.tensor!r}"
                    )
                k_axis = slice_axes[0]
                k_ix = idx_e.indices[k_axis]
                for axis, (ix, expected_dim) in enumerate(zip(idx_e.indices, tp_p.shape)):
                    if axis == k_axis:
                        continue
                    assert ix is not None
                    check_dim_index(ix, expected_dim, idx_e.tensor, axis, env)
                non_k_exprs = [ix for ax, ix in enumerate(idx_e.indices) if ax != k_axis and ix is not None]
                k_dim_res = tp_p.shape[k_axis]
                sl_rng = k_ix if isinstance(k_ix, SliceRange) else None
                kg_info = None
                if sl_rng is not None:
                    if sl_rng.start is not None:
                        check_expr(sl_rng.start, env, allow_fold=False)
                    if sl_rng.stop is not None:
                        check_expr(sl_rng.stop, env, allow_fold=False)
                    if sl_rng.step is not None:
                        check_expr(sl_rng.step, env, allow_fold=False)
                elif _is_kg_expr(k_ix):
                    assert isinstance(k_ix, SafeIdxExpr) and isinstance(k_ix.expr, IndexExpr)
                    kg_t = k_ix.expr.tensor
                    if kg_t not in in_map or len(in_map[kg_t].shape) != 1 or in_map[kg_t].dtype != "i32":
                        raise BeanCompileError(f"k_gather index tensor {kg_t!r} must be 1D i32 input")
                    if k_ix.bound_dim != tp_p.shape[k_axis]:
                        raise BeanCompileError(
                            f"k_gather clamp_idx bound {k_ix.bound_dim!r} must match tensor axis dim {tp_p.shape[k_axis]!r}"
                        )
                    k_dim_res = in_map[kg_t].shape[0]
                    kg_info = (kg_t, k_ix.bound_dim)
                return {
                    "tensor": idx_e.tensor, "pref": non_k_exprs, "k_axis": k_axis,
                    "k_dim": k_dim_res, "dtype": tp_p.dtype, "transposed": idx_e.transposed,
                    "slice_range": sl_rng, "k_gather": kg_info,
                }

            def _extract_k_mask_slice(cond_e: Expr) -> Tuple[Optional[str], List[Expr], int, Optional[str]]:
                """Extract `(mask_tensor, pref, k_axis, mask_k_dim)` if `cond_e` contains a slice `IndexExpr`."""
                found: List[IndexExpr] = []
                def _find_sl(x: Expr) -> None:
                    if isinstance(x, IndexExpr) and x.is_slice:
                        found.append(x)
                    elif isinstance(x, BinOp):
                        _find_sl(x.lhs); _find_sl(x.rhs)
                    elif isinstance(x, UnaryOp):
                        _find_sl(x.arg)
                _find_sl(cond_e)
                if not found:
                    check_expr(cond_e, env, allow_fold=False)
                    return None, [], -1, None
                mi = found[0]
                if mi.tensor not in in_map:
                    raise BeanCompileError(f"Unknown mask tensor {mi.tensor!r} in contraction K-mask")
                mp = in_map[mi.tensor]
                if len(mi.indices) != len(mp.shape):
                    raise BeanCompileError(f"Rank mismatch on contraction K-mask tensor {mi.tensor!r}")
                s_ax = [ax for ax, ix in enumerate(mi.indices) if ix is None]
                if len(s_ax) != 1:
                    raise BeanCompileError(f"Contraction K-mask tensor {mi.tensor!r} must have 1 `:` slice")
                mk_ax = s_ax[0]
                for ax, (ix, ed) in enumerate(zip(mi.indices, mp.shape)):
                    if ax != mk_ax:
                        assert ix is not None
                        check_dim_index(ix, ed, mi.tensor, ax, env)
                mpref = [ix for ax, ix in enumerate(mi.indices) if ax != mk_ax and ix is not None]
                return mi.tensor, mpref, mk_ax, mp.shape[mk_ax]

            def _expr_contains_slice(x: Expr) -> bool:
                if isinstance(x, IndexExpr):
                    return x.is_slice
                if isinstance(x, UnaryOp):
                    return _expr_contains_slice(x.arg)
                if isinstance(x, ClampExpr):
                    return _expr_contains_slice(x.expr)
                if isinstance(x, BinOp):
                    return _expr_contains_slice(x.lhs) or _expr_contains_slice(x.rhs)
                if isinstance(x, BlockScaleExpr):
                    return _expr_contains_slice(x.expr)
                if isinstance(x, MaskExpr):
                    return _expr_contains_slice(x.true_val) or _expr_contains_slice(x.false_val)
                return False

            def _resolve_operand_view(op_e: Expr, side: str) -> Dict[str, Any]:
                k_mask_info: Optional[Tuple[Expr, Optional[str], List[Expr], int, Optional[str]]] = None
                block_scale_info: Optional[Tuple[str, List[Expr], int, int]] = None
                cast_dt: Optional[str] = None
                linear_view: Optional[Expr] = None
                cur = op_e

                # Unwrap outer `mask(k_pred, inner, absent)`
                if isinstance(cur, MaskExpr) and isinstance(cur.false_val, AbsentExpr):
                    mt, mpref, mk_ax, mk_dim = _extract_k_mask_slice(cur.cond)
                    k_mask_info = (cur.cond, mt, mpref, mk_ax, mk_dim)
                    cur = cur.true_val

                # Unwrap `block_scale(inner, scale_slice, block_size)`
                if isinstance(cur, BlockScaleExpr):
                    if not isinstance(cur.scale, IndexExpr) or not cur.scale.is_slice:
                        raise BeanCompileError(f"block_scale() scale argument on {side} must be a sliced tensor (e.g. SA[m, :] or SA[:])")
                    if cur.scale.tensor in out_map or cur.scale.tensor not in in_map:
                        raise BeanCompileError(f"Unknown or read-only-violating scale tensor {cur.scale.tensor!r} in block_scale()")
                    sp = in_map[cur.scale.tensor]
                    if len(cur.scale.indices) != len(sp.shape):
                        raise BeanCompileError(f"Rank mismatch on block_scale() scale tensor {cur.scale.tensor!r}")
                    sc_axes = [ax for ax, ix in enumerate(cur.scale.indices) if ix is None]
                    if len(sc_axes) != 1:
                        raise BeanCompileError(f"block_scale() scale tensor {cur.scale.tensor!r} must have exactly one `:` slice")
                    sc_k_ax = sc_axes[0]
                    for ax, (ix, ed) in enumerate(zip(cur.scale.indices, sp.shape)):
                        if ax != sc_k_ax:
                            assert ix is not None
                            check_dim_index(ix, ed, cur.scale.tensor, ax, env)
                    sc_pref = [ix for ax, ix in enumerate(cur.scale.indices) if ax != sc_k_ax and ix is not None]
                    block_scale_info = (cur.scale.tensor, sc_pref, sc_k_ax, int(cur.block_size))
                    cur = cur.expr

                # Unwrap explicit cast view (`f8e4m3(...)`, `f8e5m2(...)`, `i8(...)`, `bf16(...)`, `f16(...)`)
                if isinstance(cur, UnaryOp) and cur.op in _VIEW_CAST_OPS:
                    cast_dt = cur.op
                    cur = cur.arg

                # Unwrap linear K-fold / affine / clamp elementwise slice view (`BinOp` or `ClampExpr` over slices/scalars)
                if (
                    (isinstance(cur, BinOp) and cur.op in ("+", "-", "*"))
                    or isinstance(cur, ClampExpr)
                ) and _expr_contains_slice(cur):
                    linear_view = cur
                    # Validate all leaf IndexExpr slices and non-slice scalar subexpressions inside `cur`
                    leaf_slices: List[Dict[str, Any]] = []
                    def _walk_lin(x: Expr) -> None:
                        if isinstance(x, IndexExpr) and x.is_slice:
                            leaf_slices.append(_check_idx_slice_core(x, side))
                        elif isinstance(x, UnaryOp) and _expr_contains_slice(x):
                            _walk_lin(x.arg)
                        elif isinstance(x, ClampExpr) and _expr_contains_slice(x):
                            _walk_lin(x.expr)
                            lo_t = check_expr(x.lo, env, allow_fold=False)
                            hi_t = check_expr(x.hi, env, allow_fold=False)
                            if not (_is_numeric_type(lo_t) and _is_numeric_type(hi_t)):
                                raise BeanCompileError(f"clamp() bounds in operand view must be numeric, got ({lo_t}, {hi_t})")
                        elif isinstance(x, BinOp) and x.op in ("+", "-", "*") and _expr_contains_slice(x):
                            _walk_lin(x.lhs); _walk_lin(x.rhs)
                        else:
                            vt = check_expr(x, env, allow_fold=False)
                            if not _is_numeric_type(vt):
                                raise BeanCompileError(f"Linear operand view scalar subexpression must be numeric, got {vt}")
                    _walk_lin(cur)
                    if not leaf_slices:
                        raise BeanCompileError(f"contract() {side} linear view must contain at least one tensor slice")
                    base = dict(leaf_slices[0])
                    base["all_slice_ranges"] = tuple(
                        (ls["slice_range"], ls["k_dim"]) for ls in leaf_slices if ls["slice_range"] is not None
                    )
                    base["cast_dtype"] = cast_dt
                    base["block_scale"] = block_scale_info
                    base["linear_view"] = linear_view
                    base["k_mask"] = k_mask_info
                    if cast_dt is not None:
                        base["eff_dtype"] = cast_dt
                    else:
                        base["eff_dtype"] = base["dtype"]
                    return base

                if not isinstance(cur, IndexExpr):
                    raise BeanCompileError("contract() arguments must be indexed tensor slices or explicit operand views")
                base = _check_idx_slice_core(cur, side)
                base["all_slice_ranges"] = ((base["slice_range"], base["k_dim"]),) if base["slice_range"] is not None else ()
                base["cast_dtype"] = cast_dt
                base["block_scale"] = block_scale_info
                base["linear_view"] = linear_view
                base["k_mask"] = k_mask_info
                base["eff_dtype"] = cast_dt if cast_dt is not None else base["dtype"]
                return base

            lhs_res = _resolve_operand_view(e.lhs, "lhs")
            rhs_res = _resolve_operand_view(e.rhs, "rhs")
            lhs_tn, lhs_pref, lhs_k_axis, lhs_k, l_dt = (
                lhs_res["tensor"], lhs_res["pref"], lhs_res["k_axis"], lhs_res["k_dim"], lhs_res["eff_dtype"]
            )
            rhs_tn, rhs_pref, rhs_k_axis, rhs_k, r_dt = (
                rhs_res["tensor"], rhs_res["pref"], rhs_res["k_axis"], rhs_res["k_dim"], rhs_res["eff_dtype"]
            )
            if l_dt != r_dt and not (
                {l_dt, r_dt} <= {"f8e4m3", "f8e5m2"}
                or (l_dt in CONTRACT_DTYPES and r_dt in LOW_PREC_DTYPES)
                or (r_dt in CONTRACT_DTYPES and l_dt in LOW_PREC_DTYPES)
            ):
                raise BeanCompileError(
                    f"contract() operand dtype mismatch: {lhs_tn}:{l_dt} vs {rhs_tn}:{r_dt}"
                )
            if lhs_k != rhs_k:
                raise BeanCompileError(
                    f"contract() inner dimension mismatch: {lhs_tn}[axis {lhs_k_axis}] has K={lhs_k}, "
                    f"{rhs_tn}[axis {rhs_k_axis}] has K={rhs_k}"
                )
            km_inf = lhs_res["k_mask"] or rhs_res["k_mask"]
            contracts[e.node_id] = ContractInfo(
                node_id=e.node_id,
                lhs_tensor=lhs_tn,
                lhs_prefix_exprs=lhs_pref,
                rhs_tensor=rhs_tn,
                rhs_prefix_exprs=rhs_pref,
                k_dim=lhs_k,
                rhs_transposed=rhs_res["transposed"],
                lhs_k_axis=lhs_k_axis,
                rhs_k_axis=rhs_k_axis,
                lhs_transposed=lhs_res["transposed"],
                lhs_slice_range=lhs_res["slice_range"],
                rhs_slice_range=rhs_res["slice_range"],
                lhs_k_gather=lhs_res["k_gather"],
                rhs_k_gather=rhs_res["k_gather"],
                lhs_cast_dtype=lhs_res["cast_dtype"],
                rhs_cast_dtype=rhs_res["cast_dtype"],
                lhs_block_scale=lhs_res["block_scale"],
                rhs_block_scale=rhs_res["block_scale"],
                lhs_linear_view=lhs_res["linear_view"],
                rhs_linear_view=rhs_res["linear_view"],
                k_mask_pred=(km_inf[0] if km_inf is not None else None),
                k_mask_tensor=(km_inf[1] if km_inf is not None else None),
                all_slice_ranges=tuple(lhs_res.get("all_slice_ranges", ())) + tuple(rhs_res.get("all_slice_ranges", ())),
                k_mask_prefix_exprs=(km_inf[2] if km_inf is not None else []),
                k_mask_k_axis=(km_inf[3] if km_inf is not None else -1),
                k_mask_dim=(km_inf[4] if km_inf is not None else None),
            )
            return "f32"
        if isinstance(e, TupleExpr):
            ts = [check_expr(el, env, allow_fold=False) for el in e.elems]
            return "tuple:" + ",".join(ts)
        if isinstance(e, LetExpr):
            lenv = dict(env)
            for st in e.stmts:
                if not isinstance(st, LetStmt) or isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                    raise BeanCompileError("Only non-fold let-bindings are permitted inside branch-local block expressions")
                if len(st.targets) != 1:
                    raise BeanCompileError("Branch-local let-bindings must bind a single target")
                lenv[st.targets[0]] = check_expr(st.rhs, lenv, allow_fold=False)
            return check_expr(e.result, lenv, allow_fold=False)
        if isinstance(e, (TileFoldExpr, ScanFoldExpr)):
            is_scan = isinstance(e, ScanFoldExpr)
            if not allow_fold:
                raise BeanCompileError(f"{'scan_fold' if is_scan else 'tile_fold'} must appear directly as the RHS of a let-binding")
            if e.bound not in dim_set:
                raise BeanCompileError(f"Fold bound {e.bound!r} is not a declared tensor dimension")
            minfo = parse_monoid_info(e.monoid)
            if minfo.vec_dim is not None and minfo.vec_dim not in dim_set:
                raise BeanCompileError(f"Vector monoid dimension {minfo.vec_dim!r} is not a declared tensor dimension")
            if is_scan and any(t.startswith(("vec:", "ivec:")) for t in minfo.state_types):
                raise BeanCompileError(f"scan_fold requires scalar-state monoid, got {minfo.name}")
            monoids[e.node_id] = minfo
            fenv = dict(env)
            fenv[e.var] = f"idx:{e.bound}"
            if is_scan and e.reset_cond is not None:
                rc_t = check_expr(e.reset_cond, fenv, allow_fold=False)
                if rc_t != "bool":
                    raise BeanCompileError(f"scan_fold reset condition must be bool, got {rc_t}")
            for st in e.body_stmts:
                if not isinstance(st, LetStmt):
                    raise BeanCompileError("Only let-bindings are permitted inside fold body")
                check_stmt(st, fenv, depth=99)
            rt = check_expr(e.result, fenv, allow_fold=False)
            rt_inner = rt[4:] if rt.startswith("opt:") else rt

            def _check_comp_inputs(comps: Tuple[str, ...], parts: List[str]) -> None:
                pos = 0
                for comp in comps:
                    if comp == "OnlineSoftmax":
                        if pos + 1 >= len(parts):
                            raise BeanCompileError(f"{minfo.name} missing OnlineSoftmax inputs")
                        p0 = parts[pos][4:] if parts[pos].startswith("opt:") else parts[pos]
                        p1 = parts[pos + 1][4:] if parts[pos + 1].startswith("opt:") else parts[pos + 1]
                        if p0 != "lse_item" or p1 != f"vec:{minfo.vec_dim}":
                            raise BeanCompileError(
                                f"{minfo.name} OnlineSoftmax expects (lift_lse(score), vec:{minfo.vec_dim}), got ({parts[pos]}, {parts[pos+1]})"
                            )
                        pos += 2
                    elif comp == "SumVec":
                        p0 = parts[pos][4:] if parts[pos].startswith("opt:") else parts[pos]
                        if p0 != f"vec:{minfo.vec_dim}":
                            raise BeanCompileError(f"{minfo.name} SumVec expects vec:{minfo.vec_dim}, got {parts[pos]}")
                        pos += 1
                    elif comp == "OnlineLSE":
                        p0 = parts[pos][4:] if parts[pos].startswith("opt:") else parts[pos]
                        if p0 != "lse_item":
                            raise BeanCompileError(f"{minfo.name} OnlineLSE expects lift_lse(...), got {parts[pos]}")
                        pos += 1
                    elif comp in ("LinearRecurrence", "GRNDecay"):
                        if pos + 1 >= len(parts):
                            raise BeanCompileError(f"{minfo.name} {comp} requires 2 numeric inputs")
                        p0 = parts[pos][4:] if parts[pos].startswith("opt:") else parts[pos]
                        p1 = parts[pos + 1][4:] if parts[pos + 1].startswith("opt:") else parts[pos + 1]
                        if not (_is_numeric_type(p0) and _is_numeric_type(p1)):
                            raise BeanCompileError(
                                f"{minfo.name} {comp} expects 2 numeric inputs, got ({parts[pos]}, {parts[pos+1]})"
                            )
                        pos += 2
                    else:
                        # Sum, Prod, Max, Min, Welford, ArgMin, ArgMax, Entropy, TopK(K)
                        p0 = parts[pos][4:] if parts[pos].startswith("opt:") else parts[pos]
                        if not _is_numeric_type(p0):
                            raise BeanCompileError(f"{minfo.name} {comp} component must be numeric, got {parts[pos]}")
                        pos += 1

            if minfo.input_arity == 1:
                _check_comp_inputs(minfo.components, [rt_inner])
            else:
                if not rt_inner.startswith("tuple:"):
                    raise BeanCompileError(f"{minfo.name} expects a {minfo.input_arity}-tuple result, got {rt}")
                parts = rt_inner[len("tuple:"):].split(",")
                if len(parts) != minfo.input_arity:
                    raise BeanCompileError(f"{minfo.name} tuple arity mismatch: expected {minfo.input_arity}, got {len(parts)}")
                _check_comp_inputs(minfo.components, parts)

            if is_scan:
                scan_ts = [f"ivec:{e.bound}" if st_t == "i32" else f"vec:{e.bound}" for st_t in minfo.state_types]
                return "monoid_types:" + ";".join(scan_ts)
            return "monoid_types:" + ";".join(minfo.state_types)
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
        if isinstance(st, WhileTileStmt):
            if not isinstance(st.max_iters, int) or isinstance(st.max_iters, bool) or st.max_iters < 1:
                raise BeanCompileError(f"while_tile requires max_iters >= 1, got {st.max_iters!r}")
            if len(st.carry_updates) != len(st.carry_inits):
                raise BeanCompileError(
                    f"while_tile carry_updates count ({len(st.carry_updates)}) != carry_inits count ({len(st.carry_inits)})"
                )
            carry_types: List[Tuple[str, str]] = []
            seen_carries: Set[str] = set()
            for cname, init_expr in st.carry_inits:
                if cname in seen_carries:
                    raise BeanCompileError(f"Duplicate carry variable {cname!r} in while_tile")
                seen_carries.add(cname)
                init_t = check_expr(init_expr, env, allow_fold=False)
                if not _is_numeric_type(init_t):
                    raise BeanCompileError(
                        f"while_tile carry {cname!r} init must be numeric, got {init_t}"
                    )
                ct = "i32" if _is_int_type(init_t) else "f32"
                carry_types.append((cname, ct))

            wenv = dict(env)
            prev_sb: Optional[Tuple[str, Optional[int]]] = None
            if st.iter_var is not None:
                wenv[st.iter_var] = "i32"
                prev_sb = (st.iter_var, static_iter_bounds.get(st.iter_var))
                static_iter_bounds[st.iter_var] = int(st.max_iters)
            for cname, ct in carry_types:
                wenv[cname] = ct
            try:
                ct_cond = check_expr(st.cond, wenv, allow_fold=False)
                if ct_cond != "bool":
                    raise BeanCompileError(f"`while_tile` condition must be boolean, got {ct_cond}")
                for sub in st.body:
                    check_stmt(sub, wenv, depth + 1)
                for (cname, ct), (uname, upd_expr) in zip(carry_types, st.carry_updates):
                    if uname != cname:
                        raise BeanCompileError(
                            f"while_tile carry update name mismatch: expected {cname!r}, got {uname!r}"
                        )
                    ut = check_expr(upd_expr, wenv, allow_fold=False)
                    if not _is_numeric_type(ut):
                        raise BeanCompileError(
                            f"while_tile carry {cname!r} update must be numeric (compatible with {ct}), got {ut}"
                        )
            finally:
                if prev_sb is not None:
                    iv_name, old_lim = prev_sb
                    if old_lim is None:
                        static_iter_bounds.pop(iv_name, None)
                    else:
                        static_iter_bounds[iv_name] = old_lim
            # Preserve register-carried variables in enclosing env for post-loop reads (zero HBM traffic!)
            for cname, ct in carry_types:
                env[cname] = ct
            return
        if isinstance(st, LetStmt):
            rhs_t = check_expr(st.rhs, env, allow_fold=True)
            if rhs_t.startswith("monoid_types:"):
                t_list = rhs_t[len("monoid_types:"):].split(";")
                if len(st.targets) != len(t_list):
                    raise BeanCompileError(
                        f"Fold monoid state arity mismatch: expected {len(t_list)} targets, got {len(st.targets)}"
                    )
                for tgt, ty in zip(st.targets, t_list):
                    env[tgt] = ty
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
        assumptions=tuple(prog.assumptions),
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
