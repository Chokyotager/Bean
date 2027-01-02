"""Structured, Typed, Validated Symbolic Launch Expressions & ABI Metadata for Bean v0.7.

Replaces brittle manual string parsing of `LaunchMeta.grid_expr` with a deterministic,
stdlib-only, overflow-checked symbolic integer expression AST (`SymExpr`) — with ZERO
use of Python `eval()` or unrestricted host-language execution.

Public API:
  - `LaunchResolutionError`
  - `SymExpr`, `SymConst`, `SymVar`, `SymNeg`, `SymBinOp`
  - `parse_sym_expr(text) -> SymExpr`
  - `eval_sym_expr(expr, dims, ...) -> int`
  - `TensorLayoutMeta`, `ArgABIMeta`, `HardwareLaunchLimits`
  - `CUDA_LAUNCH_LIMITS`, `ROCM_LAUNCH_LIMITS`, `CPU_LAUNCH_LIMITS`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from bean_ast import BeanCompileError


class LaunchResolutionError(BeanCompileError):
    """Raised on missing dimensions, overflow, divide-by-zero, or invalid hardware launch configs."""


# ============================================================================
# 1. Typed Symbolic Integer Expression AST
# ============================================================================

@dataclass(frozen=True)
class SymExpr:
    """Base class for bounded, pure symbolic integer launch expressions."""

    def free_vars(self) -> Set[str]:
        raise NotImplementedError

    def format(self) -> str:
        raise NotImplementedError

    def node_count(self) -> int:
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "SymExpr":
        kind = d.get("kind")
        if kind == "const":
            return SymConst(int(d["value"]))
        if kind == "var":
            return SymVar(str(d["name"]))
        if kind == "neg":
            return SymNeg(SymExpr.from_dict(d["arg"]))
        if kind == "binop":
            return SymBinOp(
                str(d["op"]),
                SymExpr.from_dict(d["lhs"]),
                SymExpr.from_dict(d["rhs"]),
            )
        raise LaunchResolutionError(f"Unknown SymExpr dict kind {kind!r}")


@dataclass(frozen=True)
class SymConst(SymExpr):
    value: int

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise LaunchResolutionError(f"SymConst requires an int, got {type(self.value).__name__}")

    def free_vars(self) -> Set[str]:
        return set()

    def format(self) -> str:
        return str(self.value)

    def node_count(self) -> int:
        return 1

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": "const", "value": self.value}


@dataclass(frozen=True)
class SymVar(SymExpr):
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.name):
            raise LaunchResolutionError(f"Invalid symbolic dimension identifier {self.name!r}")

    def free_vars(self) -> Set[str]:
        return {self.name}

    def format(self) -> str:
        return self.name

    def node_count(self) -> int:
        return 1

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": "var", "name": self.name}


@dataclass(frozen=True)
class SymNeg(SymExpr):
    arg: SymExpr

    def free_vars(self) -> Set[str]:
        return self.arg.free_vars()

    def format(self) -> str:
        return f"(-{self.arg.format()})"

    def node_count(self) -> int:
        return 1 + self.arg.node_count()

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": "neg", "arg": self.arg.to_dict()}


_VALID_SYM_BINOPS = frozenset({"+", "-", "*", "//", "%", "cdiv", "min", "max"})


@dataclass(frozen=True)
class SymBinOp(SymExpr):
    op: str
    lhs: SymExpr
    rhs: SymExpr

    def __post_init__(self) -> None:
        if self.op not in _VALID_SYM_BINOPS:
            raise LaunchResolutionError(
                f"Unsupported SymBinOp {self.op!r}; expected one of {sorted(_VALID_SYM_BINOPS)}"
            )

    def free_vars(self) -> Set[str]:
        return self.lhs.free_vars() | self.rhs.free_vars()

    def format(self) -> str:
        if self.op in ("cdiv", "min", "max"):
            return f"{self.op}({self.lhs.format()}, {self.rhs.format()})"
        return f"({self.lhs.format()} {self.op} {self.rhs.format()})"

    def node_count(self) -> int:
        return 1 + self.lhs.node_count() + self.rhs.node_count()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "binop",
            "op": self.op,
            "lhs": self.lhs.to_dict(),
            "rhs": self.rhs.to_dict(),
        }


# ============================================================================
# 2. Safe Recursive-Descent Parser (No eval / exec!)
# ============================================================================

_SYM_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<INT>[0-9]+)"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<FDIV>//)"
    r"|(?P<OP>[+\-*/%(),])"
    r"|(?P<BAD>.)"
    r")"
)

_ALLOWED_FUNCS = frozenset({"cdiv", "ceil_div", "min", "max", "floor_div"})


class _SymParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens: List[Tuple[str, str]] = []
        pos = 0
        while pos < len(text):
            m = _SYM_TOKEN_RE.match(text, pos)
            if m is None:
                raise LaunchResolutionError(f"Failed to tokenize launch expression {text!r} at {pos}")
            kind = m.lastgroup
            val = m.group(kind) if kind else ""
            if kind == "BAD":
                raise LaunchResolutionError(
                    f"Illegal character {val!r} in symbolic launch expression {text!r}"
                )
            if kind is not None:
                self.tokens.append((kind, val))
            pos = m.end()
        self.idx = 0

    def _peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def _eat(self, expected_val: Optional[str] = None) -> Tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise LaunchResolutionError(f"Unexpected end of launch expression {self.text!r}")
        if expected_val is not None and tok[1] != expected_val:
            raise LaunchResolutionError(
                f"Expected {expected_val!r}, got {tok[1]!r} in launch expression {self.text!r}"
            )
        self.idx += 1
        return tok

    def parse(self) -> SymExpr:
        if not self.tokens:
            raise LaunchResolutionError("Empty symbolic launch expression")
        expr = self._parse_add()
        if self._peek() is not None:
            raise LaunchResolutionError(
                f"Unexpected trailing token {self._peek()[1]!r} in launch expression {self.text!r}"
            )
        return expr

    def _parse_add(self) -> SymExpr:
        lhs = self._parse_mul()
        while True:
            tok = self._peek()
            if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
                self._eat()
                rhs = self._parse_mul()
                lhs = SymBinOp(tok[1], lhs, rhs)
            else:
                break
        return lhs

    def _parse_mul(self) -> SymExpr:
        lhs = self._parse_unary()
        while True:
            tok = self._peek()
            if tok is not None and (
                (tok[0] == "FDIV") or (tok[0] == "OP" and tok[1] in ("*", "/", "%"))
            ):
                self._eat()
                op = "//" if tok[1] in ("/", "//") else tok[1]
                rhs = self._parse_unary()
                lhs = SymBinOp(op, lhs, rhs)
            else:
                break
        return lhs

    def _parse_unary(self) -> SymExpr:
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] == "-":
            self._eat()
            return SymNeg(self._parse_unary())
        if tok is not None and tok[0] == "OP" and tok[1] == "+":
            self._eat()
            return self._parse_unary()
        return self._parse_primary()

    def _parse_primary(self) -> SymExpr:
        tok = self._peek()
        if tok is None:
            raise LaunchResolutionError(f"Unexpected end of launch expression {self.text!r}")
        if tok[0] == "INT":
            self._eat()
            return SymConst(int(tok[1]))
        if tok[0] == "OP" and tok[1] == "(":
            self._eat("(")
            inner = self._parse_add()
            self._eat(")")
            return inner
        if tok[0] == "IDENT":
            name = self._eat()[1]
            nxt = self._peek()
            if nxt is not None and nxt[0] == "OP" and nxt[1] == "(":
                if name not in _ALLOWED_FUNCS:
                    raise LaunchResolutionError(
                        f"Unsupported function {name!r} in launch expression {self.text!r}; "
                        f"allowed: {sorted(_ALLOWED_FUNCS)}"
                    )
                self._eat("(")
                arg1 = self._parse_add()
                self._eat(",")
                arg2 = self._parse_add()
                self._eat(")")
                op_map = {"cdiv": "cdiv", "ceil_div": "cdiv", "floor_div": "//", "min": "min", "max": "max"}
                return SymBinOp(op_map[name], arg1, arg2)
            return SymVar(name)
        raise LaunchResolutionError(
            f"Unexpected token {tok[1]!r} in launch expression {self.text!r}"
        )


def parse_sym_expr(expr: Union[str, int, SymExpr]) -> SymExpr:
    """Parse a string, int, or SymExpr into a validated typed SymExpr (zero eval)."""
    if isinstance(expr, SymExpr):
        return expr
    if isinstance(expr, bool):
        raise LaunchResolutionError("Boolean is not a valid symbolic launch expression")
    if isinstance(expr, int):
        return SymConst(expr)
    if isinstance(expr, str):
        return _SymParser(expr).parse()
    raise LaunchResolutionError(f"Unsupported launch expression type: {type(expr).__name__}")


# ============================================================================
# 3. Overflow-Checked Deterministic Evaluation
# ============================================================================

INT32_MAX = (1 << 31) - 1
INT64_MAX = (1 << 63) - 1
INT64_MIN = -(1 << 63)


def _check_bounds(val: int, min_val: int, max_val: int, ctx: str) -> int:
    if val < min_val or val > max_val:
        raise LaunchResolutionError(
            f"Launch arithmetic overflow in {ctx}: value {val} outside [{min_val}, {max_val}]"
        )
    return val


def eval_sym_expr(
    expr: Union[str, int, SymExpr],
    dims: Mapping[str, int],
    *,
    max_nodes: int = 256,
    min_val: int = INT64_MIN,
    max_val: int = INT64_MAX,
    require_nonneg_dims: bool = True,
) -> int:
    """Deterministically evaluate a SymExpr with strict missing-dim & overflow detection."""
    se = parse_sym_expr(expr)
    if se.node_count() > max_nodes:
        raise LaunchResolutionError(
            f"Symbolic launch expression exceeds node budget ({se.node_count()} > {max_nodes})"
        )

    needed = sorted(se.free_vars())
    missing = [v for v in needed if v not in dims]
    if missing:
        raise LaunchResolutionError(
            f"Missing symbolic dimension(s) {missing} for launch expression {se.format()!r}; "
            f"provided dims={sorted(dims.keys())}"
        )

    norm_dims: Dict[str, int] = {}
    for v in needed:
        raw = dims[v]
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise LaunchResolutionError(
                f"Dimension {v!r} must be an int, got {type(raw).__name__} ({raw!r})"
            )
        if require_nonneg_dims and raw < 0:
            raise LaunchResolutionError(f"Dimension {v!r} must be non-negative, got {raw}")
        _check_bounds(raw, min_val, max_val, f"dim {v!r}")
        norm_dims[v] = raw

    def _ev(node: SymExpr) -> int:
        if isinstance(node, SymConst):
            return _check_bounds(node.value, min_val, max_val, "const")
        if isinstance(node, SymVar):
            return norm_dims[node.name]
        if isinstance(node, SymNeg):
            return _check_bounds(-_ev(node.arg), min_val, max_val, "neg")
        if isinstance(node, SymBinOp):
            lv = _ev(node.lhs)
            rv = _ev(node.rhs)
            op = node.op
            if op == "+":
                return _check_bounds(lv + rv, min_val, max_val, "+")
            if op == "-":
                return _check_bounds(lv - rv, min_val, max_val, "-")
            if op == "*":
                return _check_bounds(lv * rv, min_val, max_val, "*")
            if op == "//":
                if rv == 0:
                    raise LaunchResolutionError(f"Division by zero in launch expression {se.format()!r}")
                # C integer truncation toward zero on non-negative matches floor division
                if lv >= 0 and rv > 0:
                    res = lv // rv
                else:
                    # Match C truncated integer division for negative operands consistently
                    res = int(lv / rv) if abs(lv) < (1 << 53) else (
                        (lv // rv) if (lv < 0) == (rv < 0) else -((-lv) // rv if lv < 0 else lv // (-rv))
                    )
                return _check_bounds(res, min_val, max_val, "//")
            if op == "%":
                if rv == 0:
                    raise LaunchResolutionError(f"Modulo by zero in launch expression {se.format()!r}")
                return _check_bounds(lv % rv, min_val, max_val, "%")
            if op == "cdiv":
                if rv <= 0:
                    raise LaunchResolutionError(
                        f"cdiv divisor must be positive in launch expression {se.format()!r}, got {rv}"
                    )
                if lv < 0:
                    raise LaunchResolutionError(
                        f"cdiv dividend must be non-negative in launch expression {se.format()!r}, got {lv}"
                    )
                return _check_bounds((lv + rv - 1) // rv, min_val, max_val, "cdiv")
            if op == "min":
                return min(lv, rv)
            if op == "max":
                return max(lv, rv)
        raise LaunchResolutionError(f"Unsupported SymExpr node {type(node).__name__}")

    return _ev(se)


# ============================================================================
# 4. Hardware Launch Limits & Structured ABI / Layout Metadata
# ============================================================================

@dataclass(frozen=True)
class HardwareLaunchLimits:
    target: str
    max_grid_x: int
    max_grid_y: int
    max_grid_z: int
    max_block_x: int
    max_block_y: int
    max_block_z: int
    max_threads_per_block: int
    max_shared_memory_bytes: int


CUDA_LAUNCH_LIMITS = HardwareLaunchLimits(
    target="cuda",
    max_grid_x=INT32_MAX,
    max_grid_y=65535,
    max_grid_z=65535,
    max_block_x=1024,
    max_block_y=1024,
    max_block_z=64,
    max_threads_per_block=1024,
    max_shared_memory_bytes=227 * 1024,  # sm_90 max configurable dynamic SMEM
)

ROCM_LAUNCH_LIMITS = HardwareLaunchLimits(
    target="rocm",
    max_grid_x=INT32_MAX,
    max_grid_y=65535,
    max_grid_z=65535,
    max_block_x=1024,
    max_block_y=1024,
    max_block_z=1024,
    max_threads_per_block=1024,
    max_shared_memory_bytes=64 * 1024,
)

CPU_LAUNCH_LIMITS = HardwareLaunchLimits(
    target="cpu",
    max_grid_x=INT64_MAX,
    max_grid_y=INT64_MAX,
    max_grid_z=INT64_MAX,
    max_block_x=INT32_MAX,
    max_block_y=INT32_MAX,
    max_block_z=INT32_MAX,
    max_threads_per_block=INT32_MAX,
    max_shared_memory_bytes=INT64_MAX,
)


def default_launch_limits(target: str) -> HardwareLaunchLimits:
    t = target.lower()
    if t == "cuda":
        return CUDA_LAUNCH_LIMITS
    if t in ("rocm", "hip"):
        return ROCM_LAUNCH_LIMITS
    return CPU_LAUNCH_LIMITS


@dataclass(frozen=True)
class TensorLayoutMeta:
    name: str
    dtype: str
    shape: Tuple[str, ...]
    strides: Optional[Tuple[str, ...]] = None
    contiguous: bool = True
    alignment_bytes: int = 4
    role: str = "input"  # "input" | "output" | "state" | "workspace"

    def element_count_expr(self) -> SymExpr:
        if not self.shape:
            return SymConst(1)
        acc: SymExpr = parse_sym_expr(self.shape[0])
        for d in self.shape[1:]:
            acc = SymBinOp("*", acc, parse_sym_expr(d))
        return acc

    def resolve_num_elements(self, dims: Mapping[str, int]) -> int:
        return eval_sym_expr(self.element_count_expr(), dims, min_val=0)


@dataclass(frozen=True)
class ArgABIMeta:
    """Structured ABI specification for a compiled Bean kernel entry point."""

    kernel_name: str
    target: str
    tensors: Tuple[TensorLayoutMeta, ...]
    scalars: Tuple[Tuple[str, str], ...]  # (name, dtype)
    dim_args: Tuple[str, ...]
    uses_atomic: bool = False
    atomic_outputs: Tuple[str, ...] = ()
    workspace_bytes_expr: Optional[SymExpr] = None
    assumptions: Tuple[Tuple[str, str, int], ...] = ()
    preparation_required: bool = False
    dependencies: Tuple[str, ...] = ()

    def resolve_workspace_bytes(self, dims: Mapping[str, int]) -> int:
        if self.workspace_bytes_expr is None:
            return 0
        return eval_sym_expr(self.workspace_bytes_expr, dims, min_val=0)

    def validate_assumptions(self, dims: Mapping[str, int]) -> None:
        for dim, op, val in self.assumptions:
            if dim not in dims:
                raise LaunchResolutionError(
                    f"Missing assumed dimension {dim!r} for kernel {self.kernel_name!r}"
                )
            actual = int(dims[dim])
            if op == "mod" and (val < 1 or actual % val != 0):
                raise LaunchResolutionError(
                    f"Dimension contract violated for {self.kernel_name!r}: {dim}={actual} fails {dim} % {val} == 0"
                )
            if op == "ge" and actual < val:
                raise LaunchResolutionError(
                    f"Dimension contract violated for {self.kernel_name!r}: {dim}={actual} fails {dim} >= {val}"
                )
