"""Bean AST and recursive-descent parser for standalone `.bean` programs (stdlib only)."""

from __future__ import annotations
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple


class BeanCompileError(Exception):
    """Raised on any syntax, type, shape, capability, or unsupported-expression violation."""


# ============================================================================
# AST Nodes (Pure, Unquantized MathIR — Zero Schedule Knobs!)
# ============================================================================

@dataclass(eq=True)
class Param:
    name: str
    dtype: str                  # f32, f16, bf16, i32
    shape: List[str]            # empty list => scalar param (e.g. eps: f32)
    is_output: bool = False
    is_state: bool = False


@dataclass(eq=True)
class OracleDecl:
    name: str
    arg_dtype: str              # f32
    arg_dim: str                # e.g. D
    ret_dtype: str = "f32"


@dataclass(frozen=True)
class AssumeClause:
    """Optional runtime/compile-time dimension contract on a BeanProgram.

    Supported clauses:
      - `op == "mod"`: `DIM % CONST == 0` (CONST >= 1)
      - `op == "ge"`:  `DIM >= CONST`     (CONST >= 1)
    """
    dim: str
    op: str                     # "mod" | "ge"
    value: int

    def format_clause(self) -> str:
        if self.op == "mod":
            return f"{self.dim} % {self.value} == 0"
        if self.op == "ge":
            return f"{self.dim} >= {self.value}"
        raise ValueError(f"Unsupported AssumeClause op {self.op!r}")

    def check_runtime(self, dims: Dict[str, int]) -> bool:
        if self.dim not in dims:
            return False
        actual = int(dims[self.dim])
        if self.op == "mod":
            return self.value >= 1 and (actual % self.value) == 0
        if self.op == "ge":
            return actual >= self.value
        return False


@dataclass(eq=True)
class Expr:
    pass


@dataclass(eq=True)
class NumLit(Expr):
    value: float


@dataclass(eq=True)
class AbsentExpr(Expr):
    """Explicit absent reduction contribution representing the exact monoid identity `M.empty`."""
    pass


@dataclass(eq=True)
class VarRef(Expr):
    name: str


@dataclass(eq=True)
class SliceRange(Expr):
    """Explicit bounded/strided contraction slice `lo..hi` or `lo..hi:stride`."""
    start: Optional[Expr] = None
    stop: Optional[Expr] = None
    step: Optional[Expr] = None


def _is_k_gather_slice(ix: Optional[Expr]) -> bool:
    return (
        isinstance(ix, SafeIdxExpr)
        and ix.op == "clamp_idx"
        and isinstance(ix.expr, IndexExpr)
        and ix.expr.is_slice
    )


@dataclass(eq=True)
class IndexExpr(Expr):
    tensor: str
    indices: List[Optional[Expr]]  # None represents `:`, SliceRange represents `lo..hi[:step]`, or k_gather clamp_idx
    transposed: bool = False

    @property
    def slice_axes(self) -> List[int]:
        """Return all axis indices containing a `:`, `SliceRange`, or `k_gather` slice."""
        return [
            i for i, ix in enumerate(self.indices)
            if ix is None or isinstance(ix, SliceRange) or _is_k_gather_slice(ix)
        ]

    @property
    def is_slice(self) -> bool:
        """Return True iff at least one index is a contraction slice."""
        return any(
            ix is None or isinstance(ix, SliceRange) or _is_k_gather_slice(ix)
            for ix in self.indices
        )


@dataclass(eq=True)
class UnaryOp(Expr):
    op: str                     # '-', 'exp', 'log', 'rsqrt', 'sqrt', 'tanh', 'abs', 'f32', 'lift_lse'
    arg: Expr


@dataclass(eq=True)
class BinOp(Expr):
    op: str                     # '+', '-', '*', '/', '==', '!=', '<', '<=', '>', '>=', 'max', 'min'
    lhs: Expr
    rhs: Expr


@dataclass(eq=True)
class MaskExpr(Expr):
    cond: Expr
    true_val: Expr
    false_val: Expr


@dataclass(eq=True)
class LetExpr(Expr):
    """Semantics-preserving branch-local sequential let bindings returning `result`.
    Evaluated strictly lazily only when the enclosing expression/branch is entered."""
    stmts: List[LetStmt]
    result: Expr


@dataclass(eq=True)
class ClampExpr(Expr):
    expr: Expr
    lo: Expr
    hi: Expr


@dataclass(eq=True)
class OuterExpr(Expr):
    lhs: Expr
    rhs: Expr


@dataclass(eq=True)
class PermuteExpr(Expr):
    tensor: str
    perm: List[int]


@dataclass(eq=True)
class ScanFoldExpr(Expr):
    node_id: str
    var: str
    bound: str
    monoid: str
    body_stmts: List[Stmt]
    result: Expr
    reset_cond: Optional[Expr] = None
    inclusive: bool = True
    reverse: bool = False


@dataclass(eq=True)
class SortExpr(Expr):
    op: str                     # 'sort_asc' | 'sort_desc' | 'argsort_asc' | 'argsort_desc'
    expr: Expr


@dataclass(eq=True)
class BlockScaleExpr(Expr):
    """Explicit `1 x BK` sub-warp block-scaled operand view: `block_scale(expr, scale, block_size)`."""
    expr: Expr
    scale: Expr
    block_size: int


@dataclass(eq=True)
class ContractSp24Expr(Expr):
    """Explicit 2:4 structured-sparse contraction: `contract_sp24(A_nz, A_meta_u32, B)`."""
    node_id: str
    a_nz: Expr
    a_meta: Expr
    b: Expr


@dataclass(eq=True)
class ContractExpr(Expr):
    node_id: str
    lhs: Expr
    rhs: Expr


@dataclass(eq=True)
class TupleExpr(Expr):
    elems: List[Expr]


@dataclass(eq=True)
class TileFoldExpr(Expr):
    node_id: str
    var: str
    bound: str
    monoid: str                 # 'Sum', 'Max', 'OnlineLSE', 'OnlineSoftmax(D)', 'SumVec(D)', 'Product(A, B)'
    body_stmts: List[Stmt]
    result: Expr


@dataclass(eq=True)
class RandExpr(Expr):
    op: str                     # 'rand_u01' | 'rand_norm' | 'rand_idx'
    seed: Expr
    stream: Expr
    step: Expr
    bound_dim: Optional[str] = None


@dataclass(eq=True)
class SafeIdxExpr(Expr):
    op: str                     # 'clamp_idx' | 'wrap_idx'
    expr: Expr
    bound_dim: str


@dataclass(eq=True)
class GatherExpr(Expr):
    tensor: str
    indices: List[Expr]


@dataclass(eq=True)
class PopOpExpr(Expr):
    op: str                     # 'argmin' | 'argmax' | 'reduce_min' | 'reduce_max' | 'reduce_mean' | 'reduce_sum' | 'rank_of'
    tensor: str
    arg: Optional[Expr] = None


@dataclass(eq=True)
class OracleCallExpr(Expr):
    oracle: str
    arg: Expr


@dataclass(eq=True)
class BitOpExpr(Expr):
    op: str                     # 'bfe' | 'bfi' | 'fshl' | 'fshr' | 'warp_lut'
    args: List[Expr]


@dataclass(eq=True)
class Stmt:
    pass


@dataclass(eq=True)
class LetStmt(Stmt):
    targets: List[str]
    rhs: Expr


@dataclass(eq=True)
class StoreStmt(Stmt):
    node_id: str
    target: str
    indices: List[Expr]
    rhs: Expr
    is_atomic: bool = False


@dataclass(eq=True)
class ParStmt(Stmt):
    node_id: str
    var: str
    bound: str
    body: List[Stmt]


@dataclass(eq=True)
class ForStmt(Stmt):
    node_id: str
    var: str
    bound: str
    body: List[Stmt]


@dataclass(eq=True)
class IfStmt(Stmt):
    node_id: str
    cond: Expr
    then_body: List[Stmt]
    else_body: List[Stmt] = field(default_factory=list)


@dataclass(eq=True)
class WhileTileStmt(Stmt):
    node_id: str
    cond: Expr
    max_iters: int
    body: List[Stmt]
    iter_var: Optional[str] = None
    carry_inits: List[Tuple[str, Expr]] = field(default_factory=list)
    carry_updates: List[Tuple[str, Expr]] = field(default_factory=list)


@dataclass(eq=True)
class BeanProgram:
    name: str
    inputs: List[Param]
    outputs: List[Param]
    body: List[Stmt]
    states: List[Param] = field(default_factory=list)
    oracles: List[OracleDecl] = field(default_factory=list)
    assumptions: List[AssumeClause] = field(default_factory=list)

    def all_params(self) -> List[Param]:
        return self.inputs + self.states + self.outputs

    def dim_symbols(self) -> List[str]:
        seen: List[str] = []
        for p in self.all_params():
            for d in p.shape:
                if not d.isdigit() and d not in seen:
                    seen.append(d)
        for o in self.oracles:
            if not o.arg_dim.isdigit() and o.arg_dim not in seen:
                seen.append(o.arg_dim)
        return seen

    @property
    def is_algorithmic(self) -> bool:
        if self.states or self.oracles:
            return True
        def has_for(stmts: List[Stmt]) -> bool:
            for s in stmts:
                if isinstance(s, ForStmt):
                    return True
                if isinstance(s, ParStmt) and has_for(s.body):
                    return True
                if isinstance(s, WhileTileStmt) and has_for(s.body):
                    return True
                if isinstance(s, IfStmt) and (has_for(s.then_body) or has_for(s.else_body)):
                    return True
            return False
        def has_if(stmts: List[Stmt]) -> bool:
            for s in stmts:
                if isinstance(s, IfStmt):
                    return True
                if isinstance(s, (ParStmt, WhileTileStmt)) and has_if(s.body):
                    return True
            return False
        def has_contract_expr(e: Expr) -> bool:
            if isinstance(e, ContractExpr):
                return True
            if isinstance(e, BinOp):
                return has_contract_expr(e.lhs) or has_contract_expr(e.rhs)
            if isinstance(e, UnaryOp):
                return has_contract_expr(e.arg)
            if isinstance(e, BitOpExpr):
                return any(has_contract_expr(a) for a in e.args)
            if isinstance(e, MaskExpr):
                return has_contract_expr(e.cond) or has_contract_expr(e.true_val) or has_contract_expr(e.false_val)
            if isinstance(e, ClampExpr):
                return has_contract_expr(e.expr) or has_contract_expr(e.lo) or has_contract_expr(e.hi)
            if isinstance(e, LetExpr):
                return any(has_contract_expr(st.rhs) for st in e.stmts) or has_contract_expr(e.result)
            if isinstance(e, TupleExpr):
                return any(has_contract_expr(el) for el in e.elems)
            if isinstance(e, TileFoldExpr):
                return has_contract_stmts(e.body_stmts) or has_contract_expr(e.result)
            return False
        def has_contract_stmts(stmts: List[Stmt]) -> bool:
            for s in stmts:
                if isinstance(s, (LetStmt, StoreStmt)) and has_contract_expr(s.rhs):
                    return True
                if isinstance(s, ParStmt) and has_contract_stmts(s.body):
                    return True
                if isinstance(s, WhileTileStmt):
                    if (
                        has_contract_expr(s.cond)
                        or any(has_contract_expr(ce) for _, ce in s.carry_inits)
                        or any(has_contract_expr(ue) for _, ue in s.carry_updates)
                        or has_contract_stmts(s.body)
                    ):
                        return True
                if isinstance(s, IfStmt) and (has_contract_stmts(s.then_body) or has_contract_stmts(s.else_body)):
                    return True
            return False
        if has_for(self.body):
            return True
        if has_if(self.body):
            if has_contract_stmts(self.body):
                return False
            return True
        return False


# ============================================================================
# Lexer & Recursive-Descent Parser
# ============================================================================

TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("WS",      r"[ \t\r\n]+"),
    ("ARROW",   r"->"),
    ("DOTDOT",  r"\.\."),
    ("ASSIGN",  r":="),
    ("PLUSEQ",  r"\+="),
    ("EQEQ",    r"=="),
    ("NEQ",     r"!="),
    ("LE",      r"<="),
    ("GE",      r">="),
    ("AND",     r"&&"),
    ("OR",      r"\|\|"),
    ("FLOAT",   r"\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+"),
    ("INT",     r"\d+"),
    ("IDENT",   r"[A-Za-z_][A-Za-z0-9_]*"),
    ("SYM",     r"[()\[\]{},:+\-*/%^=<>!]"),
]
TOKEN_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in TOKEN_SPEC))


@dataclass
class Token:
    kind: str
    text: str
    pos: int
    newline_before: bool = False


def tokenize(src: str) -> List[Token]:
    out: List[Token] = []
    pos = 0
    saw_nl = False
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise BeanCompileError(f"Unexpected character {src[pos]!r} at offset {pos}")
        kind = m.lastgroup
        assert kind is not None
        txt = m.group()
        if kind in ("WS", "COMMENT"):
            if "\n" in txt:
                saw_nl = True
        else:
            out.append(Token(kind, txt, pos, newline_before=saw_nl))
            saw_nl = False
        pos = m.end()
    out.append(Token("EOF", "", pos, newline_before=saw_nl))
    return out


class BeanParser:
    def __init__(self, tokens: List[Token]):
        self.toks = tokens
        self.i = 0
        self._counts = {"p": 0, "f": 0, "sf": 0, "c": 0, "s": 0, "l": 0, "if": 0, "wt": 0}
        self._oracle_names: set[str] = set()

    def _fresh(self, prefix: str) -> str:
        idx = self._counts.get(prefix, 0)
        self._counts[prefix] = idx + 1
        return f"{prefix}{idx}"

    def peek(self, offset: int = 0) -> Token:
        j = min(self.i + offset, len(self.toks) - 1)
        return self.toks[j]

    def eat(self, expected: Optional[str] = None) -> Token:
        tok = self.peek()
        if expected is not None and tok.text != expected and tok.kind != expected:
            raise BeanCompileError(
                f"Expected {expected!r}, got {tok.text!r} ({tok.kind}) at offset {tok.pos}"
            )
        self.i += 1
        return tok

    def parse_program(self) -> BeanProgram:
        self.eat("bean")
        name = self.eat("IDENT").text
        inputs = self.parse_param_list(is_output=False, is_state=False)
        states: List[Param] = []
        oracles: List[OracleDecl] = []
        while self.peek().text in ("state", "oracle"):
            if self.peek().text == "state":
                self.eat("state")
                states = self.parse_param_list(is_output=False, is_state=True)
            elif self.peek().text == "oracle":
                self.eat("oracle")
                oracles = self.parse_oracle_list()
                self._oracle_names = {o.name for o in oracles}
        self.eat("ARROW")
        outputs = self.parse_param_list(is_output=True, is_state=False)
        assumptions: List[AssumeClause] = []
        if self.peek().kind == "IDENT" and self.peek().text == "assume":
            self.eat("assume")
            assumptions = self.parse_assume_clauses()
        body = self.parse_block()
        self.eat("EOF")
        return BeanProgram(
            name=name, inputs=inputs, outputs=outputs, body=body,
            states=states, oracles=oracles, assumptions=assumptions,
        )

    def parse_assume_clauses(self) -> List[AssumeClause]:
        clauses: List[AssumeClause] = []
        if self.peek().kind != "IDENT":
            tok = self.peek()
            raise BeanCompileError(
                f"Expected dimension identifier in assume clause, got {tok.text!r} ({tok.kind}) at offset {tok.pos}"
            )
        while True:
            dim_tok = self.eat("IDENT")
            op_tok = self.peek()
            if op_tok.text == "%":
                self.eat("%")
                val_tok = self.eat("INT")
                val = int(val_tok.text)
                if val <= 0:
                    raise BeanCompileError(
                        f"assume modulo constant must be >= 1, got {val} at offset {val_tok.pos}"
                    )
                self.eat("EQEQ")
                rhs_tok = self.eat("INT")
                if int(rhs_tok.text) != 0:
                    raise BeanCompileError(
                        f"assume modulo clause must end with '== 0', got '== {rhs_tok.text}' at offset {rhs_tok.pos}"
                    )
                clauses.append(AssumeClause(dim=dim_tok.text, op="mod", value=val))
            elif op_tok.kind == "GE":
                self.eat("GE")
                val_tok = self.eat("INT")
                val = int(val_tok.text)
                if val <= 0:
                    raise BeanCompileError(
                        f"assume lower bound must be >= 1, got {val} at offset {val_tok.pos}"
                    )
                clauses.append(AssumeClause(dim=dim_tok.text, op="ge", value=val))
            else:
                raise BeanCompileError(
                    f"Expected '%' or '>=' in assume clause for {dim_tok.text!r}, "
                    f"got {op_tok.text!r} ({op_tok.kind}) at offset {op_tok.pos}"
                )
            if self.peek().text == ",":
                self.eat(",")
                continue
            break
        return clauses

    def parse_oracle_list(self) -> List[OracleDecl]:
        self.eat("(")
        out: List[OracleDecl] = []
        while self.peek().text != ")":
            oname = self.eat("IDENT").text
            self.eat("(")
            _arg_name = self.eat("IDENT").text
            self.eat(":")
            arg_dt = self.eat("IDENT").text
            self.eat("[")
            arg_dim = self.eat().text
            self.eat("]")
            self.eat(")")
            self.eat("ARROW")
            ret_dt = self.eat("IDENT").text
            out.append(OracleDecl(name=oname, arg_dtype=arg_dt, arg_dim=arg_dim, ret_dtype=ret_dt))
            if self.peek().text == ",":
                self.eat(",")
        self.eat(")")
        return out

    def parse_param_list(self, is_output: bool, is_state: bool = False) -> List[Param]:
        self.eat("(")
        params: List[Param] = []
        while self.peek().text != ")":
            pname = self.eat("IDENT").text
            self.eat(":")
            dtype = self.eat("IDENT").text
            shape: List[str] = []
            if self.peek().text == "[":
                self.eat("[")
                while self.peek().text != "]":
                    t = self.eat()
                    if t.kind not in ("IDENT", "INT"):
                        raise BeanCompileError(f"Expected dimension in shape, got {t.text!r}")
                    shape.append(t.text)
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat("]")
            params.append(Param(pname, dtype, shape, is_output=is_output, is_state=is_state))
            if self.peek().text == ",":
                self.eat(",")
        self.eat(")")
        return params

    def parse_block(self) -> List[Stmt]:
        self.eat("{")
        stmts: List[Stmt] = []
        while self.peek().text != "}":
            stmts.append(self.parse_stmt())
        self.eat("}")
        return stmts

    def parse_stmt(self) -> Stmt:
        t = self.peek()
        if t.text == "par":
            self.eat("par")
            nid = self._fresh("p")
            var = self.eat("IDENT").text
            self.eat("in")
            self.eat("0")
            self.eat("DOTDOT")
            bound = self.eat("IDENT").text
            body = self.parse_block()
            return ParStmt(nid, var, bound, body)
        if t.text == "for":
            self.eat("for")
            nid = self._fresh("l")
            var = self.eat("IDENT").text
            self.eat("in")
            self.eat("0")
            self.eat("DOTDOT")
            btok = self.eat()
            if btok.kind not in ("IDENT", "INT"):
                raise BeanCompileError(f"Bounded `for` requires dimension/int bound, got {btok.text!r}")
            body = self.parse_block()
            return ForStmt(nid, var, btok.text, body)
        if t.text == "if":
            self.eat("if")
            nid = self._fresh("if")
            cond = self.parse_expr()
            then_b = self.parse_block()
            else_b: List[Stmt] = []
            if self.peek().text == "else":
                self.eat("else")
                else_b = self.parse_block()
            return IfStmt(nid, cond, then_b, else_b)
        if t.text == "while_tile":
            return self.parse_while_tile()
        if t.text == "let":
            self.eat("let")
            targets: List[str] = []
            if self.peek().text == "(":
                self.eat("(")
                while self.peek().text != ")":
                    targets.append(self.eat("IDENT").text)
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat(")")
            else:
                targets.append(self.eat("IDENT").text)
            self.eat("=")
            rhs = self.parse_expr()
            return LetStmt(targets, rhs)
        if t.text == "scatter_add":
            self.eat("scatter_add")
            return self.parse_store(is_atomic=True)
        if t.text == "scatter":
            self.eat("scatter")
            return self.parse_store(is_atomic=False)
        return self.parse_store(is_atomic=False)

    _BUILTIN_CALL_NAMES = frozenset({
        "contract", "mask", "clamp", "outer", "permute",
        "sort_asc", "sort_desc", "argsort_asc", "argsort_desc",
        "max", "min", "floordiv", "idiv", "mod", "pow",
        "quant_i8", "quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1",
        "dequant", "dequant_mxfp4", "dequant_nvfp4",
        "pack_i4x2", "pack_f4e2m1x2", "straight_through",
        "bit_and", "bit_or", "bit_xor", "bit_not", "shl", "shr",
        "rand_u01", "rand_norm", "rand_idx", "clamp_idx", "wrap_idx",
        "gather", "argmin", "argmax", "reduce_min", "reduce_max",
        "reduce_mean", "reduce_sum", "rank_of",
        "bfe", "bfi", "fshl", "fshr", "warp_lut",
        "exp", "log", "log1p", "expm1", "sqrt", "rsqrt",
        "tanh", "sigmoid", "softplus", "logsigmoid",
        "abs", "erf", "sin", "cos", "floor", "ceil", "round", "trunc",
        "isfinite", "isnan", "isinf",
        "f32", "f16", "bf16", "f8e4m3", "f8e5m2", "f4e2m1",
        "i8", "u8", "i32", "u32", "popc", "e8m0_scale",
        "unpack_i4_lo", "unpack_i4_hi", "unpack_f4_lo", "unpack_f4_hi",
        "lift_lse", "stop_grad", "absent",
    })

    def _parse_carry_clause(self) -> List[Tuple[str, Expr]]:
        self.eat("carry")
        self.eat("(")
        inits: List[Tuple[str, Expr]] = []
        seen: set[str] = set()
        while self.peek().text != ")":
            cname = self.eat("IDENT").text
            if cname in seen:
                raise BeanCompileError(f"Duplicate carry variable {cname!r} in while_tile")
            seen.add(cname)
            self.eat("=")
            cexpr = self.parse_expr()
            inits.append((cname, cexpr))
            if self.peek().text == ",":
                self.eat(",")
        self.eat(")")
        return inits

    def _looks_like_indexed_while_header(self) -> bool:
        t0 = self.peek(0)
        if t0.kind != "IDENT" or t0.text == "carry":
            return False
        t1 = self.peek(1)
        if t1.text == "in" or t1.text == "carry":
            return True
        if t1.text == "(" and t0.text not in self._BUILTIN_CALL_NAMES and t0.text not in self._oracle_names:
            # Verify the token immediately after the matching `)` is `max_iters` or `carry`
            depth = 0
            k = 1
            while True:
                tk = self.peek(k)
                if tk.kind == "EOF":
                    return False
                if tk.text == "(":
                    depth += 1
                elif tk.text == ")":
                    depth -= 1
                    if depth == 0:
                        after = self.peek(k + 1)
                        return after.text in ("max_iters", "carry", "{")
                k += 1
        return False

    def parse_while_tile(self) -> WhileTileStmt:
        self.eat("while_tile")
        nid = self._fresh("wt")
        iter_var: Optional[str] = None
        max_iters: Optional[int] = None
        carry_inits: List[Tuple[str, Expr]] = []

        if self._looks_like_indexed_while_header():
            iter_var = self.eat("IDENT").text
            if self.peek().text == "in":
                self.eat("in")
                self.eat("0")
                self.eat("DOTDOT")
                mi_tok = self.eat("INT")
                max_iters = int(mi_tok.text)
                if max_iters < 1:
                    raise BeanCompileError(
                        f"while_tile requires max_iters >= 1, got {max_iters} at offset {mi_tok.pos}"
                    )

        if self.peek().text == "carry":
            carry_inits = self._parse_carry_clause()

        if self.peek().text == "(":
            self.eat("(")
            cond = self.parse_expr()
            self.eat(")")
        else:
            cond = self.parse_expr()

        if max_iters is None:
            self.eat("max_iters")
            mi_tok = self.eat("INT")
            max_iters = int(mi_tok.text)
            if max_iters < 1:
                raise BeanCompileError(
                    f"while_tile requires max_iters >= 1, got {max_iters} at offset {mi_tok.pos}"
                )

        if self.peek().text == "carry":
            if carry_inits:
                raise BeanCompileError("Duplicate carry (...) clause on while_tile")
            carry_inits = self._parse_carry_clause()

        self.eat("{")
        body: List[Stmt] = []
        upd_exprs: Optional[List[Expr]] = None
        while self.peek().text != "}":
            if self.peek().text == "continue_with":
                if upd_exprs is not None:
                    raise BeanCompileError("Duplicate continue_with (...) clause in while_tile")
                self.eat("continue_with")
                self.eat("(")
                upd_exprs = []
                while self.peek().text != ")":
                    upd_exprs.append(self.parse_expr())
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat(")")
                if self.peek().text != "}":
                    raise BeanCompileError("continue_with (...) must be the final clause in while_tile body")
                break
            body.append(self.parse_stmt())
        self.eat("}")

        carry_updates: List[Tuple[str, Expr]] = []
        if carry_inits:
            if upd_exprs is None or len(upd_exprs) != len(carry_inits):
                got_n = 0 if upd_exprs is None else len(upd_exprs)
                raise BeanCompileError(
                    f"while_tile carry_updates count ({got_n}) must match carry_inits count ({len(carry_inits)})"
                )
            carry_updates = [(cn, ue) for (cn, _), ue in zip(carry_inits, upd_exprs)]
        elif upd_exprs is not None:
            if len(upd_exprs) != 0:
                raise BeanCompileError("continue_with (...) requires a carry (...) clause on while_tile")

        return WhileTileStmt(
            nid, cond, max_iters, body,
            iter_var=iter_var, carry_inits=carry_inits, carry_updates=carry_updates,
        )

    def parse_store(self, is_atomic: bool) -> StoreStmt:
        nid = self._fresh("s")
        target = self.eat("IDENT").text
        self.eat("[")
        indices: List[Expr] = []
        while self.peek().text != "]":
            indices.append(self.parse_expr())
            if self.peek().text == ",":
                self.eat(",")
        self.eat("]")
        self.eat("PLUSEQ" if is_atomic else "ASSIGN")
        rhs = self.parse_expr()
        return StoreStmt(nid, target, indices, rhs, is_atomic=is_atomic)

    def parse_expr(self) -> Expr:
        if self.peek().text == "tile_fold":
            return self.parse_tile_fold()
        if self.peek().text in ("scan_fold", "tile_scan"):
            return self.parse_scan_fold()
        return self.parse_binop(1)

    _BINOP_PREC: Dict[str, int] = {
        "||": 1,
        "&&": 2,
        "==": 3, "!=": 3, "<": 3, "<=": 3, ">": 3, ">=": 3,
        "+": 4, "-": 4,
        "*": 5, "/": 5, "%": 5,
    }

    def parse_binop(self, min_prec: int) -> Expr:
        # Iterative unary prefix parsing + precedence-climbing binary parsing:
        # uses 1 stack frame across all precedence levels (instead of 6) so deeply
        # nested expanded `.bean` expressions never hit Python's recursion limit.
        e = self.parse_unary()
        while True:
            tok = self.peek()
            tok_txt = tok.text
            if tok_txt == "-" and tok.newline_before:
                break
            prec = self._BINOP_PREC.get(tok_txt, 0)
            if prec < min_prec:
                break
            self.eat()
            op = "mod" if tok_txt == "%" else tok_txt
            rhs = self.parse_binop(prec + 1)
            e = BinOp(op, e, rhs)
        return e

    def parse_tile_fold(self) -> TileFoldExpr:
        self.eat("tile_fold")
        nid = self._fresh("f")
        var = self.eat("IDENT").text
        self.eat("in")
        self.eat("0")
        self.eat("DOTDOT")
        bound = self.eat("IDENT").text
        self.eat("using")
        monoid = self.parse_monoid_name()
        self.eat("{")
        body_stmts: List[Stmt] = []
        while self.peek().text == "let":
            body_stmts.append(self.parse_stmt())
        res = self.parse_expr()
        self.eat("}")
        return TileFoldExpr(nid, var, bound, monoid, body_stmts, res)

    def parse_scan_fold(self) -> ScanFoldExpr:
        kw = self.eat("IDENT").text
        if kw not in ("scan_fold", "tile_scan"):
            raise BeanCompileError(f"Expected scan_fold or tile_scan, got {kw!r}")
        nid = self._fresh("sf")
        inclusive = True
        reverse = False
        # Optional modifiers in either order: `inclusive` | `exclusive`, `forward` | `reverse`
        while self.peek().text in ("inclusive", "exclusive", "forward", "reverse"):
            mod = self.eat("IDENT").text
            if mod == "inclusive":
                inclusive = True
            elif mod == "exclusive":
                inclusive = False
            elif mod == "forward":
                reverse = False
            elif mod == "reverse":
                reverse = True
        var = self.eat("IDENT").text
        self.eat("in")
        self.eat("0")
        self.eat("DOTDOT")
        bound = self.eat("IDENT").text
        reset_cond: Optional[Expr] = None
        if self.peek().text in ("reset", "reset_if"):
            self.eat("IDENT")
            reset_cond = self.parse_binop(1)
        self.eat("using")
        monoid = self.parse_monoid_name()
        self.eat("{")
        body_stmts: List[Stmt] = []
        while self.peek().text == "let":
            body_stmts.append(self.parse_stmt())
        res = self.parse_expr()
        self.eat("}")
        return ScanFoldExpr(
            nid, var, bound, monoid, body_stmts, res,
            reset_cond=reset_cond, inclusive=inclusive, reverse=reverse,
        )

    def parse_monoid_name(self) -> str:
        t = self.peek()
        if t.kind == "INT":
            return self.eat("INT").text
        name = self.eat("IDENT").text
        if self.peek().text == "(":
            self.eat("(")
            args: List[str] = []
            while self.peek().text != ")":
                args.append(self.parse_monoid_name())
                if self.peek().text == ",":
                    self.eat(",")
            self.eat(")")
            return f"{name}({', '.join(args)})"
        return name

    def parse_unary(self) -> Expr:
        ops: List[str] = []
        while self.peek().text in ("-", "!"):
            ops.append(self.eat().text)
        e = self.parse_primary()
        if self.peek().text == "^":
            self.eat("^")
            self.eat("T")
            e = _mark_view_transposed(e)
        for op in reversed(ops):
            e = UnaryOp(op, e)
        return e

    def parse_primary(self) -> Expr:
        t = self.peek()
        if t.kind in ("FLOAT", "INT"):
            self.eat()
            return NumLit(float(t.text))
        if t.text == "{":
            self.eat("{")
            let_stmts: List[LetStmt] = []
            while self.peek().text == "let":
                st = self.parse_stmt()
                if not isinstance(st, LetStmt):
                    raise BeanCompileError("Only let-bindings are permitted inside a branch-local block expression")
                let_stmts.append(st)
            res = self.parse_expr()
            self.eat("}")
            return LetExpr(let_stmts, res)
        if t.text == "(":
            self.eat("(")
            first = self.parse_expr()
            if self.peek().text == ",":
                elems = [first]
                while self.peek().text == ",":
                    self.eat(",")
                    elems.append(self.parse_expr())
                self.eat(")")
                return TupleExpr(elems)
            self.eat(")")
            return first
        if t.kind == "IDENT":
            name = self.eat("IDENT").text
            if name == "absent":
                if self.peek().text == "(" and not self.peek().newline_before:
                    self.eat("(")
                    self.eat(")")
                return AbsentExpr()
            if self.peek().text == "(" and not self.peek().newline_before:
                self.eat("(")
                args: List[Expr] = []
                while self.peek().text != ")":
                    args.append(self.parse_expr())
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat(")")
                if name == "contract":
                    if len(args) != 2:
                        raise BeanCompileError("contract() takes exactly 2 arguments")
                    return ContractExpr(self._fresh("c"), args[0], args[1])
                if name == "contract_sp24":
                    if len(args) != 3:
                        raise BeanCompileError("contract_sp24(A_nz, A_meta_u32, B) takes exactly 3 arguments")
                    return ContractSp24Expr(self._fresh("c"), args[0], args[1], args[2])
                if name == "block_scale":
                    if len(args) != 3 or not isinstance(args[2], NumLit) or args[2].value != int(args[2].value) or int(args[2].value) < 1:
                        raise BeanCompileError("block_scale(expr, scale, block_size) requires 3 arguments with positive integer block_size")
                    return BlockScaleExpr(args[0], args[1], int(args[2].value))
                if name == "mask":
                    if len(args) != 3:
                        raise BeanCompileError("mask() takes exactly 3 arguments")
                    return MaskExpr(args[0], args[1], args[2])
                if name == "clamp":
                    if len(args) != 3:
                        raise BeanCompileError("clamp(x, lo, hi) takes exactly 3 arguments")
                    return ClampExpr(args[0], args[1], args[2])
                if name == "outer":
                    if len(args) != 2:
                        raise BeanCompileError("outer(u, v) takes exactly 2 vector arguments")
                    return OuterExpr(args[0], args[1])
                if name == "permute":
                    if len(args) < 2 or not isinstance(args[0], VarRef):
                        raise BeanCompileError("permute(Tensor, a0, ...) requires a tensor and integer axes")
                    perm_axes: List[int] = []
                    for a in args[1:]:
                        if not isinstance(a, NumLit) or a.value != int(a.value):
                            raise BeanCompileError("permute() axis arguments must be integer literals")
                        perm_axes.append(int(a.value))
                    return PermuteExpr(args[0].name, perm_axes)
                if name in ("sort_asc", "sort_desc", "argsort_asc", "argsort_desc"):
                    if len(args) != 1:
                        raise BeanCompileError(f"{name}(vec) takes exactly 1 vector argument")
                    return SortExpr(name, args[0])
                if name in (
                    "max", "min", "floordiv", "idiv", "mod", "pow",
                    "quant_i8", "quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1",
                    "dequant", "dequant_mxfp4", "dequant_nvfp4",
                    "pack_i4x2", "pack_f4e2m1x2",
                    "straight_through",
                    "bit_and", "bit_or", "bit_xor", "shl", "shr",
                ):
                    if len(args) != 2:
                        raise BeanCompileError(f"{name}() takes exactly 2 arguments")
                    op_name = "floordiv" if name == "idiv" else name
                    return BinOp(op_name, args[0], args[1])
                if name in ("rand_u01", "rand_norm"):
                    if len(args) != 3:
                        raise BeanCompileError(f"{name}(seed, stream, step) takes 3 arguments")
                    return RandExpr(name, args[0], args[1], args[2], None)
                if name == "rand_idx":
                    if len(args) != 4 or not isinstance(args[3], VarRef):
                        raise BeanCompileError("rand_idx(seed, stream, step, Dim) requires 4 arguments with a dimension symbol")
                    return RandExpr(name, args[0], args[1], args[2], args[3].name)
                if name in ("clamp_idx", "wrap_idx"):
                    if len(args) != 2 or not isinstance(args[1], VarRef):
                        raise BeanCompileError(f"{name}(expr, Dim) requires 2 arguments with a dimension symbol")
                    return SafeIdxExpr(name, args[0], args[1].name)
                if name == "gather":
                    if len(args) < 2 or not isinstance(args[0], VarRef):
                        raise BeanCompileError("gather(Tensor, idx0, ...) requires a tensor name and >= 1 index")
                    return GatherExpr(args[0].name, args[1:])
                if name in ("argmin", "argmax", "reduce_min", "reduce_max", "reduce_mean", "reduce_sum"):
                    if len(args) != 1 or not isinstance(args[0], VarRef):
                        raise BeanCompileError(f"{name}(Tensor) requires 1 tensor argument")
                    return PopOpExpr(name, args[0].name, None)
                if name == "rank_of":
                    if len(args) != 2 or not isinstance(args[0], VarRef):
                        raise BeanCompileError("rank_of(Tensor, idx) requires 2 arguments")
                    return PopOpExpr(name, args[0].name, args[1])
                if name == "bfe":
                    if len(args) != 3:
                        raise BeanCompileError("bfe(x, pos, width) takes exactly 3 arguments")
                    return BitOpExpr("bfe", args)
                if name == "bfi":
                    if len(args) != 4:
                        raise BeanCompileError("bfi(dst, src, pos, width) takes exactly 4 arguments")
                    return BitOpExpr("bfi", args)
                if name in ("fshl", "fshr"):
                    if len(args) != 3:
                        raise BeanCompileError(f"{name}(hi, lo, shift) takes exactly 3 arguments")
                    return BitOpExpr(name, args)
                if name == "warp_lut":
                    if len(args) != 2:
                        raise BeanCompileError("warp_lut(val, lane) takes exactly 2 arguments")
                    return BitOpExpr("warp_lut", args)
                if name in self._oracle_names:
                    if len(args) != 1:
                        raise BeanCompileError(f"Oracle {name}(vec) takes exactly 1 vector argument")
                    return OracleCallExpr(name, args[0])
                if len(args) == 1:
                    return UnaryOp(name, args[0])
                raise BeanCompileError(f"Unsupported call {name}({len(args)} args)")
            if self.peek().text == "[":
                self.eat("[")
                idxs: List[Optional[Expr]] = []
                while self.peek().text != "]":
                    if self.peek().text == ":":
                        self.eat(":")
                        idxs.append(None)
                    else:
                        first_ix = self.parse_expr()
                        if self.peek().kind == "DOTDOT":
                            self.eat("DOTDOT")
                            stop_ix = self.parse_expr()
                            step_ix: Optional[Expr] = None
                            if self.peek().text == ":":
                                self.eat(":")
                                step_ix = self.parse_expr()
                            idxs.append(SliceRange(start=first_ix, stop=stop_ix, step=step_ix))
                        else:
                            idxs.append(first_ix)
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat("]")
                trans = False
                if self.peek().text == "^":
                    self.eat("^")
                    self.eat("T")
                    trans = True
                return IndexExpr(name, idxs, transposed=trans)
            return VarRef(name)
        raise BeanCompileError(f"Unexpected token {t.text!r} ({t.kind}) at offset {t.pos}")


def _mark_view_transposed(e: Expr) -> Expr:
    if isinstance(e, IndexExpr):
        return IndexExpr(e.tensor, e.indices, transposed=True)
    if isinstance(e, BlockScaleExpr):
        return BlockScaleExpr(_mark_view_transposed(e.expr), e.scale, e.block_size)
    if isinstance(e, ClampExpr):
        return ClampExpr(_mark_view_transposed(e.expr), e.lo, e.hi)
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _mark_view_transposed(e.arg))
    if isinstance(e, MaskExpr):
        return MaskExpr(e.cond, _mark_view_transposed(e.true_val), e.false_val if isinstance(e.false_val, AbsentExpr) else _mark_view_transposed(e.false_val))
    if isinstance(e, BinOp):
        return BinOp(e.op, _mark_view_transposed(e.lhs), _mark_view_transposed(e.rhs))
    return e


def parse_assume_clauses_source(src: str) -> List[AssumeClause]:
    p = BeanParser(tokenize(src))
    clauses = p.parse_assume_clauses()
    p.eat("EOF")
    return clauses


def parse_bean_source(src: str) -> BeanProgram:
    return BeanParser(tokenize(src)).parse_program()


def parse_bean_file(path: str) -> BeanProgram:
    with open(path, "r", encoding="utf-8") as f:
        return parse_bean_source(f.read())
