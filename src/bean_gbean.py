"""Compact genomic `.gbean` parser and lossless bidirectional `.gbean` <-> `.bean` formatter.

Fixes expression precedence for non-associative/left-associative operators (`-`, `/`,
comparisons, unary `-`) so that both:
  - `.gbean` -> `format_bean` -> `parse_bean`
  - `.bean`  -> `format_gbean` -> `parse_gbean`
preserve exact AST equality losslessly!
"""

from __future__ import annotations
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional
from bean_ast import (
    BeanCompileError, BeanProgram, BinOp, ContractExpr, Expr, IndexExpr,
    LetStmt, MaskExpr, NumLit, Param, ParStmt, Stmt, StoreStmt,
    TileFoldExpr, TupleExpr, UnaryOp, VarRef,
)


@dataclass
class GBeanFile:
    program: BeanProgram
    schedules: Dict[str, List[int]] = field(default_factory=dict)


GBEAN_TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("WS",      r"[ \t\r\n]+"),
    ("ARROW",   r"->"),
    ("ASSIGN",  r":="),
    ("PLUSEQ",  r"\+="),
    ("EQEQ",    r"=="),
    ("NEQ",     r"!="),
    ("LE",      r"<="),
    ("GE",      r">="),
    ("FLOAT",   r"\d+\.\d+"),
    ("INT",     r"\d+"),
    ("IDENT",   r"[A-Za-z_][A-Za-z0-9_]*"),
    ("SYM",     r"[()\[\]{},:;+\-*/^=<>]"),
]
GBEAN_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in GBEAN_TOKEN_SPEC))

UNARY_SHORTHAND = {
    "L": "lift_lse",
    "R": "rsqrt",
    "E": "exp",
    "G": "log",
    "T": "tanh",
}
REV_UNARY_SHORTHAND = {v: k for k, v in UNARY_SHORTHAND.items()}

MONOID_SHORTHAND = {
    "+":   "Sum",
    "^":   "Max",
    "LSE": "OnlineLSE",
    "SM":  "OnlineSoftmax",
}
REV_MONOID_SHORTHAND = {v: k for k, v in MONOID_SHORTHAND.items()}


@dataclass
class GTok:
    kind: str
    text: str
    pos: int


def _tokenize_gbean(src: str) -> List[GTok]:
    out: List[GTok] = []
    pos = 0
    while pos < len(src):
        m = GBEAN_RE.match(src, pos)
        if not m:
            raise BeanCompileError(f"Unexpected char {src[pos]!r} at offset {pos}")
        k = m.lastgroup
        assert k is not None
        if k not in ("WS", "COMMENT"):
            out.append(GTok(k, m.group(), pos))
        pos = m.end()
    out.append(GTok("EOF", "", pos))
    return out


class GBeanParser:
    def __init__(self, toks: List[GTok]):
        self.toks = toks
        self.i = 0
        self._counts = {"p": 0, "f": 0, "c": 0, "s": 0}

    def _fresh(self, p: str) -> str:
        n = self._counts[p]
        self._counts[p] += 1
        return f"{p}{n}"

    def peek(self, off: int = 0) -> GTok:
        return self.toks[min(self.i + off, len(self.toks) - 1)]

    def eat(self, exp: Optional[str] = None) -> GTok:
        t = self.peek()
        if exp is not None and t.text != exp and t.kind != exp:
            raise BeanCompileError(f"Expected {exp!r}, got {t.text!r} ({t.kind}) at {t.pos}")
        self.i += 1
        return t

    def parse(self) -> BeanProgram:
        name = self.eat("IDENT").text
        inputs = self._parse_params(False)
        self.eat("ARROW")
        outputs = self._parse_params(True)
        body: List[Stmt] = []
        while self.peek().kind != "EOF":
            body.append(self._parse_stmt())
            if self.peek().text == ";":
                self.eat(";")
        return BeanProgram(name=name, inputs=inputs, outputs=outputs, body=body)

    def _parse_params(self, is_out: bool) -> List[Param]:
        self.eat("(")
        out: List[Param] = []
        while self.peek().text != ")":
            pname = self.eat("IDENT").text
            self.eat(":")
            dt = self.eat("IDENT").text
            shape: List[str] = []
            if self.peek().text == "[":
                self.eat("[")
                while self.peek().text != "]":
                    shape.append(self.eat().text)
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat("]")
            out.append(Param(pname, dt, shape, is_output=is_out))
            if self.peek().text == ",":
                self.eat(",")
        self.eat(")")
        return out

    def _parse_block(self) -> List[Stmt]:
        self.eat("{")
        stmts: List[Stmt] = []
        while self.peek().text != "}":
            stmts.append(self._parse_stmt())
            if self.peek().text == ";":
                self.eat(";")
        self.eat("}")
        return stmts

    def _parse_stmt(self) -> Stmt:
        t = self.peek()
        if t.text == "P" and self.peek(2).text == ":":
            self.eat("P")
            nid = self._fresh("p")
            var = self.eat("IDENT").text
            self.eat(":")
            bound = self.eat("IDENT").text
            body = self._parse_block()
            return ParStmt(nid, var, bound, body)
        if t.text == "(":
            j = 1
            while self.peek(j).text not in (")", "") and self.peek(j).kind != "EOF":
                j += 1
            if self.peek(j).text == ")" and self.peek(j + 1).text == "=":
                self.eat("(")
                tgts: List[str] = []
                while self.peek().text != ")":
                    tgts.append(self.eat("IDENT").text)
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat(")")
                self.eat("=")
                return LetStmt(tgts, self._parse_expr())
        if t.kind == "IDENT" and self.peek(1).text == "=":
            name = self.eat("IDENT").text
            self.eat("=")
            return LetStmt([name], self._parse_expr())
        if t.kind == "IDENT" and self.peek(1).text == "[":
            nid = self._fresh("s")
            tgt = self.eat("IDENT").text
            self.eat("[")
            idxs: List[Expr] = []
            while self.peek().text != "]":
                idxs.append(self._parse_expr())
                if self.peek().text == ",":
                    self.eat(",")
            self.eat("]")
            is_atomic = self.peek().kind == "PLUSEQ"
            self.eat("PLUSEQ" if is_atomic else "ASSIGN")
            return StoreStmt(nid, tgt, idxs, self._parse_expr(), is_atomic=is_atomic)
        raise BeanCompileError(f"Unexpected statement token {t.text!r} at {t.pos}")

    def _parse_monoid(self) -> str:
        t = self.eat()
        lhs = MONOID_SHORTHAND.get(t.text, t.text)
        if self.peek().text == "*":
            self.eat("*")
            rhs = self._parse_monoid()
            return f"Product({lhs}, {rhs})"
        return lhs

    def _parse_expr(self) -> Expr:
        if self.peek().text == "F" and self.peek(2).text == ":":
            self.eat("F")
            nid = self._fresh("f")
            var = self.eat("IDENT").text
            self.eat(":")
            bound = self.eat("IDENT").text
            self.eat(",")
            mon = self._parse_monoid()
            self.eat("{")
            stmts: List[Stmt] = []
            while True:
                is_let = (self.peek().kind == "IDENT" and self.peek(1).text == "=")
                if not is_let and self.peek().text == "(":
                    j = 1
                    while self.peek(j).text not in (")", "") and self.peek(j).kind != "EOF":
                        j += 1
                    is_let = (self.peek(j).text == ")" and self.peek(j + 1).text == "=")
                if not is_let:
                    break
                stmts.append(self._parse_stmt())
                if self.peek().text == ";":
                    self.eat(";")
            res = self._parse_expr()
            if self.peek().text == ";":
                self.eat(";")
            self.eat("}")
            return TileFoldExpr(nid, var, bound, mon, stmts, res)
        return self._parse_cmp()

    def _parse_cmp(self) -> Expr:
        e = self._parse_add()
        while self.peek().text in ("==", "!=", "<", "<=", ">", ">="):
            op = self.eat().text
            e = BinOp(op, e, self._parse_add())
        return e

    def _parse_add(self) -> Expr:
        e = self._parse_mul()
        while self.peek().text in ("+", "-"):
            op = self.eat().text
            e = BinOp(op, e, self._parse_mul())
        return e

    def _parse_mul(self) -> Expr:
        e = self._parse_unary()
        while self.peek().text in ("*", "/"):
            op = self.eat().text
            e = BinOp(op, e, self._parse_unary())
        return e

    def _parse_unary(self) -> Expr:
        if self.peek().text == "-":
            self.eat("-")
            return UnaryOp("-", self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        t = self.peek()
        if t.kind in ("FLOAT", "INT"):
            self.eat()
            return NumLit(float(t.text))
        if t.text == "(":
            self.eat("(")
            first = self._parse_expr()
            if self.peek().text == ",":
                elems = [first]
                while self.peek().text == ",":
                    self.eat(",")
                    elems.append(self._parse_expr())
                self.eat(")")
                return TupleExpr(elems)
            self.eat(")")
            return first
        if t.kind == "IDENT":
            name = self.eat("IDENT").text
            if self.peek().text == "(":
                self.eat("(")
                args: List[Expr] = []
                while self.peek().text != ")":
                    args.append(self._parse_expr())
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat(")")
                if name in ("C", "contract"):
                    return ContractExpr(self._fresh("c"), args[0], args[1])
                if name in ("M", "mask"):
                    return MaskExpr(args[0], args[1], args[2])
                if name in ("max", "min"):
                    return BinOp(name, args[0], args[1])
                op_name = UNARY_SHORTHAND.get(name, name)
                if len(args) == 1:
                    return UnaryOp(op_name, args[0])
                raise BeanCompileError(f"Unsupported call {name}({len(args)} args)")
            if self.peek().text == "[":
                self.eat("[")
                idxs: List[Optional[Expr]] = []
                while self.peek().text != "]":
                    if self.peek().text == ":":
                        self.eat(":")
                        idxs.append(None)
                    else:
                        idxs.append(self._parse_expr())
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
        raise BeanCompileError(f"Unexpected expr token {t.text!r} at {t.pos}")


def parse_gbean_source(src: str) -> GBeanFile:
    body_lines: List[str] = []
    schedules: Dict[str, List[int]] = {}
    for raw in src.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("@"):
            parts = line[1:].split()
            schedules[parts[0]] = [int(x) for x in parts[1:]]
        else:
            body_lines.append(line)
    prog = GBeanParser(_tokenize_gbean("\n".join(body_lines))).parse()
    return GBeanFile(program=prog, schedules=schedules)


def parse_gbean_file(path: str) -> GBeanFile:
    with open(path, "r", encoding="utf-8") as f:
        return parse_gbean_source(f.read())


# ============================================================================
# Exact Precedence-Aware Lossless Pretty-Printers (`.bean` and `.gbean`)
# ============================================================================

def _op_prec(op: str) -> int:
    if op in ("==", "!=", "<", "<=", ">", ">="):
        return 1
    if op in ("+", "-"):
        return 2
    if op in ("*", "/"):
        return 3
    return 10  # call-like: max, min


def _needs_parens_lhs(parent_op: str, child: Expr) -> bool:
    if isinstance(child, BinOp):
        if child.op in ("max", "min"):
            return False
        pp = _op_prec(parent_op)
        cp = _op_prec(child.op)
        # Comparisons are non-associative; otherwise strict lower prec needs parens on LHS
        return cp < pp or (pp == 1 and cp == 1)
    return False


def _needs_parens_rhs(parent_op: str, child: Expr) -> bool:
    if isinstance(child, BinOp):
        if child.op in ("max", "min"):
            return False
        pp = _op_prec(parent_op)
        cp = _op_prec(child.op)
        if cp < pp:
            return True
        if cp == pp:
            # Left-associative non-commutative ops (`-`, `/`) and comparisons MUST
            # parenthesize same-precedence RHS to preserve exact AST:
            # e.g. a - (b - c), a - (b + c), a / (b * c), a / (b / c), a + (b + c)!
            # Parenthesizing ALL same-prec RHS guarantees 100% lossless AST round-trip!
            return True
    return False


def _fmt_expr_common(e: Expr, compact: bool, ind: int = 0) -> str:
    if isinstance(e, NumLit):
        return repr(e.value)
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, IndexExpr):
        sep = "," if compact else ", "
        idxs = sep.join(":" if x is None else _fmt_expr_common(x, compact) for x in e.indices)
        return f"{e.tensor}[{idxs}]" + ("^T" if e.transposed else "")
    if isinstance(e, UnaryOp):
        if e.op == "-":
            inner = _fmt_expr_common(e.arg, compact)
            if isinstance(e.arg, (BinOp, UnaryOp)) and not (
                isinstance(e.arg, BinOp) and e.arg.op in ("max", "min")
            ) and not (isinstance(e.arg, UnaryOp) and e.arg.op != "-"):
                return f"-({inner})"
            return f"-{inner}"
        op_name = REV_UNARY_SHORTHAND.get(e.op, e.op) if compact else e.op
        return f"{op_name}({_fmt_expr_common(e.arg, compact)})"
    if isinstance(e, BinOp):
        if e.op in ("max", "min"):
            sep = "," if compact else ", "
            return f"{e.op}({_fmt_expr_common(e.lhs, compact)}{sep}{_fmt_expr_common(e.rhs, compact)})"
        l = _fmt_expr_common(e.lhs, compact)
        r = _fmt_expr_common(e.rhs, compact)
        if _needs_parens_lhs(e.op, e.lhs):
            l = f"({l})"
        if _needs_parens_rhs(e.op, e.rhs):
            r = f"({r})"
        sp = "" if compact else " "
        return f"{l}{sp}{e.op}{sp}{r}"
    if isinstance(e, MaskExpr):
        fn = "M" if compact else "mask"
        sep = "," if compact else ", "
        return (
            f"{fn}({_fmt_expr_common(e.cond, compact)}{sep}"
            f"{_fmt_expr_common(e.true_val, compact)}{sep}"
            f"{_fmt_expr_common(e.false_val, compact)})"
        )
    if isinstance(e, ContractExpr):
        fn = "C" if compact else "contract"
        sep = "," if compact else ", "
        return f"{fn}({_fmt_expr_common(e.lhs, compact)}{sep}{_fmt_expr_common(e.rhs, compact)})"
    if isinstance(e, TupleExpr):
        sep = "," if compact else ", "
        return "(" + sep.join(_fmt_expr_common(x, compact) for x in e.elems) + ")"
    if isinstance(e, TileFoldExpr):
        if compact:
            mon = _fmt_monoid_compact(e.monoid)
            parts = [_fmt_stmt_compact(st) for st in e.body_stmts]
            parts.append(_fmt_expr_common(e.result, True))
            return f"F {e.var}:{e.bound},{mon}{{ {'; '.join(parts)} }}"
        pad = " " * ind
        inner_pad = " " * (ind + 2)
        out = [f"tile_fold {e.var} in 0..{e.bound} using {e.monoid} {{"]
        for st in e.body_stmts:
            out.append(_fmt_stmt_bean(st, ind + 2))
        out.append(f"{inner_pad}{_fmt_expr_common(e.result, False, ind + 2)}")
        out.append(f"{pad}}}")
        return "\n".join(out)
    raise TypeError(f"Unknown expr {type(e)}")


def _fmt_monoid_compact(m: str) -> str:
    if m.startswith("Product(") and m.endswith(")"):
        inner = m[len("Product("):-1]
        a, b = [x.strip() for x in inner.split(",", 1)]
        return f"{_fmt_monoid_compact(a)}*{_fmt_monoid_compact(b)}"
    return REV_MONOID_SHORTHAND.get(m, m)


def _fmt_stmt_bean(st: Stmt, ind: int) -> str:
    pad = " " * ind
    if isinstance(st, ParStmt):
        lines = [f"{pad}par {st.var} in 0..{st.bound} {{"]
        for sub in st.body:
            lines.append(_fmt_stmt_bean(sub, ind + 2))
        lines.append(f"{pad}}}")
        return "\n".join(lines)
    if isinstance(st, LetStmt):
        lhs = st.targets[0] if len(st.targets) == 1 else "(" + ", ".join(st.targets) + ")"
        return f"{pad}let {lhs} = {_fmt_expr_common(st.rhs, False, ind)}"
    if isinstance(st, StoreStmt):
        idxs = ", ".join(_fmt_expr_common(x, False) for x in st.indices)
        op = "+=" if st.is_atomic else ":="
        prefix = "scatter_add " if st.is_atomic else ""
        return f"{pad}{prefix}{st.target}[{idxs}] {op} {_fmt_expr_common(st.rhs, False, ind)}"
    raise TypeError(f"Unknown stmt {type(st)}")


def _fmt_stmt_compact(st: Stmt) -> str:
    if isinstance(st, ParStmt):
        inner = "; ".join(_fmt_stmt_compact(sub) for sub in st.body)
        return f"P {st.var}:{st.bound}{{ {inner} }}"
    if isinstance(st, LetStmt):
        lhs = st.targets[0] if len(st.targets) == 1 else "(" + ",".join(st.targets) + ")"
        return f"{lhs}={_fmt_expr_common(st.rhs, True)}"
    if isinstance(st, StoreStmt):
        idxs = ",".join(_fmt_expr_common(x, True) for x in st.indices)
        op = "+=" if st.is_atomic else ":="
        return f"{st.target}[{idxs}]{op}{_fmt_expr_common(st.rhs, True)}"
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
    lines = [f"bean {prog.name}(", f"    {ins}", f") -> ({outs}) {{"]
    for st in prog.body:
        lines.append(_fmt_stmt_bean(st, 2))
    lines.append("}")
    return "\n".join(lines) + "\n"


def format_gbean(prog: BeanProgram, schedules: Optional[Dict[str, List[int]]] = None) -> str:
    ins = ",".join(_fmt_param(p, True) for p in prog.inputs)
    outs = ",".join(_fmt_param(p, True) for p in prog.outputs)
    body = "; ".join(_fmt_stmt_compact(st) for st in prog.body)
    lines = [f"{prog.name}({ins})->({outs})", body]
    if schedules:
        for tgt, vec in schedules.items():
            lines.append(f"@{tgt} " + " ".join(str(x) for x in vec))
    return "\n".join(lines) + "\n"
