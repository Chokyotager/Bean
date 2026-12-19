"""Compact genomic `.gbean` parser and deterministic `.gbean` -> `.bean` translator.

A `.gbean` file encodes a Bean program in compact single-line combinator notation,
plus optional target schedule byte vectors (`@cuda ...`, `@cpu ...`):

  Combinator symbols:
    P v:N { ... }          -> par v in 0..N { ... }
    F v:N,MON { ... }      -> tile_fold v in 0..N using MON { ... }
      Monoids: + (Sum), ^ (Max), LSE (OnlineLSE), SM (OnlineSoftmax), A*B (Product(A, B))
    C(a, b)                -> contract(a, b)
    L(x)                   -> lift_lse(x)
    M(c, t, f)             -> mask(c, t, f)
    R(x) / E(x) / G(x)     -> rsqrt(x) / exp(x) / log(x)
    x = expr;              -> let x = expr
    Y[i] := expr;          -> Y[i] := expr
    @cuda q0 q1 ...        -> optional compact schedule byte vector
"""

from __future__ import annotations
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple
from bean_ast import (
    BeanProgram, BinOp, ContractExpr, Expr, IndexExpr, LetStmt, MaskExpr,
    NumLit, Param, ParStmt, Stmt, StoreStmt, TileFoldExpr, TupleExpr,
    UnaryOp, VarRef,
)


@dataclass
class GBeanFile:
    program: BeanProgram
    schedules: Dict[str, List[int]] = field(default_factory=dict)


# ============================================================================
# Lexer & Parser for Compact `.gbean`
# ============================================================================

GBEAN_TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("WS",      r"[ \t\r\n]+"),
    ("ARROW",   r"->"),
    ("ASSIGN",  r":="),
    ("PLUSEQ",  r"\+="),
    ("EQEQ",    r"=="),
    ("FLOAT",   r"\d+\.\d+"),
    ("INT",     r"\d+"),
    ("IDENT",   r"[A-Za-z_][A-Za-z0-9_]*"),
    ("SYM",     r"[()\[\]{},:;+\-*/^=]"),
]
GBEAN_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in GBEAN_TOKEN_SPEC))

UNARY_SHORTHAND = {
    "L": "lift_lse",
    "R": "rsqrt",
    "E": "exp",
    "G": "log",
}

MONOID_SHORTHAND = {
    "+":   "Sum",
    "^":   "Max",
    "LSE": "OnlineLSE",
    "SM":  "OnlineSoftmax",
}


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
            raise SyntaxError(f"Unexpected char {src[pos]!r} at offset {pos}")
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
            raise SyntaxError(f"Expected {exp!r}, got {t.text!r} ({t.kind}) at {t.pos}")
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
        if t.text == "P":
            self.eat("P")
            nid = self._fresh("p")
            var = self.eat("IDENT").text
            self.eat(":")
            bound = self.eat("IDENT").text
            body = self._parse_block()
            return ParStmt(nid, var, bound, body)
        # Tuple binding: `(a, b, c) = expr`
        if t.text == "(":
            # Lookahead to distinguish tuple-let from expression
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
        # Scalar binding: `x = expr`
        if t.kind == "IDENT" and self.peek(1).text == "=":
            name = self.eat("IDENT").text
            self.eat("=")
            return LetStmt([name], self._parse_expr())
        # Store: `Y[i, j] := expr` or `Y[i] += expr`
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
        raise SyntaxError(f"Unexpected statement token {t.text!r} at {t.pos}")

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
                # Check if next is a let binding (`id =` or `(id,...) =`)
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
        return self._parse_eq()

    def _parse_eq(self) -> Expr:
        e = self._parse_add()
        while self.peek().kind == "EQEQ":
            self.eat("EQEQ")
            e = BinOp("==", e, self._parse_add())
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
                op_name = UNARY_SHORTHAND.get(name, name)
                if len(args) == 1:
                    return UnaryOp(op_name, args[0])
                raise SyntaxError(f"Unsupported call {name}({len(args)} args)")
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
        raise SyntaxError(f"Unexpected expr token {t.text!r} at {t.pos}")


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
# Deterministic AST -> Human-Readable `.bean` Pretty-Printer
# ============================================================================

def _fmt_expr(e: Expr, ind: int = 0) -> str:
    if isinstance(e, NumLit):
        return str(e.value)
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, IndexExpr):
        idxs = ", ".join(":" if x is None else _fmt_expr(x) for x in e.indices)
        return f"{e.tensor}[{idxs}]" + ("^T" if e.transposed else "")
    if isinstance(e, UnaryOp):
        if e.op == "-":
            return f"-{_fmt_expr(e.arg)}"
        return f"{e.op}({_fmt_expr(e.arg)})"
    if isinstance(e, BinOp):
        l = _fmt_expr(e.lhs)
        r = _fmt_expr(e.rhs)
        if isinstance(e.lhs, BinOp) and e.op in ("*", "/") and e.lhs.op in ("+", "-"):
            l = f"({l})"
        if isinstance(e.rhs, BinOp) and e.op in ("*", "/") and e.rhs.op in ("+", "-"):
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
            out.append(_fmt_stmt(st, ind + 2))
        out.append(f"{inner_pad}{_fmt_expr(e.result, ind + 2)}")
        out.append(f"{pad}}}")
        return "\n".join(out)
    raise TypeError(f"Unknown expr {type(e)}")


def _fmt_stmt(st: Stmt, ind: int) -> str:
    pad = " " * ind
    if isinstance(st, ParStmt):
        lines = [f"{pad}par {st.var} in 0..{st.bound} {{"]
        for sub in st.body:
            lines.append(_fmt_stmt(sub, ind + 2))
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


def _fmt_param(p: Param) -> str:
    if p.shape:
        return f"{p.name}: {p.dtype}[{', '.join(p.shape)}]"
    return f"{p.name}: {p.dtype}"


def format_bean(prog: BeanProgram) -> str:
    ins = ",\n    ".join(_fmt_param(p) for p in prog.inputs)
    outs = ", ".join(_fmt_param(p) for p in prog.outputs)
    lines = [f"bean {prog.name}(", f"    {ins}", f") -> ({outs}) {{"]
    for st in prog.body:
        lines.append(_fmt_stmt(st, 2))
    lines.append("}")
    return "\n".join(lines) + "\n"
