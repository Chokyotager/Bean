"""Bean AST and recursive-descent parser for standalone `.bean` programs (stdlib only)."""

from __future__ import annotations
from dataclasses import dataclass, field
import re
from typing import List, Optional, Tuple, Union


# ============================================================================
# AST Nodes (Pure, Unquantized MathIR — Zero Schedule Knobs!)
# ============================================================================

@dataclass
class Param:
    name: str
    dtype: str                  # f32, f16, bf16, i32
    shape: List[str]            # empty list => scalar param (e.g. eps: f32)
    is_output: bool = False


@dataclass
class Expr:
    pass


@dataclass
class NumLit(Expr):
    value: float


@dataclass
class VarRef(Expr):
    name: str


@dataclass
class IndexExpr(Expr):
    tensor: str
    indices: List[Optional[Expr]]  # None represents slice `:`
    transposed: bool = False


@dataclass
class UnaryOp(Expr):
    op: str                     # '-', 'exp', 'log', 'rsqrt', 'sqrt', 'f32', 'lift_lse'
    arg: Expr


@dataclass
class BinOp(Expr):
    op: str                     # '+', '-', '*', '/', '=='
    lhs: Expr
    rhs: Expr


@dataclass
class MaskExpr(Expr):
    cond: Expr
    true_val: Expr
    false_val: Expr


@dataclass
class ContractExpr(Expr):
    node_id: str
    lhs: Expr
    rhs: Expr


@dataclass
class TupleExpr(Expr):
    elems: List[Expr]


@dataclass
class TileFoldExpr(Expr):
    node_id: str
    var: str
    bound: str
    monoid: str                 # 'Sum', 'Max', 'OnlineLSE', 'Product(OnlineLSE, Sum)'
    body_stmts: List[Stmt]
    result: Expr


@dataclass
class Stmt:
    pass


@dataclass
class LetStmt(Stmt):
    targets: List[str]          # ['ss'] or ['m', 'l', 'z_tgt']
    rhs: Expr


@dataclass
class StoreStmt(Stmt):
    node_id: str
    target: str
    indices: List[Expr]
    rhs: Expr
    is_atomic: bool = False


@dataclass
class ParStmt(Stmt):
    node_id: str
    var: str
    bound: str
    body: List[Stmt]


@dataclass
class BeanProgram:
    name: str
    inputs: List[Param]
    outputs: List[Param]
    body: List[Stmt]

    def all_params(self) -> List[Param]:
        return self.inputs + self.outputs

    def dim_symbols(self) -> List[str]:
        seen: List[str] = []
        for p in self.all_params():
            for d in p.shape:
                if not d.isdigit() and d not in seen:
                    seen.append(d)
        return seen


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
    ("FLOAT",   r"\d+\.\d+"),
    ("INT",     r"\d+"),
    ("IDENT",   r"[A-Za-z_][A-Za-z0-9_]*"),
    ("SYM",     r"[()\[\]{},:+\-*/^=]"),
]
TOKEN_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in TOKEN_SPEC))


@dataclass
class Token:
    kind: str
    text: str
    pos: int


def tokenize(src: str) -> List[Token]:
    out: List[Token] = []
    pos = 0
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise SyntaxError(f"Unexpected character {src[pos]!r} at offset {pos}")
        kind = m.lastgroup
        assert kind is not None
        if kind not in ("WS", "COMMENT"):
            out.append(Token(kind, m.group(), pos))
        pos = m.end()
    out.append(Token("EOF", "", pos))
    return out


class BeanParser:
    def __init__(self, tokens: List[Token]):
        self.toks = tokens
        self.i = 0
        self._counts = {"p": 0, "f": 0, "c": 0, "s": 0}

    def _fresh(self, prefix: str) -> str:
        idx = self._counts[prefix]
        self._counts[prefix] += 1
        return f"{prefix}{idx}"

    def peek(self, offset: int = 0) -> Token:
        j = min(self.i + offset, len(self.toks) - 1)
        return self.toks[j]

    def eat(self, expected: Optional[str] = None) -> Token:
        tok = self.peek()
        if expected is not None and tok.text != expected and tok.kind != expected:
            raise SyntaxError(f"Expected {expected!r}, got {tok.text!r} ({tok.kind}) at offset {tok.pos}")
        self.i += 1
        return tok

    def parse_program(self) -> BeanProgram:
        self.eat("bean")
        name = self.eat("IDENT").text
        inputs = self.parse_param_list(is_output=False)
        self.eat("ARROW")
        outputs = self.parse_param_list(is_output=True)
        body = self.parse_block()
        self.eat("EOF")
        return BeanProgram(name=name, inputs=inputs, outputs=outputs, body=body)

    def parse_param_list(self, is_output: bool) -> List[Param]:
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
                        raise SyntaxError(f"Expected dimension in shape, got {t.text!r}")
                    shape.append(t.text)
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat("]")
            params.append(Param(pname, dtype, shape, is_output=is_output))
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
        return self.parse_store(is_atomic=False)

    def parse_store(self, is_atomic: bool) -> StoreStmt:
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
        return StoreStmt(self._fresh("s"), target, indices, rhs, is_atomic=is_atomic)

    def parse_expr(self) -> Expr:
        if self.peek().text == "tile_fold":
            return self.parse_tile_fold()
        return self.parse_eq()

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

    def parse_monoid_name(self) -> str:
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

    def parse_eq(self) -> Expr:
        e = self.parse_add()
        while self.peek().kind == "EQEQ":
            self.eat("EQEQ")
            e = BinOp("==", e, self.parse_add())
        return e

    def parse_add(self) -> Expr:
        e = self.parse_mul()
        while self.peek().text in ("+", "-"):
            op = self.eat().text
            e = BinOp(op, e, self.parse_mul())
        return e

    def parse_mul(self) -> Expr:
        e = self.parse_unary()
        while self.peek().text in ("*", "/"):
            op = self.eat().text
            e = BinOp(op, e, self.parse_unary())
        return e

    def parse_unary(self) -> Expr:
        if self.peek().text == "-":
            self.eat("-")
            return UnaryOp("-", self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        t = self.peek()
        if t.kind in ("FLOAT", "INT"):
            self.eat()
            return NumLit(float(t.text))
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
            # Function / builtin call
            if self.peek().text == "(":
                self.eat("(")
                args: List[Expr] = []
                while self.peek().text != ")":
                    args.append(self.parse_expr())
                    if self.peek().text == ",":
                        self.eat(",")
                self.eat(")")
                if name == "contract":
                    if len(args) != 2:
                        raise SyntaxError("contract() takes exactly 2 arguments")
                    return ContractExpr(self._fresh("c"), args[0], args[1])
                if name == "mask":
                    if len(args) != 3:
                        raise SyntaxError("mask() takes exactly 3 arguments")
                    return MaskExpr(args[0], args[1], args[2])
                if len(args) == 1:
                    return UnaryOp(name, args[0])
                raise SyntaxError(f"Unsupported call {name}({len(args)} args)")
            # Tensor indexing
            if self.peek().text == "[":
                self.eat("[")
                idxs: List[Optional[Expr]] = []
                while self.peek().text != "]":
                    if self.peek().text == ":":
                        self.eat(":")
                        idxs.append(None)
                    else:
                        idxs.append(self.parse_expr())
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
        raise SyntaxError(f"Unexpected token {t.text!r} ({t.kind}) at offset {t.pos}")


def parse_bean_source(src: str) -> BeanProgram:
    return BeanParser(tokenize(src)).parse_program()


def parse_bean_file(path: str) -> BeanProgram:
    with open(path, "r", encoding="utf-8") as f:
        return parse_bean_source(f.read())
