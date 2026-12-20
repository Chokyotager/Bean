#!/usr/bin/env python3
"""Type-Directed Differential Round-Trip Testing Suite for `.bean` <-> `.gbean` v2.

Systematically generates hundreds of valid, type-checked `.bean` programs across:
  - Mixed scalar/int/idx/bool/bitwise/comparison expressions & operand orderings
  - Vector-vector, vector-scalar & scalar-vector broadcasting (both operand orders),
    extended vector unary ops, vector clamp, sorting, outer products & permuted views
  - Reductions (`tile_fold`), scans (`scan_fold` with/without reset), all monoids,
    `absent` masks in both branch orders, and same-dimension outer-par / inner-fold nests
  - 4D repeated-dimension indexing (`[B, H, N, N]`) & 4D contractions
  - Stateful control flow (`for`, nested `if`/`else`, `scatter_add`, `gather`, `pop_op`,
    `rand_*`, and high-pressure register-bank liveness reuse)

Every generated program is round-tripped through:
    BeanProgram -> GBeanFile.from_program_v2 -> format_gbean_file -> parse_gbean_source -> BeanProgram
and evaluated via `interpret_bean_safe` on multiple random input sets, asserting exact
observable equivalence (identical output values AND identical fault behaviour).
"""

from __future__ import annotations
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import (
    AbsentExpr, BeanCompileError, BeanProgram, BinOp, ClampExpr, ContractExpr, Expr,
    ForStmt, GatherExpr, IfStmt, IndexExpr, LetStmt, MaskExpr, NumLit, OuterExpr,
    Param, ParStmt, PermuteExpr, PopOpExpr, RandExpr, SafeIdxExpr, ScanFoldExpr,
    SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef,
    parse_bean_source,
)
from bean_gbean import GBeanFile, format_bean, format_gbean_file, parse_gbean_source
from bean_interp import interpret_bean_safe
from bean_typecheck import typecheck_program


# ---------------------------------------------------------------------------
# Differential Oracle
# ---------------------------------------------------------------------------

def _assert_roundtrip_equiv(
    prog: BeanProgram,
    dims: Dict[str, int],
    input_sets: Sequence[Dict[str, Any]],
    *,
    label: str = "",
    allow_fail_closed: bool = False,
    abs_tol: float = 1e-6,
) -> str:
    """Round-trip `prog` through `.gbean` v2 and assert exact observable equivalence
    on every input set in `input_sets`. Returns `'ok'` or `'fail_closed'`."""
    tp_orig = typecheck_program(prog)
    try:
        gf = GBeanFile.from_program_v2(prog)
    except BeanCompileError as exc:
        if allow_fail_closed:
            return "fail_closed"
        raise AssertionError(
            f"[{label}] Unexpected BeanCompileError encoding valid program: {exc}\n"
            f"--- ORIG ---\n{format_bean(prog)}"
        ) from exc

    gtxt = format_gbean_file(gf)
    gf_rt = parse_gbean_source(gtxt)
    prog_dec = gf_rt.program
    tp_dec = typecheck_program(prog_dec)

    for case_idx, inp in enumerate(input_sets):
        r_orig = interpret_bean_safe(tp_orig, inp, dims)
        r_dec = interpret_bean_safe(tp_dec, inp, dims)
        if r_orig.ok != r_dec.ok:
            raise AssertionError(
                f"[{label}] case {case_idx}: ok mismatch orig={r_orig.ok} ({r_orig.domain_fault}: {r_orig.error}) "
                f"vs dec={r_dec.ok} ({r_dec.domain_fault}: {r_dec.error})\n"
                f"--- ORIG ---\n{format_bean(prog)}\n--- DECODED ---\n{format_bean(prog_dec)}"
            )
        if not r_orig.ok:
            if r_orig.domain_fault != r_dec.domain_fault:
                raise AssertionError(
                    f"[{label}] case {case_idx}: domain_fault mismatch "
                    f"orig={r_orig.domain_fault} vs dec={r_dec.domain_fault}\n"
                    f"--- ORIG ---\n{format_bean(prog)}\n--- DECODED ---\n{format_bean(prog_dec)}"
                )
            continue
        if set(r_orig.outputs.keys()) != set(r_dec.outputs.keys()):
            raise AssertionError(f"[{label}] output keys differ: {r_orig.outputs.keys()} vs {r_dec.outputs.keys()}")
        for k in r_orig.outputs:
            o1, o2 = r_orig.outputs[k], r_dec.outputs[k]
            if len(o1) != len(o2):
                raise AssertionError(f"[{label}] output {k} len {len(o1)} != {len(o2)}")
            for idx_el, (a, b) in enumerate(zip(o1, o2)):
                if not math.isclose(a, b, rel_tol=1e-5, abs_tol=abs_tol):
                    raise AssertionError(
                        f"[{label}] case {case_idx} output {k}[{idx_el}]: orig={a} vs dec={b} (diff={abs(a - b):.3e})\n"
                        f"--- ORIG ---\n{format_bean(prog)}\n--- DECODED ---\n{format_bean(prog_dec)}"
                    )
    return "ok"


# ---------------------------------------------------------------------------
# Part 1: Explicit Regression Suite for All Reported & Related Silent Bugs
# ---------------------------------------------------------------------------

def test_explicit_counterexamples() -> None:
    print("[Diff-1] Explicit Counterexample & Edge-Case Regressions...")
    cases: List[Tuple[str, str, Dict[str, int], List[Dict[str, Any]]]] = [
        (
            "mixed_cmp_i_lt_float_lit",
            """bean c1(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := mask(i < 1.5, X[i], -X[i]) }
            }""",
            {"N": 4},
            [{"X": [1.0, 2.0, 3.0, 4.0]}, {"X": [-2.0, 0.5, 5.0, -1.0]}],
        ),
        (
            "mixed_cmp_float_lit_lt_i",
            """bean c2(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := mask(1.5 < i, X[i], -X[i]) }
            }""",
            {"N": 4},
            [{"X": [1.0, 2.0, 3.0, 4.0]}],
        ),
        (
            "mixed_cmp_i_lt_Xi",
            """bean c3(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := mask(i < X[i], X[i] + 10.0, X[i] - 10.0) }
            }""",
            {"N": 4},
            [{"X": [0.5, 0.5, 2.5, 1.0]}, {"X": [-1.0, 2.0, 1.5, 5.0]}],
        ),
        (
            "mixed_cmp_Xi_le_i",
            """bean c4(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := mask(X[i] <= i, 1.0, -1.0) }
            }""",
            {"N": 4},
            [{"X": [0.0, 1.5, 2.0, 2.5]}],
        ),
        (
            "unary_on_idx_abs_neg_sin",
            """bean c5(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := abs(i) + (-i) * 0.5 + sin(i) + f32(clamp_idx(i - 1, N)) }
            }""",
            {"N": 5},
            [{"X": [0.0] * 5}],
        ),
        (
            "vec_scalar_all_ops_both_orders",
            """bean c6(A: f32[N, D]) -> (Y: f32[N, D]) {
              par r in 0..N {
                let v = A[r, :]
                let v1 = v + 2.0
                let v2 = 2.0 - v
                let v3 = 2.0 / (abs(v) + 1.0)
                let v4 = (v1 - 0.5) + (3.0 + v2) * 0.25 + max(v3, 0.5) + min(1.5, v1)
                let v5 = clamp(v4, -5.0, 5.0) + log1p(abs(v)) + floor(v)
                par c in 0..D { Y[r, c] := v5[c] }
              }
            }""",
            {"N": 3, "D": 4},
            [{"A": [-1.5, 0.25, 1.75, 2.5, 0.0, -0.5, 3.0, -2.25, 0.75, 1.25, -3.5, 0.1]}],
        ),
        (
            "same_dim_par_and_inner_tile_fold",
            """bean c7(A: f32[N, N]) -> (Y: f32[N]) {
              par i in 0..N {
                let s = tile_fold j in 0..N using Sum { A[i, j] * f32(i + 1) }
                Y[i] := s
              }
            }""",
            {"N": 4},
            [{"A": [float(k + 1) for k in range(16)]}],
        ),
        (
            "mask_absent_reversed_branch_order",
            """bean c8(A: f32[N, D]) -> (Y: f32[N]) {
              par r in 0..N {
                let s = tile_fold c in 0..D using Sum { mask(c == 0, absent, A[r, c]) }
                Y[r] := s
              }
            }""",
            {"N": 3, "D": 4},
            [{"A": [float(k + 1) for k in range(12)]}],
        ),
        (
            "floordiv_and_mask_as_idx",
            """bean c9(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                let j = mask(i < 2, clamp_idx(i + 1, N), floordiv(i, 2))
                Y[i] := X[j] + X[floordiv(i, 2)]
              }
            }""",
            {"N": 5},
            [{"X": [10.0, 20.0, 30.0, 40.0, 50.0]}],
        ),
        (
            "exact_i32_compare_above_2p24",
            """bean c10(X: f32[N], mode: i32) -> (Y: f32[N]) {
              par i in 0..N {
                Y[i] := mask(mode == 16777217, X[i], -X[i])
              }
            }""",
            {"N": 2},
            [{"X": [3.0, 5.0], "mode": 16777216}, {"X": [3.0, 5.0], "mode": 16777217}],
        ),
        (
            "slice_1d_tensor_V1_colon",
            """bean c11(V1: f32[D]) -> (Y: f32[D]) {
              let w1 = V1[:] + 2.0
              let w2 = 3.0 - V1[:]
              par d in 0..D { Y[d] := w1[d] * w2[d] }
            }""",
            {"D": 4},
            [{"V1": [-1.0, 0.5, 2.0, 4.0]}],
        ),
        (
            "float_floordiv_mod_and_rand",
            """bean c12(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                let q = floordiv(X[i], 2.0)
                let r = mod(X[i], 3.0)
                let u = rand_u01(X[i], 1.0, i)
                Y[i] := f32(q) + f32(r) * 0.5 + u
              }
            }""",
            {"N": 4},
            [{"X": [5.7, -3.2, 0.9, 8.1]}],
        ),
        (
            "var_shadowing_and_if_else_scope",
            """bean c13(X: f32[N]) -> (Y: f32[N], Z: f32[N]) {
              par i in 0..N {
                let v = X[i] + 1.0
                if (v > 0.0) {
                  let v = v * 3.0
                  Y[i] := v
                } else {
                  let v = v - 5.0
                  Y[i] := v
                }
                let v = v + 10.0
                Z[i] := v
              }
            }""",
            {"N": 4},
            [{"X": [-2.0, -0.5, 0.5, 2.0]}],
        ),
        (
            "multi_dim_outer_and_multi_view_i32",
            """bean c14(A: f32[N, D], B: f32[N, M], I2: i32[N, D]) -> (Y: f32[N, D]) {
              let vw_f = permute(A, 1, 0)
              let vw_i = permute(I2, 1, 0)
              par r in 0..N {
                let u = A[r, :]
                let v = B[r, :]
                let m1 = outer(u, v)
                let m2 = outer(v, u)
                let j0 = clamp_idx(r, M)
                par c in 0..D {
                  Y[r, c] := m1[c, j0] + m2[j0, c] + vw_f[c, r] + f32(vw_i[c, r])
                }
              }
            }""",
            {"N": 3, "D": 4, "M": 2},
            [{
                "A": [float(k) * 0.25 for k in range(12)],
                "B": [float(k) * 0.5 - 1.0 for k in range(6)],
                "I2": [k - 5 for k in range(12)],
            }],
        ),
        (
            "domain_fault_equivalence",
            """bean c15(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                Y[i] := log(X[i]) + 1.0 / (X[i] - 1.0)
              }
            }""",
            {"N": 3},
            [
                {"X": [2.0, 3.0, 4.0]},       # valid
                {"X": [-1.0, 2.0, 3.0]},      # log_domain fault
                {"X": [1.0, 2.0, 3.0]},       # div_by_zero fault
            ],
        ),
        (
            "depth5_nested_if_else",
            """bean c16(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                let x = X[i]
                if (x > 0.0) {
                  if (x > 1.0) {
                    if (x > 2.0) {
                      if (x > 3.0) { Y[i] := x * 4.0 } else { Y[i] := x * 3.0 }
                    } else { Y[i] := x * 2.0 }
                  } else { Y[i] := x + 1.0 }
                } else { Y[i] := -x }
              }
            }""",
            {"N": 5},
            [{"X": [-1.5, 0.5, 1.5, 2.5, 3.5]}],
        ),
    ]
    for label, src, dims, inp_sets in cases:
        _assert_roundtrip_equiv(parse_bean_source(src), dims, inp_sets, label=label)

    # Explicit fail-closed checks: unsupported constructs MUST raise BeanCompileError, never silently corrupt
    fail_closed_cases = [
        ("literal_for_bound", "bean fc1(X: f32[N]) -> (Y: f32[N]) { for k in 0..4 { par i in 0..N { Y[i] := X[i] } } }"),
        ("view_slice", "bean fc2(A: f32[N, D]) -> (Y: f32[D, N]) { let vw = permute(A, 1, 0)\n par d in 0..D { let v = vw[d, :]\n par r in 0..N { Y[d, r] := v[r] } } }"),
        ("depth6_nesting", "bean fc3(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { if (X[i] > 0.0) { if (X[i] > 1.0) { if (X[i] > 2.0) { if (X[i] > 3.0) { if (X[i] > 4.0) { Y[i] := 1.0 } } } } } } }"),
    ]
    for label, src in fail_closed_cases:
        p_fc = parse_bean_source(src)
        typecheck_program(p_fc)
        try:
            GBeanFile.from_program_v2(p_fc)
        except BeanCompileError:
            pass
        else:
            raise AssertionError(f"[{label}] Expected fail-closed BeanCompileError, but encoding succeeded!")

    print(f"  PASS: {len(cases)}/{len(cases)} explicit counterexamples + {len(fail_closed_cases)} fail-closed checks verified.")


# ---------------------------------------------------------------------------
# Part 2: Type-Directed Random `.bean` Program Generator
# ---------------------------------------------------------------------------

SAFE_UNARY_F = (
    "-", "abs", "tanh", "sigmoid", "softplus", "logsigmoid", "erf",
    "sin", "cos", "floor", "ceil", "round", "trunc", "f32", "f16", "bf16", "stop_grad",
)
DOMAIN_UNARY_F = ("exp", "expm1", "log", "log1p", "sqrt", "rsqrt")
SAFE_BINOP_F = ("+", "-", "*", "max", "min", "straight_through")
SAFE_CMP = ("==", "!=", "<", "<=", ">", ">=")
BITWISE_OPS = ("bit_and", "bit_or", "bit_xor", "shl", "shr")


class TypedASTGen:
    """Type-directed random Bean AST generator producing guaranteed-valid `.bean` programs."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.vc = 0

    def fresh(self, pfx: str = "t") -> str:
        self.vc += 1
        return f"{pfx}{self.vc}"

    def _safe_pos_f(self, e: Expr) -> Expr:
        return BinOp("+", UnaryOp("abs", e), NumLit(0.25))

    def _safe_small_f(self, e: Expr) -> Expr:
        return ClampExpr(e, NumLit(-2.5), NumLit(2.5))

    def gen_f_expr(
        self,
        f_vars: List[str],
        i_vars: List[str],
        idx_vars: List[Tuple[str, str]],
        b_vars: List[str],
        depth: int,
    ) -> Expr:
        r = self.rng
        if depth <= 0 or r.random() < 0.28:
            choice = r.randrange(4)
            if choice == 0 and f_vars:
                return VarRef(r.choice(f_vars))
            if choice == 1 and i_vars:
                return UnaryOp("f32", VarRef(r.choice(i_vars)))
            if choice == 2 and idx_vars:
                return UnaryOp("f32", VarRef(r.choice(idx_vars)[0]))
            return NumLit(r.choice([0.0, 1.0, -1.0, 0.5, 1.5, -2.25, 3.0, 0.125, 2.75]))

        kind = r.randrange(7)
        if kind == 0:
            # Unary op on f32 / i32 / idx!
            op = r.choice(SAFE_UNARY_F + DOMAIN_UNARY_F)
            arg = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            if op in ("log", "sqrt", "rsqrt"):
                arg = self._safe_pos_f(arg)
            elif op == "log1p":
                arg = UnaryOp("abs", arg)
            elif op in ("exp", "expm1"):
                arg = self._safe_small_f(arg)
            return UnaryOp(op, arg)
        if kind == 1:
            op = r.choice(SAFE_BINOP_F + ("/", "pow", "quant_i8"))
            lhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            rhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            if op == "/":
                rhs = self._safe_pos_f(rhs)
            elif op == "pow":
                lhs = self._safe_pos_f(lhs)
                rhs = ClampExpr(rhs, NumLit(-1.5), NumLit(1.5))
            elif op == "quant_i8":
                rhs = NumLit(r.choice([0.1, 0.25, 0.5]))
            return BinOp(op, lhs, rhs)
        if kind == 2:
            x = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            lo = NumLit(r.choice([-3.0, -1.5, -0.5]))
            hi = NumLit(r.choice([0.5, 1.5, 3.0]))
            return UnaryOp("f32", ClampExpr(x, lo, hi))
        if kind == 3:
            c = self.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            t = self.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            f = self.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            return MaskExpr(c, t, f)
        if kind == 4 and i_vars:
            sd = VarRef(r.choice(i_vars))
            sm = NumLit(float(r.randrange(1, 5)))
            sp = VarRef(r.choice(idx_vars)[0]) if idx_vars else NumLit(1.0)
            return RandExpr(r.choice(["rand_u01", "rand_norm"]), sd, sm, sp, None)
        # Mixed numeric binop explicitly combining int/idx and float in both orders
        lhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
        rhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
        return BinOp(r.choice(["+", "-", "*", "max", "min"]), lhs, rhs)

    def gen_i_expr(
        self,
        f_vars: List[str],
        i_vars: List[str],
        idx_vars: List[Tuple[str, str]],
        b_vars: List[str],
        depth: int,
    ) -> Expr:
        r = self.rng
        if depth <= 0 or r.random() < 0.35:
            opts: List[Expr] = [UnaryOp("i32", NumLit(float(r.choice([-3, -1, 0, 1, 2, 5, 17]))))]
            for v in i_vars:
                opts.append(VarRef(v))
            for v, _ in idx_vars:
                opts.append(VarRef(v))
            return r.choice(opts)

        kind = r.randrange(6)
        if kind == 0:
            op = r.choice(["floordiv", "mod"])
            lhs = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            rhs = NumLit(float(r.choice([1, 2, 3, 5])))
            return BinOp(op, lhs, rhs)
        if kind == 1:
            op = r.choice(BITWISE_OPS)
            lhs = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            rhs = NumLit(float(r.choice([1, 2, 3, 7]))) if op in ("shl", "shr") else self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            return BinOp(op, lhs, rhs)
        if kind == 2:
            arg = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            return UnaryOp("bit_not", arg)
        if kind == 3:
            arg = self.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            return UnaryOp("i32", self._safe_small_f(arg))
        if kind == 4:
            c = self.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            t = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            f = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            return MaskExpr(c, UnaryOp("i32", t), UnaryOp("i32", f))
        # Integer arithmetic wrapped in i32()
        lhs = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
        rhs = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
        return UnaryOp("i32", BinOp(r.choice(["+", "-", "*"]), lhs, rhs))

    def gen_num_expr(
        self,
        f_vars: List[str],
        i_vars: List[str],
        idx_vars: List[Tuple[str, str]],
        b_vars: List[str],
        depth: int,
    ) -> Expr:
        choice = self.rng.randrange(5)
        if choice == 0 and idx_vars:
            return VarRef(self.rng.choice(idx_vars)[0])
        if choice == 1 and i_vars:
            return VarRef(self.rng.choice(i_vars))
        if choice == 2:
            return self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth)
        return self.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, depth)

    def gen_b_expr(
        self,
        f_vars: List[str],
        i_vars: List[str],
        idx_vars: List[Tuple[str, str]],
        b_vars: List[str],
        depth: int,
    ) -> Expr:
        r = self.rng
        if depth <= 0 or (b_vars and r.random() < 0.25):
            if b_vars and r.random() < 0.5:
                return VarRef(r.choice(b_vars))
            lhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, 0)
            rhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, 0)
            return BinOp(r.choice(SAFE_CMP), lhs, rhs)

        kind = r.randrange(5)
        if kind == 0:
            # Deliberately mix int/idx/float/lit in BOTH orders!
            lhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            rhs = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            return BinOp(r.choice(SAFE_CMP), lhs, rhs)
        if kind == 1:
            return BinOp(r.choice(["&&", "||"]),
                         self.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1),
                         self.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1))
        if kind == 2:
            return UnaryOp("!", self.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1))
        if kind == 3:
            arg = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
            return UnaryOp(r.choice(["isfinite", "isnan", "isinf"]), arg)
        lhs = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
        rhs = self.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, depth - 1)
        if r.random() < 0.5:
            lhs, rhs = rhs, lhs
        return BinOp(r.choice(SAFE_CMP), lhs, rhs)

    def gen_idx_expr(
        self,
        dim: str,
        f_vars: List[str],
        i_vars: List[str],
        idx_vars: List[Tuple[str, str]],
        b_vars: List[str],
    ) -> Expr:
        r = self.rng
        matching = [v for v, d in idx_vars if d == dim]
        kind = r.randrange(6)
        if kind == 0 and matching:
            return VarRef(r.choice(matching))
        if kind == 1:
            arg = self.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, 1)
            return SafeIdxExpr(r.choice(["clamp_idx", "wrap_idx"]), arg, dim)
        if kind == 2:
            arg = self.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, 1)
            return BinOp("mod", UnaryOp("i32", BinOp("+", arg, NumLit(100.0))), VarRef(dim))
        if kind == 3 and matching:
            return BinOp("floordiv", VarRef(r.choice(matching)), NumLit(float(r.choice([1, 2]))))
        if kind == 4 and len(matching) >= 2:
            c = self.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, 1)
            return MaskExpr(c, VarRef(matching[0]), VarRef(matching[1]))
        if kind == 5 and i_vars:
            return RandExpr("rand_idx", VarRef(r.choice(i_vars)), NumLit(3.0),
                            VarRef(matching[0]) if matching else NumLit(1.0), dim)
        return VarRef(matching[0]) if matching else SafeIdxExpr("clamp_idx", NumLit(0.0), dim)


# ---------------------------------------------------------------------------
# Family Generators
# ---------------------------------------------------------------------------

def gen_family_a_scalar_mixed(rng: random.Random, idx: int) -> Tuple[BeanProgram, Dict[str, int], List[Dict[str, Any]]]:
    """Mixed scalar/int/idx/bool/bitwise/comparison/if-else/gather expressions."""
    g = TypedASTGen(rng)
    stmts: List[Stmt] = []
    f_vars: List[str] = ["s"]
    i_vars: List[str] = ["m", "N"]
    idx_vars: List[Tuple[str, str]] = [("i", "N")]
    b_vars: List[str] = []

    v_x = g.fresh("x")
    stmts.append(LetStmt([v_x], IndexExpr("X", [VarRef("i")])))
    f_vars.append(v_x)
    v_iv = g.fresh("iv")
    stmts.append(LetStmt([v_iv], IndexExpr("I", [VarRef("i")])))
    i_vars.append(v_iv)

    n_lets = rng.randint(4, 14)
    for _ in range(n_lets):
        cat = rng.randrange(5)
        if cat == 0:
            vn = g.fresh("f")
            stmts.append(LetStmt([vn], g.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, rng.randint(1, 2))))
            f_vars.append(vn)
        elif cat == 1:
            vn = g.fresh("k")
            stmts.append(LetStmt([vn], g.gen_i_expr(f_vars, i_vars, idx_vars, b_vars, rng.randint(1, 2))))
            i_vars.append(vn)
        elif cat == 2:
            vn = g.fresh("b")
            stmts.append(LetStmt([vn], g.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, rng.randint(1, 2))))
            b_vars.append(vn)
        elif cat == 3:
            vn = g.fresh("ix")
            stmts.append(LetStmt([vn], g.gen_idx_expr("N", f_vars, i_vars, idx_vars, b_vars)))
            idx_vars.append((vn, "N"))
        else:
            vn = g.fresh("g")
            ix_e = g.gen_idx_expr("N", f_vars, i_vars, idx_vars, b_vars)
            stmts.append(LetStmt([vn], GatherExpr("X", [ix_e])))
            f_vars.append(vn)

    out_e = g.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, 2)
    if rng.random() < 0.45:
        cond = g.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, 1)
        out_e2 = g.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, 1)
        stmts.append(IfStmt(
            "if0", cond,
            [StoreStmt("s0", "Y", [VarRef("i")], out_e)],
            [StoreStmt("s1", "Y", [VarRef("i")], out_e2)],
        ))
    else:
        stmts.append(StoreStmt("s0", "Y", [VarRef("i")], out_e))

    prog = BeanProgram(
        name=f"diff_a_{idx}",
        inputs=[Param("X", "f32", ["N"]), Param("I", "i32", ["N"]), Param("m", "i32", []), Param("s", "f32", [])],
        outputs=[Param("Y", "f32", ["N"])],
        body=[ParStmt("p0", "i", "N", stmts)],
    )
    dims = {"N": rng.randint(3, 6)}
    inp_sets = []
    for _ in range(3):
        inp_sets.append({
            "X": [round(rng.uniform(-2.5, 2.5), 3) for _ in range(dims["N"])],
            "I": [rng.randint(-4, 6) for _ in range(dims["N"])],
            "m": rng.choice([-3, 0, 1, 2, 7]),
            "s": round(rng.uniform(-2.0, 2.0), 3),
        })
    return prog, dims, inp_sets


def gen_family_b_vector_broadcast(rng: random.Random, idx: int) -> Tuple[BeanProgram, Dict[str, int], List[Dict[str, Any]]]:
    """Vector-vector, vector-scalar, scalar-vector (both orders), unary, clamp, sort, outer, permute."""
    g = TypedASTGen(rng)
    r_stmts: List[Stmt] = []
    f_vars: List[str] = ["s"]
    i_vars: List[str] = ["m", "N", "D"]
    idx_vars: List[Tuple[str, str]] = [("r", "N")]
    b_vars: List[str] = []

    v_a = g.fresh("va")
    v_b = g.fresh("vb")
    r_stmts.append(LetStmt([v_a], IndexExpr("A", [VarRef("r"), None])))
    r_stmts.append(LetStmt([v_b], IndexExpr("B", [VarRef("r"), None])))
    vec_vars: List[str] = [v_a, v_b, "V1"]
    ivec_vars: List[str] = []

    # Optional permute view & outer product
    view_v: Optional[str] = None
    mat_v: Optional[str] = None
    if rng.random() < 0.4:
        view_v = g.fresh("vw")
        r_stmts.append(LetStmt([view_v], PermuteExpr("A", [1, 0])))
    if rng.random() < 0.4:
        mat_v = g.fresh("mt")
        r_stmts.append(LetStmt([mat_v], OuterExpr(VarRef(v_a), VarRef(v_b))))

    all_vec_bops = ("+", "-", "*", "/", "max", "min", "pow", "quant_i8", "straight_through")
    all_vec_uops = (
        "-", "abs", "tanh", "sigmoid", "softplus", "logsigmoid", "erf", "sin", "cos",
        "floor", "ceil", "round", "trunc", "f32", "f16", "bf16", "stop_grad",
        "exp", "expm1", "log", "log1p", "sqrt", "rsqrt",
    )

    for _ in range(rng.randint(3, 8)):
        mode = rng.randrange(7)
        if mode == 0:
            # vec op scalar OR scalar op vec (BOTH operand orders!)
            op = rng.choice(all_vec_bops)
            vv = VarRef(rng.choice(vec_vars))
            sc = g.gen_num_expr(f_vars, i_vars, idx_vars, b_vars, 1)
            sc_left = rng.random() < 0.5
            if op == "/":
                if sc_left:
                    vv = BinOp("+", UnaryOp("abs", vv), NumLit(0.5))
                else:
                    sc = BinOp("+", UnaryOp("abs", sc), NumLit(0.5))
            elif op == "pow":
                if sc_left:
                    sc = BinOp("+", UnaryOp("abs", sc), NumLit(0.5))
                    vv = ClampExpr(vv, NumLit(-1.5), NumLit(1.5))
                else:
                    vv = BinOp("+", UnaryOp("abs", vv), NumLit(0.5))
                    sc = ClampExpr(sc, NumLit(-1.5), NumLit(1.5))
            elif op == "quant_i8":
                sc = NumLit(0.25)
                sc_left = False
            rhs = BinOp(op, sc, vv) if sc_left else BinOp(op, vv, sc)
            vn = g.fresh("vs")
            r_stmts.append(LetStmt([vn], rhs))
            vec_vars.append(vn)
        elif mode == 1:
            # vec op vec
            op = rng.choice(all_vec_bops)
            v1 = VarRef(rng.choice(vec_vars))
            v2 = VarRef(rng.choice(vec_vars))
            if op == "/":
                v2 = BinOp("+", UnaryOp("abs", v2), NumLit(0.5))
            elif op == "pow":
                v1 = BinOp("+", UnaryOp("abs", v1), NumLit(0.5))
                v2 = ClampExpr(v2, NumLit(-1.5), NumLit(1.5))
            elif op == "quant_i8":
                v2 = BinOp("+", UnaryOp("abs", v2), NumLit(0.25))
            vn = g.fresh("vv")
            r_stmts.append(LetStmt([vn], BinOp(op, v1, v2)))
            vec_vars.append(vn)
        elif mode == 2:
            # vec unary op (standard + extended!)
            uop = rng.choice(all_vec_uops)
            vv: Expr = VarRef(rng.choice(vec_vars))
            if uop in ("log", "sqrt", "rsqrt"):
                vv = BinOp("+", UnaryOp("abs", vv), NumLit(0.25))
            elif uop == "log1p":
                vv = UnaryOp("abs", vv)
            elif uop in ("exp", "expm1"):
                vv = ClampExpr(vv, NumLit(-2.0), NumLit(2.0))
            vn = g.fresh("vu")
            r_stmts.append(LetStmt([vn], UnaryOp(uop, vv)))
            vec_vars.append(vn)
        elif mode == 3:
            # vec clamp
            vn = g.fresh("vc")
            r_stmts.append(LetStmt([vn], ClampExpr(VarRef(rng.choice(vec_vars)), NumLit(-2.0), NumLit(2.0))))
            vec_vars.append(vn)
        elif mode == 4:
            # mask on two vectors
            c = g.gen_b_expr(f_vars, i_vars, idx_vars, b_vars, 1)
            vn = g.fresh("vm")
            r_stmts.append(LetStmt([vn], MaskExpr(c, VarRef(rng.choice(vec_vars)), VarRef(rng.choice(vec_vars)))))
            vec_vars.append(vn)
        elif mode == 5:
            # sort_asc / sort_desc / argsort_asc / argsort_desc
            sop = rng.choice(["sort_asc", "sort_desc", "argsort_asc", "argsort_desc"])
            vn = g.fresh("so")
            r_stmts.append(LetStmt([vn], SortExpr(sop, VarRef(rng.choice(vec_vars)))))
            if sop.startswith("argsort"):
                ivec_vars.append(vn)
            else:
                vec_vars.append(vn)
        else:
            # scalar expr to add to f_vars
            vn = g.fresh("sf")
            r_stmts.append(LetStmt([vn], g.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, 1)))
            f_vars.append(vn)

    final_v = vec_vars[-1]
    c_body: List[Stmt] = []
    acc_e: Expr = IndexExpr(final_v, [VarRef("c")])
    if ivec_vars:
        iv_n = rng.choice(ivec_vars)
        acc_e = BinOp("+", acc_e, UnaryOp("f32", IndexExpr(iv_n, [VarRef("c")])))
    if view_v is not None:
        acc_e = BinOp("+", acc_e, IndexExpr(view_v, [VarRef("c"), VarRef("r")]))
    if mat_v is not None:
        acc_e = BinOp("+", acc_e, IndexExpr(mat_v, [VarRef("c"), VarRef("c")]))
    c_body.append(StoreStmt("s0", "Y", [VarRef("r"), VarRef("c")], acc_e))
    r_stmts.append(ParStmt("p1", "c", "D", c_body))

    prog = BeanProgram(
        name=f"diff_b_{idx}",
        inputs=[
            Param("A", "f32", ["N", "D"]),
            Param("B", "f32", ["N", "D"]),
            Param("V1", "f32", ["D"]),
            Param("m", "i32", []),
            Param("s", "f32", []),
        ],
        outputs=[Param("Y", "f32", ["N", "D"])],
        body=[ParStmt("p0", "r", "N", r_stmts)],
    )
    dims = {"N": rng.randint(2, 4), "D": rng.randint(2, 4)}
    inp_sets = []
    for _ in range(3):
        inp_sets.append({
            "A": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(dims["N"] * dims["D"])],
            "B": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(dims["N"] * dims["D"])],
            "V1": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(dims["D"])],
            "m": rng.randint(-2, 4),
            "s": round(rng.uniform(-2.0, 2.0), 3),
        })
    return prog, dims, inp_sets


def gen_family_c_folds_scans(rng: random.Random, idx: int) -> Tuple[BeanProgram, Dict[str, int], List[Dict[str, Any]]]:
    """Reductions, scans (with/without reset), all monoids, absent masks (both orders), same-dim folds."""
    g = TypedASTGen(rng)
    mon_kind = rng.choice([
        "Sum", "Max", "Min", "OnlineLSE", "Welford", "ArgMin", "ArgMax", "Entropy",
        "Product(OnlineLSE, Sum)", "Product(Sum, Max, Min)", "TopK(2)", "TopK(3)",
        "SumVec(D)", "OnlineSoftmax(D)", "ScanSum", "ScanReset", "SameDimSum",
    ])

    r_stmts: List[Stmt] = []
    f_vars: List[str] = ["s"]
    i_vars: List[str] = ["N", "M", "D"]
    idx_vars: List[Tuple[str, str]] = [("r", "N")]
    b_vars: List[str] = []

    if mon_kind == "SameDimSum":
        # Outer par over N, inner tile_fold over N (tests same-dim idx slot collision!)
        f_e = BinOp("+", IndexExpr("Sq", [VarRef("r"), VarRef("j")]), BinOp("*", VarRef("r"), NumLit(0.5)))
        if rng.random() < 0.5:
            f_e = MaskExpr(BinOp("<=", VarRef("j"), VarRef("r")), f_e, AbsentExpr())
        r_stmts.append(LetStmt(["res"], TileFoldExpr("f0", "j", "N", "Sum", [], f_e)))
        r_stmts.append(StoreStmt("s0", "Y", [VarRef("r")], VarRef("res")))
    elif mon_kind in ("ScanSum", "ScanReset"):
        body_f = [LetStmt(["z"], BinOp("+", ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)), NumLit(0.1)))]
        rst = BinOp("==", BinOp("mod", VarRef("j"), NumLit(2.0)), NumLit(0.0)) if mon_kind == "ScanReset" else None
        r_stmts.append(LetStmt(["sv"], ScanFoldExpr("sf0", "j", "M", "Sum", body_f, VarRef("z"), reset_cond=rst)))
        r_stmts.append(StoreStmt("s0", "Y", [VarRef("r")], IndexExpr("sv", [SafeIdxExpr("clamp_idx", VarRef("r"), "M")])))
    elif mon_kind == "OnlineSoftmax(D)":
        body_f = [
            LetStmt(["sc"], BinOp("*", ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)), NumLit(0.25))),
            LetStmt(["vv"], IndexExpr("W", [VarRef("j"), None])),
        ]
        if rng.random() < 0.5:
            cond = BinOp("<=", VarRef("j"), VarRef("r"))
            tup = TupleExpr([UnaryOp("lift_lse", VarRef("sc")), VarRef("vv")])
            f_res: Expr = MaskExpr(cond, tup, AbsentExpr()) if rng.random() < 0.5 else MaskExpr(UnaryOp("!", cond), AbsentExpr(), tup)
        else:
            f_res = TupleExpr([UnaryOp("lift_lse", VarRef("sc")), VarRef("vv")])
        r_stmts.append(LetStmt(["m_o", "l_o", "o_v"], TileFoldExpr("f0", "j", "M", "OnlineSoftmax(D)", body_f, f_res)))
        r_stmts.append(StoreStmt("s0", "Y", [VarRef("r")], BinOp("+", VarRef("m_o"), IndexExpr("o_v", [SafeIdxExpr("clamp_idx", VarRef("r"), "D")]))))
    elif mon_kind == "SumVec(D)":
        body_f = [LetStmt(["vv"], BinOp("+", IndexExpr("W", [VarRef("j"), None]), VarRef("s")))]
        if rng.random() < 0.5:
            f_res = MaskExpr(BinOp("<=", VarRef("j"), VarRef("r")), VarRef("vv"), AbsentExpr())
        else:
            f_res = VarRef("vv")
        r_stmts.append(LetStmt(["sv"], TileFoldExpr("f0", "j", "M", "SumVec(D)", body_f, f_res)))
        r_stmts.append(StoreStmt("s0", "Y", [VarRef("r")], IndexExpr("sv", [SafeIdxExpr("clamp_idx", VarRef("r"), "D")])))
    elif mon_kind.startswith("TopK("):
        body_f = [LetStmt(["sc"], ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)))]
        r_stmts.append(LetStmt(["tv", "ti"], TileFoldExpr("f0", "j", "M", mon_kind, body_f, VarRef("sc"))))
        r_stmts.append(StoreStmt("s0", "Y", [VarRef("r")], BinOp("+", IndexExpr("tv", [NumLit(0.0)]), UnaryOp("f32", IndexExpr("ti", [NumLit(1.0)])))))
    elif mon_kind == "Product(OnlineLSE, Sum)":
        body_f = [
            LetStmt(["z"], BinOp("*", ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)), NumLit(0.25))),
            LetStmt(["hit"], MaskExpr(BinOp("==", VarRef("j"), IndexExpr("T", [VarRef("r")])), VarRef("z"), NumLit(0.0))),
        ]
        r_stmts.append(LetStmt(["m0", "l0", "s0"], TileFoldExpr("f0", "j", "M", mon_kind, body_f, TupleExpr([UnaryOp("lift_lse", VarRef("z")), VarRef("hit")]))))
        r_stmts.append(StoreStmt("st0", "Y", [VarRef("r")], BinOp("-", BinOp("+", VarRef("m0"), UnaryOp("log", VarRef("l0"))), VarRef("s0"))))
    elif mon_kind == "Product(Sum, Max, Min)":
        body_f = [LetStmt(["z"], ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)))]
        r_stmts.append(LetStmt(["a0", "a1", "a2"], TileFoldExpr("f0", "j", "M", mon_kind, body_f, TupleExpr([VarRef("z"), BinOp("*", VarRef("z"), NumLit(2.0)), UnaryOp("-", VarRef("z"))]))))
        r_stmts.append(StoreStmt("st0", "Y", [VarRef("r")], BinOp("+", BinOp("+", VarRef("a0"), VarRef("a1")), VarRef("a2"))))
    elif mon_kind == "Welford":
        body_f = [LetStmt(["z"], ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)))]
        r_stmts.append(LetStmt(["wc", "wm", "wq"], TileFoldExpr("f0", "j", "M", "Welford", body_f, VarRef("z"))))
        r_stmts.append(StoreStmt("st0", "Y", [VarRef("r")], BinOp("+", VarRef("wm"), BinOp("/", VarRef("wq"), BinOp("+", VarRef("wc"), NumLit(1.0))))))
    elif mon_kind in ("ArgMin", "ArgMax"):
        body_f = [LetStmt(["z"], ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)))]
        r_stmts.append(LetStmt(["av", "ai"], TileFoldExpr("f0", "j", "M", mon_kind, body_f, VarRef("z"))))
        r_stmts.append(StoreStmt("st0", "Y", [VarRef("r")], BinOp("+", VarRef("av"), UnaryOp("f32", VarRef("ai")))))
    elif mon_kind == "Entropy":
        body_f = [LetStmt(["z"], BinOp("*", ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)), NumLit(0.2)))]
        r_stmts.append(LetStmt(["em", "el", "es"], TileFoldExpr("f0", "j", "M", "Entropy", body_f, VarRef("z"))))
        r_stmts.append(StoreStmt("st0", "Y", [VarRef("r")], BinOp("+", VarRef("em"), BinOp("/", VarRef("es"), BinOp("+", VarRef("el"), NumLit(1e-4))))))
    elif mon_kind == "OnlineLSE":
        body_f = [LetStmt(["z"], BinOp("*", ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)), NumLit(0.2)))]
        if rng.random() < 0.5:
            f_res = UnaryOp("lift_lse", MaskExpr(BinOp("<=", VarRef("j"), VarRef("r")), VarRef("z"), AbsentExpr()))
        else:
            f_res = UnaryOp("lift_lse", VarRef("z"))
        r_stmts.append(LetStmt(["lm", "ll"], TileFoldExpr("f0", "j", "M", "OnlineLSE", body_f, f_res)))
        r_stmts.append(StoreStmt("st0", "Y", [VarRef("r")], BinOp("+", VarRef("lm"), UnaryOp("log", BinOp("+", VarRef("ll"), NumLit(1e-4))))))
    else:
        # Sum / Max / Min with optional absent mask (both orders) OR int yield!
        body_f = [LetStmt(["z"], ContractExpr("c0", IndexExpr("B", [VarRef("r"), None]), IndexExpr("W", [VarRef("j"), None], transposed=True)))]
        sub_m = rng.randrange(4)
        if sub_m == 0:
            f_res = VarRef("z")
        elif sub_m == 1:
            f_res = MaskExpr(BinOp("<=", VarRef("j"), VarRef("r")), VarRef("z"), AbsentExpr())
        elif sub_m == 2:
            f_res = MaskExpr(BinOp(">", VarRef("j"), VarRef("r")), AbsentExpr(), VarRef("z"))
        else:
            f_res = VarRef("j")  # integer idx yielded directly into float monoid!
        r_stmts.append(LetStmt(["rv"], TileFoldExpr("f0", "j", "M", mon_kind, body_f, f_res)))
        r_stmts.append(StoreStmt("st0", "Y", [VarRef("r")], VarRef("rv")))

    prog = BeanProgram(
        name=f"diff_c_{idx}",
        inputs=[
            Param("Sq", "f32", ["N", "N"]),
            Param("B", "f32", ["N", "D"]),
            Param("W", "f32", ["M", "D"]),
            Param("T", "i32", ["N"]),
            Param("s", "f32", []),
        ],
        outputs=[Param("Y", "f32", ["N"])],
        body=[ParStmt("p0", "r", "N", r_stmts)],
    )
    dims = {"N": 3, "M": 4, "D": 3}
    inp_sets = []
    for _ in range(3):
        inp_sets.append({
            "Sq": [round(rng.uniform(-1.5, 1.5), 3) for _ in range(9)],
            "B": [round(rng.uniform(-1.5, 1.5), 3) for _ in range(9)],
            "W": [round(rng.uniform(-1.5, 1.5), 3) for _ in range(12)],
            "T": [rng.randrange(4) for _ in range(3)],
            "s": round(rng.uniform(-1.0, 1.0), 3),
        })
    return prog, dims, inp_sets


def gen_family_d_4d_repeated(rng: random.Random, idx: int) -> Tuple[BeanProgram, Dict[str, int], List[Dict[str, Any]]]:
    """4D repeated-dimension indexing `[B, H, N, N]` + 4D contractions."""
    g = TypedASTGen(rng)
    f_vars: List[str] = []
    i_vars: List[str] = ["B", "H", "N", "D"]
    idx_vars: List[Tuple[str, str]] = [("b", "B"), ("h", "H"), ("i", "N"), ("j", "N")]
    b_vars: List[str] = []

    j_body: List[Stmt] = []
    j_body.append(LetStmt(["x_ij"], IndexExpr("X", [VarRef("b"), VarRef("h"), VarRef("i"), VarRef("j")])))
    j_body.append(LetStmt(["x_ji"], IndexExpr("X", [VarRef("b"), VarRef("h"), VarRef("j"), VarRef("i")])))
    f_vars.extend(["x_ij", "x_ji"])
    if rng.random() < 0.6:
        j_body.append(LetStmt(["dot"], ContractExpr(
            "c0",
            IndexExpr("Q", [VarRef("b"), VarRef("h"), VarRef("i"), None]),
            IndexExpr("K", [VarRef("b"), VarRef("h"), VarRef("j"), None], transposed=True),
        )))
        f_vars.append("dot")
    if rng.random() < 0.5:
        ix_n = SafeIdxExpr("wrap_idx", BinOp("+", VarRef("i"), VarRef("j")), "N")
        j_body.append(LetStmt(["x_wr"], IndexExpr("X", [VarRef("b"), VarRef("h"), ix_n, VarRef("j")])))
        f_vars.append("x_wr")
    out_e = g.gen_f_expr(f_vars, i_vars, idx_vars, b_vars, 2)
    j_body.append(StoreStmt("s0", "Y", [VarRef("b"), VarRef("h"), VarRef("i"), VarRef("j")], out_e))

    prog = BeanProgram(
        name=f"diff_d_{idx}",
        inputs=[
            Param("X", "f32", ["B", "H", "N", "N"]),
            Param("Q", "f32", ["B", "H", "N", "D"]),
            Param("K", "f32", ["B", "H", "N", "D"]),
        ],
        outputs=[Param("Y", "f32", ["B", "H", "N", "N"])],
        body=[ParStmt("p0", "b", "B", [ParStmt("p1", "h", "H", [ParStmt("p2", "i", "N", [ParStmt("p3", "j", "N", j_body)])])])],
    )
    dims = {"B": 2, "H": 2, "N": 3, "D": 2}
    inp_sets = []
    for _ in range(3):
        inp_sets.append({
            "X": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(2 * 2 * 3 * 3)],
            "Q": [round(rng.uniform(-1.5, 1.5), 3) for _ in range(2 * 2 * 3 * 2)],
            "K": [round(rng.uniform(-1.5, 1.5), 3) for _ in range(2 * 2 * 3 * 2)],
        })
    return prog, dims, inp_sets


def gen_family_e_stateful_liveness(rng: random.Random, idx: int) -> Tuple[BeanProgram, Dict[str, int], List[Dict[str, Any]]]:
    """Stateful control flow (`for`, nested `if`, `scatter_add`, `pop_op`, liveness register pressure)."""
    g = TypedASTGen(rng)
    body: List[Stmt] = []
    # Init state `buf[p] := init[p]`
    body.append(ForStmt("l0", "p", "P", [
        StoreStmt("s0", "buf", [VarRef("p")], IndexExpr("init", [VarRef("p")]))
    ]))

    # Pop ops & liveness chain inside `for t in 0..steps`
    t_body: List[Stmt] = []
    t_body.append(LetStmt(["best"], PopOpExpr(rng.choice(["argmin", "argmax"]), "buf", None)))
    t_body.append(LetStmt(["rm"], PopOpExpr(rng.choice(["reduce_min", "reduce_max", "reduce_sum", "reduce_mean"]), "buf", None)))
    t_body.append(LetStmt(["rk"], PopOpExpr("rank_of", "buf", VarRef("best"))))
    t_body.append(LetStmt(["rx"], RandExpr("rand_idx", VarRef("seed"), NumLit(1.0), VarRef("t"), "P")))
    t_body.append(LetStmt(["rv"], RandExpr(rng.choice(["rand_u01", "rand_norm"]), VarRef("seed"), NumLit(2.0), VarRef("t"), None)))

    # Liveness chain of 15-40 lets mixing f/i/b banks
    f_vars = ["rm", "rv"]
    i_vars = ["t", "steps", "seed", "rk", "P"]
    idx_vars = [("best", "P"), ("rx", "P")]
    b_vars: List[str] = []
    chain_len = rng.randint(12, 35)
    for k in range(chain_len):
        vn = f"c{k}"
        if k % 3 == 0:
            t_body.append(LetStmt([vn], g.gen_f_expr(f_vars[-4:], i_vars[-4:], idx_vars, b_vars[-2:], 1)))
            f_vars.append(vn)
        elif k % 3 == 1:
            t_body.append(LetStmt([vn], g.gen_b_expr(f_vars[-4:], i_vars[-4:], idx_vars, b_vars[-2:], 1)))
            b_vars.append(vn)
        else:
            t_body.append(LetStmt([vn], g.gen_i_expr(f_vars[-4:], i_vars[-4:], idx_vars, b_vars[-2:], 1)))
            i_vars.append(vn)

    upd = ClampExpr(g.gen_f_expr(f_vars[-4:], i_vars[-4:], idx_vars, b_vars[-2:], 1), NumLit(-2.0), NumLit(2.0))
    t_body.append(IfStmt(
        "if0",
        VarRef(b_vars[-1]),
        [StoreStmt("s1", "buf", [VarRef("rx")], upd, is_atomic=(rng.random() < 0.5))],
        [StoreStmt("s2", "buf", [VarRef("best")], BinOp("*", upd, NumLit(0.5)))],
    ))
    body.append(ForStmt("l1", "t", "steps", t_body))
    body.append(ForStmt("l2", "p", "P", [
        StoreStmt("s3", "out", [VarRef("p")], IndexExpr("buf", [VarRef("p")]))
    ]))

    prog = BeanProgram(
        name=f"diff_e_{idx}",
        inputs=[Param("init", "f32", ["P"]), Param("steps", "i32", []), Param("seed", "i32", [])],
        outputs=[Param("out", "f32", ["P"])],
        states=[Param("buf", "f32", ["P"])],
        body=body,
    )
    dims = {"P": 5}
    inp_sets = []
    for s_i in range(3):
        inp_sets.append({
            "init": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(5)],
            "steps": 4,
            "seed": 100 + s_i * 37,
        })
    return prog, dims, inp_sets


def gen_family_f_adversarial(rng: random.Random, idx: int) -> Tuple[BeanProgram, Dict[str, int], List[Dict[str, Any]]]:
    """Adversarial corner cases: 1D V1[:], float floordiv/mod, shadowing across if/else,
    multi-dim outer products + multiple views (f32 & i32), depth-5 nesting, domain faults."""
    g = TypedASTGen(rng)
    mode = idx % 4
    if mode == 0:
        # Multi-dim vectors + multiple outer matrices & views created across if/else branches
        body: List[Stmt] = [
            LetStmt(["vw0"], PermuteExpr("A", [1, 0])),
            LetStmt(["vw1"], PermuteExpr("I2", [1, 0])),
        ]
        r_body: List[Stmt] = [
            LetStmt(["u0"], IndexExpr("A", [VarRef("r"), None])),
            LetStmt(["v0"], IndexExpr("B", [VarRef("r"), None])),
            LetStmt(["u1"], BinOp(rng.choice(["+", "-", "*"]), IndexExpr("V1", [None]), NumLit(rng.choice([0.5, 1.5, -2.0])))),
            LetStmt(["m0"], OuterExpr(VarRef("u0"), VarRef("v0"))),
            LetStmt(["m1"], OuterExpr(VarRef("v0"), VarRef("u1"))),
            LetStmt(["jm"], SafeIdxExpr("wrap_idx", BinOp("+", VarRef("r"), VarRef("k")), "M")),
        ]
        c_body: List[Stmt] = [
            LetStmt(["acc"], BinOp(
                "+",
                BinOp("+", IndexExpr("m0", [VarRef("c"), VarRef("jm")]), IndexExpr("m1", [VarRef("jm"), VarRef("c")])),
                BinOp("+", IndexExpr("vw0", [VarRef("c"), VarRef("r")]), UnaryOp("f32", IndexExpr("vw1", [VarRef("c"), VarRef("r")]))),
            )),
            StoreStmt("s0", "Y", [VarRef("r"), VarRef("c")], VarRef("acc")),
        ]
        r_body.append(ParStmt("p1", "c", "D", c_body))
        body.append(ParStmt("p0", "r", "N", r_body))
        prog = BeanProgram(
            name=f"diff_f_{idx}",
            inputs=[
                Param("A", "f32", ["N", "D"]),
                Param("B", "f32", ["N", "M"]),
                Param("V1", "f32", ["D"]),
                Param("I2", "i32", ["N", "D"]),
                Param("k", "i32", []),
            ],
            outputs=[Param("Y", "f32", ["N", "D"])],
            body=body,
        )
        dims = {"N": 3, "D": 3, "M": 2}
        inp_sets = [{
            "A": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(9)],
            "B": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(6)],
            "V1": [round(rng.uniform(-2.0, 2.0), 3) for _ in range(3)],
            "I2": [rng.randint(-5, 5) for _ in range(9)],
            "k": rng.randint(-2, 5),
        } for _ in range(3)]
        return prog, dims, inp_sets

    if mode == 1:
        # Float floordiv / mod + integer clamp + variable shadowing across let & if/else
        f_vars = ["x", "s"]
        i_vars = ["N"]
        idx_vars = [("i", "N")]
        b_vars: List[str] = []
        i_body: List[Stmt] = [
            LetStmt(["x"], IndexExpr("X", [VarRef("i")])),
            LetStmt(["q"], BinOp("floordiv", VarRef("x"), NumLit(float(rng.choice([2, 3, -2]))))),
            LetStmt(["rm"], BinOp("mod", BinOp("*", VarRef("x"), NumLit(2.0)), NumLit(float(rng.choice([3, 4]))))),
            LetStmt(["ic"], ClampExpr(VarRef("q"), UnaryOp("i32", NumLit(-2.0)), UnaryOp("i32", NumLit(3.0)))),
            LetStmt(["v"], BinOp("+", VarRef("x"), UnaryOp("f32", VarRef("ic")))),
            IfStmt(
                "if0",
                g.gen_b_expr(f_vars, i_vars + ["q", "rm"], idx_vars, b_vars, 1),
                [
                    LetStmt(["v"], BinOp("*", VarRef("v"), NumLit(2.5))),
                    StoreStmt("s0", "Y", [VarRef("i")], BinOp("+", VarRef("v"), UnaryOp("f32", VarRef("rm")))),
                ],
                [
                    LetStmt(["v"], BinOp("-", VarRef("v"), NumLit(1.5))),
                    StoreStmt("s1", "Y", [VarRef("i")], BinOp("-", VarRef("v"), UnaryOp("f32", VarRef("q")))),
                ],
            ),
            # Outer `v` must still hold its pre-if value!
            StoreStmt("s2", "Z", [VarRef("i")], BinOp("+", IndexExpr("X", [VarRef("i")]), VarRef("v"))),
        ]
        prog = BeanProgram(
            name=f"diff_f_{idx}",
            inputs=[Param("X", "f32", ["N"]), Param("s", "f32", [])],
            outputs=[Param("Y", "f32", ["N"]), Param("Z", "f32", ["N"])],
            body=[ParStmt("p0", "i", "N", i_body)],
        )
        dims = {"N": 4}
        inp_sets = [{
            "X": [round(rng.uniform(-4.5, 4.5), 3) for _ in range(4)],
            "s": round(rng.uniform(-2.0, 2.0), 3),
        } for _ in range(3)]
        return prog, dims, inp_sets

    if mode == 2:
        # Depth-5 nested control flow (par + 4 nested if/else)
        def _nest_if(d: int) -> Stmt:
            thr = NumLit(float(d) - 1.5)
            cond = BinOp(rng.choice([">", "<=", ">="]), VarRef("x"), thr)
            if d == 3:
                return IfStmt(
                    f"if{d}", cond,
                    [StoreStmt(f"sa{d}", "Y", [VarRef("i")], BinOp("*", VarRef("x"), NumLit(float(d + 2))))],
                    [StoreStmt(f"sb{d}", "Y", [VarRef("i")], BinOp("+", VarRef("x"), NumLit(float(d))))],
                )
            return IfStmt(
                f"if{d}", cond,
                [_nest_if(d + 1)],
                [StoreStmt(f"sc{d}", "Y", [VarRef("i")], BinOp("-", VarRef("x"), NumLit(float(d + 1))))],
            )
        prog = BeanProgram(
            name=f"diff_f_{idx}",
            inputs=[Param("X", "f32", ["N"])],
            outputs=[Param("Y", "f32", ["N"])],
            body=[ParStmt("p0", "i", "N", [LetStmt(["x"], IndexExpr("X", [VarRef("i")])), _nest_if(0)])],
        )
        dims = {"N": 5}
        inp_sets = [{"X": [round(rng.uniform(-3.0, 3.0), 3) for _ in range(5)]} for _ in range(3)]
        return prog, dims, inp_sets

    # mode == 3: Domain-fault equivalence fuzzing (some inputs valid, some trigger log/sqrt/div_by_zero!)
    fault_op = rng.choice(["log", "sqrt", "div"])
    if fault_op == "log":
        e_out: Expr = UnaryOp("log", IndexExpr("X", [VarRef("i")]))
    elif fault_op == "sqrt":
        e_out = UnaryOp("sqrt", IndexExpr("X", [VarRef("i")]))
    else:
        e_out = BinOp("/", NumLit(1.0), IndexExpr("X", [VarRef("i")]))
    prog = BeanProgram(
        name=f"diff_f_{idx}",
        inputs=[Param("X", "f32", ["N"])],
        outputs=[Param("Y", "f32", ["N"])],
        body=[ParStmt("p0", "i", "N", [StoreStmt("s0", "Y", [VarRef("i")], e_out)])],
    )
    dims = {"N": 4}
    inp_sets = [
        {"X": [round(rng.uniform(0.5, 3.0), 3) for _ in range(4)]},
        {"X": [round(rng.choice([-2.0, 0.0, 1.5]), 3) for _ in range(4)]},
        {"X": [round(rng.uniform(-1.0, 2.0), 3) for _ in range(4)]},
    ]
    return prog, dims, inp_sets


def run_differential_suite(n_per_family: int = 100, seed: int = 20261220) -> None:
    test_explicit_counterexamples()
    rng = random.Random(seed)
    families = [
        ("A_scalar_mixed", gen_family_a_scalar_mixed),
        ("B_vector_bcast", gen_family_b_vector_broadcast),
        ("C_folds_scans", gen_family_c_folds_scans),
        ("D_4d_repeated", gen_family_d_4d_repeated),
        ("E_stateful_live", gen_family_e_stateful_liveness),
        ("F_adversarial", gen_family_f_adversarial),
    ]
    total_ok = 0
    total_fc = 0
    for fname, gen_fn in families:
        ok_cnt = 0
        fc_cnt = 0
        for i in range(n_per_family):
            prog, dims, inp_sets = gen_fn(rng, i)
            st = _assert_roundtrip_equiv(
                prog, dims, inp_sets,
                label=f"{fname}#{i}",
                allow_fail_closed=False,
            )
            if st == "ok":
                ok_cnt += 1
            else:
                fc_cnt += 1
        total_ok += ok_cnt
        total_fc += fc_cnt
        print(f"  [PASS] {fname:16s}: {ok_cnt}/{n_per_family} round-tripped & matched across 3 random input sets (fail_closed={fc_cnt})")
    print(f"\nALL {total_ok} TYPE-DIRECTED DIFFERENTIAL `.bean` <-> `.gbean` v2 PROGRAMS PASSED (0 mismatches)!")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    run_differential_suite(n_per_family=n)
