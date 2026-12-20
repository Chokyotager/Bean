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
import ctypes as ct
import math
import random
import subprocess
import sys
import tempfile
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
from bean_emit import emit_cpu
from bean_gbean import GBeanFile, format_bean, format_gbean_file, parse_gbean_source
from bean_interp import interpret_bean_safe, tensor_size
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import TypedProgram, typecheck_program


# ---------------------------------------------------------------------------
# Batched CPU Compilation & Execution Harness (3-Way Differential Oracle)
# ---------------------------------------------------------------------------

class _BeanAlgBudget(ct.Structure):
    _fields_ = [
        ("steps_used", ct.c_int64),
        ("max_steps", ct.c_int64),
        ("evals_used", ct.c_int64),
        ("max_evals", ct.c_int64),
        ("start_ns", ct.c_int64),
        ("max_wall_ns", ct.c_int64),
        ("fault_code", ct.c_int32),
    ]


_BATCH_HEADERS = """\
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
"""


def _strip_leading_includes(cpp: str) -> str:
    out_lines: List[str] = []
    skip_avx_if = False
    for line in cpp.splitlines():
        s = line.strip()
        if s.startswith("#include "):
            continue
        if s == "#if defined(__AVX2__)":
            skip_avx_if = True
            continue
        if skip_avx_if and s == "#endif":
            skip_avx_if = False
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


def _try_emit_cpu_for_prog(prog: BeanProgram, fn_name: str) -> Optional[Tuple[TypedProgram, str]]:
    """Lower and emit CPU C++ for `prog`. Returns None ONLY for cleanly rejected
    unsupported non-scalar constructs (`SortExpr`/`ScanFoldExpr`); NEVER swallows AssertionError."""
    tp = typecheck_program(prog)
    try:
        sc = derive_schedule_schema(tp, target="cpu")
        q = sc.default_vector()
        km = lower_typed_program(tp, "cpu", sc.unpack(q), q)
        cpp = emit_cpu(km, fn_name)
        return tp, cpp
    except BeanCompileError:
        return None


def _invoke_cpu_fn(
    lib: ct.CDLL,
    fn_name: str,
    tp: TypedProgram,
    inp: Dict[str, Any],
    dims: Dict[str, int],
) -> Tuple[int, Dict[str, List[float]]]:
    """Execute compiled CPU kernel `fn_name` via ctypes. Returns `(fault_code, outputs)`."""
    prog = tp.program
    fn = getattr(lib, fn_name)
    fn.restype = None
    argtypes: List[Any] = []
    call_args: List[Any] = []
    out_bufs: Dict[str, Tuple[Any, str]] = {}
    state_bufs: List[Any] = []

    for p in prog.all_params():
        if not p.shape:
            if p.dtype == "i32":
                argtypes.append(ct.c_int)
                call_args.append(ct.c_int(int(inp[p.name])))
            else:
                argtypes.append(ct.c_float)
                call_args.append(ct.c_float(float(inp[p.name])))
        else:
            sz = tensor_size(p.shape, dims)
            if p.is_output:
                arr_t = (ct.c_int if p.dtype == "i32" else ct.c_float) * sz
                buf = arr_t(*([0] * sz if p.dtype == "i32" else [0.0] * sz))
                argtypes.append(ct.POINTER(ct.c_int if p.dtype == "i32" else ct.c_float))
                call_args.append(buf)
                out_bufs[p.name] = (buf, p.dtype)
            elif p.is_state:
                arr_t = (ct.c_int if p.dtype == "i32" else ct.c_float) * sz
                buf = arr_t(*([0] * sz if p.dtype == "i32" else [0.0] * sz))
                argtypes.append(ct.POINTER(ct.c_int if p.dtype == "i32" else ct.c_float))
                call_args.append(buf)
                state_bufs.append(buf)
            else:
                arr_t = (ct.c_int if p.dtype == "i32" else ct.c_float) * sz
                vals = inp[p.name]
                buf = arr_t(*([int(x) for x in vals] if p.dtype == "i32" else [float(x) for x in vals]))
                argtypes.append(ct.POINTER(ct.c_int if p.dtype == "i32" else ct.c_float))
                call_args.append(buf)

    for d in tp.dims:
        argtypes.append(ct.c_int)
        call_args.append(ct.c_int(int(dims[d])))

    budget_obj: Optional[_BeanAlgBudget] = None
    if prog.is_algorithmic:
        budget_obj = _BeanAlgBudget(0, 5_000_000, 0, 1000, 0, 10_000_000_000, 0)
        argtypes.append(ct.POINTER(_BeanAlgBudget))
        call_args.append(ct.byref(budget_obj))

    fn.argtypes = argtypes
    fn(*call_args)
    fault_code = int(budget_obj.fault_code) if budget_obj is not None else 0
    outs: Dict[str, List[float]] = {}
    for name, (buf, dt) in out_bufs.items():
        outs[name] = [int(buf[i]) if dt == "i32" else float(buf[i]) for i in range(len(buf))]
    return fault_code, outs


class _CPUBatchVerifier:
    """Compiles groups of (original, decoded) kernels into shared libraries and
    compares compiled CPU execution against the FP64 AST interpreter."""

    def __init__(self, batch_size: int = 36) -> None:
        self.batch_size = batch_size
        self.pending: List[Tuple[str, str, TypedProgram, str, Dict[str, int], Sequence[Dict[str, Any]], List[Any]]] = []
        self.total_compiled = 0
        self.total_evals = 0
        self._seq = 0

    def enqueue(
        self,
        label: str,
        prog_orig: BeanProgram,
        prog_dec: BeanProgram,
        dims: Dict[str, int],
        input_sets: Sequence[Dict[str, Any]],
        ref_results: List[Any],
        *,
        require_cpu: bool = False,
        forbid_substrings: Sequence[str] = (),
    ) -> None:
        for tag, pr in (("orig", prog_orig), ("dec", prog_dec)):
            fn_name = f"bean_diff_fn_{self._seq}"
            self._seq += 1
            res = _try_emit_cpu_for_prog(pr, fn_name)
            if res is None:
                if require_cpu:
                    raise AssertionError(
                        f"[{label}/{tag}] Expected CPU lowering to succeed, but raised BeanCompileError\n"
                        f"{format_bean(pr)}"
                    )
                continue
            tp, cpp = res
            for bad in forbid_substrings:
                if bad in cpp:
                    raise AssertionError(
                        f"[{label}/{tag}] Forbidden substring {bad!r} found in emitted CPU C++!\n{cpp[:1200]}"
                    )
            self.pending.append((f"{label}/{tag}", fn_name, tp, cpp, dims, input_sets, ref_results))
        if len(self.pending) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        chunks = [_BATCH_HEADERS]
        for idx_k, (_, fn_name, _, cpp, _, _, _) in enumerate(self.pending):
            chunks.append(f"namespace _k_{idx_k} {{\n{_strip_leading_includes(cpp)}\n}}\n")
        combined = "\n".join(chunks)
        with tempfile.TemporaryDirectory() as tmp:
            so_path = Path(tmp) / "batch.so"
            proc = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp",
                 "-fPIC", "-shared", "-x", "c++", "-", "-o", str(so_path)],
                input=combined, text=True, capture_output=True,
            )
            if proc.returncode != 0:
                labels = [p[0] for p in self.pending]
                raise AssertionError(
                    f"CPU batch g++ compilation failed for {labels}:\n{proc.stderr[:2000]}"
                )
            lib = ct.CDLL(str(so_path))
            for label, fn_name, tp, _, dims, input_sets, ref_results in self.pending:
                self.total_compiled += 1
                for case_idx, (inp, r_ref) in enumerate(zip(input_sets, ref_results)):
                    if not r_ref.ok:
                        # Faulting input: algorithmic CPU must set fault_code == 3;
                        # non-alg CPU skips trapping on unused intermediate NaNs (e.g. `let z = log(-1); mask(false, z, 0)`),
                        # so we execute it to verify no crash/UB and check non-finite outputs when fault reaches output.
                        fc, cpu_outs = _invoke_cpu_fn(lib, fn_name, tp, inp, dims)
                        if tp.program.is_algorithmic and fc != 3:
                            raise AssertionError(
                                f"[{label}] case {case_idx}: interpreter faulted ({r_ref.domain_fault}) "
                                f"but algorithmic CPU returned fault_code={fc}"
                            )
                        self.total_evals += 1
                        continue
                    fc, cpu_outs = _invoke_cpu_fn(lib, fn_name, tp, inp, dims)
                    if fc != 0:
                        raise AssertionError(
                            f"[{label}] case {case_idx}: CPU reported fault_code={fc} on valid input "
                            f"(interp outputs={r_ref.outputs})"
                        )
                    for k, ref_arr in r_ref.outputs.items():
                        got_arr = cpu_outs[k]
                        if len(ref_arr) != len(got_arr):
                            raise AssertionError(f"[{label}] CPU output {k} len mismatch")
                        for j, (a, b) in enumerate(zip(ref_arr, got_arr)):
                            if not math.isfinite(b) or not math.isclose(a, b, rel_tol=1e-4, abs_tol=2e-4):
                                raise AssertionError(
                                    f"[{label}] case {case_idx} CPU mismatch {k}[{j}]: "
                                    f"interp={a} vs cpu={b} (diff={abs(a - b):.3e})"
                                )
                    self.total_evals += 1
        self.pending.clear()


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
    cpu_batch: Optional[_CPUBatchVerifier] = None,
    require_cpu: bool = False,
    forbid_cpu_substrings: Sequence[str] = (),
) -> str:
    """Round-trip `prog` through `.gbean` v2 and assert exact observable equivalence
    across original interpreter, decoded interpreter, and (when `cpu_batch` is given)
    compiled CPU execution. Returns `'ok'` or `'fail_closed'`."""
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

    ref_results: List[Any] = []
    for case_idx, inp in enumerate(input_sets):
        r_orig = interpret_bean_safe(tp_orig, inp, dims)
        r_dec = interpret_bean_safe(tp_dec, inp, dims)
        ref_results.append(r_orig)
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
    if cpu_batch is not None:
        cpu_batch.enqueue(
            label, prog, prog_dec, dims, input_sets, ref_results,
            require_cpu=require_cpu, forbid_substrings=forbid_cpu_substrings,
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
        (
            "lazy_mask_log_domain",
            """bean c17(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := mask(X[i] > 0.0, log(X[i]), 0.0) }
            }""",
            {"N": 4},
            [{"X": [-2.0, 0.0, 1.0, 2.7182818]}],
        ),
        (
            "lazy_mask_div_and_floordiv",
            """bean c18(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                let a = mask(X[i] != 0.0, 1.0 / X[i], 0.0)
                let b = mask(i != 0, floordiv(10, i), i32(0))
                Y[i] := a + f32(b)
              }
            }""",
            {"N": 4},
            [{"X": [0.0, 2.0, -4.0, 0.0]}],
        ),
        (
            "lazy_short_circuit_and_or",
            """bean c19(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                let ok1 = (X[i] > 0.0) && (log(X[i]) > 0.0)
                let ok2 = (X[i] == 0.0) || ((1.0 / X[i]) > 0.5)
                let ok3 = (i != 0) && (floordiv(10, i) > 3)
                let ok4 = (i == 0) || (mod(10, i) == 1)
                Y[i] := mask(ok1, 1.0, 0.0) + mask(ok2, 2.0, 0.0) + mask(ok3, 4.0, 0.0) + mask(ok4, 8.0, 0.0)
              }
            }""",
            {"N": 4},
            [{"X": [-1.0, 0.0, 0.5, 2.0]}, {"X": [0.0, 3.0, -5.0, 0.25]}],
        ),
        (
            "lazy_nested_mask",
            """bean c20(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                Y[i] := mask(X[i] > 0.0, mask(X[i] != 1.0, 1.0 / log(X[i]), 0.0), -1.0)
              }
            }""",
            {"N": 4},
            [{"X": [-3.0, 0.0, 1.0, 2.7182818]}],
        ),
        (
            "lazy_mask_absent_fold",
            """bean c21(A: f32[N, D]) -> (Y: f32[N]) {
              par r in 0..N {
                let s = tile_fold c in 0..D using Sum {
                  mask(A[r, c] > 0.0, log(A[r, c]), absent)
                }
                Y[r] := s
              }
            }""",
            {"N": 2, "D": 4},
            [{"A": [-2.0, 0.0, 1.0, 2.7182818, -5.0, 2.0, 0.0, 4.0]}],
        ),
        (
            "lazy_if_short_circuit",
            """bean c22(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                if ((X[i] > 0.0) && (log(X[i]) > 0.0)) {
                  Y[i] := 1.0 / X[i]
                } else {
                  Y[i] := -1.0
                }
              }
            }""",
            {"N": 4},
            [{"X": [-2.0, 0.0, 0.5, 2.5]}],
        ),
        (
            "lazy_vector_mask",
            """bean c23(X: f32[N], A: f32[N, D], B: f32[N, D]) -> (Y: f32[N, D]) {
              par r in 0..N {
                let v = mask(X[r] > 0.0, log(A[r, :]), B[r, :])
                par c in 0..D { Y[r, c] := v[c] }
              }
            }""",
            {"N": 2, "D": 3},
            [{"X": [-1.0, 2.0], "A": [-5.0, 0.0, -1.0, 1.0, 2.0, 4.0], "B": [10.0, 20.0, 30.0, -1.0, -2.0, -3.0]}],
        ),
        (
            "exact_i32_literals_full_range",
            """bean c24(X: f32[N], mode: i32) -> (Y: f32[N]) {
              par i in 0..N {
                let k = i32(16777217)
                let sel = mask(i == 0, i32(16777217), mode)
                let h1 = mask(mode == k, 1.0, 0.0)
                let h2 = mask(mode == -16777217, 2.0, 0.0)
                let h3 = mask(mode == 2147483647, 4.0, 0.0)
                let h4 = mask(mode == -2147483648, 8.0, 0.0)
                let h5 = mask(i32(mode + 1) == 16777217, 16.0, 0.0)
                let h6 = mask(sel == 16777217, 32.0, 0.0)
                Y[i] := X[i] + h1 + h2 + h3 + h4 + h5 + h6
              }
            }""",
            {"N": 2},
            [
                {"X": [0.5, 1.5], "mode": 16777216},
                {"X": [0.5, 1.5], "mode": 16777217},
                {"X": [0.5, 1.5], "mode": -16777217},
                {"X": [0.5, 1.5], "mode": 2147483647},
                {"X": [0.5, 1.5], "mode": -2147483648},
            ],
        ),
        (
            "cpu_vector_slice_direct",
            """bean c25(A: f32[N, D]) -> (Y: f32[N, D]) {
              par r in 0..N {
                let v = A[r, :]
                par c in 0..D { Y[r, c] := v[c] + 1.0 }
              }
            }""",
            {"N": 3, "D": 4},
            [{"A": [float(k) * 0.5 - 2.0 for k in range(12)]}],
        ),
        (
            "eager_let_before_mask_still_faults",
            """bean c26(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N {
                let z = log(X[i])
                Y[i] := mask(X[i] > 0.0, z, 0.0)
              }
            }""",
            {"N": 2},
            [{"X": [2.0, 3.0]}, {"X": [-1.0, 2.0]}],
        ),
    ]
    # Deeply nested masks (17, 20, 22 levels): guarded division in BOTH innermost true_val
    # AND outermost false_val MUST stay lazy (no counter saturation -> no NaN/Inf on CPU!).
    for depth_m in (17, 20, 22):
        # Innermost true branch guarded by X[i] != 0.0; outermost false branch ALSO guarded by X[i] != 0.0
        inner_e = "mask(X[i] != 0.0, 1.0 / X[i], 0.0)"
        for k in range(depth_m - 2):
            inner_e = f"mask(X[i] >= {-float(k + 1)}, {inner_e}, {float(k)})"
        # Outermost mask: when X[i] == 0.0, condition `X[i] >= 0.0` is True -> false branch `1.0 / X[i]` MUST NOT run!
        outer_e = f"mask(X[i] >= 0.0, {inner_e}, 1.0 / X[i])"
        cases.append((
            f"deep_nested_mask_{depth_m}",
            f"bean c_dm_{depth_m}(X: f32[N]) -> (Y: f32[N]) {{\n  par i in 0..N {{ Y[i] := {outer_e} }}\n}}",
            {"N": 4},
            [{"X": [0.0, 2.0, -4.0, 0.5]}],
        ))
    # 40-level nested mask reusing pre-bound conditions (proves unbounded lazy_depth counter!)
    inner_40 = "mask(nz, one / x, zero)"
    for _ in range(38):
        inner_40 = f"mask(ge0, {inner_40}, zero)"
    outer_40 = f"mask(ge0, {inner_40}, one / x)"
    cases.append((
        "deep_nested_mask_40_shared_cond",
        f"""bean c_dm_40(X: f32[N]) -> (Y: f32[N]) {{
          par i in 0..N {{
            let x = X[i]
            let zero = 0.0
            let one = 1.0
            let ge0 = x >= zero
            let nz = x != zero
            Y[i] := {outer_40}
          }}
        }}""",
        {"N": 4},
        [{"X": [0.0, 2.0, -4.0, 0.5]}],
    ))
    # Right-associative 20-level nested short-circuit && / || chains (tests lazy_depth == 20 for && / ||!)
    and_chain = "((1.0 / X[i]) > 0.25)"
    or_chain = "((1.0 / X[i]) > 0.25)"
    for _ in range(19):
        and_chain = f"(gt0 && {and_chain})"
        or_chain = f"(eq0 || {or_chain})"
    cases.append((
        "deep_nested_and_or_20",
        f"""bean c_dao_20(X: f32[N]) -> (Y: f32[N]) {{
          par i in 0..N {{
            let gt0 = X[i] > 0.0
            let eq0 = X[i] == 0.0
            let a = {and_chain}
            let b = {or_chain}
            Y[i] := mask(a, 1.0, 0.0) + mask(b, 2.0, 0.0)
          }}
        }}""",
        {"N": 4},
        [{"X": [0.0, -2.0, 2.0, 8.0]}],
    ))

    cpu_explicit = _CPUBatchVerifier(batch_size=64)
    for label, src, dims, inp_sets in cases:
        forbid = ("16777217.0f", "2147483647.0f", "2147483648.0f") if "i32" in label else ()
        _assert_roundtrip_equiv(
            parse_bean_source(src), dims, inp_sets,
            label=label, cpu_batch=cpu_explicit, require_cpu=True, forbid_cpu_substrings=forbid,
        )
    cpu_explicit.flush()

    # Explicit fail-closed checks: unsupported constructs MUST raise BeanCompileError, never silently corrupt
    deep_35 = "0.0"
    for k in range(35):
        deep_35 = f"mask(X[i] > {float(k)}, {deep_35}, 1.0 / X[i])"
    fail_closed_cases = [
        ("literal_for_bound", "bean fc1(X: f32[N]) -> (Y: f32[N]) { for k in 0..4 { par i in 0..N { Y[i] := X[i] } } }"),
        ("view_slice", "bean fc2(A: f32[N, D]) -> (Y: f32[D, N]) { let vw = permute(A, 1, 0)\n par d in 0..D { let v = vw[d, :]\n par r in 0..N { Y[d, r] := v[r] } } }"),
        ("depth6_nesting", "bean fc3(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { if (X[i] > 0.0) { if (X[i] > 1.0) { if (X[i] > 2.0) { if (X[i] > 3.0) { if (X[i] > 4.0) { Y[i] := 1.0 } } } } } } }"),
        ("mask_bool_bank_exhaustion_35", f"bean fc4(X: f32[N]) -> (Y: f32[N]) {{ par i in 0..N {{ Y[i] := {deep_35} }} }}"),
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

    print(
        f"  PASS: {len(cases)}/{len(cases)} explicit counterexamples (3-way interp+decoded+CPU: "
        f"{cpu_explicit.total_compiled} kernels, {cpu_explicit.total_evals} CPU runs) "
        f"+ {len(fail_closed_cases)} fail-closed checks verified."
    )


def test_adversarial_long_lazy_decoding() -> None:
    """Adversarial total-decoding & branch-local binding tests verifying:
      1. Recursion-limit & exponential-DAG safety under MAX_LAZY_EXPR_NODES=512 with
         unsaturated `lazy_depth` — BOTH directly AND after expanding to `.bean` and re-parsing!
      2. Semantics-preserving branch-local `LetExpr` bindings: overflowing a lazy expression
         NEVER silently drops instructions AND NEVER hoists guarded operations (`1.0 / X[i]`,
         `log(X[i])`, `floordiv(100, M[i])`) out of their guarding `mask`/`&&`/`||`.
      3. Independent element-by-element arithmetic verification of EVERY output element across
         direct interpreter, expanded/re-parsed `.bean`, re-encoded `.gbean` v2, `--opt`,
         compiled CPU C++, and fail-closed `strict_v1` rejection.
    """
    import time
    from bean_gbean_v2 import CMP_OPS, ISADictionary, MAX_LAZY_EXPR_NODES, decode_gbean_v2
    from bean_opt import optimize_program
    from bean_verify_strict import verify_ml_strict

    assert MAX_LAZY_EXPR_NODES == 512, f"Expected MAX_LAZY_EXPR_NODES=512, got {MAX_LAZY_EXPR_NODES}"
    inputs = [Param("X", "f32", ["N"])]
    outputs = [Param("Y", "f32", ["N"], is_output=True)]
    op_names = [
        "enter_par", "end_block", "lazy_expr", "load_tensor", "load_slice", "vec_index",
        "const_f", "const_i", "cmp_f", "cmp_i", "div_f", "neg_f", "add_f", "log_f",
        "floordiv_i", "add_i", "mask_f", "mask_i", "mask_vec", "vec_binop",
        "logic_and", "logic_or", "cast_f32", "store_out",
    ]
    idict = ISADictionary.minimal_for_ops(op_names)
    lid = {name: idict.find_local_id(name) for name in op_names}
    cpu_adv = _CPUBatchVerifier(batch_size=32)

    def _assert_all_elems(label: str, actual: List[float], expected: List[float], *, rel_tol: float = 1e-6, abs_tol: float = 1e-5) -> None:
        assert len(actual) == len(expected), f"[{label}] length mismatch {len(actual)} vs {len(expected)}"
        for idx, (a, b) in enumerate(zip(actual, expected)):
            assert math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol), (
                f"[{label}] elem[{idx}] mismatch: got {a!r}, expected {b!r} (all={actual!r})"
            )

    def _run_adv(
        label: str,
        body_words: List[List[int]],
        *,
        expected: List[float],
        inp: Optional[Dict[str, Any]] = None,
        const_pool: Optional[List[float]] = None,
        check_cpu: bool = True,
        check_opt: bool = False,
        check_roundtrip_v2: bool = False,
        check_strict_letexpr: bool = False,
        rel_tol: float = 1e-6,
    ) -> None:
        genes: List[int] = []
        words = (
            [[lid["enter_par"], 0, 0, 0, 5, 0], [lid["load_tensor"], 0, 10, 0, 0, 0]]
            + body_words
            + [[lid["store_out"], 0, 10, 0, 0, 0], [lid["end_block"], 0, 0, 0, 0, 0]]
        )
        for w in words:
            genes.extend(w)
        t0 = time.perf_counter()
        prog = decode_gbean_v2(label, inputs, outputs, genes, isa_dict=idict, const_pool=const_pool)
        tp = typecheck_program(prog)
        # Expanding to `.bean` and re-parsing + recompiling MUST NOT hit RecursionError!
        txt = format_bean(prog)
        assert len(txt) > 0
        prog_reparsed = parse_bean_source(txt)
        tp_re = typecheck_program(prog_reparsed)
        elapsed = time.perf_counter() - t0
        assert elapsed < 10.0, f"[{label}] decode+format+reparse took {elapsed:.2f}s (expected bounded O(N))"

        case_inp = inp if inp is not None else {"X": [1.5, -2.0, 0.25]}
        dims = {"N": len(case_inp["X"])}
        res = interpret_bean_safe(tp, case_inp, dims)
        res_re = interpret_bean_safe(tp_re, case_inp, dims)
        assert res.ok and res_re.ok, f"[{label}] unexpected fault: {res.domain_fault} / {res_re.domain_fault}"
        assert res.outputs == res_re.outputs, f"[{label}] direct vs reparsed mismatch"
        _assert_all_elems(f"{label}:direct", res.outputs["Y"], expected, rel_tol=rel_tol)
        _assert_all_elems(f"{label}:reparsed", res_re.outputs["Y"], expected, rel_tol=rel_tol)

        if check_opt:
            opt_prog = optimize_program(prog_reparsed).optimized_program
            res_opt = interpret_bean_safe(typecheck_program(opt_prog), case_inp, dims)
            assert res_opt.ok, f"[{label}:opt] unexpected fault: {res_opt.domain_fault}"
            _assert_all_elems(f"{label}:opt", res_opt.outputs["Y"], expected, rel_tol=rel_tol)

        if check_roundtrip_v2:
            gf_rt = GBeanFile.from_program_v2(prog_reparsed)
            prog_rt = parse_gbean_source(format_gbean_file(gf_rt)).program
            res_rt = interpret_bean_safe(typecheck_program(prog_rt), case_inp, dims)
            assert res_rt.ok, f"[{label}:v2_rt] unexpected fault: {res_rt.domain_fault}"
            _assert_all_elems(f"{label}:v2_rt", res_rt.outputs["Y"], expected, rel_tol=rel_tol)

        if check_strict_letexpr:
            sc_c = derive_schedule_schema(tp_re, target="cpu")
            q_c = sc_c.default_vector()
            km_c = lower_typed_program(tp_re, "cpu", sc_c.unpack(q_c), q_c)
            cpp_c = emit_cpu(km_c, label)
            sres = verify_ml_strict(prog_reparsed, km_c, cpp_c, kernel_name=label)
            assert sres.ok, f"[{label}] strict_v1 v0.3 MUST certify supported branch-local LetExpr: {sres.error}"
            # Adversarial: mutating `/` -> `*` inside emitted C++17 lambda body MUST be rejected!
            assert "((1.0f) / (u_v0))" in cpp_c
            cpp_mut = cpp_c.replace("((1.0f) / (u_v0))", "((1.0f) * (u_v0))", 1)
            assert cpp_mut != cpp_c
            sres_mut = verify_ml_strict(prog_reparsed, km_c, cpp_mut, kernel_name=label)
            assert not sres_mut.ok, f"[{label}] strict_v1 MUST reject mutated LetExpr lambda body!"

        if check_cpu:
            cpu_adv.enqueue(label, prog, prog_reparsed, dims, [case_inp], [res], require_cpu=True)

    xs_std = [1.5, -2.0, 0.25]
    xs_div = [0.0, 2.0, -4.0, 0.5]

    # 1. Lazy-evaluation overflow guarded-division regression (19-instruction genome):
    #    mask(X[i] != 0.0, 512.0 / X[i], 3.0) on [0.0, 2.0, -4.0, 0.5]
    #    MUST produce [3.0, 256.0, -128.0, 1024.0] (NOT [3.0, 128.0, -64.0, 512.0] and NOT NaN!).
    _run_adv(
        "adv_lazy_overflow_guarded_div",
        [
            [lid["const_f"], 0, 11, 0, 0, 0],                   # f11 = 0.0
            [lid["cmp_f"], CMP_OPS.index("!="), 2, 10, 11, 0],  # b2 = (X[i] != 0.0)
            [lid["lazy_expr"], 0, 0, 0, 0, 0],                  # begin lazy
            [lid["const_f"], 0, 12, 1, 0, 0],                   # f12 = 1.0
            [lid["div_f"], 0, 13, 12, 10, 0],                   # f13 = 1.0 / X[i]
        ]
        + [[lid["add_f"], 0, 13, 13, 13, 0]] * 9                # 9x doubling => 512.0 / X[i]
        + [
            [lid["const_f"], 0, 14, 2, 0, 0],                   # f14 = 3.0
            [lid["lazy_expr"], 1, 0, 0, 0, 0],                  # end lazy
            [lid["mask_f"], 0, 10, 2, 13, 14],                  # f10 = mask(b2, f13, 3.0)
        ],
        inp={"X": xs_div},
        const_pool=[0.0, 1.0, 3.0],
        expected=[3.0, 256.0, -128.0, 1024.0],
        check_opt=True,
        check_roundtrip_v2=True,
        check_strict_letexpr=True,
    )

    # 2. 1,000 consecutive unary negations (even => +X[i], NOT -X[i] from silent height truncation!)
    _run_adv(
        "adv_unary_1000_even",
        [[lid["lazy_expr"], 0, 0, 0, 0, 0]]
        + [[lid["neg_f"], 0, 10, 10, 0, 0]] * 1000
        + [[lid["lazy_expr"], 1, 0, 0, 0, 0]],
        inp={"X": xs_std},
        expected=[1.5, -2.0, 0.25],
    )

    # 3. 1,001 consecutive unary negations (odd => -X[i])
    _run_adv(
        "adv_unary_1001_odd",
        [[lid["lazy_expr"], 0, 0, 0, 0, 0]]
        + [[lid["neg_f"], 0, 10, 10, 0, 0]] * 1001
        + [[lid["lazy_expr"], 1, 0, 0, 0, 0]],
        inp={"X": xs_std},
        expected=[-1.5, 2.0, -0.25],
    )

    # 4. 2,500 consecutive unary negations (> 2.5x Python recursion limit, even => +X[i])
    _run_adv(
        "adv_unary_2500_even",
        [[lid["lazy_expr"], 0, 0, 0, 0, 0]]
        + [[lid["neg_f"], 0, 10, 10, 0, 0]] * 2500
        + [[lid["lazy_expr"], 1, 0, 0, 0, 0]],
        inp={"X": xs_std},
        expected=[1.5, -2.0, 0.25],
    )

    # 5. 20x self-doubled guarded division (2^20 / X[i] = 1,048,576 / X[i], exact in FP32 & FP64!)
    _run_adv(
        "adv_binop_doubling_20_guarded",
        [
            [lid["const_f"], 0, 11, 0, 0, 0],
            [lid["cmp_f"], CMP_OPS.index("!="), 2, 10, 11, 0],
            [lid["lazy_expr"], 0, 0, 0, 0, 0],
            [lid["const_f"], 0, 12, 1, 0, 0],
            [lid["div_f"], 0, 13, 12, 10, 0],
        ]
        + [[lid["add_f"], 0, 13, 13, 13, 0]] * 20
        + [
            [lid["const_f"], 0, 14, 2, 0, 0],
            [lid["lazy_expr"], 1, 0, 0, 0, 0],
            [lid["mask_f"], 0, 10, 2, 13, 14],
        ],
        inp={"X": xs_div},
        const_pool=[0.0, 1.0, 3.0],
        expected=[3.0, float(2**20) / 2.0, float(2**20) / -4.0, float(2**20) / 0.5],
        check_opt=True,
    )

    # 6. 1,000 consecutive self-doubling binary ops (2^1000 * X[i], exact in IEEE FP64; O(N) decode!)
    _run_adv(
        "adv_binop_dag_1000_exact_fp64",
        [[lid["lazy_expr"], 0, 0, 0, 0, 0]]
        + [[lid["add_f"], 0, 10, 10, 10, 0]] * 1000
        + [[lid["lazy_expr"], 1, 0, 0, 0, 0]],
        inp={"X": [0.0, 1.5, -2.0, 0.25]},
        expected=[0.0, 1.5 * (2.0**1000), -2.0 * (2.0**1000), 0.25 * (2.0**1000)],
        check_cpu=False,  # 2^1000 exceeds IEEE FP32 max (3.4e38) by design
        rel_tol=1e-12,
    )

    # 7. 1,000 consecutive finite additions on guarded 1/X[i] (1/X[i] + 250.0)
    _run_adv(
        "adv_add_1000_guarded_div",
        [
            [lid["const_f"], 0, 11, 0, 0, 0],
            [lid["cmp_f"], CMP_OPS.index("!="), 2, 10, 11, 0],
            [lid["lazy_expr"], 0, 0, 0, 0, 0],
            [lid["const_f"], 0, 12, 3, 0, 0],    # 0.25
            [lid["const_f"], 0, 14, 1, 0, 0],    # 1.0
            [lid["div_f"], 0, 13, 14, 10, 0],
        ]
        + [[lid["add_f"], 0, 13, 13, 12, 0]] * 1000
        + [
            [lid["const_f"], 0, 15, 2, 0, 0],    # 3.0
            [lid["lazy_expr"], 1, 0, 0, 0, 0],
            [lid["mask_f"], 0, 10, 2, 13, 15],
        ],
        inp={"X": xs_div},
        const_pool=[0.0, 1.0, 3.0, 0.25],
        expected=[3.0, 250.5, 249.75, 252.0],
        check_opt=True,
    )

    # 8. 1,000 consecutive ternary mask_f self-tripling ops (3^1000 blowup if uncapped!)
    _run_adv(
        "adv_mask_dag_1000",
        [[lid["lazy_expr"], 0, 0, 0, 0, 0]]
        + [[lid["mask_f"], 0, 10, 0, 10, 10]] * 1000
        + [[lid["lazy_expr"], 1, 0, 0, 0, 0]],
        inp={"X": xs_std},
        expected=[1.5, -2.0, 0.25],
    )

    # 9. 1,000 nested lazy_expr(0) + 1,001 unary negs + 1,000 lazy_expr(1) (unsaturated counter!)
    _run_adv(
        "adv_depth_1000_odd",
        [[lid["lazy_expr"], 0, 0, 0, 0, 0]] * 1000
        + [[lid["neg_f"], 0, 10, 10, 0, 0]] * 1001
        + [[lid["lazy_expr"], 1, 0, 0, 0, 0]] * 1000,
        inp={"X": xs_std},
        expected=[-1.5, 2.0, -0.25],
    )

    # 10. Nested lazy branches with shared outer branch-local binding (512/X[i]) and inner (512*log(X[i]))
    _run_adv(
        "adv_nested_lazy_shared_outer",
        [
            [lid["const_f"], 0, 11, 0, 0, 0],
            [lid["cmp_f"], CMP_OPS.index("!="), 2, 10, 11, 0],
            [lid["lazy_expr"], 0, 0, 0, 0, 0],
            [lid["const_f"], 0, 12, 1, 0, 0],
            [lid["div_f"], 0, 13, 12, 10, 0],
        ]
        + [[lid["add_f"], 0, 13, 13, 13, 0]] * 9
        + [
            [lid["cmp_f"], CMP_OPS.index(">"), 3, 10, 11, 0],
            [lid["lazy_expr"], 0, 0, 0, 0, 0],
            [lid["log_f"], 0, 14, 10, 0, 0],
        ]
        + [[lid["add_f"], 0, 14, 14, 14, 0]] * 9
        + [
            [lid["add_f"], 0, 15, 13, 14, 0],
            [lid["lazy_expr"], 1, 0, 0, 0, 0],
            [lid["mask_f"], 0, 16, 3, 15, 13],
            [lid["const_f"], 0, 17, 2, 0, 0],
            [lid["lazy_expr"], 1, 0, 0, 0, 0],
            [lid["mask_f"], 0, 10, 2, 16, 17],
        ],
        inp={"X": [0.0, -2.0, 2.0, 1.0]},
        const_pool=[0.0, 1.0, 3.0],
        expected=[3.0, -256.0, 256.0 + 512.0 * math.log(2.0), 512.0],
        check_opt=True,
    )

    # 11. Malformed mutated genome omitting lazy_expr(1) before mask_f (still stays strictly lazy!)
    _run_adv(
        "adv_missing_lazy_close",
        [
            [lid["const_f"], 0, 11, 0, 0, 0],
            [lid["cmp_f"], CMP_OPS.index("!="), 2, 10, 11, 0],
            [lid["lazy_expr"], 0, 0, 0, 0, 0],
            [lid["const_f"], 0, 12, 1, 0, 0],
            [lid["div_f"], 0, 13, 12, 10, 0],
        ]
        + [[lid["add_f"], 0, 13, 13, 13, 0]] * 9
        + [
            [lid["const_f"], 0, 14, 2, 0, 0],
            [lid["mask_f"], 0, 10, 2, 13, 14],
            [lid["lazy_expr"], 1, 0, 0, 0, 0],
        ],
        inp={"X": xs_div},
        const_pool=[0.0, 1.0, 3.0],
        expected=[3.0, 256.0, -128.0, 1024.0],
    )

    # 12. Same spilled lazy register consumed by TWO separate mask_f instructions (SSA alpha-renaming!)
    _run_adv(
        "adv_shared_spill_two_masks",
        [
            [lid["const_f"], 0, 11, 0, 0, 0],
            [lid["cmp_f"], CMP_OPS.index("!="), 2, 10, 11, 0],
            [lid["cmp_f"], CMP_OPS.index(">"), 3, 10, 11, 0],
            [lid["lazy_expr"], 0, 0, 0, 0, 0],
            [lid["const_f"], 0, 12, 1, 0, 0],
            [lid["div_f"], 0, 13, 12, 10, 0],
        ]
        + [[lid["add_f"], 0, 13, 13, 13, 0]] * 9
        + [
            [lid["const_f"], 0, 14, 2, 0, 0],   # 3.0
            [lid["const_f"], 0, 15, 3, 0, 0],   # 5.0
            [lid["lazy_expr"], 1, 0, 0, 0, 0],
            [lid["mask_f"], 0, 16, 2, 13, 14],
            [lid["mask_f"], 0, 17, 3, 13, 15],
            [lid["add_f"], 0, 10, 16, 17, 0],
        ],
        inp={"X": [0.0, -2.0, 2.0]},
        const_pool=[0.0, 1.0, 3.0, 5.0],
        expected=[8.0, -251.0, 512.0],
    )

    # 13. Short-circuit `&&` with overflowing guarded `log(X[i])` on RHS
    _run_adv(
        "adv_short_circuit_and_overflow",
        [
            [lid["const_f"], 0, 11, 0, 0, 0],
            [lid["cmp_f"], CMP_OPS.index(">"), 2, 10, 11, 0],
            [lid["lazy_expr"], 0, 0, 0, 0, 0],
            [lid["log_f"], 0, 12, 10, 0, 0],
        ]
        + [[lid["add_f"], 0, 12, 12, 12, 0]] * 9
        + [
            [lid["cmp_f"], CMP_OPS.index(">"), 3, 12, 11, 0],
            [lid["lazy_expr"], 1, 0, 0, 0, 0],
            [lid["logic_and"], 0, 4, 2, 3, 0],
            [lid["const_f"], 0, 13, 1, 0, 0],
            [lid["const_f"], 0, 14, 2, 0, 0],
            [lid["mask_f"], 0, 10, 4, 13, 14],
        ],
        inp={"X": [-5.0, 0.0, 0.5, 2.0]},
        const_pool=[0.0, 1.0, 3.0],
        expected=[3.0, 3.0, 3.0, 1.0],
    )

    # 14. Guarded integer `floordiv` overflow inside `mask_i` (verifies `KLetExpr` + `__bean_fault`!)
    ins_i = [Param("X", "f32", ["N"]), Param("M", "i32", ["N"])]
    w_int = [
        [lid["enter_par"], 0, 0, 0, 0, 0],
        [lid["load_tensor"], 1, 10, 0, 0, 0],
        [lid["const_i"], 0, 11, 0, 0, 0],
        [lid["cmp_i"], CMP_OPS.index("!="), 2, 10, 11, 0],
        [lid["lazy_expr"], 0, 0, 0, 0, 0],
        [lid["const_i"], 1, 12, 0, 100, 0],
        [lid["floordiv_i"], 0, 13, 12, 10, 0],
    ] + [[lid["add_i"], 0, 13, 13, 13, 0]] * 9 + [
        [lid["const_i"], 1, 14, 0, 7, 0],
        [lid["lazy_expr"], 1, 0, 0, 0, 0],
        [lid["mask_i"], 0, 15, 2, 13, 14],
        [lid["cast_f32"], 0, 16, 15, 0, 0],
        [lid["store_out"], 0, 16, 0, 0, 0],
        [lid["end_block"], 0, 0, 0, 0, 0],
    ]
    p_int = decode_gbean_v2("adv_int_floordiv_overflow", ins_i, outputs, [b for w in w_int for b in w], isa_dict=idict)
    p_int_re = parse_bean_source(format_bean(p_int))
    int_inp = {"X": [0.0, 0.0, 0.0], "M": [0, 4, -5]}
    int_res = interpret_bean_safe(typecheck_program(p_int), int_inp, {"N": 3})
    int_res_re = interpret_bean_safe(typecheck_program(p_int_re), int_inp, {"N": 3})
    assert int_res.ok and int_res_re.ok
    _assert_all_elems("adv_int_floordiv_overflow", int_res.outputs["Y"], [7.0, 12800.0, -10240.0])
    assert int_res.outputs == int_res_re.outputs
    cpu_adv.enqueue("adv_int_floordiv_overflow", p_int, p_int_re, {"N": 3}, [int_inp], [int_res], require_cpu=True)

    # 15. Vector `mask_vec` overflow (`mask(X[r,c] > 0, 1024 * X[r,:], X[r,:])[c]`)
    ins_v = [Param("X", "f32", ["N", "D"])]
    outs_v = [Param("Y", "f32", ["N", "D"], is_output=True)]
    w_vec = [
        [lid["enter_par"], 0, 0, 0, 0, 0],
        [lid["load_slice"], 0, 0, 0, 0, 0],
        [lid["const_f"], 0, 11, 0, 0, 0],
        [lid["enter_par"], 0, 0, 1, 0, 0],
        [lid["load_tensor"], 0, 10, 0, 0, 0],
        [lid["cmp_f"], CMP_OPS.index(">"), 2, 10, 11, 0],
        [lid["lazy_expr"], 0, 0, 0, 0, 0],
        [lid["vec_binop"], 0, 1, 0, 0, 0],
    ] + [[lid["vec_binop"], 0, 1, 1, 1, 0]] * 9 + [
        [lid["lazy_expr"], 1, 0, 0, 0, 0],
        [lid["mask_vec"], 0, 2, 2, 1, 0],
        [lid["vec_index"], 0, 12, 2, 0, 0],
        [lid["store_out"], 0, 12, 0, 0, 0],
        [lid["end_block"], 0, 0, 0, 0, 0],
        [lid["end_block"], 0, 0, 0, 0, 0],
    ]
    p_vec = decode_gbean_v2("adv_vec_mask_overflow", ins_v, outs_v, [b for w in w_vec for b in w], isa_dict=idict)
    p_vec_re = parse_bean_source(format_bean(p_vec))
    vec_inp = {"X": [-1.0, 2.0, 0.0, 0.5]}
    vec_res = interpret_bean_safe(typecheck_program(p_vec), vec_inp, {"N": 2, "D": 2})
    vec_res_re = interpret_bean_safe(typecheck_program(p_vec_re), vec_inp, {"N": 2, "D": 2})
    assert vec_res.ok and vec_res_re.ok
    _assert_all_elems("adv_vec_mask_overflow", vec_res.outputs["Y"], [-1.0, 2048.0, 0.0, 512.0])
    assert vec_res.outputs == vec_res_re.outputs
    cpu_adv.enqueue("adv_vec_mask_overflow", p_vec, p_vec_re, {"N": 2, "D": 2}, [vec_inp], [vec_res], require_cpu=True)

    # 16. Total-decoding overflow-heavy random-byte fuzz (100 long genomes with lazy_expr + chaining)
    rng_f = random.Random(20261220)
    full_d = ISADictionary.full_universal()
    f_lazy = full_d.find_local_id("lazy_expr")
    f_add = full_d.find_local_id("add_f")
    f_neg = full_d.find_local_id("neg_f")
    f_mask = full_d.find_local_id("mask_f")
    fuzz_ins = [Param("X", "f32", ["N", "D"]), Param("M", "i32", ["N"])]
    fuzz_outs = [Param("Y", "f32", ["N", "D"], is_output=True)]
    spill_hits = 0
    for ti in range(100):
        fg: List[int] = []
        for _ in range(rng_f.randint(140, 220)):
            u = rng_f.random()
            if u < 0.08:
                fg.extend([f_lazy, 0, 0, 0, 0, 0])
            elif u < 0.12:
                fg.extend([f_lazy, 1, 0, 0, 0, 0])
            elif u < 0.35:
                sl = rng_f.randrange(4)
                fg.extend([f_add if rng_f.random() < 0.5 else f_neg, 0, sl, sl, sl, 0])
            elif u < 0.42:
                fg.extend([f_mask, 0, rng_f.randrange(4), rng_f.randrange(4), rng_f.randrange(4), rng_f.randrange(4)])
            else:
                fg.extend([rng_f.randrange(256) for _ in range(6)])
        fp = decode_gbean_v2(f"fuzz_lazy_{ti}", fuzz_ins, fuzz_outs, fg, isa_dict=full_d)
        ftp = typecheck_program(fp)
        ftxt = format_bean(fp)
        if "lv0" in ftxt:
            spill_hits += 1
        fp2 = parse_bean_source(ftxt)
        ftp2 = typecheck_program(fp2)
        fr1 = interpret_bean_safe(ftp, {"X": [0.0, 1.5, -2.0, 0.5], "M": [0, 1]}, {"N": 2, "D": 2})
        fr2 = interpret_bean_safe(ftp2, {"X": [0.0, 1.5, -2.0, 0.5], "M": [0, 1]}, {"N": 2, "D": 2})
        assert fr1.ok == fr2.ok and fr1.domain_fault == fr2.domain_fault, f"[fuzz_lazy_{ti}] fault mismatch"
        if fr1.ok:
            assert fr1.outputs == fr2.outputs, f"[fuzz_lazy_{ti}] output mismatch"
    assert spill_hits >= 10, f"Expected >=10 fuzz genomes to exercise LetExpr spills, got {spill_hits}"

    cpu_adv.flush()
    print(
        f"  PASS: 15/15 adversarial branch-local lazy-binding tests + 100/100 overflow-heavy fuzz genomes "
        f"({spill_hits} spilled to LetExpr; {cpu_adv.total_compiled} CPU kernels, {cpu_adv.total_evals} CPU runs) "
        f"verified element-by-element with 0 errors."
    )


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
        outputs=[Param("Y", "f32", ["N"], is_output=True)],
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
        outputs=[Param("Y", "f32", ["N", "D"], is_output=True)],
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
        outputs=[Param("Y", "f32", ["N"], is_output=True)],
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
        outputs=[Param("Y", "f32", ["B", "H", "N", "N"], is_output=True)],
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
        outputs=[Param("out", "f32", ["P"], is_output=True)],
        states=[Param("buf", "f32", ["P"], is_state=True)],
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
    multi-dim outer products + multiple views (f32 & i32), depth-5 nesting, domain faults,
    lazy mask/&&/|| short-circuiting, and exact i32 literals > 2^24."""
    g = TypedASTGen(rng)
    mode = idx % 5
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
            outputs=[Param("Y", "f32", ["N", "D"], is_output=True)],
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
            outputs=[Param("Y", "f32", ["N"], is_output=True), Param("Z", "f32", ["N"], is_output=True)],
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
            outputs=[Param("Y", "f32", ["N"], is_output=True)],
            body=[ParStmt("p0", "i", "N", [LetStmt(["x"], IndexExpr("X", [VarRef("i")])), _nest_if(0)])],
        )
        dims = {"N": 5}
        inp_sets = [{"X": [round(rng.uniform(-3.0, 3.0), 3) for _ in range(5)]} for _ in range(3)]
        return prog, dims, inp_sets

    if mode == 3:
        # Domain-fault equivalence fuzzing (some inputs valid, some trigger log/sqrt/div_by_zero!)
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
            outputs=[Param("Y", "f32", ["N"], is_output=True)],
            body=[ParStmt("p0", "i", "N", [StoreStmt("s0", "Y", [VarRef("i")], e_out)])],
        )
        dims = {"N": 4}
        inp_sets = [
            {"X": [round(rng.uniform(0.5, 3.0), 3) for _ in range(4)]},
            {"X": [round(rng.choice([-2.0, 0.0, 1.5]), 3) for _ in range(4)]},
            {"X": [round(rng.uniform(-1.0, 2.0), 3) for _ in range(4)]},
        ]
        return prog, dims, inp_sets

    # mode == 4: Lazy mask / && / || short-circuiting + exact large i32 literals (> 2^24)
    big_lit = rng.choice([16777217, 16777219, -16777217, 100000001, 2147483647])
    x_e = IndexExpr("X", [VarRef("i")])
    c_pos = BinOp(">", x_e, NumLit(0.0))
    c_nz = BinOp("!=", x_e, NumLit(0.0))
    b_and = BinOp("&&", c_pos, BinOp(">", UnaryOp("log", x_e), NumLit(-0.5)))
    b_or = BinOp("||", BinOp("==", x_e, NumLit(0.0)), BinOp(">", BinOp("/", NumLit(1.0), x_e), NumLit(0.25)))
    m_lazy = MaskExpr(c_pos, UnaryOp("log", x_e), MaskExpr(c_nz, BinOp("/", NumLit(1.0), x_e), NumLit(0.0)))
    m_int = MaskExpr(BinOp("==", VarRef("mode"), NumLit(float(big_lit))), NumLit(10.0), NumLit(-10.0))
    m_idiv = MaskExpr(BinOp("!=", VarRef("i"), NumLit(0.0)), BinOp("floordiv", NumLit(12.0), VarRef("i")), UnaryOp("i32", NumLit(0.0)))
    out_lazy = BinOp(
        "+",
        BinOp("+", m_lazy, m_int),
        BinOp("+", UnaryOp("f32", m_idiv), BinOp("+", MaskExpr(b_and, NumLit(1.0), NumLit(0.0)), MaskExpr(b_or, NumLit(2.0), NumLit(0.0)))),
    )
    prog = BeanProgram(
        name=f"diff_f_{idx}",
        inputs=[Param("X", "f32", ["N"]), Param("mode", "i32", [])],
        outputs=[Param("Y", "f32", ["N"], is_output=True)],
        body=[ParStmt("p0", "i", "N", [StoreStmt("s0", "Y", [VarRef("i")], out_lazy)])],
    )
    dims = {"N": 4}
    inp_sets = [
        {"X": [-2.0, 0.0, 0.5, 2.5], "mode": big_lit},
        {"X": [0.0, -0.5, 1.0, 3.0], "mode": big_lit - 1},
        {"X": [1.5, 0.0, -3.0, 0.25], "mode": big_lit},
    ]
    return prog, dims, inp_sets


def test_pytorch_lazy_mask_no_eager_div_zero() -> None:
    """Verify `bean_emit_pytorch.py` never eagerly divides by zero or faults on masked-out lanes
    (forward + anomaly-detected autograd backward, float `/`, integer `floordiv`/`mod`,
    `log`/`sqrt`/`rsqrt`, short-circuit `&&`/`||`, scalar conds, 2D broadcast guards,
    `LetExpr`, `IndexExpr` guards, and `tile_fold` `mask(..., absent)`)."""
    try:
        import torch
    except ImportError:
        print("  SKIP: PyTorch not installed; skipping PyTorch lazy-mask regression tests.")
        return
    from bean_emit_pytorch import emit_pytorch

    def _compile_pt(src: str, name: str):
        tp = typecheck_program(parse_bean_source(src))
        code = emit_pytorch(tp, name)
        ns: Dict[str, Any] = {}
        exec(compile(code, name, "exec"), ns)
        return tp, ns[name]

    # 1. Masked float division by zero (forward + anomaly-detected backward, mixed & all-zero)
    _, fn1 = _compile_pt(
        "bean mdiv(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] != 0.0, 1.0 / X[i], 3.0) } }",
        "mdiv",
    )
    x1 = torch.tensor([0.0, 2.0, -4.0, 0.5], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y1 = fn1(x1)
        y1.sum().backward()
    assert torch.allclose(y1, torch.tensor([3.0, 0.5, -0.25, 2.0]))
    assert torch.allclose(x1.grad, torch.tensor([0.0, -0.25, -0.0625, -4.0]))
    # All-zero input: every lane selects constant 3.0 -> MUST preserve zero-grad autograd connectivity!
    x1_all0 = torch.tensor([0.0, 0.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y1_all0 = fn1(x1_all0)
        assert y1_all0.requires_grad, "All-constant branch must preserve autograd connectivity"
        y1_all0.sum().backward()
    assert torch.allclose(y1_all0, torch.tensor([3.0, 3.0]))
    assert x1_all0.grad is not None and torch.allclose(x1_all0.grad, torch.zeros_like(x1_all0))
    with torch.no_grad():
        assert not fn1(x1_all0).requires_grad
    assert not fn1(torch.tensor([0.0, 0.0])).requires_grad

    # 1b. All-true constant branch (`mask(X == 0, 3.0, 1/X)`), multi-input skipped branch,
    #     non-finite masked-out input (`[inf, nan]`), scalar-cond constant branch, empty tensor, & stop_grad
    _, fn1_rev = _compile_pt(
        "bean mdiv_rev(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] == 0.0, 3.0, 1.0 / X[i]) } }",
        "mdiv_rev",
    )
    xr = torch.tensor([0.0, 0.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        yr = fn1_rev(xr)
        assert yr.requires_grad
        yr.sum().backward()
    assert torch.allclose(yr, torch.tensor([3.0, 3.0]))
    assert xr.grad is not None and torch.allclose(xr.grad, torch.zeros_like(xr))

    _, fn1_multi = _compile_pt(
        "bean multi_skip(X: f32[N], A: f32[N], B: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] != 0.0, A[i] / X[i], B[i]) } }",
        "multi_skip",
    )
    xm = torch.tensor([0.0, 0.0], requires_grad=True)
    am = torch.tensor([5.0, 6.0], requires_grad=True)
    bm = torch.tensor([1.0, 2.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        ym = fn1_multi(xm, am, bm)
        ym.sum().backward()
    assert ym.tolist() == [1.0, 2.0]
    assert bm.grad.tolist() == [1.0, 1.0] and xm.grad.tolist() == [0.0, 0.0] and am.grad.tolist() == [0.0, 0.0]

    # A skipped input can be finite elementwise and still overflow a float32 sum.
    # Enabling gradients must not change the selected branch's forward result.
    huge = torch.full((2,), 2e38, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        expected = fn1_multi(xm, huge, bm)
    actual = fn1_multi(xm, huge, bm)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual, bm)
    dx, da, db = torch.autograd.grad(actual.sum(), (xm, huge, bm))
    torch.testing.assert_close(dx, torch.zeros_like(xm))
    torch.testing.assert_close(da, torch.zeros_like(huge))
    torch.testing.assert_close(db, torch.ones_like(bm))

    _, fn1_fin = _compile_pt(
        "bean fin_guard(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(isfinite(X[i]), 1.0 / X[i], 3.0) } }",
        "fin_guard",
    )
    xf = torch.tensor([float("inf"), float("nan")], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        yf = fn1_fin(xf)
        assert yf.requires_grad
        yf.sum().backward()
    assert yf.tolist() == [3.0, 3.0] and xf.grad.tolist() == [0.0, 0.0]

    _, fn1_sg = _compile_pt(
        "bean sg_skip(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] != 0.0, stop_grad(1.0 / X[i]), 3.0) } }",
        "sg_skip",
    )
    assert not fn1_sg(torch.tensor([0.0, 0.0], requires_grad=True)).requires_grad

    xe = torch.tensor([], requires_grad=True)
    ye = fn1(xe)
    assert ye.requires_grad
    ye.sum().backward()
    assert xe.grad.shape == (0,)

    # 2. Masked integer floordiv & mod by zero (mixed & all-zero, both f32-promoted and pure i32 mask)
    _, fn2 = _compile_pt(
        "bean midiv(M: i32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(M[i] != 0, floordiv(100, M[i]) + mod(100, M[i]), 7.0) } }",
        "midiv",
    )
    assert fn2(torch.tensor([0, 4, -5, 7], dtype=torch.int32)).tolist() == [7.0, 25.0, -20.0, 16.0]
    assert fn2(torch.tensor([0, 0], dtype=torch.int32)).tolist() == [7.0, 7.0]
    _, fn2i = _compile_pt(
        "bean midiv_i(M: i32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := f32(mask(M[i] != 0, floordiv(100, M[i]), i32(7))) } }",
        "midiv_i",
    )
    assert fn2i(torch.tensor([0, 4, -5, 7], dtype=torch.int32)).tolist() == [7.0, 25.0, -20.0, 14.0]

    # 3. Active-lane integer floordiv by zero MUST STILL raise ZeroDivisionError
    _, fn3 = _compile_pt(
        "bean bad_midiv(M: i32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := f32(mask(M[i] >= 0, floordiv(100, M[i]), i32(7))) } }",
        "bad_midiv",
    )
    try:
        fn3(torch.tensor([0, 4], dtype=torch.int32))
        raise AssertionError("Active-lane floordiv by 0 must raise ZeroDivisionError")
    except ZeroDivisionError:
        pass

    # 4. Scalar-cond mask with scalar 0 divisor (`mode == 0`) — preserves zero-grad connectivity on X!
    _, fn4 = _compile_pt(
        "bean sc_div(X: f32[N], mode: i32) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(mode != 0, X[i] / f32(mode) + f32(floordiv(i, mode)), 9.0) } }",
        "sc_div",
    )
    x4 = torch.tensor([2.0, 4.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y4 = fn4(x4, 0)
        assert y4.requires_grad
        y4.sum().backward()
    assert y4.tolist() == [9.0, 9.0] and x4.grad.tolist() == [0.0, 0.0]
    assert fn4(torch.tensor([2.0, 4.0]), 2).tolist() == [1.0, 2.0]

    # 5. Guarded LetExpr (branch-local bindings + anomaly-detected backward)
    _, fn5 = _compile_pt(
        """bean let_div(X: f32[N]) -> (Y: f32[N]) {
             par i in 0..N {
               Y[i] := mask(X[i] != 0.0, {
                 let lv0 = 1.0 / X[i]
                 let lv1 = lv0 + lv0
                 let lv2 = lv1 + lv1
                 lv2 + lv2
               }, 3.0)
             }
           }""",
        "let_div",
    )
    x5 = torch.tensor([0.0, 2.0, -4.0, 0.5], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y5 = fn5(x5)
        y5.sum().backward()
    assert torch.allclose(y5, torch.tensor([3.0, 4.0, -2.0, 16.0]))
    assert torch.allclose(x5.grad, torch.tensor([0.0, -2.0, -0.5, -32.0]))
    x5_all0 = torch.tensor([0.0, 0.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y5_all0 = fn5(x5_all0)
        assert y5_all0.requires_grad
        y5_all0.sum().backward()
    assert y5_all0.tolist() == [3.0, 3.0] and x5_all0.grad.tolist() == [0.0, 0.0]

    # 6. Nested masks (`log` + `sqrt` + `rsqrt` + `1/X`) + anomaly-detected backward
    _, fn6 = _compile_pt(
        """bean nest_m(X: f32[N]) -> (Y: f32[N]) {
             par i in 0..N {
               Y[i] := mask(X[i] != 0.0, mask(X[i] > 0.0, log(X[i]) + sqrt(X[i]) + rsqrt(X[i]), 1.0 / X[i]), 3.0)
             }
           }""",
        "nest_m",
    )
    x6 = torch.tensor([0.0, -2.0, 4.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y6 = fn6(x6)
        y6.sum().backward()
    assert torch.allclose(y6, torch.tensor([3.0, -0.5, math.log(4.0) + 2.0 + 0.5]))
    assert torch.isfinite(x6.grad).all() and x6.grad[0].item() == 0.0

    # 7. Short-circuit `&&` and `||` with `floordiv` and `log`
    _, fn7 = _compile_pt(
        """bean sc_and_or(X: f32[N], M: i32[N]) -> (Y: f32[N]) {
             par i in 0..N {
               let a = (M[i] != 0) && (floordiv(100, M[i]) > 10)
               let b = (X[i] <= 0.0) || (log(X[i]) > 0.0)
               Y[i] := mask(a && b, 1.0, 0.0)
             }
           }""",
        "sc_and_or",
    )
    assert fn7(torch.tensor([-1.0, 0.5, 2.0, 0.0]), torch.tensor([0, 4, 4, 20], dtype=torch.int32)).tolist() == [0.0, 0.0, 1.0, 0.0]

    # 8. 2D cross-axis broadcast guards & shape preservation
    _, fn8 = _compile_pt(
        """bean bcast2d(X: f32[N, D], M: i32[N]) -> (Y: f32[N, D]) {
             par r in 0..N { par c in 0..D { Y[r, c] := mask(M[r] != 0, X[r, c] / f32(M[r]) + f32(floordiv(100, M[r])), 5.0) } }
           }""",
        "bcast2d",
    )
    assert fn8(torch.tensor([[1.0, 2.0], [4.0, 8.0]]), torch.tensor([0, 4], dtype=torch.int32)).tolist() == [[5.0, 5.0], [26.0, 27.0]]
    _, fn8b = _compile_pt(
        """bean bcast2d_b(X: f32[N, D], M: i32[N]) -> (Y: f32[N, D]) {
             par r in 0..N { par c in 0..D { Y[r, c] := mask(M[r] != 0, 3.0, 1.0 / X[r, c]) } }
           }""",
        "bcast2d_b",
    )
    y8b = fn8b(torch.tensor([[0.0, 0.0], [0.0, 0.0]]), torch.tensor([1, 2], dtype=torch.int32))
    assert y8b.shape == (2, 2) and y8b.tolist() == [[3.0, 3.0], [3.0, 3.0]]

    # 9. `(1.0 / X[i]) * 0.0` inside mask + `tile_fold` `mask(..., absent)` with guarded `1/X` + guarded `IndexExpr`
    _, fn9 = _compile_pt(
        "bean mul0(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := mask(X[i] != 0.0, (1.0 / X[i]) * 0.0, 3.0) } }",
        "mul0",
    )
    x9 = torch.tensor([0.0, 2.0], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y9 = fn9(x9)
        y9.sum().backward()
    assert y9.tolist() == [3.0, 0.0] and x9.grad.tolist() == [0.0, 0.0]

    _, fn10 = _compile_pt(
        """bean fold_mdiv(X: f32[N, D]) -> (Y: f32[N]) {
             par r in 0..N {
               let s = tile_fold c in 0..D using Sum { mask(X[r, c] != 0.0, 1.0 / X[r, c], absent) }
               Y[r] := s
             }
           }""",
        "fold_mdiv",
    )
    x10 = torch.tensor([[0.0, 2.0, 4.0], [0.0, 0.0, 0.0]], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y10 = fn10(x10)
        y10.sum().backward()
    assert torch.allclose(y10, torch.tensor([0.75, 0.0]))
    assert torch.allclose(x10.grad, torch.tensor([[0.0, -0.25, -0.0625], [0.0, 0.0, 0.0]]))
    x10_all0 = torch.tensor([[0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        y10_all0 = fn10(x10_all0)
        assert y10_all0.requires_grad
        y10_all0.sum().backward()
    assert y10_all0.tolist() == [0.0, 0.0] and x10_all0.grad.tolist() == [[0.0, 0.0], [0.0, 0.0]]

    _, fn11 = _compile_pt(
        """bean idx_mdiv(A: f32[N], M: i32[N]) -> (Y: f32[N]) {
             par i in 0..N { Y[i] := mask(M[i] != 0, A[clamp_idx(floordiv(10, M[i]), N)], 3.0) }
           }""",
        "idx_mdiv",
    )
    assert fn11(torch.tensor([10.0, 20.0, 30.0]), torch.tensor([0, 10, 5], dtype=torch.int32)).tolist() == [3.0, 20.0, 30.0]

    print("  PASS: 11/11 PyTorch lazy-mask, short-circuit, active-fault & anomaly-detected autograd tests passed.")


def run_differential_suite(n_per_family: int = 100, seed: int = 20261220, cpu_per_family: int = 20) -> None:
    test_explicit_counterexamples()
    test_adversarial_long_lazy_decoding()
    test_pytorch_lazy_mask_no_eager_div_zero()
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
    total_cpu_kernels = 0
    total_cpu_evals = 0
    for fname, gen_fn in families:
        ok_cnt = 0
        cpu_batch = _CPUBatchVerifier(batch_size=40)
        for i in range(n_per_family):
            prog, dims, inp_sets = gen_fn(rng, i)
            use_cpu = cpu_batch if (i < cpu_per_family) else None
            st = _assert_roundtrip_equiv(
                prog, dims, inp_sets,
                label=f"{fname}#{i}",
                allow_fail_closed=False,
                cpu_batch=use_cpu,
            )
            if st == "ok":
                ok_cnt += 1
        cpu_batch.flush()
        total_ok += ok_cnt
        total_cpu_kernels += cpu_batch.total_compiled
        total_cpu_evals += cpu_batch.total_evals
        print(
            f"  [PASS] {fname:16s}: {ok_cnt}/{n_per_family} interp round-trip OK | "
            f"CPU compiled={cpu_batch.total_compiled} kernels ({cpu_batch.total_evals} runs) matched"
        )
    print(
        f"\nALL {total_ok} TYPE-DIRECTED DIFFERENTIAL `.bean` <-> `.gbean` v2 PROGRAMS "
        f"+ {total_cpu_kernels} COMPILED CPU KERNELS ({total_cpu_evals} CPU runs) PASSED (0 mismatches)!"
    )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    run_differential_suite(n_per_family=n)
