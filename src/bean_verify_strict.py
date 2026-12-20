"""
Bean Opt-In Formally Verified Translation Validator (`strict_v1`).

Bridges the untrusted Python compiler (`bean_ast`, `bean_alg_isa`, `bean_lower`,
`bean_emit`) to the machine-checked Lean 4 verification kernel in
`lean/Bean/Verified/`:

  - ML tensor kernels:
      `SrcMLProg` → executable `KProgram` (ZERO self-attesting metadata!)
      → independently scanned emitted CPU / CUDA / ROCm `TargetModule`
      proved via `Bean.Verified.end_to_end_ml_sound`.

  - Algorithmic programs (and compositional `.gbean` genomes):
      optional raw `.gbean` bytes → `SrcAlgProg` → `List VMInstr`
      → 4×`uint32_t` device word stream → executable `KProgram`
      → independently scanned emitted `TargetModule`
      proved via `Bean.Verified.end_to_end_alg_sound`.

Every certificate is checked by the real Lean 4 kernel (`lake env lean`) and
audited via `#print axioms` to guarantee:
  1. ZERO `sorryAx`,
  2. ONLY standard Lean core axioms (`propext`, `Classical.choice`, `Quot.sound`).

Strictly opt-in (`verify_mode="strict_v1"` / `--verify-strict`); default Bean
compilation and evaluation paths remain 100% backwards compatible.
"""

from __future__ import annotations

import math
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import bean_ast as ast
import bean_kir as kir_mod
from bean_alg_isa import (
    CompiledBytecode,
    TensorLayout,
    VMInstr,
    OP_CAST_CONST,
    OP_ENTER_FOR,
    OP_ENTER_IF,
    OP_ELSE,
    OP_END_BLOCK,
    T_INIT_POP,
    T_POP,
    T_FIT,
    T_TRIAL,
    T_BEST_X,
    T_BEST_F,
    T_OUT_X,
    T_OUT_F,
)

STRICT_VERIFIER_VERSION = "strict_v1"
ALLOWED_LEAN_AXIOMS: Set[str] = {"propext", "Classical.choice", "Quot.sound"}
LEAN_DIR = Path(__file__).resolve().parent.parent / "lean"


@dataclass
class StrictVerifyResult:
    ok: bool
    version: str = STRICT_VERIFIER_VERSION
    mode: str = "ml"  # "ml" | "alg" | "alg_bytecode"
    theorem_name: str = ""
    axioms: List[str] = field(default_factory=list)
    fp_contract: str = ""
    hw_contract: str = ""
    error: str = ""
    lean_source: str = ""


# ---------------------------------------------------------------------------
# Lean 4 escaping & literal helpers
# ---------------------------------------------------------------------------

def _lean_str(s: str) -> str:
    esc = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{esc}"'


def _lean_int(n: int) -> str:
    return f"({n} : Int)" if n < 0 else str(n)


def _lean_list(items: Sequence[str]) -> str:
    return "[" + ", ".join(items) + "]"


def _lean_opt(val: Optional[str]) -> str:
    return "none" if val is None else f"(some {val})"


def _float_to_ratlit(v: float, prefer_512: bool = False) -> str:
    """Deterministic float -> Lean `RatLit` (`⟨num, den⟩`)."""
    if prefer_512:
        n512 = round(v * 512.0)
        if abs(v - (n512 / 512.0)) < 1e-12:
            return f"⟨{_lean_int(n512)}, 512⟩"
    # Canonical decimal rational (limit denominator so Lean `decide` stays instant)
    if v == int(v) and abs(v) < 10**9:
        return f"⟨{_lean_int(int(v))}, 1⟩"
    fr = Fraction(str(float(v))).limit_denominator(10**7)
    return f"⟨{_lean_int(fr.numerator)}, {fr.denominator}⟩"


def _float_to_u32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _dtype_to_lean(dt: str) -> str:
    m = {
        "f32": "DType.f32",
        "f16": "DType.f16",
        "bf16": "DType.bf16",
        "i32": "DType.i32",
        "bool": "DType.bool",
    }
    return m.get(dt, "DType.f32")


def _precision_tag_to_lean(tag: str) -> str:
    if not tag or tag == "exact":
        return "PrecisionTag.exact"
    m = {
        "fast_exp": "PrecisionTag.fastExp",
        "fast_rsqrt": "PrecisionTag.fastRsqrt",
        "load_f16": "PrecisionTag.loadF16",
        "load_bf16": "PrecisionTag.loadBF16",
        "store_f16": "PrecisionTag.storeF16",
        "store_bf16": "PrecisionTag.storeBF16",
        "cast_f16": "PrecisionTag.castF16",
        "cast_bf16": "PrecisionTag.castBF16",
        "tc_mma_f16": "PrecisionTag.tcMmaF16",
        "tc_mma_bf16": "PrecisionTag.tcMmaBF16",
        "atomic_f32_add": "PrecisionTag.atomicF32Add",
        "dot_mixed_f16": "PrecisionTag.dotMixedF16",
        "dot_mixed_bf16": "PrecisionTag.dotMixedBF16",
        "fp32_reassoc": "PrecisionTag.fp32Reassoc",
    }
    if tag in m:
        return m[tag]
    if "f16" in tag:
        return "PrecisionTag.castF16"
    if "bf16" in tag:
        return "PrecisionTag.castBF16"
    if "fast" in tag:
        return "PrecisionTag.fastExp"
    return f"(PrecisionTag.custom {_lean_str(tag)})"


def _target_arch_to_lean(target: str) -> str:
    t = target.lower()
    if t == "cpu":
        return "TargetArch.cpu"
    if t == "cuda":
        return "TargetArch.cuda"
    if t in ("rocm", "rocm_cdna", "rocm_rdna", "hip"):
        return "TargetArch.rocm"
    return "TargetArch.cpu"


def _hw_contract_to_lean(hw_contract: str, target: str, warp_size: int = 32) -> Tuple[str, str]:
    hc = (hw_contract or "auto").lower()
    if hc == "auto":
        t = target.lower()
        if t == "cpu":
            return "HWContract.cpuDefault", "HWContract.cpuDefault"
        if t == "cuda":
            return "HWContract.cudaDefault", "HWContract.cudaDefault"
        if t in ("rocm", "hip"):
            if warp_size == 32:
                return "HWContract.rocmRDNA", "HWContract.rocmRDNA"
            return "HWContract.rocmCDNA", "HWContract.rocmCDNA"
    m = {
        "cpu": "HWContract.cpuDefault",
        "cuda": "HWContract.cudaDefault",
        "rocm_cdna": "HWContract.rocmCDNA",
        "rocm": "HWContract.rocmCDNA",
        "rocm_rdna": "HWContract.rocmRDNA",
    }
    val = m.get(hc, "HWContract.cpuDefault")
    return val, val


def _kir_has_atomic_store(stmts: Sequence[kir_mod.KStmt]) -> bool:
    for st in stmts:
        if isinstance(st, kir_mod.KStoreGmem) and st.is_atomic:
            return True
        if isinstance(st, kir_mod.KLoop) and _kir_has_atomic_store(st.body):
            return True
        if isinstance(st, kir_mod.KIf) and (
            _kir_has_atomic_store(st.then_body) or _kir_has_atomic_store(st.else_body)
        ):
            return True
    return False


def _fp_contract_to_lean(fp_contract: str, km: Optional[kir_mod.KernelModule] = None) -> Tuple[str, str]:
    fc = (fp_contract or "auto").lower()
    if fc == "auto" and km is not None:
        # Infer minimal honest contract from declared tensor dtypes / atomics / schedule fast_math
        dtypes = {p.dtype for p in (km.program.inputs + km.program.outputs + km.program.states)}
        has_lowp = bool(dtypes & {"f16", "bf16"})
        has_fast = bool(km.sched_dict.get("fast_math", False))
        has_atomic = bool(km.launch.uses_atomic) or _kir_has_atomic_store(km.body)
        if has_fast:
            return "FPContract.fastMathStandard", "FPContract.fastMathStandard"
        if has_lowp or has_atomic:
            return "FPContract.mixedStandard", "FPContract.mixedStandard"
        return "FPContract.ieeeStandard", "FPContract.ieeeStandard"
    m = {
        "exact": "FPContract.strictExact",
        "strict_exact": "FPContract.strictExact",
        "ieee": "FPContract.ieeeStandard",
        "mixed": "FPContract.mixedStandard",
        "fast": "FPContract.fastMathStandard",
    }
    val = m.get(fc, "FPContract.ieeeStandard")
    return val, val


def _param_to_lean(p: ast.Param) -> str:
    shape_str = _lean_list([_lean_str(str(s)) for s in p.shape])
    return (
        f"{{ name := {_lean_str(p.name)}, dtype := {_dtype_to_lean(p.dtype)}, "
        f"shape := {shape_str}, isOutput := {'true' if p.is_output else 'false'}, "
        f"isState := {'true' if p.is_state else 'false'} }}"
    )


def _monoid_str_to_lean(m: str) -> str:
    ms = m.strip()
    if ms == "Sum":
        return "MonoidKind.sum"
    if ms == "Max":
        return "MonoidKind.max"
    if ms == "Min":
        return "MonoidKind.min"
    if ms == "OnlineLSE":
        return "MonoidKind.onlineLSE"
    if ms.replace(" ", "") == "Product(OnlineLSE,Sum)":
        return "MonoidKind.productLSESum"
    if ms.startswith("OnlineSoftmax"):
        m_dim = re.search(r"\(([^)]+)\)", ms)
        d = m_dim.group(1).strip() if m_dim else "D"
        return f"(MonoidKind.onlineSoftmax {_lean_str(d)})"
    if ms.startswith("SumVec"):
        m_dim = re.search(r"\(([^)]+)\)", ms)
        d = m_dim.group(1).strip() if m_dim else "D"
        return f"(MonoidKind.sumVec {_lean_str(d)})"
    raise ValueError(f"Unsupported MonoidKind in strict_v1 (fail closed): {m!r}")


def _binop_to_lean(op: str) -> str:
    m = {
        "+": "BinOp.add", "-": "BinOp.sub", "*": "BinOp.mul", "/": "BinOp.div",
        "floordiv": "BinOp.floorDiv", "mod": "BinOp.mod",
        "max": "BinOp.max", "min": "BinOp.min", "pow": "BinOp.pow",
        "quant_i8": "BinOp.quantI8", "straight_through": "BinOp.straightThrough",
        "bit_and": "BinOp.bitAnd", "bit_or": "BinOp.bitOr", "bit_xor": "BinOp.bitXor",
        "shl": "BinOp.shl", "shr": "BinOp.shr",
    }
    if op not in m:
        raise ValueError(f"Unsupported BinOp in strict_v1: {op!r}")
    return m[op]


def _unop_to_lean(op: str) -> str:
    m = {
        "-": "UnOp.neg", "neg": "UnOp.neg",
        "exp": "UnOp.exp", "log": "UnOp.log", "log1p": "UnOp.log1p", "expm1": "UnOp.expm1",
        "sqrt": "UnOp.sqrt", "rsqrt": "UnOp.rsqrt", "abs": "UnOp.abs", "tanh": "UnOp.tanh",
        "sigmoid": "UnOp.sigmoid", "softplus": "UnOp.softplus", "logsigmoid": "UnOp.logsigmoid",
        "erf": "UnOp.erf", "sin": "UnOp.sin", "cos": "UnOp.cos",
        "floor": "UnOp.floor", "ceil": "UnOp.ceil", "round": "UnOp.round", "trunc": "UnOp.trunc",
        "stop_grad": "UnOp.stopGrad",
        "f32": "UnOp.toF32", "f16": "UnOp.toF16", "bf16": "UnOp.toBF16", "i32": "UnOp.toI32",
        "!": "UnOp.not", "lift_lse": "UnOp.liftLSE",
    }
    if op not in m:
        raise ValueError(f"Unsupported UnOp in strict_v1: {op!r}")
    return m[op]


def _cmpop_to_lean(op: str) -> str:
    m = {
        "<": "CmpOp.lt", "<=": "CmpOp.le", ">": "CmpOp.gt",
        ">=": "CmpOp.ge", "==": "CmpOp.eq", "!=": "CmpOp.ne",
    }
    if op not in m:
        raise ValueError(f"Unsupported CmpOp in strict_v1: {op!r}")
    return m[op]


# ---------------------------------------------------------------------------
# 1. Serialize Python BeanProgram -> Lean `SrcMLProg`
# ---------------------------------------------------------------------------

def _collect_dim_syms(prog: ast.BeanProgram) -> Set[str]:
    dims: Set[str] = set()
    for p in list(prog.inputs) + list(prog.states) + list(prog.outputs):
        for s in p.shape:
            if isinstance(s, str) and not s.isdigit():
                dims.add(s)
    return dims


def _ml_expr_to_lean(e: ast.Expr, dim_syms: Set[str], tensor_shapes: Dict[str, List[str]]) -> str:
    if isinstance(e, ast.NumLit):
        return f"(SrcMLExpr.lit {_float_to_ratlit(e.value)})"
    if isinstance(e, ast.VarRef):
        if e.name in dim_syms:
            return f"(SrcMLExpr.dimRef {_lean_str(e.name)})"
        return f"(SrcMLExpr.var {_lean_str(e.name)})"
    if isinstance(e, ast.IndexExpr):
        idxs = _lean_list([
            "none" if ix is None else f"(some {_ml_expr_to_lean(ix, dim_syms, tensor_shapes)})"
            for ix in e.indices
        ])
        return f"(SrcMLExpr.load {_lean_str(e.tensor)} {idxs})"
    if isinstance(e, ast.UnaryOp):
        return f"(SrcMLExpr.unop {_unop_to_lean(e.op)} {_ml_expr_to_lean(e.arg, dim_syms, tensor_shapes)})"
    if isinstance(e, ast.ClampExpr):
        lx = _ml_expr_to_lean(e.expr, dim_syms, tensor_shapes)
        llo = _ml_expr_to_lean(e.lo, dim_syms, tensor_shapes)
        lhi = _ml_expr_to_lean(e.hi, dim_syms, tensor_shapes)
        return f"(SrcMLExpr.binop BinOp.min (SrcMLExpr.binop BinOp.max {lx} {llo}) {lhi})"
    if isinstance(e, ast.BinOp):
        l = _ml_expr_to_lean(e.lhs, dim_syms, tensor_shapes)
        r = _ml_expr_to_lean(e.rhs, dim_syms, tensor_shapes)
        if e.op in ("<", "<=", ">", ">=", "==", "!="):
            return f"(SrcMLExpr.cmp {_cmpop_to_lean(e.op)} {l} {r})"
        if e.op == "&&":
            return f"(SrcMLExpr.logic LogicOp.and {l} {r})"
        if e.op == "||":
            return f"(SrcMLExpr.logic LogicOp.or {l} {r})"
        return f"(SrcMLExpr.binop {_binop_to_lean(e.op)} {l} {r})"
    if isinstance(e, ast.MaskExpr):
        return (
            f"(SrcMLExpr.mask {_ml_expr_to_lean(e.cond, dim_syms, tensor_shapes)} "
            f"{_ml_expr_to_lean(e.true_val, dim_syms, tensor_shapes)} {_ml_expr_to_lean(e.false_val, dim_syms, tensor_shapes)})"
        )
    if isinstance(e, ast.LetExpr):
        raise ValueError("Unsupported branch-local LetExpr in strict_v1 ML verification (fail-closed)")
    if isinstance(e, ast.ContractExpr):
        l = e.lhs
        r = e.rhs
        l_idxs = _lean_list([_ml_expr_to_lean(ix, dim_syms, tensor_shapes) for ix in l.indices if ix is not None])
        r_idxs = _lean_list([_ml_expr_to_lean(ix, dim_syms, tensor_shapes) for ix in r.indices if ix is not None])
        # Derive exact contraction dimension symbol from the sliced (`None`) axis of `lhs`!
        l_shape = tensor_shapes.get(l.tensor, [])
        k_dim = ""
        for axis_i, ix in enumerate(l.indices):
            if ix is None and axis_i < len(l_shape):
                k_dim = str(l_shape[axis_i])
                break
        if not k_dim and l_shape:
            k_dim = str(l_shape[-1])
        return (
            f"(SrcMLExpr.contract {_lean_str(l.tensor)} {l_idxs} "
            f"{_lean_str(r.tensor)} {r_idxs} {_lean_str(k_dim)})"
        )
    if isinstance(e, ast.SafeIdxExpr):
        op_lean = "SafeIdxOp.clampIdx" if e.op == "clamp_idx" else "SafeIdxOp.wrapIdx"
        return (
            f"(SrcMLExpr.safeIdx {op_lean} "
            f"{_ml_expr_to_lean(e.expr, dim_syms, tensor_shapes)} {_lean_str(str(e.bound_dim))})"
        )
    if isinstance(e, ast.AbsentExpr):
        return "SrcMLExpr.absent"
    if isinstance(e, ast.TupleExpr):
        return f"(SrcMLExpr.tuple {_lean_list([_ml_expr_to_lean(x, dim_syms, tensor_shapes) for x in e.elems])})"
    if isinstance(e, ast.GatherExpr):
        idxs = _lean_list([_ml_expr_to_lean(ix, dim_syms, tensor_shapes) for ix in e.indices])
        return f"(SrcMLExpr.load {_lean_str(e.tensor)} {idxs})"
    raise ValueError(f"Unsupported ML expr in strict_v1: {type(e).__name__}")


def _ml_stmt_to_lean(st: ast.Stmt, dim_syms: Set[str], tensor_shapes: Dict[str, List[str]]) -> str:
    if isinstance(st, ast.LetStmt):
        if isinstance(st.rhs, ast.TileFoldExpr):
            tf = st.rhs
            tgts = _lean_list([_lean_str(t) for t in st.targets])
            b_stmts = _lean_list([_ml_stmt_to_lean(s, dim_syms, tensor_shapes) for s in tf.body_stmts])
            return (
                f"(SrcMLStmt.tileFold {tgts} {_lean_str(tf.var)} {_lean_str(str(tf.bound))} "
                f"{_monoid_str_to_lean(tf.monoid)} {b_stmts} {_ml_expr_to_lean(tf.result, dim_syms, tensor_shapes)})"
            )
        return f"(SrcMLStmt.letVal {_lean_str(st.targets[0])} {_ml_expr_to_lean(st.rhs, dim_syms, tensor_shapes)})"
    if isinstance(st, ast.ParStmt):
        body = _lean_list([_ml_stmt_to_lean(s, dim_syms, tensor_shapes) for s in st.body])
        return f"(SrcMLStmt.parLoop {_lean_str(st.var)} {_lean_str(str(st.bound))} {body})"
    if isinstance(st, ast.StoreStmt):
        idxs = _lean_list([_ml_expr_to_lean(ix, dim_syms, tensor_shapes) for ix in st.indices])
        return (
            f"(SrcMLStmt.store {_lean_str(st.target)} {'true' if st.is_atomic else 'false'} "
            f"{idxs} {_ml_expr_to_lean(st.rhs, dim_syms, tensor_shapes)})"
        )
    raise ValueError(f"Unsupported ML stmt in strict_v1: {type(st).__name__}")


def serialize_src_ml_prog(prog: ast.BeanProgram) -> str:
    dim_syms = _collect_dim_syms(prog)
    tensor_shapes = {
        p.name: [str(s) for s in p.shape]
        for p in list(prog.inputs) + list(prog.states) + list(prog.outputs)
    }
    ins = _lean_list([_param_to_lean(p) for p in prog.inputs])
    outs = _lean_list([_param_to_lean(p) for p in prog.outputs])
    body = _lean_list([_ml_stmt_to_lean(s, dim_syms, tensor_shapes) for s in prog.body])
    return f"{{ name := {_lean_str(prog.name)}, inputs := {ins}, outputs := {outs}, body := {body} }}"


# ---------------------------------------------------------------------------
# 2. Serialize Python BeanProgram -> Lean `SrcAlgProg`
# ---------------------------------------------------------------------------

def _alg_infer_expr_kind(
    e: ast.Expr,
    int_vars: Set[str],
    bool_vars: Set[str],
    idx_vars: Dict[str, str],
    dim_syms: Set[str],
) -> str:
    if isinstance(e, ast.NumLit):
        return "int" if isinstance(e.value, int) and not isinstance(e.value, bool) else "float"
    if isinstance(e, ast.VarRef):
        if e.name in idx_vars:
            return "idx"
        if e.name in bool_vars:
            return "bool"
        if e.name in int_vars or e.name in dim_syms:
            return "int"
        return "float"
    if isinstance(e, ast.UnaryOp):
        if e.op == "!":
            return "bool"
        if e.op == "i32":
            return "int"
        return "float"
    if isinstance(e, ast.BinOp):
        if e.op in ("<", "<=", ">", ">=", "==", "!=", "&&", "||"):
            return "bool"
        lk = _alg_infer_expr_kind(e.lhs, int_vars, bool_vars, idx_vars, dim_syms)
        rk = _alg_infer_expr_kind(e.rhs, int_vars, bool_vars, idx_vars, dim_syms)
        if lk in ("int", "idx") and rk in ("int", "idx") and e.op in ("+", "-", "*"):
            return "int"
        return "float"
    if isinstance(e, ast.SafeIdxExpr):
        return "idx"
    if isinstance(e, ast.RandExpr):
        return "idx" if e.op == "rand_idx" else "float"
    if isinstance(e, ast.PopOpExpr):
        if e.op in ("argmin", "argmax"):
            return "idx"
        if e.op == "rank_of":
            return "int"
        return "float"
    return "float"


def _alg_expr_to_lean(
    e: ast.Expr,
    int_vars: Set[str],
    bool_vars: Set[str],
    idx_vars: Dict[str, str],
    dim_syms: Set[str],
    tensor_shapes: Dict[str, List[str]],
    prefer_512: bool = False,
    expect_int: bool = False,
    expect_idx: bool = False,
) -> str:
    if isinstance(e, ast.NumLit):
        if expect_int or expect_idx or (isinstance(e.value, int) and not isinstance(e.value, bool)):
            return f"(AlgExpr.litI {_lean_int(int(round(e.value)))})"
        return f"(AlgExpr.litF {_float_to_ratlit(e.value, prefer_512=prefer_512)})"
    if isinstance(e, ast.VarRef):
        if e.name in dim_syms:
            return f"(AlgExpr.dimRef {_lean_str(e.name)})"
        if expect_idx and e.name in idx_vars:
            return f"(AlgExpr.varIdx {_lean_str(e.name)})"
        if not expect_int and e.name in idx_vars and e.name not in int_vars:
            return f"(AlgExpr.varIdx {_lean_str(e.name)})"
        if e.name in bool_vars:
            return f"(AlgExpr.varB {_lean_str(e.name)})"
        if e.name in int_vars:
            return f"(AlgExpr.varI {_lean_str(e.name)})"
        if e.name in idx_vars:
            return f"(AlgExpr.varIdx {_lean_str(e.name)})"
        return f"(AlgExpr.varF {_lean_str(e.name)})"
    if isinstance(e, ast.UnaryOp):
        if e.op == "!":
            return f"(AlgExpr.logicNot {_alg_expr_to_lean(e.arg, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)})"
        if e.op == "f32":
            return f"(AlgExpr.castItoF {_alg_expr_to_lean(e.arg, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)})"
        if e.op == "i32":
            if (
                isinstance(e.arg, ast.NumLit)
                and math.isfinite(e.arg.value)
                and e.arg.value == int(e.arg.value)
                and -2147483648 <= int(e.arg.value) <= 2147483647
                and (
                    (isinstance(e.arg.value, int) and not isinstance(e.arg.value, bool))
                    or abs(int(e.arg.value)) > 16777216
                )
            ):
                return f"(AlgExpr.litI {_lean_int(int(e.arg.value))})"
            if (
                isinstance(e.arg, ast.UnaryOp)
                and e.arg.op == "-"
                and isinstance(e.arg.arg, ast.NumLit)
                and math.isfinite(e.arg.arg.value)
                and e.arg.arg.value == int(e.arg.arg.value)
                and -2147483648 <= -int(e.arg.arg.value) <= 2147483647
            ):
                return f"(AlgExpr.litI {_lean_int(-int(e.arg.arg.value))})"
            if _alg_infer_expr_kind(e.arg, int_vars, bool_vars, idx_vars, dim_syms) in ("int", "idx"):
                return _alg_expr_to_lean(e.arg, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)
            return f"(AlgExpr.castFtoI {_alg_expr_to_lean(e.arg, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)})"
        return f"(AlgExpr.unopF {_unop_to_lean(e.op)} {_alg_expr_to_lean(e.arg, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)})"
    if isinstance(e, ast.BinOp):
        # Canonical boolean literals emitted by `bean_alg_isa.py` (`0.0 < 1.0` -> true, `1.0 < 0.0` -> false)
        if e.op == "<" and isinstance(e.lhs, ast.NumLit) and isinstance(e.rhs, ast.NumLit):
            if e.lhs.value == 0.0 and e.rhs.value == 1.0:
                return "(AlgExpr.litB true)"
            if e.lhs.value == 1.0 and e.rhs.value == 0.0:
                return "(AlgExpr.litB false)"
        if e.op in ("<", "<=", ">", ">=", "==", "!="):
            l = _alg_expr_to_lean(e.lhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
            r = _alg_expr_to_lean(e.rhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
            return f"(AlgExpr.cmpB {_cmpop_to_lean(e.op)} {l} {r})"
        if e.op == "&&":
            l = _alg_expr_to_lean(e.lhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
            r = _alg_expr_to_lean(e.rhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
            return f"(AlgExpr.logicAnd {l} {r})"
        if e.op == "||":
            l = _alg_expr_to_lean(e.lhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
            r = _alg_expr_to_lean(e.rhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
            return f"(AlgExpr.logicOr {l} {r})"
        lk = _alg_infer_expr_kind(e.lhs, int_vars, bool_vars, idx_vars, dim_syms)
        rk = _alg_infer_expr_kind(e.rhs, int_vars, bool_vars, idx_vars, dim_syms)
        if (expect_int or (lk in ("int", "idx") and (rk in ("int", "idx") or isinstance(e.rhs, ast.NumLit)))) and e.op == "+":
            l = _alg_expr_to_lean(e.lhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)
            r = _alg_expr_to_lean(e.rhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)
            return f"(AlgExpr.addI {l} {r})"
        l = _alg_expr_to_lean(e.lhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
        r = _alg_expr_to_lean(e.rhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
        return f"(AlgExpr.binopF {_binop_to_lean(e.op)} {l} {r})"
    if isinstance(e, ast.MaskExpr):
        c = _alg_expr_to_lean(e.cond, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
        t = _alg_expr_to_lean(e.true_val, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
        f = _alg_expr_to_lean(e.false_val, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
        return f"(AlgExpr.maskF {c} {t} {f})"
    if isinstance(e, ast.LetExpr):
        raise ValueError("Unsupported branch-local LetExpr in strict_v1 algorithmic verification (fail-closed)")
    if isinstance(e, ast.SafeIdxExpr):
        sm = "SafeIdxOp.clampIdx" if e.op == "clamp_idx" else "SafeIdxOp.wrapIdx"
        arg = _alg_expr_to_lean(e.expr, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)
        return f"(AlgExpr.safeIdx {sm} {arg} {_lean_str(e.bound_dim)})"
    if isinstance(e, ast.RandExpr):
        sd = _alg_expr_to_lean(e.seed, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)
        sm = _alg_expr_to_lean(e.stream, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)
        sp = _alg_expr_to_lean(e.step, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_int=True)
        if e.op == "rand_u01":
            return f"(AlgExpr.randF false {sd} {sm} {sp})"
        if e.op == "rand_norm":
            return f"(AlgExpr.randF true {sd} {sm} {sp})"
        return f"(AlgExpr.randIdx {sd} {sm} {sp} {_lean_str(e.bound_dim or 'P')})"
    if isinstance(e, ast.PopOpExpr):
        pm = {
            "argmin": "PopOp.argmin", "argmax": "PopOp.argmax",
            "rank_of": "PopOp.rankOf", "mean": "PopOp.reduceMean",
            "reduce_mean": "PopOp.reduceMean", "reduce_sum": "PopOp.reduceSum",
            "min": "PopOp.reduceMin", "reduce_min": "PopOp.reduceMin",
            "max": "PopOp.reduceMax", "reduce_max": "PopOp.reduceMax",
        }[e.op]
        arg = _lean_opt(
            None if e.arg is None else _alg_expr_to_lean(e.arg, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_idx=True)
        )
        return f"(AlgExpr.popOp {pm} {_lean_str(e.tensor)} {arg})"
    if isinstance(e, (ast.GatherExpr, ast.IndexExpr)):
        idxs = _lean_list([
            _alg_expr_to_lean(ix, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_idx=True)
            for ix in e.indices if ix is not None
        ])
        return f"(AlgExpr.gather {_lean_str(e.tensor)} {idxs})"
    if isinstance(e, ast.OracleCallExpr):
        # e.arg is IndexExpr(tensor, [row]) or VarRef(tensor)
        if isinstance(e.arg, ast.IndexExpr):
            tn = e.arg.tensor
            row_e = e.arg.indices[0] if e.arg.indices and e.arg.indices[0] is not None else None
            row_opt = _lean_opt(
                None if row_e is None else _alg_expr_to_lean(row_e, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512, expect_idx=True)
            )
            return f"(AlgExpr.oracle {_lean_str(e.oracle)} {_lean_str(tn)} {row_opt})"
        if isinstance(e.arg, ast.VarRef):
            return f"(AlgExpr.oracle {_lean_str(e.oracle)} {_lean_str(e.arg.name)} none)"
        raise ValueError(f"Unsupported oracle arg: {e.arg!r}")
    raise ValueError(f"Unsupported Alg expr in strict_v1: {type(e).__name__}")


def _alg_stmt_to_lean(
    st: ast.Stmt,
    int_vars: Set[str],
    bool_vars: Set[str],
    idx_vars: Dict[str, str],
    dim_syms: Set[str],
    tensor_shapes: Dict[str, List[str]],
    output_names: Set[str],
    prefer_512: bool = False,
    idx_bound_dims: Set[str] = frozenset({"P", "D"}),
) -> str:
    if isinstance(st, ast.LetStmt):
        nm = st.targets[0]
        if isinstance(st.rhs, ast.IndexExpr) and st.rhs.indices and st.rhs.indices[-1] is None:
            if len(st.rhs.indices) == 1:
                return f"(AlgStmt.letSlice {_lean_str(nm)} {_lean_str(st.rhs.tensor)} none)"
            if len(st.rhs.indices) == 2 and st.rhs.indices[0] is not None:
                row_s = _alg_expr_to_lean(
                    st.rhs.indices[0], int_vars, bool_vars, idx_vars, dim_syms,
                    tensor_shapes, False, expect_idx=True,
                )
                return f"(AlgStmt.letSlice {_lean_str(nm)} {_lean_str(st.rhs.tensor)} (some {row_s}))"
            raise ValueError(f"Unsupported higher-rank slice binding in strict_v1: {st.rhs!r}")
        kind = _alg_infer_expr_kind(st.rhs, int_vars, bool_vars, idx_vars, dim_syms)
        # Only bare float constant declarations (`OP_CAST_CONST` subop=2) use `/512` dyadic rationals;
        # inline literals inside expressions come from `rf[0..7]` reduced rationals (`⟨-1, 2⟩`, etc.)!
        rhs_prefer_512 = prefer_512 and isinstance(st.rhs, ast.NumLit) and kind == "float"
        rhs_s = _alg_expr_to_lean(
            st.rhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, rhs_prefer_512,
            expect_int=(kind == "int"), expect_idx=(kind == "idx"),
        )
        if kind == "idx":
            if isinstance(st.rhs, ast.SafeIdxExpr):
                bdim = st.rhs.bound_dim
            elif isinstance(st.rhs, ast.RandExpr):
                bdim = st.rhs.bound_dim or "P"
            elif isinstance(st.rhs, ast.PopOpExpr):
                sh = tensor_shapes.get(st.rhs.tensor, ["P"])
                bdim = sh[0] if sh else "P"
            elif isinstance(st.rhs, ast.VarRef):
                bdim = idx_vars.get(st.rhs.name, "P")
            else:
                bdim = "P"
            idx_vars[nm] = bdim
            return f"(AlgStmt.letIdx {_lean_str(nm)} {_lean_str(bdim)} {rhs_s})"
        if kind == "bool":
            bool_vars.add(nm)
            return f"(AlgStmt.letBool {_lean_str(nm)} {rhs_s})"
        if kind == "int":
            int_vars.add(nm)
            return f"(AlgStmt.letInt {_lean_str(nm)} {rhs_s})"
        return f"(AlgStmt.letFloat {_lean_str(nm)} {rhs_s})"
    if isinstance(st, ast.StoreStmt):
        idxs = _lean_list([
            _alg_expr_to_lean(ix, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, False, expect_idx=True)
            for ix in st.indices
        ])
        rhs_s = _alg_expr_to_lean(st.rhs, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, False)
        is_out = st.target in output_names
        return (
            f"(AlgStmt.store {_lean_str(st.target)} {'true' if is_out else 'false'} "
            f"{'true' if st.is_atomic else 'false'} {idxs} {rhs_s})"
        )
    if isinstance(st, ast.IfStmt):
        c_s = _alg_expr_to_lean(st.cond, int_vars, bool_vars, idx_vars, dim_syms, tensor_shapes, prefer_512)
        iv_t, bv_t, ixv_t = set(int_vars), set(bool_vars), dict(idx_vars)
        tb = _lean_list([
            _alg_stmt_to_lean(s, iv_t, bv_t, ixv_t, dim_syms, tensor_shapes, output_names, prefer_512, idx_bound_dims)
            for s in st.then_body
        ])
        iv_e, bv_e, ixv_e = set(int_vars), set(bool_vars), dict(idx_vars)
        eb = _lean_list([
            _alg_stmt_to_lean(s, iv_e, bv_e, ixv_e, dim_syms, tensor_shapes, output_names, prefer_512, idx_bound_dims)
            for s in st.else_body
        ])
        return f"(AlgStmt.ifStmt {c_s} {tb} {eb})"
    if isinstance(st, ast.ForStmt):
        iv = set(int_vars)
        iv.add(st.var)
        bv = set(bool_vars)
        ixv = dict(idx_vars)
        bsym = str(st.bound)
        has_idx = bsym in idx_bound_dims
        if has_idx:
            ixv[st.var] = bsym
        body = _lean_list([
            _alg_stmt_to_lean(s, iv, bv, ixv, dim_syms, tensor_shapes, output_names, prefer_512, idx_bound_dims)
            for s in st.body
        ])
        idx_opt = f"(some {_lean_str(st.var)})" if has_idx else "none"
        return f"(AlgStmt.forLoop {_lean_str(st.var)} {idx_opt} {_lean_str(bsym)} {body})"
    raise ValueError(f"Unsupported Alg stmt in strict_v1: {type(st).__name__}")


def serialize_src_alg_prog(prog: ast.BeanProgram, prefer_512: bool = False, layout: Optional[TensorLayout] = None) -> str:
    dim_syms = _collect_dim_syms(prog)
    if layout is not None and layout.step_bound:
        dim_syms.add(layout.step_bound)
    int_vars = {p.name for p in prog.inputs if not p.shape and p.dtype == "i32" and p.name not in dim_syms}
    bool_vars = {p.name for p in prog.inputs if not p.shape and p.dtype == "bool"}
    idx_vars: Dict[str, str] = {}
    tensor_shapes = {p.name: [str(s) for s in p.shape] for p in list(prog.inputs) + list(prog.states) + list(prog.outputs)}
    output_names = {p.name for p in prog.outputs}
    idx_bound_dims = {layout.pop_dim, layout.vec_dim} if layout is not None else dim_syms
    iv, bv, ixv = set(int_vars), set(bool_vars), dict(idx_vars)
    body = _lean_list([
        _alg_stmt_to_lean(s, iv, bv, ixv, dim_syms, tensor_shapes, output_names, prefer_512, idx_bound_dims)
        for s in prog.body
    ])
    ins = _lean_list([_param_to_lean(p) for p in prog.inputs])
    sts = _lean_list([_param_to_lean(p) for p in prog.states])
    outs = _lean_list([_param_to_lean(p) for p in prog.outputs])
    orcs = _lean_list([f"({_lean_str(o.name)}, {_lean_str(str(o.arg_dim))})" for o in prog.oracles])
    return (
        f"{{ name := {_lean_str(prog.name)}, inputs := {ins}, states := {sts}, "
        f"outputs := {outs}, oracles := {orcs}, body := {body} }}"
    )


# ---------------------------------------------------------------------------
# 3. Serialize `TensorLayout` & `CompiledBytecode` -> Lean `VMLayout` & `List VMInstr`
# ---------------------------------------------------------------------------

def serialize_vm_layout(layout: TensorLayout) -> str:
    slots = _lean_list([
        f"({k}, {_lean_str(v.name if hasattr(v, 'name') else str(v))})"
        for k, v in sorted(layout.slot_param.items())
    ])
    r_slots = _lean_list([str(x) for x in layout.readable_slots])
    s_slots = _lean_list([str(x) for x in layout.state_slots])
    p_slots = _lean_list([str(x) for x in layout.pop1d_slots])
    o_slots = _lean_list([str(x) for x in layout.oracle_vec_slots])
    out_slots = _lean_list([str(x) for x in layout.output_slots])
    return (
        f"{{ popDim := {_lean_str(layout.pop_dim)}, vecDim := {_lean_str(layout.vec_dim)}, "
        f"stepBound := {_lean_str(layout.step_bound)}, seedVar := {_lean_opt(_lean_str(layout.seed_var) if layout.seed_var else None)}, "
        f"slotNames := {slots}, readableSlots := {r_slots}, stateSlots := {s_slots}, "
        f"pop1dSlots := {p_slots}, oracleVecSlots := {o_slots}, outputSlots := {out_slots}, "
        f"oracleName := {_lean_opt(_lean_str(layout.oracle_name) if layout.oracle_name else None)} }}"
    )


def pack_vm_words_u32(instrs: Sequence[VMInstr]) -> List[int]:
    """Exact 4×`uint32_t` device packing matching `bean_cuda_vm.py` & `Bytecode.lean`."""
    words: List[int] = []
    for ins in instrs:
        w0 = (
            (ins.op & 0xFF)
            | ((ins.subop & 0xFF) << 8)
            | ((ins.dst & 0xFF) << 16)
            | ((ins.a & 0xFF) << 24)
        )
        c_u8 = ins.c & 0xFF
        w1 = (ins.b & 0xFF) | (c_u8 << 8)
        w2 = _float_to_u32_bits(ins.imm_f)
        w3 = ins.jump_pc & 0xFFFFFFFF
        words.extend([w0, w1, w2, w3])
    return words


def serialize_vm_instrs(instrs: Sequence[VMInstr], prefer_512: bool = False) -> str:
    items = []
    for ins in instrs:
        bits = _float_to_u32_bits(ins.imm_f)
        rat = _float_to_ratlit(ins.imm_f, prefer_512=prefer_512)
        items.append(
            f"{{ op := {ins.op}, subop := {ins.subop}, dst := {ins.dst}, "
            f"a := {ins.a}, b := {ins.b}, c := {_lean_int(ins.c)}, "
            f"immF := {rat}, immBits := ({bits} : UInt32), jumpPC := {ins.jump_pc} }}"
        )
    return _lean_list(items)


# ---------------------------------------------------------------------------
# 4. Serialize Verbatim Executable `KernelModule` -> Lean `KProgram`
#    (NEVER reads `km.output_ast_exprs` or `bean_analyze.py`!)
# ---------------------------------------------------------------------------

def _kmonoid_to_lean(mi: kir_mod.MonoidInfo) -> str:
    comps = _lean_list([_monoid_str_to_lean(c) for c in mi.components])
    vd = _lean_opt(_lean_str(mi.vec_dim) if mi.vec_dim else None)
    return (
        f"{{ name := {_lean_str(mi.name)}, components := {comps}, "
        f"vecDim := {vd}, inputArity := {mi.input_arity} }}"
    )


def _kswizzle_to_lean(sw: Optional[kir_mod.SwizzleSpec]) -> str:
    if sw is None:
        return "none"
    return (
        f"(some {{ B := {sw.B}, M := {sw.M}, S := {sw.S}, slabElems := {sw.slab_elems}, "
        f"widthBytes := {sw.width_bytes}, activeLanes := {sw.active_lanes}, rowStride := {sw.row_stride} }})"
    )


def _kownership_to_lean(own: Optional[kir_mod.OutputOwnership]) -> str:
    if own is None:
        return "none"
    return (
        f"(some {{ kind := {_lean_str(own.kind)}, lanes := {own.lanes}, "
        f"elemsPerLane := {own.elems_per_lane}, tileM := {own.tile_m}, "
        f"tileN := {own.tile_n}, isAtomic := {'true' if own.is_atomic else 'false'} }})"
    )


def _kexpr_to_lean(e: kir_mod.KExpr, prefer_512: bool = False) -> str:
    if isinstance(e, kir_mod.KLit):
        if e.dtype == "bool":
            return f"(KExpr.litB {'true' if e.value else 'false'})"
        if e.dtype in ("i32", "u64", "int") or (isinstance(e.value, int) and not isinstance(e.value, bool)):
            return f"(KExpr.litI {_lean_int(int(e.value))})"
        return f"(KExpr.litF {_float_to_ratlit(float(e.value), prefer_512=prefer_512)})"
    if isinstance(e, kir_mod.KVar):
        return f"(KExpr.var {_lean_str(e.name)})"
    if isinstance(e, kir_mod.KArrayRef):
        idxs = _lean_list([_kexpr_to_lean(ix, prefer_512) for ix in e.indices])
        return f"(KExpr.arrayRef {_lean_str(e.name)} {idxs})"
    if isinstance(e, kir_mod.KUnOp):
        return (
            f"(KExpr.unop {_lean_str(e.op)} {_kexpr_to_lean(e.arg, prefer_512)} "
            f"{_precision_tag_to_lean(e.precision_tag)})"
        )
    if isinstance(e, kir_mod.KBinOp):
        return (
            f"(KExpr.binop {_lean_str(e.op)} {_kexpr_to_lean(e.lhs, prefer_512)} "
            f"{_kexpr_to_lean(e.rhs, prefer_512)} {_precision_tag_to_lean(e.precision_tag)})"
        )
    if isinstance(e, kir_mod.KFma):
        return (
            f"(KExpr.fma {_kexpr_to_lean(e.a, prefer_512)} {_kexpr_to_lean(e.b, prefer_512)} "
            f"{_kexpr_to_lean(e.c, prefer_512)} {_precision_tag_to_lean(e.precision_tag)})"
        )
    if isinstance(e, kir_mod.KSelect):
        return (
            f"(KExpr.select {_kexpr_to_lean(e.cond, prefer_512)} "
            f"{_kexpr_to_lean(e.true_val, prefer_512)} {_kexpr_to_lean(e.false_val, prefer_512)})"
        )
    if isinstance(e, kir_mod.KLetExpr):
        raise ValueError("Unsupported branch-local KLetExpr in strict_v1 KIR verification (fail-closed)")
    if isinstance(e, kir_mod.KLoadGmem):
        return (
            f"(KExpr.loadGmem {_lean_str(e.tensor)} {_kexpr_to_lean(e.offset_u64, prefer_512)} "
            f"{_dtype_to_lean(e.dtype)} {e.vec_width} {e.lane_idx})"
        )
    if isinstance(e, kir_mod.KLoadSmem):
        slot = _lean_opt(None if e.slot_expr is None else _kexpr_to_lean(e.slot_expr, prefer_512))
        return (
            f"(KExpr.loadSmem {_lean_str(e.buf_name)} {slot} "
            f"{_kexpr_to_lean(e.idx_expr, prefer_512)} {_kswizzle_to_lean(e.swizzle)} {e.width_bytes})"
        )
    if isinstance(e, kir_mod.KSafeIdx):
        sm = "SafeIdxOp.clampIdx" if e.op == "clamp_idx" else "SafeIdxOp.wrapIdx"
        return (
            f"(KExpr.safeIdx {sm} {_kexpr_to_lean(e.expr, prefer_512)} "
            f"{_kexpr_to_lean(e.bound_expr, prefer_512)})"
        )
    if isinstance(e, kir_mod.KRand):
        rm = {"rand_u01": "RandOp.randU01", "rand_norm": "RandOp.randNorm", "rand_idx": "RandOp.randIdx"}[e.op]
        be = _lean_opt(None if e.bound_expr is None else _kexpr_to_lean(e.bound_expr, prefer_512))
        return (
            f"(KExpr.rand {rm} {_kexpr_to_lean(e.seed, prefer_512)} "
            f"{_kexpr_to_lean(e.stream, prefer_512)} {_kexpr_to_lean(e.step, prefer_512)} {be})"
        )
    if isinstance(e, kir_mod.KPopOp):
        pm = {
            "argmin": "PopOp.argmin", "argmax": "PopOp.argmax",
            "rank_of": "PopOp.rankOf", "mean": "PopOp.reduceMean",
            "reduce_mean": "PopOp.reduceMean", "reduce_sum": "PopOp.reduceSum",
            "min": "PopOp.reduceMin", "reduce_min": "PopOp.reduceMin",
            "max": "PopOp.reduceMax", "reduce_max": "PopOp.reduceMax",
        }[e.op]
        ae = _lean_opt(None if e.arg_expr is None else _kexpr_to_lean(e.arg_expr, prefer_512))
        return (
            f"(KExpr.popOp {pm} {_lean_str(e.tensor)} "
            f"{_kexpr_to_lean(e.length_expr, prefer_512)} {ae})"
        )
    if isinstance(e, kir_mod.KOracleCall):
        return (
            f"(KExpr.oracleCall {_lean_str(e.oracle)} {_lean_str(e.tensor)} "
            f"{_kexpr_to_lean(e.base_offset_u64, prefer_512)} {_kexpr_to_lean(e.vec_len_expr, prefer_512)} "
            f"{_dtype_to_lean(e.dtype)})"
        )
    raise ValueError(f"Unsupported KExpr in strict_v1: {type(e).__name__}")


def _uniformity_to_lean(u: str) -> str:
    return "Bean.Uniformity.ctaUniform" if u == "ctaUniform" else "Bean.Uniformity.laneVarying"


def _kstmt_to_lean(st: kir_mod.KStmt, prefer_512: bool = False) -> str:
    if isinstance(st, kir_mod.KDeclScalar):
        p512 = prefer_512 and isinstance(st.init, kir_mod.KLit) and st.dtype == "f32"
        init_s = _lean_opt(None if st.init is None else _kexpr_to_lean(st.init, p512))
        return f"(KStmt.declScalar {_lean_str(st.name)} {_dtype_to_lean(st.dtype)} {init_s})"
    if isinstance(st, kir_mod.KDeclArray):
        dims = _lean_list([str(int(d)) for d in st.dims])
        init_s = _lean_opt(None if st.init_val is None else _kexpr_to_lean(st.init_val, prefer_512))
        return f"(KStmt.declArray {_lean_str(st.name)} {_dtype_to_lean(st.dtype)} {dims} {init_s})"
    if isinstance(st, kir_mod.KDeclSmem):
        return (
            f"(KStmt.declSmem {_lean_str(st.name)} {_dtype_to_lean(st.dtype)} "
            f"{st.elems_per_stage} {st.stages} {_kswizzle_to_lean(st.swizzle)} {'true' if st.dynamic else 'false'})"
        )
    if isinstance(st, kir_mod.KAssign):
        return f"(KStmt.assign {_kexpr_to_lean(st.lhs, prefer_512)} {_kexpr_to_lean(st.rhs, prefer_512)})"
    if isinstance(st, kir_mod.KStoreGmem):
        ag = _lean_opt(_lean_str(st.aligned_guard) if st.aligned_guard else None)
        return (
            f"(KStmt.storeGmem {_lean_str(st.tensor)} {_kexpr_to_lean(st.offset_u64, False)} "
            f"{_kexpr_to_lean(st.val, False)} {_dtype_to_lean(st.dtype)} "
            f"{'true' if st.is_atomic else 'false'} {st.vec_width} {_kownership_to_lean(st.ownership)})"
        )
    if isinstance(st, kir_mod.KVecLoadPack):
        dsts = _lean_list([_lean_str(d) for d in st.dst_vars])
        return (
            f"(KStmt.vecLoadPack {_lean_str(st.tensor)} {_kexpr_to_lean(st.base_offset_u64, prefer_512)} "
            f"{_kexpr_to_lean(st.vec_idx, prefer_512)} {st.vec_width} {dsts})"
        )
    if isinstance(st, kir_mod.KVecStorePack):
        vals = _lean_list([_kexpr_to_lean(v, prefer_512) for v in st.vals])
        return (
            f"(KStmt.vecStorePack {_lean_str(st.tensor)} {_kexpr_to_lean(st.base_offset_u64, prefer_512)} "
            f"{_kexpr_to_lean(st.vec_idx, prefer_512)} {st.vec_width} {vals} {_kownership_to_lean(st.ownership)})"
        )
    if isinstance(st, kir_mod.KStoreSmem):
        slot = _lean_opt(None if st.slot_expr is None else _kexpr_to_lean(st.slot_expr, prefer_512))
        return (
            f"(KStmt.storeSmem {_lean_str(st.buf_name)} {slot} "
            f"{_kexpr_to_lean(st.idx_expr, prefer_512)} {_kexpr_to_lean(st.val, prefer_512)} "
            f"{_kswizzle_to_lean(st.swizzle)} {st.coop_threads} {st.coop_elems})"
        )
    if isinstance(st, kir_mod.KLoop):
        body = _lean_list([_kstmt_to_lean(s, prefer_512) for s in st.body])
        fm = _lean_opt(None if st.fold_monoid is None else _monoid_str_to_lean(st.fold_monoid))
        fc = _lean_opt(None if st.fold_chunk_size is None else str(int(st.fold_chunk_size)))
        dk = _lean_opt(None if st.dot_k_chunk is None else str(int(st.dot_k_chunk)))
        return (
            f"(KStmt.loop {_lean_str(st.var)} {_kexpr_to_lean(st.start, prefer_512)} "
            f"{_kexpr_to_lean(st.end, prefer_512)} {_kexpr_to_lean(st.step, prefer_512)} "
            f"{body} {st.unroll} {'true' if st.is_omp else 'false'} {fm} {fc} {dk})"
        )
    if isinstance(st, kir_mod.KIf):
        tb = _lean_list([_kstmt_to_lean(s, prefer_512) for s in st.then_body])
        eb = _lean_list([_kstmt_to_lean(s, prefer_512) for s in st.else_body])
        return (
            f"(KStmt.ifStmt {_kexpr_to_lean(st.cond, False)} "
            f"{_uniformity_to_lean(st.uniformity)} {tb} {eb})"
        )
    if isinstance(st, kir_mod.KEarlyReturn):
        return (
            f"(KStmt.earlyReturn {_kexpr_to_lean(st.cond, prefer_512)} "
            f"{_uniformity_to_lean(st.uniformity)})"
        )
    if isinstance(st, kir_mod.KCtaBarrier):
        return "KStmt.ctaBarrier"
    if isinstance(st, kir_mod.KMonoidInit):
        sv = _lean_list([_kexpr_to_lean(v, prefer_512) for v in st.state_vars])
        return f"(KStmt.monoidInit {_kmonoid_to_lean(st.monoid)} {sv})"
    if isinstance(st, kir_mod.KMonoidCombine):
        dv = _lean_list([_kexpr_to_lean(v, prefer_512) for v in st.dst_vars])
        sv = _lean_list([_kexpr_to_lean(v, prefer_512) for v in st.src_vars])
        return (
            f"(KStmt.monoidCombine {_kmonoid_to_lean(st.monoid)} {dv} {sv} "
            f"{'true' if st.fast_math else 'false'})"
        )
    if isinstance(st, kir_mod.KWarpReduce):
        sv = _lean_list([_kexpr_to_lean(v, prefer_512) for v in st.state_vars])
        return (
            f"(KStmt.warpReduce {_kmonoid_to_lean(st.monoid)} {sv} {st.active_mask} "
            f"{'true' if st.fast_math else 'false'} {st.warp_size})"
        )
    if isinstance(st, kir_mod.KBlockReduce):
        sv = _lean_list([_kexpr_to_lean(v, prefer_512) for v in st.state_vars])
        return (
            f"(KStmt.blockReduce {_kmonoid_to_lean(st.monoid)} {sv} {_lean_str(st.smem_buf)} "
            f"{st.blk_size} {_lean_str(st.reduce_mode)} {'true' if st.fast_math else 'false'} {st.warp_size})"
        )
    if isinstance(st, kir_mod.KAvx2DotAccum):
        return (
            f"(KStmt.avx2DotAccum {_kexpr_to_lean(st.acc_var, prefer_512)} "
            f"{_lean_str(st.lhs_tensor)} {_kexpr_to_lean(st.lhs_offset_u64, prefer_512)} "
            f"{_lean_str(st.rhs_tensor)} {_kexpr_to_lean(st.rhs_offset_u64, prefer_512)} "
            f"{_kexpr_to_lean(st.k_len, prefer_512)} {st.simd_width} "
            f"{_dtype_to_lean(st.lhs_dtype)} {_dtype_to_lean(st.rhs_dtype)})"
        )
    if isinstance(st, kir_mod.KTcMmaTile):
        accs = _lean_list([_lean_str(a) for a in st.acc_vars])
        return (
            f"(KStmt.tcMmaTile {accs} {_lean_str(st.smem_a)} {_lean_str(st.smem_b)} "
            f"{_dtype_to_lean(st.dtype)} {st.bk} {_kexpr_to_lean(st.warp_m_off, prefer_512)} "
            f"{_kexpr_to_lean(st.warp_n_off, prefer_512)} {st.warp_size})"
        )
    raise ValueError(f"Unsupported KStmt in strict_v1: {type(st).__name__}")


def serialize_kprogram(km: kir_mod.KernelModule, hw_target: Optional[str] = None, prefer_512: bool = False) -> str:
    """Serialize verbatim executable `KernelModule` to Lean `KProgram`.
    Explicitly ignores `km.output_ast_exprs` (ZERO self-attesting metadata!)."""
    arch_str = _target_arch_to_lean(hw_target or km.launch.target)
    bx, by, bz = km.launch.block_dims
    at_outs = _lean_list([_lean_str(a) for a in km.launch.atomic_outputs])
    launch = (
        f"{{ target := {arch_str}, blockX := {bx}, blockY := {by}, blockZ := {bz}, "
        f"dynamicSmemBytes := {km.launch.dynamic_smem_bytes}, "
        f"threadsPerCta := {km.launch.threads_per_cta}, "
        f"usesAtomic := {'true' if km.launch.uses_atomic else 'false'}, "
        f"atomicOutputs := {at_outs}, warpSize := {km.launch.warp_size} }}"
    )
    ins = _lean_list([_param_to_lean(p) for p in km.program.inputs])
    sts = _lean_list([_param_to_lean(p) for p in km.program.states])
    outs = _lean_list([_param_to_lean(p) for p in km.program.outputs])
    dims = _lean_list([_lean_str(d) for d in km.dim_args])
    body = _lean_list([_kstmt_to_lean(s, prefer_512) for s in km.body])
    return (
        f"{{ name := {_lean_str(km.name)}, inputs := {ins}, states := {sts}, "
        f"outputs := {outs}, dimArgs := {dims}, launch := {launch}, body := {body} }}"
    )


# ---------------------------------------------------------------------------
# 5. Independent Recursive-Descent Target Code Parser (CPU C++ / CUDA / ROCm)
#    Parses emitted store LHS offsets and RHS values into ordered `TargetExpr` ASTs!
# ---------------------------------------------------------------------------

_C_OFFSET_CAST_TYPES = {"u64", "uint64_t", "size_t"}

_C_SEMANTIC_CAST_MAP = {
    "int": "i32", "int32_t": "i32", "short": "i32", "char": "i32",
    "uint32_t": "u32",
    "float": "f32", "double": "f64",
    "u64": "u64", "uint64_t": "u64", "size_t": "u64",
}

_C_CAST_FNS = {
    "bean_f32_to_f16": "to_f16", "__bean_to_f16": "to_f16",
    "__float2half": "to_f16", "__float2half_rn": "to_f16",
    "bean_f16_to_f32": "from_f16", "__bean_from_f16": "from_f16",
    "__half2float": "from_f16",
    "bean_f32_to_bf16": "to_bf16", "__bean_to_bf16": "to_bf16",
    "__float2bfloat16": "to_bf16", "__float2bfloat16_rn": "to_bf16",
    "bean_bf16_to_f32": "from_bf16", "__bean_from_bf16": "from_bf16",
    "__bfloat162float": "from_bf16",
}

_C_UNARY_FNS = {
    "expf": "exp", "__expf": "exp", "std::exp": "exp", "exp": "exp",
    "expm1f": "expm1", "std::expm1": "expm1", "expm1": "expm1",
    "logf": "log", "__logf": "log", "std::log": "log", "log": "log",
    "log1pf": "log1p", "std::log1p": "log1p", "log1p": "log1p",
    "sqrtf": "sqrt", "std::sqrt": "sqrt", "sqrt": "sqrt",
    "rsqrtf": "rsqrt", "__frsqrt_rn": "rsqrt", "__bean_rsqrt": "rsqrt",
    "fabsf": "abs", "std::fabs": "abs", "std::abs": "abs",
    "tanhf": "tanh", "std::tanh": "tanh", "tanh": "tanh",
    "bean_sigmoid": "sigmoid",
    "bean_softplus": "softplus",
    "bean_logsigmoid": "logsigmoid",
    "erff": "erf", "std::erf": "erf", "erf": "erf",
    "sinf": "sin", "std::sin": "sin", "sin": "sin",
    "cosf": "cos", "std::cos": "cos", "cos": "cos",
    "floorf": "floor", "std::floor": "floor", "floor": "floor",
    "ceilf": "ceil", "std::ceil": "ceil", "ceil": "ceil",
    "roundf": "round", "std::round": "round", "round": "round",
    "truncf": "trunc", "std::trunc": "trunc", "trunc": "trunc",
}

_C_BINARY_FNS = {
    "fmaxf": "max", "std::max": "max", "std::fmax": "max",
    "fminf": "min", "std::min": "min", "std::fmin": "min",
    "powf": "pow", "std::pow": "pow", "pow": "pow",
    "bean_quant_i8": "quant_i8",
    "__bean_clamp_idx": "clamp_idx",
    "bean_clamp_idx": "clamp_idx",
    "__bean_wrap_idx": "wrap_idx",
    "bean_wrap_idx": "wrap_idx",
}

_C_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFuUlL]*)
      | (?P<id>(?:std::)?[A-Za-z_][A-Za-z0-9_]*(?:\.[xyz])?)
      | (?P<op2><<|>>|<=|>=|==|!=|&&|\|\|)
      | (?P<op1>[+\-*/%&|^!<>=()\[\],?:])
      | (?P<bad>.)
    )""",
    re.VERBOSE,
)


def _lex_c_expr(expr: str) -> List[Tuple[str, str]]:
    toks: List[Tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        m = _C_TOKEN_RE.match(expr, pos)
        if not m:
            break
        pos = m.end()
        if m.group("num") is not None:
            toks.append(("NUM", m.group("num")))
        elif m.group("id") is not None:
            toks.append(("ID", m.group("id")))
        elif m.group("op2") is not None:
            toks.append(("OP", m.group("op2")))
        elif m.group("op1") is not None:
            toks.append(("OP", m.group("op1")))
        elif m.group("bad") is not None:
            toks.append(("BAD", m.group("bad")))
    return toks


class _TargetExprParser:
    """Fail-closed recursive-descent C++/CUDA/HIP expression parser -> Lean `TargetExpr`.
    Preserves ALL semantic type conversions (`(int)`, `(float)`, `bean_f32_to_bf16`, etc.);
    strips ONLY `(u64)`/`(size_t)`/`(uint64_t)` widening casts inside offset contexts!"""

    def __init__(self, toks: List[Tuple[str, str]], prefer_512: bool = False, in_offset: bool = False):
        self.toks = toks
        self.pos = 0
        self.prefer_512 = prefer_512
        self.in_offset = in_offset

    def peek(self, off: int = 0) -> Optional[Tuple[str, str]]:
        idx = self.pos + off
        return self.toks[idx] if idx < len(self.toks) else None

    def eat(self, kind: Optional[str] = None, val: Optional[str] = None) -> Tuple[str, str]:
        t = self.peek()
        if t is None:
            raise ValueError("Unexpected EOF in C++ target expression")
        if kind is not None and t[0] != kind:
            raise ValueError(f"Expected {kind}, got {t}")
        if val is not None and t[1] != val:
            raise ValueError(f"Expected {val!r}, got {t}")
        self.pos += 1
        return t

    def parse(self) -> str:
        res = self._parse_ternary()
        if self.pos != len(self.toks):
            raise ValueError(f"Trailing tokens in C++ target expr: {self.toks[self.pos:]}")
        return res

    def _parse_ternary(self) -> str:
        cond = self._parse_or()
        if self.peek() == ("OP", "?"):
            self.eat("OP", "?")
            tv = self._parse_ternary()
            self.eat("OP", ":")
            fv = self._parse_ternary()
            return f"(TargetExpr.select {cond} {tv} {fv})"
        return cond

    def _parse_binop_left(self, sub_fn, ops: Set[str]) -> str:
        lhs = sub_fn()
        while self.peek() is not None and self.peek()[0] == "OP" and self.peek()[1] in ops:
            op = self.eat("OP")[1]
            rhs = sub_fn()
            lhs = f"(TargetExpr.binop {_lean_str(op)} {lhs} {rhs})"
        return lhs

    def _parse_or(self) -> str:
        return self._parse_binop_left(self._parse_and, {"||"})

    def _parse_and(self) -> str:
        return self._parse_binop_left(self._parse_bitor, {"&&"})

    def _parse_bitor(self) -> str:
        return self._parse_binop_left(self._parse_bitxor, {"|"})

    def _parse_bitxor(self) -> str:
        return self._parse_binop_left(self._parse_bitand, {"^"})

    def _parse_bitand(self) -> str:
        return self._parse_binop_left(self._parse_eq, {"&"})

    def _parse_eq(self) -> str:
        return self._parse_binop_left(self._parse_rel, {"==", "!="})

    def _parse_rel(self) -> str:
        return self._parse_binop_left(self._parse_shift, {"<", "<=", ">", ">="})

    def _parse_shift(self) -> str:
        return self._parse_binop_left(self._parse_add, {"<<", ">>"})

    def _parse_add(self) -> str:
        return self._parse_binop_left(self._parse_mul, {"+", "-"})

    def _parse_mul(self) -> str:
        return self._parse_binop_left(self._parse_unary, {"*", "/", "%"})

    def _parse_unary(self) -> str:
        t = self.peek()
        if t is None:
            raise ValueError("Unexpected EOF in unary")
        # C-style type cast `(T)x`: ONLY strip `(u64)`/`(size_t)`/`(uint64_t)` inside offset contexts;
        # ALWAYS preserve `(int)`, `(float)`, `(double)`, and any value-context cast as `TargetExpr.cast`!
        if (
            t == ("OP", "(")
            and self.peek(1) is not None
            and self.peek(1)[0] == "ID"
            and self.peek(1)[1] in _C_SEMANTIC_CAST_MAP
            and self.peek(2) == ("OP", ")")
        ):
            self.eat("OP", "(")
            ty = self.eat("ID")[1]
            self.eat("OP", ")")
            arg = self._parse_unary()
            if self.in_offset and ty in _C_OFFSET_CAST_TYPES:
                return arg
            return f"(TargetExpr.cast {_lean_str(_C_SEMANTIC_CAST_MAP[ty])} {arg})"
        if t == ("OP", "-"):
            self.eat("OP", "-")
            nxt = self.peek()
            if nxt is not None and nxt[0] == "NUM":
                raw = self.eat("NUM")[1]
                return self._num_to_lean("-" + raw)
            arg = self._parse_unary()
            return f"(TargetExpr.unop {_lean_str('-')} {arg})"
        if t == ("OP", "!"):
            self.eat("OP", "!")
            arg = self._parse_unary()
            return f"(TargetExpr.unop {_lean_str('!')} {arg})"
        if t == ("OP", "+"):
            self.eat("OP", "+")
            return self._parse_unary()
        return self._parse_postfix()

    def _num_to_lean(self, raw: str) -> str:
        s = raw.rstrip("fFuUlL")
        is_float = ("." in raw) or ("e" in s) or ("E" in s) or raw.endswith(("f", "F"))
        if is_float:
            return f"(TargetExpr.litF {_float_to_ratlit(float(s), prefer_512=self.prefer_512)})"
        return f"(TargetExpr.litI {_lean_int(int(s))})"

    def _parse_postfix(self) -> str:
        t = self.peek()
        if t is None:
            raise ValueError("Unexpected EOF in primary")
        if t == ("OP", "("):
            self.eat("OP", "(")
            inner = self._parse_ternary()
            self.eat("OP", ")")
            return inner
        if t[0] == "NUM":
            return self._num_to_lean(self.eat("NUM")[1])
        if t[0] == "ID":
            ident = self.eat("ID")[1]
            if ident == "true":
                return "(TargetExpr.litB true)"
            if ident == "false":
                return "(TargetExpr.litB false)"
            # Function call
            if self.peek() == ("OP", "("):
                self.eat("OP", "(")
                args: List[str] = []
                if self.peek() != ("OP", ")"):
                    args.append(self._parse_ternary())
                    while self.peek() == ("OP", ","):
                        self.eat("OP", ",")
                        args.append(self._parse_ternary())
                self.eat("OP", ")")
                if ident in _C_CAST_FNS and len(args) == 1:
                    return f"(TargetExpr.cast {_lean_str(_C_CAST_FNS[ident])} {args[0]})"
                if ident in _C_UNARY_FNS and len(args) == 1:
                    return f"(TargetExpr.unop {_lean_str(_C_UNARY_FNS[ident])} {args[0]})"
                if ident in _C_BINARY_FNS and len(args) == 2:
                    return f"(TargetExpr.binop {_lean_str(_C_BINARY_FNS[ident])} {args[0]} {args[1]})"
                if ident in ("bean_floordiv", "__bean_floordiv") and len(args) == 3:
                    if args[2] != '(TargetExpr.var "__bean_fault")':
                        raise ValueError(f"bean_floordiv must pass __bean_fault flag, got {args[2]!r}")
                    return f"(TargetExpr.binop {_lean_str('floordiv')} {args[0]} {args[1]})"
                if ident in ("bean_mod", "__bean_mod") and len(args) == 3:
                    if args[2] != '(TargetExpr.var "__bean_fault")':
                        raise ValueError(f"bean_mod must pass __bean_fault flag, got {args[2]!r}")
                    return f"(TargetExpr.binop {_lean_str('mod')} {args[0]} {args[1]})"
                if ident in ("bean_fault_or", "__bean_fault_or") and len(args) == 2:
                    return f"(TargetExpr.binop {_lean_str('fault_or')} {args[0]} {args[1]})"
                if ident in ("fmaf", "std::fmaf", "std::fma") and len(args) == 3:
                    return f"(TargetExpr.fma {args[0]} {args[1]} {args[2]})"
                raise ValueError(f"Unsupported C++ function call in target expr: {ident!r}")
            # Array subscript `arr[i0]` or 2D `arr[i0][i1]` (subscripts enter offset context for `(u64)`)
            if self.peek() == ("OP", "["):
                prev_off = self.in_offset
                self.in_offset = True
                try:
                    self.eat("OP", "[")
                    idx0 = self._parse_ternary()
                    self.eat("OP", "]")
                    if self.peek() == ("OP", "["):
                        self.eat("OP", "[")
                        idx1 = self._parse_ternary()
                        self.eat("OP", "]")
                        return f"(TargetExpr.index2 {_lean_str(ident)} {idx0} {idx1})"
                    return f"(TargetExpr.index {_lean_str(ident)} {idx0})"
                finally:
                    self.in_offset = prev_off
            return f"(TargetExpr.var {_lean_str(ident)})"
        raise ValueError(f"Unexpected token in C++ target expression: {t}")


def parse_target_expr_to_lean(expr: str, prefer_512: bool = False, in_offset: bool = False) -> str:
    """Parse a C++/CUDA/HIP expression into ordered Lean `TargetExpr` (fail-closed -> `unknown`)."""
    try:
        toks = _lex_c_expr(expr)
        if not toks or any(k == "BAD" for k, _ in toks):
            return "TargetExpr.unknown"
        return _TargetExprParser(toks, prefer_512=prefer_512, in_offset=in_offset).parse()
    except Exception:
        return "TargetExpr.unknown"


def _extract_kernel_fn_block(code: str, kernel_name: str) -> Tuple[str, str, int]:
    """Locate the emitted `extern "C"` kernel signature and body (brace-balanced)."""
    pat = re.compile(
        r'extern\s+"C"\s+(?:__global__\s+)?void\s+(?:__launch_bounds__\(\s*(\d+)\s*\)\s*)?'
        + re.escape(kernel_name)
        + r'\s*\(([^)]*)\)\s*\{',
        re.DOTALL,
    )
    m = pat.search(code)
    if not m:
        raise ValueError(f"Could not locate emitted kernel function {kernel_name!r} in target source")
    lb_threads = int(m.group(1)) if m.group(1) else 0
    sig_params = m.group(2)
    body_start = m.end()
    depth = 1
    i = body_start
    n = len(code)
    while i < n and depth > 0:
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    body = code[body_start : i - 1]
    return sig_params, body, lb_threads


def _split_top_level_args(s: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _is_reduce_internal_line(line: str) -> bool:
    return any(tok in line for tok in ("__shfl_xor", "sm_red", "__t0", "__t1", "__t2", "__om", "__ol", "__va0", "__va1", "__vb0", "__vb1"))


def _leading_ident(expr: str) -> str:
    m = re.match(r"^\s*\(*\s*([A-Za-z_][A-Za-z0-9_]*)", expr)
    return m.group(1) if m else ""


def _parse_ptr_plus_off(arg: str) -> str:
    m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+)$", arg)
    if not m:
        return "TargetExpr.unknown"
    tn = m.group(1)
    off = parse_target_expr_to_lean(m.group(2).strip(), in_offset=True)
    return f"(TargetExpr.index {_lean_str(tn)} {off})"


def scan_target_module(
    code: str,
    kernel_name: str,
    target: str,
    output_names: Sequence[str],
    dim_names_hint: Sequence[str],
    launch_wave_size: int,
    launch_threads: int,
    launch_smem_bytes: int,
    prefer_512: bool = False,
) -> Dict[str, Any]:
    """Independently scan and parse emitted CPU C++ / CUDA `.cu` / ROCm `.hip` source text."""
    sig_params, body, lb_threads = _extract_kernel_fn_block(code, kernel_name)

    # 1. Parse ABI parameter names & dim names from actual C/C++ signature
    raw_decls = [p.strip() for p in sig_params.split(",") if p.strip()]
    all_names: List[str] = []
    for d in raw_decls:
        m_nm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", d)
        if m_nm:
            nm = m_nm.group(1)
            if nm.startswith("__oracle_") or nm == "__budget":
                continue
            all_names.append(nm)
    dim_set = set(dim_names_hint)
    dim_names: List[str] = []
    idx_split = len(all_names)
    while idx_split > 0 and all_names[idx_split - 1] in dim_set and len(dim_names) < len(dim_names_hint):
        dim_names.insert(0, all_names[idx_split - 1])
        idx_split -= 1
    param_names = all_names[:idx_split]

    # 2. PTX inline assembly check (whole file for ROCm; kernel body for CUDA)
    is_rocm = target.lower() in ("rocm", "rocm_cdna", "rocm_rdna", "hip")
    ptx_region = code if is_rocm else body
    has_ptx_asm = bool(
        re.search(r"\b(?:asm|__asm__)\s*(?:volatile\s*)?\(", ptx_region)
        or re.search(r"\bmma\.sync\.", ptx_region)
    )

    # 3. Wavefront / warp shuffle mask literals inside kernel body
    wave_masks: List[int] = []
    for m in re.finditer(r"__shfl_[a-z_]*sync\s*\(\s*(0x[0-9a-fA-F]+|\d+)[uUlL]*", body):
        wave_masks.append(int(m.group(1), 0))

    # 4. Exact `__syncthreads()` count inside kernel body
    cta_barriers = len(re.findall(r"\b__syncthreads\s*\(\s*\)", body))

    # 5. Atomic & fast-math intrinsics inside kernel body
    uses_atomic_add = bool(re.search(r"\batomicAdd\s*\(", body))
    uses_fast_math = bool(
        re.search(r"\b(?:__expf|__frsqrt_rn|__logf|__fdividef|bean_lse_combine_fast|__bean_lse_combine_fast)\s*\(", body)
    )

    # 6. Output stores, reduction/accumulation facts, and float scalar declarations!
    stores: List[Tuple[str, bool, str, str]] = []  # (tensorName, isAtomic, offsetLean, valLean)
    accums: List[Tuple[str, str, str]] = []        # (TargetAccumOp, dstLean, srcLean)
    decls: List[Tuple[str, str]] = []              # (varName, exprLean)
    out_set = set(output_names)
    lines = body.splitlines()
    for idx_line, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        # (a) atomicAdd(&out[<off>], <rhs>);
        m_at = re.match(r"atomicAdd\s*\(\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[", line)
        if m_at and m_at.group(1) in out_set:
            tn = m_at.group(1)
            inner = line[line.find("(") + 1 : line.rfind(")")]
            args = _split_top_level_args(inner)
            lhs_arg = args[0] if args else ""
            lb = lhs_arg.find("[")
            rb = lhs_arg.rfind("]")
            off_str = lhs_arg[lb + 1 : rb] if (lb != -1 and rb > lb) else ""
            rhs_str = args[1] if len(args) >= 2 else ""
            stores.append((
                tn, True,
                parse_target_expr_to_lean(off_str, in_offset=True),
                parse_target_expr_to_lean(rhs_str, in_offset=False),
            ))
            continue
        # (b) Vectorized store: reinterpret_cast<float4*|uint4*>(out + <base>)[<vi>] = make_float4(...) | bean_pack_bf16x8(...);
        m_vs = re.search(
            r"reinterpret_cast<[^>]+>\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+?)\)\s*\[([^\]]+)\]\s*=\s*(?:make_(?:float4|float2)|bean_pack_(?:bf16|f16)x(?:2|4|8))\s*\((.*)\)\s*;",
            line,
        )
        if m_vs and m_vs.group(1) in out_set:
            tn = m_vs.group(1)
            base_s = m_vs.group(2).strip()
            vi_s = m_vs.group(3).strip()
            off_lean = (
                f"(TargetExpr.binop {_lean_str('+')} "
                f"{parse_target_expr_to_lean(base_s, in_offset=True)} "
                f"{parse_target_expr_to_lean(vi_s, in_offset=True)})"
            )
            lanes = _split_top_level_args(m_vs.group(4))
            for lane_rhs in lanes:
                stores.append((tn, False, off_lean, parse_target_expr_to_lean(lane_rhs, in_offset=False)))
            continue
        # (c) Scalar / algorithmic store: out[<off>] = <rhs>;  (or `out[<off>] = __sv; }`)
        m_st = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\[", line)
        if m_st and m_st.group(1) in out_set:
            tn = m_st.group(1)
            depth = 0
            open_pos = m_st.end() - 1
            pos = open_pos
            while pos < len(line):
                if line[pos] == "[":
                    depth += 1
                elif line[pos] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                pos += 1
            off_str = line[open_pos + 1 : pos].strip()
            rest = line[pos + 1 :].strip()
            is_at = False
            rhs = ""
            if rest.startswith("+="):
                is_at = True
                rhs = rest[2:].rstrip(";} ").strip()
            elif rest.startswith("="):
                rhs = rest[1:].rstrip(";} ").strip()
            else:
                continue
            # Algorithmic CPU guarded store: `{ float __sv = (<RHS>); ... \n out[...] = __sv; }`
            if rhs == "__sv" and idx_line > 0:
                prev = lines[idx_line - 1].strip()
                m_sv = re.search(r"float\s+__sv\s*=\s*(.+?);\s*if\s*\(", prev)
                if m_sv:
                    rhs = m_sv.group(1).strip()
            stores.append((
                tn, is_at,
                parse_target_expr_to_lean(off_str, in_offset=True),
                parse_target_expr_to_lean(rhs, prefer_512=False, in_offset=False),
            ))
            continue

        # (d) OnlineLSE monoid combine: `bean_lse_combine(dm, dl, sm, sl);`
        m_lse = re.match(r"(bean_lse_combine(?:_fast)?)\s*\((.*)\)\s*;$", line)
        if m_lse and not _is_reduce_internal_line(line):
            fn = m_lse.group(1)
            args = _split_top_level_args(m_lse.group(2))
            if len(args) == 4:
                op_c = "TargetAccumOp.lseCombineFast" if fn.endswith("_fast") else "TargetAccumOp.lseCombine"
                dst_l = (
                    f"(TargetExpr.binop {_lean_str(',')} "
                    f"{parse_target_expr_to_lean(args[0])} {parse_target_expr_to_lean(args[1])})"
                )
                src_l = (
                    f"(TargetExpr.binop {_lean_str(',')} "
                    f"{parse_target_expr_to_lean(args[2])} {parse_target_expr_to_lean(args[3])})"
                )
                accums.append((op_c, dst_l, src_l))
            else:
                accums.append(("TargetAccumOp.unknown", "TargetExpr.unknown", "TargetExpr.unknown"))
            continue

        # (e) Float scalar declarations: `float nm = <expr>;` (excluding internal helpers & alg intrinsics)
        m_decl = re.match(r"^(?:const\s+)?float\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*;$", line)
        if m_decl:
            nm = m_decl.group(1)
            rhs_d = m_decl.group(2).strip()
            if (
                not nm.startswith("__")
                and "__v." not in rhs_d
                and "__vl_" not in rhs_d
                and not any(
                    k in rhs_d
                    for k in (
                        "bean_prng_", "bean_invoke_oracle", "bean_reduce_",
                        "bean_mean(", "bean_sum(", "bean_min(", "bean_max(",
                        "bean_argmin(", "bean_argmax(", "bean_rank_of(",
                    )
                )
            ):
                is_bare_num = bool(re.match(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fF]?$", rhs_d))
                decls.append((
                    nm,
                    parse_target_expr_to_lean(rhs_d, prefer_512=(prefer_512 and is_bare_num), in_offset=False),
                ))
            continue

        # Skip loop/branch/block control lines before scanning accumulation assignments
        if line.startswith(("for ", "for(", "if ", "if(", "else", "while", "{", "}", "return", "__syncthreads", "int ", "bool ", "unsigned ", "float ", "const ", "extern ")):
            continue
        if _is_reduce_internal_line(line):
            continue

        # (f) Compound assignments: `<lhs> (+=|-=|*=|/=) <rhs>;`
        m_cmp = re.match(r"^(.+?)\s*(\+=|-=|\*=|/=)\s*(.+?)\s*;$", line)
        if m_cmp:
            lhs_s, op_s, rhs_s = m_cmp.group(1).strip(), m_cmp.group(2), m_cmp.group(3).strip()
            m_dot = re.match(r"^bean_dot_(?:simd|bf16|f16)\s*\((.*)\)$", rhs_s)
            if m_dot and op_s == "+=":
                dargs = _split_top_level_args(m_dot.group(1))
                if len(dargs) >= 3:
                    a_l = _parse_ptr_plus_off(dargs[0])
                    b_l = _parse_ptr_plus_off(dargs[1])
                    k_l = parse_target_expr_to_lean(dargs[2], in_offset=False)
                    src_l = f"(TargetExpr.binop {_lean_str(',')} {a_l} (TargetExpr.binop {_lean_str(',')} {b_l} {k_l}))"
                    accums.append(("TargetAccumOp.dotAccum", parse_target_expr_to_lean(lhs_s), src_l))
                else:
                    accums.append(("TargetAccumOp.unknown", "TargetExpr.unknown", "TargetExpr.unknown"))
            else:
                op_map = {
                    "+=": "TargetAccumOp.addEq",
                    "-=": "TargetAccumOp.subEq",
                    "*=": "TargetAccumOp.mulEq",
                    "/=": "TargetAccumOp.divEq",
                }
                accums.append((
                    op_map[op_s],
                    parse_target_expr_to_lean(lhs_s),
                    parse_target_expr_to_lean(rhs_s),
                ))
            continue

        # (g) Max monoid update: `<dst> = (fmaxf|std::fmax)(<dst>, <src>);`
        m_max = re.match(r"^(.+?)\s*=\s*(?:fmaxf|std::fmax)\s*\((.*)\)\s*;$", line)
        if m_max:
            dst_s = m_max.group(1).strip()
            margs = _split_top_level_args(m_max.group(2))
            if len(margs) == 2 and margs[0].strip() == dst_s:
                accums.append((
                    "TargetAccumOp.maxUpdate",
                    parse_target_expr_to_lean(dst_s),
                    parse_target_expr_to_lean(margs[1].strip()),
                ))
                continue

        # (h) FMA accumulator update: `<dst> = (fmaf|std::fmaf|std::fma)(a, b, c);`
        m_fma = re.match(r"^(.+?)\s*=\s*((?:fmaf|std::fmaf|std::fma)\s*\(.*\))\s*;$", line)
        if m_fma:
            accums.append((
                "TargetAccumOp.fmaAssign",
                parse_target_expr_to_lean(m_fma.group(1).strip()),
                parse_target_expr_to_lean(m_fma.group(2).strip()),
            ))
            continue

        # (i) Self-add accumulator update: `<dst> = (<dst>) + (<rhs>);`
        m_asg = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])*)\s*=\s*(.+?)\s*;$", line)
        if m_asg:
            dst_s, rhs_s = m_asg.group(1).strip(), m_asg.group(2).strip()
            dst_id = _leading_ident(dst_s)
            if dst_id and not dst_id.startswith(("sA_", "sB_", "sm_", "t_idx", "hoist_", "w_reg", "_rem_bid", "sc_")):
                rhs_l = parse_target_expr_to_lean(rhs_s)
                if rhs_l.startswith('(TargetExpr.binop "+" ') and _leading_ident(rhs_s) == dst_id:
                    accums.append((
                        "TargetAccumOp.addAssign",
                        parse_target_expr_to_lean(dst_s),
                        rhs_l,
                    ))

    eff_threads = lb_threads if lb_threads > 0 else launch_threads
    return {
        "arch": _target_arch_to_lean(target),
        "kernelName": kernel_name,
        "paramNames": param_names,
        "dimNames": dim_names,
        "launchWaveSize": launch_wave_size,
        "launchThreads": eff_threads,
        "launchSmemBytes": launch_smem_bytes,
        "hasPtxAsm": has_ptx_asm,
        "waveMaskLiterals": wave_masks,
        "ctaBarrierCount": cta_barriers,
        "usesAtomicAdd": uses_atomic_add,
        "usesFastMathIntrinsic": uses_fast_math,
        "stores": stores,
        "accums": accums,
        "decls": decls,
    }


def serialize_target_module(scan: Dict[str, Any]) -> str:
    stores_s = _lean_list([
        (
            f"{{ tensorName := {_lean_str(tn)}, isAtomic := {'true' if is_at else 'false'}, "
            f"offsetExpr := {off_lean}, valExpr := {val_lean} }}"
        )
        for tn, is_at, off_lean, val_lean in scan["stores"]
    ])
    accums_s = _lean_list([
        f"{{ op := {op_c}, dstExpr := {dst_l}, srcExpr := {src_l} }}"
        for op_c, dst_l, src_l in scan.get("accums", [])
    ])
    decls_s = _lean_list([
        f"({_lean_str(nm)}, {expr_l})"
        for nm, expr_l in scan.get("decls", [])
    ])
    return (
        f"{{ arch := {scan['arch']}, "
        f"kernelName := {_lean_str(scan['kernelName'])}, "
        f"paramNames := {_lean_list([_lean_str(x) for x in scan['paramNames']])}, "
        f"dimNames := {_lean_list([_lean_str(x) for x in scan['dimNames']])}, "
        f"launchWaveSize := {scan['launchWaveSize']}, "
        f"launchThreads := {scan['launchThreads']}, "
        f"launchSmemBytes := {scan['launchSmemBytes']}, "
        f"hasPtxAsm := {'true' if scan['hasPtxAsm'] else 'false'}, "
        f"waveMaskLiterals := {_lean_list([str(m) for m in scan['waveMaskLiterals']])}, "
        f"ctaBarrierCount := {scan['ctaBarrierCount']}, "
        f"usesAtomicAdd := {'true' if scan['usesAtomicAdd'] else 'false'}, "
        f"usesFastMathIntrinsic := {'true' if scan['usesFastMathIntrinsic'] else 'false'}, "
        f"stores := {stores_s}, accums := {accums_s}, decls := {decls_s} }}"
    )


# ---------------------------------------------------------------------------
# 6. Lean 4 Certificate Execution & Strict `#print axioms` Audit
# ---------------------------------------------------------------------------

def _run_lean_certificate(lean_src: str, theorem_name: str, timeout_s: int = 90) -> Tuple[bool, List[str], str]:
    """Run `lake env lean` on a generated certificate and enforce strict axiom hygiene."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", prefix="bean_strict_", dir="/tmp", delete=False
    ) as tf:
        tf.write(lean_src)
        cert_path = Path(tf.name)
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(cert_path)],
            cwd=str(LEAN_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            return False, [], f"Lean 4 verification failed (exit {proc.returncode}):\n{combined[:1500]}"
        # Parse `#print axioms <theorem_name>`
        m = re.search(
            rf"'{re.escape(theorem_name)}'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",
            proc.stdout,
        )
        if not m:
            return False, [], f"Missing `#print axioms` audit line for {theorem_name}:\n{combined[:800]}"
        raw_ax = m.group(1)
        axioms = [a.strip() for a in raw_ax.split(",") if a.strip()] if raw_ax else []
        bad = [a for a in axioms if a not in ALLOWED_LEAN_AXIOMS]
        if bad or "sorryAx" in axioms:
            return False, axioms, f"Disallowed Lean axioms detected: {bad} (full: {axioms})"
        return True, axioms, ""
    except subprocess.TimeoutExpired:
        return False, [], f"Lean 4 certificate timed out after {timeout_s}s"
    finally:
        try:
            cert_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 7. Public Entry Points (`verify_ml_strict`, `verify_alg_strict`, `verify_alg_bytecode_strict`)
# ---------------------------------------------------------------------------

def verify_ml_strict(
    prog: ast.BeanProgram,
    km: kir_mod.KernelModule,
    target_code: str,
    *,
    orig_prog: Optional[ast.BeanProgram] = None,
    kernel_name: Optional[str] = None,
    fp_contract: str = "auto",
    hw_contract: str = "auto",
    timeout_s: int = 90,
) -> StrictVerifyResult:
    """End-to-end Lean 4 formal translation validation for an ML tensor kernel.
    When `orig_prog` is supplied (e.g. under `--opt --verify-strict`), certifies full
    semantic preservation from `orig_prog` -> optimized `prog` -> `km` -> emitted target
    via `end_to_end_ml_opt_sound`!"""
    fn_name = kernel_name or km.name
    fp_lean, fp_label = _fp_contract_to_lean(fp_contract, km)
    hw_lean, hw_label = _hw_contract_to_lean(hw_contract, km.launch.target, km.launch.warp_size)
    hw_target_str = (
        "rocm_rdna" if hw_lean == "HWContract.rocmRDNA"
        else "rocm_cdna" if hw_lean == "HWContract.rocmCDNA"
        else km.launch.target
    )
    try:
        src_lean = serialize_src_ml_prog(prog)
        orig_lean = serialize_src_ml_prog(orig_prog) if orig_prog is not None else None
        kir_lean = serialize_kprogram(km, hw_target=hw_target_str)
        scan = scan_target_module(
            target_code,
            kernel_name=fn_name,
            target=hw_target_str,
            output_names=[p.name for p in km.program.outputs],
            dim_names_hint=km.dim_args,
            launch_wave_size=km.launch.warp_size,
            launch_threads=km.launch.threads_per_cta,
            launch_smem_bytes=km.launch.dynamic_smem_bytes,
        )
        tgt_lean = serialize_target_module(scan)
    except Exception as exc:
        return StrictVerifyResult(
            ok=False, mode="ml", fp_contract=fp_label, hw_contract=hw_label,
            error=f"Serialization/scanning error: {exc}",
        )

    if orig_lean is not None:
        thm = "BeanCert.strict_ml_opt_correct"
        lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
set_option maxRecDepth 8192
set_option linter.defProp false

namespace BeanCert

def certOrigSrc : SrcMLProg :=
  {orig_lean}

def certSrc : SrcMLProg :=
  {src_lean}

def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certFP : FPContract := {fp_lean}
def certHW : HWContract := {hw_lean}

theorem strict_ml_opt_valid :
    validateEndToEndMLWithOpt certOrigSrc certSrc certKIR certTgt certFP certHW = true := by
  decide

def strict_ml_opt_correct :=
  end_to_end_ml_opt_sound certOrigSrc certSrc certKIR certTgt certFP certHW strict_ml_opt_valid

end BeanCert

#print axioms {thm}
"""
    else:
        thm = "BeanCert.strict_ml_correct"
        lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
set_option maxRecDepth 8192
set_option linter.defProp false

namespace BeanCert

def certSrc : SrcMLProg :=
  {src_lean}

def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certFP : FPContract := {fp_lean}
def certHW : HWContract := {hw_lean}

theorem strict_ml_valid :
    validateEndToEndML certSrc certKIR certTgt certFP certHW = true := by
  decide

def strict_ml_correct :=
  end_to_end_ml_sound certSrc certKIR certTgt certFP certHW strict_ml_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="ml_opt" if orig_lean is not None else "ml",
        theorem_name=thm,
        axioms=axioms,
        fp_contract=fp_label,
        hw_contract=hw_label,
        error=err,
        lean_source=lean_src,
    )


def verify_interval_skip_strict(
    skip_certs_lean: Sequence[str],
    *,
    timeout_s: int = 60,
) -> StrictVerifyResult:
    """Machine-check one or more Lean 4 `IntervalSkipCert`s via `Bean.Verified.validateIntervalSkipCerts`.

    Fails closed (returns `ok=False`) on empty/invalid certs, unsound neutral values (e.g.
    `1.0` for `Sum`, `0.0` for `OnlineSoftmax`/`Max`), or active-tile truncation (e.g. `hi = q`
    for `kv <= q`). Checks `#print axioms` against core Lean 4 axioms only (zero `sorry`).
    """
    if not skip_certs_lean:
        return StrictVerifyResult(
            ok=False,
            version=STRICT_VERIFIER_VERSION,
            mode="interval_skip",
            error="Interval skip verification requires at least one IntervalSkipCert (fail-closed)",
        )
    certs_list = _lean_list(list(skip_certs_lean))
    thm = "BeanCert.strict_interval_skip_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
set_option linter.defProp false

namespace BeanCert

def certSkipList : List IntervalSkipCert :=
  {certs_list}

theorem strict_interval_skip_valid :
    validateIntervalSkipCerts certSkipList = true := by
  decide

def strict_interval_skip_correct :=
  validateIntervalSkipCerts_sound certSkipList strict_interval_skip_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="interval_skip",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact_monoid_identity",
        hw_contract="target_independent",
        error=err,
        lean_source=lean_src,
    )


def verify_dispatch_implies_strict(
    rule_dtype: str,
    spec_dtype: str,
    is_default: bool,
    rule_mode_eq: Dict[str, int],
    spec_mode_consts: Dict[str, int],
    *,
    timeout_s: int = 45,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 that a Pareto dispatch rule implies EVERY compile-time
    specialization assumption (`dtype` and `mode_consts`) via `checkDispatchImpliesSpec_sound`."""
    rule_pairs = _lean_list(
        [f"({_lean_str(k)}, {_lean_int(int(v))})" for k, v in sorted(rule_mode_eq.items())]
    )
    spec_pairs = _lean_list(
        [f"({_lean_str(k)}, {_lean_int(int(v))})" for k, v in sorted(spec_mode_consts.items())]
    )
    thm = "BeanCert.strict_dispatch_implies_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certRuleDType : String := {_lean_str(rule_dtype)}
def certSpecDType : String := {_lean_str(spec_dtype)}
def certIsDefault : Bool := {'true' if is_default else 'false'}
def certRuleModes : List (String × Int) := {rule_pairs}
def certSpecModes : List (String × Int) := {spec_pairs}

theorem strict_dispatch_dtype_ok :
    (certRuleDType == certSpecDType) && (!certIsDefault || certRuleModes.isEmpty) = true := by
  decide

theorem strict_dispatch_valid :
    checkDispatchImpliesSpec certRuleModes certSpecModes = true := by
  decide

def strict_dispatch_implies_correct (env : String → Int)
    (hRule : ∀ r ∈ certRuleModes, env r.1 = r.2) :=
  checkDispatchImpliesSpec_sound certRuleModes certSpecModes env strict_dispatch_valid hRule

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="dispatch_spec",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact",
        hw_contract="target_independent",
        error=err,
        lean_source=lean_src,
    )


def verify_alg_src_strict(
    prog: ast.BeanProgram,
    km: kir_mod.KernelModule,
    target_code: str,
    *,
    kernel_name: Optional[str] = None,
    fp_contract: str = "auto",
    hw_contract: str = "cpu",
    timeout_s: int = 90,
) -> StrictVerifyResult:
    """End-to-end Lean 4 formal translation validation for a hand-authored algorithmic `.bean`
    program (`SrcAlgProg` -> executable `KProgram` -> emitted `TargetModule`) via
    `Bean.Verified.end_to_end_alg_src_sound`!"""
    fn_name = kernel_name or km.name
    fp_lean, fp_label = _fp_contract_to_lean(fp_contract, km)
    hw_lean, hw_label = _hw_contract_to_lean(hw_contract, km.launch.target, km.launch.warp_size)
    try:
        src_lean = serialize_src_alg_prog(prog, prefer_512=False, layout=None)
        kir_lean = serialize_kprogram(km, hw_target=km.launch.target, prefer_512=False)
        scan = scan_target_module(
            target_code,
            kernel_name=fn_name,
            target=km.launch.target,
            output_names=[p.name for p in km.program.outputs],
            dim_names_hint=km.dim_args,
            launch_wave_size=km.launch.warp_size,
            launch_threads=km.launch.threads_per_cta,
            launch_smem_bytes=km.launch.dynamic_smem_bytes,
        )
        tgt_lean = serialize_target_module(scan)
    except Exception as exc:
        return StrictVerifyResult(
            ok=False, mode="alg_src", fp_contract=fp_label, hw_contract=hw_label,
            error=f"Serialization/scanning error: {exc}",
        )

    thm = "BeanCert.strict_alg_src_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
set_option linter.defProp false

namespace BeanCert

def certSrc : SrcAlgProg :=
  {src_lean}

def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certFP : FPContract := {fp_lean}
def certHW : HWContract := {hw_lean}

theorem strict_alg_src_valid :
    validateEndToEndAlgSrc certSrc certKIR certTgt certFP certHW = true := by
  decide

def strict_alg_src_correct :=
  end_to_end_alg_src_sound certSrc certKIR certTgt certFP certHW strict_alg_src_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="alg_src",
        theorem_name=thm,
        axioms=axioms,
        fp_contract=fp_label,
        hw_contract=hw_label,
        error=err,
        lean_source=lean_src,
    )


def verify_alg_strict(
    prog: ast.BeanProgram,
    bytecode: CompiledBytecode,
    km: kir_mod.KernelModule,
    target_code: str,
    *,
    genome_bytes: Optional[bytes] = None,
    packed_words: Optional[Sequence[int]] = None,
    kernel_name: Optional[str] = None,
    fp_contract: str = "auto",
    hw_contract: str = "cpu",
    timeout_s: int = 90,
) -> StrictVerifyResult:
    """End-to-end Lean 4 formal translation validation for an algorithmic Bean program."""
    fn_name = kernel_name or km.name
    prefer_512 = genome_bytes is not None
    fp_lean, fp_label = _fp_contract_to_lean(fp_contract, km)
    hw_lean, hw_label = _hw_contract_to_lean(hw_contract, km.launch.target, km.launch.warp_size)
    words = list(packed_words) if packed_words is not None else pack_vm_words_u32(bytecode.instrs)
    try:
        layout_lean = serialize_vm_layout(bytecode.layout)
        gbytes_lean = (
            "none"
            if genome_bytes is None
            else f"(some {_lean_list([str(b) for b in genome_bytes])})"
        )
        src_lean = serialize_src_alg_prog(prog, prefer_512=prefer_512, layout=bytecode.layout)
        vm_lean = serialize_vm_instrs(bytecode.instrs, prefer_512=prefer_512)
        words_lean = _lean_list([f"({w & 0xFFFFFFFF} : UInt32)" for w in words])
        kir_lean = serialize_kprogram(km, hw_target=km.launch.target, prefer_512=prefer_512)
        scan = scan_target_module(
            target_code,
            kernel_name=fn_name,
            target=km.launch.target,
            output_names=[p.name for p in km.program.outputs],
            dim_names_hint=km.dim_args,
            launch_wave_size=km.launch.warp_size,
            launch_threads=km.launch.threads_per_cta,
            launch_smem_bytes=km.launch.dynamic_smem_bytes,
            prefer_512=prefer_512,
        )
        tgt_lean = serialize_target_module(scan)
    except Exception as exc:
        return StrictVerifyResult(
            ok=False, mode="alg", fp_contract=fp_label, hw_contract=hw_label,
            error=f"Serialization/scanning error: {exc}",
        )

    thm = "BeanCert.strict_alg_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
set_option linter.defProp false

namespace BeanCert

def certLayout : VMLayout :=
  {layout_lean}

def certGenome : Option (List Nat) :=
  {gbytes_lean}

def certSrc : SrcAlgProg :=
  {src_lean}

def certVM : List VMInstr :=
  {vm_lean}

def certWords : List UInt32 :=
  {words_lean}

def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certFP : FPContract := {fp_lean}
def certHW : HWContract := {hw_lean}

theorem strict_alg_valid :
    validateEndToEndAlg certLayout certGenome certSrc certVM certWords certKIR certTgt certFP certHW = true := by
  decide

def strict_alg_correct :=
  end_to_end_alg_sound certLayout certGenome certSrc certVM certWords certKIR certTgt certFP certHW strict_alg_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="alg",
        theorem_name=thm,
        axioms=axioms,
        fp_contract=fp_label,
        hw_contract=hw_label,
        error=err,
        lean_source=lean_src,
    )


def verify_alg_bytecode_strict(
    prog: ast.BeanProgram,
    bytecode: CompiledBytecode,
    *,
    genome_bytes: Optional[bytes] = None,
    packed_words: Optional[Sequence[int]] = None,
    timeout_s: int = 90,
) -> StrictVerifyResult:
    """Strict Lean 4 proof for algorithmic AST ↔ VM bytecode (+ optional genome decode + 4×u32 words)."""
    prefer_512 = genome_bytes is not None
    words = list(packed_words) if packed_words is not None else pack_vm_words_u32(bytecode.instrs)
    try:
        layout_lean = serialize_vm_layout(bytecode.layout)
        gbytes_lean = (
            "none"
            if genome_bytes is None
            else f"(some {_lean_list([str(b) for b in genome_bytes])})"
        )
        src_lean = serialize_src_alg_prog(prog, prefer_512=prefer_512, layout=bytecode.layout)
        vm_lean = serialize_vm_instrs(bytecode.instrs, prefer_512=prefer_512)
        words_lean = _lean_list([f"({w & 0xFFFFFFFF} : UInt32)" for w in words])
    except Exception as exc:
        return StrictVerifyResult(
            ok=False, mode="alg_bytecode", error=f"Serialization error: {exc}",
        )

    thm = "BeanCert.strict_alg_vm_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
set_option linter.defProp false

namespace BeanCert

def certLayout : VMLayout :=
  {layout_lean}

def certGenome : Option (List Nat) :=
  {gbytes_lean}

def certSrc : SrcAlgProg :=
  {src_lean}

def certVM : List VMInstr :=
  {vm_lean}

def certWords : List UInt32 :=
  {words_lean}

theorem strict_alg_decode_valid :
    (match certGenome with | some bs => validateAlgGenomeDecode certLayout bs certVM | none => true) = true := by
  decide

theorem strict_alg_words_valid :
    validateVMWordStream certVM certWords = true := by
  decide

theorem strict_alg_vm_valid :
    validateAlgBytecode certLayout certSrc certVM = true := by
  decide

theorem strict_alg_vm_correct {{V : Type}} (M : ArithModel V) (env : AlgInitEnv V) :
    evalVM M certLayout certVM (env.toVMState M certLayout) = evalSrcAlg M certLayout certSrc env :=
  validateAlgBytecode_sound M certLayout certSrc certVM strict_alg_vm_valid env

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="alg_bytecode",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact",
        hw_contract="vm",
        error=err,
        lean_source=lean_src,
    )
