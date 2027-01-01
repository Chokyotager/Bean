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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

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
from bean_lean_runner import resolve_lean_dir as _resolve_lean_dir


def resolve_lean_dir(lean_dir: Optional[Union[str, Path]] = None) -> Path:
    """Dynamically resolve the Lean 4 workspace for strict verification.

    Precedence:
      1. Explicit `lean_dir` argument,
      2. Explicit module-level monkeypatch (`bean_verify_strict.LEAN_DIR = ...`), if any,
      3. `BEAN_LEAN_DIR` environment variable,
      4. Installed package resources (`bean_resources/lean`),
      5. Repository checkout / `<cwd>/lean` fallback.
    """
    if lean_dir is not None:
        return _resolve_lean_dir(lean_dir, anchor=__file__)
    if "LEAN_DIR" in globals():
        return Path(globals()["LEAN_DIR"]).expanduser().resolve()
    return _resolve_lean_dir(None, anchor=__file__)


def __getattr__(name: str) -> Any:
    if name == "LEAN_DIR":
        return resolve_lean_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class StrictVerifyResult:
    ok: bool
    version: str = STRICT_VERIFIER_VERSION
    mode: str = "ml"  # "ml" | "ml_opt" | "ml_v2" | "ml_exec" | "alg" | "alg_src" | "alg_opt" | "alg_v2" | "alg_exec" | "alg_bytecode"
    theorem_name: str = ""
    axioms: List[str] = field(default_factory=list)
    fp_contract: str = ""
    hw_contract: str = ""
    error: str = ""
    lean_source: str = ""
    scope: str = "src_to_target"  # "src_to_target" | "v1_genome_to_target" | "v2_genome_to_target" | "src_to_target_exec"
    genome_decode_verified: bool = False
    exec_simulation_verified: bool = False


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
    """Exact, lossless float -> Lean `RatLit` (`⟨num, den⟩`) with ZERO denominator truncation."""
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float literal cannot be certified as RatLit: {v!r}")
    if prefer_512:
        n512 = round(fv * 512.0)
        # Exact IEEE-754 equality only (512 = 2^9 is exact; ZERO epsilon tolerance!).
        if fv == (n512 / 512.0):
            return f"⟨{_lean_int(n512)}, 512⟩"
    # Python's shortest-round-trip `repr(fv)` is an exact 1-to-1 bijection over all
    # finite IEEE-754 FP64 values (preserving 1e-8, 2e-8, 1e-30, subnormals, etc. losslessly).
    fr = Fraction(repr(fv))
    return f"⟨{_lean_int(fr.numerator)}, {fr.denominator}⟩"


def _float_to_u32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _dtype_to_lean(dt: str) -> str:
    m = {
        "f32": "DType.f32",
        "f16": "DType.f16",
        "bf16": "DType.bf16",
        "f8e4m3": "DType.f8e4m3",
        "f8e5m2": "DType.f8e5m2",
        "i8": "DType.i8",
        "u8": "DType.u8",
        "i4x2": "DType.i4x2",
        "i32": "DType.i32",
        "u32": "DType.u32",
        "u64": "DType.u64",
        "bool": "DType.bool",
    }
    if dt not in m:
        raise ValueError(f"Unsupported DType in strict_v1 (fail-closed): {dt!r}")
    return m[dt]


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
        "load_f8e4m3": "PrecisionTag.loadF8E4M3",
        "load_f8e5m2": "PrecisionTag.loadF8E5M2",
        "load_i8": "PrecisionTag.loadI8",
        "load_u8": "PrecisionTag.loadU8",
        "load_i4": "PrecisionTag.loadI4",
        "store_f8e4m3": "PrecisionTag.storeF8E4M3",
        "store_f8e5m2": "PrecisionTag.storeF8E5M2",
        "store_i8": "PrecisionTag.storeI8",
        "store_u8": "PrecisionTag.storeU8",
        "store_i4": "PrecisionTag.storeI4",
        "cast_f8e4m3": "PrecisionTag.castF8E4M3",
        "cast_f8e5m2": "PrecisionTag.castF8E5M2",
        "cast_i8": "PrecisionTag.castI8",
        "cast_u8": "PrecisionTag.castU8",
        "tc_mma_i8": "PrecisionTag.tcMmaI8",
        "tc_mma_f8e4m3": "PrecisionTag.tcMmaF8E4M3",
        "tc_mma_f8e5m2": "PrecisionTag.tcMmaF8E5M2",
        "dequant_op": "PrecisionTag.dequantOp",
        "mx_block_scale": "PrecisionTag.mxBlockScale",
        "atomic_f32_add": "PrecisionTag.atomicF32Add",
        "dot_mixed_f16": "PrecisionTag.dotMixedF16",
        "dot_mixed_bf16": "PrecisionTag.dotMixedBF16",
        "fp32_reassoc": "PrecisionTag.fp32Reassoc",
    }
    if tag in m:
        return m[tag]
    if "f8e4m3" in tag:
        return "PrecisionTag.castF8E4M3"
    if "f8e5m2" in tag:
        return "PrecisionTag.castF8E5M2"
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
        "cuda_sm70": "HWContract.cudaDefault",
        "cuda_sm75": "HWContract.cudaDefault",
        "cuda_volta": "HWContract.cudaDefault",
        "cuda_turing": "HWContract.cudaDefault",
        "cuda_ampere": "HWContract.cudaAmpere",
        "cuda_sm86": "HWContract.cudaAmpere",
        "cuda_sm89": "HWContract.cudaAmpere",
        "cuda_ada": "HWContract.cudaAmpere",
        "cuda_a100": "HWContract.cudaA100",
        "cuda_sm80": "HWContract.cudaA100",
        "cuda_sm90": "HWContract.cudaA100",
        "cuda_hopper": "HWContract.cudaA100",
        "cuda_sm100": "HWContract.cudaA100",
        "cuda_blackwell": "HWContract.cudaA100",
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


def _kir_uses_low_prec_ops(stmts: Sequence[kir_mod.KStmt]) -> bool:
    _LP_UN = {"f8e4m3", "f8e5m2", "f8e4m3_u32", "f8e5m2_u32", "i8", "u8", "e8m0_scale", "unpack_i4_lo", "unpack_i4_hi"}
    _LP_BIN = {"quant_f8e4m3", "quant_f8e5m2", "dequant", "pack_i4x2"}
    _LP_DT = {"f8e4m3", "f8e5m2", "i8", "u8", "i4x2"}

    def _ex(e: Optional[kir_mod.KExpr]) -> bool:
        if e is None:
            return False
        if isinstance(e, kir_mod.KUnOp):
            return (e.op in _LP_UN) or _ex(e.arg)
        if isinstance(e, kir_mod.KBinOp):
            return (e.op in _LP_BIN) or _ex(e.lhs) or _ex(e.rhs)
        if isinstance(e, kir_mod.KFma):
            return _ex(e.a) or _ex(e.b) or _ex(e.c)
        if isinstance(e, kir_mod.KSelect):
            return _ex(e.cond) or _ex(e.true_val) or _ex(e.false_val)
        if isinstance(e, kir_mod.KLetExpr):
            return _kir_uses_low_prec_ops(e.stmts) or _ex(e.result)
        if isinstance(e, kir_mod.KLoadGmem):
            return (e.dtype in _LP_DT) or _ex(e.offset_u64)
        return False

    for st in stmts:
        if isinstance(st, kir_mod.KDeclScalar) and _ex(st.init):
            return True
        if isinstance(st, kir_mod.KAssign) and (_ex(st.lhs) or _ex(st.rhs)):
            return True
        if isinstance(st, kir_mod.KStoreGmem) and (st.dtype in _LP_DT or _ex(st.val)):
            return True
        if isinstance(st, kir_mod.KTcMmaGrid) and (st.dtype in _LP_DT or (st.dtype_b in _LP_DT)):
            return True
        if isinstance(st, kir_mod.KLoop) and _kir_uses_low_prec_ops(st.body):
            return True
        if isinstance(st, kir_mod.KIf) and (
            _kir_uses_low_prec_ops(st.then_body) or _kir_uses_low_prec_ops(st.else_body)
        ):
            return True
    return False


def _fp_contract_to_lean(fp_contract: str, km: Optional[kir_mod.KernelModule] = None) -> Tuple[str, str]:
    fc = (fp_contract or "auto").lower()
    if fc == "auto" and km is not None:
        # Infer minimal honest contract from declared tensor dtypes / atomics / schedule fast_math
        dtypes = {p.dtype for p in (km.program.inputs + km.program.outputs + km.program.states)}
        has_sub8 = bool(dtypes & {"f8e4m3", "f8e5m2", "i8", "u8", "i4x2"}) or _kir_uses_low_prec_ops(km.body)
        has_lowp = bool(dtypes & {"f16", "bf16"})
        has_fast = bool(km.sched_dict.get("fast_math", False)) or any(
            k.endswith(".math_mode") and v == "fast" for k, v in km.sched_dict.items()
        )
        has_atomic = bool(km.launch.uses_atomic) or _kir_has_atomic_store(km.body)
        if has_sub8:
            c = "FPContract.lowPrecFastMath" if has_fast else "FPContract.lowPrecStandard"
            return c, c
        if has_fast:
            return "FPContract.fastMathStandard", "FPContract.fastMathStandard"
        if has_lowp or has_atomic:
            return "FPContract.mixedStandard", "FPContract.mixedStandard"
        return "FPContract.ieeeStandard", "FPContract.ieeeStandard"
    m = {
        "exact": "FPContract.strictExact",
        "strict_exact": "FPContract.strictExact",
        "ieee": "FPContract.ieeeStandard",
        "ieee_standard": "FPContract.ieeeStandard",
        "ieee_fma": "FPContract.ieeeStandard",
        "mixed": "FPContract.mixedStandard",
        "mixed_standard": "FPContract.mixedStandard",
        "mixed_bf16": "FPContract.mixedStandard",
        "mixed_f16": "FPContract.mixedStandard",
        "fast": "FPContract.fastMathStandard",
        "fast_math": "FPContract.fastMathStandard",
        "fast_math_standard": "FPContract.fastMathStandard",
        "low_prec": "FPContract.lowPrecStandard",
        "low_prec_standard": "FPContract.lowPrecStandard",
        "low_prec_fast": "FPContract.lowPrecFastMath",
        "low_prec_fast_math": "FPContract.lowPrecFastMath",
    }
    if fc not in m:
        raise ValueError(
            f"Unrecognized fp_contract {fp_contract!r}; expected 'auto' or one of {sorted(m.keys())}"
        )
    val = m[fc]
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
    if ms == "Entropy":
        return "MonoidKind.entropy"
    if ms == "Welford":
        return "MonoidKind.welford"
    if ms == "ArgMin":
        return "MonoidKind.argMin"
    if ms == "ArgMax":
        return "MonoidKind.argMax"
    if ms.replace(" ", "") == "Product(OnlineLSE,Sum)":
        return "MonoidKind.productLSESum"
    if ms.startswith("Product(") and ms.endswith(")"):
        inner = ms[len("Product("):-1]
        parts = [p.strip() for p in _split_top_level_args(inner) if p.strip()]
        if len(parts) >= 2:
            return f"(MonoidKind.product {_lean_list([_monoid_str_to_lean(p) for p in parts])})"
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
        "quant_f8e4m3": "BinOp.quantF8E4M3", "quant_f8e5m2": "BinOp.quantF8E5M2",
        "dequant": "BinOp.dequant", "pack_i4x2": "BinOp.packI4x2",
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
        "f8e4m3": "UnOp.toF8E4M3", "f8e5m2": "UnOp.toF8E5M2",
        "i8": "UnOp.toI8", "u8": "UnOp.toU8",
        "e8m0_scale": "UnOp.e8m0Scale",
        "unpack_i4_lo": "UnOp.unpackI4Lo", "unpack_i4_hi": "UnOp.unpackI4Hi",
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
        binds_s: List[str] = []
        for s in e.stmts:
            if not isinstance(s, ast.LetStmt) or len(s.targets) != 1:
                raise ValueError(f"Unsupported stmt inside ML LetExpr in strict_v1: {type(s).__name__}")
            binds_s.append(f"({_lean_str(s.targets[0])}, {_ml_expr_to_lean(s.rhs, dim_syms, tensor_shapes)})")
        return f"(SrcMLExpr.letExpr {_lean_list(binds_s)} {_ml_expr_to_lean(e.result, dim_syms, tensor_shapes)})"
    if isinstance(e, ast.ContractSp24Expr):
        raise ValueError("Unsupported v0.5.2 ContractSp24Expr (`contract_sp24`) in strict_v1 (fail-closed)")
    if isinstance(e, ast.BlockScaleExpr):
        raise ValueError("Unsupported v0.5.2 BlockScaleExpr (`block_scale`) in strict_v1 (fail-closed)")
    if isinstance(e, ast.SliceRange):
        raise ValueError("Unsupported v0.5.2 SliceRange in strict_v1 (fail-closed)")
    if isinstance(e, ast.ContractExpr):
        l = e.lhs
        r = e.rhs
        if not isinstance(l, ast.IndexExpr) or not isinstance(r, ast.IndexExpr):
            raise ValueError(
                f"Unsupported v0.5.2 contraction operand view ({type(l).__name__}, {type(r).__name__}) "
                f"in strict_v1 (fail-closed)"
            )
        if any(
            isinstance(ix, ast.SliceRange) or ast._is_k_gather_slice(ix)
            for ix in list(l.indices) + list(r.indices)
        ):
            raise ValueError(
                "Unsupported v0.5.2 sub-K SliceRange or k_gather contraction in strict_v1 (fail-closed)"
            )
        l_k_axis = next((i for i, ix in enumerate(l.indices) if ix is None), len(l.indices) - 1)
        r_k_axis = next((i for i, ix in enumerate(r.indices) if ix is None), len(r.indices) - 1)
        if l_k_axis == len(l.indices) - 1:
            l_idxs = _lean_list([_ml_expr_to_lean(ix, dim_syms, tensor_shapes) for ix in l.indices if ix is not None])
        else:
            l_idxs = _lean_list([
                "SrcMLExpr.absent" if ix is None else _ml_expr_to_lean(ix, dim_syms, tensor_shapes)
                for ix in l.indices
            ])
        if r_k_axis == len(r.indices) - 1:
            r_idxs = _lean_list([_ml_expr_to_lean(ix, dim_syms, tensor_shapes) for ix in r.indices if ix is not None])
        else:
            r_idxs = _lean_list([
                "SrcMLExpr.absent" if ix is None else _ml_expr_to_lean(ix, dim_syms, tensor_shapes)
                for ix in r.indices
            ])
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
        idxs = _lean_list([f"(some {_ml_expr_to_lean(ix, dim_syms, tensor_shapes)})" for ix in e.indices])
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
        iv_l, bv_l, ixv_l = set(int_vars), set(bool_vars), dict(idx_vars)
        binds_s: List[str] = []
        for s in e.stmts:
            if not isinstance(s, ast.LetStmt) or len(s.targets) != 1:
                raise ValueError(f"Unsupported stmt inside Alg LetExpr in strict_v1: {type(s).__name__}")
            nm = s.targets[0]
            kind = _alg_infer_expr_kind(s.rhs, iv_l, bv_l, ixv_l, dim_syms)
            rhs_s = _alg_expr_to_lean(
                s.rhs, iv_l, bv_l, ixv_l, dim_syms, tensor_shapes, prefer_512,
                expect_int=(kind == "int"), expect_idx=(kind == "idx"),
            )
            if kind == "bool":
                bv_l.add(nm)
                dt_s = "DType.bool"
            elif kind == "int":
                iv_l.add(nm)
                dt_s = "DType.i32"
            elif kind == "idx":
                ixv_l[nm] = "P"
                dt_s = "DType.i32"
            else:
                dt_s = "DType.f32"
            binds_s.append(f"({_lean_str(nm)}, {dt_s}, {rhs_s})")
        res_s = _alg_expr_to_lean(
            e.result, iv_l, bv_l, ixv_l, dim_syms, tensor_shapes, prefer_512,
            expect_int=expect_int, expect_idx=expect_idx,
        )
        return f"(AlgExpr.letExpr {_lean_list(binds_s)} {res_s})"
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


def _kexpr_to_lean(e: kir_mod.KExpr, prefer_512: bool = False, ptr_dtypes: Optional[Dict[str, str]] = None) -> str:
    if isinstance(e, kir_mod.KLit):
        if e.dtype == "bool":
            return f"(KExpr.litB {'true' if e.value else 'false'})"
        if e.dtype in ("i32", "u64", "int") or (isinstance(e.value, int) and not isinstance(e.value, bool)):
            return f"(KExpr.litI {_lean_int(int(e.value))})"
        return f"(KExpr.litF {_float_to_ratlit(float(e.value), prefer_512=prefer_512)})"
    if isinstance(e, kir_mod.KVar):
        return f"(KExpr.var {_lean_str(e.name)})"
    if isinstance(e, kir_mod.KArrayRef):
        idxs = _lean_list([_kexpr_to_lean(ix, prefer_512, ptr_dtypes) for ix in e.indices])
        return f"(KExpr.arrayRef {_lean_str(e.name)} {idxs})"
    if isinstance(e, kir_mod.KUnOp):
        return (
            f"(KExpr.unop {_lean_str(e.op)} {_kexpr_to_lean(e.arg, prefer_512, ptr_dtypes)} "
            f"{_precision_tag_to_lean(e.precision_tag)})"
        )
    if isinstance(e, kir_mod.KBinOp):
        return (
            f"(KExpr.binop {_lean_str(e.op)} {_kexpr_to_lean(e.lhs, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(e.rhs, prefer_512, ptr_dtypes)} {_precision_tag_to_lean(e.precision_tag)})"
        )
    if isinstance(e, kir_mod.KFma):
        return (
            f"(KExpr.fma {_kexpr_to_lean(e.a, prefer_512, ptr_dtypes)} {_kexpr_to_lean(e.b, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(e.c, prefer_512, ptr_dtypes)} {_precision_tag_to_lean(e.precision_tag)})"
        )
    if isinstance(e, kir_mod.KSelect):
        return (
            f"(KExpr.select {_kexpr_to_lean(e.cond, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(e.true_val, prefer_512, ptr_dtypes)} {_kexpr_to_lean(e.false_val, prefer_512, ptr_dtypes)})"
        )
    if isinstance(e, kir_mod.KLetExpr):
        binds_s: List[str] = []
        for s in e.stmts:
            if not isinstance(s, kir_mod.KDeclScalar) or s.init is None:
                raise ValueError(f"Unsupported stmt inside KLetExpr in strict_v1: {type(s).__name__}")
            binds_s.append(
                f"({_lean_str(s.name)}, {_dtype_to_lean(s.dtype)}, {_kexpr_to_lean(s.init, prefer_512, ptr_dtypes)})"
            )
        return (
            f"(KExpr.letExpr {_dtype_to_lean(e.dtype)} {_lean_list(binds_s)} "
            f"{_kexpr_to_lean(e.result, prefer_512, ptr_dtypes)})"
        )
    if isinstance(e, kir_mod.KLoadGmem):
        is_raw = e.dtype in ("u16_raw", "u16x2_raw", "u8_raw", "u8x4_raw")
        use_i32 = bool(getattr(e, "use_i32_offset", False))
        if is_raw or use_i32:
            raw_mode = e.dtype if is_raw else ""
            if is_raw:
                eff_dt = (ptr_dtypes or {}).get(e.tensor, "u32")
            else:
                eff_dt = e.dtype
            return (
                f"(KExpr.loadGmemRaw {_lean_str(e.tensor)} {_kexpr_to_lean(e.offset_u64, prefer_512, ptr_dtypes)} "
                f"{_lean_str(raw_mode)} {_dtype_to_lean(eff_dt)} {'true' if use_i32 else 'false'})"
            )
        return (
            f"(KExpr.loadGmem {_lean_str(e.tensor)} {_kexpr_to_lean(e.offset_u64, prefer_512, ptr_dtypes)} "
            f"{_dtype_to_lean(e.dtype)} {e.vec_width} {e.lane_idx})"
        )
    if isinstance(e, kir_mod.KLoadSmem):
        slot = _lean_opt(None if e.slot_expr is None else _kexpr_to_lean(e.slot_expr, prefer_512, ptr_dtypes))
        return (
            f"(KExpr.loadSmem {_lean_str(e.buf_name)} {slot} "
            f"{_kexpr_to_lean(e.idx_expr, prefer_512, ptr_dtypes)} {_kswizzle_to_lean(e.swizzle)} {e.width_bytes} "
            f"{_dtype_to_lean(e.dtype)})"
        )
    if isinstance(e, kir_mod.KSafeIdx):
        sm = "SafeIdxOp.clampIdx" if e.op == "clamp_idx" else "SafeIdxOp.wrapIdx"
        return (
            f"(KExpr.safeIdx {sm} {_kexpr_to_lean(e.expr, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(e.bound_expr, prefer_512, ptr_dtypes)})"
        )
    if isinstance(e, kir_mod.KRand):
        rm = {"rand_u01": "RandOp.randU01", "rand_norm": "RandOp.randNorm", "rand_idx": "RandOp.randIdx"}[e.op]
        be = _lean_opt(None if e.bound_expr is None else _kexpr_to_lean(e.bound_expr, prefer_512, ptr_dtypes))
        return (
            f"(KExpr.rand {rm} {_kexpr_to_lean(e.seed, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(e.stream, prefer_512, ptr_dtypes)} {_kexpr_to_lean(e.step, prefer_512, ptr_dtypes)} {be})"
        )
    if isinstance(e, kir_mod.KPopOp):
        pm = {
            "argmin": "PopOp.argmin", "argmax": "PopOp.argmax",
            "rank_of": "PopOp.rankOf", "mean": "PopOp.reduceMean",
            "reduce_mean": "PopOp.reduceMean", "reduce_sum": "PopOp.reduceSum",
            "min": "PopOp.reduceMin", "reduce_min": "PopOp.reduceMin",
            "max": "PopOp.reduceMax", "reduce_max": "PopOp.reduceMax",
        }[e.op]
        ae = _lean_opt(None if e.arg_expr is None else _kexpr_to_lean(e.arg_expr, prefer_512, ptr_dtypes))
        return (
            f"(KExpr.popOp {pm} {_lean_str(e.tensor)} "
            f"{_kexpr_to_lean(e.length_expr, prefer_512, ptr_dtypes)} {ae})"
        )
    if isinstance(e, kir_mod.KOracleCall):
        return (
            f"(KExpr.oracleCall {_lean_str(e.oracle)} {_lean_str(e.tensor)} "
            f"{_kexpr_to_lean(e.base_offset_u64, prefer_512, ptr_dtypes)} {_kexpr_to_lean(e.vec_len_expr, prefer_512, ptr_dtypes)} "
            f"{_dtype_to_lean(e.dtype)})"
        )
    raise ValueError(f"Unsupported KExpr in strict_v1: {type(e).__name__}")


def _uniformity_to_lean(u: str) -> str:
    if u == "ctaUniform":
        return "Bean.Uniformity.ctaUniform"
    if u == "warpUniform":
        return "Bean.Uniformity.warpUniform"
    return "Bean.Uniformity.laneVarying"


def _kstmt_to_lean(st: kir_mod.KStmt, prefer_512: bool = False, ptr_dtypes: Optional[Dict[str, str]] = None) -> str:
    if ptr_dtypes is None:
        ptr_dtypes = {}
    if isinstance(st, kir_mod.KDeclScalar):
        p512 = prefer_512 and isinstance(st.init, kir_mod.KLit) and st.dtype == "f32"
        init_s = _lean_opt(None if st.init is None else _kexpr_to_lean(st.init, p512, ptr_dtypes))
        return f"(KStmt.declScalar {_lean_str(st.name)} {_dtype_to_lean(st.dtype)} {init_s})"
    if isinstance(st, kir_mod.KDeclPtr):
        ptr_dtypes[st.name] = st.dtype
        return (
            f"(KStmt.declPtr {_lean_str(st.name)} {_lean_str(st.base_tensor)} "
            f"{_kexpr_to_lean(st.offset_u64, False, ptr_dtypes)} {_dtype_to_lean(st.dtype)} "
            f"{'true' if st.is_const else 'false'})"
        )
    if isinstance(st, kir_mod.KDeclArray):
        dims = _lean_list([str(int(d)) for d in st.dims])
        init_s = _lean_opt(None if st.init_val is None else _kexpr_to_lean(st.init_val, prefer_512, ptr_dtypes))
        return f"(KStmt.declArray {_lean_str(st.name)} {_dtype_to_lean(st.dtype)} {dims} {init_s})"
    if isinstance(st, kir_mod.KDeclSmem):
        alias0 = "true" if getattr(st, "alias_offset_zero", False) else "false"
        return (
            f"(KStmt.declSmem {_lean_str(st.name)} {_dtype_to_lean(st.dtype)} "
            f"{st.elems_per_stage} {st.stages} {_kswizzle_to_lean(st.swizzle)} "
            f"{'true' if st.dynamic else 'false'} {alias0})"
        )
    if isinstance(st, kir_mod.KAssign):
        return f"(KStmt.assign {_kexpr_to_lean(st.lhs, prefer_512, ptr_dtypes)} {_kexpr_to_lean(st.rhs, prefer_512, ptr_dtypes)})"
    if isinstance(st, kir_mod.KStoreGmem):
        use_i32 = bool(getattr(st, "use_i32_offset", False))
        ctor = "KStmt.storeGmemPtr" if use_i32 else "KStmt.storeGmem"
        return (
            f"({ctor} {_lean_str(st.tensor)} {_kexpr_to_lean(st.offset_u64, False, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.val, False, ptr_dtypes)} {_dtype_to_lean(st.dtype)} "
            f"{'true' if st.is_atomic else 'false'} {st.vec_width} {_kownership_to_lean(st.ownership)})"
        )
    if isinstance(st, kir_mod.KVecLoadPack):
        dsts = _lean_list([_lean_str(d) for d in st.dst_vars])
        return (
            f"(KStmt.vecLoadPack {_lean_str(st.tensor)} {_kexpr_to_lean(st.base_offset_u64, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.vec_idx, prefer_512, ptr_dtypes)} {st.vec_width} {dsts} {_dtype_to_lean(st.dtype)})"
        )
    if isinstance(st, kir_mod.KVecStorePack):
        vals = _lean_list([_kexpr_to_lean(v, prefer_512, ptr_dtypes) for v in st.vals])
        use_i32 = bool(getattr(st, "use_i32_offset", False))
        return (
            f"(KStmt.vecStorePack {_lean_str(st.tensor)} {_kexpr_to_lean(st.base_offset_u64, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.vec_idx, prefer_512, ptr_dtypes)} {st.vec_width} {vals} {_kownership_to_lean(st.ownership)} "
            f"{_dtype_to_lean(st.dtype)} {'true' if use_i32 else 'false'})"
        )
    if isinstance(st, kir_mod.KStoreSmem):
        slot = _lean_opt(None if st.slot_expr is None else _kexpr_to_lean(st.slot_expr, prefer_512, ptr_dtypes))
        return (
            f"(KStmt.storeSmem {_lean_str(st.buf_name)} {slot} "
            f"{_kexpr_to_lean(st.idx_expr, prefer_512, ptr_dtypes)} {_kexpr_to_lean(st.val, prefer_512, ptr_dtypes)} "
            f"{_kswizzle_to_lean(st.swizzle)} {st.coop_threads} {st.coop_elems} {_dtype_to_lean(st.dtype)})"
        )
    if isinstance(st, kir_mod.KAsyncCopyG2S):
        slot = _lean_opt(None if st.slot_expr is None else _kexpr_to_lean(st.slot_expr, prefer_512, ptr_dtypes))
        ag = _lean_opt(_lean_str(st.aligned_guard) if st.aligned_guard else None)
        unpred = bool(getattr(st, "unpredicated", False))
        use_i32 = bool(getattr(st, "use_i32_offset", False))
        col_pred = bool(getattr(st, "col_predicated", False))
        return (
            f"(KStmt.asyncCopyG2S {_lean_str(st.buf_name)} {slot} "
            f"{_kexpr_to_lean(st.row_expr, prefer_512, ptr_dtypes)} {_kexpr_to_lean(st.vec_col_expr, prefer_512, ptr_dtypes)} "
            f"{_lean_str(st.gmem_tensor)} {_kexpr_to_lean(st.gmem_offset_u64, False, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.row_valid, False, ptr_dtypes)} {_kexpr_to_lean(st.col_base_expr, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.col_bound_expr, prefer_512, ptr_dtypes)} {_dtype_to_lean(st.dtype)} "
            f"{st.row_stride_elems} {st.swz_mask} {ag} {st.coop_threads} {st.coop_elems} "
            f"{'true' if unpred else 'false'} {'true' if use_i32 else 'false'} {'true' if col_pred else 'false'})"
        )
    if isinstance(st, kir_mod.KAsyncCommit):
        return "KStmt.asyncCommit"
    if isinstance(st, kir_mod.KAsyncWait):
        return f"(KStmt.asyncWait {int(st.wait_groups)})"
    if isinstance(st, kir_mod.KLoop):
        body = _lean_list([_kstmt_to_lean(s, prefer_512, ptr_dtypes) for s in st.body])
        fm = _lean_opt(None if st.fold_monoid is None else _monoid_str_to_lean(st.fold_monoid))
        fc = _lean_opt(None if st.fold_chunk_size is None else str(int(st.fold_chunk_size)))
        dk = _lean_opt(None if st.dot_k_chunk is None else str(int(st.dot_k_chunk)))
        unroll_nat = 1 if int(st.unroll) < 0 else int(st.unroll)
        return (
            f"(KStmt.loop {_lean_str(st.var)} {_kexpr_to_lean(st.start, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.end, prefer_512, ptr_dtypes)} {_kexpr_to_lean(st.step, prefer_512, ptr_dtypes)} "
            f"{body} {unroll_nat} {'true' if st.is_omp else 'false'} {fm} {fc} {dk})"
        )
    if isinstance(st, kir_mod.KIf):
        tb = _lean_list([_kstmt_to_lean(s, prefer_512, ptr_dtypes) for s in st.then_body])
        eb = _lean_list([_kstmt_to_lean(s, prefer_512, ptr_dtypes) for s in st.else_body])
        return (
            f"(KStmt.ifStmt {_kexpr_to_lean(st.cond, False, ptr_dtypes)} "
            f"{_uniformity_to_lean(st.uniformity)} {tb} {eb})"
        )
    if isinstance(st, kir_mod.KEarlyReturn):
        return (
            f"(KStmt.earlyReturn {_kexpr_to_lean(st.cond, prefer_512, ptr_dtypes)} "
            f"{_uniformity_to_lean(st.uniformity)})"
        )
    if isinstance(st, kir_mod.KCtaBarrier):
        return "KStmt.ctaBarrier"
    if isinstance(st, kir_mod.KCtaAny):
        raise ValueError("Unsupported v0.5.2 KCtaAny (CTA-uniform ballot tile skip) in strict_v1 (fail-closed)")
    if isinstance(st, kir_mod.KMonoidInit):
        sv = _lean_list([_kexpr_to_lean(v, prefer_512, ptr_dtypes) for v in st.state_vars])
        return f"(KStmt.monoidInit {_kmonoid_to_lean(st.monoid)} {sv})"
    if isinstance(st, kir_mod.KMonoidCombine):
        dv = _lean_list([_kexpr_to_lean(v, prefer_512, ptr_dtypes) for v in st.dst_vars])
        sv = _lean_list([_kexpr_to_lean(v, prefer_512, ptr_dtypes) for v in st.src_vars])
        return (
            f"(KStmt.monoidCombine {_kmonoid_to_lean(st.monoid)} {dv} {sv} "
            f"{'true' if st.fast_math else 'false'})"
        )
    if isinstance(st, kir_mod.KWarpReduce):
        sv = _lean_list([_kexpr_to_lean(v, prefer_512, ptr_dtypes) for v in st.state_vars])
        sub_w = int(getattr(st, "subwarp_width", 0) or 0)
        return (
            f"(KStmt.warpReduce {_kmonoid_to_lean(st.monoid)} {sv} {st.active_mask} "
            f"{'true' if st.fast_math else 'false'} {st.warp_size} {sub_w})"
        )
    if isinstance(st, kir_mod.KBlockReduce):
        sv = _lean_list([_kexpr_to_lean(v, prefer_512, ptr_dtypes) for v in st.state_vars])
        return (
            f"(KStmt.blockReduce {_kmonoid_to_lean(st.monoid)} {sv} {_lean_str(st.smem_buf)} "
            f"{st.blk_size} {_lean_str(st.reduce_mode)} {'true' if st.fast_math else 'false'} {st.warp_size})"
        )
    if isinstance(st, kir_mod.KAvx2DotAccum):
        return (
            f"(KStmt.avx2DotAccum {_kexpr_to_lean(st.acc_var, prefer_512, ptr_dtypes)} "
            f"{_lean_str(st.lhs_tensor)} {_kexpr_to_lean(st.lhs_offset_u64, prefer_512, ptr_dtypes)} "
            f"{_lean_str(st.rhs_tensor)} {_kexpr_to_lean(st.rhs_offset_u64, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.k_len, prefer_512, ptr_dtypes)} {st.simd_width} "
            f"{_dtype_to_lean(st.lhs_dtype)} {_dtype_to_lean(st.rhs_dtype)})"
        )
    if isinstance(st, kir_mod.KTcMmaTile):
        accs = _lean_list([_lean_str(a) for a in st.acc_vars])
        return (
            f"(KStmt.tcMmaTile {accs} {_lean_str(st.smem_a)} {_lean_str(st.smem_b)} "
            f"{_dtype_to_lean(st.dtype)} {st.bk} {_kexpr_to_lean(st.warp_m_off, prefer_512, ptr_dtypes)} "
            f"{_kexpr_to_lean(st.warp_n_off, prefer_512, ptr_dtypes)} {st.warp_size})"
        )
    if isinstance(st, kir_mod.KTcMmaGrid):
        if bool(getattr(st, "is_sp24", False)):
            raise ValueError("Unsupported v0.5.2 KTcMmaGrid is_sp24=True in strict_v1 (fail-closed)")
        if bool(getattr(st, "trans_a", False)):
            raise ValueError("Unsupported KTcMmaGrid trans_a=True in strict_v1 (fail-closed)")
        sl_a = _lean_opt(None if st.slot_a is None else _kexpr_to_lean(st.slot_a, prefer_512, ptr_dtypes))
        sl_b = _lean_opt(None if st.slot_b is None else _kexpr_to_lean(st.slot_b, prefer_512, ptr_dtypes))
        dt_b = _lean_opt(None if not getattr(st, "dtype_b", "") else _dtype_to_lean(st.dtype_b))
        reg_a = getattr(st, "reg_a_array", "") or ""
        trans_b = bool(getattr(st, "trans_b", False))
        use_x4_pp = bool(getattr(st, "use_ldmatrix_x4_pingpong", False))
        reg_a_f32 = getattr(st, "reg_a_from_f32_acc", None) or ""
        extra_b_items = []
        for ex_acc, ex_sb, ex_swz, ex_tr, ex_dt in (getattr(st, "extra_acc_smem_b", ()) or ()):
            ex_dt_l = _lean_opt(None if not ex_dt else _dtype_to_lean(ex_dt))
            extra_b_items.append(
                f"({_lean_str(ex_acc)}, {_lean_str(ex_sb)}, {int(ex_swz)}, {'true' if ex_tr else 'false'}, {ex_dt_l})"
            )
        extra_b_l = _lean_list(extra_b_items)
        return (
            f"(KStmt.tcMmaGrid {_lean_str(st.acc_array)} {_lean_str(st.smem_a)} {_lean_str(st.smem_b)} "
            f"{_dtype_to_lean(st.dtype)} {_dtype_to_lean(st.smem_dtype)} "
            f"{st.bm} {st.bn} {st.bk} {st.wm_tiles} {st.wn_tiles} "
            f"{_kexpr_to_lean(st.warp_m_off, prefer_512, ptr_dtypes)} {_kexpr_to_lean(st.warp_n_off, prefer_512, ptr_dtypes)} "
            f"{sl_a} {sl_b} {st.mma_m} {st.mma_n} {st.mma_k} {st.swz_mask_a} {st.swz_mask_b} "
            f"{'true' if st.use_ldmatrix else 'false'} {_lean_str(st.frag_reuse)} "
            f"{st.unroll_k} {st.warp_size} {st.warps_m} {st.warps_n} "
            f"{_lean_str(reg_a)} {'true' if trans_b else 'false'} {dt_b} "
            f"{'true' if use_x4_pp else 'false'} {_lean_str(reg_a_f32)} {extra_b_l})"
        )
    raise ValueError(f"Unsupported KStmt in strict_v1: {type(st).__name__}")


def serialize_kprogram(km: kir_mod.KernelModule, hw_target: Optional[str] = None, prefer_512: bool = False) -> str:
    """Serialize verbatim executable `KernelModule` to Lean `KProgram`.
    Explicitly ignores `km.output_ast_exprs` (ZERO self-attesting metadata!)."""
    arch_str = _target_arch_to_lean(hw_target or km.launch.target)
    bx, by, bz = km.launch.block_dims
    at_outs = _lean_list([_lean_str(a) for a in km.launch.atomic_outputs])
    grid_x_expr = str(km.launch.grid_expr[0]) if len(km.launch.grid_expr) >= 1 else "1"
    grid_y_expr = str(km.launch.grid_expr[1]) if len(km.launch.grid_expr) >= 2 else "1"
    grid_z_expr = str(km.launch.grid_expr[2]) if len(km.launch.grid_expr) >= 3 else "1"
    launch = (
        f"{{ target := {arch_str}, blockX := {bx}, blockY := {by}, blockZ := {bz}, "
        f"dynamicSmemBytes := {km.launch.dynamic_smem_bytes}, "
        f"threadsPerCta := {km.launch.threads_per_cta}, "
        f"usesAtomic := {'true' if km.launch.uses_atomic else 'false'}, "
        f"atomicOutputs := {at_outs}, warpSize := {km.launch.warp_size}, "
        f"gridXExpr := {_lean_str(grid_x_expr)}, gridYExpr := {_lean_str(grid_y_expr)}, "
        f"gridZExpr := {_lean_str(grid_z_expr)} }}"
    )
    ins = _lean_list([_param_to_lean(p) for p in km.program.inputs])
    sts = _lean_list([_param_to_lean(p) for p in km.program.states])
    outs = _lean_list([_param_to_lean(p) for p in km.program.outputs])
    dims = _lean_list([_lean_str(d) for d in km.dim_args])
    ptr_dtypes: Dict[str, str] = {}
    body = _lean_list([_kstmt_to_lean(s, prefer_512, ptr_dtypes) for s in km.body])
    assumes_list = _lean_list([
        f"{{ dim := {_lean_str(d_a)}, op := {_lean_str(op_a)}, value := {int(v_a)} }}"
        for d_a, op_a, v_a in getattr(km, "assumptions", ())
    ])
    return (
        f"{{ name := {_lean_str(km.name)}, inputs := {ins}, states := {sts}, "
        f"outputs := {outs}, dimArgs := {dims}, launch := {launch}, body := {body}, "
        f"assumptions := {assumes_list} }}"
    )


# ---------------------------------------------------------------------------
# 4b. Serialize Raw `.gbean` v2 Genome (`GBeanFile`) -> Lean `V2Genome`
# ---------------------------------------------------------------------------

def serialize_v2_genome(gf: Any) -> str:
    """Serialize a `.gbean` v2 `GBeanFile` verbatim into Lean `Bean.Verified.V2Genome`."""
    from bean_gbean_v2 import (
        CANONICAL_V2_BANKS, DEFAULT_V2_F_CONSTS, DEFAULT_V2_I_CONSTS, ISADictionary,
    )
    if getattr(gf, "version", 1) != 2:
        raise ValueError(f"serialize_v2_genome requires version 2 GBeanFile, got v{getattr(gf, 'version', None)}")
    ins = _lean_list([_param_to_lean(p) for p in gf.inputs])
    outs = _lean_list([_param_to_lean(p) for p in gf.outputs])
    sts = _lean_list([_param_to_lean(p) for p in getattr(gf, "states", [])])
    orcs = _lean_list([
        f"({_lean_str(o.name)}, {_lean_str(str(o.arg_dim))})"
        for o in getattr(gf, "oracles", [])
    ])
    isa_d = gf.isa_dict if gf.isa_dict is not None else ISADictionary.full_universal()
    entries_s = _lean_list([
        f"{{ localId := {int(e.local_id)}, opName := {_lean_str(e.op_name)}, active := {'true' if e.active else 'false'} }}"
        for e in isa_d.entries.values()
    ])
    tombs_s = _lean_list([str(int(t)) for t in sorted(getattr(isa_d, "tombstones", set()))])
    dict_s = f"{{ entries := {entries_s}, tombstones := {tombs_s} }}"
    cp = gf.const_pool if gf.const_pool is not None else list(DEFAULT_V2_F_CONSTS)
    icp = gf.int_const_pool if gf.int_const_pool is not None else list(DEFAULT_V2_I_CONSTS)
    cp_s = _lean_list([_float_to_ratlit(float(v)) for v in cp])
    icp_s = _lean_list([_lean_int(int(v)) for v in icp])
    genes_s = _lean_list([str(int(b) & 0xFF) for b in gf.genes])
    banks = getattr(gf, "reg_banks", None) or CANONICAL_V2_BANKS
    banks_s = f"{{ maxF := {int(banks[0])}, maxB := {int(banks[1])}, maxOpt := {int(banks[2])} }}"
    return (
        f"{{ name := {_lean_str(gf.name)}, inputs := {ins}, outputs := {outs}, "
        f"states := {sts}, oracles := {orcs}, isaDict := {dict_s}, "
        f"constPool := {cp_s}, intConstPool := {icp_s}, genes := {genes_s}, banks := {banks_s} }}"
    )


# ---------------------------------------------------------------------------
# 5. Independent Recursive-Descent Target Code Parser (CPU C++ / CUDA / ROCm)
#    Parses emitted expressions, control-flow, loops (bounds+strides), branches,
#    reductions, declarations, and stores into structured Lean ASTs!
# ---------------------------------------------------------------------------

_C_OFFSET_CAST_TYPES = {"u64", "uint64_t", "size_t"}

_C_SEMANTIC_CAST_MAP = {
    "int": "i32", "int32_t": "i32",
    "short": "i16", "int16_t": "i16",
    "char": "i8", "int8_t": "i8",
    "uint32_t": "u32", "uint16_t": "u16", "uint8_t": "u8",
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
    "bean_f32_to_f8e4m3": "to_f8e4m3", "bean_f8e4m3_to_f32": "from_f8e4m3",
    "bean_f32_to_f8e5m2": "to_f8e5m2", "bean_f8e5m2_to_f32": "from_f8e5m2",
    "bean_f32_to_i8_i32": "to_i8_i32", "bean_f32_to_u8_i32": "to_u8_i32",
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
    "std::isfinite": "isfinite", "isfinite": "isfinite",
    "std::isnan": "isnan", "isnan": "isnan",
    "std::isinf": "isinf", "isinf": "isinf",
    "bean_e8m0_scale": "e8m0_scale",
    "bean_unpack_i4_lo": "unpack_i4_lo",
    "bean_unpack_i4_hi": "unpack_i4_hi",
    "bean_exp2_approx_ftz": "exp2_fast",
    "__uint_as_float": "u32_as_f32",
    "__float_as_uint": "f32_as_u32",
}

_C_BINARY_FNS = {
    "fmaxf": "max", "std::max": "max", "std::fmax": "max",
    "fminf": "min", "std::min": "min", "std::fmin": "min",
    "powf": "pow", "std::pow": "pow", "pow": "pow",
    "bean_quant_i8": "quant_i8",
    "bean_quant_f8e4m3": "quant_f8e4m3",
    "bean_quant_f8e5m2": "quant_f8e5m2",
    "bean_dequant": "dequant",
    "bean_pack_i4x2": "pack_i4x2",
    "__bean_clamp_idx": "clamp_idx",
    "bean_clamp_idx": "clamp_idx",
    "__bean_wrap_idx": "wrap_idx",
    "bean_wrap_idx": "wrap_idx",
}

_C_ALG_CALL_MAP = {
    "bean_prng_u01": "bean_prng_u01",
    "bean_prng_norm": "bean_prng_norm",
    "bean_prng_idx": "bean_prng_idx",
    "bean_argmin": "bean_argmin",
    "bean_argmax": "bean_argmax",
    "bean_reduce_min": "bean_reduce_min",
    "bean_min": "bean_reduce_min",
    "bean_reduce_max": "bean_reduce_max",
    "bean_max": "bean_reduce_max",
    "bean_reduce_sum": "bean_reduce_sum",
    "bean_sum": "bean_reduce_sum",
    "bean_reduce_mean": "bean_reduce_mean",
    "bean_mean": "bean_reduce_mean",
    "bean_rank_of": "bean_rank_of",
    "bean_invoke_oracle": "bean_invoke_oracle",
}

_C_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<num>0[xX][0-9a-fA-F]+[uUlL]*|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFuUlL]*)
      | (?P<id>(?:std::)?[A-Za-z_][A-Za-z0-9_]*(?:\.[xyz])?)
      | (?P<op2>->|<<|>>|<=|>=|==|!=|&&|\|\|)
      | (?P<op1>[+\-*/%&|^!~<>=()\[\]{},?:;])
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
    Preserves ALL semantic type conversions (`(int)`, `(float)`, `bean_f32_to_bf16`, etc.),
    C++17 branch-local `KLetExpr` lambdas, bitwise ops, and algorithmic runtime calls;
    strips ONLY `(u64)`/`(size_t)`/`(uint64_t)` widening casts inside offset contexts!"""

    def __init__(
        self,
        toks: List[Tuple[str, str]],
        prefer_512: bool = False,
        in_offset: bool = False,
        byte_ptrs: Optional[Set[str]] = None,
    ):
        self.toks = toks
        self.pos = 0
        self.prefer_512 = prefer_512
        self.in_offset = in_offset
        self.byte_ptrs: Set[str] = set(byte_ptrs) if byte_ptrs else set()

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
            # Canonical C++ INT32_MIN idiom `(-2147483647 - 1)` -> `litI (-2147483648)`
            if op == "-" and lhs == "(TargetExpr.litI (-2147483647 : Int))" and rhs == "(TargetExpr.litI 1)":
                lhs = "(TargetExpr.litI (-2147483648 : Int))"
                continue
            # CUDA `isfinite`/`isnan`/`isinf` idiom: `(isfinite((float)(a)) != 0)` -> `unop "isfinite" ...`
            if op == "!=" and rhs == "(TargetExpr.litI 0)" and lhs.startswith(
                ('(TargetExpr.unop "isfinite" ', '(TargetExpr.unop "isnan" ', '(TargetExpr.unop "isinf" ')
            ):
                continue
            # Bitwise shift with `& 31` mask idiom emitted by `_emit_kexpr` for `shl`/`shr`:
            if op == ">>" and lhs.startswith('(TargetExpr.cast "i32" ') and rhs.startswith('(TargetExpr.binop "&" (TargetExpr.cast "i32" ') and rhs.endswith(" (TargetExpr.litI 31))"):
                inner_r = rhs[len('(TargetExpr.binop "&" '):-len(" (TargetExpr.litI 31))")]
                lhs = f'(TargetExpr.binop "shr" {lhs} {inner_r})'
                continue
            if op == "<<" and lhs.startswith('(TargetExpr.cast "u32" (TargetExpr.cast "i32" ') and rhs.startswith('(TargetExpr.binop "&" (TargetExpr.cast "i32" ') and rhs.endswith(" (TargetExpr.litI 31))"):
                inner_l = lhs[len('(TargetExpr.cast "u32" '):-1]
                inner_r = rhs[len('(TargetExpr.binop "&" '):-len(" (TargetExpr.litI 31))")]
                lhs = f'(TargetExpr.binop "shl" {inner_l} {inner_r})'
                continue
            # Bitwise `&`/`|`/`^` on `(int)(...)` operands -> `bit_and`/`bit_or`/`bit_xor`
            # (leaving raw SMEM swizzle `^`, `&`, `>>` untouched!).
            if op in ("&", "|", "^") and lhs.startswith('(TargetExpr.cast "i32" ') and rhs.startswith('(TargetExpr.cast "i32" '):
                bmap = {"&": "bit_and", "|": "bit_or", "^": "bit_xor"}
                lhs = f"(TargetExpr.binop {_lean_str(bmap[op])} {lhs} {rhs})"
                continue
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
        # Two-word C-style casts: `(unsigned int)x`, `(unsigned short)x`, `(unsigned char)x`, `(signed char)x`
        if (
            t == ("OP", "(")
            and self.peek(1) in (("ID", "unsigned"), ("ID", "signed"))
            and self.peek(2) is not None
            and self.peek(2)[0] == "ID"
            and self.peek(2)[1] in ("int", "short", "char")
            and self.peek(3) == ("OP", ")")
        ):
            self.eat("OP", "(")
            sign_kw = self.eat("ID")[1]
            sub_ty = self.eat("ID")[1]
            self.eat("OP", ")")
            arg = self._parse_unary()
            if sign_kw == "signed":
                s_map = {"int": "i32", "short": "i16", "char": "i8"}
                return f'(TargetExpr.cast "{s_map[sub_ty]}" {arg})'
            u_map = {"int": "u32", "short": "u16", "char": "u8"}
            return f'(TargetExpr.cast "{u_map[sub_ty]}" {arg})'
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
            # Unwrap outer `(int)` around `shl` (`((int)(((unsigned int)(int)(l)) << ...))`)
            if ty == "int" and arg.startswith('(TargetExpr.binop "shl" '):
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
        if t == ("OP", "~"):
            self.eat("OP", "~")
            arg = self._parse_unary()
            return f"(TargetExpr.unop {_lean_str('bit_not')} {arg})"
        if t == ("OP", "*") and self.peek(1) == ("ID", "reinterpret_cast"):
            # `*reinterpret_cast<const unsigned int*>(&tn[off])` (raw 32-bit packed load!)
            self.eat("OP", "*")
            self.eat("ID", "reinterpret_cast")
            self.eat("OP", "<")
            self.eat("ID", "const")
            self.eat("ID", "unsigned")
            self.eat("ID", "int")
            self.eat("OP", "*")
            self.eat("OP", ">")
            self.eat("OP", "(")
            self.eat("OP", "&")
            ident = self.eat("ID")[1]
            self.eat("OP", "[")
            prev_off = self.in_offset
            self.in_offset = True
            try:
                idx_e = self._parse_ternary()
            finally:
                self.in_offset = prev_off
            self.eat("OP", "]")
            self.eat("OP", ")")
            raw_tag = "u8x4_raw" if ident in self.byte_ptrs else "u16x2_raw"
            return f'(TargetExpr.cast "{raw_tag}" (TargetExpr.index {_lean_str(ident)} {idx_e}))'
        if t == ("OP", "+"):
            self.eat("OP", "+")
            return self._parse_unary()
        return self._parse_postfix()

    def _num_to_lean(self, raw: str) -> str:
        if raw.startswith(("0x", "0X", "-0x", "-0X")):
            s = raw.rstrip("uUlL")
            return f"(TargetExpr.litI {_lean_int(int(s, 16))})"
        s = raw.rstrip("fFuUlL")
        is_float = ("." in raw) or ("e" in s) or ("E" in s) or raw.endswith(("f", "F"))
        if is_float:
            fv = float(s)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite float literal in target C++: {raw!r}")
            fr = Fraction(s)
            if self.prefer_512:
                n512 = round(fv * 512.0)
                if fv == (n512 / 512.0) and fr == Fraction(n512, 512):
                    return f"(TargetExpr.litF ⟨{_lean_int(n512)}, 512⟩)"
            return f"(TargetExpr.litF ⟨{_lean_int(fr.numerator)}, {fr.denominator}⟩)"
        return f"(TargetExpr.litI {_lean_int(int(s))})"

    def _parse_c_lambda_type(self) -> str:
        t = self.eat("ID")[1]
        if t == "unsigned" and self.peek() == ("ID", "short"):
            self.eat("ID", "short")
            return "unsigned short"
        if t not in ("float", "int", "uint64_t", "u64", "bool"):
            raise ValueError(f"Unsupported C++ lambda type: {t!r}")
        return t

    def _parse_cpp17_let_lambda(self) -> str:
        """Parse `([&]() -> <T> { <T1> n1 = e1; ... return (<res>); }())` -> `TargetExpr.letExpr`."""
        self.eat("OP", "[")
        self.eat("OP", "&")
        self.eat("OP", "]")
        self.eat("OP", "(")
        self.eat("OP", ")")
        self.eat("OP", "->")
        ret_ty = self._parse_c_lambda_type()
        self.eat("OP", "{")
        binds: List[str] = []
        while self.peek() is not None and self.peek() != ("ID", "return"):
            bty = self._parse_c_lambda_type()
            bnm = self.eat("ID")[1]
            self.eat("OP", "=")
            be = self._parse_ternary()
            self.eat("OP", ";")
            binds.append(f"({_lean_str(bty)}, {_lean_str(bnm)}, {be})")
        self.eat("ID", "return")
        res_e = self._parse_ternary()
        self.eat("OP", ";")
        self.eat("OP", "}")
        self.eat("OP", "(")
        self.eat("OP", ")")
        return f"(TargetExpr.letExpr {_lean_str(ret_ty)} {_lean_list(binds)} {res_e})"

    def _parse_postfix(self) -> str:
        t = self.peek()
        if t is None:
            raise ValueError("Unexpected EOF in primary")
        if t == ("OP", "[") and self.peek(1) == ("OP", "&"):
            return self._parse_cpp17_let_lambda()
        if t == ("OP", "("):
            self.eat("OP", "(")
            if self.peek() == ("OP", "[") and self.peek(1) == ("OP", "&"):
                inner = self._parse_cpp17_let_lambda()
            else:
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
                # Cache-eviction load hints (`bean_ldcg(&T[off])`, `bean_ldcs(&T[off])`, `__ldcg`/`__ldcs`)
                # are value-equivalent global loads.
                if ident in ("bean_ldcg", "bean_ldcs", "__ldcg", "__ldcs"):
                    self.eat("OP", "(")
                    self.eat("OP", "&")
                    inner_ld = self._parse_ternary()
                    self.eat("OP", ")")
                    return inner_ld
                self.eat("OP", "(")
                args: List[str] = []
                if self.peek() != ("OP", ")"):
                    arg_idx = 0
                    while True:
                        # For `bean_invoke_oracle(..., tn + off, ...)`, arg 2 is a pointer-offset expr!
                        prev_off = self.in_offset
                        if ident == "bean_invoke_oracle" and arg_idx == 2:
                            self.in_offset = True
                        try:
                            args.append(self._parse_ternary())
                        finally:
                            self.in_offset = prev_off
                        arg_idx += 1
                        if self.peek() == ("OP", ","):
                            self.eat("OP", ",")
                        else:
                            break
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
                if ident in ("bean_pack_bf16x2", "bean_pack_f16x2") and len(args) == 2:
                    return f"(TargetExpr.call {_lean_str(ident)} {_lean_list(args)})"
                if ident == "__shfl_sync" and len(args) == 3:
                    return f"(TargetExpr.call {_lean_str(ident)} {_lean_list(args)})"
                if ident in _C_ALG_CALL_MAP:
                    canon_fn = _C_ALG_CALL_MAP[ident]
                    # Strip outer `(uint32_t)` wrapper emitted around `(int)(...)` on PRNG seed/stream/step args
                    if canon_fn in ("bean_prng_u01", "bean_prng_norm", "bean_prng_idx"):
                        norm_args: List[str] = []
                        for i_a, a_s in enumerate(args):
                            if i_a < 3 and a_s.startswith('(TargetExpr.cast "u32" (TargetExpr.cast "i32" ') and a_s.endswith(")"):
                                norm_args.append(a_s[len('(TargetExpr.cast "u32" '):-1])
                            else:
                                norm_args.append(a_s)
                        args = norm_args
                    return f"(TargetExpr.call {_lean_str(canon_fn)} {_lean_list(args)})"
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
                        if self.peek() == ("OP", "["):
                            self.eat("OP", "[")
                            idx2 = self._parse_ternary()
                            self.eat("OP", "]")
                            return f"(TargetExpr.index {_lean_str(ident)} (TargetExpr.binop \",\" {idx0} (TargetExpr.binop \",\" {idx1} {idx2})))"
                        return f"(TargetExpr.index2 {_lean_str(ident)} {idx0} {idx1})"
                    return f"(TargetExpr.index {_lean_str(ident)} {idx0})"
                finally:
                    self.in_offset = prev_off
            return f"(TargetExpr.var {_lean_str(ident)})"
        raise ValueError(f"Unexpected token in C++ target expression: {t}")


def parse_target_expr_to_lean(
    expr: str,
    prefer_512: bool = False,
    in_offset: bool = False,
    byte_ptrs: Optional[Set[str]] = None,
) -> str:
    """Parse a C++/CUDA/HIP expression into ordered Lean `TargetExpr` (fail-closed -> `unknown`)."""
    try:
        toks = _lex_c_expr(expr)
        if not toks or any(k == "BAD" for k, _ in toks):
            return "TargetExpr.unknown"
        return _TargetExprParser(
            toks, prefer_512=prefer_512, in_offset=in_offset, byte_ptrs=byte_ptrs
        ).parse()
    except Exception:
        return "TargetExpr.unknown"


# ---------------------------------------------------------------------------
# 5b. Fail-Closed Structured Target Statement Parser -> Lean `List TargetStmt`
#     Captures EVERY loop's `(var, start, cmpOp, end, step, body)`, every branch,
#     early return, declaration, reduction, barrier, and store!
# ---------------------------------------------------------------------------

def _split_top_level_semicolons(line: str) -> List[str]:
    """Split a line on `;` outside `()`, `[]`, `{}` (preserving C++17 `KLetExpr` lambdas!)."""
    parts: List[str] = []
    cur: List[str] = []
    dp = db = dc = 0
    for ch in line:
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "[":
            db += 1
        elif ch == "]":
            db = max(0, db - 1)
        elif ch == "{":
            dc += 1
        elif ch == "}":
            dc = max(0, dc - 1)
        if ch == ";" and dp == 0 and db == 0 and dc == 0:
            s = "".join(cur).strip()
            if s:
                parts.append(s)
            cur = []
        else:
            cur.append(ch)
    rem = "".join(cur).strip()
    if rem:
        parts.append(rem)
    return parts


def _brace_delta(s: str) -> int:
    return s.count("{") - s.count("}")


def _extract_balanced_parens(s: str, open_idx: int) -> Tuple[str, int]:
    """Return `(inside_parens, close_idx)` starting at `s[open_idx] == '('`."""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i], i
    raise ValueError(f"Unbalanced parentheses in {s!r}")


def _extract_balanced_brackets(s: str, open_idx: int) -> Tuple[str, int]:
    """Return `(inside_brackets, close_idx)` starting at `s[open_idx] == '['`."""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "[":
            depth += 1
        elif s[i] == "]":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i], i
    raise ValueError(f"Unbalanced brackets in {s!r}")


def _parse_for_header(header: str, prefer_512: bool = False) -> Optional[Tuple[str, str, str, str, str]]:
    """Parse `int v = start; v <cmp> end; update` -> `(var, startLean, endLean, stepLean, cmpOp)`.
    Returns `None` on any malformed/unexpected header (fail-closed)."""
    parts = _split_top_level_semicolons(header)
    if len(parts) != 3:
        return None
    init_s, cond_s, step_s = parts[0].strip(), parts[1].strip(), parts[2].strip()
    m_init = re.match(r"^int\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", init_s)
    if not m_init:
        return None
    var = m_init.group(1)
    start_lean = parse_target_expr_to_lean(m_init.group(2).strip(), prefer_512=prefer_512)
    m_cond = re.match(r"^" + re.escape(var) + r"\s*(<=|>=|==|!=|<|>)\s*(.+)$", cond_s)
    if not m_cond:
        return None
    cmp_op = m_cond.group(1)
    end_lean = parse_target_expr_to_lean(m_cond.group(2).strip(), prefer_512=prefer_512)
    # Parse loop step verbatim!
    step_lean: Optional[str] = None
    m_pe = re.match(r"^" + re.escape(var) + r"\s*\+=\s*(.+)$", step_s)
    if m_pe:
        step_lean = parse_target_expr_to_lean(m_pe.group(1).strip(), prefer_512=prefer_512)
    elif step_s in (f"++{var}", f"{var}++"):
        step_lean = "(TargetExpr.litI 1)"
    else:
        m_eq = re.match(r"^" + re.escape(var) + r"\s*=\s*" + re.escape(var) + r"\s*\+\s*(.+)$", step_s)
        if m_eq:
            step_lean = parse_target_expr_to_lean(m_eq.group(1).strip(), prefer_512=prefer_512)
    if step_lean is None or step_lean == "TargetExpr.unknown":
        return None
    return var, start_lean, end_lean, step_lean, cmp_op


def _collect_braced_block(lines: List[str], start_idx: int) -> Tuple[List[str], int]:
    """Given `lines[start_idx]` ending with `{`, collect lines up to matching `}` (exclusive).
    Handles `} else {` on a closing line cleanly! Returns `(inner_lines, closing_line_idx)`."""
    depth = 1
    i = start_idx + 1
    inner: List[str] = []
    while i < len(lines) and depth > 0:
        ln = lines[i].strip()
        if depth == 1 and ln.startswith("}"):
            return inner, i
        d = _brace_delta(ln)
        if depth + d <= 0:
            return inner, i
        inner.append(lines[i])
        depth += d
        i += 1
    raise ValueError(f"Unclosed brace block starting at line {start_idx}: {lines[start_idx]!r}")


_VEC_STORE_SPEC_MAP: Dict[Tuple[str, str], Tuple[str, int]] = {
    ("float4", "make_float4"): ("DType.f32", 4),
    ("float2", "make_float2"): ("DType.f32", 2),
    ("uint4", "bean_pack_bf16x8"): ("DType.bf16", 8),
    ("uint2", "bean_pack_bf16x4"): ("DType.bf16", 4),
    ("unsigned int", "bean_pack_bf16x2"): ("DType.bf16", 2),
    ("uint4", "bean_pack_f16x8"): ("DType.f16", 8),
    ("uint2", "bean_pack_f16x4"): ("DType.f16", 4),
    ("unsigned int", "bean_pack_f16x2"): ("DType.f16", 2),
}


def _parse_shfl_xor_call(expr: str) -> Optional[Tuple[str, str]]:
    """Parse `__shfl_xor(arg, off)` or `__shfl_xor_sync(mask, arg, off)` -> `(argLean, offLean)`."""
    s = expr.strip()
    m = re.match(r"^(__shfl_xor(?:_sync)?)\s*\((.*)\)$", s)
    if not m:
        return None
    fn = m.group(1)
    args = _split_top_level_args(m.group(2))
    if fn == "__shfl_xor" and len(args) == 2:
        return parse_target_expr_to_lean(args[0]), parse_target_expr_to_lean(args[1])
    if fn == "__shfl_xor_sync" and len(args) == 3:
        return parse_target_expr_to_lean(args[1]), parse_target_expr_to_lean(args[2])
    return None


def _parse_smem_subscript(expr: str) -> Optional[Tuple[str, str]]:
    """Parse `<sm>[<idx>]` (balanced brackets) -> `(smName, idxLean)`."""
    s = expr.strip()
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[", s)
    if not m:
        return None
    try:
        idx_s, rb = _extract_balanced_brackets(s, m.end() - 1)
    except ValueError:
        return None
    if rb != len(s) - 1:
        return None
    return m.group(1), parse_target_expr_to_lean(idx_s, in_offset=True)


def _parse_warp_reduce_spec(
    inner_lines: List[str], half_warp: int, cmp_op: str, shift_amt: int
) -> Optional[Tuple[str, int]]:
    """Strictly parse EVERY line inside a GPU `KWarpReduce` butterfly loop into
    `(leanTargetWarpReduceSpec, numStateVars)`. Returns `None` on ANY unexpected line (fail-closed)."""
    ops: List[str] = []
    state_exprs: List[str] = []
    shfl_args: List[str] = []
    shfl_offs: List[str] = []
    clean = [ln.strip() for ln in inner_lines if ln.strip() and not _is_canonical_boilerplate_line(ln.strip())]
    idx = 0
    while idx < len(clean):
        ln = clean[idx]
        # Sum: `<v> += __shfl_xor[_sync](...) ;`
        m_sum = re.match(r"^(.+?)\s*\+=\s*(.+?)\s*;$", ln)
        if m_sum:
            sh = _parse_shfl_xor_call(m_sum.group(2))
            if sh is None:
                return None
            ops.append("TargetReduceOp.sum")
            state_exprs.append(parse_target_expr_to_lean(m_sum.group(1).strip()))
            shfl_args.append(sh[0])
            shfl_offs.append(sh[1])
            idx += 1
            continue
        # Max / Min: `<v> = (fmaxf|fminf)(<v>, __shfl_xor[_sync](...));`
        m_mm = re.match(r"^(.+?)\s*=\s*(fmaxf|fminf)\s*\((.*)\)\s*;$", ln)
        if m_mm:
            lhs_s, fn, inner_a = m_mm.group(1).strip(), m_mm.group(2), m_mm.group(3)
            args = _split_top_level_args(inner_a)
            if len(args) != 2 or args[0].strip() != lhs_s:
                return None
            sh = _parse_shfl_xor_call(args[1])
            if sh is None:
                return None
            ops.append("TargetReduceOp.max" if fn == "fmaxf" else "TargetReduceOp.min")
            state_exprs.append(parse_target_expr_to_lean(lhs_s))
            shfl_args.append(sh[0])
            shfl_offs.append(sh[1])
            idx += 1
            continue
        # Entropy: `float __om = ...; float __ol = ...; float __os = ...;` / `bean_entropy_combine(vm, vl, vs, __om, __ol, __os);`
        m_en = re.match(r"^float\s+__om\s*=\s*([^;]+?);\s*float\s+__ol\s*=\s*([^;]+?);\s*float\s+__os\s*=\s*([^;]+?);$", ln)
        if m_en and idx + 1 < len(clean):
            m_cb = re.match(r"^bean_entropy_combine\s*\((.*)\)\s*;$", clean[idx + 1])
            if m_cb:
                sh_m = _parse_shfl_xor_call(m_en.group(1))
                sh_l = _parse_shfl_xor_call(m_en.group(2))
                sh_s = _parse_shfl_xor_call(m_en.group(3))
                cargs = _split_top_level_args(m_cb.group(1))
                if (
                    sh_m and sh_l and sh_s and len(cargs) == 6
                    and cargs[3].strip() == "__om" and cargs[4].strip() == "__ol" and cargs[5].strip() == "__os"
                ):
                    ops.append("TargetReduceOp.entropy")
                    state_exprs.extend([
                        parse_target_expr_to_lean(cargs[0]),
                        parse_target_expr_to_lean(cargs[1]),
                        parse_target_expr_to_lean(cargs[2]),
                    ])
                    shfl_args.extend([sh_m[0], sh_l[0], sh_s[0]])
                    shfl_offs.extend([sh_m[1], sh_l[1], sh_s[1]])
                    idx += 2
                    continue
            return None
        # OnlineLSE: `float __om = __shfl_xor*(...);` / `float __ol = __shfl_xor*(...);` / `bean_lse_combine[_fast](vm, vl, __om, __ol);`
        m_om = re.match(r"^float\s+__om\s*=\s*([^;]+?)\s*;$", ln)
        if m_om and idx + 2 < len(clean):
            m_ol = re.match(r"^float\s+__ol\s*=\s*([^;]+?)\s*;$", clean[idx + 1])
            m_cb = re.match(r"^(bean_lse_combine(?:_fast)?)\s*\((.*)\)\s*;$", clean[idx + 2])
            if m_ol and m_cb:
                sh_m = _parse_shfl_xor_call(m_om.group(1))
                sh_l = _parse_shfl_xor_call(m_ol.group(1))
                cargs = _split_top_level_args(m_cb.group(2))
                if sh_m and sh_l and len(cargs) == 4 and cargs[2].strip() == "__om" and cargs[3].strip() == "__ol":
                    is_fast = m_cb.group(1).endswith("_fast")
                    ops.append(f"(TargetReduceOp.onlineLSE {'true' if is_fast else 'false'})")
                    state_exprs.extend([parse_target_expr_to_lean(cargs[0]), parse_target_expr_to_lean(cargs[1])])
                    shfl_args.extend([sh_m[0], sh_l[0]])
                    shfl_offs.extend([sh_m[1], sh_l[1]])
                    idx += 3
                    continue
            return None
        # Welford: `float __oc = ...; float __om = ...; float __oq = ...;` / `bean_welford_combine(vc, vm, vq, __oc, __om, __oq);`
        m_wf = re.match(r"^float\s+__oc\s*=\s*([^;]+?);\s*float\s+__om\s*=\s*([^;]+?);\s*float\s+__oq\s*=\s*([^;]+?);$", ln)
        if m_wf and idx + 1 < len(clean):
            m_cb = re.match(r"^bean_welford_combine\s*\((.*)\)\s*;$", clean[idx + 1])
            if m_cb:
                sh_c = _parse_shfl_xor_call(m_wf.group(1))
                sh_m = _parse_shfl_xor_call(m_wf.group(2))
                sh_q = _parse_shfl_xor_call(m_wf.group(3))
                cargs = _split_top_level_args(m_cb.group(1))
                if (
                    sh_c and sh_m and sh_q and len(cargs) == 6
                    and cargs[3].strip() == "__oc" and cargs[4].strip() == "__om" and cargs[5].strip() == "__oq"
                ):
                    ops.append("TargetReduceOp.welford")
                    state_exprs.extend([
                        parse_target_expr_to_lean(cargs[0]),
                        parse_target_expr_to_lean(cargs[1]),
                        parse_target_expr_to_lean(cargs[2]),
                    ])
                    shfl_args.extend([sh_c[0], sh_m[0], sh_q[0]])
                    shfl_offs.extend([sh_c[1], sh_m[1], sh_q[1]])
                    idx += 2
                    continue
            return None
        # ArgMin / ArgMax: `float __ov = ...; int __oi = ...;` / `bean_arg{min,max}_combine(vv, vi, __ov, __oi);`
        m_am = re.match(r"^float\s+__ov\s*=\s*([^;]+?);\s*int\s+__oi\s*=\s*([^;]+?);$", ln)
        if m_am and idx + 1 < len(clean):
            m_cb = re.match(r"^(bean_argmin_combine|bean_argmax_combine)\s*\((.*)\)\s*;$", clean[idx + 1])
            if m_cb:
                sh_v = _parse_shfl_xor_call(m_am.group(1))
                sh_i = _parse_shfl_xor_call(m_am.group(2))
                cargs = _split_top_level_args(m_cb.group(2))
                if sh_v and sh_i and len(cargs) == 4 and cargs[2].strip() == "__ov" and cargs[3].strip() == "__oi":
                    ops.append("TargetReduceOp.argMin" if m_cb.group(1) == "bean_argmin_combine" else "TargetReduceOp.argMax")
                    state_exprs.extend([parse_target_expr_to_lean(cargs[0]), parse_target_expr_to_lean(cargs[1])])
                    shfl_args.extend([sh_v[0], sh_i[0]])
                    shfl_offs.extend([sh_v[1], sh_i[1]])
                    idx += 2
                    continue
            return None
        # Any unrecognised or mutated line inside warp butterfly loop fails closed!
        return None
    if not ops:
        return None
    spec_s = (
        f"{{ halfWarp := {half_warp}, cmpOp := {_lean_str(cmp_op)}, shiftAmt := {shift_amt}, "
        f"ops := {_lean_list(ops)}, stateExprs := {_lean_list(state_exprs)}, "
        f"shflArgs := {_lean_list(shfl_args)}, shflOffs := {_lean_list(shfl_offs)} }}"
    )
    return spec_s, len(state_exprs)


def _parse_merge_clauses(t0_lines: List[str]) -> Optional[Tuple[List[str], int]]:
    """Strictly parse EVERY line inside `if (tid == 0) { ... }` of `KBlockReduce` (`warp_shfl`)
    into `(listOfLeanTargetMergeClause, warps)`. Returns `None` on ANY unexpected/malformed line!"""
    clean = [ln.strip() for ln in t0_lines if ln.strip() and not _is_canonical_boilerplate_line(ln.strip())]
    clauses: List[str] = []
    warps_seen: Optional[int] = None
    idx = 0
    while idx < len(clean):
        ln = clean[idx]
        # Pattern A: Sum / Max / Min (3 lines):
        #   float __t<k> = <init>;
        #   for (<hdr>) <combine>;
        #   <sm>[<widx>] = __t<k>;
        m_init1 = re.match(r"^float\s+(__t\d+)\s*=\s*(.+?)\s*;$", ln)
        if m_init1 and idx + 2 < len(clean):
            tvar, init_s = m_init1.group(1), m_init1.group(2).strip()
            loop_ln = clean[idx + 1]
            wr_ln = clean[idx + 2]
            if not (loop_ln.startswith("for ") or loop_ln.startswith("for(")):
                return None
            try:
                hdr, cp = _extract_balanced_parens(loop_ln, loop_ln.find("("))
            except ValueError:
                return None
            parsed_hdr = _parse_for_header(hdr)
            if parsed_hdr is None:
                return None
            lvar, lstart, lend, lstep, lcmp = parsed_hdr
            m_end_int = re.match(r"^\(TargetExpr\.litI (\d+)\)$", lend)
            if m_end_int:
                w_val = int(m_end_int.group(1))
                if warps_seen is None:
                    warps_seen = w_val
            body_s = loop_ln[cp + 1 :].strip()
            op_lean = "TargetReduceOp.unknown"
            read_ref: Optional[Tuple[str, str]] = None
            m_add = re.match(r"^" + re.escape(tvar) + r"\s*\+=\s*(.+?)\s*;$", body_s)
            m_fmm = re.match(r"^" + re.escape(tvar) + r"\s*=\s*(fmaxf|fminf)\s*\((.*)\)\s*;$", body_s)
            if m_add:
                op_lean = "TargetReduceOp.sum"
                read_ref = _parse_smem_subscript(m_add.group(1))
            elif m_fmm:
                fn = m_fmm.group(1)
                fargs = _split_top_level_args(m_fmm.group(2))
                if len(fargs) == 2 and fargs[0].strip() == tvar:
                    op_lean = "TargetReduceOp.max" if fn == "fmaxf" else "TargetReduceOp.min"
                    read_ref = _parse_smem_subscript(fargs[1])
            if read_ref is None or op_lean == "TargetReduceOp.unknown":
                return None
            m_wr = re.match(r"^(.+?)\s*=\s*" + re.escape(tvar) + r"\s*;$", wr_ln)
            if not m_wr:
                return None
            wr_ref = _parse_smem_subscript(m_wr.group(1))
            if wr_ref is None:
                return None
            init_l = parse_target_expr_to_lean(init_s)
            r_list = _lean_list([f"({_lean_str(read_ref[0])}, {read_ref[1]})"])
            w_list = _lean_list([f"({_lean_str(wr_ref[0])}, {wr_ref[1]})"])
            clauses.append(
                f"{{ op := {op_lean}, initVals := [{init_l}], "
                f"loopVar := {_lean_str(lvar)}, loopStart := {lstart}, loopCmp := {_lean_str(lcmp)}, "
                f"loopEnd := {lend}, loopStep := {lstep}, readSmem := {r_list}, writeSmem := {w_list} }}"
            )
            idx += 3
            continue

        # Pattern B: OnlineLSE (3 lines):
        #   float __tm<k> = <im>, __tl<k> = <il>;
        #   for (<hdr>) bean_lse_combine[_fast](__tm<k>, __tl<k>, <sm>[<i0>], <sm>[<i1>]);
        #   <sm>[<w0>] = __tm<k>; <sm>[<w1>] = __tl<k>;
        m_init2 = re.match(r"^float\s+(__tm\d+)\s*=\s*(.+?)\s*,\s*(__tl\d+)\s*=\s*(.+?)\s*;$", ln)
        if m_init2 and idx + 2 < len(clean):
            tm_v, im_s, tl_v, il_s = (
                m_init2.group(1), m_init2.group(2).strip(), m_init2.group(3), m_init2.group(4).strip()
            )
            loop_ln = clean[idx + 1]
            wr_ln = clean[idx + 2]
            if not (loop_ln.startswith("for ") or loop_ln.startswith("for(")):
                return None
            try:
                hdr, cp = _extract_balanced_parens(loop_ln, loop_ln.find("("))
            except ValueError:
                return None
            parsed_hdr = _parse_for_header(hdr)
            if parsed_hdr is None:
                return None
            lvar, lstart, lend, lstep, lcmp = parsed_hdr
            m_end_int = re.match(r"^\(TargetExpr\.litI (\d+)\)$", lend)
            if m_end_int and warps_seen is None:
                warps_seen = int(m_end_int.group(1))
            body_s = loop_ln[cp + 1 :].strip()
            m_cb = re.match(r"^(bean_lse_combine(?:_fast)?)\s*\((.*)\)\s*;$", body_s)
            if not m_cb:
                return None
            cargs = _split_top_level_args(m_cb.group(2))
            if len(cargs) != 4 or cargs[0].strip() != tm_v or cargs[1].strip() != tl_v:
                return None
            r0 = _parse_smem_subscript(cargs[2])
            r1 = _parse_smem_subscript(cargs[3])
            if r0 is None or r1 is None:
                return None
            wr_parts = _split_top_level_semicolons(wr_ln)
            if len(wr_parts) != 2:
                return None
            m_w0 = re.match(r"^(.+?)\s*=\s*" + re.escape(tm_v) + r"$", wr_parts[0])
            m_w1 = re.match(r"^(.+?)\s*=\s*" + re.escape(tl_v) + r"$", wr_parts[1])
            if not m_w0 or not m_w1:
                return None
            w0 = _parse_smem_subscript(m_w0.group(1))
            w1 = _parse_smem_subscript(m_w1.group(1))
            if w0 is None or w1 is None:
                return None
            is_fast = m_cb.group(1).endswith("_fast")
            op_lean = f"(TargetReduceOp.onlineLSE {'true' if is_fast else 'false'})"
            inits_l = _lean_list([parse_target_expr_to_lean(im_s), parse_target_expr_to_lean(il_s)])
            r_list = _lean_list([f"({_lean_str(r0[0])}, {r0[1]})", f"({_lean_str(r1[0])}, {r1[1]})"])
            w_list = _lean_list([f"({_lean_str(w0[0])}, {w0[1]})", f"({_lean_str(w1[0])}, {w1[1]})"])
            clauses.append(
                f"{{ op := {op_lean}, initVals := {inits_l}, "
                f"loopVar := {_lean_str(lvar)}, loopStart := {lstart}, loopCmp := {_lean_str(lcmp)}, "
                f"loopEnd := {lend}, loopStep := {lstep}, readSmem := {r_list}, writeSmem := {w_list} }}"
            )
            idx += 3
            continue

        # Any unexpected line inside `if (tid == 0)` fails closed!
        return None

    if not clauses or warps_seen is None:
        return None
    return clauses, warps_seen


def _parse_tree_clauses(inner_lines: List[str]) -> Optional[List[str]]:
    """Strictly parse EVERY line inside `if (tid < __s) { ... }` of `KBlockReduce` (`smem_tree`)."""
    clean = [ln.strip() for ln in inner_lines if ln.strip() and not _is_canonical_boilerplate_line(ln.strip())]
    clauses: List[str] = []
    for ln in clean:
        # Sum: `sm[d] += sm[s];`
        m_sum = re.match(r"^(.+?)\s*\+=\s*(.+?)\s*;$", ln)
        if m_sum:
            dref = _parse_smem_subscript(m_sum.group(1))
            sref = _parse_smem_subscript(m_sum.group(2))
            if dref is None or sref is None:
                return None
            clauses.append(
                f"{{ op := TargetReduceOp.sum, "
                f"dstSmem := [({_lean_str(dref[0])}, {dref[1]})], "
                f"srcSmem := [({_lean_str(sref[0])}, {sref[1]})] }}"
            )
            continue
        # Max / Min: `sm[d] = (fmaxf|fminf)(sm[d], sm[s]);`
        m_mm = re.match(r"^(.+?)\s*=\s*(fmaxf|fminf)\s*\((.*)\)\s*;$", ln)
        if m_mm:
            lhs_s, fn = m_mm.group(1).strip(), m_mm.group(2)
            fargs = _split_top_level_args(m_mm.group(3))
            if len(fargs) != 2 or fargs[0].strip() != lhs_s:
                return None
            dref = _parse_smem_subscript(lhs_s)
            sref = _parse_smem_subscript(fargs[1])
            if dref is None or sref is None:
                return None
            op_lean = "TargetReduceOp.max" if fn == "fmaxf" else "TargetReduceOp.min"
            clauses.append(
                f"{{ op := {op_lean}, "
                f"dstSmem := [({_lean_str(dref[0])}, {dref[1]})], "
                f"srcSmem := [({_lean_str(sref[0])}, {sref[1]})] }}"
            )
            continue
        # OnlineLSE: `bean_lse_combine[_fast](d0, d1, s0, s1);`
        m_cb = re.match(r"^(bean_lse_combine(?:_fast)?)\s*\((.*)\)\s*;$", ln)
        if m_cb:
            cargs = _split_top_level_args(m_cb.group(2))
            if len(cargs) != 4:
                return None
            d0 = _parse_smem_subscript(cargs[0])
            d1 = _parse_smem_subscript(cargs[1])
            s0 = _parse_smem_subscript(cargs[2])
            s1 = _parse_smem_subscript(cargs[3])
            if None in (d0, d1, s0, s1):
                return None
            is_fast = m_cb.group(1).endswith("_fast")
            op_lean = f"(TargetReduceOp.onlineLSE {'true' if is_fast else 'false'})"
            clauses.append(
                f"{{ op := {op_lean}, "
                f"dstSmem := [({_lean_str(d0[0])}, {d0[1]}), ({_lean_str(d1[0])}, {d1[1]})], "
                f"srcSmem := [({_lean_str(s0[0])}, {s0[1]}), ({_lean_str(s1[0])}, {s1[1]})] }}"
            )
            continue
        return None
    return clauses if clauses else None


def _parse_smem_store_lines(lines_in: List[str]) -> Optional[Tuple[List[str], str]]:
    """Parse `<sm>[<idx>] = <val>;` lines into `(listOf (sm, idxLean, valLean), firstSmemName)`."""
    clean = [ln.strip() for ln in lines_in if ln.strip() and not _is_canonical_boilerplate_line(ln.strip())]
    stores_l: List[str] = []
    sm_first = ""
    for ln in clean:
        m = re.match(r"^(.+?)\s*=\s*(.+?)\s*;$", ln)
        if not m:
            return None
        sref = _parse_smem_subscript(m.group(1))
        if sref is None:
            return None
        if not sm_first:
            sm_first = sref[0]
        val_l = parse_target_expr_to_lean(m.group(2).strip())
        stores_l.append(f"({_lean_str(sref[0])}, {sref[1]}, {val_l})")
    if not stores_l:
        return None
    return stores_l, sm_first


def _parse_broadcast_lines(lines: List[str], start_idx: int, count: int) -> Optional[Tuple[List[str], int]]:
    """Parse `count` broadcast lines `<dstVar> = <sm>[<idx>];` starting at `start_idx`."""
    bcasts: List[str] = []
    k = start_idx
    n = len(lines)
    while len(bcasts) < count and k < n:
        ln = lines[k].strip()
        if _is_canonical_boilerplate_line(ln):
            k += 1
            continue
        m = re.match(r"^(.+?)\s*=\s*(.+?)\s*;$", ln)
        if not m:
            return None
        sref = _parse_smem_subscript(m.group(2))
        if sref is None:
            return None
        dst_l = parse_target_expr_to_lean(m.group(1).strip())
        bcasts.append(f"({dst_l}, {_lean_str(sref[0])}, {sref[1]})")
        k += 1
    if len(bcasts) != count:
        return None
    return bcasts, k


def _parse_mo_no_decl(line: str) -> Optional[Tuple[str, str]]:
    """Parse `int __mo = (<mo>), __no = (<no>);` -> `(moLean, noLean)`."""
    s = line.strip()
    if not s.startswith("int ") or not s.endswith(";"):
        return None
    parts = _split_top_level_args(s[4:-1].strip())
    if len(parts) != 2:
        return None
    m0 = re.match(r"^__mo\s*=\s*(.+)$", parts[0].strip())
    m1 = re.match(r"^__no\s*=\s*(.+)$", parts[1].strip())
    if not m0 or not m1:
        return None
    mo_l = parse_target_expr_to_lean(m0.group(1).strip())
    no_l = parse_target_expr_to_lean(m1.group(1).strip())
    if mo_l == "TargetExpr.unknown" or no_l == "TargetExpr.unknown":
        return None
    return mo_l, no_l


def _parse_tc_ptx_branch(arch_guard: str, branch_lines: List[str]) -> Optional[str]:
    """Strictly parse the CUDA `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)` PTX MMA
    branch into Lean `TargetTcPtxBranch` (verifying `__mo`/`__no`, ALL 6 pack calls and 12 SMEM
    index expressions, exact PTX template string, output constraints/vars, and input constraints/vars!)."""
    clean = [ln.strip() for ln in branch_lines if ln.strip() and not _is_canonical_boilerplate_line(ln.strip())]
    if len(clean) < 2:
        return None
    mn = _parse_mo_no_decl(clean[0])
    if mn is None:
        return None
    mo_l, no_l = mn
    packs: List[str] = []
    idx = 1
    while idx < len(clean) and clean[idx].startswith("unsigned int "):
        m_pk = re.match(
            r"^unsigned\s+int\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*bean_pack_(bf16|f16)x2\s*\((.*)\)\s*;$",
            clean[idx],
        )
        if not m_pk:
            return None
        dst_var, dt_s, args_s = m_pk.group(1), m_pk.group(2), m_pk.group(3)
        pargs = _split_top_level_args(args_s)
        if len(pargs) != 2:
            return None
        s0 = _parse_smem_subscript(pargs[0])
        s1 = _parse_smem_subscript(pargs[1])
        if s0 is None or s1 is None:
            return None
        if s0[1] == "TargetExpr.unknown" or s1[1] == "TargetExpr.unknown":
            return None
        packs.append(
            f"{{ dstVar := {_lean_str(dst_var)}, dtype := {_dtype_to_lean(dt_s)}, "
            f"smem0 := {_lean_str(s0[0])}, idx0 := {s0[1]}, "
            f"smem1 := {_lean_str(s1[0])}, idx1 := {s1[1]} }}"
        )
        idx += 1
    if not packs or idx >= len(clean):
        return None
    # Remaining lines MUST form a single `asm volatile("..." : <outs> : <ins>);` statement!
    asm_joined = " ".join(clean[idx:])
    m_asm = re.match(r'^asm\s+volatile\s*\(\s*"([^"]+)"\s*:\s*(.+?)\s*:\s*(.+?)\s*\)\s*;$', asm_joined)
    if not m_asm:
        return None
    ptx_str, outs_s, ins_s = m_asm.group(1), m_asm.group(2), m_asm.group(3)

    def _parse_asm_ops(ops_str: str) -> Optional[List[str]]:
        items = _split_top_level_args(ops_str)
        res: List[str] = []
        for it in items:
            mo = re.match(r'^"([^"]+)"\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$', it.strip())
            if not mo:
                return None
            res.append(f"({_lean_str(mo.group(1))}, {_lean_str(mo.group(2))})")
        return res if res else None

    out_ops = _parse_asm_ops(outs_s)
    in_ops = _parse_asm_ops(ins_s)
    if out_ops is None or in_ops is None:
        return None
    return (
        f"{{ archGuard := {_lean_str(arch_guard)}, moExpr := {mo_l}, noExpr := {no_l}, "
        f"packs := {_lean_list(packs)}, ptxAsm := {_lean_str(ptx_str)}, "
        f"outOps := {_lean_list(out_ops)}, inOps := {_lean_list(in_ops)} }}"
    )


def _parse_tc_fma_branch(branch_lines: List[str]) -> Optional[str]:
    """Strictly parse the `#else` / ROCm portable FMA contraction branch into Lean
    `TargetTcFmaBranch` (verifying `__mo`/`__no`, `__kk` loop header & stride, ALL 4 SMEM
    loads & index expressions, and ALL 4 `fmaf` statements & operand ordering!)."""
    clean = [ln.strip() for ln in branch_lines if ln.strip() and not _is_canonical_boilerplate_line(ln.strip())]
    if len(clean) < 3:
        return None
    mn = _parse_mo_no_decl(clean[0])
    if mn is None:
        return None
    mo_l, no_l = mn
    loop_ln = clean[1]
    if not (loop_ln.startswith("for ") or loop_ln.startswith("for(")):
        return None
    try:
        kk_hdr, cp = _extract_balanced_parens(loop_ln, loop_ln.find("("))
    except ValueError:
        return None
    if loop_ln[cp + 1 :].strip() != "{":
        return None
    parsed_kk = _parse_for_header(kk_hdr)
    if parsed_kk is None:
        return None
    kk_var, kk_start, kk_end, kk_step, kk_cmp = parsed_kk
    try:
        kk_inner, kk_close = _collect_braced_block(clean, 1)
    except ValueError:
        return None
    # Reject ANY trailing statements after the inner `__kk` loop!
    if any(ln.strip() for ln in clean[kk_close + 1 :]):
        return None
    inner_clean = [ln.strip() for ln in kk_inner if ln.strip() and not _is_canonical_boilerplate_line(ln.strip())]
    loads: List[str] = []
    fmas: List[str] = []
    seen_fma = False
    for raw_ln in inner_clean:
        sub_stmts = _split_top_level_semicolons(raw_ln)
        if not sub_stmts or not raw_ln.endswith(";"):
            return None
        for sub in sub_stmts:
            m_ld = re.match(r"^float\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", sub)
            if m_ld and not seen_fma:
                sref = _parse_smem_subscript(m_ld.group(2))
                if sref is None or sref[1] == "TargetExpr.unknown":
                    return None
                loads.append(f"({_lean_str(m_ld.group(1))}, {_lean_str(sref[0])}, {sref[1]})")
                continue
            m_fma = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*fmaf\s*\((.*)\)$", sub)
            if m_fma:
                seen_fma = True
                fargs = _split_top_level_args(m_fma.group(2))
                if len(fargs) != 3:
                    return None
                a_l = parse_target_expr_to_lean(fargs[0])
                b_l = parse_target_expr_to_lean(fargs[1])
                c_l = parse_target_expr_to_lean(fargs[2])
                if "TargetExpr.unknown" in (a_l, b_l, c_l):
                    return None
                fmas.append(f"({_lean_str(m_fma.group(1))}, {a_l}, {b_l}, {c_l})")
                continue
            # Any unrecognised statement inside `__kk` loop fails closed!
            return None
    if not loads or not fmas:
        return None
    return (
        f"{{ moExpr := {mo_l}, noExpr := {no_l}, "
        f"kkVar := {_lean_str(kk_var)}, kkStart := {kk_start}, kkCmp := {_lean_str(kk_cmp)}, "
        f"kkEnd := {kk_end}, kkStep := {kk_step}, "
        f"loads := {_lean_list(loads)}, fmas := {_lean_list(fmas)} }}"
    )


def _parse_tc_mma_spec(hdr_str: str, inner_lines: List[str]) -> Optional[str]:
    """Strictly parse a complete `KTcMmaTile` loop (`for (int __ks = ...)`), verifying BOTH
    the `#if` CUDA PTX MMA branch (when present) AND the `#else` / ROCm portable FMA branch!"""
    parsed_ks = _parse_for_header(hdr_str)
    if parsed_ks is None:
        return None
    ks_var, ks_start, ks_end, ks_step, ks_cmp = parsed_ks
    non_empty = [ln.strip() for ln in inner_lines if ln.strip() and not ln.strip().startswith("//")]
    if not non_empty:
        return None
    if non_empty[0].startswith("#if "):
        arch_guard = non_empty[0][4:].strip()
        # Split strictly into `#if ... #else ... #endif` with zero stray lines outside!
        else_idx = -1
        endif_idx = -1
        for k_i in range(1, len(non_empty)):
            if non_empty[k_i] == "#else" and else_idx == -1:
                else_idx = k_i
            elif non_empty[k_i] == "#endif" and endif_idx == -1:
                endif_idx = k_i
        if else_idx == -1 or endif_idx == -1 or endif_idx != len(non_empty) - 1 or else_idx >= endif_idx:
            return None
        ptx_lines = non_empty[1:else_idx]
        fma_lines = non_empty[else_idx + 1 : endif_idx]
        ptx_s = _parse_tc_ptx_branch(arch_guard, ptx_lines)
        fma_s = _parse_tc_fma_branch(fma_lines)
        if ptx_s is None or fma_s is None:
            return None
        ptx_opt = f"(some {ptx_s})"
    else:
        # ROCm portable FMA branch (no `#if`/`#else`/`#endif`)
        if any(ln.startswith(("#if", "#else", "#endif")) for ln in non_empty):
            return None
        fma_s = _parse_tc_fma_branch(non_empty)
        if fma_s is None:
            return None
        ptx_opt = "none"
    return (
        f"{{ ksVar := {_lean_str(ks_var)}, ksStart := {ks_start}, ksCmp := {_lean_str(ks_cmp)}, "
        f"ksEnd := {ks_end}, ksStep := {ks_step}, ptxBranch := {ptx_opt}, fmaBranch := {fma_s} }}"
    )


def _parse_async_fallback_block(lines: List[str]) -> Optional[Tuple[str, str, str, str, str, str, str, int]]:
    """Parse `{ bool __rv = (<rv>); for (int __e = 0; __e < <E>; ++__e) { <buf>[<dst> + __e] = (__rv && ((<cb>) + __e < (<cbd>))) ? <gt>[<goff> + (u64)__e] : <zero>; } }`."""
    clean = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#pragma")]
    if len(clean) < 4:
        return None
    m_rv = re.match(r"^bool\s+__rv\s*=\s*\((.+)\)\s*;$", clean[0])
    m_for = re.match(r"^for\s*\(\s*int\s+__e\s*=\s*0\s*;\s*__e\s*<\s*(\d+)\s*;\s*\+\+__e\s*\)\s*\{$", clean[1])
    if not m_rv or not m_for or clean[-1] != "}":
        return None
    elems16 = int(m_for.group(1))
    stmt = clean[2]
    m_st = re.match(
        r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\s*\+\s*__e\]\s*=\s*\(__rv\s*&&\s*\(\((.+)\)\s*\+\s*__e\s*<\s*\((.+)\)\)\)\s*\?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\s*\+\s*(\(u64\))?__e\]\s*:\s*(0u|0\.0f|0)\s*;$",
        stmt,
    )
    if not m_st:
        return None
    goff_raw = m_st.group(6).strip()
    has_u64_e = m_st.group(7) is not None
    uses_u32_off = goff_raw.startswith("(unsigned int)(")
    if uses_u32_off == has_u64_e:
        return None
    zero_ok = (
        (m_st.group(8) == "0" and elems16 == 16)
        or (m_st.group(8) == "0u" and elems16 == 8)
        or (m_st.group(8) == "0.0f" and elems16 == 4)
    )
    if not zero_ok:
        return None
    return (
        m_st.group(1),             # buf
        m_st.group(2).strip(),     # dst_base
        m_st.group(5),             # gmem_tensor
        goff_raw,                  # gmem_off
        m_rv.group(1).strip(),     # row_valid
        m_st.group(3).strip(),     # col_base
        m_st.group(4).strip(),     # col_bound
        elems16,
    )


def _parse_async_unpred_block(cuda_lines: Optional[List[str]], fb_lines: List[str]) -> Optional[str]:
    """Parse unpredicated `KAsyncCopyG2S` (CUDA `bean_cp_async_cg_16_unpred` + `uint4` fallback)."""
    fb_clean = [l.strip() for l in fb_lines if l.strip() and not l.strip().startswith("#pragma")]
    if len(fb_clean) != 1:
        return None
    m_fb = re.match(
        r"^\*reinterpret_cast<uint4\*>\(\s*&([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\]\s*\)\s*=\s*\*reinterpret_cast<const uint4\*>\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+)\s*\)\s*;$",
        fb_clean[0],
    )
    if not m_fb:
        return None
    buf, dst_s, gt, goff_s = m_fb.group(1), m_fb.group(2).strip(), m_fb.group(3), m_fb.group(4).strip()
    has_cp_async = False
    if cuda_lines is not None:
        cu_clean = [l.strip() for l in cuda_lines if l.strip() and not l.strip().startswith("#pragma")]
        if len(cu_clean) != 1:
            return None
        m_cp = re.match(
            r"^bean_cp_async_cg_16_unpred\(\s*&([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\]\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+)\s*\)\s*;$",
            cu_clean[0],
        )
        if not m_cp:
            return None
        if m_cp.group(1) != buf or m_cp.group(2).strip() != dst_s or m_cp.group(3) != gt or m_cp.group(4).strip() != goff_s:
            return None
        has_cp_async = True
    dst_l = parse_target_expr_to_lean(dst_s, in_offset=False)
    goff_l = parse_target_expr_to_lean(goff_s, in_offset=True)
    if dst_l == "TargetExpr.unknown" or goff_l == "TargetExpr.unknown":
        return None
    zero_e = "(TargetExpr.litI 0)"
    return (
        f"{{ bufName := {_lean_str(buf)}, dstBaseExpr := {dst_l}, "
        f"gmemTensor := {_lean_str(gt)}, gmemOffExpr := {goff_l}, "
        f"rowValidExpr := (TargetExpr.litB true), colBaseExpr := {zero_e}, colBoundExpr := {zero_e}, "
        f"elems16 := 8, alignedGuard := none, "
        f"hasCpAsync := {'true' if has_cp_async else 'false'}, fallbackOk := true, unpredicated := true }}"
    )


def _parse_async_copy_block(cuda_lines: Optional[List[str]], fb_lines: List[str]) -> Optional[str]:
    """Parse `KAsyncCopyG2S` (both CUDA cp.async+fallback and ROCm fallback) -> Lean `TargetAsyncCopySpec`."""
    fb = _parse_async_fallback_block(fb_lines)
    if fb is None:
        return None
    buf, dst_s, gt, goff_s, rv_s, cb_s, cbd_s, elems16 = fb
    al_guard: Optional[str] = None
    has_cp_async = False
    col_predicated = False
    cp_pred_l: Optional[str] = None
    if cuda_lines is not None:
        clean = [l.strip() for l in cuda_lines if l.strip() and not l.strip().startswith("#pragma")]
        if len(clean) < 7:
            return None
        m_if_std = re.match(
            r"^if\s*\(\s*(?:false|\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*&&\s*\(\((.+)\)\s*\+\s*(\d+)\s*<=\s*\((.+)\)\))\s*\)\s*\{$",
            clean[0],
        )
        m_if_cp = re.match(
            r"^if\s*\(\s*(?:false|\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\))\s*\)\s*\{$",
            clean[0],
        )
        if m_if_std:
            if m_if_std.group(1) is not None:
                al_guard = m_if_std.group(1)
                if int(m_if_std.group(3)) != elems16:
                    return None
                if m_if_std.group(2).strip() != cb_s or m_if_std.group(4).strip() != cbd_s:
                    return None
            m_cp = re.match(
                r"^bean_cp_async_cg_16\(\s*&([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\]\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+)\s*,\s*\((.+)\)\s*\)\s*;$",
                clean[1],
            )
            if not m_cp:
                return None
            if m_cp.group(1) != buf or m_cp.group(2).strip() != dst_s or m_cp.group(3) != gt:
                return None
            if m_cp.group(4).strip() != goff_s or m_cp.group(5).strip() != rv_s:
                return None
        elif m_if_cp:
            col_predicated = True
            al_guard = m_if_cp.group(1)
            m_call = re.match(r"^bean_cp_async_cg_16\((.+)\)\s*;$", clean[1])
            if not m_call:
                return None
            cp_args = _split_top_level_args(m_call.group(1))
            if len(cp_args) != 3:
                return None
            m_a0 = re.match(r"^&([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\]$", cp_args[0].strip())
            m_a1 = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+)$", cp_args[1].strip())
            if not (m_a0 and m_a1):
                return None
            if m_a0.group(1) != buf or m_a0.group(2).strip() != dst_s or m_a1.group(1) != gt or m_a1.group(2).strip() != goff_s:
                return None
            cp_pred_l = parse_target_expr_to_lean(cp_args[2].strip(), in_offset=False)
            if cp_pred_l == "TargetExpr.unknown":
                return None
        else:
            return None
        if not re.match(r"^\}\s*else\s*\{$", clean[2]) or clean[-1] != "}":
            return None
        # Verify the inline else-tail matches the exact same fallback!
        tail_fb = _parse_async_fallback_block(clean[3:-1])
        if tail_fb != fb:
            return None
        has_cp_async = True
    try:
        dst_l = parse_target_expr_to_lean(dst_s, in_offset=False)
        goff_l = parse_target_expr_to_lean(goff_s, in_offset=True)
        rv_l = parse_target_expr_to_lean(rv_s, in_offset=False)
        cb_l = parse_target_expr_to_lean(cb_s, in_offset=False)
        cbd_l = parse_target_expr_to_lean(cbd_s, in_offset=False)
    except ValueError:
        return None
    al_l = _lean_opt(None if al_guard is None else _lean_str(al_guard))
    cp_pred_opt = _lean_opt(cp_pred_l)
    return (
        f"{{ bufName := {_lean_str(buf)}, dstBaseExpr := {dst_l}, "
        f"gmemTensor := {_lean_str(gt)}, gmemOffExpr := {goff_l}, "
        f"rowValidExpr := {rv_l}, colBaseExpr := {cb_l}, colBoundExpr := {cbd_l}, "
        f"elems16 := {elems16}, alignedGuard := {al_l}, "
        f"hasCpAsync := {'true' if has_cp_async else 'false'}, fallbackOk := true, "
        f"colPredicated := {'true' if col_predicated else 'false'}, "
        f"cpAsyncPredExpr := {cp_pred_opt} }}"
    )


def _lean_loop_hdr(parsed: Tuple[str, str, str, str, str]) -> str:
    v, s, e, st, cmp_op = parsed
    return f"{{ var := {_lean_str(v)}, start := {s}, cmp := {_lean_str(cmp_op)}, endE := {e}, step := {st} }}"


def _parse_for_line(line: str, expect_brace: bool) -> Optional[Tuple[str, str, str, str, str]]:
    """Parse `for (<hdr>) {` (if `expect_brace`) or `for (<hdr>)` (if not)."""
    if not line.startswith("for "):
        return None
    open_p = line.find("(")
    if open_p < 0:
        return None
    try:
        hdr, close_p = _extract_balanced_parens(line, open_p)
    except ValueError:
        return None
    tail = line[close_p + 1 :].strip()
    if expect_brace:
        if tail != "{":
            return None
    else:
        if tail != "":
            return None
    return _parse_for_header(hdr)


def _parse_tc_mma_grid_ptx(lines: List[str], arch_min: int = 800) -> Optional[Tuple[int, int, str]]:
    """Exhaustive, line-by-line fail-closed parser for the CUDA `sm_80+` / `sm_89+` PTX branch of `KTcMmaGrid`.
    Supports SMEM `ldmatrix`, packed-F32 SMEM, register-resident `reg_a_array` (`_q_frag` / `_p_frag`),
    in-place `reg_a_from_f32_acc` (`S_acc_...`), `ldmatrix.x4` / `ldmatrix.x4.trans` ping-pong (`__kv[2][4]`),
    transposed `ldmatrix_x2_trans` (`sV`), and 1-byte `m16n8k32` INT8/FP8 MMA!
    Rejects ANY inserted, missing, or unrecognised statement anywhere in the branch!"""
    clean = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#pragma")]
    n = len(clean)
    if n < 10:
        return None
    idx = 0
    m_fa = re.match(r"^unsigned int\s+__fA\[(\d+)\]\[(\d+)\]\s*;$", clean[idx])
    idx += 1
    if not m_fa:
        return None
    wm_t, a_regs = int(m_fa.group(1)), int(m_fa.group(2))
    m_fb = re.match(r"^unsigned int\s+__fB\[(\d+)\]\[(\d+)\]\s*;$", clean[idx]) if idx < n else None
    has_fb_arr = m_fb is not None
    if has_fb_arr:
        wn_t, b_regs = int(m_fb.group(1)), int(m_fb.group(2))
        idx += 1
    else:
        wn_t, b_regs = 0, 2

    zero_e = "(TargetExpr.litI 0)"
    zero_hdr = f"{{ var := \"\", start := {zero_e}, cmp := \"\", endE := {zero_e}, step := {zero_e} }}"
    rA_l = k8A_l = a_idx_l = rB_l = k8B_l = b_idx_l = zero_e
    r0_l = r1_l = rb_l = zero_e
    ldmA_fn = ldmA_dst = a_buf = ldmB_fn = ldmB_dst = b_buf = ""
    packA_l: List[str] = []
    packB_l: List[str] = []
    reg_a_arr = ""
    reg_a_f32_arr = ""
    reg_a_copies: List[str] = []
    kt_shift = 4
    trans_b = False
    use_ldm = False

    # A fragment loading: `reg_a_array` / `reg_a_from_f32_acc` OR `for (int __tm = ...)`
    m_kt = re.match(r"^int\s+__kt\s*=\s*\(__ks\s*>>\s*(4|5)\)\s*;$", clean[idx]) if idx < n else None
    if m_kt:
        kt_shift = int(m_kt.group(1))
        a_loop_s = zero_hdr
        idx += 1
        for _ in range(a_regs):
            if idx >= n:
                return None
            m_rc = re.match(r"^(__fA\[0\]\[\d+\])\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\[__kt\]\[(\d+)\]\s*;$", clean[idx])
            m_f32 = re.match(
                r"^(__fA\[0\]\[\d+\])\s*=\s*__float_as_uint\(\s*([A-Za-z_][A-Za-z0-9_]*)\[0\]\[([^\]]+)\]\[(\d+)\]\s*\)\s*;$",
                clean[idx],
            )
            if m_rc:
                if reg_a_f32_arr:
                    return None
                if not reg_a_arr:
                    reg_a_arr = m_rc.group(2)
                elif reg_a_arr != m_rc.group(2):
                    return None
                pe_l = parse_target_expr_to_lean(f"{m_rc.group(2)}[__kt][{m_rc.group(3)}]")
                if pe_l == "TargetExpr.unknown":
                    return None
                reg_a_copies.append(f"({_lean_str(m_rc.group(1))}, {pe_l})")
                idx += 1
            elif m_f32:
                if reg_a_arr:
                    return None
                if not reg_a_f32_arr:
                    reg_a_f32_arr = m_f32.group(2)
                elif reg_a_f32_arr != m_f32.group(2):
                    return None
                rhs_s = clean[idx].split("=", 1)[1].rstrip(";").strip()
                pe_l = parse_target_expr_to_lean(rhs_s)
                if pe_l == "TargetExpr.unknown":
                    return None
                reg_a_copies.append(f"({_lean_str(m_f32.group(1))}, {pe_l})")
                idx += 1
            else:
                return None
    else:
        a_loop = _parse_for_line(clean[idx], expect_brace=True)
        if a_loop is None:
            return None
        a_loop_s = _lean_loop_hdr(a_loop)
        idx += 1
        if idx < n and clean[idx].startswith("int __rA = "):
            use_ldm = True
            if idx + 3 >= n:
                return None
            m_ra = re.match(r"^int\s+__rA\s*=\s*(.+)\s*;$", clean[idx])
            m_ka = re.match(r"^int\s+__k(?:8|16)A\s*=\s*(.+)\s*;$", clean[idx + 1])
            m_la = re.match(
                r"^(bean_ldmatrix_x(?:4|2))\(\s*(__fA\[__tm\])\s*,\s*&([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]\s*\)\s*;$",
                clean[idx + 2],
            )
            if not (m_ra and m_ka and m_la and clean[idx + 3] == "}"):
                return None
            ldmA_fn, ldmA_dst, a_buf = m_la.group(1), m_la.group(2), m_la.group(3)
            rA_l = parse_target_expr_to_lean(m_ra.group(1))
            k8A_l = parse_target_expr_to_lean(m_ka.group(1))
            a_idx_l = parse_target_expr_to_lean(m_la.group(4))
            if "TargetExpr.unknown" in (rA_l, k8A_l, a_idx_l):
                return None
            idx += 4
        else:
            if idx + a_regs + 1 >= n:
                return None
            m_r01 = re.match(r"^int\s+__r0\s*=\s*(.+?)\s*,\s*__r1\s*=\s*(.+)\s*;$", clean[idx])
            if not m_r01:
                return None
            r0_l = parse_target_expr_to_lean(m_r01.group(1))
            r1_l = parse_target_expr_to_lean(m_r01.group(2))
            if "TargetExpr.unknown" in (r0_l, r1_l):
                return None
            idx += 1
            for _ in range(a_regs):
                m_pa = re.match(r"^(__fA\[__tm\]\[\d+\])\s*=\s*(.+)\s*;$", clean[idx])
                if not m_pa:
                    return None
                pe_l = parse_target_expr_to_lean(m_pa.group(2))
                if pe_l == "TargetExpr.unknown":
                    return None
                packA_l.append(f"({_lean_str(m_pa.group(1))}, {pe_l})")
                idx += 1
            if idx >= n or clean[idx] != "}":
                return None
            idx += 1

    def _parse_mma_triple(start_i: int) -> Optional[Tuple[str, List[str], List[str]]]:
        if start_i + 3 > n:
            return None
        m_a = re.match(r'^asm volatile\("([^"]+)"$', clean[start_i])
        m_o = re.match(r'^:\s*(.+)$', clean[start_i + 1])
        m_i = re.match(r'^:\s*(.+)\)\s*;$', clean[start_i + 2])
        if not (m_a and m_o and m_i):
            return None
        outs: List[str] = []
        for op in _split_top_level_args(m_o.group(1)):
            mo = re.match(r'^"\+(?:f|r)"\(([^)]+)\)$', op.strip())
            if not mo:
                return None
            outs.append(mo.group(1))
        ins: List[str] = []
        for ip in _split_top_level_args(m_i.group(1)):
            mi = re.match(r'^"r"\(([^)]+)\)$', ip.strip())
            if not mi:
                return None
            ins.append(mi.group(1))
        if len(outs) != 4 or len(ins) not in (3, 6):
            return None
        return m_a.group(1), outs, ins

    # Branch A: `ldmatrix.x4` / `ldmatrix.x4.trans` 2-slot ping-pong (`unsigned int __kv[2][4];`)
    # Supports 1+ sequential B-targets reusing `__fA` (for shared-A dual/multi-contract fusion!).
    if not has_fb_arr:
        if idx >= n or clean[idx] != "unsigned int __kv[2][4];":
            return None
        idx += 1
        x4_targets: List[Dict[str, Any]] = []
        while idx < n:
            if idx + 15 > n:
                return None
            if clean[idx] != "{" or clean[idx + 4] != "}":
                return None
            m_rb0 = re.match(r"^int\s+__rB\s*=\s*(.+)\s*;$", clean[idx + 1])
            m_kb0 = re.match(r"^int\s+__(?:k8B|n8B)\s*=\s*(.+)\s*;$", clean[idx + 2])
            m_lb0 = re.match(
                r"^(bean_ldmatrix_x4(?:_trans)?)\(\s*(__kv\[0\])\s*,\s*&([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]\s*\)\s*;$",
                clean[idx + 3],
            )
            if not (m_rb0 and m_kb0 and m_lb0):
                return None
            t_ldmB_fn, t_ldmB_dst, t_b_buf = m_lb0.group(1), m_lb0.group(2), m_lb0.group(3)
            t_trans_b = (t_ldmB_fn == "bean_ldmatrix_x4_trans")
            t_rB_l = parse_target_expr_to_lean(m_rb0.group(1))
            t_k8B_l = parse_target_expr_to_lean(m_kb0.group(1))
            t_b_idx_l = parse_target_expr_to_lean(m_lb0.group(4))
            idx += 5

            pp_loop = _parse_for_line(clean[idx], expect_brace=True)
            if pp_loop is None:
                return None
            m_np = re.match(r"^\(TargetExpr\.litI (\d+)\)$", pp_loop[2])
            if not m_np:
                return None
            t_wn_t = 2 * int(m_np.group(1))
            if wn_t == 0:
                wn_t = t_wn_t
            elif wn_t != t_wn_t:
                return None
            idx += 1

            m_ppif = re.match(r"^if\s*\((.+)\)\s*\{$", clean[idx])
            if not m_ppif:
                return None
            pp_cond_l = parse_target_expr_to_lean(m_ppif.group(1))
            idx += 1

            if idx + 6 > n or clean[idx] != "{" or clean[idx + 4] != "}" or clean[idx + 5] != "}":
                return None
            m_rb1 = re.match(r"^int\s+__rB\s*=\s*(.+)\s*;$", clean[idx + 1])
            m_kb1 = re.match(r"^int\s+__(?:k8B|n8B)\s*=\s*(.+)\s*;$", clean[idx + 2])
            m_lb1 = re.match(
                r"^(bean_ldmatrix_x4(?:_trans)?)\(\s*(__kv\[[^\]]+\])\s*,\s*&([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]\s*\)\s*;$",
                clean[idx + 3],
            )
            if not (m_rb1 and m_kb1 and m_lb1):
                return None
            if m_lb1.group(1) != t_ldmB_fn or m_lb1.group(3) != t_b_buf:
                return None
            pp_rb_l = parse_target_expr_to_lean(m_rb1.group(1))
            pp_kb_l = parse_target_expr_to_lean(m_kb1.group(1))
            pp_dst = m_lb1.group(2)
            pp_idx_l = parse_target_expr_to_lean(m_lb1.group(4))
            idx += 6

            if idx >= n:
                return None
            m_cur = re.match(r"^int\s+__cur\s*=\s*(.+)\s*;$", clean[idx])
            if not m_cur:
                return None
            pp_cur_l = parse_target_expr_to_lean(m_cur.group(1))
            idx += 1

            if idx < n and clean[idx].startswith("for "):
                if idx + 9 > n:
                    return None
                pp_m_loop = _parse_for_line(clean[idx], expect_brace=True)
                if pp_m_loop is None:
                    return None
                pp_m_loop_s = _lean_loop_hdr(pp_m_loop)
                t1 = _parse_mma_triple(idx + 1)
                t2 = _parse_mma_triple(idx + 4)
                if t1 is None or t2 is None or clean[idx + 7] != "}" or clean[idx + 8] != "}":
                    return None
                ptx_asm, m_outs, m_ins = t1
                ptx_asm2, m_outs2, m_ins2 = t2
                m_acc = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[__tm\]\[2 \* __tp\]\[0\]$", m_outs[0])
                idx += 9
            else:
                if idx + 7 > n:
                    return None
                pp_m_loop_s = zero_hdr
                t1 = _parse_mma_triple(idx)
                t2 = _parse_mma_triple(idx + 3)
                if t1 is None or t2 is None or clean[idx + 6] != "}":
                    return None
                ptx_asm, m_outs, m_ins = t1
                ptx_asm2, m_outs2, m_ins2 = t2
                m_acc = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[0\]\[2 \* __tp\]\[0\]$", m_outs[0])
                idx += 7
            if not m_acc:
                return None
            if "TargetExpr.unknown" in (t_rB_l, t_k8B_l, t_b_idx_l, pp_cond_l, pp_rb_l, pp_kb_l, pp_idx_l, pp_cur_l):
                return None
            x4_targets.append({
                "ldmB_fn": t_ldmB_fn, "ldmB_dst": t_ldmB_dst, "b_buf": t_b_buf, "trans_b": t_trans_b,
                "rB_l": t_rB_l, "k8B_l": t_k8B_l, "b_idx_l": t_b_idx_l,
                "pp_loop": _lean_loop_hdr(pp_loop), "pp_cond_l": pp_cond_l,
                "pp_rb_l": pp_rb_l, "pp_kb_l": pp_kb_l, "pp_dst": pp_dst, "pp_idx_l": pp_idx_l,
                "pp_cur_l": pp_cur_l, "pp_m_loop_s": pp_m_loop_s,
                "ptx_asm": ptx_asm, "m_outs": m_outs, "m_ins": m_ins,
                "ptx_asm2": ptx_asm2, "m_outs2": m_outs2, "m_ins2": m_ins2,
                "acc_arr": m_acc.group(1),
            })
        if not x4_targets:
            return None
        use_ldm = True
        p0 = x4_targets[0]
        extra_x4_l = [
            (
                f"{{ mmaInner := {et['pp_m_loop_s']}, "
                f"rBExpr := {et['rB_l']}, k8BExpr := {et['k8B_l']}, "
                f"ldmBFn := {_lean_str(et['ldmB_fn'])}, ldmBDst := {_lean_str(et['ldmB_dst'])}, "
                f"bLoadBuf := {_lean_str(et['b_buf'])}, bLoadIdx := {et['b_idx_l']}, "
                f"ptxAsm := {_lean_str(et['ptx_asm'])}, accArray := {_lean_str(et['acc_arr'])}, "
                f"mmaOuts := {_lean_list([_lean_str(o) for o in et['m_outs']])}, "
                f"mmaIns := {_lean_list([_lean_str(x) for x in et['m_ins']])}, "
                f"transB := {'true' if et['trans_b'] else 'false'}, "
                f"ppPrefetchRB := {et['pp_rb_l']}, ppPrefetchK8B := {et['pp_kb_l']}, "
                f"ppPrefetchDst := {_lean_str(et['pp_dst'])}, ppPrefetchIdx := {et['pp_idx_l']}, "
                f"ppLoop := {et['pp_loop']}, ppCond := {et['pp_cond_l']}, ppCurExpr := {et['pp_cur_l']}, "
                f"ptxAsm2 := {_lean_str(et['ptx_asm2'])}, "
                f"mmaOuts2 := {_lean_list([_lean_str(o) for o in et['m_outs2']])}, "
                f"mmaIns2 := {_lean_list([_lean_str(x) for x in et['m_ins2']])} }}"
            )
            for et in x4_targets[1:]
        ]
        return wm_t, wn_t, (
            f"{{ useLdmatrix := true, aRegs := {a_regs}, bRegs := {b_regs}, "
            f"aLoop := {a_loop_s}, bLoop := {zero_hdr}, "
            f"mmaOuter := {zero_hdr}, mmaInner := {p0['pp_m_loop_s']}, "
            f"rAExpr := {rA_l}, k8AExpr := {k8A_l}, ldmAFn := {_lean_str(ldmA_fn)}, ldmADst := {_lean_str(ldmA_dst)}, "
            f"aLoadBuf := {_lean_str(a_buf)}, aLoadIdx := {a_idx_l}, "
            f"rBExpr := {p0['rB_l']}, k8BExpr := {p0['k8B_l']}, ldmBFn := {_lean_str(p0['ldmB_fn'])}, ldmBDst := {_lean_str(p0['ldmB_dst'])}, "
            f"bLoadBuf := {_lean_str(p0['b_buf'])}, bLoadIdx := {p0['b_idx_l']}, "
            f"r0Expr := {r0_l}, r1Expr := {r1_l}, rbExpr := {rb_l}, "
            f"packAExprs := {_lean_list(packA_l)}, packBExprs := {_lean_list(packB_l)}, "
            f"fragReuse := \"mn\", ptxAsm := {_lean_str(p0['ptx_asm'])}, accArray := {_lean_str(p0['acc_arr'])}, "
            f"mmaOuts := {_lean_list([_lean_str(o) for o in p0['m_outs']])}, "
            f"mmaIns := {_lean_list([_lean_str(x) for x in p0['m_ins']])}, "
            f"regAArray := {_lean_str(reg_a_arr)}, regACopies := {_lean_list(reg_a_copies)}, "
            f"transB := {'true' if p0['trans_b'] else 'false'}, ptxArchMin := {arch_min}, "
            f"regAFromF32Acc := {_lean_str(reg_a_f32_arr)}, useLdmatrixX4PingPong := true, "
            f"ppPrefetchRB := {p0['pp_rb_l']}, ppPrefetchK8B := {p0['pp_kb_l']}, "
            f"ppPrefetchDst := {_lean_str(p0['pp_dst'])}, ppPrefetchIdx := {p0['pp_idx_l']}, "
            f"ppLoop := {p0['pp_loop']}, ppCond := {p0['pp_cond_l']}, ppCurExpr := {p0['pp_cur_l']}, "
            f"ptxAsm2 := {_lean_str(p0['ptx_asm2'])}, "
            f"mmaOuts2 := {_lean_list([_lean_str(o) for o in p0['m_outs2']])}, "
            f"mmaIns2 := {_lean_list([_lean_str(x) for x in p0['m_ins2']])}, "
            f"extraBTargets := {_lean_list(extra_x4_l)} }}"
        )

    # Branch B: standard `for (int __tn = ...)` B fragment loading loop + MMA loops (1+ B-targets!)
    std_targets: List[Dict[str, Any]] = []
    while idx < n:
        b_loop = _parse_for_line(clean[idx], expect_brace=True)
        if b_loop is None:
            return None
        idx += 1
        t_ldmB_fn = t_ldmB_dst = t_b_buf = ""
        t_trans_b = False
        t_rB_l = t_k8B_l = t_b_idx_l = t_rb_l = zero_e
        t_packB_l: List[str] = []
        if idx + 3 < n and clean[idx].startswith("int __rB = "):
            use_ldm = True
            m_rb = re.match(r"^int\s+__rB\s*=\s*(.+)\s*;$", clean[idx])
            m_kb = re.match(r"^int\s+__(?:k8B|k16B|n8B)\s*=\s*(.+)\s*;$", clean[idx + 1])
            m_lb = re.match(
                r"^(bean_ldmatrix_x(?:2_trans|2|1))\(\s*(__fB\[__tn\](?:\[0\])?)\s*,\s*&([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]\s*\)\s*;$",
                clean[idx + 2],
            )
            if not (m_rb and m_kb and m_lb and clean[idx + 3] == "}"):
                return None
            t_ldmB_fn, t_ldmB_dst, t_b_buf = m_lb.group(1), m_lb.group(2), m_lb.group(3)
            t_trans_b = (t_ldmB_fn == "bean_ldmatrix_x2_trans")
            t_rB_l = parse_target_expr_to_lean(m_rb.group(1))
            t_k8B_l = parse_target_expr_to_lean(m_kb.group(1))
            t_b_idx_l = parse_target_expr_to_lean(m_lb.group(4))
            if "TargetExpr.unknown" in (t_rB_l, t_k8B_l, t_b_idx_l):
                return None
            idx += 4
        elif idx + b_regs + 2 < n and clean[idx].startswith("int __cB = "):
            m_cb = re.match(r"^int\s+__cB\s*=\s*(.+)\s*;$", clean[idx])
            m_k0b = re.match(r"^int\s+__k0B\s*=\s*(.+)\s*;$", clean[idx + 1])
            if not (m_cb and m_k0b):
                return None
            t_trans_b = True
            t_rB_l = parse_target_expr_to_lean(m_cb.group(1))
            t_k8B_l = parse_target_expr_to_lean(m_k0b.group(1))
            if "TargetExpr.unknown" in (t_rB_l, t_k8B_l):
                return None
            idx += 2
            for _ in range(b_regs):
                m_pb = re.match(r"^(__fB\[__tn\]\[\d+\])\s*=\s*(.+)\s*;$", clean[idx])
                if not m_pb:
                    return None
                pe_l = parse_target_expr_to_lean(m_pb.group(2))
                if pe_l == "TargetExpr.unknown":
                    return None
                t_packB_l.append(f"({_lean_str(m_pb.group(1))}, {pe_l})")
                idx += 1
            if idx >= n or clean[idx] != "}":
                return None
            idx += 1
        else:
            if idx + b_regs + 1 >= n:
                return None
            m_rb = re.match(r"^int\s+__rb\s*=\s*(.+)\s*;$", clean[idx])
            if not m_rb:
                return None
            t_rb_l = parse_target_expr_to_lean(m_rb.group(1))
            if t_rb_l == "TargetExpr.unknown":
                return None
            idx += 1
            for _ in range(b_regs):
                m_pb = re.match(r"^(__fB\[__tn\]\[\d+\])\s*=\s*(.+)\s*;$", clean[idx])
                if not m_pb:
                    return None
                pe_l = parse_target_expr_to_lean(m_pb.group(2))
                if pe_l == "TargetExpr.unknown":
                    return None
                t_packB_l.append(f"({_lean_str(m_pb.group(1))}, {pe_l})")
                idx += 1
            if idx >= n or clean[idx] != "}":
                return None
            idx += 1

        if idx + 5 > n:
            return None
        mma_outer = _parse_for_line(clean[idx], expect_brace=False)
        mma_inner = _parse_for_line(clean[idx + 1], expect_brace=False)
        if mma_outer is None or mma_inner is None:
            return None
        if mma_outer[0] == "__tm" and mma_inner[0] == "__tn":
            frag_reuse = "mn"
        elif mma_outer[0] == "__tn" and mma_inner[0] == "__tm":
            frag_reuse = "nm"
        else:
            return None
        triple = _parse_mma_triple(idx + 2)
        if triple is None:
            return None
        ptx_asm, m_outs, m_ins = triple
        m_acc = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[__tm\]\[__tn\]\[0\]$", m_outs[0])
        if not m_acc:
            return None
        idx += 5
        std_targets.append({
            "b_loop": _lean_loop_hdr(b_loop), "mma_outer": _lean_loop_hdr(mma_outer), "mma_inner": _lean_loop_hdr(mma_inner),
            "rB_l": t_rB_l, "k8B_l": t_k8B_l, "ldmB_fn": t_ldmB_fn, "ldmB_dst": t_ldmB_dst,
            "b_buf": t_b_buf, "b_idx_l": t_b_idx_l, "rb_l": t_rb_l, "packB_l": t_packB_l,
            "frag_reuse": frag_reuse, "ptx_asm": ptx_asm, "acc_arr": m_acc.group(1),
            "m_outs": m_outs, "m_ins": m_ins, "trans_b": t_trans_b,
        })
    if not std_targets:
        return None
    p0 = std_targets[0]
    extra_std_l = [
        (
            f"{{ bLoop := {et['b_loop']}, mmaOuter := {et['mma_outer']}, mmaInner := {et['mma_inner']}, "
            f"rBExpr := {et['rB_l']}, k8BExpr := {et['k8B_l']}, ldmBFn := {_lean_str(et['ldmB_fn'])}, ldmBDst := {_lean_str(et['ldmB_dst'])}, "
            f"bLoadBuf := {_lean_str(et['b_buf'])}, bLoadIdx := {et['b_idx_l']}, rbExpr := {et['rb_l']}, "
            f"packBExprs := {_lean_list(et['packB_l'])}, fragReuse := {_lean_str(et['frag_reuse'])}, "
            f"ptxAsm := {_lean_str(et['ptx_asm'])}, accArray := {_lean_str(et['acc_arr'])}, "
            f"mmaOuts := {_lean_list([_lean_str(o) for o in et['m_outs']])}, "
            f"mmaIns := {_lean_list([_lean_str(x) for x in et['m_ins']])}, "
            f"transB := {'true' if et['trans_b'] else 'false'} }}"
        )
        for et in std_targets[1:]
    ]
    return wm_t, wn_t, (
        f"{{ useLdmatrix := {'true' if use_ldm else 'false'}, aRegs := {a_regs}, bRegs := {b_regs}, "
        f"aLoop := {a_loop_s}, bLoop := {p0['b_loop']}, "
        f"mmaOuter := {p0['mma_outer']}, mmaInner := {p0['mma_inner']}, "
        f"rAExpr := {rA_l}, k8AExpr := {k8A_l}, ldmAFn := {_lean_str(ldmA_fn)}, ldmADst := {_lean_str(ldmA_dst)}, "
        f"aLoadBuf := {_lean_str(a_buf)}, aLoadIdx := {a_idx_l}, "
        f"rBExpr := {p0['rB_l']}, k8BExpr := {p0['k8B_l']}, ldmBFn := {_lean_str(p0['ldmB_fn'])}, ldmBDst := {_lean_str(p0['ldmB_dst'])}, "
        f"bLoadBuf := {_lean_str(p0['b_buf'])}, bLoadIdx := {p0['b_idx_l']}, "
        f"r0Expr := {r0_l}, r1Expr := {r1_l}, rbExpr := {p0['rb_l']}, "
        f"packAExprs := {_lean_list(packA_l)}, packBExprs := {_lean_list(p0['packB_l'])}, "
        f"fragReuse := {_lean_str(p0['frag_reuse'])}, ptxAsm := {_lean_str(p0['ptx_asm'])}, accArray := {_lean_str(p0['acc_arr'])}, "
        f"mmaOuts := {_lean_list([_lean_str(o) for o in p0['m_outs']])}, "
        f"mmaIns := {_lean_list([_lean_str(x) for x in p0['m_ins']])}, "
        f"regAArray := {_lean_str(reg_a_arr)}, regACopies := {_lean_list(reg_a_copies)}, "
        f"transB := {'true' if p0['trans_b'] else 'false'}, ptxArchMin := {arch_min}, "
        f"regAFromF32Acc := {_lean_str(reg_a_f32_arr)}, ktShift := {kt_shift}, "
        f"extraBTargets := {_lean_list(extra_std_l)} }}"
    )


def _parse_tc_mma_grid_fma(lines: List[str]) -> Optional[Tuple[int, int, str]]:
    """Exhaustive, line-by-line fail-closed parser for the portable `<sm_80` / `<sm_89` / ROCm FMA branch of `KTcMmaGrid`.
    Supports standard SMEM A/B, register-resident `reg_a_array` (`__shfl_sync` / `__shfl`),
    in-place `reg_a_from_f32_acc`, transposed `sV`, and exact INT8 (`int` += `*`) / FP8 dequant fallbacks!"""
    clean = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#pragma")]
    n = len(clean)
    if n < 20 or clean[-1] != "}":
        return None
    kk_loop = _parse_for_line(clean[0], expect_brace=True)
    if kk_loop is None:
        return None
    m_kcur = re.match(r"^int\s+__k_cur\s*=\s*(.+)\s*;$", clean[1])
    m_arrs = re.match(r"^(float|int)\s+__va0\[(\d+)\],\s*__va1\[\2\],\s*__vb0\[(\d+)\],\s*__vb1\[\3\]\s*;$", clean[2])
    if not m_kcur or not m_arrs:
        return None
    is_int8 = (m_arrs.group(1) == "int")
    wm_t, wn_t = int(m_arrs.group(2)), int(m_arrs.group(3))

    zero_e = "(TargetExpr.litI 0)"
    zero_hdr = f"{{ var := \"\", start := {zero_e}, cmp := \"\", endE := {zero_e}, step := {zero_e} }}"
    reg_a_arr = ""
    reg_a_f32_arr = ""
    reg_src_ln_l = zero_e
    reg_shfl0_l = zero_e
    reg_shfl1_l = zero_e
    reg_kt_shift = 4
    reg_bsh_l = zero_e
    r0_l = r1_l = zero_e
    idx = 3

    kcur_l = parse_target_expr_to_lean(m_kcur.group(1))
    if kcur_l == "TargetExpr.unknown":
        return None

    # A fragment load: either `reg_a_array` / `reg_a_from_f32_acc` shuffle (6 lines for 2B, 7 lines for 1B FP8) OR standard loop (5 lines)
    m_fkt = re.match(r"^int\s+__kt\s*=\s*\(__ks\s*>>\s*(4|5)\)\s*;$", clean[idx]) if idx < n else None
    if m_fkt:
        reg_kt_shift = int(m_fkt.group(1))
        is_1b_reg = (reg_kt_shift == 5)
        kk_half = "16" if is_1b_reg else "8"
        need_lines = 7 if is_1b_reg else 6
        if idx + need_lines > n:
            return None
        a_loop_s = zero_hdr
        m_sln = re.match(r"^int\s+__src_ln\s*=\s*(.+)\s*;$", clean[idx + 1])
        m_u0 = re.match(
            r"^unsigned int\s+__uA0\s*=\s*__shfl(?:_sync)?\((?:0xFFFFFFFFu,\s*)?\(\(__kk < " + kk_half + r"\) \? ([A-Za-z_][A-Za-z0-9_]*)\[__kt\]\[0\] : \1\[__kt\]\[2\]\),\s*__src_ln\)\s*;$",
            clean[idx + 2],
        )
        m_u1 = re.match(
            r"^unsigned int\s+__uA1\s*=\s*__shfl(?:_sync)?\((?:0xFFFFFFFFu,\s*)?\(\(__kk < " + kk_half + r"\) \? ([A-Za-z_][A-Za-z0-9_]*)\[__kt\]\[1\] : \1\[__kt\]\[3\]\),\s*__src_ln\)\s*;$",
            clean[idx + 3],
        )
        m_f0 = re.match(
            r"^unsigned int\s+__uA0\s*=\s*__shfl(?:_sync)?\((?:0xFFFFFFFFu,\s*)?\((.+)\),\s*__src_ln\)\s*;$",
            clean[idx + 2],
        )
        m_f1 = re.match(
            r"^unsigned int\s+__uA1\s*=\s*__shfl(?:_sync)?\((?:0xFFFFFFFFu,\s*)?\((.+)\),\s*__src_ln\)\s*;$",
            clean[idx + 3],
        )
        if is_1b_reg:
            m_bsh = re.match(r"^int\s+__bsh\s*=\s*(.+)\s*;$", clean[idx + 4])
            if not m_bsh:
                return None
            reg_bsh_l = parse_target_expr_to_lean(m_bsh.group(1))
            if reg_bsh_l == "TargetExpr.unknown":
                return None
            va_off = 5
        else:
            va_off = 4
        m_va0 = re.match(r"^__va0\[0\]\s*=\s*(.+)\s*;$", clean[idx + va_off])
        m_va1 = re.match(r"^__va1\[0\]\s*=\s*(.+)\s*;$", clean[idx + va_off + 1])
        if not (m_sln and m_va0 and m_va1):
            return None
        if m_u0 and m_u1 and m_u0.group(1) == m_u1.group(1):
            reg_a_arr = m_u0.group(1)
        elif (not is_1b_reg) and m_f0 and m_f1:
            mf_nm0 = re.search(r"__float_as_uint\(\s*([A-Za-z_][A-Za-z0-9_]*)\[", m_f0.group(1))
            mf_nm1 = re.search(r"__float_as_uint\(\s*([A-Za-z_][A-Za-z0-9_]*)\[", m_f1.group(1))
            if not (mf_nm0 and mf_nm1 and mf_nm0.group(1) == mf_nm1.group(1)):
                return None
            reg_a_f32_arr = mf_nm0.group(1)
            reg_shfl0_l = parse_target_expr_to_lean(m_f0.group(1))
            reg_shfl1_l = parse_target_expr_to_lean(m_f1.group(1))
            if "TargetExpr.unknown" in (reg_shfl0_l, reg_shfl1_l):
                return None
        else:
            return None
        reg_src_ln_l = parse_target_expr_to_lean(m_sln.group(1))
        va0_l = parse_target_expr_to_lean(m_va0.group(1))
        va1_l = parse_target_expr_to_lean(m_va1.group(1))
        if "TargetExpr.unknown" in (reg_src_ln_l, va0_l, va1_l):
            return None
        idx += need_lines
    else:
        if idx + 5 > n:
            return None
        a_loop = _parse_for_line(clean[idx], expect_brace=True)
        m_r01 = re.match(r"^int\s+__r0\s*=\s*(.+?)\s*,\s*__r1\s*=\s*(.+)\s*;$", clean[idx + 1])
        m_va0 = re.match(r"^__va0\[__tm\]\s*=\s*(.+)\s*;$", clean[idx + 2])
        m_va1 = re.match(r"^__va1\[__tm\]\s*=\s*(.+)\s*;$", clean[idx + 3])
        if not (a_loop and m_r01 and m_va0 and m_va1 and clean[idx + 4] == "}"):
            return None
        a_loop_s = _lean_loop_hdr(a_loop)
        r0_l = parse_target_expr_to_lean(m_r01.group(1))
        r1_l = parse_target_expr_to_lean(m_r01.group(2))
        va0_l = parse_target_expr_to_lean(m_va0.group(1))
        va1_l = parse_target_expr_to_lean(m_va1.group(1))
        if "TargetExpr.unknown" in (r0_l, r1_l, va0_l, va1_l):
            return None
        idx += 5

    # Remaining exact 13*K + 1 lines: K copies of (B load loop (5) + nested FMA loops (8)) + closing `}` (1)
    if (n - 1 - idx) <= 0 or (n - 1 - idx) % 13 != 0:
        return None
    fb_targets: List[Dict[str, Any]] = []
    while idx < n - 1:
        b_loop = _parse_for_line(clean[idx], expect_brace=True)
        m_c01 = re.match(r"^int\s+__c0\s*=\s*(.+?)\s*,\s*__c1\s*=\s*(.+)\s*;$", clean[idx + 1])
        m_vb0 = re.match(r"^__vb0\[__tn\]\s*=\s*(.+)\s*;$", clean[idx + 2])
        m_vb1 = re.match(r"^__vb1\[__tn\]\s*=\s*(.+)\s*;$", clean[idx + 3])
        if not (b_loop and m_c01 and m_vb0 and m_vb1 and clean[idx + 4] == "}"):
            return None
        idx += 5

        fma_m_loop = _parse_for_line(clean[idx], expect_brace=True)
        fma_n_loop = _parse_for_line(clean[idx + 1], expect_brace=True)
        if not (fma_m_loop and fma_n_loop and clean[idx + 6] == "}" and clean[idx + 7] == "}"):
            return None

        c0_l = parse_target_expr_to_lean(m_c01.group(1))
        c1_l = parse_target_expr_to_lean(m_c01.group(2))
        vb0_l = parse_target_expr_to_lean(m_vb0.group(1))
        vb1_l = parse_target_expr_to_lean(m_vb1.group(1))
        if "TargetExpr.unknown" in (c0_l, c1_l, vb0_l, vb1_l):
            return None

        fmas_l: List[str] = []
        acc_arr = ""
        for fl in clean[idx + 2 : idx + 6]:
            if is_int8:
                m_f = re.match(
                    r"^([A-Za-z_][A-Za-z0-9_]*\[[^\]]+\]\[[^\]]+\]\[\d+\])\s*\+=\s*([^*\s]+)\s*\*\s*([^;\s]+)\s*;$",
                    fl,
                )
                if not m_f:
                    return None
                dst_s, a_s, b_s, c_s = m_f.group(1), m_f.group(2), m_f.group(3), m_f.group(1)
            else:
                m_f = re.match(r"^([A-Za-z_][A-Za-z0-9_]*\[[^\]]+\]\[[^\]]+\]\[\d+\])\s*=\s*fmaf\((.+)\)\s*;$", fl)
                if not m_f:
                    return None
                dst_s = m_f.group(1)
                fargs = _split_top_level_args(m_f.group(2))
                if len(fargs) != 3:
                    return None
                a_s, b_s, c_s = fargs[0], fargs[1], fargs[2]
            m_an = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[", dst_s)
            if not m_an:
                return None
            if not acc_arr:
                acc_arr = m_an.group(1)
            elif acc_arr != m_an.group(1):
                return None
            d_l = parse_target_expr_to_lean(dst_s)
            a_l = parse_target_expr_to_lean(a_s)
            b_l = parse_target_expr_to_lean(b_s)
            c_l = parse_target_expr_to_lean(c_s)
            if "TargetExpr.unknown" in (d_l, a_l, b_l, c_l):
                return None
            fmas_l.append(f"({d_l}, {a_l}, {b_l}, {c_l})")
        idx += 8
        fb_targets.append({
            "b_loop": _lean_loop_hdr(b_loop), "c0_l": c0_l, "c1_l": c1_l,
            "vb0_l": vb0_l, "vb1_l": vb1_l,
            "fma_m_loop": _lean_loop_hdr(fma_m_loop), "fma_n_loop": _lean_loop_hdr(fma_n_loop),
            "acc_arr": acc_arr, "fmas_l": fmas_l,
        })
    if not fb_targets:
        return None
    f0 = fb_targets[0]
    extra_fb_l = [
        (
            f"{{ bLoop := {ef['b_loop']}, c0Expr := {ef['c0_l']}, c1Expr := {ef['c1_l']}, "
            f"vb0Expr := {ef['vb0_l']}, vb1Expr := {ef['vb1_l']}, "
            f"fmaMLoop := {ef['fma_m_loop']}, fmaNLoop := {ef['fma_n_loop']}, "
            f"accArray := {_lean_str(ef['acc_arr'])}, fmas := {_lean_list(ef['fmas_l'])} }}"
        )
        for ef in fb_targets[1:]
    ]
    return wm_t, wn_t, (
        f"{{ kkLoop := {_lean_loop_hdr(kk_loop)}, kCurExpr := {kcur_l}, "
        f"aLoop := {a_loop_s}, r0Expr := {r0_l}, r1Expr := {r1_l}, va0Expr := {va0_l}, va1Expr := {va1_l}, "
        f"bLoop := {f0['b_loop']}, c0Expr := {f0['c0_l']}, c1Expr := {f0['c1_l']}, vb0Expr := {f0['vb0_l']}, vb1Expr := {f0['vb1_l']}, "
        f"fmaMLoop := {f0['fma_m_loop']}, fmaNLoop := {f0['fma_n_loop']}, "
        f"accArray := {_lean_str(f0['acc_arr'])}, fmas := {_lean_list(f0['fmas_l'])}, "
        f"regAArray := {_lean_str(reg_a_arr)}, regASrcLn := {reg_src_ln_l}, "
        f"regAShfl0 := {reg_shfl0_l}, regAShfl1 := {reg_shfl1_l}, "
        f"isInt8 := {'true' if is_int8 else 'false'}, regAFromF32Acc := {_lean_str(reg_a_f32_arr)}, "
        f"regAKtShift := {reg_kt_shift}, regABsh := {reg_bsh_l}, "
        f"extraBTargets := {_lean_list(extra_fb_l)} }}"
    )


def _parse_tc_mma_grid_spec(hdr_str: str, inner_lines: List[str]) -> Optional[str]:
    """Parse `KTcMmaGrid` loop (`for (int __ks = ...)` -> Lean `TargetTcMmaGridSpec`)."""
    p_ks = _parse_for_header(hdr_str)
    if p_ks is None:
        return None
    ks_var, ks_s, ks_e, ks_st, ks_cmp = p_ks
    clean = [l.strip() for l in inner_lines if l.strip()]
    if len(clean) < 5:
        return None
    mo_no = _parse_mo_no_decl(clean[0])
    if mo_no is None:
        return None
    mo_l, no_l = mo_no
    rest = clean[1:]
    m_arch = re.match(r"^#if defined\(__CUDA_ARCH__\) && \(__CUDA_ARCH__ >= (800|890)\)$", rest[0]) if rest else None
    if m_arch:
        arch_min = int(m_arch.group(1))
        try:
            else_i = rest.index("#else")
            endif_i = rest.index("#endif")
        except ValueError:
            return None
        if not (0 < else_i < endif_i and endif_i == len(rest) - 1):
            return None
        p_ptx = _parse_tc_mma_grid_ptx(rest[1:else_i], arch_min=arch_min)
        p_fma = _parse_tc_mma_grid_fma(rest[else_i + 1 : endif_i])
        if p_ptx is None or p_fma is None:
            return None
        wm_t, wn_t, ptx_s = p_ptx
        wm_f, wn_f, fma_s = p_fma
        if wm_t != wm_f or wn_t != wn_f:
            return None
        ptx_opt = f"(some {ptx_s})"
    else:
        p_fma = _parse_tc_mma_grid_fma(rest)
        if p_fma is None:
            return None
        wm_t, wn_t, fma_s = p_fma
        ptx_opt = "none"
    return (
        f"{{ ksVar := {_lean_str(ks_var)}, ksStart := {ks_s}, ksCmp := {_lean_str(ks_cmp)}, "
        f"ksEnd := {ks_e}, ksStep := {ks_st}, moExpr := {mo_l}, noExpr := {no_l}, "
        f"wmTiles := {wm_t}, wnTiles := {wn_t}, ptxBranch := {ptx_opt}, fmaBranch := {fma_s} }}"
    )


def _is_canonical_boilerplate_line(ln: str) -> bool:
    if not ln or ln.startswith("//") or ln.startswith("#pragma"):
        return True
    if ln in (
        "bool __bean_fault = false;",
        "extern __shared__ float __bean_dyn_smem[];",
        "extern __shared__ __align__(16) unsigned char __bean_dyn_smem_raw[];",
        "if (__budget->start_ns == 0) __budget->start_ns = bean_now_ns();",
        "if (!bean_tick_step(__budget)) return;",
    ):
        return True
    if ln.startswith("__builtin_prefetch(") and ln.endswith(");"):
        return True
    if re.match(r"^if\s*\(\s*!std::isfinite\([A-Za-z_][A-Za-z0-9_]*\)\s*\)\s*\{\s*__budget->fault_code\s*=\s*3;\s*return;\s*\}$", ln):
        return True
    return False


def _split_lean_binop(expr_s: str, expected_op: str) -> Optional[Tuple[str, str]]:
    """Split `(TargetExpr.binop "<expected_op>" <lhs> <rhs>)` into `(lhs, rhs)` by balanced parens."""
    prefix = f'(TargetExpr.binop "{expected_op}" '
    if not (expr_s.startswith(prefix) and expr_s.endswith(")")):
        return None
    inner = expr_s[len(prefix):-1]
    parts: List[str] = []
    i = 0
    n = len(inner)
    while i < n:
        while i < n and inner[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        if inner[i] == "(":
            depth = 0
            in_str = False
            while i < n:
                ch = inner[i]
                if in_str:
                    if ch == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                i += 1
            if depth != 0:
                return None
            parts.append(inner[start:i])
        else:
            while i < n and not inner[i].isspace():
                i += 1
            parts.append(inner[start:i])
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def _expand_direct_u4_smem_lanes(sm_buf: str, sm_base_s: str, sm_dt: str) -> Optional[List[str]]:
    """Verify 16-byte alignment of `sm_base_s` for a direct `*reinterpret_cast<const uint4*>(&S[sm_base])`
    BF16/FP16 SMEM->GMEM copy and expand it into the 8 contiguous `TargetExpr` lane reads
    `(TargetExpr.cast "from_{bf16|f16}" (TargetExpr.index S (row*stride + ((col<<sh) + li))))`."""
    if sm_dt not in ("bf16", "f16"):
        return None
    sm_base_l = parse_target_expr_to_lean(sm_base_s, in_offset=False)
    if "TargetExpr.unknown" in sm_base_l:
        return None
    add_parts = _split_lean_binop(sm_base_l, "+")
    if add_parts is None:
        return None
    lhs_l, rhs_l = add_parts
    mul_parts = _split_lean_binop(lhs_l, "*")
    shl_parts = _split_lean_binop(rhs_l, "<<")
    if mul_parts is None or shl_parts is None:
        return None
    m_stride = re.match(r"^\(TargetExpr\.litI (\d+)\)$", mul_parts[1])
    m_shift = re.match(r"^\(TargetExpr\.litI (\d+)\)$", shl_parts[1])
    if not (m_stride and m_shift):
        return None
    stride_v, shift_v = int(m_stride.group(1)), int(m_shift.group(1))
    if stride_v <= 0 or (stride_v % 8 != 0) or shift_v < 3:
        return None
    from_cast = "from_bf16" if sm_dt == "bf16" else "from_f16"
    lanes: List[str] = []
    for li in range(8):
        idx_li = f'(TargetExpr.binop "+" {lhs_l} (TargetExpr.binop "+" {rhs_l} (TargetExpr.litI {li})))'
        lanes.append(f'(TargetExpr.cast "{from_cast}" (TargetExpr.index {_lean_str(sm_buf)} {idx_li}))')
    return lanes


class _TargetStmtParser:
    """Fail-closed structured statement parser for emitted CPU C++ / CUDA `.cu` / ROCm `.hip`
    kernel bodies -> Lean `List TargetStmt`."""

    def __init__(
        self,
        gmem_names: Set[str],
        launch_wave_size: int,
        prefer_512: bool = False,
        byte_ptrs: Optional[Set[str]] = None,
        u16_ptrs: Optional[Set[str]] = None,
    ):
        self.gmem_names = set(gmem_names)
        self.smem_names: Set[str] = set()
        self.u16_smem: Set[str] = set()
        self.smem_fp16_kind: Dict[str, str] = {}
        self.byte_ptrs: Set[str] = set(byte_ptrs) if byte_ptrs else set()
        self.u16_ptrs: Set[str] = set(u16_ptrs) if u16_ptrs else set()
        self.launch_wave_size = launch_wave_size
        self.prefer_512 = prefer_512

    def parse_block(self, lines: List[str]) -> List[str]:
        out: List[str] = []
        i = 0
        n = len(lines)
        while i < n:
            ln = lines[i].strip()
            if _is_canonical_boilerplate_line(ln):
                i += 1
                continue

            # 1. Dynamic SMEM declaration: `float* nm = __bean_dyn_smem + off;`
            #    OR typed 16B-aligned: `<T>* nm = reinterpret_cast<T*>(__bean_dyn_smem_raw + off);`
            m_dsm = re.match(r"^float\*\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*__bean_dyn_smem\s*\+\s*(\d+)\s*;$", ln)
            if m_dsm:
                nm, dyn_off = m_dsm.group(1), int(m_dsm.group(2))
                self.smem_names.add(nm)
                out.append(f"(TargetStmt.declSmem {_lean_str(nm)} true {dyn_off})")
                i += 1
                continue
            m_dsm_t = re.match(
                r"^(unsigned\s+short|unsigned\s+char|signed\s+char|float)\*\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*reinterpret_cast<(unsigned\s+short|unsigned\s+char|signed\s+char|float)\*>\s*\(\s*__bean_dyn_smem_raw\s*\+\s*(\d+)\s*\)\s*;$",
                ln,
            )
            if m_dsm_t and re.sub(r"\s+", " ", m_dsm_t.group(1)) == re.sub(r"\s+", " ", m_dsm_t.group(3)):
                tty_d = re.sub(r"\s+", " ", m_dsm_t.group(1))
                nm, dyn_off = m_dsm_t.group(2), int(m_dsm_t.group(4))
                self.smem_names.add(nm)
                if tty_d == "unsigned short":
                    self.u16_smem.add(nm)
                out.append(f"(TargetStmt.declSmem {_lean_str(nm)} true {dyn_off})")
                i += 1
                continue

            # 1b. CUDA `sm_80+` preprocessor-guarded async primitives (`KAsyncCommit`, `KAsyncWait`, `KAsyncCopyG2S`)
            if ln == "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)":
                end_i = i + 1
                else_i = -1
                depth_pp = 1
                while end_i < n and depth_pp > 0:
                    s_pp = lines[end_i].strip()
                    if s_pp.startswith("#if"):
                        depth_pp += 1
                    elif s_pp == "#endif":
                        depth_pp -= 1
                        if depth_pp == 0:
                            break
                    elif s_pp == "#else" and depth_pp == 1:
                        else_i = end_i
                    end_i += 1
                if depth_pp == 0:
                    if else_i == -1:
                        inner_pp = [l.strip() for l in lines[i + 1 : end_i] if l.strip()]
                        if inner_pp == ["bean_cp_async_commit();"]:
                            out.append("TargetStmt.asyncCommit")
                            i = end_i + 1
                            continue
                        if len(inner_pp) == 1:
                            m_aw = re.match(r"^bean_cp_async_wait<(\d+)>\(\)\s*;$", inner_pp[0])
                            if m_aw:
                                out.append(f"(TargetStmt.asyncWait {int(m_aw.group(1))})")
                                i = end_i + 1
                                continue
                    else:
                        cu_blk = lines[i + 1 : else_i]
                        el_raw = [l.strip() for l in lines[else_i + 1 : end_i] if l.strip()]
                        if el_raw and el_raw[0] == "{" and el_raw[-1] == "}":
                            ac_spec = _parse_async_copy_block(cu_blk, el_raw[1:-1])
                            if ac_spec is not None:
                                out.append(f"(TargetStmt.asyncCopyG2S {ac_spec})")
                                i = end_i + 1
                                continue
                        ac_unp = _parse_async_unpred_block(cu_blk, el_raw)
                        if ac_unp is not None:
                            out.append(f"(TargetStmt.asyncCopyG2S {ac_unp})")
                            i = end_i + 1
                            continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i = (end_i + 1) if end_i < n else (i + 1)
                continue

            # 2. Static SMEM declaration: `__shared__ <T> nm[N];`
            m_ssm = re.match(r"^__shared__\s+(unsigned\s+short|unsigned\s+char|signed\s+char|float|int|u64|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;$", ln)
            if m_ssm:
                tty_s, nm, elems = re.sub(r"\s+", " ", m_ssm.group(1)), m_ssm.group(2), int(m_ssm.group(3))
                self.smem_names.add(nm)
                if tty_s == "unsigned short":
                    self.u16_smem.add(nm)
                out.append(f"(TargetStmt.declSmem {_lean_str(nm)} false {elems})")
                i += 1
                continue

            # 3. CTA barrier: `__syncthreads();`
            if ln == "__syncthreads();":
                out.append("TargetStmt.ctaBarrier")
                i += 1
                continue

            # 4. Vector load pack: `float4|float2|uint4|uint2|unsigned int __vl_... = [bean_ld{cg,cs}(&]reinterpret_cast<const ...*>(tn + base)[vidx][)];`
            m_vl = re.match(
                r"^(float4|float2|uint4|uint2|unsigned int)\s+(__vl_[A-Za-z0-9_]+)\s*=\s*(?:(?:bean_ld(?:cg|cs)|__ld(?:cg|cs))\(\s*&)?reinterpret_cast<const\s+(float4|float2|uint4|uint2|unsigned int)\*>\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+?)\)\s*\[(.+?)\](?:\s*\))?\s*;$",
                ln,
            )
            if m_vl and m_vl.group(1) == m_vl.group(3):
                vtype = m_vl.group(1)
                tmp_nm, tn = m_vl.group(2), m_vl.group(4)
                base_l = parse_target_expr_to_lean(m_vl.group(5).strip(), in_offset=True)
                vidx_l = parse_target_expr_to_lean(m_vl.group(6).strip(), in_offset=False)
                dsts: List[str] = []
                dt_lean: Optional[str] = None
                j = i + 1
                if vtype in ("float4", "float2"):
                    vw = 4 if vtype == "float4" else 2
                    dt_lean = "DType.f32"
                    for cc in ("x", "y", "z", "w")[:vw]:
                        if j < n:
                            m_c = re.match(
                                r"^float\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*" + re.escape(tmp_nm) + r"\." + cc + r"\s*;$",
                                lines[j].strip(),
                            )
                            if m_c:
                                dsts.append(m_c.group(1))
                                j += 1
                                continue
                        break
                else:
                    word_exprs = (
                        [f"{tmp_nm}.{cc}" for cc in ("x", "y", "z", "w")]
                        if vtype == "uint4"
                        else ([f"{tmp_nm}.x", f"{tmp_nm}.y"] if vtype == "uint2" else [tmp_nm])
                    )
                    # Try 16-bit (bf16/f16) 2-lanes-per-word unpack first, then 8-bit (f8e4m3/f8e5m2/i8/u8) 4-lanes-per-word!
                    vw_16 = 2 * len(word_exprs)
                    j16 = i + 1
                    dsts_16: List[str] = []
                    lane_dts_16: List[str] = []
                    ok_16 = True
                    for wexpr in word_exprs:
                        if j16 + 1 < n:
                            m_lo = re.match(
                                r"^float\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*bean_(bf16|f16)_to_f32\(\(unsigned short\)\("
                                + re.escape(wexpr) + r"\s*&\s*0xFFFFu\)\)\s*;$",
                                lines[j16].strip(),
                            )
                            m_hi = re.match(
                                r"^float\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*bean_(bf16|f16)_to_f32\(\(unsigned short\)\("
                                + re.escape(wexpr) + r"\s*>>\s*16\)\)\s*;$",
                                lines[j16 + 1].strip(),
                            )
                            if m_lo and m_hi:
                                dsts_16.extend([m_lo.group(1), m_hi.group(1)])
                                lane_dts_16.extend([m_lo.group(2), m_hi.group(2)])
                                j16 += 2
                                continue
                        ok_16 = False
                        break
                    if ok_16 and len(lane_dts_16) == vw_16 and len(set(lane_dts_16)) == 1:
                        vw = vw_16
                        dsts = dsts_16
                        dt_lean = _dtype_to_lean(lane_dts_16[0])
                        j = j16
                    else:
                        vw_8 = 4 * len(word_exprs)
                        j8 = i + 1
                        dsts_8: List[str] = []
                        lane_dts_8: List[str] = []
                        ok_8 = True
                        for wexpr in word_exprs:
                            for bi in range(4):
                                if j8 >= n:
                                    ok_8 = False
                                    break
                                sh = bi * 8
                                ex_re = (
                                    r"\(" + re.escape(wexpr) + r"\s*&\s*0xFFu\)"
                                    if sh == 0 else
                                    r"\(\(" + re.escape(wexpr) + r"\s*>>\s*" + str(sh) + r"\)\s*&\s*0xFFu\)"
                                )
                                ln_b = lines[j8].strip()
                                m_f8 = re.match(
                                    r"^float\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*bean_(f8e4m3|f8e5m2)_to_f32\(\(unsigned char\)" + ex_re + r"\)\s*;$",
                                    ln_b,
                                )
                                m_i8 = re.match(
                                    r"^int\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(int\)\(signed char\)\(\(unsigned char\)" + ex_re + r"\)\s*;$",
                                    ln_b,
                                )
                                m_u8 = re.match(
                                    r"^int\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(int\)\(\(unsigned char\)" + ex_re + r"\)\s*;$",
                                    ln_b,
                                )
                                if m_f8:
                                    dsts_8.append(m_f8.group(1))
                                    lane_dts_8.append(m_f8.group(2))
                                elif m_i8:
                                    dsts_8.append(m_i8.group(1))
                                    lane_dts_8.append("i8")
                                elif m_u8:
                                    dsts_8.append(m_u8.group(1))
                                    lane_dts_8.append("u8")
                                else:
                                    ok_8 = False
                                    break
                                j8 += 1
                            if not ok_8:
                                break
                        if ok_8 and len(lane_dts_8) == vw_8 and len(set(lane_dts_8)) == 1:
                            vw = vw_8
                            dsts = dsts_8
                            dt_lean = _dtype_to_lean(lane_dts_8[0])
                            j = j8
                        else:
                            vw = vw_16
                            dsts = []
                if len(dsts) == vw and dt_lean is not None:
                    out.append(
                        f"(TargetStmt.vecLoad {_lean_str(tn)} {base_l} {vidx_l} "
                        f"{_lean_list([_lean_str(d) for d in dsts])} {dt_lean})"
                    )
                    i = j
                    continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue

            # 5. Vector store pack: float4/float2/uint4/uint2/unsigned int (FP32, BF16/FP16, and 1-byte FP8/I8/U8)
            m_vs = re.match(
                r"^reinterpret_cast<(float4|float2|uint4|uint2|unsigned int)\*>\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+?)\)\s*\[(.+?)\]\s*=\s*(make_(?:float4|float2|uint4|uint2)|bean_pack_(?:bf16|f16)x(?:2|4|8)|bean_pack_(?:f8e4m3|f8e5m2|i8|u8)x4)\s*\((.*)\)\s*;$",
                ln,
            )
            if m_vs:
                vtype, tn, packer = m_vs.group(1), m_vs.group(2), m_vs.group(5)
                base_l = parse_target_expr_to_lean(m_vs.group(3).strip(), in_offset=True)
                vidx_l = parse_target_expr_to_lean(m_vs.group(4).strip(), in_offset=False)
                spec_pair = _VEC_STORE_SPEC_MAP.get((vtype, packer))
                if spec_pair is not None:
                    dt_lean, exp_vw = spec_pair
                    vals_l = [parse_target_expr_to_lean(a, in_offset=False) for a in _split_top_level_args(m_vs.group(6))]
                    if len(vals_l) == exp_vw:
                        out.append(
                            f"(TargetStmt.vecStore {_lean_str(tn)} {base_l} {vidx_l} "
                            f"{_lean_list(vals_l)} {dt_lean})"
                        )
                        i += 1
                        continue
                elif (vtype == "uint4" and packer == "make_uint4") or (vtype == "uint2" and packer == "make_uint2") or (vtype == "unsigned int" and packer.startswith("bean_pack_")):
                    # 1-byte packed store: 4/2/1 calls to `bean_pack_{f8e4m3,f8e5m2,i8,u8}x4(...)`
                    word_calls = [f"{packer}({m_vs.group(6)})"] if vtype == "unsigned int" else _split_top_level_args(m_vs.group(6))
                    exp_words = 4 if vtype == "uint4" else (2 if vtype == "uint2" else 1)
                    if len(word_calls) == exp_words:
                        p_dts: List[str] = []
                        vals_l = []
                        ok_1b = True
                        for wc in word_calls:
                            m_p4 = re.match(r"^bean_pack_(f8e4m3|f8e5m2|i8|u8)x4\s*\((.*)\)$", wc.strip())
                            if not m_p4:
                                ok_1b = False
                                break
                            p_dts.append(m_p4.group(1))
                            pargs = _split_top_level_args(m_p4.group(2))
                            if len(pargs) != 4:
                                ok_1b = False
                                break
                            for a in pargs:
                                vals_l.append(parse_target_expr_to_lean(a, in_offset=False))
                        if ok_1b and len(set(p_dts)) == 1 and len(vals_l) == 4 * exp_words:
                            out.append(
                                f"(TargetStmt.vecStore {_lean_str(tn)} {base_l} {vidx_l} "
                                f"{_lean_list(vals_l)} {_dtype_to_lean(p_dts[0])})"
                            )
                            i += 1
                            continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue

            # 5b. Direct 128-bit SMEM->GMEM uint4 copy for BF16/FP16 epilogue:
            #     `reinterpret_cast<uint4*>(T + base)[vidx] = *reinterpret_cast<const uint4*>(&S[sm_base]);`
            m_vs_sm = re.match(
                r"^reinterpret_cast<uint4\*>\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+?)\)\s*\[([^\]]+)\]\s*=\s*\*reinterpret_cast<const\s+uint4\*>\s*\(\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\]\s*\)\s*;$",
                ln,
            )
            if m_vs_sm:
                tn, base_s, vidx_s, sm_buf, sm_base_s = (
                    m_vs_sm.group(1),
                    m_vs_sm.group(2).strip(),
                    m_vs_sm.group(3).strip(),
                    m_vs_sm.group(4),
                    m_vs_sm.group(5).strip(),
                )
                sm_dt = self.smem_fp16_kind.get(sm_buf)
                if tn in self.u16_ptrs and sm_buf in self.u16_smem and sm_dt in ("bf16", "f16"):
                    base_l = parse_target_expr_to_lean(base_s, in_offset=True)
                    vidx_l = parse_target_expr_to_lean(vidx_s, in_offset=False)
                    lanes_l = _expand_direct_u4_smem_lanes(sm_buf, sm_base_s, sm_dt)
                    if lanes_l is not None and base_l != "TargetExpr.unknown" and vidx_l != "TargetExpr.unknown":
                        out.append(
                            f"(TargetStmt.vecStore {_lean_str(tn)} {base_l} {vidx_l} "
                            f"{_lean_list(lanes_l)} {_dtype_to_lean(sm_dt)})"
                        )
                        i += 1
                        continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue

            # 6. `KBlockReduce` (`smem_tree` mode): `<sm>[0 + tid] = <sv_0>; ... __syncthreads(); for (int __s = ...)`
            m_stree = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*0\s*\+\s*tid\s*\]\s*=\s*(.+?)\s*;$", ln)
            if m_stree and m_stree.group(1) in self.smem_names:
                sm = m_stree.group(1)
                j = i
                init_store_lines: List[str] = []
                while j < n:
                    s_ln = lines[j].strip()
                    if re.match(r"^" + re.escape(sm) + r"\s*\[\s*\d+\s*\+\s*tid\s*\]\s*=\s*(.+?)\s*;$", s_ln):
                        init_store_lines.append(s_ln)
                        j += 1
                        continue
                    break
                parsed_init = _parse_smem_store_lines(init_store_lines)
                if parsed_init is not None and j + 1 < n:
                    init_stores_l, _ = parsed_init
                    hb1 = (lines[j].strip() == "__syncthreads();")
                    m_sfor = re.match(
                        r"^for\s*\(\s*int\s+__s\s*=\s*(\d+)\s*;\s*__s\s*(<=|>=|<|>|==|!=)\s*0\s*;\s*__s\s*>>=\s*(\d+)\s*\)\s*\{$",
                        lines[j + 1].strip(),
                    )
                    if m_sfor:
                        t_init = int(m_sfor.group(1))
                        t_cmp = m_sfor.group(2)
                        t_shift = int(m_sfor.group(3))
                        blk = t_init * 2
                        tree_body, close_idx = _collect_braced_block(lines, j + 1)
                        # Strictly parse `if (<guard>) { <clauses> } __syncthreads();`
                        tb_clean = [l.strip() for l in tree_body if l.strip() and not _is_canonical_boilerplate_line(l.strip())]
                        tree_ok = False
                        t_guard_l = "TargetExpr.unknown"
                        t_clauses_l: List[str] = []
                        t_has_bar = False
                        if tb_clean and (tb_clean[0].startswith("if ") or tb_clean[0].startswith("if(")):
                            try:
                                g_str, g_cp = _extract_balanced_parens(tb_clean[0], tb_clean[0].find("("))
                                if tb_clean[0][g_cp + 1 :].strip() == "{":
                                    if_inner, if_close = _collect_braced_block(tb_clean, 0)
                                    rem_after = [x for x in tb_clean[if_close + 1 :] if x]
                                    t_has_bar = (rem_after == ["__syncthreads();"])
                                    parsed_tc = _parse_tree_clauses(if_inner)
                                    if parsed_tc is not None:
                                        t_guard_l = parse_target_expr_to_lean(g_str)
                                        t_clauses_l = parsed_tc
                                        tree_ok = True
                            except ValueError:
                                tree_ok = False
                        parsed_bc = _parse_broadcast_lines(lines, close_idx + 1, len(init_stores_l)) if tree_ok else None
                        if tree_ok and parsed_bc is not None:
                            bcasts_l, next_k = parsed_bc
                            while next_k < n and _is_canonical_boilerplate_line(lines[next_k].strip()):
                                next_k += 1
                            hpb = False
                            if next_k < n and lines[next_k].strip() == "__syncthreads();":
                                hpb = True
                                next_k += 1
                            spec_s = (
                                f"(TargetBlockReduceSpec.smemTree {_lean_list(init_stores_l)} "
                                f"{'true' if hb1 else 'false'} {t_init} {_lean_str(t_cmp)} {t_shift} "
                                f"{t_guard_l} {_lean_list(t_clauses_l)} {'true' if t_has_bar else 'false'} "
                                f"{_lean_list(bcasts_l)} {'true' if hpb else 'false'})"
                            )
                            out.append(f"(TargetStmt.blockReduce {blk} {self.launch_wave_size} {_lean_str(sm)} {spec_s})")
                            i = next_k
                            continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue

            # 7. `KTcMmaTile` OR `KTcMmaGrid` loop: `for (int __ks = ...; ...; ...) { ... }`
            if re.match(r"^for\s*\(\s*int\s+__ks\s*=", ln):
                open_p = ln.find("(")
                try:
                    ks_hdr, close_p = _extract_balanced_parens(ln, open_p)
                except ValueError:
                    out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                    i += 1
                    continue
                if ln[close_p + 1 :].strip() == "{":
                    inner, close_idx = _collect_braced_block(lines, i)
                    tc_spec = _parse_tc_mma_spec(ks_hdr, inner)
                    if tc_spec is not None:
                        out.append(f"(TargetStmt.tcMmaLoop {tc_spec})")
                    else:
                        tc_grid_spec = _parse_tc_mma_grid_spec(ks_hdr, inner)
                        if tc_grid_spec is not None:
                            out.append(f"(TargetStmt.tcMmaGridLoop {tc_grid_spec})")
                        else:
                            out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                    i = close_idx + 1
                    continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue

            # 8. `KWarpReduce` or `KBlockReduce` (`warp_shfl` mode):
            #    `for (int __off = <hw>; __off <cmp> 0; __off >>= <sh>) { ... }`
            m_wr = re.match(
                r"^for\s*\(\s*int\s+__off\s*=\s*(\d+)\s*;\s*__off\s*(<=|>=|<|>|==|!=)\s*0\s*;\s*__off\s*>>=\s*(\d+)\s*\)\s*\{$",
                ln,
            )
            if m_wr:
                hw = int(m_wr.group(1))
                w_cmp = m_wr.group(2)
                w_sh = int(m_wr.group(3))
                ws = hw * 2
                inner, close_idx = _collect_braced_block(lines, i)
                parsed_wr = _parse_warp_reduce_spec(inner, hw, w_cmp, w_sh)
                if parsed_wr is None:
                    out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                    i = close_idx + 1
                    continue
                warp_spec_s, n_svs = parsed_wr
                nxt_i = close_idx + 1
                while nxt_i < n and _is_canonical_boilerplate_line(lines[nxt_i].strip()):
                    nxt_i += 1
                # Check if followed by `if ((tid & <mask>) == 0) { ... }` (=> `KBlockReduce` warp_shfl!)
                m_lead = (
                    re.match(r"^if\s*\(\s*\(\s*tid\s*&\s*(\d+)\s*\)\s*==\s*0\s*\)\s*\{$", lines[nxt_i].strip())
                    if nxt_i < n else None
                )
                if m_lead:
                    leader_mask = int(m_lead.group(1))
                    lead_inner, lead_close = _collect_braced_block(lines, nxt_i)
                    parsed_lead = _parse_smem_store_lines(lead_inner)
                    k = lead_close + 1
                    while k < n and _is_canonical_boilerplate_line(lines[k].strip()):
                        k += 1
                    hb1 = False
                    if k < n and lines[k].strip() == "__syncthreads();":
                        hb1 = True
                        k += 1
                    while k < n and _is_canonical_boilerplate_line(lines[k].strip()):
                        k += 1
                    parsed_merge: Optional[Tuple[List[str], int]] = None
                    if k < n and re.match(r"^if\s*\(\s*tid\s*==\s*0\s*\)\s*\{$", lines[k].strip()):
                        t0_inner, t0_close = _collect_braced_block(lines, k)
                        parsed_merge = _parse_merge_clauses(t0_inner)
                        k = t0_close + 1
                    while k < n and _is_canonical_boilerplate_line(lines[k].strip()):
                        k += 1
                    hb2 = False
                    if k < n and lines[k].strip() == "__syncthreads();":
                        hb2 = True
                        k += 1
                    parsed_bc = _parse_broadcast_lines(lines, k, n_svs)
                    if parsed_lead is not None and parsed_merge is not None and parsed_bc is not None:
                        lead_stores_l, sm = parsed_lead
                        merge_clauses_l, warps = parsed_merge
                        bcasts_l, next_k = parsed_bc
                        while next_k < n and _is_canonical_boilerplate_line(lines[next_k].strip()):
                            next_k += 1
                        hb3 = False
                        if next_k < n and lines[next_k].strip() == "__syncthreads();":
                            hb3 = True
                            next_k += 1
                        blk = warps * ws
                        bspec_s = (
                            f"(TargetBlockReduceSpec.warpShfl {warp_spec_s} {leader_mask} "
                            f"{_lean_list(lead_stores_l)} {'true' if hb1 else 'false'} "
                            f"{_lean_list(merge_clauses_l)} {'true' if hb2 else 'false'} "
                            f"{_lean_list(bcasts_l)} {'true' if hb3 else 'false'})"
                        )
                        out.append(f"(TargetStmt.blockReduce {blk} {ws} {_lean_str(sm)} {bspec_s})")
                        i = next_k
                        continue
                    out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                    i = k
                    continue
                out.append(f"(TargetStmt.warpReduce {warp_spec_s})")
                i = close_idx + 1
                continue

            # 9. General `for (...) { ... }` loop (captures exact `var`, `start`, `end`, **`step`**, `cmpOp`!)
            if ln.startswith("for ") or ln.startswith("for("):
                open_p = ln.find("(")
                try:
                    hdr, close_p = _extract_balanced_parens(ln, open_p)
                except ValueError:
                    out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                    i += 1
                    continue
                after = ln[close_p + 1 :].strip()
                parsed_hdr = _parse_for_header(hdr, prefer_512=self.prefer_512)
                if parsed_hdr is not None and after == "{":
                    var, s_l, e_l, step_l, cmp_op = parsed_hdr
                    inner, close_idx = _collect_braced_block(lines, i)
                    body_stmts = self.parse_block(inner)
                    out.append(
                        f"(TargetStmt.forLoop {_lean_str(var)} {s_l} {e_l} {step_l} "
                        f"{_lean_str(cmp_op)} {_lean_list(body_stmts)})"
                    )
                    i = close_idx + 1
                    continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue

            # 10. `if (...) return;` (early return) OR `if (...) { ... } [else { ... }]`
            if ln.startswith("if ") or ln.startswith("if("):
                open_p = ln.find("(")
                try:
                    cond_s, close_p = _extract_balanced_parens(ln, open_p)
                except ValueError:
                    out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                    i += 1
                    continue
                after = ln[close_p + 1 :].strip()
                cond_l = parse_target_expr_to_lean(cond_s, prefer_512=self.prefer_512)
                if after == "return;":
                    out.append(f"(TargetStmt.earlyReturn {cond_l})")
                    i += 1
                    continue
                if after == "{":
                    tb_lines, close_idx = _collect_braced_block(lines, i)
                    tb_stmts = self.parse_block(tb_lines)
                    eb_stmts: List[str] = []
                    close_ln = lines[close_idx].strip()
                    if re.match(r"^\}\s*else\s*\{$", close_ln):
                        eb_lines, close_idx = _collect_braced_block(lines, close_idx)
                        eb_stmts = self.parse_block(eb_lines)
                    out.append(
                        f"(TargetStmt.ifStmt {cond_l} {_lean_list(tb_stmts)} {_lean_list(eb_stmts)})"
                    )
                    i = close_idx + 1
                    continue
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue

            # 11. Algorithmic CPU guarded store block:
            #     `{ float __sv = (<val>); if (...!std::isfinite(__sv)) { __budget->fault_code = 3; return; }`
            #     `  tn[off] = __sv; }`   (or `+= __sv; }`)
            m_gsv = re.match(
                r"^\{\s*float\s+__sv\s*=\s*\((.+)\);\s*if\s*\((?:__bean_fault\s*\|\|\s*)?!std::isfinite\(__sv\)\)\s*\{\s*__budget->fault_code\s*=\s*3;\s*return;\s*\}$",
                ln,
            )
            if m_gsv and i + 1 < n:
                nxt_ln = lines[i + 1].strip()
                m_gout = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[", nxt_ln)
                if m_gout and m_gout.group(1) in self.gmem_names:
                    tn = m_gout.group(1)
                    off_s, rb = _extract_balanced_brackets(nxt_ln, m_gout.end() - 1)
                    rest_g = nxt_ln[rb + 1 :].strip()
                    if rest_g in ("= __sv; }", "+= __sv; }"):
                        is_at = rest_g.startswith("+=")
                        off_l = parse_target_expr_to_lean(off_s, in_offset=True)
                        val_l = parse_target_expr_to_lean(m_gsv.group(1).strip(), prefer_512=False, in_offset=False)
                        out.append(
                            f"(TargetStmt.storeGmem {_lean_str(tn)} {'true' if is_at else 'false'} {off_l} {val_l})"
                        )
                        i += 2
                        continue

            # 11b. Single-line algorithmic checked-idiv non-f32 guarded store:
            #     `{ auto __sv = (<val>); if (__bean_fault) { __budget->fault_code = 3; return; } tn[off] = __sv; }`
            m_gsv2 = re.match(
                r"^\{\s*auto\s+__sv\s*=\s*\((.+)\);\s*if\s*\(__bean_fault\)\s*\{\s*__budget->fault_code\s*=\s*3;\s*return;\s*\}\s*(.+?)\s*\}$",
                ln,
            )
            if m_gsv2:
                st_tail = m_gsv2.group(2).strip()
                m_gout2 = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[", st_tail)
                if m_gout2 and m_gout2.group(1) in self.gmem_names:
                    tn = m_gout2.group(1)
                    off_s, rb = _extract_balanced_brackets(st_tail, m_gout2.end() - 1)
                    rest_g = st_tail[rb + 1 :].strip()
                    if rest_g == "= __sv;":
                        off_l = parse_target_expr_to_lean(off_s, in_offset=True)
                        val_l = parse_target_expr_to_lean(m_gsv2.group(1).strip(), prefer_512=False, in_offset=False)
                        out.append(f"(TargetStmt.storeGmem {_lean_str(tn)} false {off_l} {val_l})")
                        i += 1
                        continue

            # 12. Bare `{ ... }` block: either ROCm `KAsyncCopyG2S` fallback OR GPU `KIf(true, ...)`:
            if ln == "{":
                inner, close_idx = _collect_braced_block(lines, i)
                ac_rocm = _parse_async_copy_block(None, inner)
                if ac_rocm is not None:
                    out.append(f"(TargetStmt.asyncCopyG2S {ac_rocm})")
                else:
                    body_stmts = self.parse_block(inner)
                    out.append(f"(TargetStmt.ifStmt (TargetExpr.litB true) {_lean_list(body_stmts)} [])")
                i = close_idx + 1
                continue

            # 13. Local array declaration: `<T> nm[d0];`, `<T> nm[d0][d1];`, or `<T> nm[d0][d1][d2];`
            m_arr = re.match(
                r"^(unsigned\s+short|unsigned\s+int|unsigned\s+char|signed\s+char|float|int|u64|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\](?:\s*\[\s*(\d+)\s*\])?(?:\s*\[\s*(\d+)\s*\])?\s*;$",
                ln,
            )
            if m_arr:
                tty = re.sub(r"\s+", " ", m_arr.group(1))
                nm = m_arr.group(2)
                dims = [int(m_arr.group(3))]
                if m_arr.group(4):
                    dims.append(int(m_arr.group(4)))
                if m_arr.group(5):
                    dims.append(int(m_arr.group(5)))
                init_opt = "none"
                j = i + 1
                while j < n and lines[j].strip().startswith("#pragma"):
                    j += 1
                if len(dims) == 1 and j < n:
                    m_i1 = re.match(
                        r"^for\s*\(\s*int\s+__i\s*=\s*0\s*;\s*__i\s*<\s*" + str(dims[0])
                        + r"\s*;\s*\+\+__i\s*\)\s*" + re.escape(nm) + r"\s*\[\s*__i\s*\]\s*=\s*(.+?)\s*;$",
                        lines[j].strip(),
                    )
                    if m_i1:
                        init_opt = f"(some {parse_target_expr_to_lean(m_i1.group(1).strip(), prefer_512=self.prefer_512)})"
                        j += 1
                    else:
                        j = i + 1
                elif len(dims) == 2 and j < n:
                    m_i2a = re.match(
                        r"^for\s*\(\s*int\s+__i\s*=\s*0\s*;\s*__i\s*<\s*" + str(dims[0]) + r"\s*;\s*\+\+__i\s*\)$",
                        lines[j].strip(),
                    )
                    if m_i2a:
                        k = j + 1
                        while k < n and lines[k].strip().startswith("#pragma"):
                            k += 1
                        if k < n:
                            m_i2b = re.match(
                                r"^for\s*\(\s*int\s+__j\s*=\s*0\s*;\s*__j\s*<\s*" + str(dims[1])
                                + r"\s*;\s*\+\+__j\s*\)\s*" + re.escape(nm) + r"\s*\[\s*__i\s*\]\s*\[\s*__j\s*\]\s*=\s*(.+?)\s*;$",
                                lines[k].strip(),
                            )
                            if m_i2b:
                                init_opt = f"(some {parse_target_expr_to_lean(m_i2b.group(1).strip(), prefer_512=self.prefer_512)})"
                                j = k + 1
                            else:
                                j = i + 1
                        else:
                            j = i + 1
                    else:
                        j = i + 1
                elif len(dims) == 3 and j < n:
                    m_i3a = re.match(
                        r"^for\s*\(\s*int\s+__i\s*=\s*0\s*;\s*__i\s*<\s*" + str(dims[0]) + r"\s*;\s*\+\+__i\s*\)$",
                        lines[j].strip(),
                    )
                    if m_i3a:
                        k = j + 1
                        while k < n and lines[k].strip().startswith("#pragma"):
                            k += 1
                        m_i3b = (
                            re.match(r"^for\s*\(\s*int\s+__j\s*=\s*0\s*;\s*__j\s*<\s*" + str(dims[1]) + r"\s*;\s*\+\+__j\s*\)$", lines[k].strip())
                            if k < n else None
                        )
                        if m_i3b:
                            k2 = k + 1
                            while k2 < n and lines[k2].strip().startswith("#pragma"):
                                k2 += 1
                            m_i3c = (
                                re.match(
                                    r"^for\s*\(\s*int\s+__k\s*=\s*0\s*;\s*__k\s*<\s*" + str(dims[2])
                                    + r"\s*;\s*\+\+__k\s*\)\s*" + re.escape(nm) + r"\s*\[\s*__i\s*\]\s*\[\s*__j\s*\]\s*\[\s*__k\s*\]\s*=\s*(.+?)\s*;$",
                                    lines[k2].strip(),
                                )
                                if k2 < n else None
                            )
                            if m_i3c:
                                init_opt = f"(some {parse_target_expr_to_lean(m_i3c.group(1).strip(), prefer_512=self.prefer_512)})"
                                j = k2 + 1
                            else:
                                j = i + 1
                        else:
                            j = i + 1
                    else:
                        j = i + 1
                else:
                    j = i + 1
                out.append(
                    f"(TargetStmt.declArray {_lean_str(tty)} {_lean_str(nm)} "
                    f"{_lean_list([str(d) for d in dims])} {init_opt})"
                )
                i = j
                continue

            # 14. Single-line (possibly multi-statement, e.g. `m = -1e30f; l = 0.0f;`) simple statements!
            sub_stmts = _split_top_level_semicolons(ln)
            if not sub_stmts or not ln.endswith(";"):
                out.append(f"(TargetStmt.unknownStmt {_lean_str(ln[:80])})")
                i += 1
                continue
            for sub in sub_stmts:
                out.append(self._parse_simple_stmt(sub))
            i += 1
        return out

    def _parse_simple_stmt(self, s: str) -> str:
        s = s.strip()
        # (a0) ROCm unpredicated `uint4` G2S copy: `*reinterpret_cast<uint4*>(&buf[dst]) = *reinterpret_cast<const uint4*>(gt + off)`
        if s.startswith("*reinterpret_cast<uint4*>"):
            ac_u = _parse_async_unpred_block(None, [s + ";"])
            if ac_u is not None:
                return f"(TargetStmt.asyncCopyG2S {ac_u})"
            return f"(TargetStmt.unknownStmt {_lean_str(s[:80])})"

        # (a1) Hoisted pointer declaration: `[const] <T>* __restrict__ nm = base + off`
        m_ptr = re.match(
            r"^(const\s+)?(unsigned\s+short|unsigned\s+int|unsigned\s+char|signed\s+char|float|int|u64|bool)\*\s*__restrict__\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+)$",
            s,
        )
        if m_ptr:
            is_const = m_ptr.group(1) is not None
            tty = re.sub(r"\s+", " ", m_ptr.group(2))
            nm = m_ptr.group(3)
            base_tn = m_ptr.group(4)
            off_l = parse_target_expr_to_lean(m_ptr.group(5).strip(), in_offset=True, byte_ptrs=self.byte_ptrs)
            self.gmem_names.add(nm)
            if tty in ("unsigned char", "signed char"):
                self.byte_ptrs.add(nm)
            if tty == "unsigned short" and not is_const and base_tn in self.u16_ptrs:
                self.u16_ptrs.add(nm)
            return (
                f"(TargetStmt.declPtr {_lean_str(tty)} {'true' if is_const else 'false'} "
                f"{_lean_str(nm)} {_lean_str(base_tn)} {off_l})"
            )

        # (a) Scalar declaration with or without initializer: `<T> nm = expr` or `<T> nm`
        m_decl = re.match(
            r"^(?:const\s+)?(unsigned\s+short|unsigned\s+int|unsigned\s+char|signed\s+char|float|int|u64|bool)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*=\s*(.+))?$",
            s,
        )
        if m_decl:
            tty = re.sub(r"\s+", " ", m_decl.group(1))
            nm = m_decl.group(2)
            rhs = m_decl.group(3)
            if rhs is None:
                return f"(TargetStmt.declScalar {_lean_str(tty)} {_lean_str(nm)} none)"
            rhs_s = rhs.strip()
            is_bare_num = bool(re.match(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fF]?$", rhs_s))
            is_align_guard = (tty == "bool" and (nm.startswith("al_") or nm.startswith("_al_")))
            rhs_l = parse_target_expr_to_lean(
                rhs_s, prefer_512=(self.prefer_512 and tty == "float" and is_bare_num),
                in_offset=is_align_guard, byte_ptrs=self.byte_ptrs,
            )
            return f"(TargetStmt.declScalar {_lean_str(tty)} {_lean_str(nm)} (some {rhs_l}))"

        # (b) atomicAdd(&tn[off], rhs) or bean_atomic_add_{bf16,f16}(&tn[off], rhs)
        m_at = re.match(r"^(atomicAdd|bean_atomic_add_bf16|bean_atomic_add_f16)\s*\(\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[", s)
        if m_at and m_at.group(2) in self.gmem_names:
            at_fn, tn = m_at.group(1), m_at.group(2)
            inner = s[s.find("(") + 1 : s.rfind(")")]
            args = _split_top_level_args(inner)
            if len(args) == 2:
                lb = args[0].find("[")
                rb = args[0].rfind("]")
                off_s = args[0][lb + 1 : rb] if (lb != -1 and rb > lb) else ""
                rhs_e = parse_target_expr_to_lean(args[1], in_offset=False)
                if at_fn == "bean_atomic_add_bf16":
                    rhs_e = f"(TargetExpr.cast {_lean_str('to_bf16')} {rhs_e})"
                elif at_fn == "bean_atomic_add_f16":
                    rhs_e = f"(TargetExpr.cast {_lean_str('to_f16')} {rhs_e})"
                return (
                    f"(TargetStmt.storeGmem {_lean_str(tn)} true "
                    f"{parse_target_expr_to_lean(off_s, in_offset=True)} "
                    f"{rhs_e})"
                )
            return f"(TargetStmt.unknownStmt {_lean_str(s[:80])})"

        # (c) OnlineLSE / Entropy / Welford / ArgMin / ArgMax combines
        m_lse = re.match(r"^(bean_lse_combine(?:_fast)?)\s*\((.*)\)$", s)
        if m_lse:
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
                return f"(TargetStmt.accum {op_c} {dst_l} {src_l})"
            return f"(TargetStmt.unknownStmt {_lean_str(s[:80])})"

        m_ext_comb = re.match(r"^(bean_entropy_combine|bean_welford_combine|bean_argmin_combine|bean_argmax_combine)\s*\((.*)\)$", s)
        if m_ext_comb:
            fn = m_ext_comb.group(1)
            args = _split_top_level_args(m_ext_comb.group(2))
            if fn in ("bean_entropy_combine", "bean_welford_combine") and len(args) == 6:
                op_c = "TargetAccumOp.entropyCombine" if fn == "bean_entropy_combine" else "TargetAccumOp.welfordCombine"
                dst_l = (
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[0])} "
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[1])} {parse_target_expr_to_lean(args[2])}))"
                )
                src_l = (
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[3])} "
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[4])} {parse_target_expr_to_lean(args[5])}))"
                )
                return f"(TargetStmt.accum {op_c} {dst_l} {src_l})"
            if fn in ("bean_argmin_combine", "bean_argmax_combine") and len(args) == 4:
                op_c = "TargetAccumOp.argminCombine" if fn == "bean_argmin_combine" else "TargetAccumOp.argmaxCombine"
                dst_l = f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[0])} {parse_target_expr_to_lean(args[1])})"
                src_l = f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[2])} {parse_target_expr_to_lean(args[3])})"
                return f"(TargetStmt.accum {op_c} {dst_l} {src_l})"
            return f"(TargetStmt.unknownStmt {_lean_str(s[:80])})"

        # (d) Compound assignments: `<lhs> (+=|-=|*=|/=) <rhs>`
        #     Careful not to match `=` inside `==`/`!=`/`<=`/`>=`!
        m_cmp = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])*)\s*(\+=|-=|\*=|/=)\s*(.+)$", s)
        if m_cmp:
            lhs_s, op_s, rhs_s = m_cmp.group(1).strip(), m_cmp.group(2), m_cmp.group(3).strip()
            # Global atomic store: `out[off] += val`
            m_g = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[", lhs_s)
            if m_g and m_g.group(1) in self.gmem_names and op_s == "+=":
                tn = m_g.group(1)
                off_s, _ = _extract_balanced_brackets(lhs_s, m_g.end() - 1)
                return (
                    f"(TargetStmt.storeGmem {_lean_str(tn)} true "
                    f"{parse_target_expr_to_lean(off_s, in_offset=True)} "
                    f"{parse_target_expr_to_lean(rhs_s, in_offset=False)})"
                )
            # CPU SIMD dot accumulation: `acc += bean_dot_{simd,bf16,f16,f8e4m3,f8e5m2,f8e4m3_f8e5m2,f8e5m2_f8e4m3,i8}(a + lo, b + ro, klen[, sw])`
            m_dot = re.match(r"^bean_dot_(simd|bf16|f16|f8e4m3_f8e5m2|f8e5m2_f8e4m3|f8e4m3|f8e5m2|i8)\s*\((.*)\)$", rhs_s)
            if m_dot and op_s == "+=":
                dot_kind = m_dot.group(1)
                dargs = _split_top_level_args(m_dot.group(2))
                if dot_kind == "simd" and len(dargs) == 4:
                    a_l = _parse_ptr_plus_off(dargs[0])
                    b_l = _parse_ptr_plus_off(dargs[1])
                    k_l = parse_target_expr_to_lean(dargs[2], in_offset=False)
                    sw_l = parse_target_expr_to_lean(dargs[3], in_offset=False)
                    k_tail = f"(TargetExpr.binop {_lean_str(',')} {k_l} {sw_l})"
                    src_l = f"(TargetExpr.binop {_lean_str(',')} {a_l} (TargetExpr.binop {_lean_str(',')} {b_l} {k_tail}))"
                    return f"(TargetStmt.accum TargetAccumOp.dotAccum {parse_target_expr_to_lean(lhs_s)} {src_l})"
                if dot_kind in ("bf16", "f16", "f8e4m3", "f8e5m2", "f8e4m3_f8e5m2", "f8e5m2_f8e4m3", "i8") and len(dargs) == 3:
                    a_l = _parse_ptr_plus_off(dargs[0])
                    b_l = _parse_ptr_plus_off(dargs[1])
                    k_l = parse_target_expr_to_lean(dargs[2], in_offset=False)
                    src_l = f"(TargetExpr.binop {_lean_str(',')} {a_l} (TargetExpr.binop {_lean_str(',')} {b_l} {k_l}))"
                    dop_map = {
                        "bf16": "TargetAccumOp.dotAccumBF16",
                        "f16": "TargetAccumOp.dotAccumF16",
                        "f8e4m3": "TargetAccumOp.dotAccumF8E4M3",
                        "f8e5m2": "TargetAccumOp.dotAccumF8E5M2",
                        "f8e4m3_f8e5m2": "TargetAccumOp.dotAccumF8E4M3F8E5M2",
                        "f8e5m2_f8e4m3": "TargetAccumOp.dotAccumF8E5M2F8E4M3",
                        "i8": "TargetAccumOp.dotAccumI8",
                    }
                    return f"(TargetStmt.accum {dop_map[dot_kind]} {parse_target_expr_to_lean(lhs_s)} {src_l})"
                return f"(TargetStmt.unknownStmt {_lean_str(s[:80])})"
            op_map = {
                "+=": "TargetAccumOp.addEq",
                "-=": "TargetAccumOp.subEq",
                "*=": "TargetAccumOp.mulEq",
                "/=": "TargetAccumOp.divEq",
            }
            return (
                f"(TargetStmt.accum {op_map[op_s]} "
                f"{parse_target_expr_to_lean(lhs_s)} {parse_target_expr_to_lean(rhs_s)})"
            )

        # (e) Assignment / GMEM store / SMEM store / Max / Min / FMA:
        #     Find the top-level `=` (not `==`, `!=`, `<=`, `>=`) outside `()`, `[]`, `{}`.
        dp = db = dc = 0
        eq_pos = -1
        for idx_c, ch in enumerate(s):
            if ch == "(":
                dp += 1
            elif ch == ")":
                dp = max(0, dp - 1)
            elif ch == "[":
                db += 1
            elif ch == "]":
                db = max(0, db - 1)
            elif ch == "{":
                dc += 1
            elif ch == "}":
                dc = max(0, dc - 1)
            elif ch == "=" and dp == 0 and db == 0 and dc == 0:
                prev_c = s[idx_c - 1] if idx_c > 0 else ""
                next_c = s[idx_c + 1] if idx_c + 1 < len(s) else ""
                if prev_c not in ("=", "!", "<", ">") and next_c != "=":
                    eq_pos = idx_c
                    break
        if eq_pos > 0:
            lhs_s = s[:eq_pos].strip()
            rhs_s = s[eq_pos + 1 :].strip()
            # Subscripted LHS: GMEM store vs SMEM store vs local array assign
            m_sub = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[", lhs_s)
            if m_sub:
                tn = m_sub.group(1)
                try:
                    off_s, rb = _extract_balanced_brackets(lhs_s, m_sub.end() - 1)
                except ValueError:
                    return f"(TargetStmt.unknownStmt {_lean_str(s[:80])})"
                if rb == len(lhs_s) - 1:
                    if tn in self.gmem_names:
                        return (
                            f"(TargetStmt.storeGmem {_lean_str(tn)} false "
                            f"{parse_target_expr_to_lean(off_s, in_offset=True)} "
                            f"{parse_target_expr_to_lean(rhs_s, prefer_512=False, in_offset=False)})"
                        )
                    if tn in self.smem_names:
                        if tn in self.u16_smem:
                            m_fk = re.match(r"^bean_f32_to_(bf16|f16)\s*\(", rhs_s)
                            if m_fk:
                                fk = m_fk.group(1)
                                prev_fk = self.smem_fp16_kind.get(tn)
                                if prev_fk is None:
                                    self.smem_fp16_kind[tn] = fk
                                elif prev_fk != fk:
                                    self.smem_fp16_kind[tn] = "__CONFLICT__"
                            else:
                                self.smem_fp16_kind[tn] = "__CONFLICT__"
                        return (
                            f"(TargetStmt.storeSmem {_lean_str(tn)} "
                            f"{parse_target_expr_to_lean(off_s, in_offset=True)} "
                            f"{parse_target_expr_to_lean(rhs_s, prefer_512=False, in_offset=False)})"
                        )
            # Max monoid update: `dst = (fmaxf|std::fmax)(dst, src)`
            m_max = re.match(r"^(?:fmaxf|std::fmax)\s*\((.*)\)$", rhs_s)
            if m_max:
                margs = _split_top_level_args(m_max.group(1))
                if len(margs) == 2 and margs[0].strip() == lhs_s:
                    return (
                        f"(TargetStmt.accum TargetAccumOp.maxUpdate "
                        f"{parse_target_expr_to_lean(lhs_s)} {parse_target_expr_to_lean(margs[1].strip())})"
                    )
            # Min monoid update: `dst = (fminf|std::fmin)(dst, src)`
            m_min = re.match(r"^(?:fminf|std::fmin)\s*\((.*)\)$", rhs_s)
            if m_min:
                margs = _split_top_level_args(m_min.group(1))
                if len(margs) == 2 and margs[0].strip() == lhs_s:
                    return (
                        f"(TargetStmt.accum TargetAccumOp.minUpdate "
                        f"{parse_target_expr_to_lean(lhs_s)} {parse_target_expr_to_lean(margs[1].strip())})"
                    )
            # FMA assign: `dst = (fmaf|std::fmaf|std::fma)(a, b, c)`
            if re.match(r"^(?:fmaf|std::fmaf|std::fma)\s*\(.*\)$", rhs_s):
                return (
                    f"(TargetStmt.accum TargetAccumOp.fmaAssign "
                    f"{parse_target_expr_to_lean(lhs_s)} {parse_target_expr_to_lean(rhs_s)})"
                )
            # General local scalar / array assignment
            return (
                f"(TargetStmt.assign "
                f"{parse_target_expr_to_lean(lhs_s, in_offset=False, byte_ptrs=self.byte_ptrs)} "
                f"{parse_target_expr_to_lean(rhs_s, prefer_512=self.prefer_512, in_offset=False, byte_ptrs=self.byte_ptrs)})"
            )

        return f"(TargetStmt.unknownStmt {_lean_str(s[:80])})"


def parse_target_body_to_lean(
    body: str,
    gmem_names: Set[str],
    launch_wave_size: int,
    prefer_512: bool = False,
    byte_ptrs: Optional[Set[str]] = None,
    u16_ptrs: Optional[Set[str]] = None,
) -> List[str]:
    """Parse an entire C++/CUDA/ROCm kernel body string into a list of Lean `TargetStmt` terms."""
    parser = _TargetStmtParser(
        gmem_names=gmem_names,
        launch_wave_size=launch_wave_size,
        prefer_512=prefer_512,
        byte_ptrs=byte_ptrs,
        u16_ptrs=u16_ptrs,
    )
    return parser.parse_block(body.splitlines())


def _extract_kernel_fn_block(code: str, kernel_name: str) -> Tuple[str, str, int]:
    """Locate the emitted `extern "C"` kernel signature and body (brace-balanced)."""
    pat = re.compile(
        r'extern\s+"C"\s+(?:__global__\s+)?void\s+(?:__launch_bounds__\(\s*(\d+)(?:\s*,\s*\d+)?\s*\)\s*)?'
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

    # 1. Parse EXACT C/C++ ABI parameter types, parameter names, and dim names from signature!
    raw_decls = [p.strip() for p in sig_params.split(",") if p.strip()]
    all_names: List[str] = []
    abi_params: List[Tuple[str, str]] = []
    for d in raw_decls:
        m_decl = re.match(r"^(.*?)\b([A-Za-z_][A-Za-z0-9_]*)\s*$", d, re.DOTALL)
        if not m_decl:
            abi_params.append(("__BAD_ABI__", d[:40]))
            continue
        raw_ty, nm = m_decl.group(1), m_decl.group(2)
        # Strip ONLY `__restrict__`/`__restrict`/`restrict`; preserve `const`, `*`, and exact base types!
        norm_ty = re.sub(r"\b(?:__restrict__|__restrict|restrict)\b", "", raw_ty)
        norm_ty = re.sub(r"\s+", " ", norm_ty).strip()
        norm_ty = re.sub(r"\s*\*\s*", "*", norm_ty)
        if nm.startswith("__oracle_ctx_"):
            if norm_ty != "void*":
                abi_params.append((f"__BAD_ORACLE_CTX__:{norm_ty}", nm))
            continue
        if nm.startswith("__oracle_"):
            if norm_ty != "BeanOracleFn":
                abi_params.append((f"__BAD_ORACLE_FN__:{norm_ty}", nm))
            continue
        if nm == "__budget":
            if norm_ty != "BeanAlgBudget*":
                abi_params.append((f"__BAD_BUDGET__:{norm_ty}", nm))
            continue
        all_names.append(nm)
        abi_params.append((norm_ty, nm))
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
    uses_atomic_add = bool(re.search(r"\b(?:atomicAdd|bean_atomic_add_bf16|bean_atomic_add_f16)\s*\(", body))
    uses_fast_math = bool(
        re.search(r"\b(?:__expf|__frsqrt_rn|__logf|__fdividef|bean_exp2_approx_ftz|bean_lse_combine_fast|__bean_lse_combine_fast)\s*\(", body)
    )

    # 6. Output stores, reduction/accumulation facts, and float scalar declarations!
    stores: List[Tuple[str, bool, str, str]] = []  # (tensorName, isAtomic, offsetLean, valLean)
    accums: List[Tuple[str, str, str]] = []        # (TargetAccumOp, dstLean, srcLean)
    decls: List[Tuple[str, str]] = []              # (varName, exprLean)
    out_set = set(output_names)
    ptr_to_base: Dict[str, str] = {}
    u16_ptrs: Set[str] = {nm for ty, nm in abi_params if ty == "unsigned short*"}
    u16_smem: Set[str] = set()
    smem_fp16_kind: Dict[str, str] = {}
    lines = body.splitlines()
    for idx_line, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        # Track CTA-hoisted pointer aliases (`_Oh_1 = O + ...`) so output stores via `_Oh_1` map to `O`
        m_pdecl = re.match(
            r"^(const\s+)?(unsigned\s+short|unsigned\s+int|unsigned\s+char|signed\s+char|float|int|u64|bool)\*\s*__restrict__\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+",
            line,
        )
        if m_pdecl:
            p_const = m_pdecl.group(1) is not None
            p_ty = re.sub(r"\s+", " ", m_pdecl.group(2))
            p_nm, p_base = m_pdecl.group(3), m_pdecl.group(4)
            ptr_to_base[p_nm] = p_base
            if p_ty == "unsigned short" and not p_const and p_base in u16_ptrs:
                u16_ptrs.add(p_nm)
            continue
        # Track declared unsigned short SMEM buffers and their written bf16/f16 element dtype
        m_u16_dsm = re.match(
            r"^unsigned\s+short\*\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*reinterpret_cast<unsigned\s+short\*>\s*\(\s*__bean_dyn_smem_raw\s*\+\s*\d+\s*\)\s*;$",
            line,
        )
        if m_u16_dsm:
            u16_smem.add(m_u16_dsm.group(1))
            continue
        m_u16_ssm = re.match(r"^__shared__\s+unsigned\s+short\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*\d+\s*\]\s*;$", line)
        if m_u16_ssm:
            u16_smem.add(m_u16_ssm.group(1))
            continue
        m_sm_wr = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[", line)
        if m_sm_wr and m_sm_wr.group(1) in u16_smem:
            sm_nm = m_sm_wr.group(1)
            try:
                _, sm_rb = _extract_balanced_brackets(line, m_sm_wr.end() - 1)
                sm_rest = line[sm_rb + 1 :].strip()
                if sm_rest.startswith("=") and not sm_rest.startswith("=="):
                    sm_rhs = sm_rest[1:].rstrip(";").strip()
                    m_fk = re.match(r"^bean_f32_to_(bf16|f16)\s*\(", sm_rhs)
                    if m_fk:
                        fk = m_fk.group(1)
                        prev_fk = smem_fp16_kind.get(sm_nm)
                        if prev_fk is None:
                            smem_fp16_kind[sm_nm] = fk
                        elif prev_fk != fk:
                            smem_fp16_kind[sm_nm] = "__CONFLICT__"
                    else:
                        smem_fp16_kind[sm_nm] = "__CONFLICT__"
            except ValueError:
                pass
            continue
        # (a) atomicAdd(&out[<off>], <rhs>); or bean_atomic_add_{bf16,f16}(&out[<off>], <rhs>);
        m_at = re.match(r"(atomicAdd|bean_atomic_add_bf16|bean_atomic_add_f16)\s*\(\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[", line)
        if m_at and ptr_to_base.get(m_at.group(2), m_at.group(2)) in out_set:
            at_fn = m_at.group(1)
            tn = ptr_to_base.get(m_at.group(2), m_at.group(2))
            inner = line[line.find("(") + 1 : line.rfind(")")]
            args = _split_top_level_args(inner)
            lhs_arg = args[0] if args else ""
            lb = lhs_arg.find("[")
            rb = lhs_arg.rfind("]")
            off_str = lhs_arg[lb + 1 : rb] if (lb != -1 and rb > lb) else ""
            rhs_str = args[1] if len(args) >= 2 else ""
            rhs_l = parse_target_expr_to_lean(rhs_str, in_offset=False)
            if at_fn == "bean_atomic_add_bf16":
                rhs_l = f"(TargetExpr.cast {_lean_str('to_bf16')} {rhs_l})"
            elif at_fn == "bean_atomic_add_f16":
                rhs_l = f"(TargetExpr.cast {_lean_str('to_f16')} {rhs_l})"
            stores.append((
                tn, True,
                parse_target_expr_to_lean(off_str, in_offset=True),
                rhs_l,
            ))
            continue
        # (b) Vectorized store: float4/float2/uint4/uint2/unsigned int (FP32, BF16/FP16, and 1-byte FP8/I8/U8)
        m_vs = re.search(
            r"reinterpret_cast<(float4|float2|uint4|uint2|unsigned int)\*>\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+?)\)\s*\[([^\]]+)\]\s*=\s*(make_(?:float4|float2|uint4|uint2)|bean_pack_(?:bf16|f16)x(?:2|4|8)|bean_pack_(?:f8e4m3|f8e5m2|i8|u8)x4)\s*\((.*)\)\s*;",
            line,
        )
        if m_vs and ptr_to_base.get(m_vs.group(2), m_vs.group(2)) in out_set:
            vtype, tn, base_s, vi_s, packer, args_s = (
                m_vs.group(1), ptr_to_base.get(m_vs.group(2), m_vs.group(2)), m_vs.group(3).strip(),
                m_vs.group(4).strip(), m_vs.group(5), m_vs.group(6),
            )
            off_lean = (
                f"(TargetExpr.binop {_lean_str('+')} "
                f"{parse_target_expr_to_lean(base_s, in_offset=True)} "
                f"{parse_target_expr_to_lean(vi_s, in_offset=True)})"
            )
            spec_pair = _VEC_STORE_SPEC_MAP.get((vtype, packer))
            lanes = _split_top_level_args(args_s)
            if spec_pair is not None and len(lanes) == spec_pair[1]:
                dt_lean = spec_pair[0]
                for lane_rhs in lanes:
                    lane_l = parse_target_expr_to_lean(lane_rhs, in_offset=False)
                    if dt_lean == "DType.bf16":
                        lane_l = f'(TargetExpr.cast "to_bf16" {lane_l})'
                    elif dt_lean == "DType.f16":
                        lane_l = f'(TargetExpr.cast "to_f16" {lane_l})'
                    stores.append((tn, False, off_lean, lane_l))
            elif (vtype == "uint4" and packer == "make_uint4") or (vtype == "uint2" and packer == "make_uint2") or (vtype == "unsigned int" and packer.startswith("bean_pack_")):
                word_calls = [f"{packer}({args_s})"] if vtype == "unsigned int" else lanes
                exp_words = 4 if vtype == "uint4" else (2 if vtype == "uint2" else 1)
                p_dts: List[str] = []
                lane_args: List[str] = []
                ok_1b = len(word_calls) == exp_words
                if ok_1b:
                    for wc in word_calls:
                        m_p4 = re.match(r"^bean_pack_(f8e4m3|f8e5m2|i8|u8)x4\s*\((.*)\)$", wc.strip())
                        if not m_p4:
                            ok_1b = False
                            break
                        p_dts.append(m_p4.group(1))
                        pargs = _split_top_level_args(m_p4.group(2))
                        if len(pargs) != 4:
                            ok_1b = False
                            break
                        lane_args.extend(pargs)
                if ok_1b and len(set(p_dts)) == 1 and len(lane_args) == 4 * exp_words:
                    cast_tag = f"to_{p_dts[0]}"
                    for lane_rhs in lane_args:
                        lane_l = f'(TargetExpr.cast {_lean_str(cast_tag)} {parse_target_expr_to_lean(lane_rhs, in_offset=False)})'
                        stores.append((tn, False, off_lean, lane_l))
                else:
                    stores.append((tn, False, off_lean, "TargetExpr.unknown"))
            else:
                stores.append((tn, False, off_lean, "TargetExpr.unknown"))
            continue
        # (b2) Direct 128-bit SMEM->GMEM uint4 copy for BF16/FP16 epilogue:
        #      `reinterpret_cast<uint4*>(T + base)[vidx] = *reinterpret_cast<const uint4*>(&S[sm_base]);`
        m_vs_sm = re.match(
            r"^reinterpret_cast<uint4\*>\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*(.+?)\)\s*\[([^\]]+)\]\s*=\s*\*reinterpret_cast<const\s+uint4\*>\s*\(\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\]\s*\)\s*;$",
            line,
        )
        if m_vs_sm and ptr_to_base.get(m_vs_sm.group(1), m_vs_sm.group(1)) in out_set:
            t_raw = m_vs_sm.group(1)
            tn = ptr_to_base.get(t_raw, t_raw)
            base_s, vi_s, sm_buf, sm_base_s = (
                m_vs_sm.group(2).strip(),
                m_vs_sm.group(3).strip(),
                m_vs_sm.group(4),
                m_vs_sm.group(5).strip(),
            )
            off_lean = (
                f"(TargetExpr.binop {_lean_str('+')} "
                f"{parse_target_expr_to_lean(base_s, in_offset=True)} "
                f"{parse_target_expr_to_lean(vi_s, in_offset=True)})"
            )
            sm_dt = smem_fp16_kind.get(sm_buf)
            lanes_l = (
                _expand_direct_u4_smem_lanes(sm_buf, sm_base_s, sm_dt)
                if (t_raw in u16_ptrs and sm_buf in u16_smem and sm_dt in ("bf16", "f16"))
                else None
            )
            if lanes_l is not None:
                to_cast = "to_bf16" if sm_dt == "bf16" else "to_f16"
                for lane_l in lanes_l:
                    stores.append((tn, False, off_lean, f'(TargetExpr.cast "{to_cast}" {lane_l})'))
            else:
                stores.append((tn, False, off_lean, "TargetExpr.unknown"))
            continue
        # (c) Scalar / algorithmic store: out[<off>] = <rhs>;  (or `out[<off>] = __sv; }`)
        m_st = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\[", line)
        if m_st and ptr_to_base.get(m_st.group(1), m_st.group(1)) in out_set:
            tn = ptr_to_base.get(m_st.group(1), m_st.group(1))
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

        # (d2) Extended monoid combines: Entropy / Welford / ArgMin / ArgMax
        m_ext_c = re.match(r"(bean_entropy_combine|bean_welford_combine|bean_argmin_combine|bean_argmax_combine)\s*\((.*)\)\s*;$", line)
        if m_ext_c and not _is_reduce_internal_line(line):
            fn = m_ext_c.group(1)
            args = _split_top_level_args(m_ext_c.group(2))
            if fn in ("bean_entropy_combine", "bean_welford_combine") and len(args) == 6:
                op_c = "TargetAccumOp.entropyCombine" if fn == "bean_entropy_combine" else "TargetAccumOp.welfordCombine"
                dst_l = (
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[0])} "
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[1])} {parse_target_expr_to_lean(args[2])}))"
                )
                src_l = (
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[3])} "
                    f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[4])} {parse_target_expr_to_lean(args[5])}))"
                )
                accums.append((op_c, dst_l, src_l))
            elif fn in ("bean_argmin_combine", "bean_argmax_combine") and len(args) == 4:
                op_c = "TargetAccumOp.argminCombine" if fn == "bean_argmin_combine" else "TargetAccumOp.argmaxCombine"
                dst_l = f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[0])} {parse_target_expr_to_lean(args[1])})"
                src_l = f"(TargetExpr.binop {_lean_str(',')} {parse_target_expr_to_lean(args[2])} {parse_target_expr_to_lean(args[3])})"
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
            m_dot = re.match(r"^bean_dot_(simd|bf16|f16|f8e4m3_f8e5m2|f8e5m2_f8e4m3|f8e4m3|f8e5m2|i8)\s*\((.*)\)$", rhs_s)
            if m_dot and op_s == "+=":
                dot_kind = m_dot.group(1)
                dargs = _split_top_level_args(m_dot.group(2))
                if dot_kind == "simd" and len(dargs) == 4:
                    a_l = _parse_ptr_plus_off(dargs[0])
                    b_l = _parse_ptr_plus_off(dargs[1])
                    k_l = parse_target_expr_to_lean(dargs[2], in_offset=False)
                    sw_l = parse_target_expr_to_lean(dargs[3], in_offset=False)
                    k_tail = f"(TargetExpr.binop {_lean_str(',')} {k_l} {sw_l})"
                    src_l = f"(TargetExpr.binop {_lean_str(',')} {a_l} (TargetExpr.binop {_lean_str(',')} {b_l} {k_tail}))"
                    accums.append(("TargetAccumOp.dotAccum", parse_target_expr_to_lean(lhs_s), src_l))
                elif dot_kind in ("bf16", "f16", "f8e4m3", "f8e5m2", "f8e4m3_f8e5m2", "f8e5m2_f8e4m3", "i8") and len(dargs) == 3:
                    a_l = _parse_ptr_plus_off(dargs[0])
                    b_l = _parse_ptr_plus_off(dargs[1])
                    k_l = parse_target_expr_to_lean(dargs[2], in_offset=False)
                    src_l = f"(TargetExpr.binop {_lean_str(',')} {a_l} (TargetExpr.binop {_lean_str(',')} {b_l} {k_l}))"
                    dop_map = {
                        "bf16": "TargetAccumOp.dotAccumBF16",
                        "f16": "TargetAccumOp.dotAccumF16",
                        "f8e4m3": "TargetAccumOp.dotAccumF8E4M3",
                        "f8e5m2": "TargetAccumOp.dotAccumF8E5M2",
                        "f8e4m3_f8e5m2": "TargetAccumOp.dotAccumF8E4M3F8E5M2",
                        "f8e5m2_f8e4m3": "TargetAccumOp.dotAccumF8E5M2F8E4M3",
                        "i8": "TargetAccumOp.dotAccumI8",
                    }
                    accums.append((dop_map[dot_kind], parse_target_expr_to_lean(lhs_s), src_l))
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

        # (g) Max / Min monoid updates: `<dst> = (fmaxf|std::fmax|fminf|std::fmin)(<dst>, <src>);`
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
        m_min = re.match(r"^(.+?)\s*=\s*(?:fminf|std::fmin)\s*\((.*)\)\s*;$", line)
        if m_min:
            dst_s = m_min.group(1).strip()
            margs = _split_top_level_args(m_min.group(2))
            if len(margs) == 2 and margs[0].strip() == dst_s:
                accums.append((
                    "TargetAccumOp.minUpdate",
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
    init_byte_ptrs = {
        nm for ty, nm in abi_params
        if ty in ("const unsigned char*", "unsigned char*", "const signed char*", "signed char*")
    }
    init_u16_ptrs = {
        nm for ty, nm in abi_params
        if ty == "unsigned short*"
    }
    body_stmts = parse_target_body_to_lean(
        body,
        gmem_names=set(param_names),
        launch_wave_size=launch_wave_size,
        prefer_512=prefer_512,
        byte_ptrs=init_byte_ptrs,
        u16_ptrs=init_u16_ptrs,
    )
    return {
        "arch": _target_arch_to_lean(target),
        "kernelName": kernel_name,
        "paramNames": param_names,
        "dimNames": dim_names,
        "abiParams": abi_params,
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
        "body": body_stmts,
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
    abi_s = _lean_list([
        f"({_lean_str(ty)}, {_lean_str(nm)})"
        for ty, nm in scan.get("abiParams", [])
    ])
    body_s = _lean_list(scan.get("body", []))
    return (
        f"{{ arch := {scan['arch']}, "
        f"kernelName := {_lean_str(scan['kernelName'])}, "
        f"paramNames := {_lean_list([_lean_str(x) for x in scan['paramNames']])}, "
        f"dimNames := {_lean_list([_lean_str(x) for x in scan['dimNames']])}, "
        f"abiParams := {abi_s}, "
        f"launchWaveSize := {scan['launchWaveSize']}, "
        f"launchThreads := {scan['launchThreads']}, "
        f"launchSmemBytes := {scan['launchSmemBytes']}, "
        f"hasPtxAsm := {'true' if scan['hasPtxAsm'] else 'false'}, "
        f"waveMaskLiterals := {_lean_list([str(m) for m in scan['waveMaskLiterals']])}, "
        f"ctaBarrierCount := {scan['ctaBarrierCount']}, "
        f"usesAtomicAdd := {'true' if scan['usesAtomicAdd'] else 'false'}, "
        f"usesFastMathIntrinsic := {'true' if scan['usesFastMathIntrinsic'] else 'false'}, "
        f"stores := {stores_s}, accums := {accums_s}, decls := {decls_s}, body := {body_s} }}"
    )


# ---------------------------------------------------------------------------
# 6. Lean 4 Certificate Execution & Strict `#print axioms` Audit
# ---------------------------------------------------------------------------

def _run_lean_certificate(
    lean_src: str,
    theorem_name: str,
    timeout_s: int = 90,
    *,
    lean_dir: Optional[Union[str, Path]] = None,
) -> Tuple[bool, List[str], str]:
    """Run Lean 4 (`bean_lean_runner.run_lean`) on a generated certificate and enforce strict axiom hygiene."""
    from bean_lean_runner import run_lean

    resolved_lean_dir = resolve_lean_dir(lean_dir)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", prefix="bean_strict_", dir="/tmp", delete=False
    ) as tf:
        tf.write(lean_src)
        cert_path = Path(tf.name)
    try:
        proc = run_lean([str(cert_path)], resolved_lean_dir, timeout_s=timeout_s)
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


def verify_ml_strict_batch(
    requests: Sequence[Dict[str, Any]],
    *,
    max_workers: Optional[int] = None,
) -> List["StrictVerifyResult"]:
    """Verify multiple independent ML compilation requests in parallel across Lean 4 worker processes.

    Each element of `requests` is a kwargs dict forwarded directly to `verify_ml_strict(...)`.
    Preserves exact per-certificate Lean kernel checks and `#print axioms` audits while scaling
    across CPU cores.
    """
    from bean_lean_runner import map_parallel

    return map_parallel(lambda kw: verify_ml_strict(**kw), requests, max_workers=max_workers)


# ---------------------------------------------------------------------------
# 7. Public Entry Points (`verify_ml_strict`, `verify_alg_strict`, `verify_alg_bytecode_strict`)
# ---------------------------------------------------------------------------

def _check_ml_v052_unsupported(
    prog: ast.BeanProgram,
    km: kir_mod.KernelModule,
    orig_prog: Optional[ast.BeanProgram] = None,
) -> Optional[str]:
    """Return an explicit fail-closed reason if `prog`, `orig_prog`, or `km` uses v0.5.2
    constructs (`ContractSp24Expr`, `BlockScaleExpr`, `SliceRange`, operand views, `k_gather`,
    `KCtaAny`, or `KTcMmaGrid.is_sp24`) not yet modeled in `strict_v1` Lean validation."""

    def _scan_ast_expr(e: Optional[ast.Expr]) -> Optional[str]:
        if e is None:
            return None
        if isinstance(e, ast.ContractSp24Expr):
            return "v0.5.2 ContractSp24Expr (`contract_sp24`) is not yet supported in strict_v1 (fail-closed)"
        if isinstance(e, ast.BlockScaleExpr):
            return "v0.5.2 BlockScaleExpr (`block_scale`) is not yet supported in strict_v1 (fail-closed)"
        if isinstance(e, ast.SliceRange):
            return "v0.5.2 SliceRange is not yet supported in strict_v1 (fail-closed)"
        if isinstance(e, ast.ContractExpr):
            if not isinstance(e.lhs, ast.IndexExpr) or not isinstance(e.rhs, ast.IndexExpr):
                return (
                    f"v0.5.2 contraction operand view ({type(e.lhs).__name__}, {type(e.rhs).__name__}) "
                    f"is not yet supported in strict_v1 (fail-closed)"
                )
            for ix in list(e.lhs.indices) + list(e.rhs.indices):
                if isinstance(ix, ast.SliceRange) or ast._is_k_gather_slice(ix):
                    return "v0.5.2 sub-K SliceRange or k_gather contraction is not yet supported in strict_v1 (fail-closed)"
            return _scan_ast_expr(e.lhs) or _scan_ast_expr(e.rhs)
        if isinstance(e, ast.IndexExpr):
            for ix in e.indices:
                if ast._is_k_gather_slice(ix):
                    return "v0.5.2 k_gather slice is not yet supported in strict_v1 (fail-closed)"
                err = _scan_ast_expr(ix)
                if err:
                    return err
            return None
        if isinstance(e, ast.GatherExpr):
            for ix in e.indices:
                err = _scan_ast_expr(ix)
                if err:
                    return err
            return None
        if isinstance(e, ast.UnaryOp):
            return _scan_ast_expr(e.arg)
        if isinstance(e, ast.BitOpExpr):
            for a in e.args:
                err = _scan_ast_expr(a)
                if err:
                    return err
            return None
        if isinstance(e, ast.BinOp):
            return _scan_ast_expr(e.lhs) or _scan_ast_expr(e.rhs)
        if isinstance(e, ast.MaskExpr):
            return _scan_ast_expr(e.cond) or _scan_ast_expr(e.true_val) or _scan_ast_expr(e.false_val)
        if isinstance(e, ast.ClampExpr):
            return _scan_ast_expr(e.expr) or _scan_ast_expr(e.lo) or _scan_ast_expr(e.hi)
        if isinstance(e, ast.OuterExpr):
            return _scan_ast_expr(e.lhs) or _scan_ast_expr(e.rhs)
        if isinstance(e, (ast.SafeIdxExpr, ast.SortExpr)):
            return _scan_ast_expr(e.expr)
        if isinstance(e, ast.RandExpr):
            return _scan_ast_expr(e.seed) or _scan_ast_expr(e.stream) or _scan_ast_expr(e.step)
        if isinstance(e, ast.PopOpExpr):
            return _scan_ast_expr(e.arg)
        if isinstance(e, ast.OracleCallExpr):
            return _scan_ast_expr(e.arg)
        if isinstance(e, ast.TupleExpr):
            for el in e.elems:
                err = _scan_ast_expr(el)
                if err:
                    return err
            return None
        if isinstance(e, ast.LetExpr):
            for st in e.stmts:
                err = _scan_ast_expr(st.rhs)
                if err:
                    return err
            return _scan_ast_expr(e.result)
        if isinstance(e, ast.TileFoldExpr):
            for st in e.body_stmts:
                err = _scan_ast_stmt(st)
                if err:
                    return err
            return _scan_ast_expr(e.result)
        if isinstance(e, ast.ScanFoldExpr):
            err = _scan_ast_expr(e.reset_cond)
            if err:
                return err
            for st in e.body_stmts:
                err = _scan_ast_stmt(st)
                if err:
                    return err
            return _scan_ast_expr(e.result)
        return None

    def _scan_ast_stmt(st: ast.Stmt) -> Optional[str]:
        if isinstance(st, ast.LetStmt):
            return _scan_ast_expr(st.rhs)
        if isinstance(st, ast.StoreStmt):
            for ix in st.indices:
                err = _scan_ast_expr(ix)
                if err:
                    return err
            return _scan_ast_expr(st.rhs)
        if isinstance(st, (ast.ParStmt, ast.ForStmt)):
            for s in st.body:
                err = _scan_ast_stmt(s)
                if err:
                    return err
            return None
        if isinstance(st, ast.IfStmt):
            err = _scan_ast_expr(st.cond)
            if err:
                return err
            for s in st.then_body:
                err = _scan_ast_stmt(s)
                if err:
                    return err
            for s in st.else_body:
                err = _scan_ast_stmt(s)
                if err:
                    return err
            return None
        if isinstance(st, ast.WhileTileStmt):
            err = _scan_ast_expr(st.cond)
            if err:
                return err
            for _, ce in (st.carry_inits or ()):
                err = _scan_ast_expr(ce)
                if err:
                    return err
            for s in st.body:
                err = _scan_ast_stmt(s)
                if err:
                    return err
            for _, ue in (st.carry_updates or ()):
                err = _scan_ast_expr(ue)
                if err:
                    return err
            return None
        return None

    def _scan_kexpr(e: Optional[kir_mod.KExpr]) -> Optional[str]:
        if e is None:
            return None
        if isinstance(e, kir_mod.KLetExpr):
            return _scan_kstmts(e.stmts) or _scan_kexpr(e.result)
        if isinstance(e, kir_mod.KUnOp):
            return _scan_kexpr(e.arg)
        if isinstance(e, kir_mod.KBinOp):
            return _scan_kexpr(e.lhs) or _scan_kexpr(e.rhs)
        if isinstance(e, kir_mod.KFma):
            return _scan_kexpr(e.a) or _scan_kexpr(e.b) or _scan_kexpr(e.c)
        if isinstance(e, kir_mod.KSelect):
            return _scan_kexpr(e.cond) or _scan_kexpr(e.true_val) or _scan_kexpr(e.false_val)
        return None

    def _scan_kstmts(stmts: Sequence[kir_mod.KStmt]) -> Optional[str]:
        for st in stmts:
            if isinstance(st, kir_mod.KCtaAny):
                return "v0.5.2 KCtaAny (CTA-uniform ballot tile skip) is not yet supported in strict_v1 (fail-closed)"
            if isinstance(st, kir_mod.KTcMmaGrid) and bool(getattr(st, "is_sp24", False)):
                return "v0.5.2 KTcMmaGrid is_sp24=True is not yet supported in strict_v1 (fail-closed)"
            if isinstance(st, kir_mod.KLoop):
                err = _scan_kstmts(st.body)
                if err:
                    return err
            elif isinstance(st, kir_mod.KIf):
                err = _scan_kexpr(st.cond) or _scan_kstmts(st.then_body) or _scan_kstmts(st.else_body)
                if err:
                    return err
            elif isinstance(st, kir_mod.KTileScan):
                err = _scan_kstmts(st.body_stmts) or _scan_kstmts(st.epilogue_stmts)
                if err:
                    return err
            elif isinstance(st, kir_mod.KDeclScalar):
                err = _scan_kexpr(st.init)
                if err:
                    return err
            elif isinstance(st, kir_mod.KAssign):
                err = _scan_kexpr(st.lhs) or _scan_kexpr(st.rhs)
                if err:
                    return err
            elif isinstance(st, kir_mod.KStoreGmem):
                err = _scan_kexpr(st.val)
                if err:
                    return err
        return None

    for p in (prog, orig_prog):
        if p is None:
            continue
        for st in p.body:
            err = _scan_ast_stmt(st)
            if err:
                return err
    return _scan_kstmts(km.body)


def verify_ml_strict(
    prog: ast.BeanProgram,
    km: kir_mod.KernelModule,
    target_code: str,
    *,
    orig_prog: Optional[ast.BeanProgram] = None,
    v2_genome: Optional[Any] = None,
    kernel_name: Optional[str] = None,
    fp_contract: str = "auto",
    hw_contract: str = "auto",
    timeout_s: int = 90,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """End-to-end Lean 4 formal translation validation for an ML tensor kernel.
    - When `v2_genome` (`.gbean` v2 `GBeanFile`) is supplied: certifies raw 6-byte v2 genome
      decoding (ISA dictionary + tombstones + const pools + banks + `LetExpr`) -> optional
      optimization -> executable `KernelIR` -> emitted target control-flow via `end_to_end_v2_ml_sound`.
    - When `orig_prog` is supplied without `v2_genome`: certifies `orig_prog` -> optimized `prog`
      -> `km` -> emitted target via `end_to_end_ml_opt_sound`.
    - Otherwise: certifies `prog` -> `km` -> emitted target via `end_to_end_ml_sound`."""
    fn_name = kernel_name or km.name
    fp_lean, fp_label = _fp_contract_to_lean(fp_contract, km)
    hw_lean, hw_label = _hw_contract_to_lean(hw_contract, km.launch.target, km.launch.warp_size)
    if getattr(km, "packed_half_alu", False):
        return StrictVerifyResult(
            ok=False, mode="ml", fp_contract=fp_label, hw_contract=hw_label,
            error="packed_half_alu=True uses native bf16x2/f16x2 rounding outside strict_v1 FP32 contract (disable packed_half_alu for strict_v1)",
        )
    v052_err = _check_ml_v052_unsupported(prog, km, orig_prog=orig_prog)
    if v052_err is not None:
        return StrictVerifyResult(
            ok=False,
            version=STRICT_VERIFIER_VERSION,
            mode="ml",
            fp_contract=fp_label,
            hw_contract=hw_label,
            error=v052_err,
        )
    exp_assumes = tuple(
        (c.dim, c.op, int(c.value))
        for c in getattr(prog, "assumptions", ())
        if c.dim in set(km.dim_args)
    )
    if tuple(getattr(km, "assumptions", ())) != exp_assumes:
        return StrictVerifyResult(
            ok=False, mode="ml", fp_contract=fp_label, hw_contract=hw_label,
            error=f"KIR assumptions {getattr(km, 'assumptions', ())} do not match declared program assumptions {exp_assumes}",
        )
    hw_target_str = (
        "rocm_rdna" if hw_lean == "HWContract.rocmRDNA"
        else "rocm_cdna" if hw_lean == "HWContract.rocmCDNA"
        else km.launch.target
    )
    try:
        src_lean = serialize_src_ml_prog(prog)
        orig_lean = serialize_src_ml_prog(orig_prog) if orig_prog is not None else None
        v2_lean = serialize_v2_genome(v2_genome) if v2_genome is not None else None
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

    if v2_lean is not None:
        thm = "BeanCert.strict_v2_ml_correct"
        decoded_lean = orig_lean if orig_lean is not None else src_lean
        opt_opt_lean = f"(some certOptSrc)" if orig_lean is not None else "none"
        opt_def_line = f"\ndef certOptSrc : SrcMLProg :=\n  {src_lean}\n" if orig_lean is not None else ""
        lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 8000000
set_option maxRecDepth 8192
set_option linter.defProp false

namespace BeanCert

def certV2Genome : V2Genome :=
  {v2_lean}

def certDecodedSrc : SrcMLProg :=
  {decoded_lean}
{opt_def_line}
def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certFP : FPContract := {fp_lean}
def certHW : HWContract := {hw_lean}

theorem strict_v2_ml_valid :
    validateEndToEndV2ML certV2Genome certDecodedSrc {opt_opt_lean} certKIR certTgt certFP certHW = true := by
  decide

def strict_v2_ml_correct :=
  end_to_end_v2_ml_sound certV2Genome certDecodedSrc {opt_opt_lean} certKIR certTgt certFP certHW strict_v2_ml_valid

end BeanCert

#print axioms {thm}
"""
        ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
        return StrictVerifyResult(
            ok=ok,
            version=STRICT_VERIFIER_VERSION,
            mode="ml_v2_opt" if orig_lean is not None else "ml_v2",
            theorem_name=thm,
            axioms=axioms,
            fp_contract=fp_label,
            hw_contract=hw_label,
            error=err,
            lean_source=lean_src,
            scope="v2_genome_to_target",
            genome_decode_verified=ok,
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
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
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
        scope="src_to_target",
        genome_decode_verified=False,
    )


def verify_ml_direct_exec_strict(
    prog: ast.BeanProgram,
    km: kir_mod.KernelModule,
    target_code: str,
    *,
    kernel_name: Optional[str] = None,
    fp_contract: str = "auto",
    hw_contract: str = "auto",
    timeout_s: int = 90,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Big-step operational source-to-target simulation certificate (`end_to_end_ml_exec_sound`):
    proves `evalMLProg M src st = .ok outMem -> evalTargetProg M tgt kst = .ok outMem`
    for EVERY `ArithModel V` and related initial state! Fails closed outside the verified direct-exec subset."""
    fn_name = kernel_name or km.name
    fp_lean, fp_label = _fp_contract_to_lean(fp_contract, km)
    hw_lean, hw_label = _hw_contract_to_lean(hw_contract, km.launch.target, km.launch.warp_size)
    if getattr(km, "packed_half_alu", False):
        return StrictVerifyResult(
            ok=False, mode="ml_exec", fp_contract=fp_label, hw_contract=hw_label,
            error="packed_half_alu=True uses native bf16x2/f16x2 rounding outside strict_v1 FP32 contract",
        )
    v052_err = _check_ml_v052_unsupported(prog, km)
    if v052_err is not None:
        return StrictVerifyResult(
            ok=False,
            version=STRICT_VERIFIER_VERSION,
            mode="ml_exec",
            fp_contract=fp_label,
            hw_contract=hw_label,
            error=v052_err,
        )
    exp_assumes_de = tuple(
        (c.dim, c.op, int(c.value))
        for c in getattr(prog, "assumptions", ())
        if c.dim in set(km.dim_args)
    )
    if tuple(getattr(km, "assumptions", ())) != exp_assumes_de:
        return StrictVerifyResult(
            ok=False, mode="ml_exec", fp_contract=fp_label, hw_contract=hw_label,
            error=f"KIR assumptions {getattr(km, 'assumptions', ())} do not match declared program assumptions {exp_assumes_de}",
        )
    try:
        src_lean = serialize_src_ml_prog(prog)
        kir_lean = serialize_kprogram(km, hw_target=km.launch.target)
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
            ok=False, mode="ml_exec", fp_contract=fp_label, hw_contract=hw_label,
            error=f"Serialization/scanning error: {exc}",
        )

    thm = "BeanCert.strict_ml_exec_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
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

theorem strict_ml_exec_valid :
    validateEndToEndMLDirectExec certSrc certKIR certTgt certFP certHW = true := by
  decide

def strict_ml_exec_correct :=
  end_to_end_ml_exec_sound certSrc certKIR certTgt certFP certHW strict_ml_exec_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="ml_exec",
        theorem_name=thm,
        axioms=axioms,
        fp_contract=fp_label,
        hw_contract=hw_label,
        error=err,
        lean_source=lean_src,
        scope="src_to_target_exec",
        exec_simulation_verified=ok,
    )


def verify_interval_skip_strict(
    skip_certs_lean: Sequence[str],
    *,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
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
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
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
    lean_dir: Optional[Union[str, Path]] = None,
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
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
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
    orig_prog: Optional[ast.BeanProgram] = None,
    v2_genome: Optional[Any] = None,
    kernel_name: Optional[str] = None,
    fp_contract: str = "auto",
    hw_contract: str = "cpu",
    timeout_s: int = 90,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """End-to-end Lean 4 formal translation validation for an algorithmic Bean program:
    - When `v2_genome` (`.gbean` v2 `GBeanFile`) is supplied: certifies raw 6-byte v2 decoding
      + optional optimization + `KernelIR` + target control-flow via `end_to_end_v2_alg_sound`.
    - When `orig_prog` is supplied without `v2_genome`: certifies `orig_prog` -> optimized `prog`
      -> `KProgram` -> `TargetModule` via `end_to_end_alg_opt_sound`.
    - Otherwise: certifies `SrcAlgProg` -> `KProgram` -> `TargetModule` via `end_to_end_alg_src_sound`."""
    fn_name = kernel_name or km.name
    fp_lean, fp_label = _fp_contract_to_lean(fp_contract, km)
    hw_lean, hw_label = _hw_contract_to_lean(hw_contract, km.launch.target, km.launch.warp_size)
    try:
        src_lean = serialize_src_alg_prog(prog, prefer_512=False, layout=None)
        orig_lean = serialize_src_alg_prog(orig_prog, prefer_512=False, layout=None) if orig_prog is not None else None
        v2_lean = serialize_v2_genome(v2_genome) if v2_genome is not None else None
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

    if v2_lean is not None:
        thm = "BeanCert.strict_v2_alg_correct"
        decoded_lean = orig_lean if orig_lean is not None else src_lean
        opt_opt_lean = "(some certOptSrc)" if orig_lean is not None else "none"
        opt_def_line = f"\ndef certOptSrc : SrcAlgProg :=\n  {src_lean}\n" if orig_lean is not None else ""
        lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 8000000
set_option maxRecDepth 8192
set_option linter.defProp false

namespace BeanCert

def certV2Genome : V2Genome :=
  {v2_lean}

def certDecodedSrc : SrcAlgProg :=
  {decoded_lean}
{opt_def_line}
def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certFP : FPContract := {fp_lean}
def certHW : HWContract := {hw_lean}

theorem strict_v2_alg_valid :
    validateEndToEndV2Alg certV2Genome certDecodedSrc {opt_opt_lean} certKIR certTgt certFP certHW = true := by
  decide

def strict_v2_alg_correct :=
  end_to_end_v2_alg_sound certV2Genome certDecodedSrc {opt_opt_lean} certKIR certTgt certFP certHW strict_v2_alg_valid

end BeanCert

#print axioms {thm}
"""
        ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
        return StrictVerifyResult(
            ok=ok,
            version=STRICT_VERIFIER_VERSION,
            mode="alg_v2_opt" if orig_lean is not None else "alg_v2",
            theorem_name=thm,
            axioms=axioms,
            fp_contract=fp_label,
            hw_contract=hw_label,
            error=err,
            lean_source=lean_src,
            scope="v2_genome_to_target",
            genome_decode_verified=ok,
        )

    if orig_lean is not None:
        thm = "BeanCert.strict_alg_opt_correct"
        lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 6000000
set_option maxRecDepth 8192
set_option linter.defProp false

namespace BeanCert

def certOrigSrc : SrcAlgProg :=
  {orig_lean}

def certSrc : SrcAlgProg :=
  {src_lean}

def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certFP : FPContract := {fp_lean}
def certHW : HWContract := {hw_lean}

theorem strict_alg_opt_valid :
    validateEndToEndAlgWithOpt certOrigSrc certSrc certKIR certTgt certFP certHW = true := by
  decide

def strict_alg_opt_correct :=
  end_to_end_alg_opt_sound certOrigSrc certSrc certKIR certTgt certFP certHW strict_alg_opt_valid

end BeanCert

#print axioms {thm}
"""
        ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
        return StrictVerifyResult(
            ok=ok,
            version=STRICT_VERIFIER_VERSION,
            mode="alg_opt",
            theorem_name=thm,
            axioms=axioms,
            fp_contract=fp_label,
            hw_contract=hw_label,
            error=err,
            lean_source=lean_src,
            scope="src_to_target",
            genome_decode_verified=False,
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
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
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
        scope="src_to_target",
        genome_decode_verified=False,
    )


def verify_alg_direct_exec_strict(
    prog: ast.BeanProgram,
    km: kir_mod.KernelModule,
    target_code: str,
    *,
    kernel_name: Optional[str] = None,
    fp_contract: str = "auto",
    hw_contract: str = "cpu",
    timeout_s: int = 90,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Big-step operational source-to-KIR simulation + full target body verification
    for algorithmic programs via `end_to_end_alg_exec_sound`."""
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
            ok=False, mode="alg_exec", fp_contract=fp_label, hw_contract=hw_label,
            error=f"Serialization/scanning error: {exc}",
        )

    thm = "BeanCert.strict_alg_exec_correct"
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

theorem strict_alg_exec_valid :
    validateEndToEndAlgDirectExec certSrc certKIR certTgt certFP certHW = true := by
  decide

def strict_alg_exec_correct :=
  end_to_end_alg_exec_sound certSrc certKIR certTgt certFP certHW strict_alg_exec_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="alg_exec",
        theorem_name=thm,
        axioms=axioms,
        fp_contract=fp_label,
        hw_contract=hw_label,
        error=err,
        lean_source=lean_src,
        scope="src_to_target_exec",
        exec_simulation_verified=ok,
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
    lean_dir: Optional[Union[str, Path]] = None,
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
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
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
        scope="v1_genome_to_target" if genome_bytes is not None else "src_to_target",
        genome_decode_verified=bool(ok and genome_bytes is not None),
    )


def verify_alg_bytecode_strict(
    prog: ast.BeanProgram,
    bytecode: CompiledBytecode,
    *,
    genome_bytes: Optional[bytes] = None,
    packed_words: Optional[Sequence[int]] = None,
    timeout_s: int = 90,
    lean_dir: Optional[Union[str, Path]] = None,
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
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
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


# ---------------------------------------------------------------------------
# 8. Bean v0.4 P2-13 Extended `strict_v1` Formal Verifiers (Areas 1..6)
# ---------------------------------------------------------------------------

def _fp8_fmt_to_lean(fmt: str) -> str:
    f = (fmt or "").strip().lower()
    if f in ("e4m3", "e4m3fn", "f8e4m3", "float8_e4m3fn"):
        return "FP8Format.e4m3fn"
    if f in ("e5m2", "f8e5m2", "float8_e5m2"):
        return "FP8Format.e5m2"
    raise ValueError(f"Unsupported FP8 format: {fmt!r}")


def _fp8_gran_to_lean(gran: str) -> str:
    g = (gran or "").strip().lower()
    m = {
        "tensor": "FP8ScaleGranularity.tensor",
        "row": "FP8ScaleGranularity.row",
        "block_1x128": "FP8ScaleGranularity.block_1x128",
        "block_128x128": "FP8ScaleGranularity.block_128x128",
    }
    if g not in m:
        raise ValueError(f"Unsupported FP8 scale granularity: {gran!r}")
    return m[g]


def _fp8_rounding_to_lean(rounding: str, saturate: bool = True) -> str:
    r = (rounding or "").strip().lower()
    if r in ("rn_satfinite", "rne_satfinite") or (r == "rne" and saturate):
        return "FP8RoundingMode.rn_satfinite"
    if r in ("rn_nonsat", "rne") and not saturate:
        return "FP8RoundingMode.rn_nonsat"
    if r == "rtz":
        return "FP8RoundingMode.rtz"
    raise ValueError(f"Unsupported FP8 rounding mode: {rounding!r} (saturate={saturate})")


def _fp8_accum_to_lean(acc: str) -> str:
    a = (acc or "").strip().lower()
    m = {"f32": "FP8AccumDtype.f32", "f16": "FP8AccumDtype.f16", "bf16": "FP8AccumDtype.bf16"}
    if a not in m:
        raise ValueError(f"Unsupported FP8 accumulation dtype: {acc!r}")
    return m[a]


def _invalid_scale_policy_to_lean(pol: str) -> str:
    p = (pol or "").strip().lower()
    if p in ("reject_or_nan", "fault_or_nan", "raise", "nan"):
        return "InvalidScalePolicy.reject_or_nan"
    if p in ("silent_clamp", "clamp"):
        return "InvalidScalePolicy.silent_clamp"
    raise ValueError(f"Unsupported invalid_scale_policy: {pol!r}")


def _reg_pack_dtype_to_lean(pack_dtype: str) -> str:
    m = {
        "bf16x2": "RegPackDType.bf16x2",
        "f16x2": "RegPackDType.f16x2",
        "f8e4m3x4": "RegPackDType.f8e4m3x4",
        "f8e5m2x4": "RegPackDType.f8e5m2x4",
        "f32x4": "RegPackDType.f32x4",
        "bf16x8": "RegPackDType.bf16x8",
        "f16x8": "RegPackDType.f16x8",
        "f8e4m3x16": "RegPackDType.f8e4m3x16",
        "f8e5m2x16": "RegPackDType.f8e5m2x16",
    }
    if pack_dtype not in m:
        raise ValueError(f"Unsupported RegPackDType: {pack_dtype!r}")
    return m[pack_dtype]


def _scan_cuda_for_p4_bwd(
    cuda_code: str,
    expected_outputs: Sequence[str],
) -> Tuple[List[str], List[str], int]:
    """Scan emitted Pattern-4 attention backward CUDA for output stores, accumulator resets, and MMA calls."""
    # Map hoisted pointer aliases (e.g. `unsigned short* __restrict__ _Oh_0 = dQ + ...`) back to base output names
    aliases_for: Dict[str, List[str]] = {out_nm: [out_nm, f"{out_nm}h"] for out_nm in expected_outputs}
    for m_p in re.finditer(
        r"(?:unsigned\s+short|float|unsigned\s+char)\*\s*(?:__restrict__\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+",
        cuda_code,
    ):
        alias_nm, base_nm = m_p.group(1), m_p.group(2)
        if base_nm in aliases_for and alias_nm not in aliases_for[base_nm]:
            aliases_for[base_nm].append(alias_nm)

    stored: List[str] = []
    resets: List[str] = []
    for out_nm in expected_outputs:
        names_re = "|".join(re.escape(nm) for nm in aliases_for[out_nm])
        pat_store = (
            rf"(?:\b(?:{names_re})\s*\[|"
            rf"reinterpret_cast<[^>]+>\s*\(\s*(?:{names_re})\s*\+|"
            rf"bean_atomic_add_(?:bf16|f16)\s*\(\s*&\s*(?:{names_re})\s*\[|"
            rf"atomicAdd\s*\(\s*&\s*(?:{names_re})\s*\[)"
        )
        if re.search(pat_store, cuda_code):
            stored.append(out_nm)
        # Accumulator zero-init: `dK_acc[td][0]=0.f`, `O_acc_0[...] = 0.0f`, `float dQ_acc[...] = ...`
        pat_reset = (
            rf"(?:\b{re.escape(out_nm)}_acc\s*\[[^\]]+\]\s*\[0\]\s*=\s*0|"
            rf"\bO_acc(?:_\d+)?\s*\[[^\]]+\]\s*(?:\[[^\]]+\]\s*)*=\s*0(?:\.0*)?f?|"
            rf"\b{re.escape(out_nm)}_vec\s*\[[^\]]+\]\s*=\s*0)"
        )
        if re.search(pat_reset, cuda_code):
            resets.append(out_nm)
    # Count distinct MMA invocations (`__p4_mma_m16n8k16` or `mma.sync.aligned`)
    n_helper_mma = len(re.findall(r"__p4_mma_m16n8k16\s*\(", cuda_code))
    # Subtract the helper function definition line itself if present
    if "__device__ __forceinline__ void __p4_mma_m16n8k16" in cuda_code:
        n_helper_mma = max(0, n_helper_mma - 1)
    n_ptx_mma = len(re.findall(r"mma\.sync\.aligned\.", cuda_code))
    emitted_mma_count = max(n_helper_mma, n_ptx_mma)
    return stored, resets, emitted_mma_count


def verify_p4_bwd_multi_output_strict(
    *,
    kernel_name: str,
    outputs: Sequence[Dict[str, Any]],
    score_contracts: Sequence[Dict[str, Any]],
    update_contracts: Sequence[Dict[str, Any]],
    outer_dim: int,
    outer_tile: int,
    grid_x: int,
    gqa_group_folded: bool = True,
    gqa_group_size: int = 1,
    cuda_code: Optional[str] = None,
    emitted_stored_outputs: Optional[Sequence[str]] = None,
    emitted_acc_resets: Optional[Sequence[str]] = None,
    emitted_mma_count: Optional[int] = None,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 a multi-output 2-contract Pattern-4 attention backward kernel
    (`gqa_bwd_dq` or fused `gqa_bwd_dkv`) via `validateTargetP4BwdMultiOutput_sound`."""
    if cuda_code is not None:
        sc_stored, sc_resets, sc_mma = _scan_cuda_for_p4_bwd(
            cuda_code, [str(o["output_tensor"]) for o in outputs]
        )
        stored = list(emitted_stored_outputs) if emitted_stored_outputs is not None else sc_stored
        resets = list(emitted_acc_resets) if emitted_acc_resets is not None else sc_resets
        mma_cnt = int(emitted_mma_count) if emitted_mma_count is not None else sc_mma
    else:
        stored = list(emitted_stored_outputs) if emitted_stored_outputs is not None else [
            str(o["output_tensor"]) for o in outputs if o.get("has_active_store", True)
        ]
        resets = list(emitted_acc_resets) if emitted_acc_resets is not None else [
            str(o["output_tensor"]) for o in outputs if o.get("acc_zero_init", True)
        ]
        mma_cnt = int(emitted_mma_count) if emitted_mma_count is not None else (
            sum(1 for sc in score_contracts if sc.get("present", True))
            + sum(1 for uc in update_contracts if uc.get("present", True))
        )

    def _ser_out(o: Dict[str, Any]) -> str:
        return (
            f"{{ outputTensor := {_lean_str(str(o['output_tensor']))}, "
            f"accZeroInit := {'true' if o.get('acc_zero_init', True) else 'false'}, "
            f"hasActiveStore := {'true' if o.get('has_active_store', True) else 'false'}, "
            f"isAtomic := {'true' if o.get('is_atomic', False) else 'false'}, "
            f"mmaChainTag := {_lean_str(str(o['mma_chain_tag']))} }}"
        )

    def _ser_chain(c: Dict[str, Any]) -> str:
        return (
            f"{{ tag := {_lean_str(str(c['tag']))}, "
            f"lhsTensor := {_lean_str(str(c['lhs_tensor']))}, "
            f"rhsTensor := {_lean_str(str(c['rhs_tensor']))}, "
            f"kDim := {_lean_str(str(c['k_dim']))}, "
            f"present := {'true' if c.get('present', True) else 'false'} }}"
        )

    spec_lean = (
        f"{{ kernelName := {_lean_str(kernel_name)}, "
        f"outputs := {_lean_list([_ser_out(o) for o in outputs])}, "
        f"scoreContracts := {_lean_list([_ser_chain(c) for c in score_contracts])}, "
        f"updateContracts := {_lean_list([_ser_chain(c) for c in update_contracts])}, "
        f"outerDim := {max(0, int(outer_dim))}, outerTile := {max(0, int(outer_tile))}, "
        f"gridX := {max(0, int(grid_x))}, "
        f"gqaGroupFolded := {'true' if gqa_group_folded else 'false'}, "
        f"gqaGroupSize := {max(0, int(gqa_group_size))} }}"
    )
    thm = "BeanCert.strict_p4_bwd_multi_output_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certSpec : P4BwdMultiOutputSpec :=
  {spec_lean}

def certStored : List String := {_lean_list([_lean_str(s) for s in stored])}
def certResets : List String := {_lean_list([_lean_str(s) for s in resets])}
def certMmaCnt : Nat := {max(0, int(mma_cnt))}

theorem strict_p4_bwd_valid :
    validateTargetP4BwdMultiOutput certSpec certStored certResets certMmaCnt = true := by
  decide

def strict_p4_bwd_multi_output_correct :=
  validateTargetP4BwdMultiOutput_sound certSpec certStored certResets certMmaCnt strict_p4_bwd_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="p4_bwd_multi_output",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="mixed_standard",
        hw_contract="cuda_sm80+",
        error=err,
        lean_source=lean_src,
    )


def verify_reg_pack_epilogue_strict(
    *,
    output_tensor: str,
    pack_dtype: str,
    lane_mapping: Sequence[int],
    vec_width: int,
    store_width_bits: int,
    has_alignment_guard: bool,
    has_scalar_tail_fallback: bool,
    m_bound_guarded: bool = True,
    n_bound_guarded: bool = True,
    target_has_pack_intrinsic: bool = True,
    prog: Optional[ast.BeanProgram] = None,
    km: Optional[kir_mod.KernelModule] = None,
    target_code: Optional[str] = None,
    kernel_name: Optional[str] = None,
    timeout_s: int = 90,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 a `reg_pack` / vectorised epilogue for exact lane bijection,
    alignment/bounds safety, and scalar-tail coverage via `validateRegPackEpilogue_sound`
    (and `validateRegPackKIR_sound` + `validateTargetRegPackEpilogue_sound` when `prog`/`km`/`target_code` are provided)."""
    try:
        pdt_lean = _reg_pack_dtype_to_lean(pack_dtype)
    except Exception as exc:
        return StrictVerifyResult(ok=False, mode="reg_pack", error=str(exc))

    # If target_code is provided, automatically inspect it for genuine packing intrinsics
    if target_code is not None and target_has_pack_intrinsic:
        has_pack = bool(re.search(
            r"\b(?:bean_pack_(?:bf16|f16)x(?:2|4|8)|bean_pack_(?:f8e4m3|f8e5m2)x4|"
            r"cvt\.rn\.satfinite\.(?:e4m3|e5m2)x2\.f32|make_(?:float4|uint4)|"
            r"reinterpret_cast<(?:unsigned int|uint4|float4)\*>)",
            target_code,
        ))
        target_has_pack_intrinsic = has_pack

    spec_lean = (
        f"{{ outputTensor := {_lean_str(output_tensor)}, "
        f"packDType := {pdt_lean}, "
        f"laneMapping := {_lean_list([str(int(x)) for x in lane_mapping])}, "
        f"vecWidth := {max(0, int(vec_width))}, "
        f"storeWidthBits := {max(0, int(store_width_bits))}, "
        f"hasAlignmentGuard := {'true' if has_alignment_guard else 'false'}, "
        f"hasScalarTailFallback := {'true' if has_scalar_tail_fallback else 'false'}, "
        f"mBoundGuarded := {'true' if m_bound_guarded else 'false'}, "
        f"nBoundGuarded := {'true' if n_bound_guarded else 'false'}, "
        f"targetHasPackIntrinsic := {'true' if target_has_pack_intrinsic else 'false'} }}"
    )

    if prog is not None and km is not None and target_code is not None:
        fn_name = kernel_name or km.name
        try:
            src_lean = serialize_src_ml_prog(prog)
            kir_lean = serialize_kprogram(km, hw_target=km.launch.target)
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
            return StrictVerifyResult(ok=False, mode="reg_pack", error=f"Serialization error: {exc}")

        thm = "BeanCert.strict_reg_pack_kir_tgt_correct"
        lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 4000000
set_option linter.defProp false

namespace BeanCert

def certSrc : SrcMLProg :=
  {src_lean}

def certKIR : KProgram :=
  {kir_lean}

def certTgt : TargetModule :=
  {tgt_lean}

def certSpec : RegPackEpilogueSpec :=
  {spec_lean}

theorem strict_reg_pack_kir_valid :
    validateRegPackKIR certSrc certKIR certSpec = true := by
  decide

theorem strict_reg_pack_tgt_valid :
    validateTargetRegPackEpilogue certSpec certTgt true = true := by
  decide

def strict_reg_pack_kir_tgt_correct :=
  And.intro
    (validateRegPackKIR_sound certSrc certKIR certSpec strict_reg_pack_kir_valid)
    (validateTargetRegPackEpilogue_sound certSpec certTgt true strict_reg_pack_tgt_valid)

end BeanCert

#print axioms {thm}
"""
    else:
        thm = "BeanCert.strict_reg_pack_correct"
        lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certSpec : RegPackEpilogueSpec :=
  {spec_lean}

theorem strict_reg_pack_valid :
    validateRegPackEpilogue certSpec = true := by
  decide

def strict_reg_pack_correct :=
  validateRegPackEpilogue_sound certSpec strict_reg_pack_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="reg_pack",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="mixed_standard",
        hw_contract="cuda",
        error=err,
        lean_source=lean_src,
    )


def _extract_reduce_order_from_bean_source(bean_source: str, split_k: int) -> List[int]:
    """Inspect a synthesized `<id>__splitk_reduce` `.bean` program to recover the exact
    left-associated reduction fold order of workspace split indices `[s_0, s_1, ..., s_{SK-1}]`."""
    prog = ast.parse_bean_source(bean_source)
    order: List[int] = []

    def _walk_sum(e: ast.Expr) -> None:
        if isinstance(e, ast.BinOp) and e.op == "+":
            _walk_sum(e.lhs)
            _walk_sum(e.rhs)
        elif isinstance(e, ast.IndexExpr):
            # Look for `SafeIdxExpr("clamp_idx", NumLit(s_idx), ...)` or `NumLit(s_idx)`
            for ix in e.indices:
                if isinstance(ix, ast.SafeIdxExpr) and isinstance(ix.expr, ast.NumLit):
                    order.append(int(ix.expr.value))
                    return
                if isinstance(ix, ast.NumLit):
                    order.append(int(ix.value))
                    return

    def _walk_stmts(stmts: Sequence[ast.Stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.ParStmt):
                _walk_stmts(st.body)
            elif isinstance(st, ast.LetStmt) and st.targets and st.targets[0].startswith("_sk_sum"):
                _walk_sum(st.rhs)

    _walk_stmts(prog.body)
    return order


def _partial_has_nonlinear_epilogue(bean_source: str) -> bool:
    """Detect whether a Split-K partial stage erroneously applies a nonlinear activation/bias."""
    prog = ast.parse_bean_source(bean_source)
    bad = [False]

    def _walk_e(e: Optional[ast.Expr]) -> None:
        if e is None:
            return
        if isinstance(e, ast.UnaryOp) and e.op in ("exp", "erf", "tanh", "sigmoid", "sqrt", "rsqrt", "log", "softplus"):
            bad[0] = True
        elif isinstance(e, ast.BinOp):
            _walk_e(e.lhs); _walk_e(e.rhs)
        elif isinstance(e, ast.MaskExpr):
            _walk_e(e.cond); _walk_e(e.true_val); _walk_e(e.false_val)
        elif isinstance(e, ast.TileFoldExpr):
            for s in e.body_stmts:
                _walk_s(s)
            _walk_e(e.result)

    def _walk_s(st: ast.Stmt) -> None:
        if isinstance(st, ast.ParStmt):
            for s in st.body: _walk_s(s)
        elif isinstance(st, ast.LetStmt):
            _walk_e(st.rhs)
        elif isinstance(st, ast.StoreStmt):
            _walk_e(st.rhs)

    for s in prog.body:
        _walk_s(s)
    return bad[0]


def verify_splitk_pair_strict(
    *,
    orig_node_id: str,
    partial_node_id: str,
    reduce_node_id: str,
    workspace_buf: str,
    split_k: int,
    k_dim_value: int,
    strategy: str,
    slices: Optional[Sequence[Tuple[int, int, int]]] = None,
    reduce_order: Optional[Sequence[int]] = None,
    partial_uses_atomic: bool = False,
    reduce_uses_atomic: bool = False,
    has_partial_to_reduce_dep: bool = True,
    epilogue_stage: str = "post_reduce",
    partial_applies_nonlinear_epilogue: bool = False,
    workspace_is_f32: bool = True,
    expanded_graph: Optional[Any] = None,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 (`Bean.Verified.MegaSound.validateSplitKPair_sound`) a deterministic
    2-stage Split-K workspace pair (`<id>__splitk_partial` -> `<id>__splitk_reduce`).

    When `expanded_graph` (from `expand_mega_split_k`) is supplied, automatically extracts
    and audits the real partial/reduce nodes, workspace buffer dtype, `tile_dep` edge,
    exact ascending reduction order, and absence of nonlinear epilogues in the partial node!"""
    if expanded_graph is not None:
        nmap = {n.node_id: n for n in expanded_graph.nodes}
        bmap = {b.name: b for b in expanded_graph.buffers}
        p_node = nmap.get(partial_node_id)
        r_node = nmap.get(reduce_node_id)
        has_partial_to_reduce_dep = (
            has_partial_to_reduce_dep
            and (p_node is not None)
            and (r_node is not None)
            and any(
                e.src_node == partial_node_id and e.dst_node == reduce_node_id and e.buffer == workspace_buf
                for e in expanded_graph.edges
            )
        )
        ws_b = bmap.get(workspace_buf)
        if ws_b is not None:
            workspace_is_f32 = (ws_b.dtype == "f32")
        if r_node is not None and r_node.bean_source and reduce_order is None:
            reduce_order = _extract_reduce_order_from_bean_source(r_node.bean_source, split_k)
        if p_node is not None and p_node.bean_source:
            partial_applies_nonlinear_epilogue = (
                partial_applies_nonlinear_epilogue or _partial_has_nonlinear_epilogue(p_node.bean_source)
            )
            partial_uses_atomic = partial_uses_atomic or ("scatter_add" in p_node.bean_source)
        if r_node is not None and r_node.bean_source:
            reduce_uses_atomic = reduce_uses_atomic or ("scatter_add" in r_node.bean_source)

    strat_map = {
        "reshaped_contract": "SplitKStrategy.reshapedContract",
        "masked_tile_fold": "SplitKStrategy.maskedTileFold",
        "tile_fold_sum": "SplitKStrategy.tileFoldSum",
    }
    if strategy not in strat_map:
        return StrictVerifyResult(ok=False, mode="splitk_pair", error=f"Unsupported strategy: {strategy!r}")

    if slices is None:
        sk_i = max(1, int(split_k))
        k_i = max(0, int(k_dim_value))
        chunk = (k_i + sk_i - 1) // sk_i
        slices = [
            (s, min(s * chunk, k_i), min((s + 1) * chunk, k_i))
            for s in range(sk_i)
        ]

    if reduce_order is None:
        reduce_order = list(range(max(0, int(split_k))))

    epi_lean = (
        "SplitKEpilogueStage.postReduce"
        if epilogue_stage in ("post_reduce", "postReduce")
        else "SplitKEpilogueStage.preReduce"
    )
    slices_lean = _lean_list([
        f"{{ splitIdx := {max(0, int(s))}, kStart := {max(0, int(lo))}, kEnd := {max(0, int(hi))} }}"
        for (s, lo, hi) in slices
    ])
    cert_lean = (
        f"{{ origNodeId := {_lean_str(orig_node_id)}, "
        f"partialNodeId := {_lean_str(partial_node_id)}, "
        f"reduceNodeId := {_lean_str(reduce_node_id)}, "
        f"workspaceBuf := {_lean_str(workspace_buf)}, "
        f"splitK := {max(0, int(split_k))}, "
        f"kDimValue := {max(0, int(k_dim_value))}, "
        f"strategy := {strat_map[strategy]}, "
        f"slices := {slices_lean}, "
        f"reduceOrder := {_lean_list([str(max(0, int(x))) for x in reduce_order])}, "
        f"partialUsesAtomic := {'true' if partial_uses_atomic else 'false'}, "
        f"reduceUsesAtomic := {'true' if reduce_uses_atomic else 'false'}, "
        f"hasPartialToReduceDep := {'true' if has_partial_to_reduce_dep else 'false'}, "
        f"epilogueStage := {epi_lean}, "
        f"partialAppliesNonlinearEpilogue := {'true' if partial_applies_nonlinear_epilogue else 'false'}, "
        f"workspaceIsF32 := {'true' if workspace_is_f32 else 'false'} }}"
    )
    thm = "BeanCert.strict_splitk_pair_correct"
    lean_src = f"""import Bean.Verified.MegaSound
open Bean.Verified.MegaSound

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certSplitK : SplitKPairCert :=
  {cert_lean}

theorem strict_splitk_valid :
    validateSplitKPair certSplitK = true := by
  decide

def strict_splitk_pair_correct :=
  validateSplitKPair_sound certSplitK strict_splitk_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="splitk_pair",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="deterministic_ascending_f32",
        hw_contract="cuda_megakernel",
        error=err,
        lean_source=lean_src,
    )


def verify_general_contract_strict(
    *,
    layout_mode: str,
    lhs_tensor: str,
    lhs_shape: Sequence[str],
    lhs_k_axis: int,
    rhs_tensor: str,
    rhs_shape: Sequence[str],
    rhs_k_axis: int,
    k_dim: str,
    lhs_emitted_k_axis: Optional[int] = None,
    rhs_emitted_k_axis: Optional[int] = None,
    lhs_k_stride_dims: Optional[Sequence[str]] = None,
    rhs_k_stride_dims: Optional[Sequence[str]] = None,
    tile_bk: int = 16,
    tile_bm: int = 16,
    tile_bn: int = 16,
    swz_mask: int = 0,
    swz_chunk_pow2: int = 0,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 a generalised NN/NT/TN/TT contraction layout (2D/3D/4D,
    arbitrary `lhs_k_axis`/`rhs_k_axis`), coalesced SMEM transpose bijection, and XOR swizzle
    preservation via `validateGeneralContractLayout_sound`, `smemTranspose_bijective`, and
    `xorSwizzle_bijective_on_pow2`."""
    lm_map = {
        "NN": "ContractLayoutMode.NN",
        "NT": "ContractLayoutMode.NT",
        "TN": "ContractLayoutMode.TN",
        "TT": "ContractLayoutMode.TT",
    }
    if layout_mode not in lm_map:
        return StrictVerifyResult(ok=False, mode="general_contract", error=f"Invalid layout_mode: {layout_mode!r}")

    l_sh = [str(s) for s in lhs_shape]
    r_sh = [str(s) for s in rhs_shape]
    l_em = int(lhs_k_axis if lhs_emitted_k_axis is None else lhs_emitted_k_axis)
    r_em = int(rhs_k_axis if rhs_emitted_k_axis is None else rhs_emitted_k_axis)
    l_st = [str(s) for s in (l_sh[lhs_k_axis + 1:] if lhs_k_stride_dims is None else lhs_k_stride_dims)]
    r_st = [str(s) for s in (r_sh[rhs_k_axis + 1:] if rhs_k_stride_dims is None else rhs_k_stride_dims)]

    spec_lean = (
        f"{{ layoutMode := {lm_map[layout_mode]}, "
        f"lhsTensor := {_lean_str(lhs_tensor)}, "
        f"lhsShape := {_lean_list([_lean_str(s) for s in l_sh])}, "
        f"lhsKAxis := {max(0, int(lhs_k_axis))}, "
        f"lhsEmittedKAxis := {max(0, l_em)}, "
        f"lhsKStrideDims := {_lean_list([_lean_str(s) for s in l_st])}, "
        f"rhsTensor := {_lean_str(rhs_tensor)}, "
        f"rhsShape := {_lean_list([_lean_str(s) for s in r_sh])}, "
        f"rhsKAxis := {max(0, int(rhs_k_axis))}, "
        f"rhsEmittedKAxis := {max(0, r_em)}, "
        f"rhsKStrideDims := {_lean_list([_lean_str(s) for s in r_st])}, "
        f"kDim := {_lean_str(k_dim)}, "
        f"tileBK := {max(0, int(tile_bk))}, tileBM := {max(0, int(tile_bm))}, tileBN := {max(0, int(tile_bn))}, "
        f"swzMask := {max(0, int(swz_mask))}, swzChunkPow2 := {max(0, int(swz_chunk_pow2))} }}"
    )
    thm = "BeanCert.strict_general_contract_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certLayout : GeneralContractLayoutSpec :=
  {spec_lean}

theorem strict_general_contract_valid :
    validateGeneralContractLayout certLayout = true := by
  decide

def strict_general_contract_correct :=
  let h := validateGeneralContractLayout_sound certLayout strict_general_contract_valid
  And.intro h (smemTranspose_bijective certLayout.tileBK certLayout.tileBN h.2.2.2.2.2.2.2.2.1 h.2.2.2.2.2.2.2.2.2.2.1)

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="general_contract",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact_layout",
        hw_contract="target_independent",
        error=err,
        lean_source=lean_src,
    )


def verify_two_phase_plan_strict(
    plan: Any,
    n_len: int,
    m_len: int,
    *,
    causal: bool = True,
    causal_offset: int = 0,
    window_size: int = 0,
    sinks: int = 0,
    has_custom_mask: bool = False,
    outer_tile: Optional[int] = None,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 (`Bean.Verified.MegaSound.validateTwoPhasePlan_sound`) a
    `TwoPhaseTilePlan` from `bean_p4_attn_opt.py` (both `kv_inner` Forward/dQ and `q_inner` dK+dV)."""
    dir_lean = "TwoPhaseDir.kvInner" if plan.direction == "kv_inner" else "TwoPhaseDir.qInner"
    out_tile = int(outer_tile) if outer_tile is not None else max(1, int(plan.outer_hi) - int(plan.outer_lo))
    params_lean = (
        f"{{ nLen := {max(0, int(n_len))}, mLen := {max(0, int(m_len))}, "
        f"outerLo := {max(0, int(plan.outer_lo))}, outerTile := {max(0, out_tile)}, "
        f"innerTile := {max(0, int(plan.inner_tile))}, dir := {dir_lean}, "
        f"causal := {'true' if causal else 'false'}, causalOffset := {_lean_int(int(causal_offset))}, "
        f"windowSize := {max(0, int(window_size))}, sinks := {max(0, int(sinks))}, "
        f"hasCustomMask := {'true' if has_custom_mask else 'false'} }}"
    )
    phases_lean = _lean_list([
        f"{{ tileLo := {max(0, int(ph.tile_lo))}, tileHi := {max(0, int(ph.tile_hi))}, "
        f"isMasked := {'true' if ph.is_masked else 'false'} }}"
        for ph in plan.phases
    ])
    thm = "BeanCert.strict_two_phase_plan_correct"
    lean_src = f"""import Bean.Verified.MegaSound
open Bean.Verified.MegaSound

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certParams : TwoPhaseAttnParams :=
  {params_lean}

def certPhases : List TwoPhaseIntervalSpec :=
  {phases_lean}

theorem strict_two_phase_valid :
    validateTwoPhasePlan certParams certPhases = true := by
  decide

def strict_two_phase_plan_correct :=
  validateTwoPhasePlan_sound certParams certPhases strict_two_phase_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="two_phase_attn",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact_partition",
        hw_contract="cuda_p4",
        error=err,
        lean_source=lean_src,
    )


def verify_pair_bias_strides_strict(
    *,
    B: int,
    H: int,
    N: int,
    M: int,
    stride_b: int,
    stride_h: int,
    stride_q: int,
    stride_k: int,
    shared_batch: bool = False,
    shared_head: bool = False,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 (`Bean.Verified.MegaSound.pairBias_stride_bounds_and_equiv`)
    tiled PairBias broadcast-stride correspondence (4D / 3D shared-head / 3D shared-batch / 2D shared-BH)."""
    spec_lean = (
        f"{{ B := {max(0, int(B))}, H := {max(0, int(H))}, N := {max(0, int(N))}, M := {max(0, int(M))}, "
        f"strideB := {max(0, int(stride_b))}, strideH := {max(0, int(stride_h))}, "
        f"strideQ := {max(0, int(stride_q))}, strideK := {max(0, int(stride_k))}, "
        f"sharedBatch := {'true' if shared_batch else 'false'}, "
        f"sharedHead := {'true' if shared_head else 'false'} }}"
    )
    thm = "BeanCert.strict_pair_bias_strides_correct"
    lean_src = f"""import Bean.Verified.MegaSound
open Bean.Verified.MegaSound

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certBias : PairBiasStrideSpec :=
  {spec_lean}

theorem strict_pair_bias_valid :
    validatePairBiasStrides certBias = true := by
  decide

def strict_pair_bias_strides_correct :=
  pairBias_stride_bounds_and_equiv certBias strict_pair_bias_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="pair_bias_strides",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact_indexing",
        hw_contract="cuda_p4",
        error=err,
        lean_source=lean_src,
    )


def verify_compact_2d_handoff_strict(
    slices: Sequence[Dict[str, Any]],
    *,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 (`Bean.Verified.MegaSound.validateCompact2DHandoff_sound`) one or
    more compact 2D SMEM handoff sub-tiles (`detect_compact_2d_smem_geometry`), proving injectivity,
    exact `pack2D`/`unpack2D` inversion, bounds safety, and pairwise SMEM non-overlap."""
    def _ser(s: Dict[str, Any]) -> str:
        return (
            f"{{ bufferName := {_lean_str(str(s['buffer_name']))}, "
            f"tileRows := {max(0, int(s['tile_rows']))}, "
            f"tileCols := {max(0, int(s['tile_cols']))}, "
            f"packedW := {max(0, int(s['packed_w_elems']))}, "
            f"rowStride := {max(0, int(s['row_stride_elems']))}, "
            f"elemBytes := {max(0, int(s['elem_bytes']))}, "
            f"sliceOffset := {max(0, int(s['slice_offset']))}, "
            f"sliceBytes := {max(0, int(s['slice_bytes']))}, "
            f"maxSmemBytes := {max(0, int(s['max_smem_bytes']))} }}"
        )

    thm = "BeanCert.strict_compact_2d_handoff_correct"
    lean_src = f"""import Bean.Verified.MegaSound
open Bean.Verified.MegaSound

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certSlices : List Compact2DHandoffSpec :=
  {_lean_list([_ser(s) for s in slices])}

theorem strict_compact_2d_valid :
    validateCompact2DHandoffGroup certSlices = true := by
  decide

def strict_compact_2d_handoff_correct (s : Compact2DHandoffSpec) (hs : s ∈ certSlices) :=
  validateCompact2DHandoff_sound s
    (List.all_eq_true.mp (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp strict_compact_2d_valid).1).2 s hs)

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="compact_2d_handoff",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact_bijection",
        hw_contract="cuda_megakernel",
        error=err,
        lean_source=lean_src,
    )


def _scan_cuda_for_fp8_audit(cuda_code: str) -> Dict[str, Any]:
    """Independently scan emitted FP8 CUDA source for PTX m16n8k32 dtype pairs, FP32 accum,
    `cvt.rn.satfinite`, portable LUT fallback, and forbidden silent scale clamping."""
    m_mma = re.search(
        r"mma\.sync\.aligned\.m16n8k32\.row\.col\.(f32|f16|bf16)\.(e4m3|e5m2)\.(e4m3|e5m2)\.(f32|f16|bf16)",
        cuda_code,
    )
    has_mma = m_mma is not None
    ptx_fmt_a = m_mma.group(2) if m_mma else None
    ptx_fmt_b = m_mma.group(3) if m_mma else None
    ptx_acc_f32 = (m_mma.group(1) == "f32" and m_mma.group(4) == "f32") if m_mma else ("float" in cuda_code)
    has_sat = bool(
        re.search(r"cvt\.rn\.satfinite\.(?:e4m3|e5m2)x2\.f32", cuda_code)
        or re.search(r"bean_fp8_encode_(?:e4m3|e5m2)_rne", cuda_code)
        or re.search(r"__fp8_encode_(?:e4m3|e5m2)", cuda_code)
        or "448.0f" in cuda_code
        or "57344.0f" in cuda_code
    )
    has_lut = bool(
        re.search(r"(?:__constant__|static\s+__device__|const\s+unsigned\s+int|__fp8_lut|e4m3_lut|e5m2_lut|decode_fp8|__bean_fp8_decode)", cuda_code, re.I)
        or "#else" in cuda_code
    )
    # Detect forbidden silent clamping of invalid scales (e.g. `fmaxf(scale, 1e-6f)`, `scale = (scale <= 0) ? 1.0f : scale`)
    has_silent_clamp = bool(re.search(
        r"(?:fmaxf\s*\(\s*scale_[ab]|scale_[ab][^;\n]*<=\s*0[^;\n]*\?\s*1\.0f|__bean_silent_clamp_scale)",
        cuda_code,
    ))
    return {
        "has_mma_m16n8k32": has_mma,
        "ptx_fmt_a": ptx_fmt_a,
        "ptx_fmt_b": ptx_fmt_b,
        "ptx_accum_f32": ptx_acc_f32,
        "has_satfinite_cvt": has_sat,
        "has_portable_lut": has_lut,
        "has_silent_clamp": has_silent_clamp,
    }


def verify_fp8_contract_strict(
    *,
    fmt_a: str,
    fmt_b: str,
    granularity: str,
    target_sm_arch: int,
    uses_native_m16n8k32: bool,
    has_portable_lut_fallback: bool = True,
    rounding: str = "rne",
    saturate: bool = True,
    accum_dtype: str = "f32",
    invalid_scale_policy: str = "reject_or_nan",
    k_block_size: int = 128,
    m_dim: int = 128,
    n_dim: int = 128,
    k_dim: int = 128,
    fp_contract: str = "low_prec_standard",
    cuda_code: Optional[str] = None,
    emitted_ptx_fmt_a: Optional[str] = None,
    emitted_ptx_fmt_b: Optional[str] = None,
    emitted_silent_clamp: Optional[bool] = None,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 (`Bean.Verified.validateTargetFP8Contract_sound`) an explicit
    FP8 numerical & ISA contract against emitted FP8 CUDA code (from `bean_fp8_tc.py`)."""
    try:
        fa_l = _fp8_fmt_to_lean(fmt_a)
        fb_l = _fp8_fmt_to_lean(fmt_b)
        gr_l = _fp8_gran_to_lean(granularity)
        rn_l = _fp8_rounding_to_lean(rounding, saturate=saturate)
        ac_l = _fp8_accum_to_lean(accum_dtype)
        sp_l = _invalid_scale_policy_to_lean(invalid_scale_policy)
        fpc_l, fpc_label = _fp_contract_to_lean(fp_contract, None)
    except Exception as exc:
        return StrictVerifyResult(ok=False, mode="fp8_contract", error=str(exc))

    if cuda_code is not None:
        sc = _scan_cuda_for_fp8_audit(cuda_code)
        eff_ptx_a = emitted_ptx_fmt_a if emitted_ptx_fmt_a is not None else sc["ptx_fmt_a"]
        eff_ptx_b = emitted_ptx_fmt_b if emitted_ptx_fmt_b is not None else sc["ptx_fmt_b"]
        eff_has_mma = sc["has_mma_m16n8k32"]
        eff_acc_f32 = sc["ptx_accum_f32"]
        eff_sat = sc["has_satfinite_cvt"]
        eff_lut = sc["has_portable_lut"]
        eff_clamp = bool(emitted_silent_clamp) if emitted_silent_clamp is not None else sc["has_silent_clamp"]
    else:
        eff_ptx_a = emitted_ptx_fmt_a if emitted_ptx_fmt_a is not None else (fmt_a if uses_native_m16n8k32 else None)
        eff_ptx_b = emitted_ptx_fmt_b if emitted_ptx_fmt_b is not None else (fmt_b if uses_native_m16n8k32 else None)
        eff_has_mma = uses_native_m16n8k32
        eff_acc_f32 = (accum_dtype == "f32")
        eff_sat = (rounding in ("rne", "rn_satfinite", "rne_satfinite") and saturate)
        eff_lut = has_portable_lut_fallback
        eff_clamp = bool(emitted_silent_clamp) if emitted_silent_clamp is not None else False

    opt_fa = _lean_opt(_fp8_fmt_to_lean(eff_ptx_a) if eff_ptx_a is not None else None)
    opt_fb = _lean_opt(_fp8_fmt_to_lean(eff_ptx_b) if eff_ptx_b is not None else None)

    contract_lean = (
        f"{{ fmtA := {fa_l}, fmtB := {fb_l}, granularity := {gr_l}, "
        f"rounding := {rn_l}, accumDType := {ac_l}, invalidScalePolicy := {sp_l}, "
        f"targetSmArch := {max(0, int(target_sm_arch))}, "
        f"usesNativeM16N8K32 := {'true' if uses_native_m16n8k32 else 'false'}, "
        f"hasPortableLutFallback := {'true' if has_portable_lut_fallback else 'false'}, "
        f"kBlockSize := {max(0, int(k_block_size))}, "
        f"kDim := {max(0, int(k_dim))}, mDim := {max(0, int(m_dim))}, nDim := {max(0, int(n_dim))}, "
        f"emittedPtxFmtA := {opt_fa}, emittedPtxFmtB := {opt_fb}, "
        f"emittedSilentClamp := {'true' if eff_clamp else 'false'}, "
        f"fpContract := {fpc_l} }}"
    )
    audit_lean = (
        f"{{ hasMmaM16N8K32Ptx := {'true' if eff_has_mma else 'false'}, "
        f"ptxFmtA := {opt_fa}, ptxFmtB := {opt_fb}, "
        f"ptxAccumIsF32 := {'true' if eff_acc_f32 else 'false'}, "
        f"hasSatfiniteCvt := {'true' if eff_sat else 'false'}, "
        f"hasPortableLutBranch := {'true' if eff_lut else 'false'}, "
        f"hasSilentScaleClamp := {'true' if eff_clamp else 'false'} }}"
    )
    thm = "BeanCert.strict_fp8_contract_correct"
    lean_src = f"""import Bean.Verified
open Bean.Verified

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certFP8 : FP8Contract :=
  {contract_lean}

def certAudit : TargetFP8Audit :=
  {audit_lean}

theorem strict_fp8_valid :
    validateTargetFP8Contract certFP8 certAudit = true := by
  decide

def strict_fp8_contract_correct :=
  validateTargetFP8Contract_sound certFP8 certAudit strict_fp8_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="fp8_contract",
        theorem_name=thm,
        axioms=axioms,
        fp_contract=fpc_label,
        hw_contract=f"sm_{target_sm_arch}",
        error=err,
        lean_source=lean_src,
    )


def verify_cute_layout_strict(
    modes: Sequence[Tuple[int, int]],
    buf_len: int,
    *,
    check_2d_injective: bool = False,
    timeout_s: int = 60,
    lean_dir: Optional[Union[str, Path]] = None,
) -> StrictVerifyResult:
    """Machine-check in Lean 4 (`Bean.Verified.CuTeLayout`) that a hierarchical multi-mode
    CuTe layout `(shape_i, stride_i)` is valid and strictly within `[0, buf_len)` (and, when
    `check_2d_injective=True` on a 2D padded layout `[(m, 1), (n, ld)]`, also injective).

    Fails closed on negative/zero extents, cosize exceeding `buf_len`, or non-injective 2D
    padded strides. Audits `#print axioms` against core Lean 4 axioms only (zero `sorry`)."""
    if buf_len < 0:
        return StrictVerifyResult(
            ok=False,
            version=STRICT_VERIFIER_VERSION,
            mode="cute_layout",
            error=f"Negative buffer length {buf_len} cannot be certified (fail-closed)",
        )
    for idx, pair in enumerate(modes):
        if len(pair) != 2 or int(pair[0]) < 0 or int(pair[1]) < 0:
            return StrictVerifyResult(
                ok=False,
                version=STRICT_VERIFIER_VERSION,
                mode="cute_layout",
                error=f"Invalid CuTe layout mode at index {idx}: {pair!r} (expected non-negative (shape, stride))",
            )
    if check_2d_injective:
        if len(modes) != 2 or int(modes[0][1]) != 1:
            return StrictVerifyResult(
                ok=False,
                version=STRICT_VERIFIER_VERSION,
                mode="cute_layout",
                error=f"check_2d_injective requires a 2D layout [(m, 1), (n, ld)], got {list(modes)!r}",
            )
        m_val, _ = int(modes[0][0]), int(modes[0][1])
        n_val, ld_val = int(modes[1][0]), int(modes[1][1])
        thm = "BeanCert.strict_cute_layout_2d_correct"
        lean_src = f"""import Bean.Verified.CuTeLayout
open Bean.Verified.CuTeLayout

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

theorem strict_cute_layout_2d_valid :
    checkLayoutSafe2DInjective {m_val} {n_val} {ld_val} {int(buf_len)} = true := by
  decide

def strict_cute_layout_2d_correct :=
  checkLayoutSafe2DInjective_sound {m_val} {n_val} {ld_val} {int(buf_len)} strict_cute_layout_2d_valid

end BeanCert

#print axioms {thm}
"""
    else:
        modes_lean = _lean_list([f"({int(s)}, {int(d)})" for s, d in modes])
        thm = "BeanCert.strict_cute_layout_correct"
        lean_src = f"""import Bean.Verified.CuTeLayout
open Bean.Verified.CuTeLayout

set_option maxHeartbeats 2000000
set_option linter.defProp false

namespace BeanCert

def certLayout : Layout :=
  ⟨{modes_lean}⟩

theorem strict_cute_layout_valid :
    checkLayoutSafe certLayout {int(buf_len)} = true := by
  decide

def strict_cute_layout_correct :=
  checkLayoutSafe_sound certLayout {int(buf_len)} strict_cute_layout_valid

end BeanCert

#print axioms {thm}
"""
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StrictVerifyResult(
        ok=ok,
        version=STRICT_VERIFIER_VERSION,
        mode="cute_layout",
        theorem_name=thm,
        axioms=axioms,
        fp_contract="exact_layout",
        hw_contract="target_independent",
        error=err,
        lean_source=lean_src,
    )
