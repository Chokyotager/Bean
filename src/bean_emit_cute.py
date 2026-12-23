"""CuTe DSL (`nvidia-cutlass-dsl`) GPU Code Generation & Strict Layout Verification Backend for Bean.

Consumes `TileProgramIR` (`classify_tile_program(tp)`) with ZERO duplicate AST
classification logic and ZERO operator-name hardcoding, lowering all 5 Bean
`TileClassKind`s plus P0/P1 descriptors into deterministic, syntactically valid
Python modules targeting `nvidia-cutlass-dsl` (`cutlass` / `cutlass.cute`):

  1. `elementwise`             -- Vectorised SIMT register-tile (`cute.make_rmem_tensor` + `cute.autovec_copy`)
  2. `row_block`               -- Warp/sub-warp reductions (`Sum`/`Prod`/`Max`/`Min`/`OnlineLSE`/`Welford`/
                                  `ArgMin`/`ArgMax`/`Entropy`/`SumVec`/`Product`) + `tile_scan` prefix scans
  3. `gemm`                    -- `NN`/`NT`/`TN`/`TT`, batched, `dual_contract_fuse`, FP16/BF16/FP8 Tensor Core
                                  (`MmaF16BF16Op`/`MmaF8Op` + `make_tiled_mma` + `make_tiled_copy_tv`), FP32 SIMT,
                                  P1-5 `GatherDescriptor` row-gather + predicated scatter-write, and P1-5
                                  `RaggedSegmentDescriptor` dynamic CTA-to-`(seg_e, local_tile_m)` resolver
  4. `streaming_contract_fold` -- FLCE & P1-7 `EpilogueQuantDescriptor` fused GEMM / shared-A dual-contract
                                  SwiGLU + online FP8 `amax` & saturating `f8e4m3`/`f8e5m2` requant + aux taps
  5. `attention`               -- FlashAttention (`OnlineSoftmax(D)`) 2D & 4D GQA + P1-6
                                  `BlockMaskScheduleDescriptor` (`none`, `causal`, `sliding_window`, `prefix_lm`,
                                  `sink_window`, `doc_id`, per-Q-block bounds, `block_mask_2d` 0/1/2 bitmap)
                                  with two-phase interior/boundary loops and all-masked `0.0` guard

Design & Compiler Invariants:
  - Pure Python stdlib core (ZERO top-level third-party imports; `cutlass`/`torch`/`numpy`
    are imported lazily ONLY inside runtime helpers with actionable `ImportError` guidance).
  - NEVER calls `exec()` on generated source strings: `load_cute_module` writes a
    content-hashed `.py` file to disk and imports it via `importlib.util.spec_from_file_location`
    (required by `@cute.jit` source inspection via `inspect.getsourcelines()`).
  - Enforces host-side 32-bit index overflow guard (`>= (1 << 31)`) and EVERY `assume`
    clause in `launch_<op>` BEFORE invoking `@cute.jit`.
  - Enforces ZERO `return` statements (`ast.Return`) anywhere inside `@cute.kernel` bodies
    (all bounds/tail/mask/ragged guards use predicated `if` blocks).
  - `verify_cute_strict` validates Python AST structure, zero mid-kernel returns, host
    guards, concrete & symbolic `cute.make_layout` positivity/cosize/injectivity, and
    optionally invokes Lean 4 `Bean.Verified.CuTeLayout.checkLayoutSafe`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    AbsentExpr,
    BeanCompileError,
    BinOp,
    BitOpExpr,
    BlockScaleExpr,
    ClampExpr,
    ContractExpr,
    ContractSp24Expr,
    Expr,
    ForStmt,
    GatherExpr,
    IfStmt,
    IndexExpr,
    LetExpr,
    LetStmt,
    MaskExpr,
    NumLit,
    OracleCallExpr,
    OuterExpr,
    Param,
    ParStmt,
    PopOpExpr,
    RandExpr,
    SafeIdxExpr,
    ScanFoldExpr,
    SliceRange,
    SortExpr,
    Stmt,
    StoreStmt,
    TileFoldExpr,
    TupleExpr,
    UnaryOp,
    VarRef,
    WhileTileStmt,
)
from bean_sched_ir import ScheduleIR
from bean_tile_ir import (
    BlockMaskScheduleDescriptor,
    ContractOperandLayout,
    EpilogueQuantDescriptor,
    GatherDescriptor,
    RaggedSegmentDescriptor,
    TileProgramIR,
    classify_tile_program,
    find_contracts_in_expr,
    find_contracts_in_stmt,
    normalize_assumption_clause,
    schedule_ir_to_tile_config,
    unwrap_perfect_pars,
)
from bean_typecheck import FLOAT_DTYPES, MonoidInfo, TypedProgram, parse_monoid_info


CUTE_INSTALL_HINT = "Install nvidia-cutlass-dsl>=4.9: pip install 'bean-lang[cute]'"
TORCH_INSTALL_HINT = "Install PyTorch: pip install 'bean-lang[torch]'"


# ============================================================================
# 1. Public Schedule, Layout & Verification Dataclasses
# ============================================================================

@dataclass(frozen=True)
class CuteSchedule:
    """Explicit tile & warp schedule for the Bean CuTe DSL backend."""

    block_m: int = 64
    block_n: int = 64
    block_k: int = 32
    block_size: int = 256
    num_warps: int = 4
    num_stages: int = 2
    swizzle_log2: int = 3
    dual_contract_fuse: int = 0
    subwarp_threads: int = 0
    mma_mode: str = "auto"  # "auto" | "tc_mma" | "simt" | "fma"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "block_m": int(self.block_m),
            "block_n": int(self.block_n),
            "block_k": int(self.block_k),
            "block_size": int(self.block_size),
            "num_warps": int(self.num_warps),
            "num_stages": int(self.num_stages),
            "swizzle_log2": int(self.swizzle_log2),
            "dual_contract_fuse": int(self.dual_contract_fuse),
            "subwarp_threads": int(self.subwarp_threads),
            "mma_mode": str(self.mma_mode),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CuteSchedule":
        def _lookup(names: Sequence[str], default: Any) -> Any:
            for nm in names:
                if nm in d:
                    return d[nm]
            for k, v in d.items():
                if "." in k:
                    suffix = k.rsplit(".", 1)[1]
                    if suffix in names:
                        return v
            return default

        dcf_raw = _lookup(("dual_contract_fuse",), 0)
        if isinstance(dcf_raw, str):
            dcf = 1 if dcf_raw.strip().lower() in ("1", "true", "on", "auto") else 0
        else:
            dcf = 1 if int(dcf_raw) != 0 else 0

        return cls(
            block_m=max(1, int(_lookup(("block_m", "tile_m", "BM", "BR"), 64))),
            block_n=max(1, int(_lookup(("block_n", "tile_n", "BN", "BC"), 64))),
            block_k=max(1, int(_lookup(("block_k", "tile_k", "BK"), 32))),
            block_size=max(1, int(_lookup(("block_size",), 256))),
            num_warps=max(1, int(_lookup(("num_warps", "warps"), 4))),
            num_stages=max(1, int(_lookup(("num_stages", "stages", "pipe_stages"), 2))),
            swizzle_log2=max(0, min(3, int(_lookup(("swizzle_log2", "smem_swizzle"), 3)))),
            dual_contract_fuse=dcf,
            subwarp_threads=max(0, int(_lookup(("subwarp_threads",), 0))),
            mma_mode=str(_lookup(("mma_mode",), "auto")),
        )

    @classmethod
    def from_schedule_ir(cls, sched_ir: ScheduleIR, tile_ir: TileProgramIR) -> "CuteSchedule":
        cfg = schedule_ir_to_tile_config(sched_ir, tile_ir)
        return cls.from_dict(cfg)


@dataclass(frozen=True)
class CuteLayoutSpec:
    """Extracted concrete CuTe layout `(shape, stride)` with declared buffer capacity."""

    name: str
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    buf_len: int


@dataclass(frozen=True)
class CuteVerificationReport:
    """Result of `verify_cute_strict` static DSL + layout + optional Lean 4 verification."""

    passed: bool
    cert_tier: str
    lean_layout_verified: bool
    layouts_checked: Tuple[CuteLayoutSpec, ...]
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]


# ============================================================================
# 2. Pure-Stdlib CuTe Layout Algebra & Lean 4 Bridge
# ============================================================================

def compute_layout_size(shape: Sequence[int]) -> int:
    """Return total logical element count `prod(shape)`."""
    acc = 1
    for s in shape:
        acc *= int(s)
    return acc


def compute_layout_cosize(shape: Sequence[int], stride: Sequence[int]) -> int:
    """Return CuTe cosize `1 + sum((s_i - 1) * d_i)` for non-negative shape/stride."""
    if not shape:
        return 0
    return 1 + sum((int(s) - 1) * int(d) for s, d in zip(shape, stride))


def check_layout_injective(shape: Sequence[int], stride: Sequence[int]) -> Tuple[bool, str]:
    """Check whether `(shape, stride)` is strictly injective (non-aliasing) on its domain."""
    if not shape or len(shape) != len(stride):
        return False, f"Invalid rank mismatch: shape={tuple(shape)}, stride={tuple(stride)}"
    for ax, (s, d) in enumerate(zip(shape, stride)):
        if s <= 0:
            return False, f"Non-positive shape dimension {s} at axis {ax}"
        if d < 0:
            return False, f"Negative stride {d} at axis {ax}"
        if s > 1 and d == 0:
            return False, f"Zero broadcast stride at non-unit axis {ax} (shape={s}) causes aliasing"

    size = compute_layout_size(shape)
    cosize = compute_layout_cosize(shape, stride)
    if cosize < size:
        return False, f"Layout aliases by pigeonhole principle: cosize={cosize} < size={size}"

    active = [(int(s), int(d)) for s, d in zip(shape, stride) if int(s) > 1]
    if len(active) <= 1:
        return True, ""

    # Reject duplicate strides among non-unit modes immediately
    seen_strides: Set[int] = set()
    for _s, d in active:
        if d in seen_strides:
            return False, f"Aliased duplicate stride {d} across multiple non-unit modes in {tuple(shape)}:{tuple(stride)}"
        seen_strides.add(d)

    # Hierarchical non-overlap sufficient condition (sorted by ascending stride)
    active_sorted = sorted(active, key=lambda pair: pair[1])
    span = 1
    hierarchical_ok = True
    for s, d in active_sorted:
        if d < span:
            hierarchical_ok = False
            break
        span = span + (s - 1) * d
    if hierarchical_ok:
        return True, ""

    # Exact enumeration fallback for bounded domains
    if size <= 65536:
        offsets: Set[int] = {0}
        for s, d in active_sorted:
            next_offsets: Set[int] = set()
            for base in offsets:
                for k in range(s):
                    val = base + k * d
                    if val in next_offsets:
                        return False, f"Aliased offset {val} in layout shape={tuple(shape)}, stride={tuple(stride)}"
                    next_offsets.add(val)
            offsets = next_offsets
        return True, ""

    return False, (
        f"Non-hierarchical layout shape={tuple(shape)}, stride={tuple(stride)} "
        f"(size={size} > 65536) failed fail-closed injectivity check"
    )


def check_layout_spec_safe(spec: CuteLayoutSpec) -> Tuple[bool, str]:
    """Validate positivity, injectivity, and `cosize <= buf_len` for a `CuteLayoutSpec`."""
    ok_inj, err_inj = check_layout_injective(spec.shape, spec.stride)
    if not ok_inj:
        return False, f"Layout '{spec.name}': {err_inj}"
    cosize = compute_layout_cosize(spec.shape, spec.stride)
    if spec.buf_len <= 0:
        return False, f"Layout '{spec.name}': non-positive buf_len={spec.buf_len}"
    if cosize > spec.buf_len:
        return False, (
            f"Layout '{spec.name}': cosize={cosize} exceeds buf_len={spec.buf_len} "
            f"(shape={spec.shape}, stride={spec.stride})"
        )
    return True, ""


def _const_int(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_int(node.operand)
        return -inner if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_int(node.operand)
    if isinstance(node, ast.BinOp):
        lv = _const_int(node.left)
        rv = _const_int(node.right)
        if lv is not None and rv is not None:
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.FloorDiv) and rv != 0:
                return lv // rv
            if isinstance(node.op, ast.LShift) and 0 <= rv <= 63:
                return lv << rv
    return None


def _extract_int_tuple(node: ast.AST) -> Tuple[Optional[Tuple[int, ...]], Tuple[ast.AST, ...]]:
    """Return `(concrete_ints_or_None, raw_element_nodes)` for a tuple/list or scalar layout arg."""
    if isinstance(node, (ast.Tuple, ast.List)):
        elts = tuple(node.elts)
    else:
        elts = (node,)
    if not elts:
        return (), ()
    vals: List[int] = []
    for el in elts:
        ci = _const_int(el)
        if ci is None:
            return None, elts
        vals.append(ci)
    return tuple(vals), elts


def _is_cute_make_layout_call(node: ast.Call) -> bool:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr == "make_layout":
        if isinstance(fn.value, ast.Name) and fn.value.id in ("cute", "cutlass_cute"):
            return True
        if isinstance(fn.value, ast.Attribute) and fn.value.attr == "cute":
            return True
    return False


_RE_BUF_LEN_COMMENT = re.compile(r"#.*\bbean_buf_len\s*=\s*(\d+)")


def _collect_buf_len_hints(cute_src: str, tree: ast.AST) -> Tuple[Dict[int, int], Dict[str, int]]:
    """Collect `# bean_buf_len=<N>` line hints and `<var>_buf_len = <N>` AST hints."""
    line_hints: Dict[int, int] = {}
    for lineno, line in enumerate(cute_src.splitlines(), start=1):
        m = _RE_BUF_LEN_COMMENT.search(line)
        if m:
            line_hints[lineno] = int(m.group(1))

    var_hints: Dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            ci = _const_int(node.value)
            if ci is not None:
                if nm.endswith("_buf_len"):
                    var_hints[nm[: -len("_buf_len")]] = ci
                elif nm.startswith("buf_len_"):
                    var_hints[nm[len("buf_len_") :]] = ci
    return line_hints, var_hints


def extract_cute_layouts(
    cute_src: str,
    tree: Optional[ast.AST] = None,
) -> Tuple[Tuple[CuteLayoutSpec, ...], Tuple[str, ...]]:
    """Extract all `cute.make_layout(...)` calls from `cute_src`, returning
    `(concrete_specs, symbolic_errors)`."""
    if tree is None:
        tree = ast.parse(cute_src)
    line_hints, var_hints = _collect_buf_len_hints(cute_src, tree)

    # Map Call node id -> assigned target variable name (if directly assigned)
    assign_names: Dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assign_names[id(node.value)] = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call):
            if isinstance(node.target, ast.Name):
                assign_names[id(node.value)] = node.target.id

    concrete_specs: List[CuteLayoutSpec] = []
    symbolic_errors: List[str] = []
    layout_idx = 0

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_cute_make_layout_call(node):
            continue
        layout_idx += 1
        lineno = getattr(node, "lineno", 0)
        lname = assign_names.get(id(node), f"layout_{layout_idx}_L{lineno}")

        if not node.args:
            symbolic_errors.append(f"Layout '{lname}' (line {lineno}): cute.make_layout missing shape argument")
            continue

        shape_arg = node.args[0]
        stride_arg: Optional[ast.AST] = None
        if len(node.args) >= 2:
            stride_arg = node.args[1]
        for kw in node.keywords:
            if kw.arg == "stride":
                stride_arg = kw.value

        shape_ints, shape_raw = _extract_int_tuple(shape_arg)
        if not shape_raw:
            symbolic_errors.append(f"Layout '{lname}' (line {lineno}): empty layout shape")
            continue

        if stride_arg is None:
            # CuTe default layout is column-major compact stride (1, s0, s0*s1, ...)
            if shape_ints is not None:
                cur = 1
                default_st: List[int] = []
                for s in shape_ints:
                    default_st.append(cur)
                    cur *= max(1, s)
                stride_ints: Optional[Tuple[int, ...]] = tuple(default_st)
                stride_raw: Tuple[ast.AST, ...] = ()
            else:
                stride_ints = None
                stride_raw = ()
        else:
            stride_ints, stride_raw = _extract_int_tuple(stride_arg)
            if len(stride_raw) != len(shape_raw):
                symbolic_errors.append(
                    f"Layout '{lname}' (line {lineno}): rank mismatch between shape ({len(shape_raw)}) "
                    f"and stride ({len(stride_raw)})"
                )
                continue

        if shape_ints is not None and stride_ints is not None:
            # Resolve explicit buf_len from line comment or `<name>_buf_len` hint;
            # default to compact logical size `prod(shape)` so unannotated cosize overflow fails closed!
            buf_len = line_hints.get(lineno)
            if buf_len is None and lineno > 1:
                buf_len = line_hints.get(lineno - 1)
            if buf_len is None:
                buf_len = var_hints.get(lname)
            if buf_len is None:
                buf_len = compute_layout_size(shape_ints) if all(s > 0 for s in shape_ints) else 0
            concrete_specs.append(
                CuteLayoutSpec(
                    name=lname,
                    shape=shape_ints,
                    stride=stride_ints,
                    buf_len=int(buf_len),
                )
            )
        else:
            # Symbolic layout structural sanity check
            for ax, s_node in enumerate(shape_raw):
                sv = _const_int(s_node)
                if sv is not None and sv <= 0:
                    symbolic_errors.append(
                        f"Symbolic layout '{lname}' (line {lineno}): non-positive constant shape {sv} at axis {ax}"
                    )
            if stride_raw:
                const_nonunit_strides: Set[int] = set()
                for ax, (s_node, d_node) in enumerate(zip(shape_raw, stride_raw)):
                    sv = _const_int(s_node)
                    dv = _const_int(d_node)
                    if dv is not None and dv < 0:
                        symbolic_errors.append(
                            f"Symbolic layout '{lname}' (line {lineno}): negative constant stride {dv} at axis {ax}"
                        )
                    if dv is not None and (sv is None or sv > 1):
                        if dv == 0:
                            symbolic_errors.append(
                                f"Symbolic layout '{lname}' (line {lineno}): zero stride on non-unit axis {ax}"
                            )
                        elif dv in const_nonunit_strides:
                            symbolic_errors.append(
                                f"Symbolic layout '{lname}' (line {lineno}): duplicate constant stride {dv} causes aliasing"
                            )
                        else:
                            const_nonunit_strides.add(dv)

    return tuple(concrete_specs), tuple(symbolic_errors)


def _build_cute_layout_lean_cert(
    layouts: Sequence[CuteLayoutSpec],
) -> str:
    """Build a Lean 4 certificate checking every `CuteLayoutSpec` via
    `Bean.Verified.CuTeLayout.checkLayoutSafe` and `checkLayoutSafe_sound`."""
    lines: List[str] = [
        "import Bean.Verified.CuTeLayout",
        "",
        "open Bean.Verified.CuTeLayout",
        "",
    ]
    for idx, spec in enumerate(layouts):
        modes_s = "[" + ", ".join(f"({int(s)}, {int(d)})" for s, d in zip(spec.shape, spec.stride)) + "]"
        bl = int(spec.buf_len)
        ldef = f"bean_cute_layout_{idx}"
        thm_b = f"bean_cute_layout_bool_{idx}"
        thm_s = f"bean_cute_layout_safe_{idx}"
        lines.extend([
            f"def {ldef} : Layout := ⟨{modes_s}⟩",
            f"theorem {thm_b} : checkLayoutSafe {ldef} {bl} = true := by decide",
            f"theorem {thm_s} : ∀ idx, idx < layoutSize {ldef} → evalLinearIdx {ldef} idx < {bl} :=",
            f"  checkLayoutSafe_sound {ldef} {bl} {thm_b}",
            f"#print axioms {thm_s}",
            "",
        ])
    return "\n".join(lines)


def _verify_layouts_with_lean(
    layouts: Sequence[CuteLayoutSpec],
    timeout_s: float = 60.0,
) -> Tuple[bool, Optional[str], Optional[str]]:
    """Run Lean 4 `Bean.Verified.CuTeLayout.checkLayoutSafe` inside a `TemporaryDirectory`.

    Returns `(lean_verified, fatal_error_or_None, warning_or_None)`:
      - If Lean binary or `Bean.Verified.CuTeLayout` is unavailable/unbuilt, returns
        `(False, None, warning_msg)` so callers degrade cleanly to `"structural_dsl_v1"`.
      - If Lean runs `checkLayoutSafe` and rejects a layout (or detects disallowed axioms),
        returns `(False, error_msg, None)` so `verify_cute_strict` fails closed!
    """
    if not layouts:
        return False, None, "No concrete cute.make_layout descriptors to verify in Lean 4"

    try:
        from bean_lean_runner import find_lean_dir, run_lean
    except Exception as exc:
        return False, None, f"Lean runner unavailable: {exc}"

    lean_dir = find_lean_dir(__file__)
    cute_lean_file = lean_dir / "Bean" / "Verified" / "CuTeLayout.lean"
    if not cute_lean_file.is_file():
        return (
            False,
            None,
            f"Lean module Bean.Verified.CuTeLayout not found at {cute_lean_file}; "
            "falling back to structural_dsl_v1",
        )

    cert_src = _build_cute_layout_lean_cert(layouts)

    try:
        with tempfile.TemporaryDirectory(prefix="bean_cute_lean_") as td:
            cert_path = Path(td) / "CuTeLayoutCert.lean"
            cert_path.write_text(cert_src, encoding="utf-8")
            proc = run_lean([str(cert_path)], lean_dir, timeout_s=timeout_s)
    except Exception as exc:
        return False, None, f"Lean 4 invocation skipped ({exc}); falling back to structural_dsl_v1"

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode == 127:
        return False, None, f"Lean 4 binary unavailable; falling back to structural_dsl_v1 ({combined[:200]})"

    if proc.returncode != 0:
        # Distinguish unbuilt `.olean` / missing module vs actual proof rejection!
        if any(
            pat in combined
            for pat in (
                "unknown module prefix",
                "file not found in the search path",
                "object file",
                "no such file or directory",
                "unknown identifier 'Bean.Verified.CuTeLayout'",
            )
        ):
            return (
                False,
                None,
                f"Bean.Verified.CuTeLayout .olean not yet built; falling back to structural_dsl_v1",
            )
        return False, f"Lean Bean.Verified.CuTeLayout.checkLayoutSafe failed:\n{combined[:1200]}", None

    allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
    for idx in range(len(layouts)):
        thm_s = f"bean_cute_layout_safe_{idx}"
        m = re.search(
            rf"'{re.escape(thm_s)}'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",
            proc.stdout,
        )
        if not m:
            return False, f"Lean audit missing `#print axioms` output for {thm_s}", None
        raw_ax = m.group(1)
        axioms = [a.strip() for a in raw_ax.split(",") if a.strip()] if raw_ax else []
        bad = [a for a in axioms if a not in allowed_axioms]
        if bad or "sorryAx" in axioms:
            return False, f"Disallowed Lean axioms in {thm_s}: {bad}", None

    return True, None, None


# ============================================================================
# 3. CuTe DSL Type Maps & AST Lowering Helpers
# ============================================================================

_BEAN_TO_CUTLASS_TY: Dict[str, str] = {
    "f32": "cutlass.Float32",
    "f16": "cutlass.Float16",
    "bf16": "cutlass.BFloat16",
    "f8e4m3": "cutlass.Float8E4M3FN",
    "f8e5m2": "cutlass.Float8E5M2",
    "i8": "cutlass.Int8",
    "u8": "cutlass.Uint8",
    "i4x2": "cutlass.Uint8",
    "f4e2m1x2": "cutlass.Uint8",
    "i32": "cutlass.Int32",
    "u32": "cutlass.Uint32",
}

_BEAN_TO_TORCH_TY: Dict[str, str] = {
    "f32": "torch.float32",
    "f16": "torch.float16",
    "bf16": "torch.bfloat16",
    "f8e4m3": "torch.float8_e4m3fn",
    "f8e5m2": "torch.float8_e5m2",
    "i8": "torch.int8",
    "u8": "torch.uint8",
    "i4x2": "torch.uint8",
    "f4e2m1x2": "torch.uint8",
    "i32": "torch.int32",
    "u32": "torch.uint32",
}

_BEAN_ELEM_BYTES: Dict[str, int] = {
    "f32": 4,
    "f16": 2,
    "bf16": 2,
    "f8e4m3": 1,
    "f8e5m2": 1,
    "i8": 1,
    "u8": 1,
    "i4x2": 1,
    "f4e2m1x2": 1,
    "i32": 4,
    "u32": 4,
}


def _sanitize_ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not clean or clean[0].isdigit():
        clean = f"k_{clean}"
    return clean


def _factor_warps_2d(num_warps: int) -> Tuple[int, int]:
    nw = max(1, int(num_warps))
    wm = 1
    d = 1
    while d * d <= nw:
        if nw % d == 0:
            wm = d
        d += 1
    return wm, nw // wm


def _collect_free_vars(e: Expr) -> Set[str]:
    out: Set[str] = set()
    if isinstance(e, VarRef):
        out.add(e.name)
    elif isinstance(e, IndexExpr):
        out.add(e.tensor)
        for ix in e.indices:
            if ix is not None:
                out.update(_collect_free_vars(ix))
    elif isinstance(e, GatherExpr):
        out.add(e.tensor)
        for ix in e.indices:
            out.update(_collect_free_vars(ix))
    elif isinstance(e, UnaryOp):
        out.update(_collect_free_vars(e.arg))
    elif isinstance(e, BitOpExpr):
        for a in e.args:
            out.update(_collect_free_vars(a))
    elif isinstance(e, BinOp):
        out.update(_collect_free_vars(e.lhs))
        out.update(_collect_free_vars(e.rhs))
    elif isinstance(e, MaskExpr):
        out.update(_collect_free_vars(e.cond))
        out.update(_collect_free_vars(e.true_val))
        out.update(_collect_free_vars(e.false_val))
    elif isinstance(e, ClampExpr):
        out.update(_collect_free_vars(e.expr))
        out.update(_collect_free_vars(e.lo))
        out.update(_collect_free_vars(e.hi))
    elif isinstance(e, SafeIdxExpr):
        out.update(_collect_free_vars(e.expr))
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.update(_collect_free_vars(el))
    elif isinstance(e, ContractExpr):
        out.update(_collect_free_vars(e.lhs))
        out.update(_collect_free_vars(e.rhs))
    elif isinstance(e, LetExpr):
        bound: Set[str] = set()
        for st in e.stmts:
            out.update(_collect_free_vars(st.rhs) - bound)
            bound.update(st.targets)
        out.update(_collect_free_vars(e.result) - bound)
    return out


def _expr_contains_absent(e: Expr, absent_lets: Dict[str, Expr]) -> bool:
    if isinstance(e, AbsentExpr):
        return True
    if isinstance(e, VarRef):
        return e.name in absent_lets
    if isinstance(e, UnaryOp):
        return _expr_contains_absent(e.arg, absent_lets)
    if isinstance(e, BinOp):
        return _expr_contains_absent(e.lhs, absent_lets) or _expr_contains_absent(e.rhs, absent_lets)
    if isinstance(e, MaskExpr):
        return (
            _expr_contains_absent(e.cond, absent_lets)
            or _expr_contains_absent(e.true_val, absent_lets)
            or _expr_contains_absent(e.false_val, absent_lets)
        )
    if isinstance(e, TupleExpr):
        return any(_expr_contains_absent(el, absent_lets) for el in e.elems)
    return False


def _unwrap_absent_in_fold(e: Expr, absent_lets: Dict[str, Expr]) -> Tuple[Optional[Expr], Expr]:
    if isinstance(e, VarRef) and e.name in absent_lets:
        return _unwrap_absent_in_fold(absent_lets[e.name], absent_lets)
    if isinstance(e, UnaryOp) and e.op == "lift_lse":
        c, inner = _unwrap_absent_in_fold(e.arg, absent_lets)
        return c, UnaryOp("lift_lse", inner)
    if isinstance(e, AbsentExpr):
        return BinOp("==", NumLit(0.0), NumLit(1.0)), NumLit(0.0)
    if isinstance(e, MaskExpr):
        if isinstance(e.false_val, AbsentExpr):
            c_in, v_in = _unwrap_absent_in_fold(e.true_val, absent_lets)
            comb = e.cond if c_in is None else BinOp("&&", e.cond, c_in)
            return comb, v_in
        if isinstance(e.true_val, AbsentExpr):
            c_in, v_in = _unwrap_absent_in_fold(e.false_val, absent_lets)
            neg = UnaryOp("!", e.cond)
            comb = neg if c_in is None else BinOp("&&", neg, c_in)
            return comb, v_in
    return None, e


def _collect_zero_init_outputs(tp: TypedProgram, tile_ir: TileProgramIR) -> Set[str]:
    out: Set[str] = set()

    def _walk(stmts: Sequence[Stmt], under_if: bool) -> None:
        for st in stmts:
            if isinstance(st, ParStmt):
                _walk(st.body, under_if)
            elif isinstance(st, WhileTileStmt):
                _walk(st.body, True)
            elif isinstance(st, IfStmt):
                _walk(st.then_body, True)
                _walk(st.else_body, True)
            elif isinstance(st, StoreStmt):
                if st.is_atomic or under_if:
                    out.add(st.target)

    _walk(tp.program.body, False)
    for g in tile_ir.gathers:
        if g.operand == "out":
            out.add(g.tensor_name)
    if tile_ir.ragged is not None:
        for p in tp.program.outputs:
            out.add(p.name)
    return out


def _emit_cute_store_cast(val_code: str, out_param: Param) -> str:
    dt = out_param.dtype
    if dt == "f8e4m3":
        return (
            f"cutlass.Float8E4M3FN("
            f"cute.where(cutlass.Float32({val_code}) < -448.0, -448.0, "
            f"cute.where(cutlass.Float32({val_code}) > 448.0, 448.0, cutlass.Float32({val_code}))))"
        )
    if dt == "f8e5m2":
        return (
            f"cutlass.Float8E5M2("
            f"cute.where(cutlass.Float32({val_code}) < -57344.0, -57344.0, "
            f"cute.where(cutlass.Float32({val_code}) > 57344.0, 57344.0, cutlass.Float32({val_code}))))"
        )
    cty = _BEAN_TO_CUTLASS_TY.get(dt, "cutlass.Float32")
    return f"{cty}({val_code})"


def _emit_flat_idx_expr(shape: Sequence[str], idx_codes: Sequence[str]) -> str:
    if len(shape) == 1:
        return f"cutlass.Int32({idx_codes[0]})"
    acc = f"cutlass.Int32({idx_codes[0]})"
    for dim_s, ic in zip(shape[1:], idx_codes[1:]):
        acc = f"(({acc}) * cutlass.Int32({dim_s}) + cutlass.Int32({ic}))"
    return acc


def _emit_nd_idx_tuple(idx_codes: Sequence[str]) -> str:
    if len(idx_codes) == 1:
        return idx_codes[0]
    return ", ".join(idx_codes)


class _CuteExprEmitter:
    """Generic Bean Expr -> CuTe DSL scalar/register expression translator."""

    def __init__(
        self,
        tp: TypedProgram,
        var_map: Dict[str, str],
        *,
        contract_map: Optional[Dict[str, str]] = None,
        vec_var_map: Optional[Dict[str, str]] = None,
        safe_div_vars: Optional[Set[str]] = None,
        extra_lines: Optional[List[str]] = None,
        indent: str = "    ",
    ) -> None:
        self.tp = tp
        self.var_map = dict(var_map)
        self.contract_map = dict(contract_map or {})
        self.vec_var_map = dict(vec_var_map or {})
        self.safe_div_vars: Set[str] = set(safe_div_vars or ())
        self.extra_lines = extra_lines if extra_lines is not None else []
        self.indent = indent
        self._tmp = 0

    def _fresh(self, pfx: str = "_t") -> str:
        self._tmp += 1
        return f"{pfx}_{self._tmp}"

    def emit(self, e: Expr) -> str:
        if isinstance(e, AbsentExpr):
            return "cutlass.Float32(0.0)"
        if isinstance(e, NumLit):
            v = float(e.value)
            if v == int(v) and abs(v) < 1e9:
                return f"{float(v)!r}"
            return repr(v)
        if isinstance(e, VarRef):
            if e.name in self.var_map:
                return self.var_map[e.name]
            return e.name
        if isinstance(e, ContractExpr):
            if e.node_id not in self.contract_map:
                raise BeanCompileError(f"CuTe emitter: unlowered contract {e.node_id}")
            return self.contract_map[e.node_id]
        if isinstance(e, IndexExpr):
            if e.tensor in self.vec_var_map:
                vbuf = self.vec_var_map[e.tensor]
                non_none = [ix for ix in e.indices if ix is not None]
                if non_none:
                    ic = self.emit(non_none[-1])
                    return f"{vbuf}[{ic}]"
                return vbuf
            param = self.tp.input_map[e.tensor]
            non_none = [ix for ix in e.indices if ix is not None]
            if len(non_none) != len(param.shape):
                raise BeanCompileError(f"CuTe emitter: unsupported slice indexing on {e.tensor!r}")
            icodes = [self.emit(ix) for ix in non_none]
            ld = f"{e.tensor}_t[{_emit_nd_idx_tuple(icodes)}]"
            if param.dtype == "u32":
                return f"cutlass.Uint32({ld})"
            if param.dtype in FLOAT_DTYPES:
                return f"cutlass.Float32({ld})"
            return f"cutlass.Int32({ld})"
        if isinstance(e, GatherExpr):
            return self.emit(IndexExpr(e.tensor, list(e.indices)))
        if isinstance(e, SafeIdxExpr):
            ec = f"cutlass.Int32({self.emit(e.expr)})"
            b = f"cutlass.Int32({e.bound_dim})"
            v = self._fresh("_sidx")
            self.extra_lines.append(f"{self.indent}{v} = {ec}")
            if e.op == "clamp_idx":
                return f"cute.where({v} < 0, 0, cute.where({v} >= ({b}), ({b}) - 1, {v}))"
            if e.op == "wrap_idx":
                return f"((({v} % ({b})) + ({b})) % ({b}))"
            raise BeanCompileError(f"CuTe emitter: unsupported SafeIdxExpr {e.op!r}")
        if isinstance(e, ClampExpr):
            xc = self.emit(e.expr)
            lc = self.emit(e.lo)
            hc = self.emit(e.hi)
            v = self._fresh("_clp")
            self.extra_lines.append(f"{self.indent}{v} = {xc}")
            return f"cute.where({v} < ({lc}), ({lc}), cute.where({v} > ({hc}), ({hc}), {v}))"
        if isinstance(e, UnaryOp):
            ac = self.emit(e.arg)
            op = e.op
            if op in ("lift_lse", "stop_grad"):
                return ac
            if op == "-":
                return f"(-({ac}))"
            if op == "!":
                return f"(not ({ac}))"
            if op == "bit_not":
                return f"(~(cutlass.Int32({ac})))"
            if op == "f32":
                return f"cutlass.Float32({ac})"
            if op == "i32":
                return f"cutlass.Int32({ac})"
            if op == "u32":
                if isinstance(e.arg, NumLit) and e.arg.value == int(e.arg.value):
                    return f"cutlass.Uint32({int(e.arg.value) & 0xFFFFFFFF})"
                return f"cutlass.Uint32({ac})"
            if op == "popc":
                v = self._fresh("_popc")
                src_u = (
                    f"cutlass.Uint32({int(e.arg.value) & 0xFFFFFFFF})"
                    if (isinstance(e.arg, NumLit) and e.arg.value == int(e.arg.value))
                    else f"cutlass.Uint32({ac})"
                )
                self.extra_lines.extend([
                    f"{self.indent}{v} = {src_u}",
                    f"{self.indent}{v} = {v} - (({v} >> cutlass.Uint32(1)) & cutlass.Uint32(0x55555555))",
                    f"{self.indent}{v} = ({v} & cutlass.Uint32(0x33333333)) + (({v} >> cutlass.Uint32(2)) & cutlass.Uint32(0x33333333))",
                    f"{self.indent}{v} = ({v} + ({v} >> cutlass.Uint32(4))) & cutlass.Uint32(0x0F0F0F0F)",
                ])
                return f"cutlass.Int32(({v} * cutlass.Uint32(0x01010101)) >> cutlass.Uint32(24))"
            if op == "f16":
                return f"cutlass.Float32(cutlass.Float16({ac}))"
            if op == "bf16":
                return f"cutlass.Float32(cutlass.BFloat16({ac}))"
            if op == "f8e4m3":
                v = self._fresh("_q43")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({ac})")
                return f"cutlass.Float32(cutlass.Float8E4M3FN(cute.where({v} < -448.0, -448.0, cute.where({v} > 448.0, 448.0, {v}))))"
            if op == "f8e5m2":
                v = self._fresh("_q52")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({ac})")
                return f"cutlass.Float32(cutlass.Float8E5M2(cute.where({v} < -57344.0, -57344.0, cute.where({v} > 57344.0, 57344.0, {v}))))"
            if op == "i8":
                return f"cutlass.Int32(cutlass.Int8({ac}))"
            if op == "u8":
                return f"cutlass.Int32(cutlass.Uint8({ac}))"
            if op == "exp":
                return f"cute.math.exp(cutlass.Float32({ac}))"
            if op == "expm1":
                return f"(cute.math.exp(cutlass.Float32({ac})) - 1.0)"
            if op == "log":
                return f"cute.math.log(cutlass.Float32({ac}))"
            if op == "log1p":
                return f"cute.math.log(1.0 + cutlass.Float32({ac}))"
            if op == "sqrt":
                return f"cute.math.sqrt(cutlass.Float32({ac}))"
            if op == "rsqrt":
                return f"cute.math.rsqrt(cutlass.Float32({ac}))"
            if op == "abs":
                return f"cute.math.abs(cutlass.Float32({ac}))"
            if op == "sigmoid":
                return f"(1.0 / (1.0 + cute.math.exp(-cutlass.Float32({ac}))))"
            if op == "softplus":
                v = self._fresh("_sp")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({ac})")
                return f"cute.where({v} >= 0.0, {v} + cute.math.log(1.0 + cute.math.exp(-{v})), cute.math.log(1.0 + cute.math.exp({v})))"
            if op == "logsigmoid":
                v = self._fresh("_ls")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({ac})")
                return f"cute.where({v} >= 0.0, -cute.math.log(1.0 + cute.math.exp(-{v})), {v} - cute.math.log(1.0 + cute.math.exp({v})))"
            if op == "tanh":
                return f"cute.math.tanh(cutlass.Float32({ac}))"
            if op == "erf":
                return f"cute.math.erf(cutlass.Float32({ac}))"
            if op == "sin":
                return f"cute.math.sin(cutlass.Float32({ac}))"
            if op == "cos":
                return f"cute.math.cos(cutlass.Float32({ac}))"
            if op == "floor":
                return f"cute.math.floor(cutlass.Float32({ac}))"
            if op == "ceil":
                return f"cute.math.ceil(cutlass.Float32({ac}))"
            if op == "round":
                return f"cute.math.rint(cutlass.Float32({ac}))"
            if op == "trunc":
                return f"cute.math.trunc(cutlass.Float32({ac}))"
            if op == "isfinite":
                v = self._fresh("_fin")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({ac})")
                return f"(({v} == {v}) and (cute.math.abs({v}) < 3.4028235e38))"
            if op == "isnan":
                v = self._fresh("_nan")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({ac})")
                return f"({v} != {v})"
            if op == "isinf":
                v = self._fresh("_inf")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({ac})")
                return f"(cute.math.abs({v}) >= 3.4028235e38)"
            raise BeanCompileError(f"CuTe emitter: unsupported unary op {op!r}")
        if isinstance(e, BitOpExpr):
            bop = e.op

            def _u32_code(arg: Expr) -> str:
                if isinstance(arg, NumLit) and arg.value == int(arg.value):
                    return f"cutlass.Uint32({int(arg.value) & 0xFFFFFFFF})"
                return f"cutlass.Uint32({self.emit(arg)})"

            def _i32_code(arg: Expr) -> str:
                if isinstance(arg, NumLit) and arg.value == int(arg.value):
                    return f"cutlass.Int32({int(arg.value)})"
                return f"cutlass.Int32({self.emit(arg)})"

            if bop == "bfe":
                xv = self._fresh("_bfe_x")
                pv = self._fresh("_bfe_p")
                wv = self._fresh("_bfe_w")
                wc = self._fresh("_bfe_wc")
                ws = self._fresh("_bfe_ws")
                wm = self._fresh("_bfe_wm")
                self.extra_lines.extend([
                    f"{self.indent}{xv} = {_u32_code(e.args[0])}",
                    f"{self.indent}{pv} = {_u32_code(e.args[1])} & cutlass.Uint32(31)",
                    f"{self.indent}{wv} = {_i32_code(e.args[2])}",
                    f"{self.indent}{wc} = cute.where({wv} < 0, cutlass.Int32(0), cute.where({wv} > 32, cutlass.Int32(32), {wv}))",
                    f"{self.indent}{ws} = cutlass.Uint32(cute.where({wc} > 31, cutlass.Int32(31), {wc}))",
                    f"{self.indent}{wm} = cute.where({wc} >= 32, cutlass.Uint32(0xFFFFFFFF), (cutlass.Uint32(1) << {ws}) - cutlass.Uint32(1))",
                ])
                return f"(({xv} >> {pv}) & {wm})"
            if bop == "bfi":
                dv = self._fresh("_bfi_d")
                sv = self._fresh("_bfi_s")
                pv = self._fresh("_bfi_p")
                wv = self._fresh("_bfi_w")
                wc = self._fresh("_bfi_wc")
                ws = self._fresh("_bfi_ws")
                wm = self._fresh("_bfi_wm")
                fm = self._fresh("_bfi_fm")
                self.extra_lines.extend([
                    f"{self.indent}{dv} = {_u32_code(e.args[0])}",
                    f"{self.indent}{sv} = {_u32_code(e.args[1])}",
                    f"{self.indent}{pv} = {_u32_code(e.args[2])} & cutlass.Uint32(31)",
                    f"{self.indent}{wv} = {_i32_code(e.args[3])}",
                    f"{self.indent}{wc} = cute.where({wv} < 0, cutlass.Int32(0), cute.where({wv} > 32, cutlass.Int32(32), {wv}))",
                    f"{self.indent}{ws} = cutlass.Uint32(cute.where({wc} > 31, cutlass.Int32(31), {wc}))",
                    f"{self.indent}{wm} = cute.where({wc} >= 32, cutlass.Uint32(0xFFFFFFFF), (cutlass.Uint32(1) << {ws}) - cutlass.Uint32(1))",
                    f"{self.indent}{fm} = {wm} << {pv}",
                ])
                return f"(({dv} & (~{fm})) | (({sv} & {wm}) << {pv}))"
            if bop == "fshl":
                hv = self._fresh("_fshl_h")
                lv = self._fresh("_fshl_l")
                sv = self._fresh("_fshl_s")
                si = self._fresh("_fshl_si")
                self.extra_lines.extend([
                    f"{self.indent}{hv} = {_u32_code(e.args[0])}",
                    f"{self.indent}{lv} = {_u32_code(e.args[1])}",
                    f"{self.indent}{sv} = {_u32_code(e.args[2])} & cutlass.Uint32(31)",
                    f"{self.indent}{si} = cute.where({sv} == cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(32) - {sv})",
                ])
                return f"cute.where({sv} == cutlass.Uint32(0), {hv}, ({hv} << {sv}) | ({lv} >> {si}))"
            if bop == "fshr":
                hv = self._fresh("_fshr_h")
                lv = self._fresh("_fshr_l")
                sv = self._fresh("_fshr_s")
                si = self._fresh("_fshr_si")
                self.extra_lines.extend([
                    f"{self.indent}{hv} = {_u32_code(e.args[0])}",
                    f"{self.indent}{lv} = {_u32_code(e.args[1])}",
                    f"{self.indent}{sv} = {_u32_code(e.args[2])} & cutlass.Uint32(31)",
                    f"{self.indent}{si} = cute.where({sv} == cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(32) - {sv})",
                ])
                return f"cute.where({sv} == cutlass.Uint32(0), {lv}, ({lv} >> {sv}) | ({hv} << {si}))"
            if bop == "warp_lut":
                vv = self._fresh("_wl_v")
                lv = self._fresh("_wl_l")
                self.extra_lines.extend([
                    f"{self.indent}{vv} = {self.emit(e.args[0])}",
                    f"{self.indent}{lv} = {_i32_code(e.args[1])} & cutlass.Int32(31)",
                ])
                return f"cute.arch.shuffle_sync({vv}, offset={lv}, mask=-1, mask_and_clamp=31)"
            raise BeanCompileError(f"CuTe emitter: unsupported BitOpExpr {bop!r}")
        if isinstance(e, BinOp):
            op = e.op
            if op == "straight_through":
                return self.emit(e.lhs)
            lc = self.emit(e.lhs)
            rc = self.emit(e.rhs)
            if op == "max":
                lv = self._fresh("_mxa")
                rv = self._fresh("_mxb")
                self.extra_lines.append(f"{self.indent}{lv} = {lc}")
                self.extra_lines.append(f"{self.indent}{rv} = {rc}")
                return f"cute.where({lv} >= {rv}, {lv}, {rv})"
            if op == "min":
                lv = self._fresh("_mna")
                rv = self._fresh("_mnb")
                self.extra_lines.append(f"{self.indent}{lv} = {lc}")
                self.extra_lines.append(f"{self.indent}{rv} = {rc}")
                return f"cute.where({lv} <= {rv}, {lv}, {rv})"
            if op == "pow":
                return f"(cutlass.Float32({lc}) ** cutlass.Float32({rc}))"
            if op == "quant_f8e4m3":
                v = self._fresh("_qf43")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({lc}) / cutlass.Float32({rc})")
                return f"cutlass.Float32(cutlass.Float8E4M3FN(cute.where({v} < -448.0, -448.0, cute.where({v} > 448.0, 448.0, {v}))))"
            if op == "quant_f8e5m2":
                v = self._fresh("_qf52")
                self.extra_lines.append(f"{self.indent}{v} = cutlass.Float32({lc}) / cutlass.Float32({rc})")
                return f"cutlass.Float32(cutlass.Float8E5M2(cute.where({v} < -57344.0, -57344.0, cute.where({v} > 57344.0, 57344.0, {v}))))"
            if op == "quant_i8":
                v = self._fresh("_qi8")
                self.extra_lines.append(f"{self.indent}{v} = cute.math.rint(cutlass.Float32({lc}) / cutlass.Float32({rc}))")
                return f"(cute.where({v} < -127.0, -127.0, cute.where({v} > 127.0, 127.0, {v})) * cutlass.Float32({rc}))"
            if op == "dequant":
                return f"(cutlass.Float32({lc}) * cutlass.Float32({rc}))"
            if op == "/" and isinstance(e.rhs, VarRef) and e.rhs.name in self.safe_div_vars:
                return f"cute.where(({rc}) > 0.0, cutlass.Float32({lc}) / cute.where(({rc}) > 0.0, cutlass.Float32({rc}), 1.0), 0.0)"
            if op == "floordiv":
                return f"(cutlass.Int32({lc}) // cutlass.Int32({rc}))"
            if op == "mod":
                return f"(cutlass.Int32({lc}) % cutlass.Int32({rc}))"
            if op == "&&":
                return f"(({lc}) and ({rc}))"
            if op == "||":
                return f"(({lc}) or ({rc}))"
            if op == "bit_and":
                return f"(cutlass.Int32({lc}) & cutlass.Int32({rc}))"
            if op == "bit_or":
                return f"(cutlass.Int32({lc}) | cutlass.Int32({rc}))"
            if op == "bit_xor":
                return f"(cutlass.Int32({lc}) ^ cutlass.Int32({rc}))"
            if op == "shl":
                return f"(cutlass.Int32({lc}) << (cutlass.Int32({rc}) & 31))"
            if op == "shr":
                return f"(cutlass.Int32({lc}) >> (cutlass.Int32({rc}) & 31))"
            if op in ("==", "!=", "<", "<=", ">", ">="):
                if isinstance(e.rhs, NumLit) and e.rhs.value == int(e.rhs.value):
                    rc = str(int(e.rhs.value))
                elif isinstance(e.lhs, NumLit) and e.lhs.value == int(e.lhs.value):
                    lc = str(int(e.lhs.value))
                return f"(({lc}) {op} ({rc}))"
            return f"(({lc}) {op} ({rc}))"
        if isinstance(e, MaskExpr):
            cc = self.emit(e.cond)
            tc = self.emit(e.true_val)
            fc = self.emit(e.false_val)
            return f"cute.where({cc}, {tc}, {fc})"
        if isinstance(e, LetExpr):
            saved = dict(self.var_map)
            for st in e.stmts:
                vc = self.emit(st.rhs)
                vn = self._fresh(f"_let_{st.targets[0]}")
                self.extra_lines.append(f"{self.indent}{vn} = {vc}")
                self.var_map[st.targets[0]] = vn
            res = self.emit(e.result)
            self.var_map = saved
            return res
        raise BeanCompileError(f"CuTe emitter: unsupported expression node {type(e).__name__}")


# ============================================================================
# 4. Shared Module Header, `@cute.jit` Entrypoint & Host `launch_<op>` Builder
# ============================================================================

def _kernel_and_jit_params(tp: TypedProgram) -> Tuple[List[str], List[str], List[str]]:
    """Return `(kernel_sig_params, jit_sig_params, pass_names)`."""
    k_sig: List[str] = []
    j_sig: List[str] = []
    pass_names: List[str] = []
    for p in tp.program.inputs:
        if p.shape:
            nm = f"{p.name}_t"
            k_sig.append(f"{nm}: cute.Tensor")
            j_sig.append(f"{nm}: cute.Tensor")
            pass_names.append(nm)
        else:
            cty = "cutlass.Uint32" if p.dtype == "u32" else ("cutlass.Int32" if p.dtype == "i32" else "cutlass.Float32")
            k_sig.append(f"{p.name}: {cty}")
            j_sig.append(f"{p.name}: {cty}")
            pass_names.append(p.name)
    for p in tp.program.outputs:
        nm = f"{p.name}_t"
        k_sig.append(f"{nm}: cute.Tensor")
        j_sig.append(f"{nm}: cute.Tensor")
        pass_names.append(nm)
    for d in tp.dims:
        k_sig.append(f"{d}: cutlass.Int32")
        j_sig.append(f"{d}: cutlass.Int32")
        pass_names.append(d)
    return k_sig, j_sig, pass_names


def _emit_module_header(title: str, prog_name: str, tile_ir: TileProgramIR) -> List[str]:
    return [
        f'"""CuTe DSL kernel generated by Bean (`{prog_name}` | Class: {title})."""',
        "",
        "import cutlass",
        "import cutlass.cute as cute",
        "",
        "",
    ]


def _emit_host_launcher(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    kname: str,
    zero_outs: Set[str],
    jit_pass_args: Sequence[str],
) -> List[str]:
    prog = tp.program
    sig_parts: List[str] = []
    in_dims: Set[str] = set()
    for p in prog.inputs:
        if p.shape:
            sig_parts.append(p.name)
            for sym in p.shape:
                if not sym.isdigit():
                    in_dims.add(sym)
        else:
            sig_parts.append(p.name)
    out_only_dims = [d for d in tp.dims if not d.isdigit() and d not in in_dims]
    kw_parts: List[str] = [f"{d}: int = 1" for d in out_only_dims]
    kw_parts.append("stream=None")
    full_sig = ", ".join(sig_parts)
    if full_sig:
        full_sig += ", *, " + ", ".join(kw_parts)
    else:
        full_sig = "*, " + ", ".join(kw_parts)

    lines: List[str] = [
        f"def launch_{kname}({full_sig}):",
        f'    """Host launcher for Bean CuTe DSL kernel `{prog.name}` (accepts torch.Tensor / DLPack / cute.Tensor)."""',
        "    try:",
        "        from cutlass.cute.runtime import from_dlpack",
        "    except ImportError as _exc:",
        f'        raise ImportError("{CUTE_INSTALL_HINT}") from _exc',
        "",
    ]

    # Bind symbolic dims from input tensors
    bound_dims: Set[str] = set(out_only_dims)
    first_tensor: Optional[str] = None
    for p in prog.inputs:
        if not p.shape:
            continue
        if first_tensor is None:
            first_tensor = p.name
        lines.append(f"    _{p.name}_shape = tuple(int(_d) for _d in {p.name}.shape)")
        for ax, sym in enumerate(p.shape):
            if not sym.isdigit() and sym not in bound_dims:
                lines.append(f"    {sym} = int(_{p.name}_shape[{ax}])")
                bound_dims.add(sym)

    # 32-bit index overflow guard BEFORE calling @cute.jit!
    numel_exprs: List[str] = ["1"]
    for p in list(prog.inputs) + list(prog.outputs):
        if p.shape:
            numel_exprs.append(" * ".join(f"int({s})" for s in p.shape))
    if tile_ir.outer_pars:
        numel_exprs.append(" * ".join(f"int({par.bound})" for par in tile_ir.outer_pars))
    lines.append(f"    _total_elems = max({', '.join(numel_exprs)})")
    lines.append("    if _total_elems >= (1 << 31):")
    lines.append(
        '        raise ValueError(f"CuTe 32-bit index overflow guard: total_elems={_total_elems} >= (1 << 31)")'
    )

    # Host-side `assume` divisibility and lower-bound checks BEFORE calling @cute.jit!
    valid_assume_vars = bound_dims | {p.name for p in prog.inputs if not p.shape}
    for clause in tile_ir.assumptions:
        parsed = normalize_assumption_clause(clause)
        if parsed is None:
            continue
        a_dim, a_kind, a_const = parsed
        if a_dim not in valid_assume_vars:
            continue
        if a_kind == "divisible":
            lines.append(f"    if ({a_dim} % {a_const}) != 0:")
            lines.append(
                f'        raise ValueError(f"Bean assume violated: expected {a_dim} % {a_const} == 0, got {a_dim}={{{a_dim}}}")'
            )
        elif a_kind == "ge":
            lines.append(f"    if {a_dim} < {a_const}:")
            lines.append(
                f'        raise ValueError(f"Bean assume violated: expected {a_dim} >= {a_const}, got {a_dim}={{{a_dim}}}")'
            )

    # Allocate output tensors (lazy torch import)
    lines.extend([
        "    try:",
        "        import torch",
        "    except ImportError as _exc:",
        f'        raise ImportError("{TORCH_INSTALL_HINT}") from _exc',
    ])
    if first_tensor is not None:
        lines.append(
            f"    _dev = {first_tensor}.device if hasattr({first_tensor}, 'device') else torch.device('cuda')"
        )
    else:
        lines.append("    _dev = torch.device('cuda')")

    for p in prog.outputs:
        shape_s = "(" + ", ".join(s for s in p.shape) + ("," if len(p.shape) == 1 else "") + ")"
        dt_s = _BEAN_TO_TORCH_TY[p.dtype]
        if p.name in zero_outs:
            if p.dtype in ("f8e4m3", "f8e5m2"):
                lines.append(
                    f"    {p.name} = torch.zeros({shape_s}, dtype=torch.uint8, device=_dev).view({dt_s})"
                )
            else:
                lines.append(f"    {p.name} = torch.zeros({shape_s}, dtype={dt_s}, device=_dev)")
        else:
            lines.append(f"    {p.name} = torch.empty({shape_s}, dtype={dt_s}, device=_dev)")

    # Wrap inputs/outputs via DLPack (accepting already-wrapped cute.Tensor too!)
    for p in prog.inputs:
        if p.shape:
            lines.append(
                f"    _{p.name}_src = {p.name}.contiguous() if hasattr({p.name}, 'contiguous') else {p.name}"
            )
            lines.append(
                f"    {p.name}_t = from_dlpack(_{p.name}_src) if hasattr(_{p.name}_src, '__dlpack__') else _{p.name}_src"
            )
    for p in prog.outputs:
        lines.append(
            f"    {p.name}_t = from_dlpack({p.name}) if hasattr({p.name}, '__dlpack__') else {p.name}"
        )

    call_args: List[str] = []
    for p in prog.inputs:
        if p.shape:
            call_args.append(f"{p.name}_t")
        else:
            call_args.append(f"int({p.name})" if p.dtype in ("i32", "u32") else f"float({p.name})")
    for p in prog.outputs:
        call_args.append(f"{p.name}_t")
    for d in tp.dims:
        call_args.append(f"int({d})")
    lines.append(f"    _{kname}_cute_jit({', '.join(call_args)}, stream=stream)")

    outs = [p.name for p in prog.outputs]
    if len(outs) == 1:
        lines.append(f"    return {outs[0]}")
    else:
        lines.append(f"    return ({', '.join(outs)})")
    lines.append("")
    return lines


# ============================================================================
# 5. ScanFoldExpr (`tile_scan`) Lowering Helper
# ============================================================================

def _emit_cute_scan_fold(
    tp: TypedProgram,
    st: LetStmt,
    scan: ScanFoldExpr,
    outer_var_map: Dict[str, str],
    lines: List[str],
    indent: str,
    block_size: int,
) -> Dict[str, str]:
    """Emit a bounded associative prefix scan (`tile_scan`) into RMEM tile buffers."""
    minfo = tp.monoids.get(scan.node_id) or parse_monoid_info(scan.monoid)
    sid = scan.node_id
    bs = max(1, int(block_size))
    lines.append(f"{indent}# tile_scan {scan.node_id}: monoid={scan.monoid}, inclusive={scan.inclusive}, reverse={scan.reverse}")
    lines.append(f"{indent}_{sid}_layout = cute.make_layout(({bs},), stride=(1,))  # bean_buf_len={bs}")

    vec_map: Dict[str, str] = {}
    acc_vars: List[str] = []
    for idx_t, tgt in enumerate(st.targets):
        rbuf = f"_{sid}_out_{tgt}"
        lines.append(f"{indent}{rbuf} = cute.make_rmem_tensor(_{sid}_layout, cutlass.Float32)")
        lines.append(f"{indent}{rbuf}.fill(0.0)")
        vec_map[tgt] = rbuf
        acc_vars.append(f"_{sid}_acc_{idx_t}")

    # Initialize running scan carry state per monoid component
    pos = 0
    for comp in minfo.components:
        if comp == "Sum":
            lines.append(f"{indent}{acc_vars[pos]} = cutlass.Float32(0.0)")
            pos += 1
        elif comp == "Prod":
            lines.append(f"{indent}{acc_vars[pos]} = cutlass.Float32(1.0)")
            pos += 1
        elif comp == "Max":
            lines.append(f"{indent}{acc_vars[pos]} = cutlass.Float32(-3.4028235e38)")
            pos += 1
        elif comp == "Min":
            lines.append(f"{indent}{acc_vars[pos]} = cutlass.Float32(3.4028235e38)")
            pos += 1
        elif comp in ("LinearRecurrence", "GRNDecay"):
            lines.append(f"{indent}{acc_vars[pos]} = cutlass.Float32(1.0)")
            lines.append(f"{indent}{acc_vars[pos + 1]} = cutlass.Float32(0.0)")
            pos += 2
        else:
            lines.append(f"{indent}{acc_vars[pos]} = cutlass.Float32(0.0)")
            pos += 1

    if scan.reverse:
        lines.append(f"{indent}for _{sid}_step in range(0, {scan.bound}):")
        lines.append(f"{indent}    _{sid}_idx = ({scan.bound}) - 1 - _{sid}_step")
    else:
        lines.append(f"{indent}for _{sid}_idx in range(0, {scan.bound}):")

    s_ind = indent + "    "
    s_var_map = dict(outer_var_map)
    s_var_map[scan.var] = f"_{sid}_idx"
    s_em = _CuteExprEmitter(tp, s_var_map, extra_lines=lines, indent=s_ind)

    if scan.reset_cond is not None:
        rc = s_em.emit(scan.reset_cond)
        lines.append(f"{s_ind}_{sid}_rst = ({rc})")
        pos = 0
        for comp in minfo.components:
            if comp == "Sum":
                lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_rst, cutlass.Float32(0.0), {acc_vars[pos]})")
                pos += 1
            elif comp == "Prod":
                lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_rst, cutlass.Float32(1.0), {acc_vars[pos]})")
                pos += 1
            elif comp == "Max":
                lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_rst, cutlass.Float32(-3.4028235e38), {acc_vars[pos]})")
                pos += 1
            elif comp == "Min":
                lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_rst, cutlass.Float32(3.4028235e38), {acc_vars[pos]})")
                pos += 1
            elif comp in ("LinearRecurrence", "GRNDecay"):
                lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_rst, cutlass.Float32(1.0), {acc_vars[pos]})")
                lines.append(f"{s_ind}{acc_vars[pos + 1]} = cute.where(_{sid}_rst, cutlass.Float32(0.0), {acc_vars[pos + 1]})")
                pos += 2
            else:
                lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_rst, cutlass.Float32(0.0), {acc_vars[pos]})")
                pos += 1

    for bst in scan.body_stmts:
        if isinstance(bst, LetStmt):
            vc = s_em.emit(bst.rhs)
            vn = f"_{sid}_l_{bst.targets[0]}"
            lines.append(f"{s_ind}{vn} = {vc}")
            s_em.var_map[bst.targets[0]] = vn

    comp_inputs = [scan.result] if minfo.input_arity == 1 else list(scan.result.elems)  # type: ignore[attr-defined]
    if not scan.inclusive:
        for idx_t, tgt in enumerate(st.targets):
            lines.append(f"{s_ind}if _{sid}_idx < {bs}:")
            lines.append(f"{s_ind}    {vec_map[tgt]}[_{sid}_idx] = {acc_vars[idx_t]}")

    pos = 0
    in_pos = 0
    for comp in minfo.components:
        if comp == "Sum":
            vc = s_em.emit(comp_inputs[in_pos])
            lines.append(f"{s_ind}{acc_vars[pos]} = {acc_vars[pos]} + cutlass.Float32({vc})")
            pos += 1
            in_pos += 1
        elif comp == "Prod":
            vc = s_em.emit(comp_inputs[in_pos])
            lines.append(f"{s_ind}{acc_vars[pos]} = {acc_vars[pos]} * cutlass.Float32({vc})")
            pos += 1
            in_pos += 1
        elif comp == "Max":
            vc = s_em.emit(comp_inputs[in_pos])
            lines.append(f"{s_ind}_{sid}_v = cutlass.Float32({vc})")
            lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_v >= {acc_vars[pos]}, _{sid}_v, {acc_vars[pos]})")
            pos += 1
            in_pos += 1
        elif comp == "Min":
            vc = s_em.emit(comp_inputs[in_pos])
            lines.append(f"{s_ind}_{sid}_v = cutlass.Float32({vc})")
            lines.append(f"{s_ind}{acc_vars[pos]} = cute.where(_{sid}_v <= {acc_vars[pos]}, _{sid}_v, {acc_vars[pos]})")
            pos += 1
            in_pos += 1
        elif comp == "LinearRecurrence":
            ac = s_em.emit(comp_inputs[in_pos])
            bc = s_em.emit(comp_inputs[in_pos + 1])
            lines.append(f"{s_ind}_{sid}_ra = cutlass.Float32({ac})")
            lines.append(f"{s_ind}_{sid}_rb = cutlass.Float32({bc})")
            lines.append(f"{s_ind}{acc_vars[pos]} = _{sid}_ra * {acc_vars[pos]}")
            lines.append(f"{s_ind}{acc_vars[pos + 1]} = _{sid}_ra * {acc_vars[pos + 1]} + _{sid}_rb")
            pos += 2
            in_pos += 2
        elif comp == "GRNDecay":
            gc = s_em.emit(comp_inputs[in_pos])
            xc = s_em.emit(comp_inputs[in_pos + 1])
            lines.append(f"{s_ind}_{sid}_rg = cutlass.Float32({gc})")
            lines.append(f"{s_ind}_{sid}_rx = cutlass.Float32({xc})")
            lines.append(f"{s_ind}{acc_vars[pos]} = _{sid}_rg * {acc_vars[pos]}")
            lines.append(f"{s_ind}{acc_vars[pos + 1]} = _{sid}_rg * {acc_vars[pos + 1]} + (1.0 - _{sid}_rg) * _{sid}_rx")
            pos += 2
            in_pos += 2
        else:
            vc = s_em.emit(comp_inputs[in_pos])
            lines.append(f"{s_ind}{acc_vars[pos]} = {acc_vars[pos]} + cutlass.Float32({vc})")
            pos += 1
            in_pos += 1

    if scan.inclusive:
        for idx_t, tgt in enumerate(st.targets):
            lines.append(f"{s_ind}if _{sid}_idx < {bs}:")
            lines.append(f"{s_ind}    {vec_map[tgt]}[_{sid}_idx] = {acc_vars[idx_t]}")

    return vec_map


# ============================================================================
# 6. Class 1: Elementwise & Fused Optimiser Emitter (SIMT Register Tile)
# ============================================================================

def _emit_cute_elementwise(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    kname: str,
    sched: CuteSchedule,
) -> str:
    zero_outs = _collect_zero_init_outputs(tp, tile_ir)
    k_sig, j_sig, pass_names = _kernel_and_jit_params(tp)
    pars = tile_ir.outer_pars
    threads = max(32, min(1024, int(sched.num_warps) * 32))
    vec_w = max(1, min(8, max(1, int(sched.block_size) // threads)))
    tile_elems = threads * vec_w

    lines = _emit_module_header("Elementwise SIMT Register-Tile", tp.program.name, tile_ir)
    lines.extend([
        "@cute.kernel",
        f"def _{kname}_cute_kernel({', '.join(k_sig)}):",
        "    tidx, _, _ = cute.arch.thread_idx()",
        "    bidx, _, _ = cute.arch.block_idx()",
        f"    _rmem_layout = cute.make_layout(({vec_w},), stride=(1,))  # bean_buf_len={vec_w}",
        f"    _cta_tile_layout = cute.make_layout(({threads}, {vec_w}), stride=({vec_w}, 1))  # bean_buf_len={tile_elems}",
        "    _r_tmp = cute.make_rmem_tensor(_rmem_layout, cutlass.Float32)",
        "    _r_out = cute.make_rmem_tensor(_rmem_layout, cutlass.Float32)",
        f"    _total = {' * '.join(f'cutlass.Int32({p.bound})' for p in pars)}",
        f"    _cta_base = bidx * {tile_elems} + tidx * {vec_w}",
        f"    for _v in range(0, {vec_w}):",
        "        _flat = _cta_base + _v",
        "        if _flat < _total:",
        "            _rem = _flat",
    ])

    var_map: Dict[str, str] = {}
    for idx_i in range(len(pars) - 1, -1, -1):
        p = pars[idx_i]
        if idx_i == 0:
            lines.append(f"            {p.var} = cutlass.Int32(_rem)")
        else:
            lines.append(f"            {p.var} = cutlass.Int32(_rem % cutlass.Int32({p.bound}))")
            lines.append(f"            _rem = _rem // cutlass.Int32({p.bound})")
        var_map[p.var] = p.var

    vec_var_map: Dict[str, str] = {}
    em = _CuteExprEmitter(tp, var_map, vec_var_map=vec_var_map, extra_lines=lines, indent="            ")
    wt_ctr = [0]

    def _emit_ew_stmts(stmts: Sequence[Stmt], cur_ind: str) -> None:
        prev_ind = em.indent
        em.indent = cur_ind
        try:
            for st in stmts:
                if isinstance(st, LetStmt):
                    if isinstance(st.rhs, ScanFoldExpr):
                        vmap = _emit_cute_scan_fold(tp, st, st.rhs, em.var_map, lines, cur_ind, sched.block_size)
                        em.vec_var_map.update(vmap)
                    else:
                        vc = em.emit(st.rhs)
                        lines.append(f"{cur_ind}{st.targets[0]} = {vc}")
                        em.var_map[st.targets[0]] = st.targets[0]
                elif isinstance(st, IfStmt):
                    cc = em.emit(st.cond)
                    lines.append(f"{cur_ind}if {cc}:")
                    saved = dict(em.var_map)
                    _emit_ew_stmts(st.then_body, cur_ind + "    ")
                    em.var_map = saved
                    if st.else_body:
                        lines.append(f"{cur_ind}else:")
                        saved2 = dict(em.var_map)
                        _emit_ew_stmts(st.else_body, cur_ind + "    ")
                        em.var_map = saved2
                    em.indent = cur_ind
                elif isinstance(st, WhileTileStmt):
                    wt_ctr[0] += 1
                    wid = wt_ctr[0]
                    wt_iter_var = getattr(st, "iter_var", None)
                    wt_carry_inits = list(getattr(st, "carry_inits", ()) or ())
                    wt_carry_updates = list(getattr(st, "carry_updates", ()) or ())
                    carry_vars: List[Tuple[str, str]] = []
                    for cname, cinit in wt_carry_inits:
                        ic = em.emit(cinit)
                        cv = f"_wt_c_{wid}_{cname}"
                        lines.append(f"{cur_ind}{cv} = {ic}")
                        em.var_map[cname] = cv
                        carry_vars.append((cname, cv))
                    act_v = f"_wt_act_{wid}"
                    loop_v = f"_wt_i_{wid}"
                    lines.append(f"{cur_ind}{act_v} = True")
                    lines.append(f"{cur_ind}for {loop_v} in range(0, {int(st.max_iters)}):")
                    bind = cur_ind + "    "
                    body_ind = bind + "    "
                    saved = dict(em.var_map)
                    if wt_iter_var:
                        em.var_map[wt_iter_var] = f"cutlass.Int32({loop_v})"
                    lines.append(f"{bind}if {act_v}:")
                    em.indent = body_ind
                    cc = em.emit(st.cond)
                    lines.append(f"{body_ind}{act_v} = {act_v} and bool({cc})")
                    lines.append(f"{bind}if {act_v}:")
                    if not st.body and not wt_carry_updates:
                        lines.append(f"{body_ind}pass")
                    _emit_ew_stmts(st.body, body_ind)
                    em.indent = body_ind
                    upd_map = dict(wt_carry_updates)
                    nxt_vars: List[Tuple[str, str]] = []
                    for cname, cv in carry_vars:
                        if cname in upd_map:
                            uc = em.emit(upd_map[cname])
                            nv = f"_wt_nxt_{wid}_{cname}"
                            lines.append(f"{body_ind}{nv} = {uc}")
                            nxt_vars.append((cv, nv))
                    for cv, nv in nxt_vars:
                        lines.append(f"{body_ind}{cv} = {nv}")
                    em.var_map = saved
                    em.indent = cur_ind
                elif isinstance(st, StoreStmt):
                    out_p = tp.output_map[st.target]
                    icodes = [em.emit(ix) for ix in st.indices]
                    vc = em.emit(st.rhs)
                    if out_p.dtype in ("u32", "i32"):
                        sv = _emit_cute_store_cast(vc, out_p)
                    else:
                        lines.append(f"{cur_ind}_r_tmp[_v] = cutlass.Float32({vc})")
                        lines.append(f"{cur_ind}cute.autovec_copy(_r_tmp, _r_out)")
                        sv = _emit_cute_store_cast("_r_out[_v]", out_p)
                    if st.is_atomic:
                        flat_off = _emit_flat_idx_expr(out_p.shape, icodes)
                        lines.append(f"{cur_ind}cute.arch.atomic_add({st.target}_t, {flat_off}, {sv})")
                    else:
                        lines.append(f"{cur_ind}{st.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv}")
                else:
                    raise BeanCompileError(f"CuTe elementwise emitter unsupported stmt {type(st).__name__}")
        finally:
            em.indent = prev_ind

    _emit_ew_stmts(tile_ir.body_stmts, "            ")

    lines.extend([
        "",
        "",
        "@cute.jit",
        f"def _{kname}_cute_jit({', '.join(j_sig)}, stream=None):",
        f"    _total = {' * '.join(p.bound for p in pars)}",
        "    if _total > 0:",
        f"        _grid_x = (_total + {tile_elems} - 1) // {tile_elems}",
        f"        _{kname}_cute_kernel({', '.join(pass_names)}).launch(",
        "            grid=(_grid_x, 1, 1),",
        f"            block=({threads}, 1, 1),",
        "            stream=stream,",
        "        )",
        "",
        "",
    ])
    lines.extend(_emit_host_launcher(tp, tile_ir, kname, zero_outs, pass_names))
    return "\n".join(lines)


# ============================================================================
# 7. Class 2: Row-Block Reductions, Normalisations & `tile_scan` Emitter
# ============================================================================

def _emit_cute_row_block(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    kname: str,
    sched: CuteSchedule,
) -> str:
    zero_outs = _collect_zero_init_outputs(tp, tile_ir)
    k_sig, j_sig, pass_names = _kernel_and_jit_params(tp)
    pars = tile_ir.outer_pars
    num_warps = max(1, int(sched.num_warps))
    threads = num_warps * 32
    subwarp = int(sched.subwarp_threads)
    use_subwarp = subwarp in (2, 4, 8, 16, 32)
    rows_per_cta = (threads // subwarp) if use_subwarp else 1
    lanes_per_row = subwarp if use_subwarp else threads

    lines = _emit_module_header("Row-Block Reduction / Normalisation / Scan", tp.program.name, tile_ir)
    lines.extend([
        "@cute.kernel",
        f"def _{kname}_cute_kernel({', '.join(k_sig)}):",
        "    tidx, _, _ = cute.arch.thread_idx()",
        "    bidx, _, _ = cute.arch.block_idx()",
        "    smem = cutlass.utils.SmemAllocator()",
        f"    _warp_red_layout = cute.make_layout(({num_warps},), stride=(1,))  # bean_buf_len={num_warps}",
        f"    _row_rmem_layout = cute.make_layout(({lanes_per_row},), stride=(1,))  # bean_buf_len={lanes_per_row}",
        "    _s_red0 = smem.allocate_tensor(cutlass.Float32, _warp_red_layout, byte_alignment=16)",
        "    _s_red1 = smem.allocate_tensor(cutlass.Float32, _warp_red_layout, byte_alignment=16)",
        "    _s_red2 = smem.allocate_tensor(cutlass.Float32, _warp_red_layout, byte_alignment=16)",
        "    _s_red_idx = smem.allocate_tensor(cutlass.Int32, _warp_red_layout, byte_alignment=16)",
        "    _r_scratch = cute.make_rmem_tensor(_row_rmem_layout, cutlass.Float32)",
        f"    _total_rows = {' * '.join(f'cutlass.Int32({p.bound})' for p in pars)}",
    ])

    if use_subwarp:
        lines.extend([
            f"    _sub_id = tidx // {subwarp}",
            f"    _lane_in_row = tidx % {subwarp}",
            f"    _row_idx = bidx * {rows_per_cta} + _sub_id",
            f"    _row_stride = {subwarp}",
        ])
    else:
        lines.extend([
            "    _lane_in_row = tidx",
            "    _warp_id = tidx >> 5",
            "    _lane_id = tidx & 31",
            "    _row_idx = bidx",
            f"    _row_stride = {threads}",
        ])

    # Strictly predicated `if` guard (ZERO mid-kernel return!)
    lines.append("    if _row_idx < _total_rows:")
    lines.append("        _rem = _row_idx")
    outer_var_map: Dict[str, str] = {}
    for idx_i in range(len(pars) - 1, -1, -1):
        p = pars[idx_i]
        if idx_i == 0:
            lines.append(f"        {p.var} = cutlass.Int32(_rem)")
        else:
            lines.append(f"        {p.var} = cutlass.Int32(_rem % cutlass.Int32({p.bound}))")
            lines.append(f"        _rem = _rem // cutlass.Int32({p.bound})")
        outer_var_map[p.var] = p.var

    vec_var_map: Dict[str, str] = {}

    def _emit_warp_and_cta_reduce_sum(var_nm: str, ind: str) -> None:
        max_off = (subwarp // 2) if use_subwarp else 16
        off = max_off
        while off >= 1:
            lines.append(f"{ind}{var_nm} = {var_nm} + cute.arch.shuffle_sync_bfly({var_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            off //= 2
        if not use_subwarp and num_warps > 1:
            lines.append(f"{ind}if _lane_id == 0:")
            lines.append(f"{ind}    _s_red0[_warp_id] = {var_nm}")
            lines.append(f"{ind}cute.arch.sync_threads()")
            lines.append(f"{ind}_w_acc = cutlass.Float32(0.0)")
            lines.append(f"{ind}for _wi in range(0, {num_warps}):")
            lines.append(f"{ind}    _w_acc = _w_acc + _s_red0[_wi]")
            lines.append(f"{ind}{var_nm} = _w_acc")
            lines.append(f"{ind}cute.arch.sync_threads()")

    def _emit_warp_and_cta_reduce_prod(var_nm: str, ind: str) -> None:
        max_off = (subwarp // 2) if use_subwarp else 16
        off = max_off
        while off >= 1:
            lines.append(f"{ind}{var_nm} = {var_nm} * cute.arch.shuffle_sync_bfly({var_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            off //= 2
        if not use_subwarp and num_warps > 1:
            lines.append(f"{ind}if _lane_id == 0:")
            lines.append(f"{ind}    _s_red0[_warp_id] = {var_nm}")
            lines.append(f"{ind}cute.arch.sync_threads()")
            lines.append(f"{ind}_w_acc = cutlass.Float32(1.0)")
            lines.append(f"{ind}for _wi in range(0, {num_warps}):")
            lines.append(f"{ind}    _w_acc = _w_acc * _s_red0[_wi]")
            lines.append(f"{ind}{var_nm} = _w_acc")
            lines.append(f"{ind}cute.arch.sync_threads()")

    def _emit_warp_and_cta_reduce_minmax(var_nm: str, is_max: bool, ind: str) -> None:
        cmp_op = ">=" if is_max else "<="
        max_off = (subwarp // 2) if use_subwarp else 16
        off = max_off
        while off >= 1:
            lines.append(f"{ind}_o_{off} = cute.arch.shuffle_sync_bfly({var_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}{var_nm} = cute.where(_o_{off} {cmp_op} {var_nm}, _o_{off}, {var_nm})")
            off //= 2
        if not use_subwarp and num_warps > 1:
            lines.append(f"{ind}if _lane_id == 0:")
            lines.append(f"{ind}    _s_red0[_warp_id] = {var_nm}")
            lines.append(f"{ind}cute.arch.sync_threads()")
            lines.append(f"{ind}_w_acc = _s_red0[0]")
            lines.append(f"{ind}for _wi in range(1, {num_warps}):")
            lines.append(f"{ind}    _wv = _s_red0[_wi]")
            lines.append(f"{ind}    _w_acc = cute.where(_wv {cmp_op} _w_acc, _wv, _w_acc)")
            lines.append(f"{ind}{var_nm} = _w_acc")
            lines.append(f"{ind}cute.arch.sync_threads()")

    def _emit_warp_and_cta_reduce_lse(m_nm: str, l_nm: str, ind: str) -> None:
        max_off = (subwarp // 2) if use_subwarp else 16
        off = max_off
        while off >= 1:
            lines.append(f"{ind}_om = cute.arch.shuffle_sync_bfly({m_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_ol = cute.arch.shuffle_sync_bfly({l_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_nm = cute.where(_om >= {m_nm}, _om, {m_nm})")
            lines.append(f"{ind}_sm = cute.where(_nm <= -3.4e38, cutlass.Float32(0.0), _nm)")
            lines.append(f"{ind}_a1 = cute.where({m_nm} <= -3.4e38, cutlass.Float32(0.0), cute.math.exp({m_nm} - _sm))")
            lines.append(f"{ind}_a2 = cute.where(_om <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_om - _sm))")
            lines.append(f"{ind}{l_nm} = {l_nm} * _a1 + _ol * _a2")
            lines.append(f"{ind}{m_nm} = _nm")
            off //= 2
        if not use_subwarp and num_warps > 1:
            lines.append(f"{ind}if _lane_id == 0:")
            lines.append(f"{ind}    _s_red0[_warp_id] = {m_nm}")
            lines.append(f"{ind}    _s_red1[_warp_id] = {l_nm}")
            lines.append(f"{ind}cute.arch.sync_threads()")
            lines.append(f"{ind}_wm = _s_red0[0]")
            lines.append(f"{ind}_wl = _s_red1[0]")
            lines.append(f"{ind}for _wi in range(1, {num_warps}):")
            lines.append(f"{ind}    _om = _s_red0[_wi]")
            lines.append(f"{ind}    _ol = _s_red1[_wi]")
            lines.append(f"{ind}    _nm = cute.where(_om >= _wm, _om, _wm)")
            lines.append(f"{ind}    _sm = cute.where(_nm <= -3.4e38, cutlass.Float32(0.0), _nm)")
            lines.append(f"{ind}    _a1 = cute.where(_wm <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_wm - _sm))")
            lines.append(f"{ind}    _a2 = cute.where(_om <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_om - _sm))")
            lines.append(f"{ind}    _wl = _wl * _a1 + _ol * _a2")
            lines.append(f"{ind}    _wm = _nm")
            lines.append(f"{ind}{m_nm} = _wm")
            lines.append(f"{ind}{l_nm} = _wl")
            lines.append(f"{ind}cute.arch.sync_threads()")

    def _emit_warp_and_cta_reduce_welford(c_nm: str, m_nm: str, q_nm: str, ind: str) -> None:
        max_off = (subwarp // 2) if use_subwarp else 16
        off = max_off
        while off >= 1:
            lines.append(f"{ind}_oc = cute.arch.shuffle_sync_bfly({c_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_om = cute.arch.shuffle_sync_bfly({m_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_oq = cute.arch.shuffle_sync_bfly({q_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_nc = {c_nm} + _oc")
            lines.append(f"{ind}_dd = _om - {m_nm}")
            lines.append(f"{ind}_inv = cute.where(_nc > 0.0, 1.0 / cute.where(_nc > 0.0, _nc, 1.0), 0.0)")
            lines.append(f"{ind}{m_nm} = cute.where(_oc > 0.0, {m_nm} + _dd * _oc * _inv, {m_nm})")
            lines.append(f"{ind}{q_nm} = cute.where(_oc > 0.0, {q_nm} + _oq + _dd * _dd * {c_nm} * _oc * _inv, {q_nm})")
            lines.append(f"{ind}{c_nm} = _nc")
            off //= 2
        if not use_subwarp and num_warps > 1:
            lines.append(f"{ind}if _lane_id == 0:")
            lines.append(f"{ind}    _s_red0[_warp_id] = {c_nm}")
            lines.append(f"{ind}    _s_red1[_warp_id] = {m_nm}")
            lines.append(f"{ind}    _s_red2[_warp_id] = {q_nm}")
            lines.append(f"{ind}cute.arch.sync_threads()")
            lines.append(f"{ind}_wc = _s_red0[0]")
            lines.append(f"{ind}_wm = _s_red1[0]")
            lines.append(f"{ind}_wq = _s_red2[0]")
            lines.append(f"{ind}for _wi in range(1, {num_warps}):")
            lines.append(f"{ind}    _oc = _s_red0[_wi]")
            lines.append(f"{ind}    _om = _s_red1[_wi]")
            lines.append(f"{ind}    _oq = _s_red2[_wi]")
            lines.append(f"{ind}    _nc = _wc + _oc")
            lines.append(f"{ind}    _dd = _om - _wm")
            lines.append(f"{ind}    _inv = cute.where(_nc > 0.0, 1.0 / cute.where(_nc > 0.0, _nc, 1.0), 0.0)")
            lines.append(f"{ind}    _wm = cute.where(_oc > 0.0, _wm + _dd * _oc * _inv, _wm)")
            lines.append(f"{ind}    _wq = cute.where(_oc > 0.0, _wq + _oq + _dd * _dd * _wc * _oc * _inv, _wq)")
            lines.append(f"{ind}    _wc = _nc")
            lines.append(f"{ind}{c_nm} = _wc")
            lines.append(f"{ind}{m_nm} = _wm")
            lines.append(f"{ind}{q_nm} = _wq")
            lines.append(f"{ind}cute.arch.sync_threads()")

    def _emit_warp_and_cta_reduce_arg(v_nm: str, i_nm: str, is_max: bool, ind: str) -> None:
        better = f"((_ov > {v_nm}) or ((_ov == {v_nm}) and (_oi < {i_nm})))" if is_max else f"((_ov < {v_nm}) or ((_ov == {v_nm}) and (_oi < {i_nm})))"
        max_off = (subwarp // 2) if use_subwarp else 16
        off = max_off
        while off >= 1:
            lines.append(f"{ind}_ov = cute.arch.shuffle_sync_bfly({v_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_oi = cute.arch.shuffle_sync_bfly({i_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_take = {better}")
            lines.append(f"{ind}{v_nm} = cute.where(_take, _ov, {v_nm})")
            lines.append(f"{ind}{i_nm} = cute.where(_take, _oi, {i_nm})")
            off //= 2
        if not use_subwarp and num_warps > 1:
            lines.append(f"{ind}if _lane_id == 0:")
            lines.append(f"{ind}    _s_red0[_warp_id] = {v_nm}")
            lines.append(f"{ind}    _s_red_idx[_warp_id] = {i_nm}")
            lines.append(f"{ind}cute.arch.sync_threads()")
            lines.append(f"{ind}_wv = _s_red0[0]")
            lines.append(f"{ind}_wi_best = _s_red_idx[0]")
            lines.append(f"{ind}for _wi in range(1, {num_warps}):")
            lines.append(f"{ind}    _ov = _s_red0[_wi]")
            lines.append(f"{ind}    _oi = _s_red_idx[_wi]")
            wb = "((_ov > _wv) or ((_ov == _wv) and (_oi < _wi_best)))" if is_max else "((_ov < _wv) or ((_ov == _wv) and (_oi < _wi_best)))"
            lines.append(f"{ind}    _take = {wb}")
            lines.append(f"{ind}    _wv = cute.where(_take, _ov, _wv)")
            lines.append(f"{ind}    _wi_best = cute.where(_take, _oi, _wi_best)")
            lines.append(f"{ind}{v_nm} = _wv")
            lines.append(f"{ind}{i_nm} = _wi_best")
            lines.append(f"{ind}cute.arch.sync_threads()")

    def _emit_warp_and_cta_reduce_entropy(m_nm: str, l_nm: str, e_nm: str, ind: str) -> None:
        max_off = (subwarp // 2) if use_subwarp else 16
        off = max_off
        while off >= 1:
            lines.append(f"{ind}_om = cute.arch.shuffle_sync_bfly({m_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_ol = cute.arch.shuffle_sync_bfly({l_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_oe = cute.arch.shuffle_sync_bfly({e_nm}, offset={off}, mask=-1, mask_and_clamp=31)")
            lines.append(f"{ind}_nm = cute.where(_om >= {m_nm}, _om, {m_nm})")
            lines.append(f"{ind}_sm = cute.where(_nm <= -3.4e38, cutlass.Float32(0.0), _nm)")
            lines.append(f"{ind}_a1 = cute.where({m_nm} <= -3.4e38, cutlass.Float32(0.0), cute.math.exp({m_nm} - _sm))")
            lines.append(f"{ind}_a2 = cute.where(_om <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_om - _sm))")
            lines.append(f"{ind}{l_nm} = {l_nm} * _a1 + _ol * _a2")
            lines.append(f"{ind}{e_nm} = {e_nm} * _a1 + _oe * _a2")
            lines.append(f"{ind}{m_nm} = _nm")
            off //= 2
        if not use_subwarp and num_warps > 1:
            lines.append(f"{ind}if _lane_id == 0:")
            lines.append(f"{ind}    _s_red0[_warp_id] = {m_nm}")
            lines.append(f"{ind}    _s_red1[_warp_id] = {l_nm}")
            lines.append(f"{ind}    _s_red2[_warp_id] = {e_nm}")
            lines.append(f"{ind}cute.arch.sync_threads()")
            lines.append(f"{ind}_wm = _s_red0[0]")
            lines.append(f"{ind}_wl = _s_red1[0]")
            lines.append(f"{ind}_we = _s_red2[0]")
            lines.append(f"{ind}for _wi in range(1, {num_warps}):")
            lines.append(f"{ind}    _om = _s_red0[_wi]")
            lines.append(f"{ind}    _ol = _s_red1[_wi]")
            lines.append(f"{ind}    _oe = _s_red2[_wi]")
            lines.append(f"{ind}    _nm = cute.where(_om >= _wm, _om, _wm)")
            lines.append(f"{ind}    _sm = cute.where(_nm <= -3.4e38, cutlass.Float32(0.0), _nm)")
            lines.append(f"{ind}    _a1 = cute.where(_wm <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_wm - _sm))")
            lines.append(f"{ind}    _a2 = cute.where(_om <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_om - _sm))")
            lines.append(f"{ind}    _wl = _wl * _a1 + _ol * _a2")
            lines.append(f"{ind}    _we = _we * _a1 + _oe * _a2")
            lines.append(f"{ind}    _wm = _nm")
            lines.append(f"{ind}{m_nm} = _wm")
            lines.append(f"{ind}{l_nm} = _wl")
            lines.append(f"{ind}{e_nm} = _we")
            lines.append(f"{ind}cute.arch.sync_threads()")

    def _emit_fold_stmt(st: LetStmt, fold: TileFoldExpr, minfo: MonoidInfo) -> None:
        fid = fold.node_id
        ind = "        "
        pos = 0
        for comp in minfo.components:
            if comp == "Sum":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(0.0)")
                pos += 1
            elif comp == "Prod":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(1.0)")
                pos += 1
            elif comp == "Max":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(-3.4028235e38)")
                pos += 1
            elif comp == "Min":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(3.4028235e38)")
                pos += 1
            elif comp == "OnlineLSE":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(-3.4028235e38)")
                lines.append(f"{ind}{st.targets[pos + 1]} = cutlass.Float32(0.0)")
                pos += 2
            elif comp == "Welford":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(0.0)")
                lines.append(f"{ind}{st.targets[pos + 1]} = cutlass.Float32(0.0)")
                lines.append(f"{ind}{st.targets[pos + 2]} = cutlass.Float32(0.0)")
                pos += 3
            elif comp == "ArgMin":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(3.4028235e38)")
                lines.append(f"{ind}{st.targets[pos + 1]} = cutlass.Int32(2147483647)")
                pos += 2
            elif comp == "ArgMax":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(-3.4028235e38)")
                lines.append(f"{ind}{st.targets[pos + 1]} = cutlass.Int32(2147483647)")
                pos += 2
            elif comp == "Entropy":
                lines.append(f"{ind}{st.targets[pos]} = cutlass.Float32(-3.4028235e38)")
                lines.append(f"{ind}{st.targets[pos + 1]} = cutlass.Float32(0.0)")
                lines.append(f"{ind}{st.targets[pos + 2]} = cutlass.Float32(0.0)")
                pos += 3
            elif comp == "SumVec":
                vlen = int(sched.block_size)
                vbuf = f"_{fid}_vec_{st.targets[pos]}"
                lines.append(f"{ind}_{fid}_vlay = cute.make_layout(({vlen},), stride=(1,))  # bean_buf_len={vlen}")
                lines.append(f"{ind}{vbuf} = cute.make_rmem_tensor(_{fid}_vlay, cutlass.Float32)")
                lines.append(f"{ind}{vbuf}.fill(0.0)")
                vec_var_map[st.targets[pos]] = vbuf
                pos += 1
            else:
                raise BeanCompileError(f"CuTe row-block emitter: unsupported monoid component {comp!r}")

        lines.append(f"{ind}for _{fid}_k in range(_lane_in_row, {fold.bound}, _row_stride):")
        f_ind = ind + "    "
        f_var_map = dict(outer_var_map)
        f_var_map[fold.var] = f"_{fid}_k"
        f_em = _CuteExprEmitter(tp, f_var_map, vec_var_map=vec_var_map, extra_lines=lines, indent=f_ind)
        absent_lets: Dict[str, Expr] = {}
        for bst in fold.body_stmts:
            if isinstance(bst, LetStmt):
                if len(bst.targets) == 1 and _expr_contains_absent(bst.rhs, absent_lets):
                    absent_lets[bst.targets[0]] = bst.rhs
                    continue
                vc = f_em.emit(bst.rhs)
                lines.append(f"{f_ind}_{fid}_{bst.targets[0]} = {vc}")
                f_em.var_map[bst.targets[0]] = f"_{fid}_{bst.targets[0]}"

        comp_inputs = [fold.result] if minfo.input_arity == 1 else list(fold.result.elems)  # type: ignore[attr-defined]
        pos = 0
        for ci, comp in enumerate(minfo.components):
            act_cond, inner_e = _unwrap_absent_in_fold(comp_inputs[ci], absent_lets)
            if comp == "SumVec":
                pos += 1
                continue
            vc = f_em.emit(inner_e)
            if act_cond is not None:
                ac_c = f_em.emit(act_cond)
                lines.append(f"{f_ind}if {ac_c}:")
                u_ind = f_ind + "    "
            else:
                u_ind = f_ind
            lines.append(f"{u_ind}_{fid}_v{ci} = cutlass.Float32({vc})")
            if comp == "Sum":
                lines.append(f"{u_ind}{st.targets[pos]} = {st.targets[pos]} + _{fid}_v{ci}")
                pos += 1
            elif comp == "Prod":
                lines.append(f"{u_ind}{st.targets[pos]} = {st.targets[pos]} * _{fid}_v{ci}")
                pos += 1
            elif comp == "Max":
                lines.append(f"{u_ind}{st.targets[pos]} = cute.where(_{fid}_v{ci} >= {st.targets[pos]}, _{fid}_v{ci}, {st.targets[pos]})")
                pos += 1
            elif comp == "Min":
                lines.append(f"{u_ind}{st.targets[pos]} = cute.where(_{fid}_v{ci} <= {st.targets[pos]}, _{fid}_v{ci}, {st.targets[pos]})")
                pos += 1
            elif comp == "OnlineLSE":
                mv, lv = st.targets[pos], st.targets[pos + 1]
                lines.append(f"{u_ind}_{fid}_nm = cute.where(_{fid}_v{ci} >= {mv}, _{fid}_v{ci}, {mv})")
                lines.append(f"{u_ind}_{fid}_al = cute.where({mv} <= -3.4e38, cutlass.Float32(0.0), cute.math.exp({mv} - _{fid}_nm))")
                lines.append(f"{u_ind}{lv} = {lv} * _{fid}_al + cute.math.exp(_{fid}_v{ci} - _{fid}_nm)")
                lines.append(f"{u_ind}{mv} = _{fid}_nm")
                pos += 2
            elif comp == "Welford":
                cv, mv, qv = st.targets[pos], st.targets[pos + 1], st.targets[pos + 2]
                lines.append(f"{u_ind}{cv} = {cv} + 1.0")
                lines.append(f"{u_ind}_{fid}_d1 = _{fid}_v{ci} - {mv}")
                lines.append(f"{u_ind}{mv} = {mv} + _{fid}_d1 / {cv}")
                lines.append(f"{u_ind}_{fid}_d2 = _{fid}_v{ci} - {mv}")
                lines.append(f"{u_ind}{qv} = {qv} + _{fid}_d1 * _{fid}_d2")
                pos += 3
            elif comp == "ArgMin":
                vv, iv = st.targets[pos], st.targets[pos + 1]
                lines.append(f"{u_ind}_{fid}_lt = (_{fid}_v{ci} < {vv}) or ((_{fid}_v{ci} == {vv}) and (_{fid}_k < {iv}))")
                lines.append(f"{u_ind}{vv} = cute.where(_{fid}_lt, _{fid}_v{ci}, {vv})")
                lines.append(f"{u_ind}{iv} = cute.where(_{fid}_lt, cutlass.Int32(_{fid}_k), {iv})")
                pos += 2
            elif comp == "ArgMax":
                vv, iv = st.targets[pos], st.targets[pos + 1]
                lines.append(f"{u_ind}_{fid}_gt = (_{fid}_v{ci} > {vv}) or ((_{fid}_v{ci} == {vv}) and (_{fid}_k < {iv}))")
                lines.append(f"{u_ind}{vv} = cute.where(_{fid}_gt, _{fid}_v{ci}, {vv})")
                lines.append(f"{u_ind}{iv} = cute.where(_{fid}_gt, cutlass.Int32(_{fid}_k), {iv})")
                pos += 2
            elif comp == "Entropy":
                mv, lv, ev = st.targets[pos], st.targets[pos + 1], st.targets[pos + 2]
                lines.append(f"{u_ind}_{fid}_nm = cute.where(_{fid}_v{ci} >= {mv}, _{fid}_v{ci}, {mv})")
                lines.append(f"{u_ind}_{fid}_al = cute.where({mv} <= -3.4e38, cutlass.Float32(0.0), cute.math.exp({mv} - _{fid}_nm))")
                lines.append(f"{u_ind}_{fid}_be = cute.math.exp(_{fid}_v{ci} - _{fid}_nm)")
                lines.append(f"{u_ind}{lv} = {lv} * _{fid}_al + _{fid}_be")
                lines.append(f"{u_ind}{ev} = {ev} * _{fid}_al + _{fid}_v{ci} * _{fid}_be")
                lines.append(f"{u_ind}{mv} = _{fid}_nm")
                pos += 3

        # Across-lane reduction
        pos = 0
        for comp in minfo.components:
            if comp == "Sum":
                _emit_warp_and_cta_reduce_sum(st.targets[pos], ind)
                pos += 1
            elif comp == "Prod":
                _emit_warp_and_cta_reduce_prod(st.targets[pos], ind)
                pos += 1
            elif comp == "Max":
                _emit_warp_and_cta_reduce_minmax(st.targets[pos], True, ind)
                pos += 1
            elif comp == "Min":
                _emit_warp_and_cta_reduce_minmax(st.targets[pos], False, ind)
                pos += 1
            elif comp == "OnlineLSE":
                _emit_warp_and_cta_reduce_lse(st.targets[pos], st.targets[pos + 1], ind)
                pos += 2
            elif comp == "Welford":
                _emit_warp_and_cta_reduce_welford(st.targets[pos], st.targets[pos + 1], st.targets[pos + 2], ind)
                pos += 3
            elif comp == "ArgMin":
                _emit_warp_and_cta_reduce_arg(st.targets[pos], st.targets[pos + 1], False, ind)
                pos += 2
            elif comp == "ArgMax":
                _emit_warp_and_cta_reduce_arg(st.targets[pos], st.targets[pos + 1], True, ind)
                pos += 2
            elif comp == "Entropy":
                _emit_warp_and_cta_reduce_entropy(st.targets[pos], st.targets[pos + 1], st.targets[pos + 2], ind)
                pos += 3
            elif comp == "SumVec":
                pos += 1

        for tgt in st.targets:
            outer_var_map[tgt] = tgt

    for st in tile_ir.body_stmts:
        if isinstance(st, LetStmt):
            if isinstance(st.rhs, TileFoldExpr):
                minfo = tp.monoids.get(st.rhs.node_id) or parse_monoid_info(st.rhs.monoid)
                _emit_fold_stmt(st, st.rhs, minfo)
            elif isinstance(st.rhs, ScanFoldExpr):
                vmap = _emit_cute_scan_fold(tp, st, st.rhs, outer_var_map, lines, "        ", sched.block_size)
                vec_var_map.update(vmap)
            else:
                s_em = _CuteExprEmitter(tp, outer_var_map, vec_var_map=vec_var_map, extra_lines=lines, indent="        ")
                vc = s_em.emit(st.rhs)
                lines.append(f"        {st.targets[0]} = {vc}")
                outer_var_map[st.targets[0]] = st.targets[0]
        elif isinstance(st, StoreStmt):
            lines.append("        if _lane_in_row == 0:")
            s_em = _CuteExprEmitter(tp, outer_var_map, vec_var_map=vec_var_map, extra_lines=lines, indent="            ")
            out_p = tp.output_map[st.target]
            icodes = [s_em.emit(ix) for ix in st.indices]
            vc = s_em.emit(st.rhs)
            sv = _emit_cute_store_cast(vc, out_p)
            if st.is_atomic:
                flat_off = _emit_flat_idx_expr(out_p.shape, icodes)
                lines.append(f"            cute.arch.atomic_add({st.target}_t, {flat_off}, {sv})")
            else:
                lines.append(f"            {st.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv}")
        elif isinstance(st, ParStmt):
            inner_pars, inner_body = unwrap_perfect_pars([st])
            pid = st.node_id
            tot_e = " * ".join(f"cutlass.Int32({p.bound})" for p in inner_pars)
            lines.append(f"        _{pid}_tot = {tot_e}")
            lines.append(f"        for _{pid}_flat in range(_lane_in_row, _{pid}_tot, _row_stride):")
            lines.append(f"            _{pid}_rem = _{pid}_flat")
            in_var_map = dict(outer_var_map)
            for ii in range(len(inner_pars) - 1, -1, -1):
                ip = inner_pars[ii]
                if ii == 0:
                    lines.append(f"            _{pid}_{ip.var} = cutlass.Int32(_{pid}_rem)")
                else:
                    lines.append(f"            _{pid}_{ip.var} = cutlass.Int32(_{pid}_rem % cutlass.Int32({ip.bound}))")
                    lines.append(f"            _{pid}_rem = _{pid}_rem // cutlass.Int32({ip.bound})")
                in_var_map[ip.var] = f"_{pid}_{ip.var}"
            in_em = _CuteExprEmitter(tp, in_var_map, vec_var_map=vec_var_map, extra_lines=lines, indent="            ")
            in_wt_ctr = [0]

            def _emit_rb_in_stmts(istmts: Sequence[Stmt], cur_ind: str) -> None:
                prev_ind = in_em.indent
                in_em.indent = cur_ind
                try:
                    for ist in istmts:
                        if isinstance(ist, LetStmt):
                            vc = in_em.emit(ist.rhs)
                            lines.append(f"{cur_ind}_{pid}_{ist.targets[0]} = {vc}")
                            in_em.var_map[ist.targets[0]] = f"_{pid}_{ist.targets[0]}"
                        elif isinstance(ist, IfStmt):
                            cc = in_em.emit(ist.cond)
                            lines.append(f"{cur_ind}if {cc}:")
                            saved = dict(in_em.var_map)
                            _emit_rb_in_stmts(ist.then_body, cur_ind + "    ")
                            in_em.var_map = saved
                            if ist.else_body:
                                lines.append(f"{cur_ind}else:")
                                saved2 = dict(in_em.var_map)
                                _emit_rb_in_stmts(ist.else_body, cur_ind + "    ")
                                in_em.var_map = saved2
                            in_em.indent = cur_ind
                        elif isinstance(ist, WhileTileStmt):
                            in_wt_ctr[0] += 1
                            wid = in_wt_ctr[0]
                            wt_iter_var = getattr(ist, "iter_var", None)
                            wt_carry_inits = list(getattr(ist, "carry_inits", ()) or ())
                            wt_carry_updates = list(getattr(ist, "carry_updates", ()) or ())
                            carry_vars: List[Tuple[str, str]] = []
                            for cname, cinit in wt_carry_inits:
                                ic = in_em.emit(cinit)
                                cv = f"_{pid}_wtc_{wid}_{cname}"
                                lines.append(f"{cur_ind}{cv} = {ic}")
                                in_em.var_map[cname] = cv
                                carry_vars.append((cname, cv))
                            act_v = f"_{pid}_wtact_{wid}"
                            loop_v = f"_{pid}_wti_{wid}"
                            lines.append(f"{cur_ind}{act_v} = True")
                            lines.append(f"{cur_ind}for {loop_v} in range(0, {int(ist.max_iters)}):")
                            bind = cur_ind + "    "
                            body_ind = bind + "    "
                            saved = dict(in_em.var_map)
                            if wt_iter_var:
                                in_em.var_map[wt_iter_var] = f"cutlass.Int32({loop_v})"
                            lines.append(f"{bind}if {act_v}:")
                            in_em.indent = body_ind
                            cc = in_em.emit(ist.cond)
                            lines.append(f"{body_ind}{act_v} = {act_v} and bool({cc})")
                            lines.append(f"{bind}if {act_v}:")
                            if not ist.body and not wt_carry_updates:
                                lines.append(f"{body_ind}pass")
                            _emit_rb_in_stmts(ist.body, body_ind)
                            in_em.indent = body_ind
                            upd_map = dict(wt_carry_updates)
                            nxt_vars: List[Tuple[str, str]] = []
                            for cname, cv in carry_vars:
                                if cname in upd_map:
                                    uc = in_em.emit(upd_map[cname])
                                    nv = f"_{pid}_wtnxt_{wid}_{cname}"
                                    lines.append(f"{body_ind}{nv} = {uc}")
                                    nxt_vars.append((cv, nv))
                            for cv, nv in nxt_vars:
                                lines.append(f"{body_ind}{cv} = {nv}")
                            in_em.var_map = saved
                            in_em.indent = cur_ind
                        elif isinstance(ist, StoreStmt):
                            out_p = tp.output_map[ist.target]
                            icodes = [in_em.emit(ix) for ix in ist.indices]
                            vc = in_em.emit(ist.rhs)
                            sv = _emit_cute_store_cast(vc, out_p)
                            if ist.is_atomic:
                                flat_off = _emit_flat_idx_expr(out_p.shape, icodes)
                                lines.append(f"{cur_ind}cute.arch.atomic_add({ist.target}_t, {flat_off}, {sv})")
                            else:
                                lines.append(f"{cur_ind}{ist.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv}")
                        else:
                            raise BeanCompileError(f"CuTe row-block inner par unsupported stmt {type(ist).__name__}")
                finally:
                    in_em.indent = prev_ind

            _emit_rb_in_stmts(inner_body, "            ")
        else:
            raise BeanCompileError(f"CuTe row-block unsupported stmt {type(st).__name__}")

    smem_bytes = num_warps * 4 * 4
    lines.extend([
        "",
        "",
        "@cute.jit",
        f"def _{kname}_cute_jit({', '.join(j_sig)}, stream=None):",
        f"    _rows = {' * '.join(p.bound for p in pars)}",
        "    if _rows > 0:",
        f"        _grid_x = (_rows + {rows_per_cta} - 1) // {rows_per_cta}",
        f"        _{kname}_cute_kernel({', '.join(pass_names)}).launch(",
        "            grid=(_grid_x, 1, 1),",
        f"            block=({threads}, 1, 1),",
        f"            smem={smem_bytes},",
        "            stream=stream,",
        "        )",
        "",
        "",
    ])
    lines.extend(_emit_host_launcher(tp, tile_ir, kname, zero_outs, pass_names))
    return "\n".join(lines)


# ============================================================================
# 8. Class 3: GEMM, Dual-Contract SwiGLU, P1-5 Gather/Scatter & Ragged CSR
# ============================================================================

def _select_mma_kind(
    lo: ContractOperandLayout,
    sched: CuteSchedule,
    bm: int,
    bn: int,
    bk: int,
) -> str:
    """Return `'tc_f16bf16'`, `'tc_f8'`, or `'simt'` from `ContractOperandLayout` & schedule."""
    mode = sched.mma_mode.strip().lower()
    if mode in ("simt", "fma", "scalar"):
        return "simt"
    if lo.lhs_dtype in ("f16", "bf16") and lo.rhs_dtype == lo.lhs_dtype:
        if bm >= 16 and bn >= 8 and bk >= 16 and (bm % 16 == 0) and (bn % 8 == 0) and (bk % 16 == 0):
            return "tc_f16bf16"
    if lo.lhs_dtype in ("f8e4m3", "f8e5m2") and lo.rhs_dtype in ("f8e4m3", "f8e5m2"):
        if bm >= 16 and bn >= 8 and bk >= 32 and (bm % 16 == 0) and (bn % 8 == 0) and (bk % 32 == 0):
            return "tc_f8"
    return "simt"


def _smem_ab_strides(lo: ContractOperandLayout, bm: int, bn: int, bk: int) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """Derive explicit hierarchical SMEM `(shape_a, stride_a, shape_b, stride_b)` from `ContractOperandLayout`."""
    # A tile [BM, BK, stages]: row-major if K is trailing (NN/NT), col-major if M is trailing (TN/TT)
    shape_a = (bm, bk, 1)
    if lo.layout in ("TN", "TT"):
        stride_a = (1, bm, bm * bk)
    else:
        stride_a = (bk, 1, bm * bk)

    # B tile: [BN, BK, stages] if K is trailing (NT/TT), else [BK, BN, stages] (NN/TN)
    if lo.layout in ("NT", "TT"):
        shape_b = (bn, bk, 1)
        stride_b = (bk, 1, bn * bk)
    else:
        shape_b = (bk, bn, 1)
        stride_b = (bn, 1, bk * bn)
    return shape_a, stride_a, shape_b, stride_b


def _ragged_is_local_offset_form(tile_ir: TileProgramIR, tok_var: str) -> bool:
    def _scan_cond(e: Expr) -> bool:
        if isinstance(e, BinOp):
            if e.op == "&&":
                return _scan_cond(e.lhs) or _scan_cond(e.rhs)
            if e.op == "<" and isinstance(e.lhs, VarRef) and e.lhs.name == tok_var:
                if isinstance(e.rhs, BinOp) and e.rhs.op == "-":
                    return True
        return False

    def _scan_stmts(stmts: Sequence[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, IfStmt):
                if _scan_cond(st.cond) or _scan_stmts(st.then_body) or _scan_stmts(st.else_body):
                    return True
            elif isinstance(st, ParStmt):
                if _scan_stmts(st.body):
                    return True
        return False

    return _scan_stmts(tile_ir.body_stmts)


def _collect_scalar_let_env(stmts: Sequence[Stmt]) -> Dict[str, Expr]:
    """Collect single-target non-contract `LetStmt` bindings across `stmts` (including inside `IfStmt`)."""
    env: Dict[str, Expr] = {}
    for st in stmts:
        if isinstance(st, LetStmt) and len(st.targets) == 1 and not isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
            if not find_contracts_in_expr(st.rhs):
                env[st.targets[0]] = st.rhs
        elif isinstance(st, IfStmt):
            env.update(_collect_scalar_let_env(st.then_body))
            env.update(_collect_scalar_let_env(st.else_body))
    return env


def _expand_expr_lets(e: Expr, env: Dict[str, Expr], keep_vars: Set[str], depth: int = 0) -> Expr:
    """Expand references to scalar `let` variables in `env` that are not already bound in `keep_vars`."""
    if depth > 8:
        return e
    if isinstance(e, VarRef):
        if e.name not in keep_vars and e.name in env:
            return _expand_expr_lets(env[e.name], env, keep_vars, depth + 1)
        return e
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _expand_expr_lets(e.arg, env, keep_vars, depth + 1))
    if isinstance(e, BinOp):
        return BinOp(
            e.op,
            _expand_expr_lets(e.lhs, env, keep_vars, depth + 1),
            _expand_expr_lets(e.rhs, env, keep_vars, depth + 1),
        )
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _expand_expr_lets(e.expr, env, keep_vars, depth + 1), e.bound_dim)
    if isinstance(e, ClampExpr):
        return ClampExpr(
            _expand_expr_lets(e.expr, env, keep_vars, depth + 1),
            _expand_expr_lets(e.lo, env, keep_vars, depth + 1),
            _expand_expr_lets(e.hi, env, keep_vars, depth + 1),
        )
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _expand_expr_lets(e.cond, env, keep_vars, depth + 1),
            _expand_expr_lets(e.true_val, env, keep_vars, depth + 1),
            _expand_expr_lets(e.false_val, env, keep_vars, depth + 1),
        )
    if isinstance(e, IndexExpr):
        return IndexExpr(
            e.tensor,
            [None if ix is None else _expand_expr_lets(ix, env, keep_vars, depth + 1) for ix in e.indices],
        )
    return e


def _emit_gemm_tile_body(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    par_m: ParStmt,
    par_n: ParStmt,
    base_var_map: Dict[str, str],
    sched: CuteSchedule,
    lines: List[str],
    ind: str,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    num_warps: int,
    threads: int,
) -> int:
    """Emit CuTe SMEM/RMEM layout descriptors, Tensor Core `TiledMma`/`TiledCopy` or SIMT
    register-tile contractions (with shared-A `dual_contract_fuse` & P1-5 gather/scatter),
    and predicated epilogue. Returns total SMEM byte requirement."""
    m_var, n_var = par_m.var, par_n.var
    warp_m, warp_n = _factor_warps_2d(num_warps)
    swz = max(0, min(3, int(sched.swizzle_log2)))

    layout_by_id: Dict[str, ContractOperandLayout] = {lo.node_id: lo for lo in tile_ir.contract_layouts}
    first_lo = tile_ir.contract_layouts[0]
    mma_kind = _select_mma_kind(first_lo, sched, bm, bn, bk)
    sa_base, da_base, sb_base, db_base = _smem_ab_strides(first_lo, bm, bn, bk)
    shape_a = (sa_base[0], sa_base[1], stages)
    stride_a = (da_base[0], da_base[1], da_base[2])
    shape_b = (sb_base[0], sb_base[1], stages)
    stride_b = (db_base[0], db_base[1], db_base[2])
    a_buf_len = shape_a[0] * shape_a[1] * stages
    b_buf_len = shape_b[0] * shape_b[1] * stages
    c_buf_len = bm * bn

    a_cty = _BEAN_TO_CUTLASS_TY.get(first_lo.lhs_dtype, "cutlass.Float32")
    b_cty = _BEAN_TO_CUTLASS_TY.get(first_lo.rhs_dtype, "cutlass.Float32")
    a_elem_bytes = _BEAN_ELEM_BYTES.get(first_lo.lhs_dtype, 4)
    b_elem_bytes = _BEAN_ELEM_BYTES.get(first_lo.rhs_dtype, 4)

    lines.append(f"{ind}# Hierarchical CuTe SMEM/RMEM Layouts (layout={first_lo.layout}, mma={mma_kind}, swizzle={swz})")
    lines.append(f"{ind}smem = cutlass.utils.SmemAllocator()")
    lines.append(f"{ind}_smem_a_layout = cute.make_layout({shape_a}, stride={stride_a})  # bean_buf_len={a_buf_len}")
    lines.append(f"{ind}_smem_b_layout = cute.make_layout({shape_b}, stride={stride_b})  # bean_buf_len={b_buf_len}")
    lines.append(f"{ind}_acc_tile_layout = cute.make_layout(({bm}, {bn}), stride=({bn}, 1))  # bean_buf_len={c_buf_len}")
    if swz > 0:
        lines.append(f"{ind}_smem_swizzle = cute.make_swizzle({swz}, 4, 3)")
        lines.append(f"{ind}_sA_layout = cute.make_composed_layout(_smem_swizzle, 0, _smem_a_layout)")
        lines.append(f"{ind}_sB_layout = cute.make_composed_layout(_smem_swizzle, 0, _smem_b_layout)")
    else:
        lines.append(f"{ind}_sA_layout = _smem_a_layout")
        lines.append(f"{ind}_sB_layout = _smem_b_layout")
    lines.append(f"{ind}_sA = smem.allocate_tensor({a_cty}, _sA_layout, byte_alignment=16)")
    lines.append(f"{ind}_sB = smem.allocate_tensor({b_cty}, _sB_layout, byte_alignment=16)")

    # Construct Tensor Core TiledMma / TiledCopy OR SIMT register-tile descriptors
    if mma_kind in ("tc_f16bf16", "tc_f8"):
        lines.append(
            f"{ind}_warp_layout = cute.make_layout(({warp_m}, {warp_n}, 1), stride=(1, {warp_m}, {warp_m * warp_n}))  # bean_buf_len={warp_m * warp_n}"
        )
        if mma_kind == "tc_f16bf16":
            lines.append(f"{ind}_mma_op = cute.nvgpu.warp.MmaF16BF16Op({a_cty}, cutlass.Float32, (16, 8, 16))")
            vec_k = 8
        else:
            lines.append(f"{ind}_mma_op = cute.nvgpu.warp.MmaF8Op({a_cty}, {b_cty}, cutlass.Float32, (16, 8, 32))")
            vec_k = 16
        thr_k = max(1, bk // vec_k)
        thr_m = max(1, threads // thr_k)
        lines.append(f"{ind}_tiled_mma = cute.make_tiled_mma(_mma_op, _warp_layout)")
        lines.append(f"{ind}_copy_atom_a = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), {a_cty}, num_bits_per_copy=128)")
        lines.append(f"{ind}_copy_thr_layout = cute.make_layout(({thr_m}, {thr_k}), stride=({thr_k}, 1))  # bean_buf_len={thr_m * thr_k}")
        lines.append(f"{ind}_copy_val_layout = cute.make_layout((1, {vec_k}), stride=({vec_k}, 1))  # bean_buf_len={vec_k}")
        lines.append(f"{ind}_tiled_copy_a = cute.make_tiled_copy_tv(_copy_atom_a, _copy_thr_layout, _copy_val_layout)")
        lines.append(f"{ind}_copy_atom_b = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), {b_cty}, num_bits_per_copy=128)")
        lines.append(f"{ind}_tiled_copy_b = cute.make_tiled_copy_tv(_copy_atom_b, _copy_thr_layout, _copy_val_layout)")
    else:
        lines.append(f"{ind}_rmem_a_layout = cute.make_layout(({bm}, {bk}), stride=({bk}, 1))  # bean_buf_len={bm * bk}")
        lines.append(f"{ind}_rmem_b_layout = cute.make_layout(({bn}, {bk}), stride=({bk}, 1))  # bean_buf_len={bn * bk}")
        lines.append(f"{ind}_rA_tile = cute.make_rmem_tensor(_rmem_a_layout, cutlass.Float32)")
        lines.append(f"{ind}_rB_tile = cute.make_rmem_tensor(_rmem_b_layout, cutlass.Float32)")

    # P1-5 GatherDescriptor: hoist LHS/RHS row-gather indices into RMEM before K-loop!
    gather_lhs_map: Dict[Tuple[str, int], str] = {}
    gather_rhs_map: Dict[Tuple[str, int], str] = {}
    if tile_ir.gathers:
        lines.append(f"{ind}_gather_m_layout = cute.make_layout(({bm},), stride=(1,))  # bean_buf_len={bm}")
        lines.append(f"{ind}_gather_n_layout = cute.make_layout(({bn},), stride=(1,))  # bean_buf_len={bn}")
    for gi, g in enumerate(tile_ir.gathers):
        if g.operand == "lhs":
            gbuf = f"_g_lhs_{gi}"
            lines.append(f"{ind}{gbuf} = cute.make_rmem_tensor(_gather_m_layout, cutlass.Int32)")
            lines.append(f"{ind}for _gm in range(0, {bm}):")
            lines.append(f"{ind}    _g_row = _tile_m0 + _gm")
            lines.append(f"{ind}    if _g_row < {par_m.bound}:")
            lines.append(f"{ind}        _raw_gi = cutlass.Int32({g.index_buf}_t[_g_row])")
            lines.append(f"{ind}        {gbuf}[_gm] = cute.where(_raw_gi < 0, 0, cute.where(_raw_gi >= {g.bound_expr}, {g.bound_expr} - 1, _raw_gi))")
            lines.append(f"{ind}    else:")
            lines.append(f"{ind}        {gbuf}[_gm] = cutlass.Int32(0)")
            gather_lhs_map[(g.tensor_name, g.axis)] = gbuf
        elif g.operand == "rhs":
            gbuf = f"_g_rhs_{gi}"
            lines.append(f"{ind}{gbuf} = cute.make_rmem_tensor(_gather_n_layout, cutlass.Int32)")
            lines.append(f"{ind}for _gn in range(0, {bn}):")
            lines.append(f"{ind}    _g_col = _tile_n0 + _gn")
            lines.append(f"{ind}    if _g_col < {par_n.bound}:")
            lines.append(f"{ind}        _raw_gi = cutlass.Int32({g.index_buf}_t[_g_col])")
            lines.append(f"{ind}        {gbuf}[_gn] = cute.where(_raw_gi < 0, 0, cute.where(_raw_gi >= {g.bound_expr}, {g.bound_expr} - 1, _raw_gi))")
            lines.append(f"{ind}    else:")
            lines.append(f"{ind}        {gbuf}[_gn] = cutlass.Int32(0)")
            gather_rhs_map[(g.tensor_name, g.axis)] = gbuf

    # Group contracts by shared LHS when `dual_contract_fuse` is active or `shared_lhs_groups` present
    fuse_shared_a = bool(tile_ir.shared_lhs_groups) and (sched.dual_contract_fuse != 0 or len(tile_ir.contracts) >= 2)
    contract_groups: List[List[ContractExpr]] = []
    if fuse_shared_a:
        by_lkey: Dict[Tuple[str, str], List[ContractExpr]] = {}
        for c_ex in tile_ir.contracts:
            lo = layout_by_id[c_ex.node_id]
            by_lkey.setdefault((lo.lhs_key, lo.k_dim), []).append(c_ex)
        contract_groups = list(by_lkey.values())
    else:
        contract_groups = [[c_ex] for c_ex in tile_ir.contracts]

    # Allocate accumulator RMEM tensor for every contraction
    contract_acc_map: Dict[str, str] = {}
    for c_ex in tile_ir.contracts:
        acc_nm = f"_r_acc_{c_ex.node_id}"
        lines.append(f"{ind}{acc_nm} = cute.make_rmem_tensor(_acc_tile_layout, cutlass.Float32)")
        lines.append(f"{ind}{acc_nm}.fill(0.0)")
        contract_acc_map[c_ex.node_id] = acc_nm

    # Collect scalar pre-contract let bindings so operand prefix expressions expand cleanly
    body_let_env = _collect_scalar_let_env(tile_ir.body_stmts)

    # Emit K-loops per contraction group (sharing A tile load across dual/multi contracts!)
    for gi, grp in enumerate(contract_groups):
        c0 = grp[0]
        ci0 = tp.contracts[c0.node_id]
        lo0 = layout_by_id[c0.node_id]
        lhs_p = tp.input_map[ci0.lhs_tensor]
        k_dim = ci0.k_dim
        grp_mma = _select_mma_kind(lo0, sched, bm, bn, bk)

        if len(grp) >= 2:
            lines.append(f"{ind}# Fused shared-A dual/multi contraction group {gi} ({len(grp)} contracts sharing {lhs_p.name})")

        lines.append(f"{ind}for _k0_{gi} in range(0, {k_dim}, {bk}):")
        lines.append(f"{ind}    _stg_{gi} = (_k0_{gi} // {bk}) % {stages}")

        # Cooperative SMEM load of shared A tile
        a_ind = ind + "    "
        lines.append(f"{a_ind}for _a_lin in range(tidx, {bm * bk}, {threads}):")
        lines.append(f"{a_ind}    _am = _a_lin // {bk}")
        lines.append(f"{a_ind}    _ak = _a_lin % {bk}")
        lines.append(f"{a_ind}    _gm = _tile_m0 + _am")
        lines.append(f"{a_ind}    _gk = _k0_{gi} + _ak")
        lines.append(f"{a_ind}    _a_val = {a_cty}(0.0)")
        lines.append(f"{a_ind}    if (_gm < {par_m.bound}) and (_gk < {k_dim}):")
        a_vm = dict(base_var_map)
        a_vm[m_var] = "_gm"
        a_keep = set(a_vm.keys()) | set(tp.dims) | set(tp.input_map.keys())
        a_em = _CuteExprEmitter(tp, a_vm, extra_lines=lines, indent=a_ind + "        ")
        a_non_k: List[str] = []
        a_k_ax = ci0.lhs_k_axis_resolved
        for p_idx, ix in enumerate(ci0.lhs_prefix_exprs):
            orig_ax = p_idx if p_idx < a_k_ax else p_idx + 1
            if (lhs_p.name, orig_ax) in gather_lhs_map:
                a_non_k.append(f"{gather_lhs_map[(lhs_p.name, orig_ax)]}[_am]")
            else:
                a_non_k.append(a_em.emit(_expand_expr_lets(ix, body_let_env, a_keep)))
        a_full_idxs = a_non_k[:a_k_ax] + ["_gk"] + a_non_k[a_k_ax:]
        lines.append(f"{a_ind}        _a_val = {a_cty}({lhs_p.name}_t[{_emit_nd_idx_tuple(a_full_idxs)}])")
        lines.append(f"{a_ind}    _sA[_am, _ak, _stg_{gi}] = _a_val")

        # Load each B tile in group & accumulate into its accumulator RMEM tile
        for bi, c_ex in enumerate(grp):
            cinf = tp.contracts[c_ex.node_id]
            lo = layout_by_id[c_ex.node_id]
            rhs_p = tp.input_map[cinf.rhs_tensor]
            acc_nm = contract_acc_map[c_ex.node_id]
            b_k_ax = cinf.rhs_k_axis_resolved
            b_is_nt = lo.layout in ("NT", "TT")

            lines.append(f"{a_ind}for _b_lin in range(tidx, {bn * bk}, {threads}):")
            lines.append(f"{a_ind}    _bn = _b_lin // {bk}")
            lines.append(f"{a_ind}    _bk = _b_lin % {bk}")
            lines.append(f"{a_ind}    _gn = _tile_n0 + _bn")
            lines.append(f"{a_ind}    _gk = _k0_{gi} + _bk")
            lines.append(f"{a_ind}    _b_val = {b_cty}(0.0)")
            lines.append(f"{a_ind}    if (_gn < {par_n.bound}) and (_gk < {k_dim}):")
            b_vm = dict(base_var_map)
            b_vm[n_var] = "_gn"
            b_keep = set(b_vm.keys()) | set(tp.dims) | set(tp.input_map.keys())
            b_em = _CuteExprEmitter(tp, b_vm, extra_lines=lines, indent=a_ind + "        ")
            b_non_k: List[str] = []
            for p_idx, ix in enumerate(cinf.rhs_prefix_exprs):
                orig_ax = p_idx if p_idx < b_k_ax else p_idx + 1
                if (rhs_p.name, orig_ax) in gather_rhs_map:
                    b_non_k.append(f"{gather_rhs_map[(rhs_p.name, orig_ax)]}[_bn]")
                else:
                    b_non_k.append(b_em.emit(_expand_expr_lets(ix, body_let_env, b_keep)))
            b_full_idxs = b_non_k[:b_k_ax] + ["_gk"] + b_non_k[b_k_ax:]
            lines.append(f"{a_ind}        _b_val = {b_cty}({rhs_p.name}_t[{_emit_nd_idx_tuple(b_full_idxs)}])")
            if b_is_nt:
                lines.append(f"{a_ind}    _sB[_bn, _bk, _stg_{gi}] = _b_val")
            else:
                lines.append(f"{a_ind}    _sB[_bk, _bn, _stg_{gi}] = _b_val")

            lines.append(f"{a_ind}cute.arch.sync_threads()")
            if grp_mma in ("tc_f16bf16", "tc_f8"):
                lines.append(f"{a_ind}_thr_mma = _tiled_mma.get_slice(tidx)")
                lines.append(f"{a_ind}_tCsA = _thr_mma.partition_A(_sA[:, :, _stg_{gi}])")
                lines.append(f"{a_ind}_tCsB = _thr_mma.partition_B(_sB[:, :, _stg_{gi}])")
                lines.append(f"{a_ind}_tCrA = _tiled_mma.make_fragment_A(_tCsA)")
                lines.append(f"{a_ind}_tCrB = _tiled_mma.make_fragment_B(_tCsB)")
                lines.append(f"{a_ind}cute.autovec_copy(_tCsA, _tCrA)")
                lines.append(f"{a_ind}cute.autovec_copy(_tCsB, _tCrB)")
                lines.append(f"{a_ind}cute.gemm(_tiled_mma, {acc_nm}, _tCrA, _tCrB, {acc_nm})")
            else:
                lines.append(f"{a_ind}cute.autovec_copy(_sA[:, :, _stg_{gi}], _rA_tile)")
                lines.append(f"{a_ind}cute.autovec_copy(_sB[:, :, _stg_{gi}], _rB_tile)")
                lines.append(f"{a_ind}for _c_lin in range(tidx, {bm * bn}, {threads}):")
                lines.append(f"{a_ind}    _cm = _c_lin // {bn}")
                lines.append(f"{a_ind}    _cn = _c_lin % {bn}")
                lines.append(f"{a_ind}    _sum = {acc_nm}[_cm, _cn]")
                lines.append(f"{a_ind}    for _kk in range(0, {bk}):")
                if b_is_nt:
                    lines.append(f"{a_ind}        _sum = _sum + cutlass.Float32(_rA_tile[_cm, _kk]) * cutlass.Float32(_rB_tile[_cn, _kk])")
                else:
                    lines.append(f"{a_ind}        _sum = _sum + cutlass.Float32(_rA_tile[_cm, _kk]) * cutlass.Float32(_rB_tile[_kk, _cn])")
                lines.append(f"{a_ind}    {acc_nm}[_cm, _cn] = _sum")
            lines.append(f"{a_ind}cute.arch.sync_threads()")

    # Epilogue over [BM, BN] output tile with recursive predicated `IfStmt` support
    lines.append(f"{ind}for _ep_lin in range(tidx, {bm * bn}, {threads}):")
    lines.append(f"{ind}    _em = _ep_lin // {bn}")
    lines.append(f"{ind}    _en = _ep_lin % {bn}")
    lines.append(f"{ind}    _gm = _tile_m0 + _em")
    lines.append(f"{ind}    _gn = _tile_n0 + _en")
    lines.append(f"{ind}    if (_gm < {par_m.bound}) and (_gn < {par_n.bound}):")
    ep_ind = ind + "        "
    ep_vm = dict(base_var_map)
    ep_vm[m_var] = "_gm"
    ep_vm[n_var] = "_gn"
    ep_cmap = {cid: f"{acc_nm}[_em, _en]" for cid, acc_nm in contract_acc_map.items()}
    ep_em = _CuteExprEmitter(tp, ep_vm, contract_map=ep_cmap, extra_lines=lines, indent=ep_ind)

    ep_wt_ctr = [0]

    def _emit_ep_stmts(stmts: Sequence[Stmt], cur_ind: str) -> None:
        ep_em.indent = cur_ind
        for st in stmts:
            if isinstance(st, LetStmt):
                vc = ep_em.emit(st.rhs)
                vn = f"_ep_{st.targets[0]}"
                lines.append(f"{cur_ind}{vn} = {vc}")
                ep_em.var_map[st.targets[0]] = vn
            elif isinstance(st, IfStmt):
                cond_c = ep_em.emit(st.cond)
                lines.append(f"{cur_ind}if {cond_c}:")
                saved = dict(ep_em.var_map)
                _emit_ep_stmts(st.then_body, cur_ind + "    ")
                ep_em.var_map = saved
                if st.else_body:
                    lines.append(f"{cur_ind}else:")
                    saved2 = dict(ep_em.var_map)
                    _emit_ep_stmts(st.else_body, cur_ind + "    ")
                    ep_em.var_map = saved2
                ep_em.indent = cur_ind
            elif isinstance(st, WhileTileStmt):
                ep_wt_ctr[0] += 1
                wid = ep_wt_ctr[0]
                wt_iter_var = getattr(st, "iter_var", None)
                wt_carry_inits = list(getattr(st, "carry_inits", ()) or ())
                wt_carry_updates = list(getattr(st, "carry_updates", ()) or ())
                carry_vars: List[Tuple[str, str]] = []
                for cname, cinit in wt_carry_inits:
                    ic = ep_em.emit(cinit)
                    cv = f"_ep_wtc_{wid}_{cname}"
                    lines.append(f"{cur_ind}{cv} = {ic}")
                    ep_em.var_map[cname] = cv
                    carry_vars.append((cname, cv))
                act_v = f"_ep_wtact_{wid}"
                loop_v = f"_ep_wti_{wid}"
                lines.append(f"{cur_ind}{act_v} = True")
                lines.append(f"{cur_ind}for {loop_v} in range(0, {int(st.max_iters)}):")
                bind = cur_ind + "    "
                body_ind = bind + "    "
                saved = dict(ep_em.var_map)
                if wt_iter_var:
                    ep_em.var_map[wt_iter_var] = f"cutlass.Int32({loop_v})"
                lines.append(f"{bind}if {act_v}:")
                ep_em.indent = body_ind
                cc = ep_em.emit(st.cond)
                lines.append(f"{body_ind}{act_v} = {act_v} and bool({cc})")
                lines.append(f"{bind}if {act_v}:")
                if not st.body and not wt_carry_updates:
                    lines.append(f"{body_ind}pass")
                _emit_ep_stmts(st.body, body_ind)
                ep_em.indent = body_ind
                upd_map = dict(wt_carry_updates)
                nxt_vars: List[Tuple[str, str]] = []
                for cname, cv in carry_vars:
                    if cname in upd_map:
                        uc = ep_em.emit(upd_map[cname])
                        nv = f"_ep_wtnxt_{wid}_{cname}"
                        lines.append(f"{body_ind}{nv} = {uc}")
                        nxt_vars.append((cv, nv))
                for cv, nv in nxt_vars:
                    lines.append(f"{body_ind}{cv} = {nv}")
                ep_em.var_map = saved
                ep_em.indent = cur_ind
            elif isinstance(st, StoreStmt):
                out_p = tp.output_map[st.target]
                icodes = [ep_em.emit(ix) for ix in st.indices]
                vc = ep_em.emit(st.rhs)
                sv = _emit_cute_store_cast(vc, out_p)
                if st.is_atomic:
                    flat_off = _emit_flat_idx_expr(out_p.shape, icodes)
                    lines.append(f"{cur_ind}cute.arch.atomic_add({st.target}_t, {flat_off}, {sv})")
                else:
                    lines.append(f"{cur_ind}{st.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv}")
            else:
                raise BeanCompileError(f"CuTe GEMM epilogue unsupported stmt {type(st).__name__}")

    _emit_ep_stmts(tile_ir.body_stmts, ep_ind)
    return a_buf_len * a_elem_bytes + b_buf_len * b_elem_bytes


def _emit_cute_ragged_gemm(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    kname: str,
    sched: CuteSchedule,
) -> str:
    """Emit P1-5 Ragged / `varlen` CSR segment contraction kernel with dynamic CTA-to-(seg_e, local_tile_m) resolver."""
    assert tile_ir.ragged is not None
    rag = tile_ir.ragged
    zero_outs = _collect_zero_init_outputs(tp, tile_ir)
    k_sig, j_sig, pass_names = _kernel_and_jit_params(tp)

    batch_pars = tile_ir.outer_pars[:-3]
    seg_par, tok_par, n_par = tile_ir.outer_pars[-3], tile_ir.outer_pars[-2], tile_ir.outer_pars[-1]
    off_param = tp.input_map[rag.offsets_buf]
    off_len_dim = off_param.shape[0]
    is_local_form = _ragged_is_local_offset_form(tile_ir, tok_par.var)

    bm = max(16, int(sched.block_m))
    bn = max(16, int(sched.block_n))
    bk = max(16, int(sched.block_k))
    stages = max(1, int(sched.num_stages))
    num_warps = max(1, int(sched.num_warps))
    threads = num_warps * 32

    lines = _emit_module_header("P1-5 Ragged CSR Segment GEMM", tp.program.name, tile_ir)
    lines.extend([
        "@cute.kernel",
        f"def _{kname}_cute_kernel({', '.join(k_sig)}):",
        "    tidx, _, _ = cute.arch.thread_idx()",
        "    pid_tile, pid_n, pid_b = cute.arch.block_idx()",
    ])

    base_vm: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem)")
            else:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem % cutlass.Int32({bp.bound}))")
                lines.append(f"    _brem = _brem // cutlass.Int32({bp.bound})")
            base_vm[bp.var] = bp.var

    # Dynamic CTA-to-(seg_e, local_tile_m) prefix-tile resolver (ZERO mid-kernel return!)
    lines.extend([
        f"    _off_len = cutlass.Int32({off_len_dim})",
        f"    _tot_toks = cutlass.Int32({rag.total_tokens})",
        "    _found = cutlass.Int32(0)",
        "    _seg_e = cutlass.Int32(0)",
        "    _seg_start = cutlass.Int32(0)",
        "    _seg_stop = cutlass.Int32(0)",
        "    _tile_in_seg = cutlass.Int32(0)",
        "    _tile_acc = cutlass.Int32(0)",
        f"    for _e_i in range(0, {rag.num_segments}):",
        "        _idx0 = cute.where(_e_i < 0, 0, cute.where(_e_i >= _off_len, _off_len - 1, _e_i))",
        "        _idx1 = cute.where(_e_i + 1 < 0, 0, cute.where(_e_i + 1 >= _off_len, _off_len - 1, _e_i + 1))",
        f"        _raw_s = cutlass.Int32({rag.offsets_buf}_t[_idx0])",
        f"        _raw_e = cutlass.Int32({rag.offsets_buf}_t[_idx1])",
        "        _cs = cute.where(_raw_s < 0, 0, cute.where(_raw_s > _tot_toks, _tot_toks, _raw_s))",
        "        _ce = cute.where(_raw_e < 0, 0, cute.where(_raw_e > _tot_toks, _tot_toks, _raw_e))",
        "        _slen = cute.where(_ce > _cs, _ce - _cs, 0)",
        f"        _ntiles = (_slen + {bm} - 1) // {bm}",
        "        _is_hit = (_found == 0) and (_slen > 0) and (pid_tile >= _tile_acc) and (pid_tile < _tile_acc + _ntiles)",
        "        if _is_hit:",
        "            _seg_e = cutlass.Int32(_e_i)",
        "            _seg_start = _cs",
        "            _seg_stop = _ce",
        "            _tile_in_seg = cutlass.Int32(pid_tile - _tile_acc)",
        "            _found = cutlass.Int32(1)",
        "        _tile_acc = _tile_acc + _ntiles",
        "    if _found != 0:",
        f"        {seg_par.var} = _seg_e",
        f"        _tile_n0 = pid_n * {bn}",
    ])
    base_vm[seg_par.var] = seg_par.var
    if is_local_form:
        lines.append(f"        _tile_m0 = _tile_in_seg * {bm}")
    else:
        lines.append(f"        _tile_m0 = _seg_start + _tile_in_seg * {bm}")

    smem_bytes = _emit_gemm_tile_body(
        tp, tile_ir, tok_par, n_par, base_vm, sched, lines, "        ", bm, bn, bk, stages, num_warps, threads
    )

    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    lines.extend([
        "",
        "",
        "@cute.jit",
        f"def _{kname}_cute_jit({', '.join(j_sig)}, stream=None):",
        f"    _batch = {host_batch}",
        f"    if _batch > 0 and {rag.total_tokens} > 0 and {rag.num_segments} > 0 and {n_par.bound} > 0:",
        f"        _grid_m = (({rag.total_tokens} + {bm} - 1) // {bm}) + {rag.num_segments}",
        f"        _grid_n = ({n_par.bound} + {bn} - 1) // {bn}",
        f"        _{kname}_cute_kernel({', '.join(pass_names)}).launch(",
        "            grid=(_grid_m, _grid_n, _batch),",
        f"            block=({threads}, 1, 1),",
        f"            smem={smem_bytes},",
        "            stream=stream,",
        "        )",
        "",
        "",
    ])
    lines.extend(_emit_host_launcher(tp, tile_ir, kname, zero_outs, pass_names))
    return "\n".join(lines)


def _emit_cute_gemm(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    kname: str,
    sched: CuteSchedule,
) -> str:
    if tile_ir.ragged is not None:
        return _emit_cute_ragged_gemm(tp, tile_ir, kname, sched)

    zero_outs = _collect_zero_init_outputs(tp, tile_ir)
    k_sig, j_sig, pass_names = _kernel_and_jit_params(tp)
    batch_pars = tile_ir.outer_pars[:-2]
    par_m, par_n = tile_ir.outer_pars[-2], tile_ir.outer_pars[-1]

    bm = max(16, int(sched.block_m))
    bn = max(16, int(sched.block_n))
    bk = max(16, int(sched.block_k))
    stages = max(1, int(sched.num_stages))
    num_warps = max(1, int(sched.num_warps))
    threads = num_warps * 32

    lines = _emit_module_header("Tiled 2D/Batched GEMM & Epilogue", tp.program.name, tile_ir)
    lines.extend([
        "@cute.kernel",
        f"def _{kname}_cute_kernel({', '.join(k_sig)}):",
        "    tidx, _, _ = cute.arch.thread_idx()",
        "    pid_m, pid_n, pid_b = cute.arch.block_idx()",
        f"    _tile_m0 = pid_m * {bm}",
        f"    _tile_n0 = pid_n * {bn}",
    ])

    base_vm: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem)")
            else:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem % cutlass.Int32({bp.bound}))")
                lines.append(f"    _brem = _brem // cutlass.Int32({bp.bound})")
            base_vm[bp.var] = bp.var

    smem_bytes = _emit_gemm_tile_body(
        tp, tile_ir, par_m, par_n, base_vm, sched, lines, "    ", bm, bn, bk, stages, num_warps, threads
    )

    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    lines.extend([
        "",
        "",
        "@cute.jit",
        f"def _{kname}_cute_jit({', '.join(j_sig)}, stream=None):",
        f"    _batch = {host_batch}",
        f"    if _batch > 0 and {par_m.bound} > 0 and {par_n.bound} > 0:",
        f"        _grid_m = ({par_m.bound} + {bm} - 1) // {bm}",
        f"        _grid_n = ({par_n.bound} + {bn} - 1) // {bn}",
        f"        _{kname}_cute_kernel({', '.join(pass_names)}).launch(",
        "            grid=(_grid_m, _grid_n, _batch),",
        f"            block=({threads}, 1, 1),",
        f"            smem={smem_bytes},",
        "            stream=stream,",
        "        )",
        "",
        "",
    ])
    lines.extend(_emit_host_launcher(tp, tile_ir, kname, zero_outs, pass_names))
    return "\n".join(lines)


# ============================================================================
# 9. Class 4: Streaming Contract-Fold & P1-7 Online FP8 Epilogue Emitter
# ============================================================================

def _emit_cute_streaming_contract_fold(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    kname: str,
    sched: CuteSchedule,
) -> str:
    zero_outs = _collect_zero_init_outputs(tp, tile_ir)
    k_sig, j_sig, pass_names = _kernel_and_jit_params(tp)
    eq = tile_ir.epilogue_quant

    # Resolve which outer `par` indexes the LHS tiled M-axis (supports 1x128 block FP8 `(m, blk)`)
    first_c = tile_ir.contracts[0]
    first_ci = tp.contracts[first_c.node_id]
    first_lhs_vars: Set[str] = set()
    for ix in first_ci.lhs_prefix_exprs:
        first_lhs_vars.update(_collect_free_vars(ix))
    par_m = tile_ir.outer_pars[-1]
    for opar in reversed(tile_ir.outer_pars):
        if opar.var in first_lhs_vars:
            par_m = opar
            break
    batch_pars = tuple(p for p in tile_ir.outer_pars if p is not par_m)

    bm = max(16, int(sched.block_m))
    bn = 128 if (eq is not None and eq.granularity == "block_1x128") else max(16, int(sched.block_n))
    bk = max(16, int(sched.block_k))
    stages = max(1, int(sched.num_stages))
    num_warps = max(1, int(sched.num_warps))
    threads = num_warps * 32
    warp_m, warp_n = _factor_warps_2d(num_warps)
    swz = max(0, min(3, int(sched.swizzle_log2)))

    first_lo = tile_ir.contract_layouts[0]
    mma_kind = _select_mma_kind(first_lo, sched, bm, bn, bk)
    a_cty = _BEAN_TO_CUTLASS_TY.get(first_lo.lhs_dtype, "cutlass.Float32")
    b_cty = _BEAN_TO_CUTLASS_TY.get(first_lo.rhs_dtype, "cutlass.Float32")
    a_bytes = _BEAN_ELEM_BYTES.get(first_lo.lhs_dtype, 4)
    b_bytes = _BEAN_ELEM_BYTES.get(first_lo.rhs_dtype, 4)

    title = (
        f"Streaming Contract-Fold + P1-7 FP8 Epilogue ({eq.quant_dtype}, {eq.granularity})"
        if eq is not None
        else "Streaming Contract-Fold (FLCE / Multi-Contract)"
    )
    lines = _emit_module_header(title, tp.program.name, tile_ir)
    lines.extend([
        "@cute.kernel",
        f"def _{kname}_cute_kernel({', '.join(k_sig)}):",
        "    tidx, _, _ = cute.arch.thread_idx()",
        "    pid_m, pid_b, _ = cute.arch.block_idx()",
        "    smem = cutlass.utils.SmemAllocator()",
        f"    _smem_a_layout = cute.make_layout(({bm}, {bk}, {stages}), stride=({bk}, 1, {bm * bk}))  # bean_buf_len={bm * bk * stages}",
        f"    _smem_b_layout = cute.make_layout(({bn}, {bk}, {stages}), stride=({bk}, 1, {bn * bk}))  # bean_buf_len={bn * bk * stages}",
        f"    _tile_acc_layout = cute.make_layout(({bm}, {bn}), stride=({bn}, 1))  # bean_buf_len={bm * bn}",
        f"    _row_state_layout = cute.make_layout(({bm},), stride=(1,))  # bean_buf_len={bm}",
        f"    _sA = smem.allocate_tensor({a_cty}, _smem_a_layout, byte_alignment=16)",
        f"    _sB = smem.allocate_tensor({b_cty}, _smem_b_layout, byte_alignment=16)",
    ])

    if mma_kind in ("tc_f16bf16", "tc_f8"):
        lines.append(
            f"    _warp_layout = cute.make_layout(({warp_m}, {warp_n}, 1), stride=(1, {warp_m}, {warp_m * warp_n}))  # bean_buf_len={warp_m * warp_n}"
        )
        if mma_kind == "tc_f16bf16":
            lines.append(f"    _mma_op = cute.nvgpu.warp.MmaF16BF16Op({a_cty}, cutlass.Float32, (16, 8, 16))")
            vec_k = 8
        else:
            lines.append(f"    _mma_op = cute.nvgpu.warp.MmaF8Op({a_cty}, {b_cty}, cutlass.Float32, (16, 8, 32))")
            vec_k = 16
        thr_k = max(1, bk // vec_k)
        thr_m = max(1, threads // thr_k)
        lines.append("    _tiled_mma = cute.make_tiled_mma(_mma_op, _warp_layout)")
        lines.append(f"    _copy_atom_a = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), {a_cty}, num_bits_per_copy=128)")
        lines.append(f"    _copy_thr_layout = cute.make_layout(({thr_m}, {thr_k}), stride=({thr_k}, 1))  # bean_buf_len={thr_m * thr_k}")
        lines.append(f"    _copy_val_layout = cute.make_layout((1, {vec_k}), stride=({vec_k}, 1))  # bean_buf_len={vec_k}")
        lines.append("    _tiled_copy_a = cute.make_tiled_copy_tv(_copy_atom_a, _copy_thr_layout, _copy_val_layout)")
    else:
        lines.append(f"    _rmem_a_layout = cute.make_layout(({bm}, {bk}), stride=({bk}, 1))  # bean_buf_len={bm * bk}")
        lines.append(f"    _rmem_b_layout = cute.make_layout(({bn}, {bk}), stride=({bk}, 1))  # bean_buf_len={bn * bk}")
        lines.append("    _rA_tile = cute.make_rmem_tensor(_rmem_a_layout, cutlass.Float32)")
        lines.append("    _rB_tile = cute.make_rmem_tensor(_rmem_b_layout, cutlass.Float32)")

    if eq is not None:
        lines.append(
            f"    # P1-7 EpilogueQuant: dtype={eq.quant_dtype}, fp8_max={eq.fp8_max}, "
            f"granularity={eq.granularity}, scale_mode={eq.scale_mode}, shared_a={eq.dual_contract_shared_a}, "
            f"quant_out={eq.quant_output}, scale_out={eq.scale_output}, aux_outs={list(eq.aux_outputs)}"
        )

    scalar_vm: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem)")
            else:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem % cutlass.Int32({bp.bound}))")
                lines.append(f"    _brem = _brem // cutlass.Int32({bp.bound})")
            scalar_vm[bp.var] = bp.var

    lines.append(f"    _tile_m0 = pid_m * {bm}")
    row_state_bufs: Dict[str, str] = {}
    vec_state_bufs: Dict[str, Tuple[str, str]] = {}  # target_name -> (buf_name, vec_dim)

    def _decompose_sumvec_expr(e: Expr) -> Tuple[Optional[Expr], Optional[IndexExpr]]:
        if isinstance(e, IndexExpr) and any(ix is None for ix in e.indices):
            return None, e
        if isinstance(e, BinOp) and e.op == "*":
            if isinstance(e.rhs, IndexExpr) and any(ix is None for ix in e.rhs.indices):
                return e.lhs, e.rhs
            if isinstance(e.lhs, IndexExpr) and any(ix is None for ix in e.lhs.indices):
                return e.rhs, e.lhs
        return None, None

    def _emit_tile_contracts(
        contracts_list: Sequence[ContractExpr],
        n_var: str,
        n_bound: str,
        local_stmts: Sequence[Stmt],
        tag: str,
        ind: str,
    ) -> Dict[str, str]:
        """Load shared LHS `A` tile once per K-block and accumulate all contracts in `[BM, BN]`."""
        loc_let_env = _collect_scalar_let_env(local_stmts)
        layout_by_cid = {lo.node_id: lo for lo in tile_ir.contract_layouts}
        by_lhs: Dict[Tuple[str, str], List[Tuple[ContractExpr, str]]] = {}
        c_to_acc: Dict[str, str] = {}
        for ci, c_ex in enumerate(contracts_list):
            cinf = tp.contracts[c_ex.node_id]
            lo_c = layout_by_cid.get(c_ex.node_id)
            lkey = lo_c.lhs_key if lo_c is not None else cinf.lhs_tensor
            acc_nm = f"_{tag}_z_{ci}"
            lines.append(f"{ind}{acc_nm} = cute.make_rmem_tensor(_tile_acc_layout, cutlass.Float32)")
            lines.append(f"{ind}{acc_nm}.fill(0.0)")
            c_to_acc[c_ex.node_id] = acc_nm
            by_lhs.setdefault((lkey, cinf.k_dim), []).append((c_ex, acc_nm))

        for gi, ((_lkey, k_dim), grp) in enumerate(by_lhs.items()):
            c0 = grp[0][0]
            ci0 = tp.contracts[c0.node_id]
            lhs_p = tp.input_map[ci0.lhs_tensor]
            a_k_ax = ci0.lhs_k_axis_resolved
            lines.append(f"{ind}for _{tag}_k0_{gi} in range(0, {k_dim}, {bk}):")
            lines.append(f"{ind}    _{tag}_stg = (_{tag}_k0_{gi} // {bk}) % {stages}")
            lines.append(f"{ind}    for _al in range(tidx, {bm * bk}, {threads}):")
            lines.append(f"{ind}        _am = _al // {bk}")
            lines.append(f"{ind}        _ak = _al % {bk}")
            lines.append(f"{ind}        _gm = _tile_m0 + _am")
            lines.append(f"{ind}        _gk = _{tag}_k0_{gi} + _ak")
            lines.append(f"{ind}        _av = {a_cty}(0.0)")
            lines.append(f"{ind}        if (_gm < {par_m.bound}) and (_gk < {k_dim}):")
            a_vm = {**scalar_vm, par_m.var: "_gm"}
            a_keep = set(a_vm.keys()) | set(tp.dims) | set(tp.input_map.keys())
            a_em = _CuteExprEmitter(tp, a_vm, extra_lines=lines, indent=ind + "            ")
            a_nk = [a_em.emit(_expand_expr_lets(ix, loc_let_env, a_keep)) for ix in ci0.lhs_prefix_exprs]
            a_idxs = a_nk[:a_k_ax] + ["_gk"] + a_nk[a_k_ax:]
            lines.append(f"{ind}            _av = {a_cty}({lhs_p.name}_t[{_emit_nd_idx_tuple(a_idxs)}])")
            lines.append(f"{ind}        _sA[_am, _ak, _{tag}_stg] = _av")

            for _bi, (c_ex, acc_nm) in enumerate(grp):
                cinf = tp.contracts[c_ex.node_id]
                rhs_p = tp.input_map[cinf.rhs_tensor]
                b_k_ax = cinf.rhs_k_axis_resolved
                lines.append(f"{ind}    for _bl in range(tidx, {bn * bk}, {threads}):")
                lines.append(f"{ind}        _bn_i = _bl // {bk}")
                lines.append(f"{ind}        _bk_i = _bl % {bk}")
                lines.append(f"{ind}        _gn = _{tag}_n0 + _bn_i")
                lines.append(f"{ind}        _gk = _{tag}_k0_{gi} + _bk_i")
                lines.append(f"{ind}        _bv = {b_cty}(0.0)")
                lines.append(f"{ind}        if (_gn < {n_bound}) and (_gk < {k_dim}):")
                b_vm = {**scalar_vm, n_var: "_gn"}
                b_keep = set(b_vm.keys()) | set(tp.dims) | set(tp.input_map.keys())
                b_em = _CuteExprEmitter(tp, b_vm, extra_lines=lines, indent=ind + "            ")
                b_nk = [b_em.emit(_expand_expr_lets(ix, loc_let_env, b_keep)) for ix in cinf.rhs_prefix_exprs]
                b_idxs = b_nk[:b_k_ax] + ["_gk"] + b_nk[b_k_ax:]
                lines.append(f"{ind}            _bv = {b_cty}({rhs_p.name}_t[{_emit_nd_idx_tuple(b_idxs)}])")
                lines.append(f"{ind}        _sB[_bn_i, _bk_i, _{tag}_stg] = _bv")
                lines.append(f"{ind}    cute.arch.sync_threads()")
                if mma_kind in ("tc_f16bf16", "tc_f8"):
                    lines.append(f"{ind}    _tm = _tiled_mma.get_slice(tidx)")
                    lines.append(f"{ind}    _tCrA = _tiled_mma.make_fragment_A(_tm.partition_A(_sA[:, :, _{tag}_stg]))")
                    lines.append(f"{ind}    _tCrB = _tiled_mma.make_fragment_B(_tm.partition_B(_sB[:, :, _{tag}_stg]))")
                    lines.append(f"{ind}    cute.gemm(_tiled_mma, {acc_nm}, _tCrA, _tCrB, {acc_nm})")
                else:
                    lines.append(f"{ind}    cute.autovec_copy(_sA[:, :, _{tag}_stg], _rA_tile)")
                    lines.append(f"{ind}    cute.autovec_copy(_sB[:, :, _{tag}_stg], _rB_tile)")
                    lines.append(f"{ind}    for _cl in range(tidx, {bm * bn}, {threads}):")
                    lines.append(f"{ind}        _cm = _cl // {bn}")
                    lines.append(f"{ind}        _cn = _cl % {bn}")
                    lines.append(f"{ind}        _s = {acc_nm}[_cm, _cn]")
                    lines.append(f"{ind}        for _kk in range(0, {bk}):")
                    lines.append(f"{ind}            _s = _s + cutlass.Float32(_rA_tile[_cm, _kk]) * cutlass.Float32(_rB_tile[_cn, _kk])")
                    lines.append(f"{ind}        {acc_nm}[_cm, _cn] = _s")
                lines.append(f"{ind}    cute.arch.sync_threads()")
        return c_to_acc

    for s_idx, st in enumerate(tile_ir.body_stmts):
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            fold = st.rhs
            minfo = tp.monoids.get(fold.node_id) or parse_monoid_info(fold.monoid)
            tag = f"f{s_idx}"
            # Allocate row-state RMEM tensors [BM] for every fold target
            pos = 0
            for comp in minfo.components:
                if comp == "Sum":
                    lines.append(f"    {st.targets[pos]} = cute.make_rmem_tensor(_row_state_layout, cutlass.Float32)")
                    lines.append(f"    {st.targets[pos]}.fill(0.0)")
                    row_state_bufs[st.targets[pos]] = st.targets[pos]
                    pos += 1
                elif comp == "Max":
                    lines.append(f"    {st.targets[pos]} = cute.make_rmem_tensor(_row_state_layout, cutlass.Float32)")
                    lines.append(f"    {st.targets[pos]}.fill(-3.4028235e38)")
                    row_state_bufs[st.targets[pos]] = st.targets[pos]
                    pos += 1
                elif comp == "Min":
                    lines.append(f"    {st.targets[pos]} = cute.make_rmem_tensor(_row_state_layout, cutlass.Float32)")
                    lines.append(f"    {st.targets[pos]}.fill(3.4028235e38)")
                    row_state_bufs[st.targets[pos]] = st.targets[pos]
                    pos += 1
                elif comp == "OnlineLSE":
                    lines.append(f"    {st.targets[pos]} = cute.make_rmem_tensor(_row_state_layout, cutlass.Float32)")
                    lines.append(f"    {st.targets[pos]}.fill(-3.4028235e38)")
                    lines.append(f"    {st.targets[pos + 1]} = cute.make_rmem_tensor(_row_state_layout, cutlass.Float32)")
                    lines.append(f"    {st.targets[pos + 1]}.fill(0.0)")
                    row_state_bufs[st.targets[pos]] = st.targets[pos]
                    row_state_bufs[st.targets[pos + 1]] = st.targets[pos + 1]
                    pos += 2
                elif comp == "Welford":
                    for off_w in range(3):
                        lines.append(f"    {st.targets[pos + off_w]} = cute.make_rmem_tensor(_row_state_layout, cutlass.Float32)")
                        lines.append(f"    {st.targets[pos + off_w]}.fill(0.0)")
                        row_state_bufs[st.targets[pos + off_w]] = st.targets[pos + off_w]
                    pos += 3
                elif comp == "SumVec":
                    vdim = minfo.vec_dim or str(bk)
                    vlay = f"_{tag}_svlay_{pos}"
                    lines.append(f"    {vlay} = cute.make_layout(({bm}, {bk}), stride=({bk}, 1))  # bean_buf_len={bm * bk}")
                    lines.append(f"    {st.targets[pos]} = cute.make_rmem_tensor({vlay}, cutlass.Float32)")
                    lines.append(f"    {st.targets[pos]}.fill(0.0)")
                    vec_state_bufs[st.targets[pos]] = (st.targets[pos], vdim)
                    pos += 1
                else:
                    raise BeanCompileError(f"CuTe streaming contract-fold unsupported monoid {comp!r}")

            f_contracts = find_contracts_in_expr(fold)
            lines.append(f"    for _{tag}_n0 in range(0, {fold.bound}, {bn}):")
            c_map = _emit_tile_contracts(f_contracts, fold.var, fold.bound, fold.body_stmts, tag, "        ")
            lines.append(f"        for _rm in range(tidx, {bm}, {threads}):")
            lines.append("            _gm = _tile_m0 + _rm")
            lines.append(f"            if _gm < {par_m.bound}:")
            lines.append(f"                for _rn in range(0, {bn}):")
            lines.append(f"                    _gn = _{tag}_n0 + _rn")
            lines.append(f"                    if _gn < {fold.bound}:")
            f_ind = "                        "
            f_vm = {**scalar_vm, par_m.var: "_gm", fold.var: "_gn"}
            for rn, rbuf in row_state_bufs.items():
                f_vm[rn] = f"{rbuf}[_rm]"
            f_cmap = {cid: f"{acc_nm}[_rm, _rn]" for cid, acc_nm in c_map.items()}
            absent_lets: Dict[str, Expr] = {}
            f_em = _CuteExprEmitter(tp, f_vm, contract_map=f_cmap, extra_lines=lines, indent=f_ind)
            for bst in fold.body_stmts:
                if isinstance(bst, LetStmt):
                    if len(bst.targets) == 1 and _expr_contains_absent(bst.rhs, absent_lets):
                        absent_lets[bst.targets[0]] = bst.rhs
                        continue
                    vc = f_em.emit(bst.rhs)
                    vn = f"_{tag}_l_{bst.targets[0]}"
                    lines.append(f"{f_ind}{vn} = {vc}")
                    f_em.var_map[bst.targets[0]] = vn

            comp_inputs = [fold.result] if minfo.input_arity == 1 else list(fold.result.elems)  # type: ignore[attr-defined]
            pos = 0
            for ci, comp in enumerate(minfo.components):
                act_cond, inner_e = _unwrap_absent_in_fold(comp_inputs[ci], absent_lets)
                if comp == "SumVec":
                    sc_e, sl_e = _decompose_sumvec_expr(inner_e)
                    if act_cond is not None:
                        lines.append(f"{f_ind}if {f_em.emit(act_cond)}:")
                        u_ind = f_ind + "    "
                    else:
                        u_ind = f_ind
                    sc_c = f"cutlass.Float32({f_em.emit(sc_e)})" if sc_e is not None else "cutlass.Float32(1.0)"
                    lines.append(f"{u_ind}_{tag}_sv_sc = {sc_c}")
                    if sl_e is not None:
                        sl_p = tp.input_map[sl_e.tensor]
                        vdim = minfo.vec_dim or sl_p.shape[-1]
                        lines.append(f"{u_ind}for _{tag}_vd in range(0, {bk}):")
                        lines.append(f"{u_ind}    if _{tag}_vd < {vdim}:")
                        sl_idxs = [f_em.emit(ix) if ix is not None else f"_{tag}_vd" for ix in sl_e.indices]
                        lines.append(
                            f"{u_ind}        {st.targets[pos]}[_rm, _{tag}_vd] = "
                            f"{st.targets[pos]}[_rm, _{tag}_vd] + _{tag}_sv_sc * cutlass.Float32({sl_e.tensor}_t[{_emit_nd_idx_tuple(sl_idxs)}])"
                        )
                    pos += 1
                    continue
                vc = f_em.emit(inner_e)
                if act_cond is not None:
                    lines.append(f"{f_ind}if {f_em.emit(act_cond)}:")
                    u_ind = f_ind + "    "
                else:
                    u_ind = f_ind
                lines.append(f"{u_ind}_{tag}_v = cutlass.Float32({vc})")
                if comp == "Sum":
                    lines.append(f"{u_ind}{st.targets[pos]}[_rm] = {st.targets[pos]}[_rm] + _{tag}_v")
                    pos += 1
                elif comp == "Max":
                    lines.append(f"{u_ind}_{tag}_cur = {st.targets[pos]}[_rm]")
                    lines.append(f"{u_ind}{st.targets[pos]}[_rm] = cute.where(_{tag}_v >= _{tag}_cur, _{tag}_v, _{tag}_cur)")
                    pos += 1
                elif comp == "Min":
                    lines.append(f"{u_ind}_{tag}_cur = {st.targets[pos]}[_rm]")
                    lines.append(f"{u_ind}{st.targets[pos]}[_rm] = cute.where(_{tag}_v <= _{tag}_cur, _{tag}_v, _{tag}_cur)")
                    pos += 1
                elif comp == "OnlineLSE":
                    mv, lv = st.targets[pos], st.targets[pos + 1]
                    lines.append(f"{u_ind}_{tag}_om = {mv}[_rm]")
                    lines.append(f"{u_ind}_{tag}_nm = cute.where(_{tag}_v >= _{tag}_om, _{tag}_v, _{tag}_om)")
                    lines.append(f"{u_ind}_{tag}_al = cute.where(_{tag}_om <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_{tag}_om - _{tag}_nm))")
                    lines.append(f"{u_ind}{lv}[_rm] = {lv}[_rm] * _{tag}_al + cute.math.exp(_{tag}_v - _{tag}_nm)")
                    lines.append(f"{u_ind}{mv}[_rm] = _{tag}_nm")
                    pos += 2
                elif comp == "Welford":
                    cv, mv, qv = st.targets[pos], st.targets[pos + 1], st.targets[pos + 2]
                    lines.append(f"{u_ind}_{tag}_nc = {cv}[_rm] + 1.0")
                    lines.append(f"{u_ind}_{tag}_d1 = _{tag}_v - {mv}[_rm]")
                    lines.append(f"{u_ind}_{tag}_nmu = {mv}[_rm] + _{tag}_d1 / _{tag}_nc")
                    lines.append(f"{u_ind}{qv}[_rm] = {qv}[_rm] + _{tag}_d1 * (_{tag}_v - _{tag}_nmu)")
                    lines.append(f"{u_ind}{mv}[_rm] = _{tag}_nmu")
                    lines.append(f"{u_ind}{cv}[_rm] = _{tag}_nc")
                    pos += 3
        elif isinstance(st, LetStmt):
            tgt = st.targets[0]
            lines.append(f"    {tgt} = cute.make_rmem_tensor(_row_state_layout, cutlass.Float32)")
            lines.append(f"    for _rm in range(tidx, {bm}, {threads}):")
            lines.append("        _gm = _tile_m0 + _rm")
            lines.append(f"        if _gm < {par_m.bound}:")
            r_vm = {**scalar_vm, par_m.var: "_gm", **{rn: f"{rb}[_rm]" for rn, rb in row_state_bufs.items()}}
            r_em = _CuteExprEmitter(tp, r_vm, extra_lines=lines, indent="            ")
            vc = r_em.emit(st.rhs)
            lines.append(f"            {tgt}[_rm] = cutlass.Float32({vc})")
            row_state_bufs[tgt] = tgt
        elif isinstance(st, StoreStmt):
            out_p = tp.output_map[st.target]
            lines.append(f"    for _rm in range(tidx, {bm}, {threads}):")
            lines.append("        _gm = _tile_m0 + _rm")
            lines.append(f"        if _gm < {par_m.bound}:")
            r_vm = {**scalar_vm, par_m.var: "_gm", **{rn: f"{rb}[_rm]" for rn, rb in row_state_bufs.items()}}
            r_em = _CuteExprEmitter(tp, r_vm, extra_lines=lines, indent="            ")
            icodes = [r_em.emit(ix) for ix in st.indices]
            vc = r_em.emit(st.rhs)
            sv = _emit_cute_store_cast(vc, out_p)
            if st.is_atomic:
                flat_off = _emit_flat_idx_expr(out_p.shape, icodes)
                lines.append(f"            cute.arch.atomic_add({st.target}_t, {flat_off}, {sv})")
            else:
                lines.append(f"            {st.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv}")
        elif isinstance(st, ParStmt):
            p_contracts = find_contracts_in_stmt(st)
            tag = f"p{s_idx}"
            lines.append(f"    for _{tag}_n0 in range(0, {st.bound}, {bn}):")
            c_map = _emit_tile_contracts(p_contracts, st.var, st.bound, st.body, tag, "        ") if p_contracts else {}
            lines.append(f"        for _pl in range(tidx, {bm * bn}, {threads}):")
            lines.append(f"            _rm = _pl // {bn}")
            lines.append(f"            _rn = _pl % {bn}")
            lines.append("            _gm = _tile_m0 + _rm")
            lines.append(f"            _gn = _{tag}_n0 + _rn")
            lines.append(f"            if (_gm < {par_m.bound}) and (_gn < {st.bound}):")
            p_ind = "                "
            p_vm = {
                **scalar_vm,
                par_m.var: "_gm",
                st.var: "_gn",
                **{rn: f"{rb}[_rm]" for rn, rb in row_state_bufs.items()},
            }
            p_cmap = {cid: f"{acc_nm}[_rm, _rn]" for cid, acc_nm in c_map.items()}

            class _StreamVecExprEmitter(_CuteExprEmitter):
                def emit(self, e: Expr) -> str:
                    if isinstance(e, IndexExpr) and e.tensor in vec_state_bufs:
                        vbuf, _vdim = vec_state_bufs[e.tensor]
                        non_none = [ix for ix in e.indices if ix is not None]
                        ic = self.emit(non_none[-1]) if non_none else "_rn"
                        return f"{vbuf}[_rm, ({ic}) % {bk}]"
                    return super().emit(e)

            p_em = _StreamVecExprEmitter(tp, p_vm, contract_map=p_cmap, extra_lines=lines, indent=p_ind)

            def _walk_post(stmts: Sequence[Stmt], cur_ind: str) -> None:
                p_em.indent = cur_ind
                for ist in stmts:
                    if isinstance(ist, LetStmt):
                        vc = p_em.emit(ist.rhs)
                        vn = f"_{tag}_l_{ist.targets[0]}"
                        lines.append(f"{cur_ind}{vn} = {vc}")
                        p_em.var_map[ist.targets[0]] = vn
                    elif isinstance(ist, IfStmt):
                        cond_c = p_em.emit(ist.cond)
                        lines.append(f"{cur_ind}if {cond_c}:")
                        sv = dict(p_em.var_map)
                        _walk_post(ist.then_body, cur_ind + "    ")
                        p_em.var_map = sv
                        if ist.else_body:
                            lines.append(f"{cur_ind}else:")
                            sv2 = dict(p_em.var_map)
                            _walk_post(ist.else_body, cur_ind + "    ")
                            p_em.var_map = sv2
                        p_em.indent = cur_ind
                    elif isinstance(ist, StoreStmt):
                        out_p = tp.output_map[ist.target]
                        icodes = [p_em.emit(ix) for ix in ist.indices]
                        vc = p_em.emit(ist.rhs)
                        sv_c = _emit_cute_store_cast(vc, out_p)
                        if ist.is_atomic:
                            flat_off = _emit_flat_idx_expr(out_p.shape, icodes)
                            lines.append(f"{cur_ind}cute.arch.atomic_add({ist.target}_t, {flat_off}, {sv_c})")
                        else:
                            lines.append(f"{cur_ind}{ist.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv_c}")
                    else:
                        raise BeanCompileError(f"CuTe streaming inner par unsupported stmt {type(ist).__name__}")

            _walk_post(st.body, p_ind)
        else:
            raise BeanCompileError(f"CuTe streaming contract-fold unsupported stmt {type(st).__name__}")

    smem_bytes = (bm * bk * stages) * a_bytes + (bn * bk * stages) * b_bytes
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    lines.extend([
        "",
        "",
        "@cute.jit",
        f"def _{kname}_cute_jit({', '.join(j_sig)}, stream=None):",
        f"    _batch = {host_batch}",
        f"    if _batch > 0 and {par_m.bound} > 0:",
        f"        _grid_m = ({par_m.bound} + {bm} - 1) // {bm}",
        f"        _{kname}_cute_kernel({', '.join(pass_names)}).launch(",
        "            grid=(_grid_m, _batch, 1),",
        f"            block=({threads}, 1, 1),",
        f"            smem={smem_bytes},",
        "            stream=stream,",
        "        )",
        "",
        "",
    ])
    lines.extend(_emit_host_launcher(tp, tile_ir, kname, zero_outs, pass_names))
    return "\n".join(lines)


# ============================================================================
# 10. Class 5: FlashAttention (`OnlineSoftmax(D)`) + P1-6 BlockMask Emitter
# ============================================================================

def _is_neg_inf_sentinel(e: Expr) -> bool:
    if isinstance(e, NumLit):
        return float(e.value) <= -1e9
    if isinstance(e, UnaryOp) and e.op == "-" and isinstance(e.arg, NumLit):
        return float(e.arg.value) >= 1e9
    return False


def _expand_fold_lets_expr(e: Expr, env: Dict[str, Expr], depth: int = 0) -> Expr:
    if depth > 8:
        return e
    if isinstance(e, VarRef) and e.name in env:
        return _expand_fold_lets_expr(env[e.name], env, depth + 1)
    if isinstance(e, BinOp):
        return BinOp(e.op, _expand_fold_lets_expr(e.lhs, env, depth + 1), _expand_fold_lets_expr(e.rhs, env, depth + 1))
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, _expand_fold_lets_expr(e.arg, env, depth + 1))
    if isinstance(e, SafeIdxExpr):
        return SafeIdxExpr(e.op, _expand_fold_lets_expr(e.expr, env, depth + 1), e.bound_dim)
    if isinstance(e, IndexExpr):
        return IndexExpr(e.tensor, [None if ix is None else _expand_fold_lets_expr(ix, env, depth + 1) for ix in e.indices])
    if isinstance(e, MaskExpr):
        return MaskExpr(
            _expand_fold_lets_expr(e.cond, env, depth + 1),
            _expand_fold_lets_expr(e.true_val, env, depth + 1),
            _expand_fold_lets_expr(e.false_val, env, depth + 1),
        )
    return e


def _find_index_exprs_for_tensor(e: Optional[Expr], tensor_name: str) -> List[IndexExpr]:
    out: List[IndexExpr] = []
    if e is None:
        return out
    if isinstance(e, IndexExpr):
        if e.tensor == tensor_name:
            out.append(e)
        for ix in e.indices:
            if ix is not None:
                out.extend(_find_index_exprs_for_tensor(ix, tensor_name))
    elif isinstance(e, BinOp):
        out.extend(_find_index_exprs_for_tensor(e.lhs, tensor_name))
        out.extend(_find_index_exprs_for_tensor(e.rhs, tensor_name))
    elif isinstance(e, UnaryOp):
        out.extend(_find_index_exprs_for_tensor(e.arg, tensor_name))
    elif isinstance(e, SafeIdxExpr):
        out.extend(_find_index_exprs_for_tensor(e.expr, tensor_name))
    elif isinstance(e, MaskExpr):
        out.extend(_find_index_exprs_for_tensor(e.cond, tensor_name))
        out.extend(_find_index_exprs_for_tensor(e.true_val, tensor_name))
        out.extend(_find_index_exprs_for_tensor(e.false_val, tensor_name))
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            out.extend(_find_index_exprs_for_tensor(el, tensor_name))
    return out


def _extract_runtime_full_or_guard(cond: Optional[Expr], q_var: str, kv_var: str) -> Optional[Expr]:
    if cond is None:
        return None
    if isinstance(cond, BinOp) and cond.op == "||":
        for branch in (cond.lhs, cond.rhs):
            fvs = _collect_free_vars(branch)
            if q_var not in fvs and kv_var not in fvs:
                return branch
        return _extract_runtime_full_or_guard(cond.lhs, q_var, kv_var) or _extract_runtime_full_or_guard(cond.rhs, q_var, kv_var)
    return None


def _emit_cute_attention(
    tp: TypedProgram,
    tile_ir: TileProgramIR,
    kname: str,
    sched: CuteSchedule,
) -> str:
    zero_outs = _collect_zero_init_outputs(tp, tile_ir)
    k_sig, j_sig, pass_names = _kernel_and_jit_params(tp)
    batch_pars = tile_ir.outer_pars[:-1]
    par_q = tile_ir.outer_pars[-1]
    bm_desc = tile_ir.block_mask

    attn_let, attn_fold, attn_monoid = next(
        (lst, fld, mi) for (lst, fld, mi) in tile_ir.folds if "OnlineSoftmax" in mi.components
    )
    assert attn_monoid.vec_dim is not None
    d_dim = attn_monoid.vec_dim
    m_var, l_var, ovec_var = attn_let.targets[0], attn_let.targets[1], attn_let.targets[2]

    absent_lets: Dict[str, Expr] = {}
    fold_let_env: Dict[str, Expr] = {}
    fold_stmt_idx = tile_ir.body_stmts.index(attn_let)
    for st in tile_ir.body_stmts[:fold_stmt_idx]:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            fold_let_env[st.targets[0]] = st.rhs
    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1:
            fold_let_env[bst.targets[0]] = bst.rhs
            if _expr_contains_absent(bst.rhs, absent_lets):
                absent_lets[bst.targets[0]] = bst.rhs

    whole_act_cond, fold_res_unwrapped = _unwrap_absent_in_fold(attn_fold.result, absent_lets)
    if not isinstance(fold_res_unwrapped, TupleExpr) or len(fold_res_unwrapped.elems) != 2:
        raise BeanCompileError("CuTe attention emitter requires OnlineSoftmax tuple `(lift_lse(score), V[..., :])`")
    score_res_e, v_res_raw = fold_res_unwrapped.elems[0], fold_res_unwrapped.elems[1]
    v_act_cond, v_res_e = _unwrap_absent_in_fold(v_res_raw, absent_lets)
    if not isinstance(v_res_e, IndexExpr) or v_res_e.indices[-1] is not None:
        raise BeanCompileError("CuTe attention emitter requires V slice `V[..., :]` in OnlineSoftmax tuple")
    v_param = tp.input_map[v_res_e.tensor]

    score_act_cond, score_inner = _unwrap_absent_in_fold(score_res_e, absent_lets)
    act_cond = whole_act_cond
    for extra_c in (score_act_cond, v_act_cond):
        if extra_c is not None:
            act_cond = extra_c if act_cond is None else BinOp("&&", act_cond, extra_c)

    sentinel_cond: Optional[Expr] = None
    sentinel_let_unmasked: Dict[str, Expr] = {}
    for bst in attn_fold.body_stmts:
        if isinstance(bst, LetStmt) and len(bst.targets) == 1 and isinstance(bst.rhs, MaskExpr):
            if _is_neg_inf_sentinel(bst.rhs.false_val):
                sentinel_cond = bst.rhs.cond
                sentinel_let_unmasked[bst.targets[0]] = bst.rhs.true_val

    eff_cond = act_cond if act_cond is not None else sentinel_cond
    eff_cond_exp = _expand_fold_lets_expr(eff_cond, fold_let_env) if eff_cond is not None else None
    rt_full_guard = _extract_runtime_full_or_guard(eff_cond_exp, par_q.var, attn_fold.var)

    qk_contract = find_contracts_in_expr(attn_fold)[0]
    cinfo = tp.contracts[qk_contract.node_id]
    q_param = tp.input_map[cinfo.lhs_tensor]
    k_param = tp.input_map[cinfo.rhs_tensor]
    qk_d_dim = cinfo.k_dim
    lo0 = tile_ir.contract_layouts[0]

    bm_tile = max(16, int(sched.block_m))
    bn_tile = max(16, int(sched.block_n))
    bd_tile = max(16, int(sched.block_k))
    if bm_desc is not None and bm_desc.mask_kind == "block_mask_2d" and bm_desc.block_mask_buf is not None:
        if bm_desc.block_mask_q_tile >= 16:
            bm_tile = int(bm_desc.block_mask_q_tile)
        if bm_desc.block_mask_kv_tile >= 16:
            bn_tile = int(bm_desc.block_mask_kv_tile)

    stages = max(1, int(sched.num_stages))
    num_warps = max(1, int(sched.num_warps))
    threads = num_warps * 32
    warp_m, warp_n = _factor_warps_2d(num_warps)
    mma_kind = _select_mma_kind(lo0, sched, bm_tile, bn_tile, bd_tile)
    q_cty = _BEAN_TO_CUTLASS_TY.get(q_param.dtype, "cutlass.Float32")
    k_cty = _BEAN_TO_CUTLASS_TY.get(k_param.dtype, "cutlass.Float32")
    v_cty = _BEAN_TO_CUTLASS_TY.get(v_param.dtype, "cutlass.Float32")

    mkind = bm_desc.mask_kind if bm_desc is not None else "none"
    causal_off = bm_desc.causal_offset_expr if bm_desc is not None else "0"

    lines = _emit_module_header(f"Two-Phase FlashAttention (P1-6 mask_kind={mkind})", tp.program.name, tile_ir)
    lines.extend([
        "@cute.kernel",
        f"def _{kname}_cute_kernel({', '.join(k_sig)}):",
        "    tidx, _, _ = cute.arch.thread_idx()",
        "    pid_m, pid_b, _ = cute.arch.block_idx()",
        "    smem = cutlass.utils.SmemAllocator()",
        f"    _sQ_layout = cute.make_layout(({bm_tile}, {bd_tile}), stride=({bd_tile}, 1))  # bean_buf_len={bm_tile * bd_tile}",
        f"    _sK_layout = cute.make_layout(({bn_tile}, {bd_tile}, {stages}), stride=({bd_tile}, 1, {bn_tile * bd_tile}))  # bean_buf_len={bn_tile * bd_tile * stages}",
        f"    _sV_layout = cute.make_layout(({bn_tile}, {bd_tile}, {stages}), stride=({bd_tile}, 1, {bn_tile * bd_tile}))  # bean_buf_len={bn_tile * bd_tile * stages}",
        f"    _sP_layout = cute.make_layout(({bm_tile}, {bn_tile}), stride=({bn_tile}, 1))  # bean_buf_len={bm_tile * bn_tile}",
        f"    _rO_layout = cute.make_layout(({bm_tile}, {bd_tile}), stride=({bd_tile}, 1))  # bean_buf_len={bm_tile * bd_tile}",
        f"    _rRow_layout = cute.make_layout(({bm_tile},), stride=(1,))  # bean_buf_len={bm_tile}",
        f"    _sQ = smem.allocate_tensor({q_cty}, _sQ_layout, byte_alignment=16)",
        f"    _sK = smem.allocate_tensor({k_cty}, _sK_layout, byte_alignment=16)",
        f"    _sV = smem.allocate_tensor({v_cty}, _sV_layout, byte_alignment=16)",
        "    _rS = cute.make_rmem_tensor(_sP_layout, cutlass.Float32)",
        f"    {m_var} = cute.make_rmem_tensor(_rRow_layout, cutlass.Float32)",
        f"    {l_var} = cute.make_rmem_tensor(_rRow_layout, cutlass.Float32)",
        f"    {ovec_var} = cute.make_rmem_tensor(_rO_layout, cutlass.Float32)",
        f"    {m_var}.fill(-3.4028235e38)",
        f"    {l_var}.fill(0.0)",
        f"    {ovec_var}.fill(0.0)",
    ])

    if mma_kind in ("tc_f16bf16", "tc_f8"):
        lines.append(
            f"    _warp_layout = cute.make_layout(({warp_m}, {warp_n}, 1), stride=(1, {warp_m}, {warp_m * warp_n}))  # bean_buf_len={warp_m * warp_n}"
        )
        if mma_kind == "tc_f16bf16":
            lines.append(f"    _mma_op = cute.nvgpu.warp.MmaF16BF16Op({q_cty}, cutlass.Float32, (16, 8, 16))")
        else:
            lines.append(f"    _mma_op = cute.nvgpu.warp.MmaF8Op({q_cty}, {k_cty}, cutlass.Float32, (16, 8, 32))")
        lines.append("    _tiled_mma = cute.make_tiled_mma(_mma_op, _warp_layout)")

    batch_vm: Dict[str, str] = {}
    if batch_pars:
        lines.append("    _brem = pid_b")
        for bi in range(len(batch_pars) - 1, -1, -1):
            bp = batch_pars[bi]
            if bi == 0:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem)")
            else:
                lines.append(f"    {bp.var} = cutlass.Int32(_brem % cutlass.Int32({bp.bound}))")
                lines.append(f"    _brem = _brem // cutlass.Int32({bp.bound})")
            batch_vm[bp.var] = bp.var

    lines.extend([
        f"    _q_start = pid_m * {bm_tile}",
        f"    _q_end = cute.where(_q_start + {bm_tile} - 1 < {par_q.bound} - 1, _q_start + {bm_tile} - 1, {par_q.bound} - 1)",
    ])

    # Pre-fold scalar lets (independent of q_var) vs q-dependent lets
    pre_scalar_vm = dict(batch_vm)
    pre_q_lets: List[LetStmt] = []
    pre_q_vars: Set[str] = {par_q.var}
    for st in tile_ir.body_stmts[:fold_stmt_idx]:
        if isinstance(st, LetStmt):
            if bool(_collect_free_vars(st.rhs) & pre_q_vars):
                pre_q_lets.append(st)
                pre_q_vars.add(st.targets[0])
            else:
                em = _CuteExprEmitter(tp, pre_scalar_vm, extra_lines=lines, indent="    ")
                vc = em.emit(st.rhs)
                lines.append(f"    {st.targets[0]} = {vc}")
                pre_scalar_vm[st.targets[0]] = st.targets[0]

    # Cooperative load of Q tile into SMEM
    lines.append(f"    for _ql in range(tidx, {bm_tile * bd_tile}, {threads}):")
    lines.append(f"        _qm = _ql // {bd_tile}")
    lines.append(f"        _qd = _ql % {bd_tile}")
    lines.append("        _gq = _q_start + _qm")
    lines.append(f"        _qv = {q_cty}(0.0)")
    lines.append(f"        if (_gq < {par_q.bound}) and (_qd < {qk_d_dim}):")
    q_em = _CuteExprEmitter(tp, {**pre_scalar_vm, par_q.var: "_gq"}, extra_lines=lines, indent="            ")
    for ql in pre_q_lets:
        vc = q_em.emit(ql.rhs)
        lines.append(f"            _ql_{ql.targets[0]} = {vc}")
        q_em.var_map[ql.targets[0]] = f"_ql_{ql.targets[0]}"
    q_idxs = [q_em.emit(ix) for ix in cinfo.lhs_prefix_exprs] + ["_qd"]
    lines.append(f"            _qv = {q_cty}({q_param.name}_t[{_emit_nd_idx_tuple(q_idxs)}])")
    lines.append("        _sQ[_qm, _qd] = _qv")
    lines.append("    cute.arch.sync_threads()")

    def _emit_kv_step(step_ind: str, apply_mask: bool, tag: str) -> None:
        lines.append(f"{step_ind}# KV step ({'Phase-2 masked' if apply_mask else 'Phase-1 mask-free interior'})")
        lines.append(f"{step_ind}_{tag}_stg = (_kv0 // {bn_tile}) % {stages}")
        lines.append(f"{step_ind}for _kl in range(tidx, {bn_tile * bd_tile}, {threads}):")
        lines.append(f"{step_ind}    _kn = _kl // {bd_tile}")
        lines.append(f"{step_ind}    _kd = _kl % {bd_tile}")
        lines.append(f"{step_ind}    _gkv = _kv0 + _kn")
        lines.append(f"{step_ind}    _kv_v = {k_cty}(0.0)")
        lines.append(f"{step_ind}    _vv_v = {v_cty}(0.0)")
        lines.append(f"{step_ind}    if (_gkv < {attn_fold.bound}) and (_kd < {qk_d_dim}):")
        k_em = _CuteExprEmitter(tp, {**pre_scalar_vm, attn_fold.var: "_gkv"}, extra_lines=lines, indent=step_ind + "        ")
        k_idxs = [k_em.emit(ix) for ix in cinfo.rhs_prefix_exprs] + ["_kd"]
        lines.append(f"{step_ind}        _kv_v = {k_cty}({k_param.name}_t[{_emit_nd_idx_tuple(k_idxs)}])")
        lines.append(f"{step_ind}    if (_gkv < {attn_fold.bound}) and (_kd < {d_dim}):")
        v_em = _CuteExprEmitter(tp, {**pre_scalar_vm, attn_fold.var: "_gkv"}, extra_lines=lines, indent=step_ind + "        ")
        v_idxs = [v_em.emit(ix) for ix in v_res_e.indices[:-1] if ix is not None] + ["_kd"]
        lines.append(f"{step_ind}        _vv_v = {v_cty}({v_param.name}_t[{_emit_nd_idx_tuple(v_idxs)}])")
        lines.append(f"{step_ind}    _sK[_kn, _kd, _{tag}_stg] = _kv_v")
        lines.append(f"{step_ind}    _sV[_kn, _kd, _{tag}_stg] = _vv_v")
        lines.append(f"{step_ind}cute.arch.sync_threads()")

        # QK^T dot + OnlineSoftmax update + PV accumulation
        lines.append(f"{step_ind}for _qm in range(tidx, {bm_tile}, {threads}):")
        lines.append(f"{step_ind}    _gq = _q_start + _qm")
        lines.append(f"{step_ind}    if _gq < {par_q.bound}:")
        row_ind = step_ind + "        "
        lines.append(f"{row_ind}_m_ij = cutlass.Float32(-3.4028235e38)")
        lines.append(f"{row_ind}for _kn in range(0, {bn_tile}):")
        lines.append(f"{row_ind}    _gkv = _kv0 + _kn")
        lines.append(f"{row_ind}    _qk = cutlass.Float32(0.0)")
        lines.append(f"{row_ind}    for _kd in range(0, {bd_tile}):")
        lines.append(f"{row_ind}        if _kd < {qk_d_dim}:")
        lines.append(f"{row_ind}            _qk = _qk + cutlass.Float32(_sQ[_qm, _kd]) * cutlass.Float32(_sK[_kn, _kd, _{tag}_stg])")
        f_em = _CuteExprEmitter(
            tp,
            {**pre_scalar_vm, par_q.var: "_gq", attn_fold.var: "_gkv"},
            contract_map={qk_contract.node_id: "_qk"},
            extra_lines=lines,
            indent=row_ind + "    ",
        )
        for ql in pre_q_lets:
            vc = f_em.emit(ql.rhs)
            lines.append(f"{row_ind}    _fpre_{ql.targets[0]} = {vc}")
            f_em.var_map[ql.targets[0]] = f"_fpre_{ql.targets[0]}"
        for bst in attn_fold.body_stmts:
            if isinstance(bst, LetStmt):
                if len(bst.targets) == 1 and bst.targets[0] in absent_lets:
                    continue
                rhs_e = (
                    sentinel_let_unmasked[bst.targets[0]]
                    if (not apply_mask and len(bst.targets) == 1 and bst.targets[0] in sentinel_let_unmasked)
                    else bst.rhs
                )
                vc = f_em.emit(rhs_e)
                lines.append(f"{row_ind}    _f_{bst.targets[0]} = {vc}")
                f_em.var_map[bst.targets[0]] = f"_f_{bst.targets[0]}"
        sc_code = f_em.emit(score_inner)
        if apply_mask:
            if act_cond is not None:
                ac_c = f_em.emit(act_cond)
                lines.append(f"{row_ind}    _valid = (_gkv < {attn_fold.bound}) and ({ac_c})")
            else:
                lines.append(f"{row_ind}    _valid = (_gkv < {attn_fold.bound})")
            lines.append(f"{row_ind}    _sc = cute.where(_valid, cutlass.Float32({sc_code}), cutlass.Float32(-3.4028235e38))")
        else:
            lines.append(f"{row_ind}    _sc = cutlass.Float32({sc_code})")
        lines.append(f"{row_ind}    _rS[_qm, _kn] = _sc")
        lines.append(f"{row_ind}    _m_ij = cute.where(_sc >= _m_ij, _sc, _m_ij)")
        lines.extend([
            f"{row_ind}_m_old = {m_var}[_qm]",
            f"{row_ind}_m_new = cute.where(_m_ij >= _m_old, _m_ij, _m_old)",
            f"{row_ind}_m_safe = cute.where(_m_new <= -3.4e38, cutlass.Float32(0.0), _m_new)",
            f"{row_ind}_alpha = cute.where(_m_old <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_m_old - _m_safe))",
            f"{row_ind}_l_acc = {l_var}[_qm] * _alpha",
            f"{row_ind}for _od in range(0, {bd_tile}):",
            f"{row_ind}    {ovec_var}[_qm, _od] = {ovec_var}[_qm, _od] * _alpha",
            f"{row_ind}for _kn in range(0, {bn_tile}):",
            f"{row_ind}    _sc_k = _rS[_qm, _kn]",
            f"{row_ind}    _p_k = cute.where(_sc_k <= -3.4e38, cutlass.Float32(0.0), cute.math.exp(_sc_k - _m_safe))",
            f"{row_ind}    _l_acc = _l_acc + _p_k",
            f"{row_ind}    for _od in range(0, {bd_tile}):",
            f"{row_ind}        if _od < {d_dim}:",
            f"{row_ind}            {ovec_var}[_qm, _od] = {ovec_var}[_qm, _od] + _p_k * cutlass.Float32(_sV[_kn, _od, _{tag}_stg])",
            f"{row_ind}{m_var}[_qm] = _m_new",
            f"{row_ind}{l_var}[_qm] = _l_acc",
        ])
        lines.append(f"{step_ind}cute.arch.sync_threads()")

    if rt_full_guard is not None:
        rt_em = _CuteExprEmitter(tp, pre_scalar_vm, extra_lines=lines, indent="    ")
        lines.append(f"    _rt_full = ({rt_em.emit(rt_full_guard)})")

    # Optional per-Q-block bounds tightening (`kv_min_buf` / `kv_max_buf`)
    has_kv_bounds = False
    if bm_desc is not None and (bm_desc.kv_min_buf is not None or bm_desc.kv_max_buf is not None) and eff_cond_exp is not None:
        lines.append(f"    _kb_lo = cutlass.Int32({attn_fold.bound})")
        lines.append("    _kb_hi = cutlass.Int32(0)")
        lines.append("    _kb_full_lo = cutlass.Int32(0)")
        lines.append(f"    _kb_full_hi = cutlass.Int32({attn_fold.bound})")
        lines.append(f"    for _qb in range(0, {bm_tile}):")
        lines.append("        _gq_b = _q_start + _qb")
        lines.append(f"        if _gq_b < {par_q.bound}:")
        qb_em = _CuteExprEmitter(tp, {**pre_scalar_vm, par_q.var: "_gq_b"}, extra_lines=lines, indent="            ")
        if bm_desc.kv_min_buf is not None:
            kmin_es = _find_index_exprs_for_tensor(eff_cond_exp, bm_desc.kv_min_buf)
            if kmin_es:
                kc = qb_em.emit(kmin_es[0])
                lines.append(f"            _kmn = cutlass.Int32({kc})")
                lines.append("            _kb_lo = cute.where(_kmn < _kb_lo, _kmn, _kb_lo)")
                lines.append("            _kb_full_lo = cute.where(_kmn > _kb_full_lo, _kmn, _kb_full_lo)")
                has_kv_bounds = True
        if bm_desc.kv_max_buf is not None:
            kmax_es = _find_index_exprs_for_tensor(eff_cond_exp, bm_desc.kv_max_buf)
            if kmax_es:
                kc = qb_em.emit(kmax_es[0])
                lines.append(f"            _kmx = cutlass.Int32({kc})")
                lines.append("            _kb_hi = cute.where(_kmx > _kb_hi, _kmx, _kb_hi)")
                lines.append("            _kb_full_hi = cute.where(_kmx < _kb_full_hi, _kmx, _kb_full_hi)")
                has_kv_bounds = True
        if has_kv_bounds:
            lines.append(f"    _kb_lo = cute.where(_kb_lo < 0, 0, cute.where(_kb_lo > {attn_fold.bound}, {attn_fold.bound}, _kb_lo))")
            lines.append(f"    _kb_hi = cute.where(_kb_hi < 0, 0, cute.where(_kb_hi > {attn_fold.bound}, {attn_fold.bound}, _kb_hi))")

    # P1-6 Two-phase KV loop dispatch driven strictly by `BlockMaskScheduleDescriptor`
    if mkind == "block_mask_2d" and bm_desc is not None and bm_desc.block_mask_buf is not None and eff_cond_exp is not None:
        bm_es = _find_index_exprs_for_tensor(eff_cond_exp, bm_desc.block_mask_buf)
        if bm_es:
            lines.append(f"    _bm_lo = ((_kb_lo // {bn_tile}) * {bn_tile})" if has_kv_bounds else "    _bm_lo = cutlass.Int32(0)")
            lines.append(f"    _bm_hi = _kb_hi" if has_kv_bounds else f"    _bm_hi = cutlass.Int32({attn_fold.bound})")
            lines.append(f"    for _kv0 in range(_bm_lo, _bm_hi, {bn_tile}):")
            bm_em = _CuteExprEmitter(
                tp, {**pre_scalar_vm, par_q.var: "_q_start", attn_fold.var: "_kv0"}, extra_lines=lines, indent="        "
            )
            lines.append(f"        _bm_val = cutlass.Int32({bm_em.emit(bm_es[0])})")
            lines.append("        # 2D block-mask bitmap: 0=skip, 1=partial (masked), 2=full (mask-free interior)")
            lines.append("        if _bm_val != 0:")
            full_cond = f"(_bm_val == 2) and (_kv0 + {bn_tile} <= {attn_fold.bound})"
            if bm_desc.causal:
                c_ok = f"(_kv0 + {bn_tile} - 1 <= _q_start + ({causal_off}))"
                full_cond += f" and ({'_rt_full or ' if rt_full_guard is not None else ''}{c_ok})"
            lines.append(f"            if {full_cond}:")
            _emit_kv_step("                ", apply_mask=False, tag="bm_full")
            lines.append("            else:")
            _emit_kv_step("                ", apply_mask=True, tag="bm_part")
        else:
            lines.append(f"    for _kv0 in range(0, {attn_fold.bound}, {bn_tile}):")
            _emit_kv_step("        ", apply_mask=True, tag="bm_fb")

    elif mkind == "doc_id" and bm_desc is not None and bm_desc.doc_id_buf is not None and eff_cond_exp is not None:
        doc_es = _find_index_exprs_for_tensor(eff_cond_exp, bm_desc.doc_id_buf)
        q_doc_e = next((de for de in doc_es if par_q.var in _collect_free_vars(de)), None)
        k_doc_e = next((de for de in doc_es if attn_fold.var in _collect_free_vars(de)), None)
        if q_doc_e is not None and k_doc_e is not None:
            lines.extend([
                "    _q_doc_min = cutlass.Int32(2147483647)",
                "    _q_doc_max = cutlass.Int32(-2147483648)",
                f"    for _qd_i in range(0, {bm_tile}):",
                "        _gq_d = _q_start + _qd_i",
                f"        if _gq_d < {par_q.bound}:",
            ])
            qd_em = _CuteExprEmitter(tp, {**pre_scalar_vm, par_q.var: "_gq_d"}, extra_lines=lines, indent="            ")
            lines.append(f"            _qdv = cutlass.Int32({qd_em.emit(q_doc_e)})")
            lines.append("            _q_doc_min = cute.where(_qdv < _q_doc_min, _qdv, _q_doc_min)")
            lines.append("            _q_doc_max = cute.where(_qdv > _q_doc_max, _qdv, _q_doc_max)")
            lines.append(f"    for _kv0 in range(0, {attn_fold.bound}, {bn_tile}):")
            lines.append("        _k_doc_min = cutlass.Int32(2147483647)")
            lines.append("        _k_doc_max = cutlass.Int32(-2147483648)")
            lines.append(f"        for _kd_i in range(0, {bn_tile}):")
            lines.append("            _gkv_d = _kv0 + _kd_i")
            lines.append(f"            if _gkv_d < {attn_fold.bound}:")
            kd_em = _CuteExprEmitter(tp, {**pre_scalar_vm, attn_fold.var: "_gkv_d"}, extra_lines=lines, indent="                ")
            lines.append(f"                _kdv = cutlass.Int32({kd_em.emit(k_doc_e)})")
            lines.append("                _k_doc_min = cute.where(_kdv < _k_doc_min, _kdv, _k_doc_min)")
            lines.append("                _k_doc_max = cute.where(_kdv > _k_doc_max, _kdv, _k_doc_max)")
            lines.append("        if (_k_doc_max >= _q_doc_min) and (_k_doc_min <= _q_doc_max):")
            full_doc = (
                f"(_q_doc_min == _q_doc_max) and (_k_doc_min == _k_doc_max) "
                f"and (_q_doc_min == _k_doc_min) and (_kv0 + {bn_tile} <= {attn_fold.bound})"
            )
            if bm_desc.causal:
                full_doc += f" and (_kv0 + {bn_tile} - 1 <= _q_start + ({causal_off}))"
            lines.append(f"            if {full_doc}:")
            _emit_kv_step("                ", apply_mask=False, tag="doc_full")
            lines.append("            else:")
            _emit_kv_step("                ", apply_mask=True, tag="doc_part")
        else:
            lines.append(f"    for _kv0 in range(0, {attn_fold.bound}, {bn_tile}):")
            _emit_kv_step("        ", apply_mask=True, tag="doc_fb")

    elif mkind == "sink_window" and bm_desc is not None and rt_full_guard is None:
        win_s = bm_desc.window_expr
        sink_s = bm_desc.sink_expr
        lines.extend([
            f"    _sink_hi = cute.where(cutlass.Int32({sink_s}) < 0, 0, cute.where(cutlass.Int32({sink_s}) > {attn_fold.bound}, {attn_fold.bound}, cutlass.Int32({sink_s})))",
            f"    _sink_full_end = (_sink_hi // {bn_tile}) * {bn_tile}",
            f"    _sink_blk_end = ((_sink_hi + {bn_tile} - 1) // {bn_tile}) * {bn_tile}",
            f"    _wlo_raw = cute.where(_q_start - ({win_s}) > 0, _q_start - ({win_s}), 0)",
            f"    _win_lo = cute.where((_wlo_raw // {bn_tile}) * {bn_tile} > _sink_blk_end, (_wlo_raw // {bn_tile}) * {bn_tile}, _sink_blk_end)",
            f"    _win_hi = cute.where(_q_end + ({causal_off}) + 1 < {attn_fold.bound}, _q_end + ({causal_off}) + 1, {attn_fold.bound})" if bm_desc.causal else f"    _win_hi = cutlass.Int32({attn_fold.bound})",
            f"    _win_hi_blk = cute.where(((_win_hi + {bn_tile} - 1) // {bn_tile}) * {bn_tile} > _win_lo, ((_win_hi + {bn_tile} - 1) // {bn_tile}) * {bn_tile}, _win_lo)",
            f"    _wfl_raw = cute.where(_q_end - ({win_s}) + 1 > 0, _q_end - ({win_s}) + 1, 0)",
            f"    _win_full_start = cute.where(((_wfl_raw + {bn_tile} - 1) // {bn_tile}) * {bn_tile} > _win_lo, ((_wfl_raw + {bn_tile} - 1) // {bn_tile}) * {bn_tile}, _win_lo)",
            "    _win_full_start = cute.where(_win_full_start < _win_hi_blk, _win_full_start, _win_hi_blk)",
            f"    _wfh_raw = cute.where(_q_start + ({causal_off}) + 1 < {attn_fold.bound}, _q_start + ({causal_off}) + 1, {attn_fold.bound})" if bm_desc.causal else f"    _wfh_raw = cutlass.Int32({attn_fold.bound})",
            f"    _win_full_end = cute.where((_wfh_raw // {bn_tile}) * {bn_tile} > _win_full_start, (_wfh_raw // {bn_tile}) * {bn_tile}, _win_full_start)",
            "    _win_full_end = cute.where(_win_full_end < _win_hi_blk, _win_full_end, _win_hi_blk)",
            f"    for _kv0 in range(0, _sink_full_end, {bn_tile}):",
        ])
        _emit_kv_step("        ", apply_mask=False, tag="sw_sf")
        lines.append(f"    for _kv0 in range(_sink_full_end, _sink_blk_end, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="sw_sb")
        lines.append(f"    for _kv0 in range(_win_lo, _win_full_start, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="sw_wl")
        lines.append(f"    for _kv0 in range(_win_full_start, _win_full_end, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=False, tag="sw_wi")
        lines.append(f"    for _kv0 in range(_win_full_end, _win_hi_blk, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="sw_wr")

    elif mkind == "prefix_lm" and bm_desc is not None:
        pfx_s = bm_desc.prefix_len_expr
        lines.extend([
            f"    _pfx_i = cutlass.Int32({pfx_s})",
            f"    _q_hi = cute.where(_q_end + ({causal_off}) + 1 > _pfx_i, _q_end + ({causal_off}) + 1, _pfx_i)",
            f"    _kv_hi = cute.where(_q_hi < {attn_fold.bound}, _q_hi, {attn_fold.bound})",
            f"    _q_fhi = cute.where(_q_start + ({causal_off}) + 1 > _pfx_i, _q_start + ({causal_off}) + 1, _pfx_i)",
            f"    _full_hi = cute.where(_q_fhi < {attn_fold.bound}, _q_fhi, {attn_fold.bound})",
            f"    _full_end = (_full_hi // {bn_tile}) * {bn_tile}",
            f"    for _kv0 in range(0, _full_end, {bn_tile}):",
        ])
        _emit_kv_step("        ", apply_mask=False, tag="plm_int")
        lines.append(f"    for _kv0 in range(_full_end, _kv_hi, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="plm_bnd")

    elif mkind == "sliding_window" and bm_desc is not None and rt_full_guard is None:
        win_s = bm_desc.window_expr
        lines.extend([
            f"    _wlo_raw = cute.where(_q_start - ({win_s}) > 0, _q_start - ({win_s}), 0)",
            f"    _kv_lo = (_wlo_raw // {bn_tile}) * {bn_tile}",
            f"    _kv_hi = cute.where(_q_end + ({causal_off}) + 1 < {attn_fold.bound}, _q_end + ({causal_off}) + 1, {attn_fold.bound})" if bm_desc.causal else f"    _kv_hi = cutlass.Int32({attn_fold.bound})",
            f"    _kv_hi_blk = cute.where(((_kv_hi + {bn_tile} - 1) // {bn_tile}) * {bn_tile} > _kv_lo, ((_kv_hi + {bn_tile} - 1) // {bn_tile}) * {bn_tile}, _kv_lo)",
            f"    _fl_raw = cute.where(_q_end - ({win_s}) + 1 > 0, _q_end - ({win_s}) + 1, 0)",
            f"    _full_start = cute.where(((_fl_raw + {bn_tile} - 1) // {bn_tile}) * {bn_tile} > _kv_lo, ((_fl_raw + {bn_tile} - 1) // {bn_tile}) * {bn_tile}, _kv_lo)",
            "    _full_start = cute.where(_full_start < _kv_hi_blk, _full_start, _kv_hi_blk)",
            f"    _fh_raw = cute.where(_q_start + ({causal_off}) + 1 < {attn_fold.bound}, _q_start + ({causal_off}) + 1, {attn_fold.bound})" if bm_desc.causal else f"    _fh_raw = cutlass.Int32({attn_fold.bound})",
            f"    _full_end = cute.where((_fh_raw // {bn_tile}) * {bn_tile} > _full_start, (_fh_raw // {bn_tile}) * {bn_tile}, _full_start)",
            "    _full_end = cute.where(_full_end < _kv_hi_blk, _full_end, _kv_hi_blk)",
            f"    for _kv0 in range(_kv_lo, _full_start, {bn_tile}):",
        ])
        _emit_kv_step("        ", apply_mask=True, tag="win_l")
        lines.append(f"    for _kv0 in range(_full_start, _full_end, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=False, tag="win_i")
        lines.append(f"    for _kv0 in range(_full_end, _kv_hi_blk, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="win_r")

    elif mkind == "causal" and bm_desc is not None:
        if rt_full_guard is not None:
            lines.append(f"    _kv_hi = cute.where(_rt_full, cutlass.Int32({attn_fold.bound}), cute.where(_q_end + ({causal_off}) + 1 < {attn_fold.bound}, _q_end + ({causal_off}) + 1, {attn_fold.bound}))")
            lines.append(f"    _full_hi = cute.where(_rt_full, cutlass.Int32({attn_fold.bound}), cute.where(_q_start + ({causal_off}) + 1 < {attn_fold.bound}, _q_start + ({causal_off}) + 1, {attn_fold.bound}))")
        else:
            lines.append(f"    _kv_hi = cute.where(_q_end + ({causal_off}) + 1 < {attn_fold.bound}, _q_end + ({causal_off}) + 1, {attn_fold.bound})")
            lines.append(f"    _full_hi = cute.where(_q_start + ({causal_off}) + 1 < {attn_fold.bound}, _q_start + ({causal_off}) + 1, {attn_fold.bound})")
        lines.extend([
            f"    _full_end = (_full_hi // {bn_tile}) * {bn_tile}",
            "    _kv_hi_safe = cute.where(_kv_hi > _full_end, _kv_hi, _full_end)",
            "    # Phase 1: mask-free causal interior blocks",
            f"    for _kv0 in range(0, _full_end, {bn_tile}):",
        ])
        _emit_kv_step("        ", apply_mask=False, tag="cau_int")
        lines.append("    # Phase 2: masked causal diagonal/boundary blocks")
        lines.append(f"    for _kv0 in range(_full_end, _kv_hi_safe, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="cau_bnd")

    elif mkind == "none":
        lines.append(f"    _full_end = (cutlass.Int32({attn_fold.bound}) // {bn_tile}) * {bn_tile}")
        lines.append(f"    for _kv0 in range(0, _full_end, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=False, tag="full_int")
        lines.append(f"    for _kv0 in range(_full_end, {attn_fold.bound}, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="full_tail")
    else:
        lines.append(f"    for _kv0 in range(0, {attn_fold.bound}, {bn_tile}):")
        _emit_kv_step("        ", apply_mask=True, tag="cust")

    # Post-fold stores with explicit all-masked `0.0` guard (`l_var > 0.0 -> acc / l_var else 0.0`)
    lines.append(f"    for _qm in range(tidx, {bm_tile}, {threads}):")
    lines.append("        _gq = _q_start + _qm")
    lines.append(f"        if _gq < {par_q.bound}:")
    lines.append(f"            _m_row = {m_var}[_qm]")
    lines.append(f"            _l_row = {l_var}[_qm]")
    post_vm = {**pre_scalar_vm, par_q.var: "_gq", m_var: "_m_row", l_var: "_l_row"}
    post_em = _CuteExprEmitter(
        tp, post_vm, safe_div_vars={l_var}, extra_lines=lines, indent="            "
    )
    for ql in pre_q_lets:
        vc = post_em.emit(ql.rhs)
        lines.append(f"            _ppre_{ql.targets[0]} = {vc}")
        post_em.var_map[ql.targets[0]] = f"_ppre_{ql.targets[0]}"

    for st in tile_ir.body_stmts[fold_stmt_idx + 1 :]:
        if isinstance(st, LetStmt):
            vc = post_em.emit(st.rhs)
            lines.append(f"            _post_{st.targets[0]} = {vc}")
            post_em.var_map[st.targets[0]] = f"_post_{st.targets[0]}"
        elif isinstance(st, StoreStmt):
            out_p = tp.output_map[st.target]
            icodes = [post_em.emit(ix) for ix in st.indices]
            vc = post_em.emit(st.rhs)
            sv = _emit_cute_store_cast(vc, out_p)
            lines.append(f"            {st.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv}")
        elif isinstance(st, ParStmt):
            d_var = st.var
            lines.append(f"            for _od in range(0, {st.bound}):")
            d_vm = dict(post_em.var_map)
            d_vm[d_var] = "_od"

            class _AttnOExprEmitter(_CuteExprEmitter):
                def emit(self, e: Expr) -> str:
                    if isinstance(e, IndexExpr) and e.tensor == ovec_var:
                        non_none = [ix for ix in e.indices if ix is not None]
                        ic = self.emit(non_none[-1]) if non_none else "_od"
                        return f"{ovec_var}[_qm, {ic}]"
                    return super().emit(e)

            od_em = _AttnOExprEmitter(
                tp,
                d_vm,
                safe_div_vars={l_var},
                extra_lines=lines,
                indent="                ",
            )
            for ist in st.body:
                if isinstance(ist, LetStmt):
                    vc = od_em.emit(ist.rhs)
                    lines.append(f"                _od_{ist.targets[0]} = {vc}")
                    od_em.var_map[ist.targets[0]] = f"_od_{ist.targets[0]}"
                elif isinstance(ist, StoreStmt):
                    out_p = tp.output_map[ist.target]
                    icodes = [od_em.emit(ix) for ix in ist.indices]
                    vc = od_em.emit(ist.rhs)
                    # Explicit all-masked 0.0 guard
                    guarded = f"cute.where(_l_row > 0.0, cutlass.Float32({vc}), cutlass.Float32(0.0))"
                    sv = _emit_cute_store_cast(guarded, out_p)
                    lines.append(f"                {ist.target}_t[{_emit_nd_idx_tuple(icodes)}] = {sv}")
                else:
                    raise BeanCompileError(f"CuTe attention inner par unsupported stmt {type(ist).__name__}")
        else:
            raise BeanCompileError(f"CuTe attention post-fold unsupported stmt {type(st).__name__}")

    q_b = _BEAN_ELEM_BYTES.get(q_param.dtype, 4)
    k_b = _BEAN_ELEM_BYTES.get(k_param.dtype, 4)
    v_b = _BEAN_ELEM_BYTES.get(v_param.dtype, 4)
    smem_bytes = (bm_tile * bd_tile * q_b) + (bn_tile * bd_tile * stages * (k_b + v_b))
    host_batch = " * ".join(p.bound for p in batch_pars) if batch_pars else "1"
    lines.extend([
        "",
        "",
        "@cute.jit",
        f"def _{kname}_cute_jit({', '.join(j_sig)}, stream=None):",
        f"    _batch = {host_batch}",
        f"    if _batch > 0 and {par_q.bound} > 0:",
        f"        _grid_m = ({par_q.bound} + {bm_tile} - 1) // {bm_tile}",
        f"        _{kname}_cute_kernel({', '.join(pass_names)}).launch(",
        "            grid=(_grid_m, _batch, 1),",
        f"            block=({threads}, 1, 1),",
        f"            smem={smem_bytes},",
        "            stream=stream,",
        "        )",
        "",
        "",
    ])
    lines.extend(_emit_host_launcher(tp, tile_ir, kname, zero_outs, pass_names))
    return "\n".join(lines)


# ============================================================================
# 11. Public Module Emitter & Disk-Cached Loader (NEVER `exec()`!)
# ============================================================================

def _guard_v052_cute_unsupported(tp: TypedProgram) -> None:
    """Fail closed on v0.5.2 sparse/view/sub-K/k_gather contractions not implemented in CuTe DSL."""
    for cid, ci in tp.contracts.items():
        if ci.is_sp24:
            raise BeanCompileError(
                f"CuTe DSL backend does not support 2:4 structured-sparse contraction "
                f"`contract_sp24` (node {cid!r}); use CUDA/CPU backend."
            )
        if ci.has_operand_view:
            feats: List[str] = []
            if ci.lhs_cast_dtype or ci.rhs_cast_dtype:
                feats.append("cast_view")
            if ci.lhs_block_scale or ci.rhs_block_scale:
                feats.append("block_scale")
            if ci.lhs_linear_view is not None or ci.rhs_linear_view is not None:
                feats.append("linear_view")
            raise BeanCompileError(
                f"CuTe DSL backend does not support v0.5.2 contraction operand views "
                f"({', '.join(feats) or 'operand_view'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_sub_k:
            feats = []
            if ci.lhs_slice_range is not None or ci.rhs_slice_range is not None:
                feats.append("slice_range")
            if ci.k_mask_pred is not None:
                feats.append("k_mask")
            raise BeanCompileError(
                f"CuTe DSL backend does not support v0.5.2 sub-K contraction slices/masks "
                f"({', '.join(feats) or 'sub_k'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_k_gather:
            raise BeanCompileError(
                f"CuTe DSL backend does not support v0.5.2 K-axis gather (`k_gather`) "
                f"on node {cid!r}; use CUDA/CPU backend."
            )

    def _scan_expr(e: Optional[Expr]) -> None:
        if e is None:
            return
        if isinstance(e, (ContractSp24Expr, BlockScaleExpr, SliceRange)):
            raise BeanCompileError(
                f"CuTe DSL backend does not support v0.5.2 construct {type(e).__name__} "
                f"in program {tp.program.name!r}; use CUDA/CPU backend."
            )
        if isinstance(e, IndexExpr):
            for ix in e.indices:
                _scan_expr(ix)
        elif isinstance(e, GatherExpr):
            for ix in e.indices:
                _scan_expr(ix)
        elif isinstance(e, UnaryOp):
            _scan_expr(e.arg)
        elif isinstance(e, BitOpExpr):
            for a in e.args:
                _scan_expr(a)
        elif isinstance(e, BinOp):
            _scan_expr(e.lhs)
            _scan_expr(e.rhs)
        elif isinstance(e, MaskExpr):
            _scan_expr(e.cond)
            _scan_expr(e.true_val)
            _scan_expr(e.false_val)
        elif isinstance(e, ClampExpr):
            _scan_expr(e.expr)
            _scan_expr(e.lo)
            _scan_expr(e.hi)
        elif isinstance(e, (ContractExpr, OuterExpr)):
            _scan_expr(e.lhs)
            _scan_expr(e.rhs)
        elif isinstance(e, (SafeIdxExpr, SortExpr)):
            _scan_expr(e.expr)
        elif isinstance(e, RandExpr):
            _scan_expr(e.seed)
            _scan_expr(e.stream)
            _scan_expr(e.step)
        elif isinstance(e, PopOpExpr):
            _scan_expr(e.arg)
        elif isinstance(e, OracleCallExpr):
            _scan_expr(e.arg)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                _scan_expr(el)
        elif isinstance(e, LetExpr):
            for st in e.stmts:
                _scan_expr(st.rhs)
            _scan_expr(e.result)
        elif isinstance(e, TileFoldExpr):
            for st in e.body_stmts:
                _scan_stmt(st)
            _scan_expr(e.result)
        elif isinstance(e, ScanFoldExpr):
            _scan_expr(e.reset_cond)
            for st in e.body_stmts:
                _scan_stmt(st)
            _scan_expr(e.result)

    def _scan_stmt(st: Stmt) -> None:
        if isinstance(st, LetStmt):
            _scan_expr(st.rhs)
        elif isinstance(st, StoreStmt):
            for ix in st.indices:
                _scan_expr(ix)
            _scan_expr(st.rhs)
        elif isinstance(st, (ParStmt, ForStmt)):
            for s in st.body:
                _scan_stmt(s)
        elif isinstance(st, IfStmt):
            _scan_expr(st.cond)
            for s in st.then_body:
                _scan_stmt(s)
            for s in st.else_body:
                _scan_stmt(s)
        elif isinstance(st, WhileTileStmt):
            _scan_expr(st.cond)
            for _, ce in (st.carry_inits or ()):
                _scan_expr(ce)
            for s in st.body:
                _scan_stmt(s)
            for _, ue in (st.carry_updates or ()):
                _scan_expr(ue)

    for st in tp.program.body:
        _scan_stmt(st)


def emit_cute_module(
    tp: TypedProgram,
    kernel_name: Optional[str] = None,
    sched: Optional[Union[CuteSchedule, ScheduleIR, Dict[str, Any]]] = None,
) -> str:
    """Emit a deterministic, syntactically valid `nvidia-cutlass-dsl` Python module
    strictly driven by `TileProgramIR` (`classify_tile_program(tp)`)."""
    _guard_v052_cute_unsupported(tp)
    tile_ir = classify_tile_program(tp)
    kname = _sanitize_ident(kernel_name or tp.program.name)

    if sched is None:
        eff_sched = CuteSchedule(
            dual_contract_fuse=1 if tile_ir.shared_lhs_groups else 0,
        )
    elif isinstance(sched, CuteSchedule):
        eff_sched = sched
    elif isinstance(sched, ScheduleIR):
        eff_sched = CuteSchedule.from_schedule_ir(sched, tile_ir)
    elif isinstance(sched, dict):
        eff_sched = CuteSchedule.from_dict(sched)
    else:
        raise TypeError(f"Unsupported sched type {type(sched).__name__}; expected CuteSchedule, ScheduleIR, or dict")

    if tile_ir.kind == "elementwise":
        return _emit_cute_elementwise(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "row_block":
        return _emit_cute_row_block(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "gemm":
        return _emit_cute_gemm(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "streaming_contract_fold":
        return _emit_cute_streaming_contract_fold(tp, tile_ir, kname, eff_sched)
    if tile_ir.kind == "attention":
        return _emit_cute_attention(tp, tile_ir, kname, eff_sched)
    raise BeanCompileError(f"Unsupported TileClassKind for CuTe DSL emission: {tile_ir.kind!r}")


emit_cute = emit_cute_module


def load_cute_module(
    cute_src: str,
    kernel_name: str = "bean_cute_kernel",
    output_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    *,
    module_name: Optional[str] = None,
) -> Any:
    """Persist `cute_src` to a content-hashed `.py` file on disk and load it via
    `importlib.util.spec_from_file_location` (NEVER `exec()` in memory, because
    `@cute.jit` calls `inspect.getsourcelines()`).

    Raises an actionable `ImportError` if `nvidia-cutlass-dsl` (`cutlass`) is not installed.
    """
    eff_name = _sanitize_ident(module_name or kernel_name)
    digest = hashlib.sha256(cute_src.encode("utf-8")).hexdigest()

    if output_path is not None:
        mod_path = Path(output_path).expanduser().resolve()
        mod_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = mod_path.parent / f".tmp_{os.getpid()}_{digest[:12]}.py"
        tmp_path.write_text(cute_src, encoding="utf-8")
        os.replace(tmp_path, mod_path)
    else:
        base_dir = Path(
            cache_dir
            if cache_dir is not None
            else os.environ.get("BEAN_CUTE_CACHE_DIR", str(Path.home() / ".cache" / "bean" / "cute"))
        ).expanduser().resolve()
        base_dir.mkdir(parents=True, exist_ok=True)
        mod_path = base_dir / f"{eff_name}_{digest[:24]}.py"
        if not mod_path.is_file():
            tmp_path = base_dir / f".tmp_{os.getpid()}_{digest[:12]}.py"
            tmp_path.write_text(cute_src, encoding="utf-8")
            os.replace(tmp_path, mod_path)

    py_mod_name = f"_bean_cute_{eff_name}_{digest[:16]}"
    spec = importlib.util.spec_from_file_location(py_mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise BeanCompileError(f"Failed to construct module spec for CuTe DSL file {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[py_mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except ModuleNotFoundError as exc:
        sys.modules.pop(py_mod_name, None)
        missing = getattr(exc, "name", "") or ""
        if missing == "cutlass" or missing.startswith("cutlass."):
            raise ImportError(f"CuTe DSL runtime not installed ({exc}). {CUTE_INSTALL_HINT}") from exc
        raise
    except Exception:
        sys.modules.pop(py_mod_name, None)
        raise

    setattr(mod, "_bean_cute_path", str(mod_path))
    return mod


# ============================================================================
# 12. Strict Structural + Layout + Lean 4 Verifier (`verify_cute_strict`)
# ============================================================================

def _has_decorator(fn: ast.FunctionDef, attr_name: str) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr == attr_name:
            if isinstance(target.value, ast.Name) and target.value.id in ("cute", "cutlass_cute"):
                return True
            if isinstance(target.value, ast.Attribute) and target.value.attr == "cute":
                return True
    return False


def _stmt_contains_raise(stmts: Sequence[ast.stmt]) -> bool:
    for st in stmts:
        for node in ast.walk(st):
            if isinstance(node, ast.Raise):
                return True
    return False


def _stmt_calls_any_name(stmt: ast.stmt, names: Set[str]) -> bool:
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in names:
                return True
    return False


def _is_i32_limit_expr(node: ast.AST) -> bool:
    ci = _const_int(node)
    if ci == (1 << 31):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        if _const_int(node.left) == 1 and _const_int(node.right) == 31:
            return True
    return False


def _if_enforces_i32_overflow(stmt: ast.If) -> bool:
    if not _stmt_contains_raise(stmt.body):
        return False
    for node in ast.walk(stmt.test):
        if isinstance(node, ast.Compare):
            parts = [node.left, *node.comparators]
            if any(_is_i32_limit_expr(p) for p in parts):
                return True
    return False


def _is_name(node: ast.AST, expected: str) -> bool:
    return isinstance(node, ast.Name) and node.id == expected


def _if_enforces_assume(stmt: ast.If, dim: str, kind: str, const: int) -> bool:
    if not _stmt_contains_raise(stmt.body):
        return False
    for node in ast.walk(stmt.test):
        if kind == "divisible":
            # Match `(dim % const) != 0` or `0 != (dim % const)` or `dim % const`
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                op = node.ops[0]
                lhs, rhs = node.left, node.comparators[0]
                if isinstance(op, (ast.NotEq, ast.Gt)):
                    if isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Mod):
                        if _is_name(lhs.left, dim) and _const_int(lhs.right) == const and _const_int(rhs) == 0:
                            return True
                    if isinstance(op, ast.NotEq) and isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Mod):
                        if _is_name(rhs.left, dim) and _const_int(rhs.right) == const and _const_int(lhs) == 0:
                            return True
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
                if _is_name(node.left, dim) and _const_int(node.right) == const:
                    # Direct truthy check `if dim % const:`
                    if node is stmt.test:
                        return True
        elif kind == "ge":
            # Match `dim < const` or `const > dim` or `not (dim >= const)`
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                op = node.ops[0]
                lhs, rhs = node.left, node.comparators[0]
                if isinstance(op, ast.Lt) and _is_name(lhs, dim) and _const_int(rhs) == const:
                    return True
                if isinstance(op, ast.Gt) and _const_int(lhs) == const and _is_name(rhs, dim):
                    return True
                if isinstance(op, ast.LtE) and _is_name(lhs, dim) and _const_int(rhs) == const - 1:
                    return True
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                inner = node.operand
                if isinstance(inner, ast.Compare) and len(inner.ops) == 1 and len(inner.comparators) == 1:
                    if isinstance(inner.ops[0], ast.GtE) and _is_name(inner.left, dim) and _const_int(inner.comparators[0]) == const:
                        return True
    return False


def verify_cute_strict(
    tile_ir: TileProgramIR,
    cute_src: str,
    run_lean_layout_check: bool = True,
) -> CuteVerificationReport:
    """Strictly verify generated CuTe DSL source against `TileProgramIR`.

    Checks:
      1. Syntactic validity (`ast.parse`).
      2. Required `import cutlass`, `import cutlass.cute as cute`, `@cute.kernel`,
         `@cute.jit`, and `launch_<op>` definitions.
      3. Fail-closed rejection of ANY `ast.Return` node inside ANY `@cute.kernel` body.
      4. Host launcher enforces `1 << 31` 32-bit overflow check AND EVERY
         `tile_ir.assumptions` clause strictly BEFORE calling `@cute.jit`.
      5. Algebraic safety (positivity, injectivity/non-aliasing, `cosize <= buf_len`)
         for EVERY concrete and symbolic `cute.make_layout(...)` descriptor.
      6. Optional Lean 4 `Bean.Verified.CuTeLayout.checkLayoutSafe` check inside a
         temporary directory (clean repo), upgrading `cert_tier` to
         `"structural_dsl_v1+cute_layout_lean_v1"` when Lean verification succeeds.
    """
    errors: List[str] = []
    warnings: List[str] = []

    try:
        tree = ast.parse(cute_src)
    except SyntaxError as exc:
        return CuteVerificationReport(
            passed=False,
            cert_tier="structural_dsl_v1",
            lean_layout_verified=False,
            layouts_checked=(),
            errors=(f"Python syntax error in CuTe DSL source: {exc}",),
            warnings=(),
        )

    # 1. Check cutlass / cutlass.cute imports
    has_import_cutlass = False
    has_import_cute = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "cutlass":
                    has_import_cutlass = True
                if alias.name == "cutlass.cute":
                    has_import_cute = True
        elif isinstance(node, ast.ImportFrom):
            if node.module == "cutlass":
                for alias in node.names:
                    if alias.name == "cute":
                        has_import_cute = True
    if not has_import_cutlass:
        errors.append("Missing required `import cutlass` in CuTe DSL module")
    if not has_import_cute:
        errors.append("Missing required `import cutlass.cute as cute` in CuTe DSL module")

    # 2. Discover @cute.kernel, @cute.jit, and launch_<op> functions
    kernel_fns: List[ast.FunctionDef] = []
    jit_fns: List[ast.FunctionDef] = []
    launch_fns: List[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if _has_decorator(node, "kernel"):
                kernel_fns.append(node)
            if _has_decorator(node, "jit"):
                jit_fns.append(node)
            if node.name.startswith("launch_"):
                launch_fns.append(node)

    if not kernel_fns:
        errors.append("Missing required `@cute.kernel` device function")
    if not jit_fns:
        errors.append("Missing required `@cute.jit` host entrypoint function")
    if not launch_fns:
        errors.append("Missing required `launch_<op>` Python launcher function")

    # 3. Strictly reject ANY `ast.Return` inside ANY `@cute.kernel` body (fail closed!)
    for kfn in kernel_fns:
        for node in ast.walk(kfn):
            if isinstance(node, ast.Return):
                errors.append(
                    f"Mid-kernel `return` statement is forbidden inside @cute.kernel "
                    f"'{kfn.name}' at line {getattr(node, 'lineno', '?')} (use predicated `if` blocks instead)"
                )

    # 4. Verify host launcher guards (`1 << 31` overflow + all `tile_ir.assumptions`) BEFORE calling `@cute.jit`
    jit_names = {jf.name for jf in jit_fns}
    if launch_fns:
        lfn = launch_fns[0]
        pre_jit_stmts: List[ast.stmt] = []
        for st in lfn.body:
            if _stmt_calls_any_name(st, jit_names):
                break
            pre_jit_stmts.append(st)

        pre_ifs: List[ast.If] = []
        for st in pre_jit_stmts:
            for sub in ast.walk(st):
                if isinstance(sub, ast.If):
                    pre_ifs.append(sub)

        if not any(_if_enforces_i32_overflow(if_st) for if_st in pre_ifs):
            errors.append(
                f"Host launcher '{lfn.name}' missing required 32-bit index overflow guard "
                f"(`>= (1 << 31)` raising ValueError) before invoking @cute.jit"
            )

        for clause in tile_ir.assumptions:
            parsed = normalize_assumption_clause(clause)
            if parsed is None:
                continue
            a_dim, a_kind, a_const = parsed
            if not any(_if_enforces_assume(if_st, a_dim, a_kind, a_const) for if_st in pre_ifs):
                desc = f"{a_dim} % {a_const} == 0" if a_kind == "divisible" else f"{a_dim} >= {a_const}"
                errors.append(
                    f"Host launcher '{lfn.name}' missing required `assume` runtime guard for `{desc}` before @cute.jit"
                )

    # 5. Extract and algebraically verify every `cute.make_layout(...)` descriptor
    concrete_layouts, sym_errors = extract_cute_layouts(cute_src, tree=tree)
    errors.extend(sym_errors)
    for spec in concrete_layouts:
        ok_spec, err_spec = check_layout_spec_safe(spec)
        if not ok_spec:
            errors.append(err_spec)

    if not concrete_layouts:
        warnings.append("No concrete `cute.make_layout(...)` tuples extracted from CuTe DSL source")

    # 6. Optional Lean 4 `Bean.Verified.CuTeLayout.checkLayoutSafe` check
    lean_verified = False
    cert_tier = "structural_dsl_v1"
    if run_lean_layout_check and not errors and concrete_layouts:
        lean_ok, lean_err, lean_warn = _verify_layouts_with_lean(concrete_layouts)
        if lean_err is not None:
            errors.append(lean_err)
        elif lean_ok:
            lean_verified = True
            cert_tier = "structural_dsl_v1+cute_layout_lean_v1"
        elif lean_warn is not None:
            warnings.append(lean_warn)

    return CuteVerificationReport(
        passed=(len(errors) == 0),
        cert_tier=cert_tier,
        lean_layout_verified=lean_verified,
        layouts_checked=concrete_layouts,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


__all__ = [
    "CUTE_INSTALL_HINT",
    "CuteLayoutSpec",
    "CuteSchedule",
    "CuteVerificationReport",
    "check_layout_injective",
    "check_layout_spec_safe",
    "compute_layout_cosize",
    "compute_layout_size",
    "emit_cute",
    "emit_cute_module",
    "extract_cute_layouts",
    "load_cute_module",
    "verify_cute_strict",
]
