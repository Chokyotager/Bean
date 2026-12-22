"""Bean v0.5.0 Milestone P0 Comprehensive Verification & Differential Test Suite.

Covers all four P0 foundations with positive differential checks (FP64 interpreter / CPU /
CUDA / PyTorch / Triton / MegaGraph), PTXAS spill & SMEM audits, Compute Sanitizer checks,
and adversarial Lean 4 `strict_v1` negative regressions:

  - P0-1: Shared AST Tile-Classification IR (`src/bean_tile_ir.py`) & Triton delegation.
  - P0-2: `assume` contracts (AST/.gbean/interpreter/CPU/CUDA/PyTorch/Triton/bundle/MegaGraph),
          `.gbean v2` FP4 opcodes (MXFP4 & NVFP4 round-trip & differential), and
          divisibility-aware tail-predicated `cp.async` (`f32`, `bf16`, `f16`, `f8e4m3`, `f8e5m2`, `i8`).
  - P0-3: Sub-warp (`{4, 8, 16, 32}`) butterfly reductions across 1D/2D/3D `outer_pars`
          (`Sum`, `Welford`, `OnlineLSE`, odd row counts, `strict_v1`, Compute Sanitizer),
          Pattern-4 `D=16` `tc_mma` `q_resident="reg"`, `load_cache_hint` (`cg`/`cs`),
          and `packed_half_alu` (`__hfma2`/`__hadd2` + fail-closed `strict_v1`).
  - P0-4: Multi-contract sequential shared-SMEM reuse (`add2_dx`/`add3_dx` at `stages=2,3`
          within `<= 49152 B` standalone & in `MegaGraph` + inter-contract barrier negative check),
          and shared-`A` fused dual-contract lowering (`bf16` `m16n8k16` & `f8e4m3` `m16n8k32`
          SwiGLU + swapped-accumulator negative check + GQA `Nq != Nkv` sequential fallback).
"""

from __future__ import annotations

import copy
import ctypes as ct
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runtime")]

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

from bean_ast import BeanCompileError, parse_bean_file, parse_bean_source
from bean_bundle import ParetoArchive, build_pareto_variant, export_cuh_bundle
from bean_emit import emit_cpu, emit_cuda
from bean_emit_pytorch import emit_pytorch
from bean_emit_triton import emit_triton
from bean_gbean import GBeanFile, format_bean, format_gbean_file, parse_gbean_source
from bean_gbean_v2 import LOW_PREC_DTYPES_V2, _ISA_SPECS_LIST
from bean_interp import (
    bf16_u16_to_f32,
    f16_u16_to_f32,
    f32_to_bf16_u16,
    f32_to_f16_u16,
    f32_to_f8e4m3_u8,
    f32_to_f8e5m2_u8,
    f8e4m3_u8_to_f32,
    f8e5m2_u8_to_f32,
    interpret_bean,
    interpret_bean_safe,
)
from bean_kir import KAsyncCopyG2S, KBlockReduce, KCtaBarrier, KTcMmaGrid, KWarpReduce
from bean_lower import lower_typed_program
from bean_mega_emit import emit_mega_cuda
from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaNode
from bean_mega_verify import verify_mega_end_to_end_strict
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_sched_ir import ScheduleIR
from bean_tile_ir import (
    classify_tile_program,
    schedule_ir_to_tile_config,
    tile_config_to_schedule_ir,
)
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict


# ---------------------------------------------------------------------------
# Environment / toolchain capability helpers
# ---------------------------------------------------------------------------

def _has_gxx() -> bool:
    return shutil.which("g++") is not None


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_sanitizer() -> bool:
    return shutil.which("compute-sanitizer") is not None


def _cuda_arch_sm() -> Optional[int]:
    """Return physical GPU SM version (e.g. 86 for RTX 3090) if CUDA runtime is usable."""
    if not _has_nvcc():
        return None
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return None
    if torch is not None:
        try:
            if torch.cuda.is_available():
                cc = torch.cuda.get_device_capability(0)
                return cc[0] * 10 + cc[1]
        except Exception:
            return None
    return None


def _has_ampere_plus_gpu() -> bool:
    sm = _cuda_arch_sm()
    return sm is not None and sm >= 80


def _nvcc_supports_arch(arch: str) -> bool:
    if not _has_nvcc():
        return False
    with tempfile.TemporaryDirectory() as td:
        cu = Path(td) / "probe.cu"
        cu.write_text("__global__ void p() {}\n", encoding="utf-8")
        r = subprocess.run(
            ["nvcc", "-cubin", f"-arch={arch}", str(cu), "-o", str(Path(td) / "p.cubin")],
            capture_output=True,
            text=True,
        )
        return r.returncode == 0


def _lower_with_overrides(
    src: str,
    target: str,
    overrides: Dict[str, Any],
    *,
    mega_envelope: Optional[MegaEnvelope] = None,
):
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target=target)
    q_dict = schema.unpack(schema.default_vector())
    for k, v in overrides.items():
        matched = False
        for sk in list(q_dict.keys()):
            if sk == k or sk.endswith("." + k):
                q_dict[sk] = v
                matched = True
        if not matched:
            raise AssertionError(f"Knob {k!r} not found in schema keys {list(q_dict.keys())}")
    q_vec = schema.pack(q_dict)
    km = lower_typed_program(tp, target, q_dict, q_vec, mega_envelope=mega_envelope)
    return prog, tp, schema, q_dict, km


def _compile_cuda_ptxas(code: str, arch: str = "sm_86") -> Tuple[int, int, str]:
    """Compile CUDA source to cubin via nvcc -Xptxas=-v and return (spill_stores, spill_loads, stderr)."""
    with tempfile.TemporaryDirectory() as td:
        cu = Path(td) / "k.cu"
        cubin = Path(td) / "k.cubin"
        cu.write_text(code, encoding="utf-8")
        res = subprocess.run(
            ["nvcc", "-cubin", f"-arch={arch}", "-Xptxas=-v", str(cu), "-o", str(cubin)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"nvcc compile failed for {arch}:\n{res.stderr}\n{res.stdout}")
        m = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", res.stderr)
        ss = int(m.group(1)) if m else 0
        sl = int(m.group(2)) if m else 0
        return ss, sl, res.stderr


def _c_elem_type(dt: str) -> str:
    return {
        "f32": "float",
        "bf16": "unsigned short",
        "f16": "unsigned short",
        "f8e4m3": "unsigned char",
        "f8e5m2": "unsigned char",
        "i8": "signed char",
        "u8": "unsigned char",
        "i32": "int",
        "u32": "unsigned int",
    }[dt]


def _encode_to_bytes(vals: Sequence[float], dt: str) -> bytes:
    import struct

    if dt == "f32":
        return struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])
    if dt == "bf16":
        return struct.pack(f"<{len(vals)}H", *[f32_to_bf16_u16(float(v)) for v in vals])
    if dt == "f16":
        return struct.pack(f"<{len(vals)}H", *[f32_to_f16_u16(float(v)) for v in vals])
    if dt == "f8e4m3":
        return bytes(f32_to_f8e4m3_u8(float(v)) for v in vals)
    if dt == "f8e5m2":
        return bytes(f32_to_f8e5m2_u8(float(v)) for v in vals)
    if dt == "i8":
        return struct.pack(f"<{len(vals)}b", *[max(-128, min(127, int(round(v)))) for v in vals])
    if dt == "i32":
        return struct.pack(f"<{len(vals)}i", *[int(v) for v in vals])
    raise ValueError(f"Unsupported dt={dt}")


def _decode_from_bytes(buf: bytes, dt: str) -> List[float]:
    import struct

    if dt == "f32":
        n = len(buf) // 4
        return list(struct.unpack(f"<{n}f", buf))
    if dt == "bf16":
        n = len(buf) // 2
        return [bf16_u16_to_f32(x) for x in struct.unpack(f"<{n}H", buf)]
    if dt == "f16":
        n = len(buf) // 2
        return [f16_u16_to_f32(x) for x in struct.unpack(f"<{n}H", buf)]
    if dt == "f8e4m3":
        return [f8e4m3_u8_to_f32(b) for b in buf]
    if dt == "f8e5m2":
        return [f8e5m2_u8_to_f32(b) for b in buf]
    if dt == "i8":
        return [float(x) for x in struct.unpack(f"<{len(buf)}b", buf)]
    if dt == "i32":
        n = len(buf) // 4
        return [float(x) for x in struct.unpack(f"<{n}i", buf)]
    raise ValueError(f"Unsupported dt={dt}")


def _quant_roundtrip(vals: Sequence[float], dt: str) -> List[float]:
    return _decode_from_bytes(_encode_to_bytes(vals, dt), dt)


def _eval_grid_expr(expr: str, dims: Dict[str, int]) -> int:
    """Evaluate a Bean launch grid expression safely using integer floor division."""
    py_expr = expr.replace("/", "//")
    return max(1, int(eval(py_expr, {"__builtins__": {}}, dict(dims))))


def _run_cuda_kernel_host(
    tp,
    km,
    cuda_code: str,
    inputs_f: Dict[str, List[float]],
    dims: Dict[str, int],
    *,
    arch: Optional[str] = None,
    sanitizer_tool: Optional[str] = None,
) -> Dict[str, List[float]]:
    """Compile and run an emitted standalone CUDA kernel via nvcc + standalone host binary."""
    sm = _cuda_arch_sm()
    if arch is None:
        arch = f"sm_{sm or 86}"
    kname = km.name
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        in_files: Dict[str, Path] = {}
        out_files: Dict[str, Path] = {}
        for p in tp.program.inputs:
            raw = _encode_to_bytes(inputs_f[p.name], p.dtype)
            fp = td / f"in_{p.name}.bin"
            fp.write_bytes(raw)
            in_files[p.name] = fp
        for p in tp.program.outputs:
            n_el = 1
            for d in p.shape:
                n_el *= dims[d]
            out_files[p.name] = td / f"out_{p.name}.bin"
            # Pre-seed outputs with deterministic sentinel 0x00 (or 0 for accumulators)
            out_files[p.name].write_bytes(b"\x00" * (n_el * len(_encode_to_bytes([0.0], p.dtype))))

        gx = _eval_grid_expr(km.launch.grid_expr[0], dims)
        gy = _eval_grid_expr(km.launch.grid_expr[1], dims)
        gz = _eval_grid_expr(km.launch.grid_expr[2], dims)
        bx, by, bz = km.launch.block_dims
        smem = int(km.launch.dynamic_smem_bytes)

        harness_lines = [
            "#include <cuda_runtime.h>",
            "#include <cstdio>",
            "#include <cstdlib>",
            "#include <vector>",
            "",
            cuda_code,
            "",
            "static void check_cuda(cudaError_t e, const char* msg) {",
            "  if (e != cudaSuccess) {",
            "    std::fprintf(stderr, \"CUDA error at %s: %s\\n\", msg, cudaGetErrorString(e));",
            "    std::exit(2);",
            "  }",
            "}",
            "int main() {",
        ]
        # Allocate and load inputs
        call_args: List[str] = []
        for p in tp.program.inputs:
            cty = _c_elem_type(p.dtype)
            nbytes = in_files[p.name].stat().st_size
            harness_lines += [
                f"  {cty}* d_{p.name} = nullptr;",
                f"  check_cuda(cudaMalloc(&d_{p.name}, {max(16, nbytes)}), \"malloc {p.name}\");",
                "  {",
                f"    std::vector<unsigned char> h({nbytes});",
                f"    FILE* f = std::fopen(\"{in_files[p.name]}\", \"rb\");",
                f"    if (!f || std::fread(h.data(), 1, {nbytes}, f) != {nbytes}) return 3;",
                "    std::fclose(f);",
                f"    check_cuda(cudaMemcpy(d_{p.name}, h.data(), {nbytes}, cudaMemcpyHostToDevice), \"h2d {p.name}\");",
                "  }",
            ]
            call_args.append(f"d_{p.name}")
        for p in tp.program.outputs:
            cty = _c_elem_type(p.dtype)
            nbytes = out_files[p.name].stat().st_size
            harness_lines += [
                f"  {cty}* d_{p.name} = nullptr;",
                f"  check_cuda(cudaMalloc(&d_{p.name}, {max(16, nbytes)}), \"malloc {p.name}\");",
                f"  check_cuda(cudaMemset(d_{p.name}, 0, {max(16, nbytes)}), \"memset {p.name}\");",
            ]
            call_args.append(f"d_{p.name}")
        for d in km.dim_args:
            call_args.append(str(int(dims[d])))

        if smem > 48 * 1024:
            harness_lines.append(
                f"  check_cuda(cudaFuncSetAttribute({kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem}), \"set_smem\");"
            )
        harness_lines += [
            f"  dim3 grid({gx}, {gy}, {gz});",
            f"  dim3 block({bx}, {by}, {bz});",
            f"  {kname}<<<grid, block, {smem}>>>({', '.join(call_args)});",
            "  check_cuda(cudaGetLastError(), \"launch\");",
            "  check_cuda(cudaDeviceSynchronize(), \"sync\");",
        ]
        for p in tp.program.outputs:
            nbytes = out_files[p.name].stat().st_size
            harness_lines += [
                "  {",
                f"    std::vector<unsigned char> h({nbytes});",
                f"    check_cuda(cudaMemcpy(h.data(), d_{p.name}, {nbytes}, cudaMemcpyDeviceToHost), \"d2h {p.name}\");",
                f"    FILE* f = std::fopen(\"{out_files[p.name]}\", \"wb\");",
                f"    if (!f || std::fwrite(h.data(), 1, {nbytes}, f) != {nbytes}) return 4;",
                "    std::fclose(f);",
                "  }",
            ]
        harness_lines += [
            "  return 0;",
            "}",
        ]
        cu_path = td / "run.cu"
        exe_path = td / "run_bin"
        cu_path.write_text("\n".join(harness_lines), encoding="utf-8")
        c_res = subprocess.run(
            ["nvcc", "-O2", f"-arch={arch}", str(cu_path), "-o", str(exe_path)],
            capture_output=True,
            text=True,
        )
        if c_res.returncode != 0:
            raise AssertionError(f"nvcc harness compile failed:\n{c_res.stderr}\n{c_res.stdout}")
        cmd = [str(exe_path)]
        if sanitizer_tool is not None:
            cmd = ["compute-sanitizer", "--tool", sanitizer_tool, "--error-exitcode", "99", str(exe_path)]
        r_res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r_res.returncode != 0:
            raise AssertionError(
                f"GPU run failed (rc={r_res.returncode}, sanitizer={sanitizer_tool}):\n"
                f"STDOUT:\n{r_res.stdout}\nSTDERR:\n{r_res.stderr}"
            )
        if sanitizer_tool is not None:
            combined = r_res.stdout + "\n" + r_res.stderr
            ok_san = (
                "ERROR SUMMARY: 0 errors" in combined
                or "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in combined
            )
            if not ok_san:
                raise AssertionError(f"Compute Sanitizer ({sanitizer_tool}) reported issues:\n{combined}")
        out_res: Dict[str, List[float]] = {}
        for p in tp.program.outputs:
            out_res[p.name] = _decode_from_bytes(out_files[p.name].read_bytes(), p.dtype)
        return out_res


def _det_values(n: int, seed: int = 1, scale: float = 0.5) -> List[float]:
    """Deterministic pseudo-random float list (pure Python, zero numpy/torch dependency)."""
    x = seed & 0xFFFFFFFF
    out: List[float] = []
    for _ in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        u = ((x >> 8) / float(1 << 24)) * 2.0 - 1.0
        out.append(u * scale)
    return out


def _max_abs_err(a: Sequence[float], b: Sequence[float]) -> float:
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def _walk_kstmts(stmts) -> List[Any]:
    out: List[Any] = []
    for st in stmts:
        out.append(st)
        for attr in ("body", "then_body", "else_body"):
            sub = getattr(st, attr, None)
            if sub:
                out.extend(_walk_kstmts(sub))
    return out


# ===========================================================================
# P0-1: Shared AST Tile-Classification IR (`src/bean_tile_ir.py`)
# ===========================================================================

class TestP01SharedTileIR(unittest.TestCase):
    def test_pure_stdlib_import(self):
        """`bean_tile_ir` must import cleanly with zero third-party packages."""
        code = (
            "import sys; sys.path.insert(0, %r); "
            "sys.modules['torch'] = None; sys.modules['numpy'] = None; "
            "import bean_tile_ir; "
            "assert hasattr(bean_tile_ir, 'classify_tile_program')"
        ) % str(ROOT / "src")
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"Pure-stdlib import failed:\n{r.stderr}")

    def test_classify_all_five_tile_kinds_and_contract_layouts(self):
        cases = [
            (
                "elementwise",
                "bean ew(X: f32[N], Y: f32[N]) -> (Z: f32[N]) assume N % 4 == 0 { par i in 0..N { Z[i] := X[i] + Y[i] } }",
            ),
            (
                "row_block",
                "bean rb(X: f32[R, C]) -> (Y: f32[R]) { par r in 0..R { let s = tile_fold c in 0..C using Sum { X[r, c] } Y[r] := s } }",
            ),
            (
                "gemm",
                "bean swiglu(X: bf16[M, K], Wg: bf16[N, K], Wu: bf16[N, K]) -> (Y: bf16[M, N]) assume K % 8 == 0 {"
                "  par m in 0..M { par n in 0..N {"
                "    let g = contract(X[m, :], Wg[n, :])"
                "    let u = contract(X[m, :], Wu[n, :])"
                "    Y[m, n] := (g / (1.0 + exp(-g))) * u"
                "  } }"
                "}",
            ),
            (
                "streaming_contract_fold",
                "bean flce(H: bf16[B, D], W: bf16[V, D]) -> (LSE: f32[B]) {"
                "  par b in 0..B {"
                "    let (m, l) = tile_fold v in 0..V using OnlineLSE { lift_lse(contract(H[b, :], W[v, :])) }"
                "    LSE[b] := m + log(l)"
                "  }"
                "}",
            ),
            (
                "attention",
                "bean att(Q: bf16[B, H, N, D], K: bf16[B, H, M, D], V: bf16[B, H, M, D]) -> (O: bf16[B, H, N, D]) {"
                "  par b in 0..B { par h in 0..H { par q in 0..N {"
                "    let (m, l, out) = tile_fold k in 0..M using OnlineSoftmax(D) {"
                "      let sc = contract(Q[b, h, q, :], K[b, h, k, :]) * 0.125"
                "      (lift_lse(sc), V[b, h, k, :])"
                "    }"
                "    par d in 0..D { O[b, h, q, d] := out[d] }"
                "  } } }"
                "}",
            ),
        ]
        for expected_kind, src in cases:
            tp = typecheck_program(parse_bean_source(src))
            tir = classify_tile_program(tp)
            self.assertEqual(tir.kind, expected_kind, f"Wrong kind for {tp.program.name}")
            if expected_kind == "gemm":
                self.assertEqual(len(tir.contracts), 2)
                self.assertEqual(len(tir.contract_layouts), 2)
                self.assertTrue(all(lay.layout == "NT" for lay in tir.contract_layouts))
                # Shared-A equivalence group: both contracts share X[m, :]
                self.assertTrue(any(len(g) == 2 for g in tir.shared_lhs_groups))
                self.assertEqual(len(tir.assumptions), 1)
                self.assertEqual((tir.assumptions[0].dim, tir.assumptions[0].op, tir.assumptions[0].value), ("K", "mod", 8))

        # Test NN, TN, TT layout classification explicitly
        for layout_code, lhs_s, rhs_s, shapes in [
            ("NN", "A[m, :]", "B[:, n]", "A: bf16[M, K], B: bf16[K, N]"),
            ("NT", "A[m, :]", "B[n, :]", "A: bf16[M, K], B: bf16[N, K]"),
            ("TN", "A[:, m]", "B[:, n]", "A: bf16[K, M], B: bf16[K, N]"),
            ("TT", "A[:, m]", "B[n, :]", "A: bf16[K, M], B: bf16[N, K]"),
        ]:
            src = f"bean g_{layout_code}({shapes}) -> (C: bf16[M, N]) {{ par m in 0..M {{ par n in 0..N {{ C[m, n] := contract({lhs_s}, {rhs_s}) }} }} }}"
            tir = classify_tile_program(typecheck_program(parse_bean_source(src)))
            self.assertEqual(tir.kind, "gemm")
            self.assertEqual(tir.contract_layouts[0].layout, layout_code)

    def test_schedule_ir_bridge_and_triton_examples_parity(self):
        """Bidirectional ScheduleIR <-> TileProgramIR bridge & Triton emission across examples/*.bean."""
        src = (
            "bean gemm(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {"
            "  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }"
            "}"
        )
        tp = typecheck_program(parse_bean_source(src))
        tir = classify_tile_program(tp)
        sir = ScheduleIR.from_legacy_schedule(
            tp, "cuda", derive_schedule_schema(tp, "cuda").unpack(derive_schedule_schema(tp, "cuda").default_vector())
        )
        cfg = schedule_ir_to_tile_config(sir, tir)
        self.assertIn("block_m", cfg)
        sir2 = tile_config_to_schedule_ir(cfg, tir, target="triton")
        self.assertEqual(sir2.tiling.BM, cfg["block_m"])

        # All parallel examples must classify cleanly and emit valid Python/Triton source
        ex_dir = ROOT / "examples"
        checked = 0
        for p in sorted(ex_dir.glob("*.bean")):
            prog = parse_bean_file(str(p))
            tp_ex = typecheck_program(prog)
            if prog.states or prog.oracles:
                continue
            tir_ex = classify_tile_program(tp_ex)
            self.assertIn(tir_ex.kind, ("elementwise", "row_block", "gemm", "streaming_contract_fold", "attention"))
            try:
                triton_src = emit_triton(tp_ex, f"tr_{prog.name}")
                compile(triton_src, f"tr_{prog.name}.py", "exec")
                checked += 1
            except BeanCompileError:
                pass
        self.assertGreaterEqual(checked, 6, "Expected >= 6 examples/*.bean to emit valid Triton code via bean_tile_ir")


# ===========================================================================
# P0-2: `assume`, `.gbean v2` FP4 Opcodes, Tail-Predicated `cp.async`
# ===========================================================================

class TestP02AssumeFp4AndTailAsync(unittest.TestCase):
    def test_assume_roundtrip_and_runtime_enforcement_all_backends(self):
        src = (
            "bean asum_gemm(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) "
            "assume K % 128 == 0, M >= 4 {\n"
            "  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }\n"
            "}\n"
        )
        prog = parse_bean_source(src)
        self.assertEqual(len(prog.assumptions), 2)
        self.assertEqual((prog.assumptions[0].dim, prog.assumptions[0].op, prog.assumptions[0].value), ("K", "mod", 128))
        self.assertEqual((prog.assumptions[1].dim, prog.assumptions[1].op, prog.assumptions[1].value), ("M", "ge", 4))

        # .bean format round-trip
        fmt = format_bean(prog)
        self.assertIn("assume K % 128 == 0, M >= 4", fmt)
        prog2 = parse_bean_source(fmt)
        self.assertEqual(prog2.assumptions, prog.assumptions)

        # .gbean v2 round-trip
        gb = GBeanFile.from_program_v2(prog)
        gb_text = format_gbean_file(gb)
        self.assertIn("assume K % 128 == 0, M >= 4", gb_text)
        gb2 = parse_gbean_source(gb_text)
        self.assertEqual(gb2.program.assumptions, prog.assumptions)

        tp = typecheck_program(prog)
        # Interpreter: valid succeeds, violated raises ValueError in both interpret_bean_safe and interpret_bean
        ok_out = interpret_bean_safe(
            tp,
            {"A": [0.1] * (4 * 128), "B": [0.1] * (4 * 128)},
            {"M": 4, "N": 4, "K": 128},
        )
        self.assertTrue(ok_out.ok, ok_out.detail)
        self.assertEqual(len(ok_out.outputs["C"]), 16)
        with self.assertRaises(ValueError):
            interpret_bean_safe(
                tp,
                {"A": [0.1] * (4 * 130), "B": [0.1] * (4 * 130)},
                {"M": 4, "N": 4, "K": 130},
            )
        with self.assertRaises(ValueError):
            interpret_bean_safe(
                tp,
                {"A": [0.1] * (2 * 128), "B": [0.1] * (4 * 128)},
                {"M": 2, "N": 4, "K": 128},
            )
        with self.assertRaises(ValueError):
            interpret_bean(
                tp,
                {"A": [0.1] * (4 * 130), "B": [0.1] * (4 * 130)},
                {"M": 4, "N": 4, "K": 130},
            )

        # PyTorch emitter: raises ValueError on K=130
        if torch is not None:
            pt_src = emit_pytorch(tp, "pt_asum_gemm")
            ns: Dict[str, Any] = {}
            exec(pt_src, ns)
            fn = ns["pt_asum_gemm"]
            with self.assertRaises(ValueError):
                fn(torch.zeros((4, 130), dtype=torch.bfloat16), torch.zeros((4, 130), dtype=torch.bfloat16))
            with self.assertRaises(ValueError):
                fn(torch.zeros((2, 128), dtype=torch.bfloat16), torch.zeros((4, 128), dtype=torch.bfloat16))
            res_ok = fn(torch.ones((4, 128), dtype=torch.bfloat16), torch.ones((4, 128), dtype=torch.bfloat16))
            self.assertEqual(tuple(res_ok.shape), (4, 4))

        # Triton emitter: contains explicit runtime ValueError assume check
        tr_src = emit_triton(tp, "tr_asum_gemm")
        self.assertIn("(K) % 128 != 0", tr_src)
        self.assertIn("(M) < 4", tr_src)
        self.assertIn("raise ValueError", tr_src)

        # CPU emitter: compiled `_checked` returns -22 on K=130, 0 on K=128
        if _has_gxx():
            schema_c = derive_schedule_schema(tp, "cpu")
            qc = schema_c.default_vector()
            km_c = lower_typed_program(tp, "cpu", schema_c.unpack(qc), qc)
            cpp = emit_cpu(km_c, "asum_gemm")
            self.assertIn("asum_gemm_checked", cpp)
            with tempfile.TemporaryDirectory() as td_s:
                td = Path(td_s)
                (td / "k.cpp").write_text(cpp, encoding="utf-8")
                subprocess.run(
                    ["g++", "-O2", "-shared", "-fPIC", str(td / "k.cpp"), "-o", str(td / "k.so")],
                    check=True,
                )
                lib = ct.CDLL(str(td / "k.so"))
                fn_chk = lib.asum_gemm_checked
                fn_chk.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
                fn_chk.restype = ct.c_int
                buf_a = (ct.c_uint16 * (4 * 130))()
                buf_b = (ct.c_uint16 * (4 * 130))()
                buf_c = (ct.c_uint16 * (4 * 4))()
                self.assertEqual(fn_chk(buf_a, buf_b, buf_c, 4, 130, 4), -22)
                self.assertEqual(fn_chk(buf_a, buf_b, buf_c, 2, 128, 4), -22)
                self.assertEqual(fn_chk(buf_a, buf_b, buf_c, 4, 128, 4), 0)

        # CUDA emitter, bundle header, and MegaGraph launcher guards
        _, _, _, _, km_g = _lower_with_overrides(
            src, "cuda", {"mma_mode": "tc_mma", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 32}
        )
        cu_code = emit_cuda(km_g, "asum_gemm")
        self.assertIn("if ((K % 128) != 0) return;", cu_code)
        self.assertIn("if ((M) < 4) return;", cu_code)
        self.assertIn("bean_asum_gemm_check_assumptions", cu_code)

        # Bundle header dispatcher returns -22 on violated assume
        v0 = build_pareto_variant(
            prog,
            variant_id="v0",
            target="cuda",
            dtype="bf16",
            schedule_overrides={"mma_mode": "tc_mma", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 32},
        )
        arch_b = ParetoArchive(base_program=prog, target="cuda", variants=[v0])
        with tempfile.TemporaryDirectory() as td_b:
            cuh_p = export_cuh_bundle(arch_b, Path(td_b) / "asum_bundle.cuh")
            hdr = cuh_p.read_text(encoding="utf-8")
        self.assertIn("return -22;", hdr)

        # MegaGraph launcher rejects violated assume with -22 before launch
        mg = MegaGraph(
            name="mg_asum",
            buffers=[
                MegaBuffer("A", "bf16", ("M", "K"), kind="input"),
                MegaBuffer("B", "bf16", ("N", "K"), kind="input"),
                MegaBuffer("C", "bf16", ("M", "N"), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n0",
                    op_name="asum_gemm",
                    bean_source=src,
                    input_bindings={"A": BufferBinding("A"), "B": BufferBinding("B")},
                    output_bindings={"C": BufferBinding("C")},
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={
                        "c0.mma_mode": "tc_mma",
                        "c0.smem_prec": "native",
                        "c0.pipe_stages": 2,
                        "p0.tile_m": 64,
                        "p1.tile_n": 64,
                        "c0.tile_k": 32,
                    },
                )
            ],
            edges=[],
            dim_args=("M", "K", "N"),
        )
        mg_art = emit_mega_cuda(
            mg,
            dims={"M": 64, "K": 128, "N": 64},
            envelope=MegaEnvelope(block_threads=128, max_regs=255, max_smem_bytes=49152),
        )
        self.assertIn("(K % 128) != 0", mg_art.cu_source)
        self.assertIn("return -22;", mg_art.cu_source)

    def test_gbean_v2_fp4_opcodes_compat_and_roundtrip(self):
        """FP4 opcodes are appended at tail IDs 106..112 without perturbing 0..105, and round-trip MXFP4/NVFP4."""
        self.assertIn("f4e2m1x2", LOW_PREC_DTYPES_V2)
        expected_tail = [
            ("unpack_f4_lo", 106),
            ("unpack_f4_hi", 107),
            ("pack_f4e2m1x2", 108),
            ("quant_f4e2m1", 109),
            ("dequant_mxfp4", 110),
            ("dequant_nvfp4", 111),
            ("cast_f4e2m1", 112),
        ]
        isa_by_name = {op.name: op for op in _ISA_SPECS_LIST}
        for name, gid in expected_tail:
            self.assertIn(name, isa_by_name)
            self.assertEqual(isa_by_name[name].default_id, gid)
            self.assertEqual(isa_by_name[name].optional_family, "low_prec_ext")
        # Legacy IDs 0..105 must remain contiguous and untouched
        legacy_ids = [op.default_id for op in _ISA_SPECS_LIST if op.default_id < 106]
        self.assertEqual(legacy_ids, list(range(106)))

        # MXFP4 GEMV + pack/unpack round-trip
        mxfp4_src = """
bean mxfp4_gemv(X: f32[K], Wp: f4e2m1x2[N, KH], Sc: u8[N, KG]) -> (Y: f32[N]) {
  par n in 0..N {
    let acc = tile_fold kh in 0..KH using Sum {
      let g = clamp_idx(floordiv(kh, 16), KG)
      let lo = dequant_mxfp4(unpack_f4_lo(Wp[n, kh]), Sc[n, g])
      let hi = dequant_mxfp4(unpack_f4_hi(Wp[n, kh]), Sc[n, g])
      X[clamp_idx(kh * 2, K)] * lo + X[clamp_idx(kh * 2 + 1, K)] * hi
    }
    Y[n] := acc
  }
}
"""
        nvfp4_src = """
bean nvfp4_gemv(X: f32[K], Wp: f4e2m1x2[N, KH], BSc: f8e4m3[N, KG], gsc: f32) -> (Y: f32[N]) {
  par n in 0..N {
    let acc = tile_fold kh in 0..KH using Sum {
      let g = clamp_idx(floordiv(kh, 8), KG)
      let lo = dequant_nvfp4(unpack_f4_lo(Wp[n, kh]), BSc[n, g]) * gsc
      let hi = dequant_nvfp4(unpack_f4_hi(Wp[n, kh]), BSc[n, g]) * gsc
      X[clamp_idx(kh * 2, K)] * lo + X[clamp_idx(kh * 2 + 1, K)] * hi
    }
    Y[n] := acc
  }
}
"""
        pack_src = """
bean fp4_pack_probe(A: f32[N], B: f32[N]) -> (P: f4e2m1x2[N], Q: f32[N]) {
  par i in 0..N {
    let pk = pack_f4e2m1x2(A[i], B[i])
    P[i] := pk
    Q[i] := quant_f4e2m1(A[i], 1.0) + f4e2m1(B[i])
  }
}
"""
        for label, src, inputs, dims in [
            (
                "mxfp4",
                mxfp4_src,
                {
                    "X": _det_values(64, seed=11, scale=1.0),
                    "Wp": [(i * 37 + 13) & 0xFF for i in range(4 * 32)],
                    "Sc": [127 + (i % 3) - 1 for i in range(4 * 2)],
                },
                {"K": 64, "N": 4, "KH": 32, "KG": 2},
            ),
            (
                "nvfp4",
                nvfp4_src,
                {
                    "X": _det_values(32, seed=22, scale=1.0),
                    "Wp": [(i * 53 + 7) & 0xFF for i in range(4 * 16)],
                    "BSc": [0.5 + 0.25 * (i % 4) for i in range(4 * 2)],
                    "gsc": 0.75,
                },
                {"K": 32, "N": 4, "KH": 16, "KG": 2},
            ),
            (
                "pack",
                pack_src,
                {"A": [-6.0, -1.75, 0.0, 0.5, 1.5, 3.0, 4.0, 6.0], "B": [6.0, 0.25, -0.5, -2.0, 2.0, -3.0, 1.0, 0.0]},
                {"N": 8},
            ),
        ]:
            prog = parse_bean_source(src)
            gb = GBeanFile.from_program_v2(prog)
            gb_txt = format_gbean_file(gb)
            decoded = parse_gbean_source(gb_txt).program
            ref = interpret_bean(typecheck_program(prog), inputs, dims)
            got = interpret_bean(typecheck_program(decoded), inputs, dims)
            self.assertEqual(ref, got, f".gbean v2 round-trip mismatch on {label}")

    def test_tail_predicated_cp_async_strict_v1_and_adversarial(self):
        """Tail-predicated cp.async verifies under Lean 4 strict_v1 and rejects dropped assume / col predicate."""
        specs = [
            (
                "bf16",
                "bean g_bf16(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) assume K % 8 == 0 {"
                "  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }"
                "}",
                {"mma_mode": "tc_mma", "smem_prec": "native", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 32},
            ),
            (
                "f16",
                "bean g_f16(A: f16[M, K], B: f16[N, K]) -> (C: f16[M, N]) assume K % 8 == 0 {"
                "  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }"
                "}",
                {"mma_mode": "tc_mma", "smem_prec": "native", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 32},
            ),
            (
                "f8e4m3",
                "bean g_f8(A: f8e4m3[M, K], B: f8e4m3[N, K]) -> (C: bf16[M, N]) assume K % 16 == 0 {"
                "  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }"
                "}",
                {"mma_mode": "tc_mma", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 64},
            ),
            (
                "f32",
                "bean g_f32(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) assume K % 4 == 0 {"
                "  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }"
                "}",
                {"tile_m": 32, "tile_n": 32, "tile_k": 16},
            ),
        ]
        for label, src, ov in specs:
            prog, tp, _, _, km = _lower_with_overrides(src, "cuda", ov)
            code = emit_cuda(km, prog.name)
            async_nodes = [s for s in _walk_kstmts(km.body) if isinstance(s, KAsyncCopyG2S)]
            self.assertTrue(async_nodes, f"{label}: expected KAsyncCopyG2S nodes")
            self.assertTrue(any(s.col_predicated for s in async_nodes), f"{label}: expected col_predicated=True")
            self.assertIn("bean_cp_async_cg_16", code)
            res = verify_ml_strict(prog, km, code)
            self.assertTrue(res.ok, f"{label} strict_v1 failed: {res.error}")

            if label == "bf16":
                # Negative 1: dropping `assume` runtime guard must fail closed!
                bad1 = code.replace("if ((K % 8) != 0) return;\n", "")
                self.assertNotEqual(bad1, code)
                r1 = verify_ml_strict(prog, km, bad1)
                self.assertFalse(r1.ok, "Dropping assume guard must fail closed under strict_v1")
                # Negative 2: corrupting column predicate `< (K)` -> `< (999999)` must fail closed!
                bad2 = code.replace("< (K))", "< (999999))", 1)
                self.assertNotEqual(bad2, code)
                r2 = verify_ml_strict(prog, km, bad2)
                self.assertFalse(r2.ok, "Corrupting col_predicated bound must fail closed under strict_v1")

    def test_tail_predicated_cp_async_gpu_differential(self):
        """Physical GPU differential execution on non-BK-multiple & prime K across f32/bf16/f16/f8e4m3/f8e5m2/i8."""
        if not _has_ampere_plus_gpu():
            self.skipTest("Requires physical sm_80+ CUDA GPU")
        gpu_cases = [
            # (label, dt_a, dt_b, dt_c, assume_clause, ov, dims_list, tol)
            ("f32_div4", "f32", "f32", "f32", "assume K % 4 == 0", {"tile_m": 32, "tile_n": 32, "tile_k": 16}, [(19, 23, 20), (35, 37, 36)], 1e-3),
            ("bf16_div8", "bf16", "bf16", "bf16", "assume K % 8 == 0", {"mma_mode": "tc_mma", "smem_prec": "native", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 32}, [(19, 25, 40), (33, 41, 72)], 0.08),
            ("f16_div8", "f16", "f16", "f16", "assume K % 8 == 0", {"mma_mode": "tc_mma", "smem_prec": "native", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 32}, [(17, 29, 40)], 0.03),
            ("f8e4m3_div16", "f8e4m3", "f8e4m3", "bf16", "assume K % 16 == 0", {"mma_mode": "tc_mma", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 64}, [(21, 27, 48), (33, 35, 80)], 0.15),
            ("f8e5m2_div16", "f8e5m2", "f8e5m2", "bf16", "assume K % 16 == 0", {"mma_mode": "tc_mma", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 64}, [(19, 25, 48)], 0.25),
            ("i8_div16", "i8", "i8", "f32", "assume K % 16 == 0", {"mma_mode": "tc_mma", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 64}, [(17, 23, 48)], 1e-2),
            ("bf16_prime", "bf16", "bf16", "bf16", "", {"mma_mode": "tc_mma", "smem_prec": "native", "pipe_stages": 2, "tile_m": 64, "tile_n": 64, "tile_k": 32}, [(19, 23, 37), (25, 29, 67)], 0.08),
        ]
        for label, dta, dtb, dtc, assume_s, ov, dims_list, tol in gpu_cases:
            src = (
                f"bean g_{label}(A: {dta}[M, K], B: {dtb}[N, K]) -> (C: {dtc}[M, N]) {assume_s} {{\n"
                "  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]) } }\n"
                "}\n"
            )
            prog, tp, _, _, km = _lower_with_overrides(src, "cuda", ov)
            code = emit_cuda(km, prog.name)
            for M, N, K in dims_list:
                scale = 2.0 if dta == "i8" else 0.4
                a_raw = _quant_roundtrip(_det_values(M * K, seed=101 + K, scale=scale), dta)
                b_raw = _quant_roundtrip(_det_values(N * K, seed=202 + K, scale=scale), dtb)
                ref = interpret_bean(tp, {"A": a_raw, "B": b_raw}, {"M": M, "N": N, "K": K})["C"]
                got = _run_cuda_kernel_host(tp, km, code, {"A": a_raw, "B": b_raw}, {"M": M, "N": N, "K": K})["C"]
                err = _max_abs_err(ref, got)
                self.assertLessEqual(err, tol, f"{label} (M={M},N={N},K={K}) max_err={err} > {tol}")


# ===========================================================================
# P0-3: Sub-Warp Reductions, D=16 Attention, Cache Hints, Packed Half ALU
# ===========================================================================

class TestP03MicroarchAndSubwarp(unittest.TestCase):
    SUM_1D = """
bean sum1d(X: f32[R, C]) -> (Y: f32[R]) {
  par r in 0..R {
    let s = tile_fold c in 0..C using Sum { X[r, c] }
    Y[r] := s
  }
}
"""
    WELFORD_2D = """
bean ln2d(X: f32[B, R, C], G: f32[C], Beta: f32[C]) -> (Y: f32[B, R, C]) {
  par b in 0..B { par r in 0..R {
    let (cnt, mean, m2) = tile_fold c in 0..C using Welford { X[b, r, c] }
    let inv = rsqrt(m2 / cnt + 1e-5)
    par c in 0..C { Y[b, r, c] := (X[b, r, c] - mean) * inv * G[c] + Beta[c] }
  } }
}
"""
    LSE_3D = """
bean sm3d(X: f32[B, S, R, C]) -> (Y: f32[B, S, R, C]) {
  par b in 0..B { par s in 0..S { par r in 0..R {
    let (m, l) = tile_fold c in 0..C using OnlineLSE { lift_lse(X[b, s, r, c]) }
    par c in 0..C { Y[b, s, r, c] := exp(X[b, s, r, c] - m) / l }
  } } }
}
"""
    ATT_16 = """
bean att16(Q: bf16[B, H, N, D], K: bf16[B, H, M, D], V: bf16[B, H, M, D]) -> (O: bf16[B, H, N, D]) {
  par b in 0..B { par h in 0..H { par q in 0..N {
    let (m, l, out) = tile_fold k in 0..M using OnlineSoftmax(D) {
      let sc = contract(Q[b, h, q, :], K[b, h, k, :]) * 0.25
      (lift_lse(sc), V[b, h, k, :])
    }
    par d in 0..D { O[b, h, q, d] := out[d] }
  } } }
}
"""
    AXPY_BF16 = """
bean axpy_bf16(X: bf16[N], Y: bf16[N]) -> (Z: bf16[N]) {
  par i in 0..N { Z[i] := X[i] * 2.0 + Y[i] }
}
"""

    def test_v02_schedule_compat_invariants_for_new_knobs(self):
        """Every new P0 schedule knob must keep default_idx=0 and v02_compat_idx=0."""
        new_fields = {"subwarp_threads", "load_cache_hint", "packed_half_alu", "dual_contract_fuse"}
        for src in (
            self.SUM_1D,
            self.AXPY_BF16,
            "bean sw(X: bf16[M, K], Wg: bf16[N, K], Wu: bf16[N, K]) -> (Y: bf16[M, N]) {"
            "  par m in 0..M { par n in 0..N { Y[m, n] := contract(X[m, :], Wg[n, :]) + contract(X[m, :], Wu[n, :]) } }"
            "}",
        ):
            tp = typecheck_program(parse_bean_source(src))
            schema = derive_schedule_schema(tp, "cuda")
            for k in schema.knobs:
                if k.field in new_fields:
                    self.assertEqual(k.default_idx, 0, f"{k.key}: default_idx must be 0")
                    self.assertEqual(k.v02_compat_idx, 0, f"{k.key}: v02_compat_idx must be 0")
                    self.assertTrue(k.is_v03_ext, f"{k.key}: must be flagged is_v03_ext=True")

    def test_subwarp_strict_v1_positive_and_negative(self):
        """Sub-warp {4,8,16,32} across 1D/2D/3D Sum/Welford/OnlineLSE uses 0 SMEM/barriers; Sum & OnlineLSE pass strict_v1, Welford fails closed."""
        for label, src, widths, expect_strict in [
            ("sum1d", self.SUM_1D, (4, 8, 16, 32), True),
            ("welford2d", self.WELFORD_2D, (4, 8, 16, 32), False),
            ("lse3d", self.LSE_3D, (8, 16, 32), True),
        ]:
            for sw in widths:
                prog, tp, _, _, km = _lower_with_overrides(src, "cuda", {"subwarp_threads": sw})
                code = emit_cuda(km, prog.name)
                stmts = _walk_kstmts(km.body)
                self.assertEqual(km.launch.dynamic_smem_bytes, 0, f"{label} sw={sw} should use 0 dynamic SMEM")
                self.assertFalse(any(isinstance(s, KBlockReduce) for s in stmts), f"{label} sw={sw} should not use KBlockReduce")
                self.assertFalse(any(isinstance(s, KCtaBarrier) for s in stmts), f"{label} sw={sw} should not use CTA barriers")
                self.assertIn(f"__off = {sw // 2};", code)
                res = verify_ml_strict(prog, km, code)
                if expect_strict:
                    self.assertTrue(res.ok, f"{label} sw={sw} strict_v1 failed: {res.error}")
                else:
                    self.assertFalse(res.ok, f"{label} sw={sw} must remain fail-closed until Welford MonoidLaws is proved")

                if label == "sum1d" and sw == 8:
                    # Negative 1: mutated butterfly start offset fails closed!
                    bad_off = code.replace("__off = 4;", "__off = 16;")
                    self.assertFalse(verify_ml_strict(prog, km, bad_off).ok)
                    # Negative 2: mutated sub-warp loop stride fails closed!
                    bad_stride = code.replace("c += 8", "c += 16")
                    self.assertFalse(verify_ml_strict(prog, km, bad_stride).ok)

    def test_subwarp_gpu_differential_and_sanitizer(self):
        """Physical GPU differential across odd rows & small C, plus Compute Sanitizer synccheck/racecheck."""
        if not _has_ampere_plus_gpu():
            self.skipTest("Requires physical sm_80+ CUDA GPU")
        # 1D Sum across subwarp widths and odd row counts
        for sw, R, C in [(4, 1, 16), (8, 17, 48), (16, 65, 96), (32, 3, 128)]:
            prog, tp, _, _, km = _lower_with_overrides(self.SUM_1D, "cuda", {"subwarp_threads": sw})
            code = emit_cuda(km, prog.name)
            x = _det_values(R * C, seed=300 + sw + R, scale=1.0)
            ref = interpret_bean(tp, {"X": x}, {"R": R, "C": C})["Y"]
            got = _run_cuda_kernel_host(tp, km, code, {"X": x}, {"R": R, "C": C})["Y"]
            self.assertLessEqual(_max_abs_err(ref, got), 1e-4, f"sum1d sw={sw} R={R} C={C}")

        # 2D Welford LayerNorm with odd B*R = 17, C = 48 + Compute Sanitizer synccheck & racecheck
        prog2, tp2, _, _, km2 = _lower_with_overrides(self.WELFORD_2D, "cuda", {"subwarp_threads": 8})
        code2 = emit_cuda(km2, prog2.name)
        B, R, C = 1, 17, 48
        x2 = _det_values(B * R * C, seed=401, scale=1.0)
        g2 = _det_values(C, seed=402, scale=1.0)
        b2 = _det_values(C, seed=403, scale=0.5)
        ref2 = interpret_bean(tp2, {"X": x2, "G": g2, "Beta": b2}, {"B": B, "R": R, "C": C})["Y"]
        got2 = _run_cuda_kernel_host(tp2, km2, code2, {"X": x2, "G": g2, "Beta": b2}, {"B": B, "R": R, "C": C})["Y"]
        self.assertLessEqual(_max_abs_err(ref2, got2), 1e-4, "welford2d sw=8 B*R=17 C=48")
        if _has_sanitizer():
            for tool in ("synccheck", "racecheck"):
                _run_cuda_kernel_host(
                    tp2, km2, code2, {"X": x2, "G": g2, "Beta": b2}, {"B": B, "R": R, "C": C}, sanitizer_tool=tool
                )

        # 3D OnlineLSE Softmax with odd B*S*R = 3*3*7 = 63, C = 64
        prog3, tp3, _, _, km3 = _lower_with_overrides(self.LSE_3D, "cuda", {"subwarp_threads": 16})
        code3 = emit_cuda(km3, prog3.name)
        B3, S3, R3, C3 = 3, 3, 7, 64
        x3 = _det_values(B3 * S3 * R3 * C3, seed=501, scale=2.0)
        ref3 = interpret_bean(tp3, {"X": x3}, {"B": B3, "S": S3, "R": R3, "C": C3})["Y"]
        got3 = _run_cuda_kernel_host(tp3, km3, code3, {"X": x3}, {"B": B3, "S": S3, "R": R3, "C": C3})["Y"]
        self.assertLessEqual(_max_abs_err(ref3, got3), 1e-5, "lse3d sw=16 3x3x7x64")

    def test_d16_attention_strict_v1_spills_and_gpu_differential(self):
        """Pattern-4 D=16 tc_mma q_resident='reg' passes strict_v1, 0B spills, and GPU diff for D=12,16,24."""
        prog, tp, _, _, km = _lower_with_overrides(
            self.ATT_16, "cuda", {"head_dim_tile": 16, "q_resident": "reg", "mma_mode": "tc_mma"}
        )
        code = emit_cuda(km, prog.name)
        res = verify_ml_strict(prog, km, code)
        self.assertTrue(res.ok, f"D=16 attention strict_v1 failed: {res.error}")
        if _has_nvcc() and _nvcc_supports_arch("sm_86"):
            ss, sl, _ = _compile_cuda_ptxas(code, arch="sm_86")
            self.assertEqual((ss, sl), (0, 0), f"Expected 0B spills on D=16 attention, got ({ss}, {sl})")
        if _has_ampere_plus_gpu():
            for D in (12, 16, 24):
                B, H, N, M = 1, 2, 37, 41
                q = _quant_roundtrip(_det_values(B * H * N * D, seed=601 + D, scale=0.5), "bf16")
                k = _quant_roundtrip(_det_values(B * H * M * D, seed=611 + D, scale=0.5), "bf16")
                v = _quant_roundtrip(_det_values(B * H * M * D, seed=621 + D, scale=0.5), "bf16")
                ref = interpret_bean(tp, {"Q": q, "K": k, "V": v}, {"B": B, "H": H, "N": N, "M": M, "D": D})["O"]
                got = _run_cuda_kernel_host(tp, km, code, {"Q": q, "K": k, "V": v}, {"B": B, "H": H, "N": N, "M": M, "D": D})["O"]
                err = _max_abs_err(ref, got)
                self.assertLessEqual(err, 0.03, f"D=16 attention mismatch for D={D}: max_err={err}")

    def test_cache_hints_and_packed_half_alu(self):
        """`load_cache_hint` passes strict_v1; `packed_half_alu` emits bf16x2 with 0B spills & fails closed in strict_v1."""
        for hint, fn in (("cg", "bean_ldcg"), ("cs", "bean_ldcs")):
            prog, tp, _, _, km = _lower_with_overrides(self.AXPY_BF16, "cuda", {"load_cache_hint": hint})
            code = emit_cuda(km, prog.name)
            self.assertIn(fn, code)
            res = verify_ml_strict(prog, km, code)
            self.assertTrue(res.ok, f"load_cache_hint={hint} strict_v1 failed: {res.error}")

        prog_p, tp_p, _, _, km_p = _lower_with_overrides(
            self.AXPY_BF16, "cuda", {"packed_half_alu": 1, "vec_width": 4}
        )
        code_p = emit_cuda(km_p, prog_p.name)
        self.assertIn("bean_hfma2_bf16", code_p)
        # Must fail closed under strict_v1 (native bf16x2 rounding outside FP32 contract)
        res_p = verify_ml_strict(prog_p, km_p, code_p)
        self.assertFalse(res_p.ok, "packed_half_alu=True must fail closed under strict_v1")
        self.assertIn("packed_half_alu", res_p.error)

        if _has_nvcc() and _nvcc_supports_arch("sm_86"):
            ss, sl, _ = _compile_cuda_ptxas(code_p, arch="sm_86")
            self.assertEqual((ss, sl), (0, 0), f"packed_half_alu spilled: ({ss}, {sl})")
        if _has_ampere_plus_gpu():
            N = 259  # exercises both aligned vec_width=4 packed path and scalar tail!
            x = _quant_roundtrip(_det_values(N, seed=701, scale=1.0), "bf16")
            y = _quant_roundtrip(_det_values(N, seed=702, scale=1.0), "bf16")
            ref = interpret_bean(tp_p, {"X": x, "Y": y}, {"N": N})["Z"]
            got = _run_cuda_kernel_host(tp_p, km_p, code_p, {"X": x, "Y": y}, {"N": N})["Z"]
            self.assertLessEqual(_max_abs_err(ref, got), 0.03)


# ===========================================================================
# P0-4: Multi-Contract SMEM Reuse & Shared-A Dual-Contract Fusion
# ===========================================================================

class TestP04MultiContractSmemAndDualFusion(unittest.TestCase):
    ADD2_DX = """
bean trn_linear_add2_dx(G0: bf16[M, K0], W0: bf16[K0, N], G1: bf16[M, K1], W1: bf16[K1, N]) -> (DX: bf16[M, N]) {
  par m in 0..M { par n in 0..N {
    let a0 = contract(G0[m, :], W0[:, n])
    let a1 = contract(G1[m, :], W1[:, n])
    DX[m, n] := a0 + a1
  } }
}
"""
    ADD3_DX = """
bean trn_linear_add3_dx(
  G0: bf16[M, K0], W0: bf16[K0, N],
  G1: bf16[M, K1], W1: bf16[K1, N],
  G2: bf16[M, K2], W2: bf16[K2, N]
) -> (DX: bf16[M, N]) {
  par m in 0..M { par n in 0..N {
    let a0 = contract(G0[m, :], W0[:, n])
    let a1 = contract(G1[m, :], W1[:, n])
    let a2 = contract(G2[m, :], W2[:, n])
    DX[m, n] := a0 + a1 + a2
  } }
}
"""
    SWIGLU_BF16 = """
bean swiglu_bf16(X: bf16[M, K], Wg: bf16[N, K], Wu: bf16[N, K]) -> (Y: bf16[M, N]) {
  par m in 0..M { par n in 0..N {
    let g = contract(X[m, :], Wg[n, :])
    let u = contract(X[m, :], Wu[n, :])
    Y[m, n] := (g / (1.0 + exp(-g))) * u
  } }
}
"""
    SWIGLU_FP8 = """
bean swiglu_fp8(X: f8e4m3[M, K], Wg: f8e4m3[N, K], Wu: f8e4m3[N, K]) -> (Y: bf16[M, N]) {
  par m in 0..M { par n in 0..N {
    let g = contract(X[m, :], Wg[n, :])
    let u = contract(X[m, :], Wu[n, :])
    Y[m, n] := (g / (1.0 + exp(-g))) * u
  } }
}
"""
    GQA_MISMATCH = """
bean gqa_qkv_mismatch(X: bf16[M, K], Wq: bf16[Nq, K], Wk: bf16[Nkv, K]) -> (Q: bf16[M, Nq], Kout: bf16[M, Nkv]) {
  par m in 0..M {
    par nq in 0..Nq { Q[m, nq] := contract(X[m, :], Wq[nq, :]) }
    par nk in 0..Nkv { Kout[m, nk] := contract(X[m, :], Wk[nk, :]) }
  }
}
"""

    def test_add2_and_add3_smem_reuse_strict_v1_spills_and_barrier_negative(self):
        """Sequential multi-contract SMEM reuse keeps SMEM <= 49152 B at stages=2,3 and enforces inter-contract barrier."""
        for label, src in (("add2", self.ADD2_DX), ("add3", self.ADD3_DX)):
            for stages, max_smem in ((2, 32768), (3, 49152)):
                prog, tp, _, _, km = _lower_with_overrides(
                    src,
                    "cuda",
                    {
                        "mma_mode": "tc_mma",
                        "smem_prec": "native",
                        "pipe_stages": stages,
                        "tile_m": 128,
                        "tile_n": 128,
                        "tile_k": 32,
                        "warps_m": 4,
                        "warps_n": 2,
                    },
                )
                self.assertLessEqual(
                    km.launch.dynamic_smem_bytes,
                    max_smem,
                    f"{label} stages={stages} SMEM {km.launch.dynamic_smem_bytes} > {max_smem}",
                )
                code = emit_cuda(km, prog.name)
                self.assertIn("sA_shared", code)
                self.assertIn("sB_shared", code)
                res = verify_ml_strict(prog, km, code)
                self.assertTrue(res.ok, f"{label} stages={stages} strict_v1 failed: {res.error}")

                if _has_nvcc() and _nvcc_supports_arch("sm_86"):
                    ss, sl, _ = _compile_cuda_ptxas(code, arch="sm_86")
                    self.assertEqual((ss, sl), (0, 0), f"{label} stages={stages} spilled ({ss}, {sl})")

                if label == "add3" and stages == 2:
                    # Negative test 1: deleting inter-contract KCtaBarrier in target CUDA must fail closed!
                    target_seq = "  bean_cp_async_wait<0>();\n  #endif\n  __syncthreads();"
                    self.assertIn(target_seq, code)
                    bad_code = code.replace(target_seq, "  bean_cp_async_wait<0>();\n  #endif", 1)
                    self.assertFalse(
                        verify_ml_strict(prog, km, bad_code).ok,
                        "Removing inter-contract __syncthreads() in CUDA must fail closed under strict_v1!",
                    )
                    # Negative test 2: deleting inter-contract KCtaBarrier from BOTH KIR and CUDA
                    # must STILL fail closed via KernelIR.lean `checkAsyncPipeStmtD` (waitNeedsBarrier)!
                    km_bad = copy.deepcopy(km)
                    removed_idx = None
                    for i in range(1, len(km_bad.body)):
                        if isinstance(km_bad.body[i], KCtaBarrier) and getattr(km_bad.body[i - 1], "wait_groups", None) == 0:
                            removed_idx = i
                            break
                    self.assertIsNotNone(removed_idx, "Expected inter-contract KAsyncWait(0) + KCtaBarrier in KIR")
                    km_bad.body.pop(removed_idx)
                    bad_code2 = emit_cuda(km_bad, prog.name)
                    self.assertFalse(
                        verify_ml_strict(prog, km_bad, bad_code2).ok,
                        "Removing inter-contract KCtaBarrier from KIR+CUDA must fail closed in KernelIR.lean!",
                    )

    def test_add3_dx_megagraph_strict_and_gpu(self):
        """`trn_linear_add3_dx` inside a MegaGraph with 48 KiB envelope at stages=2 & 3 passes end-to-end strict."""
        for stages in (2, 3):
            mg = MegaGraph(
                name=f"mg_add3_s{stages}",
                buffers=[
                    MegaBuffer("G0", "bf16", ("M", "K0"), kind="input"),
                    MegaBuffer("W0", "bf16", ("K0", "N"), kind="input"),
                    MegaBuffer("G1", "bf16", ("M", "K1"), kind="input"),
                    MegaBuffer("W1", "bf16", ("K1", "N"), kind="input"),
                    MegaBuffer("G2", "bf16", ("M", "K2"), kind="input"),
                    MegaBuffer("W2", "bf16", ("K2", "N"), kind="input"),
                    MegaBuffer("DX", "bf16", ("M", "N"), kind="output"),
                ],
                nodes=[
                    MegaNode(
                        node_id="add3",
                        op_name="trn_linear_add3_dx",
                        bean_source=self.ADD3_DX,
                        input_bindings={
                            "G0": BufferBinding("G0"),
                            "W0": BufferBinding("W0"),
                            "G1": BufferBinding("G1"),
                            "W1": BufferBinding("W1"),
                            "G2": BufferBinding("G2"),
                            "W2": BufferBinding("W2"),
                        },
                        output_bindings={"DX": BufferBinding("DX")},
                        grid_dims=("auto", "auto", "auto"),
                        sched_overrides={
                            "c0.mma_mode": "tc_mma",
                            "c0.smem_prec": "native",
                            "c0.pipe_stages": stages,
                            "p0.tile_m": 64,
                            "p1.tile_n": 64,
                            "c0.tile_k": 32,
                            "c1.tile_k": 32,
                            "c2.tile_k": 32,
                            "p0.warps_m": 2,
                            "p1.warps_n": 2,
                        },
                    )
                ],
                edges=[],
                dim_args=("M", "K0", "N", "K1", "K2"),
            )
            dims_mg = {"M": 64, "K0": 64, "N": 64, "K1": 64, "K2": 64}
            env_mg = MegaEnvelope(block_threads=128, max_regs=255, max_smem_bytes=49152)
            art = emit_mega_cuda(mg, dims=dims_mg, envelope=env_mg)
            self.assertLessEqual(art.required_smem_bytes, 49152)
            has_sm86 = _has_nvcc() and _nvcc_supports_arch("sm_86")
            v = verify_mega_end_to_end_strict(
                mg,
                art.cu_source,
                dims_mg,
                env_mg,
                run_ptxas=has_sm86,
                allow_partial=not has_sm86,
            )
            self.assertTrue(v.passed, f"MegaGraph add3_dx stages={stages} strict failed: {v}")

        # Standalone GPU differential check for add3_dx at stages=3
        if _has_ampere_plus_gpu():
            prog, tp, _, _, km = _lower_with_overrides(
                self.ADD3_DX,
                "cuda",
                {"mma_mode": "tc_mma", "pipe_stages": 3, "tile_m": 64, "tile_n": 64, "tile_k": 32},
            )
            code = emit_cuda(km, prog.name)
            M, N, K0, K1, K2 = 37, 41, 48, 36, 64
            inps = {
                "G0": _quant_roundtrip(_det_values(M * K0, seed=801, scale=0.3), "bf16"),
                "W0": _quant_roundtrip(_det_values(K0 * N, seed=802, scale=0.3), "bf16"),
                "G1": _quant_roundtrip(_det_values(M * K1, seed=803, scale=0.3), "bf16"),
                "W1": _quant_roundtrip(_det_values(K1 * N, seed=804, scale=0.3), "bf16"),
                "G2": _quant_roundtrip(_det_values(M * K2, seed=805, scale=0.3), "bf16"),
                "W2": _quant_roundtrip(_det_values(K2 * N, seed=806, scale=0.3), "bf16"),
            }
            dims = {"M": M, "N": N, "K0": K0, "K1": K1, "K2": K2}
            ref = interpret_bean(tp, inps, dims)["DX"]
            got = _run_cuda_kernel_host(tp, km, code, inps, dims)["DX"]
            self.assertLessEqual(_max_abs_err(ref, got), 0.12)

    def test_dual_contract_shared_a_fusion_bf16_and_fp8(self):
        """Shared-A Gate+Up SwiGLU fuses into a single KTcMmaGrid with extra_acc_smem_b for BF16 & FP8."""
        for label, src, dta, dtb, tk, tol in [
            ("bf16", self.SWIGLU_BF16, "bf16", "bf16", 32, 0.12),
            ("fp8", self.SWIGLU_FP8, "f8e4m3", "f8e4m3", 64, 0.25),
        ]:
            ov_dual = {
                "mma_mode": "tc_mma",
                "pipe_stages": 2,
                "tile_m": 64,
                "tile_n": 64,
                "tile_k": tk,
                "dual_contract_fuse": "auto",
            }
            if label == "bf16":
                ov_dual["smem_prec"] = "native"
            prog, tp, _, _, km = _lower_with_overrides(src, "cuda", ov_dual)
            mma_nodes = [s for s in _walk_kstmts(km.body) if isinstance(s, KTcMmaGrid)]
            self.assertTrue(mma_nodes, f"{label}: expected KTcMmaGrid")
            self.assertTrue(
                any(len(m.extra_acc_smem_b) == 1 for m in mma_nodes),
                f"{label}: expected fused KTcMmaGrid with extra_acc_smem_b",
            )
            code = emit_cuda(km, prog.name)
            res = verify_ml_strict(prog, km, code)
            self.assertTrue(res.ok, f"dual-fused {label} strict_v1 failed: {res.error}")

            # Negative: swapping acc_c0 <-> acc_c1 must fail closed under strict_v1!
            bad_swap = code.replace("acc_c1[", "__SWAP_ACC__[").replace("acc_c0[", "acc_c1[").replace("__SWAP_ACC__[", "acc_c0[")
            self.assertNotEqual(bad_swap, code)
            self.assertFalse(
                verify_ml_strict(prog, km, bad_swap).ok,
                f"Swapping acc_c0 <-> acc_c1 on {label} must fail closed under strict_v1!",
            )

            # Negative: swapping sB_c0 <-> sB_c1 must fail closed under strict_v1!
            bad_sb = code.replace("sB_c1", "__SWAP_SB__").replace("sB_c0", "sB_c1").replace("__SWAP_SB__", "sB_c0")
            self.assertNotEqual(bad_sb, code)
            self.assertFalse(
                verify_ml_strict(prog, km, bad_sb).ok,
                f"Swapping sB_c0 <-> sB_c1 on {label} must fail closed under strict_v1!",
            )

            if _has_nvcc() and _nvcc_supports_arch("sm_86"):
                ss, sl, _ = _compile_cuda_ptxas(code, arch="sm_86")
                self.assertEqual((ss, sl), (0, 0), f"dual-fused {label} spilled ({ss}, {sl})")

            if _has_ampere_plus_gpu():
                M, N, K = 35, 43, 72 if label == "bf16" else 80
                inps = {
                    "X": _quant_roundtrip(_det_values(M * K, seed=901, scale=0.35), dta),
                    "Wg": _quant_roundtrip(_det_values(N * K, seed=902, scale=0.35), dtb),
                    "Wu": _quant_roundtrip(_det_values(N * K, seed=903, scale=0.35), dtb),
                }
                dims = {"M": M, "N": N, "K": K}
                ref = interpret_bean(tp, inps, dims)["Y"]
                got = _run_cuda_kernel_host(tp, km, code, inps, dims)["Y"]
                self.assertLessEqual(_max_abs_err(ref, got), tol, f"dual-fused {label} GPU mismatch")
                if label == "bf16" and _has_sanitizer():
                    _run_cuda_kernel_host(tp, km, code, inps, dims, sanitizer_tool="synccheck")

            # Verify dual_contract_fuse="off" disables fusion cleanly
            _, _, _, _, km_off = _lower_with_overrides(
                src,
                "cuda",
                {
                    "mma_mode": "tc_mma",
                    "pipe_stages": 2,
                    "tile_m": 64,
                    "tile_n": 64,
                    "tile_k": tk,
                    "dual_contract_fuse": "off",
                },
            )
            mma_off = [s for s in _walk_kstmts(km_off.body) if isinstance(s, KTcMmaGrid)]
            self.assertTrue(all(len(m.extra_acc_smem_b) == 0 for m in mma_off))

    def test_gqa_mismatched_n_extents_falls_back_cleanly(self):
        """GQA Q/K projections with Nq != Nkv must NOT falsely fuse into one shared-N loop."""
        prog = parse_bean_source(self.GQA_MISMATCH)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, "cuda")
        q_dict = schema.unpack(schema.default_vector())
        km = lower_typed_program(tp, "cuda", q_dict, schema.pack(q_dict))
        mma_nodes = [s for s in _walk_kstmts(km.body) if isinstance(s, KTcMmaGrid)]
        self.assertTrue(
            all(len(m.extra_acc_smem_b) == 0 for m in mma_nodes),
            "Mismatched free extents (Nq != Nkv) must never emit fused extra_acc_smem_b!",
        )
        code = emit_cuda(km, prog.name)
        if _has_ampere_plus_gpu():
            M, K, Nq, Nkv = 17, 32, 64, 16
            inps = {
                "X": _quant_roundtrip(_det_values(M * K, seed=951, scale=0.4), "bf16"),
                "Wq": _quant_roundtrip(_det_values(Nq * K, seed=952, scale=0.4), "bf16"),
                "Wk": _quant_roundtrip(_det_values(Nkv * K, seed=953, scale=0.4), "bf16"),
            }
            dims = {"M": M, "K": K, "Nq": Nq, "Nkv": Nkv}
            ref = interpret_bean(tp, inps, dims)
            got = _run_cuda_kernel_host(tp, km, code, inps, dims)
            self.assertLessEqual(_max_abs_err(ref["Q"], got["Q"]), 0.08)
            self.assertLessEqual(_max_abs_err(ref["Kout"], got["Kout"]), 0.08)


if __name__ == "__main__":
    unittest.main(verbosity=2)
