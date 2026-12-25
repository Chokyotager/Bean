#!/usr/bin/env python3
"""Tests for staged block-indirect SMEM tile loading (`sBlk` / `sIdx_m` / `sIdx_n`) and
Pattern-2 sparse-K `tile_fold` `tc_mma` lowering in `src/bean_lower.py`.

Covers:
  1. Pattern-4 Attention (`use_q_reg_res`, `use_q_smem_res`, `use_p4_bwd_2c_reg`):
     - B in {1, 4, 8, 16, 32}, affine off shifts, inner+outer clamp_idx
     - Negative and OOB BlkIdx entries
     - BHSD and BSHD 32-bit hoisted `_Kh` / `_Vh` pointers + shared `sBlk_k`
     - `pipe_3slab`, `dbl_4slab`, and `sync_2slab` with full & non-divisible tail lengths
     - Query-block-sparse `BlkIdx[b, h, q / BQ, c / B]` (`BQ % bq == 0` -> tc_mma; `BQ % bq != 0` -> FMA fallback)
  2. Pattern-3 `par2d` GEMM:
     - Staged `sIdx_m` and `sIdx_n` on both `sA` and `sB` (trailing-K and `trans_smem` non-trailing-K)
     - Adversarial negative/OOB `BlkIdx` and `B = 4` on `trans_smem`
     - Dual-axis `BlkIdx[m / BM, n / B]` (`K_BLK % tile == 0` -> tc_mma; `K_BLK % tile != 0` -> FMA fallback)
  3. Pattern-2 sparse-K `tile_fold` GEMM:
     - 2D `par m { par n { tile_fold bk { contract(A[m, k0..k0+B], B[n, k0..k0+B]^T) } } }` on `tc_mma`
     - 1D `par t { tile_fold v { contract(A[t, k0..k0+B], B[v, k0..k0+B]^T) } }` on `tc_mma`
     - Non-multiple `B % mma_k != 0` cleanly falling back to FMA
  4. Zero-regression: existing non-block-indirect kernels emit identical `KernelIR` and compile cleanly.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_analyze import kernel_ir_fingerprint
from bean_ast import parse_bean_file, parse_bean_source
from bean_emit import emit_cpu, emit_cuda
from bean_interp import interpret_bean
from bean_kir import KAsyncCopyG2S, KDeclPtr, KDeclSmem, KTcMmaGrid
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _has_cuda_sm80() -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _collect_kir_nodes(stmts: List[Any], cls: type) -> List[Any]:
    found: List[Any] = []
    for st in stmts:
        if isinstance(st, cls):
            found.append(st)
        for attr in ("body", "then_body", "else_body"):
            sub = getattr(st, attr, None)
            if isinstance(sub, list):
                found.extend(_collect_kir_nodes(sub, cls))
    return found


def _compile_and_run_cuda(
    src: str,
    sched_overrides: Dict[str, Any],
    inputs_np: Dict[str, np.ndarray],
    dims: Dict[str, int],
    *,
    expect_tc_mma: bool = True,
    expect_cp_async: bool = True,
    expect_smem_names: Tuple[str, ...] = (),
    expect_ptrs: Tuple[str, ...] = (),
) -> Tuple[Dict[str, np.ndarray], str, Any]:
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, target="cuda")
    sched = sc.unpack(sc.default_vector())
    sched.update(sched_overrides)
    km = lower_typed_program(tp, "cuda", sched, sc.pack(sched))
    cu_src = emit_cuda(km, km.name)

    if expect_tc_mma:
        mmas = _collect_kir_nodes(km.body, KTcMmaGrid)
        assert len(mmas) > 0, f"Expected KTcMmaGrid in KIR, got 0.\n{cu_src[:1200]}"
        assert "mma.sync.aligned" in cu_src, f"Expected mma.sync.aligned in emitted CUDA.\n{cu_src[:1200]}"
    else:
        mmas = _collect_kir_nodes(km.body, KTcMmaGrid)
        assert len(mmas) == 0, f"Expected FMA fallback (no KTcMmaGrid), found {len(mmas)}"

    if expect_cp_async:
        cps = _collect_kir_nodes(km.body, KAsyncCopyG2S)
        assert len(cps) > 0, f"Expected KAsyncCopyG2S in KIR, got 0.\n{cu_src[:1200]}"

    smem_decls = {s.name for s in _collect_kir_nodes(km.body, KDeclSmem)}
    for sn in expect_smem_names:
        assert sn in smem_decls, f"Expected SMEM decl {sn!r}, found {sorted(smem_decls)}"

    ptr_decls = {p.name for p in _collect_kir_nodes(km.body, KDeclPtr)}
    for pn in expect_ptrs:
        assert pn in ptr_decls, f"Expected hoisted ptr {pn!r}, found {sorted(ptr_decls)}"

    # Always verify nvcc compiles the emitted CUDA cleanly when nvcc is available
    if _has_nvcc() and not _has_cuda_sm80():
        with tempfile.TemporaryDirectory() as td:
            cu_p = Path(td) / "k.cu"
            ptx_p = Path(td) / "k.ptx"
            cu_p.write_text(cu_src, encoding="utf-8")
            r = subprocess.run(
                ["nvcc", "-O3", "-std=c++17", "-arch=sm_86", "--ptx", str(cu_p), "-o", str(ptx_p)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, f"nvcc --ptx failed:\n{r.stderr}\n{cu_src[:1200]}"
        return {}, cu_src, km

    if not _has_cuda_sm80():
        return {}, cu_src, km

    # Physically compile & execute on GPU via ctypes + torch CUDA tensors!
    assert torch is not None
    with tempfile.TemporaryDirectory() as td:
        cu_p = Path(td) / "k.cu"
        so_p = Path(td) / "k.so"
        # Build tiny extern "C" launcher wrapper matching km.launch
        c_args: List[str] = []
        call_args: List[str] = []
        for p in prog.inputs:
            if not p.shape:
                ct = "int" if p.dtype == "i32" else ("unsigned int" if p.dtype == "u32" else "float")
                c_args.append(f"{ct} {p.name}")
                call_args.append(p.name)
            else:
                c_args.append(f"const void* {p.name}_vp")
                ct = {"f32": "float", "bf16": "unsigned short", "f16": "unsigned short", "i32": "int", "u32": "unsigned int", "i8": "signed char", "f8e4m3": "unsigned char", "f8e5m2": "unsigned char"}[p.dtype]
                call_args.append(f"reinterpret_cast<const {ct}*>({p.name}_vp)")
        for p in prog.outputs:
            c_args.append(f"void* {p.name}_vp")
            ct = {"f32": "float", "bf16": "unsigned short", "f16": "unsigned short", "i32": "int", "u32": "unsigned int"}[p.dtype]
            call_args.append(f"reinterpret_cast<{ct}*>({p.name}_vp)")
        for d in tp.dims:
            c_args.append(f"int {d}")
            call_args.append(d)

        gx, gy, gz = km.launch.grid_expr
        bx, by, bz = km.launch.block_dims
        smem_b = km.launch.dynamic_smem_bytes
        wrapper = f"""
{cu_src}

extern "C" int bean_test_launch({', '.join(c_args)}) {{
  dim3 grid((unsigned int)({gx}), (unsigned int)({gy}), (unsigned int)({gz}));
  dim3 block({bx}, {by}, {bz});
  size_t smem = {smem_b};
  if (smem > 49152) {{
    cudaError_t se = cudaFuncSetAttribute({km.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (se != cudaSuccess) return (int)se;
  }}
  {km.name}<<<grid, block, smem>>>({', '.join(call_args)});
  cudaError_t err = cudaDeviceSynchronize();
  return (int)err;
}}
"""
        cu_p.write_text(wrapper, encoding="utf-8")
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        r = subprocess.run(
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"nvcc --shared failed:\n{r.stderr}\n{wrapper[:2000]}"

        import ctypes
        lib = ctypes.CDLL(str(so_p))
        fn = lib.bean_test_launch
        argtypes: List[Any] = []
        cvals: List[Any] = []
        keep_tensors: List[Any] = []
        out_tensors: Dict[str, Tuple[Any, str]] = {}

        def _np_to_torch_gpu(arr: np.ndarray, dt: str) -> Any:
            if dt == "bf16":
                t = torch.from_numpy(arr.astype(np.float32)).to(device="cuda", dtype=torch.bfloat16).contiguous()
            elif dt == "f16":
                t = torch.from_numpy(arr.astype(np.float32)).to(device="cuda", dtype=torch.float16).contiguous()
            elif dt == "f32":
                t = torch.from_numpy(arr.astype(np.float32)).to(device="cuda", dtype=torch.float32).contiguous()
            elif dt == "i32":
                t = torch.from_numpy(arr.astype(np.int32)).to(device="cuda", dtype=torch.int32).contiguous()
            elif dt == "i8":
                t = torch.from_numpy(arr.astype(np.int8)).to(device="cuda", dtype=torch.int8).contiguous()
            else:
                raise ValueError(f"Unsupported dtype {dt}")
            return t

        for p in prog.inputs:
            if not p.shape:
                val = inputs_np[p.name]
                if p.dtype == "i32":
                    argtypes.append(ctypes.c_int)
                    cvals.append(int(val))
                else:
                    argtypes.append(ctypes.c_float)
                    cvals.append(float(val))
            else:
                t = _np_to_torch_gpu(inputs_np[p.name], p.dtype)
                keep_tensors.append(t)
                argtypes.append(ctypes.c_void_p)
                cvals.append(ctypes.c_void_p(t.data_ptr()))

        for p in prog.outputs:
            sh = tuple(int(d) if d.isdigit() else int(dims[d]) for d in p.shape)
            tdt = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16, "i32": torch.int32}[p.dtype]
            t = torch.zeros(sh, device="cuda", dtype=tdt)
            keep_tensors.append(t)
            out_tensors[p.name] = (t, p.dtype)
            argtypes.append(ctypes.c_void_p)
            cvals.append(ctypes.c_void_p(t.data_ptr()))

        for d in tp.dims:
            argtypes.append(ctypes.c_int)
            cvals.append(int(dims[d]))

        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
        rc = fn(*cvals)
        assert rc == 0, f"CUDA launch/sync failed with cudaError={rc}"
        outs_np = {nm: t.float().cpu().numpy() for nm, (t, _) in out_tensors.items()}
        return outs_np, cu_src, km


def _run_cpu_interp_ref(src: str, inputs_np: Dict[str, np.ndarray], dims: Dict[str, int]) -> Dict[str, np.ndarray]:
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    # Round bf16 inputs identically to GPU bfloat16
    inp_flat: Dict[str, Any] = {}
    for p in prog.inputs:
        if not p.shape:
            inp_flat[p.name] = int(inputs_np[p.name]) if p.dtype == "i32" else float(inputs_np[p.name])
        else:
            arr = inputs_np[p.name]
            if p.dtype == "bf16":
                u32 = arr.astype(np.float32).view(np.uint32)
                # RNE to bf16
                rounding = 0x7FFF + ((u32 >> 16) & 1)
                bf = ((u32 + rounding) & 0xFFFF0000).view(np.float32)
                inp_flat[p.name] = bf.reshape(-1).tolist()
            elif p.dtype == "f16":
                inp_flat[p.name] = arr.astype(np.float16).astype(np.float32).reshape(-1).tolist()
            elif p.dtype == "i32":
                inp_flat[p.name] = arr.astype(np.int32).reshape(-1).tolist()
            else:
                inp_flat[p.name] = arr.astype(np.float32).reshape(-1).tolist()
    outs = interpret_bean(tp, inp_flat, dims)
    res: Dict[str, np.ndarray] = {}
    for p in prog.outputs:
        sh = tuple(int(d) if d.isdigit() else int(dims[d]) for d in p.shape)
        res[p.name] = np.array(outs[p.name], dtype=np.float32).reshape(sh)
    return res


def _bf16_round_np(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) & 0xFFFF0000).view(np.float32)


def _ref_block_indirect_attn(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, BlkIdx: np.ndarray,
    *, B_blk: int, M_log: int, scale: float, layout: str = "BHSD",
    q_blk: Optional[int] = None, off_shift: int = 0, pre_clamp_nb: Optional[int] = None,
) -> np.ndarray:
    """Exact NumPy/FP64 reference matching Bean's clamp_idx block-indirect attention semantics."""
    Qf = _bf16_round_np(Q).astype(np.float64)
    Kf = _bf16_round_np(K).astype(np.float64)
    Vf = _bf16_round_np(V).astype(np.float64)
    if layout == "BHSD":
        Bsz, H, N, D = Qf.shape
        M_phys = Kf.shape[2]
    else:
        Bsz, N, H, D = Qf.shape
        M_phys = Kf.shape[1]
    out = np.zeros_like(Qf)
    for b in range(Bsz):
        for h in range(H):
            for q in range(N):
                q_vec = Qf[b, h, q] if layout == "BHSD" else Qf[b, q, h]
                scores = np.empty(M_log, dtype=np.float64)
                vals = np.empty((M_log, D), dtype=np.float64)
                for c in range(M_log):
                    kb = c // B_blk
                    off = (c % B_blk) if B_blk > 1 else 0
                    if q_blk is not None:
                        qb = min(max(q // q_blk, 0), BlkIdx.shape[2] - 1)
                        kb_c = min(max(kb, 0), BlkIdx.shape[3] - 1)
                        raw_b = int(BlkIdx[b, h, qb, kb_c])
                    else:
                        kb_c = min(max(kb, 0), BlkIdx.shape[2] - 1)
                        raw_b = int(BlkIdx[b, h, kb_c])
                    if pre_clamp_nb is not None:
                        raw_b = min(max(raw_b, 0), pre_clamp_nb - 1)
                    phys_c = raw_b * B_blk + off + off_shift
                    phys_c = min(max(phys_c, 0), M_phys - 1)
                    k_vec = Kf[b, h, phys_c] if layout == "BHSD" else Kf[b, phys_c, h]
                    v_vec = Vf[b, h, phys_c] if layout == "BHSD" else Vf[b, phys_c, h]
                    scores[c] = float(np.dot(q_vec, k_vec)) * scale
                    vals[c] = v_vec
                m = np.max(scores)
                w = np.exp(scores - m)
                o = (w[:, None] * vals).sum(axis=0) / w.sum()
                if layout == "BHSD":
                    out[b, h, q] = o
                else:
                    out[b, q, h] = o
    return out.astype(np.float32)


class TestBlockIndirectTC(unittest.TestCase):
    def test_1_p4_bhsd_bshd_all_block_sizes_and_neg_oob_blkidx(self) -> None:
        """Pattern-4 `use_q_reg_res` across B in {1, 4, 8, 16, 32}, BHSD & BSHD, negative/OOB BlkIdx,
        `pipe_3slab` & `dbl_4slab` & `sync_2slab`, non-divisible tail M_log, and affine off shift."""
        rng = np.random.default_rng(2026)
        Bsz, H, N, M_phys, D = 1, 2, 32, 96, 64
        M_log = 70  # Non-divisible by bc_mq=32 -> exercises BOTH full-tile unpredicated AND tail predication!
        scale = 1.0 / math.sqrt(D)
        Q_bhsd = rng.standard_normal((Bsz, H, N, D)).astype(np.float32) * 0.5
        K_bhsd = rng.standard_normal((Bsz, H, M_phys, D)).astype(np.float32) * 0.5
        V_bhsd = rng.standard_normal((Bsz, H, M_phys, D)).astype(np.float32) * 0.5

        configs = [
            (1, "BHSD", "pipe_3slab", 0, False),
            (4, "BHSD", "pipe_3slab", 0, False),
            (8, "BHSD", "dbl_4slab", 0, False),
            (16, "BSHD", "pipe_3slab", 0, False),
            (32, "BSHD", "dbl_4slab", 0, False),
            (16, "BHSD", "sync_2slab", 1, True),  # affine off shift + inner clamp_idx(BlkIdx, NB)
        ]

        for B_blk, layout, kv_mode, off_shift, use_inner_nb in configs:
            with self.subTest(B=B_blk, layout=layout, kv_mode=kv_mode, shift=off_shift, inner_nb=use_inner_nb):
                nb_phys = M_phys // B_blk
                n_blk_log = (M_log + B_blk - 1) // B_blk
                blk_idx = rng.integers(0, nb_phys, size=(Bsz, H, n_blk_log), dtype=np.int32)
                # Inject adversarial negative & OOB block indices!
                blk_idx[0, 0, 0] = -3
                blk_idx[0, 0, min(1, n_blk_log - 1)] = nb_phys + 17
                blk_idx[0, 1, -1] = -1

                shift_s = f" + {off_shift}" if off_shift else ""
                if B_blk == 1:
                    phys_let = f"let phys_c = clamp_idx(BlkIdx[b, h, c]{shift_s}, M_phys)"
                elif use_inner_nb:
                    phys_let = (
                        f"let kb = clamp_idx(floordiv(c, {B_blk}), N_BLK)\n"
                        f"          let off = c % {B_blk}\n"
                        f"          let phys_c = clamp_idx(clamp_idx(BlkIdx[b, h, kb], NB_PHYS) * {B_blk} + off{shift_s}, M_phys)"
                    )
                else:
                    phys_let = (
                        f"let kb = clamp_idx(c / {B_blk}, N_BLK)\n"
                        f"          let off = c % {B_blk}\n"
                        f"          let phys_c = clamp_idx(BlkIdx[b, h, kb] * {B_blk} + off{shift_s}, M_phys)"
                    )

                extra_nb_param = ", NB_PHYS: i32" if False else ""
                if layout == "BHSD":
                    q_s, k_s, v_s, o_s = "Q[b, h, q, :]", "K[b, h, phys_c, :]", "V[b, h, phys_c, :]", "O[b, h, q, d]"
                    q_ty, k_ty, v_ty, o_ty = "bf16[B, H, N, D]", "bf16[B, H, M_phys, D]", "bf16[B, H, M_phys, D]", "bf16[B, H, N, D]"
                    Q_in, K_in, V_in = Q_bhsd, K_bhsd, V_bhsd
                else:
                    q_s, k_s, v_s, o_s = "Q[b, q, h, :]", "K[b, phys_c, h, :]", "V[b, phys_c, h, :]", "O[b, q, h, d]"
                    q_ty, k_ty, v_ty, o_ty = "bf16[B, N, H, D]", "bf16[B, M_phys, H, D]", "bf16[B, M_phys, H, D]", "bf16[B, N, H, D]"
                    Q_in = np.transpose(Q_bhsd, (0, 2, 1, 3)).copy()
                    K_in = np.transpose(K_bhsd, (0, 2, 1, 3)).copy()
                    V_in = np.transpose(V_bhsd, (0, 2, 1, 3)).copy()

                blk_ty = "i32[B, H, M_log]" if B_blk == 1 else "i32[B, H, N_BLK]"
                nb_dummy = ", NB_buf: i32[NB_PHYS]" if use_inner_nb else ""
                src = f"""
bean p4_bi_{B_blk}_{layout.lower()}(
  Q: {q_ty}, K: {k_ty}, V: {v_ty},
  BlkIdx: {blk_ty}, DummyLog: f32[M_log]{nb_dummy}, scale: f32
) -> (O: {o_ty}) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..N {{
        let (m, l, o) = tile_fold c in 0..M_log using OnlineSoftmax(D) {{
          {phys_let}
          let s = contract({q_s}, {k_s}^T) * scale
          (lift_lse(s), {v_s})
        }}
        par d in 0..D {{ {o_s} := o[d] / l }}
      }}
    }}
  }}
}}
"""
                dims: Dict[str, int] = {"B": Bsz, "H": H, "N": N, "M_phys": M_phys, "M_log": M_log, "D": D}
                inps: Dict[str, Any] = {
                    "Q": Q_in, "K": K_in, "V": V_in, "BlkIdx": blk_idx,
                    "DummyLog": np.zeros(M_log, dtype=np.float32), "scale": scale,
                }
                if B_blk > 1:
                    dims["N_BLK"] = n_blk_log
                if use_inner_nb:
                    dims["NB_PHYS"] = nb_phys
                    inps["NB_buf"] = np.zeros(nb_phys, dtype=np.int32)

                sched_ov = {
                    "p0.tile_q": 32,
                    "f0.tile_chunk": 32,
                    "f0.mma_mode": "tc_mma",
                    "f0.smem_prec": "native",
                    "f0.q_resident": "reg",
                    "f0.head_dim_tile": 64,
                    "f0.kv_buf_mode": kv_mode,
                }
                outs_cu, cu_src, km = _compile_and_run_cuda(
                    src, sched_ov, inps, dims,
                    expect_tc_mma=True,
                    expect_cp_async=True,
                    expect_smem_names=("sBlk_k",),
                    expect_ptrs=("_Kh", "_Vh"),
                )
                # Verify sBlk_k is shared with V (no separate sBlk_v!) and sized to sk_stages
                sblk_decls = [s for s in _collect_kir_nodes(km.body, KDeclSmem) if s.name.startswith("sBlk")]
                self.assertEqual([s.name for s in sblk_decls], ["sBlk_k"])
                expected_stages = 1 if kv_mode == "sync_2slab" else 2
                self.assertEqual(sblk_decls[0].stages, expected_stages)

                if outs_cu:
                    ref = _ref_block_indirect_attn(
                        Q_in, K_in, V_in, blk_idx,
                        B_blk=B_blk, M_log=M_log, scale=scale, layout=layout,
                        off_shift=off_shift, pre_clamp_nb=(nb_phys if use_inner_nb else None),
                    )
                    err = float(np.max(np.abs(outs_cu["O"] - ref)))
                    self.assertLess(err, 2.5e-2, f"Max err {err} too large for B={B_blk} {layout} {kv_mode}")

    def test_2_p4_query_block_sparse_separability_and_q_smem_bwd2c(self) -> None:
        """Query-block-sparse `BlkIdx[b, h, q / BQ, c / B]`:
          - `BQ % tile_q == 0` -> `tc_mma` + `sBlk_k` + `_Kh`/`_Vh` (both `q_resident="reg"` and `q_resident="smem"`)
          - `BQ % tile_q != 0` -> clean FMA fallback
          - 2-contract `use_p4_bwd_2c_reg` with block-indirect K/V -> `tc_mma` + `sBlk_k`."""
        rng = np.random.default_rng(77)
        Bsz, H, N, M_phys, M_log, D = 1, 2, 64, 96, 64, 64
        BQ, BK = 32, 16
        NQ_BLK = N // BQ
        NK_BLK = M_log // BK
        nb_phys = M_phys // BK
        scale = 1.0 / math.sqrt(D)
        Q = rng.standard_normal((Bsz, H, N, D)).astype(np.float32) * 0.5
        K = rng.standard_normal((Bsz, H, M_phys, D)).astype(np.float32) * 0.5
        V = rng.standard_normal((Bsz, H, M_phys, D)).astype(np.float32) * 0.5
        blk_idx = rng.integers(0, nb_phys, size=(Bsz, H, NQ_BLK, NK_BLK), dtype=np.int32)
        blk_idx[0, 0, 0, 0] = -2
        blk_idx[0, 1, 1, -1] = nb_phys + 5

        src_qbs = f"""
bean p4_qbs(
  Q: bf16[B, H, N, D], K: bf16[B, H, M_phys, D], V: bf16[B, H, M_phys, D],
  BlkIdx: i32[B, H, NQ_BLK, NK_BLK], DummyLog: f32[M_log], scale: f32
) -> (O: bf16[B, H, N, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..N {{
        let qb = clamp_idx(q / {BQ}, NQ_BLK)
        let (m, l, o) = tile_fold c in 0..M_log using OnlineSoftmax(D) {{
          let kb = clamp_idx(c / {BK}, NK_BLK)
          let off = c % {BK}
          let phys_c = clamp_idx(BlkIdx[b, h, qb, kb] * {BK} + off, M_phys)
          let s = contract(Q[b, h, q, :], K[b, h, phys_c, :]^T) * scale
          (lift_lse(s), V[b, h, phys_c, :])
        }}
        par d in 0..D {{ O[b, h, q, d] := o[d] / l }}
      }}
    }}
  }}
}}
"""
        dims = {"B": Bsz, "H": H, "N": N, "M_phys": M_phys, "M_log": M_log, "D": D, "NQ_BLK": NQ_BLK, "NK_BLK": NK_BLK}
        inps = {"Q": Q, "K": K, "V": V, "BlkIdx": blk_idx, "DummyLog": np.zeros(M_log, dtype=np.float32), "scale": scale}
        ref = _ref_block_indirect_attn(Q, K, V, blk_idx, B_blk=BK, M_log=M_log, scale=scale, layout="BHSD", q_blk=BQ)

        # (a) BQ=32, tile_q=32 (32 % 32 == 0) -> reg-resident tc_mma
        outs_reg, _, _ = _compile_and_run_cuda(
            src_qbs,
            {"p0.tile_q": 32, "f0.tile_chunk": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg", "f0.head_dim_tile": 64, "f0.kv_buf_mode": "pipe_3slab"},
            inps, dims,
            expect_tc_mma=True, expect_cp_async=True, expect_smem_names=("sBlk_k",), expect_ptrs=("_Kh", "_Vh"),
        )
        if outs_reg:
            self.assertLess(float(np.max(np.abs(outs_reg["O"] - ref))), 2.5e-2)

        # (b) BQ=32, tile_q=32 -> q_resident="smem" tc_mma
        outs_smem, _, _ = _compile_and_run_cuda(
            src_qbs,
            {"p0.tile_q": 32, "f0.tile_chunk": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "smem", "f0.p_reuse": "reg_frag"},
            inps, dims,
            expect_tc_mma=True, expect_cp_async=True, expect_smem_names=("sBlk_k",), expect_ptrs=("_Kh_c0", "_Vh_mq"),
        )
        if outs_smem:
            self.assertLess(float(np.max(np.abs(outs_smem["O"] - ref))), 2.5e-2)

        # (c) BQ=32, tile_q=64 (32 % 64 != 0) -> MUST fall back cleanly to FMA (no KTcMmaGrid!)
        outs_fma, _, _ = _compile_and_run_cuda(
            src_qbs,
            {"p0.tile_q": 64, "f0.tile_chunk": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg"},
            inps, dims,
            expect_tc_mma=False, expect_cp_async=False,
        )
        if outs_fma:
            self.assertLess(float(np.max(np.abs(outs_fma["O"] - ref))), 2.5e-2)

        # (d) Pattern-4 `use_p4_bwd_2c_reg` (2-contract SumVec backward) with block-indirect K/V
        dO = rng.standard_normal((Bsz, H, N, D)).astype(np.float32) * 0.5
        LSE = rng.standard_normal((Bsz, H, N)).astype(np.float32) * 0.2
        Delta = rng.standard_normal((Bsz, H, N)).astype(np.float32) * 0.2
        blk_1d = blk_idx[:, :, 0, :].copy()
        src_bwd2c = f"""
bean p4_bwd2c_bi(
  Q: bf16[B, H, N, D], K: bf16[B, H, M_phys, D], V: bf16[B, H, M_phys, D],
  dO: bf16[B, H, N, D], LSE: f32[B, H, N], Delta: f32[B, H, N],
  BlkIdx: i32[B, H, NK_BLK], DummyLog: f32[M_log], scale: f32
) -> (dQ: bf16[B, H, N, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..N {{
        let dq_v = tile_fold c in 0..M_log using SumVec(D) {{
          let kb = clamp_idx(floordiv(c, {BK}), NK_BLK)
          let off = c % {BK}
          let phys_c = clamp_idx(BlkIdx[b, h, kb] * {BK} + off, M_phys)
          let s = contract(Q[b, h, q, :], K[b, h, phys_c, :]^T) * scale
          let p = exp(s - LSE[b, h, q])
          let dp = contract(dO[b, h, q, :], V[b, h, phys_c, :]^T)
          let ds = p * (dp - Delta[b, h, q]) * scale
          ds * K[b, h, phys_c, :]
        }}
        par d in 0..D {{ dQ[b, h, q, d] := dq_v[d] }}
      }}
    }}
  }}
}}
"""
        bwd_dims = {"B": Bsz, "H": H, "N": N, "M_phys": M_phys, "M_log": M_log, "D": D, "NK_BLK": NK_BLK}
        bwd_inps = {
            "Q": Q, "K": K, "V": V, "dO": dO, "LSE": LSE, "Delta": Delta,
            "BlkIdx": blk_1d, "DummyLog": np.zeros(M_log, dtype=np.float32), "scale": scale,
        }
        outs_bwd, _, _ = _compile_and_run_cuda(
            src_bwd2c,
            {"p0.tile_q": 32, "f0.tile_chunk": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg", "f0.head_dim_tile": 64, "f0.kv_buf_mode": "pipe_3slab"},
            bwd_inps, bwd_dims,
            expect_tc_mma=True, expect_cp_async=True, expect_smem_names=("sBlk_k",), expect_ptrs=("_Kh_0", "_Kh_1"),
        )
        if outs_bwd:
            # FP64 reference for dQ
            Qf, Kf, Vf, dOf = (_bf16_round_np(x).astype(np.float64) for x in (Q, K, V, dO))
            dq_ref = np.zeros_like(Qf)
            for b in range(Bsz):
                for h in range(H):
                    for c in range(M_log):
                        pc = min(max(int(blk_1d[b, h, c // BK]) * BK + (c % BK), 0), M_phys - 1)
                        s = (Qf[b, h] @ Kf[b, h, pc]) * scale
                        p = np.exp(s - LSE[b, h])
                        dp = dOf[b, h] @ Vf[b, h, pc]
                        ds = p * (dp - Delta[b, h]) * scale
                        dq_ref[b, h] += ds[:, None] * Kf[b, h, pc][None, :]
            dq_ref_f32 = dq_ref.astype(np.float32)
            self.assertTrue(
                np.allclose(outs_bwd["dQ"], dq_ref_f32, atol=2e-2, rtol=1.5e-2),
                f"dQ mismatch: max_abs={float(np.max(np.abs(outs_bwd['dQ'] - dq_ref_f32)))}, "
                f"max_ref={float(np.max(np.abs(dq_ref_f32)))}",
            )

    def test_3_par2d_sa_sb_block_indirect_trailing_trans_and_dual_axis(self) -> None:
        """Pattern-3 `par2d` GEMM:
          - Trailing-K `sA` (`sIdx_m`) + `sB` (`sIdx_n`) with B=8 and negative/OOB BlkIdx
          - Non-trailing-K (`trans_smem`) `A[k, phys_m]` and `B[k, phys_n]` (both clean B=16 and adversarial neg/OOB & B=4)
          - Dual-axis `BlkIdx[m / 64, n / 16]` (`tile_m=32,64` -> tc_mma; `K_BLK=48, tile_m=64` -> FMA fallback)."""
        rng = np.random.default_rng(123)
        M_log, N_log, M_phys, N_phys, K = 50, 50, 64, 64, 64
        BM_BLK, BN_BLK = 8, 16
        A = rng.standard_normal((M_phys, K)).astype(np.float32) * 0.5
        B = rng.standard_normal((N_phys, K)).astype(np.float32) * 0.5
        idx_m = rng.integers(0, M_phys // BM_BLK, size=((M_log + BM_BLK - 1) // BM_BLK,), dtype=np.int32)
        idx_n = rng.integers(0, N_phys // BN_BLK, size=((N_log + BN_BLK - 1) // BN_BLK,), dtype=np.int32)
        idx_m[0] = -2
        idx_n[-1] = N_phys // BN_BLK + 9

        # (a) Trailing-K sA + sB block-indirect
        src_tr = f"""
bean p3_bi_both(
  A: bf16[M_phys, K], B: bf16[N_phys, K],
  IdxM: i32[NBM], IdxN: i32[NBN]
) -> (C: f32[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let pm = clamp_idx(IdxM[clamp_idx(m / {BM_BLK}, NBM)] * {BM_BLK} + (m % {BM_BLK}), M_phys)
      let pn = clamp_idx(IdxN[clamp_idx(floordiv(n, {BN_BLK}), NBN)] * {BN_BLK} + (n % {BN_BLK}), N_phys)
      C[m, n] := contract(A[pm, :], B[pn, :]^T)
    }}
  }}
}}
"""
        dims_tr = {"M": M_log, "N": N_log, "M_phys": M_phys, "N_phys": N_phys, "K": K, "NBM": len(idx_m), "NBN": len(idx_n)}
        inps_tr = {"A": A, "B": B, "IdxM": idx_m, "IdxN": idx_n}
        outs_tr, _, _ = _compile_and_run_cuda(
            src_tr,
            {"p0.tile_m": 32, "p1.tile_n": 32, "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32, "c0.pipe_stages": 2},
            inps_tr, dims_tr,
            expect_tc_mma=True, expect_cp_async=True, expect_smem_names=("sIdx_m", "sIdx_n"),
        )
        if outs_tr:
            Af, Bf = _bf16_round_np(A).astype(np.float64), _bf16_round_np(B).astype(np.float64)
            pm_v = np.clip(idx_m[np.arange(M_log) // BM_BLK] * BM_BLK + (np.arange(M_log) % BM_BLK), 0, M_phys - 1)
            pn_v = np.clip(idx_n[np.arange(N_log) // BN_BLK] * BN_BLK + (np.arange(N_log) % BN_BLK), 0, N_phys - 1)
            ref_tr = (Af[pm_v] @ Bf[pn_v].T).astype(np.float32)
            self.assertLess(float(np.max(np.abs(outs_tr["C"] - ref_tr))), 5e-2)

        # (b) Non-trailing-K (`trans_smem`) B[k, phys_n] — clean B=16, adversarial neg/OOB B=16, and B=4
        B_t = rng.standard_normal((K, N_phys)).astype(np.float32) * 0.5
        A_norm = rng.standard_normal((M_log, K)).astype(np.float32) * 0.5
        for blk_sz, inject_bad in ((16, False), (16, True), (4, True)):
            with self.subTest(trans_smem_B=blk_sz, bad=inject_bad):
                nb_t = (N_log + blk_sz - 1) // blk_sz
                in_b = rng.integers(0, N_phys // blk_sz, size=(nb_t,), dtype=np.int32)
                if inject_bad:
                    in_b[0] = -1
                    in_b[-1] = N_phys // blk_sz + 4
                src_nt = f"""
bean p3_trans_bi_{blk_sz}(
  A: bf16[M, K], B: bf16[K, N_phys], IdxN: i32[NBN]
) -> (C: f32[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let pn = clamp_idx(IdxN[clamp_idx(n / {blk_sz}, NBN)] * {blk_sz} + (n % {blk_sz}), N_phys)
      C[m, n] := contract(A[m, :], B[:, pn])
    }}
  }}
}}
"""
                outs_nt, _, _ = _compile_and_run_cuda(
                    src_nt,
                    {"p0.tile_m": 32, "p1.tile_n": 32, "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32, "c0.pipe_stages": 2},
                    {"A": A_norm, "B": B_t, "IdxN": in_b},
                    {"M": M_log, "N": N_log, "N_phys": N_phys, "K": K, "NBN": nb_t},
                    expect_tc_mma=True, expect_cp_async=True, expect_smem_names=("sIdx_n",),
                )
                if outs_nt:
                    Af = _bf16_round_np(A_norm).astype(np.float64)
                    Btf = _bf16_round_np(B_t).astype(np.float64)
                    pn_v = np.clip(in_b[np.arange(N_log) // blk_sz] * blk_sz + (np.arange(N_log) % blk_sz), 0, N_phys - 1)
                    ref_nt = (Af @ Btf[:, pn_v]).astype(np.float32)
                    self.assertLess(float(np.max(np.abs(outs_nt["C"] - ref_nt))), 5e-2)

        # (c) Dual-axis `par2d`: `BlkIdx[m / KM, n / 16]`
        M_da, N_da = 64, 64
        A_da = rng.standard_normal((M_da, K)).astype(np.float32) * 0.5
        for km_blk, tile_m_req, expect_tc in ((64, 32, True), (48, 64, False)):
            with self.subTest(dual_km=km_blk, tile_m=tile_m_req, expect_tc=expect_tc):
                nmb = (M_da + km_blk - 1) // km_blk
                nnb = N_da // 16
                bi_da = rng.integers(0, N_phys // 16, size=(nmb, nnb), dtype=np.int32)
                src_da = f"""
bean p3_dual_bi(
  A: bf16[M, K], B: bf16[N_phys, K], BlkIdx: i32[NMB, NNB]
) -> (C: f32[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let mb = clamp_idx(m / {km_blk}, NMB)
      let nb = clamp_idx(n / 16, NNB)
      let off = n % 16
      let pn = clamp_idx(BlkIdx[mb, nb] * 16 + off, N_phys)
      C[m, n] := contract(A[m, :], B[pn, :]^T)
    }}
  }}
}}
"""
                outs_da, _, _ = _compile_and_run_cuda(
                    src_da,
                    {"p0.tile_m": tile_m_req, "p1.tile_n": 32, "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32},
                    {"A": A_da, "B": B, "BlkIdx": bi_da},
                    {"M": M_da, "N": N_da, "N_phys": N_phys, "K": K, "NMB": nmb, "NNB": nnb},
                    expect_tc_mma=expect_tc, expect_cp_async=expect_tc,
                    expect_smem_names=(("sIdx_n",) if expect_tc else ()),
                )
                if outs_da:
                    Af = _bf16_round_np(A_da).astype(np.float64)
                    Bf = _bf16_round_np(B).astype(np.float64)
                    ref_da = np.zeros((M_da, N_da), dtype=np.float32)
                    for mi in range(M_da):
                        for ni in range(N_da):
                            pn = min(max(int(bi_da[mi // km_blk, ni // 16]) * 16 + (ni % 16), 0), N_phys - 1)
                            ref_da[mi, ni] = float(np.dot(Af[mi], Bf[pn]))
                    self.assertLess(float(np.max(np.abs(outs_da["C"] - ref_da))), 5e-2)

    def test_4_p2_sparse_k_tile_fold_gemm_2d_and_1d(self) -> None:
        """Pattern-2 sparse-K `tile_fold` GEMM (`use_tc_p2`):
          - 2D `par m { par n { tile_fold bk { let k0 = clamp_idx(BlkIdx[bk], NB) * 32; contract(A[m, k0..k0+32], B[n, k0..k0+32]^T) } } }` -> `tc_mma` + parity
          - Non-multiple `B = 24` (`24 % 16 != 0`) -> clean FMA fallback + parity
          - 1D `par t { tile_fold v { let k0 = clamp_idx(BlkIdx[v / 32], NB) * 32; contract(A[t, k0..k0+32], B[v, k0..k0+32]^T) } }` -> `tc_mma` + parity."""
        rng = np.random.default_rng(999)
        M, N, K_phys, N_ACT = 48, 48, 160, 4
        A = rng.standard_normal((M, K_phys)).astype(np.float32) * 0.5
        B = rng.standard_normal((N, K_phys)).astype(np.float32) * 0.5

        for B_k, expect_tc in ((32, True), (24, False)):
            with self.subTest(sparse_k_2d_B=B_k, expect_tc=expect_tc):
                nb_k = K_phys // B_k
                blk_k = np.array([-1, 0, nb_k - 1, nb_k + 10], dtype=np.int32)
                src_sk2d = f"""
bean p2_sparse_k_gemm_{B_k}(
  A: bf16[M, K_phys], B: bf16[N, K_phys],
  BlkIdx: i32[N_ACT], NB_buf: i32[NB]
) -> (C: f32[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let acc = tile_fold bk in 0..N_ACT using Sum {{
        let k0 = clamp_idx(BlkIdx[bk], NB) * {B_k}
        contract(A[m, k0..k0 + {B_k}], B[n, k0..k0 + {B_k}]^T)
      }}
      C[m, n] := acc
    }}
  }}
}}
"""
                dims_sk = {"M": M, "N": N, "K_phys": K_phys, "N_ACT": N_ACT, "NB": nb_k}
                inps_sk = {"A": A, "B": B, "BlkIdx": blk_k, "NB_buf": np.zeros(nb_k, dtype=np.int32)}
                outs_sk, _, _ = _compile_and_run_cuda(
                    src_sk2d,
                    {"p0.tile_m": 32, "f0.tile_chunk": 32, "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32, "f0.pipe_stages": 2},
                    inps_sk, dims_sk,
                    expect_tc_mma=expect_tc, expect_cp_async=expect_tc,
                )
                if outs_sk:
                    Af, Bf = _bf16_round_np(A).astype(np.float64), _bf16_round_np(B).astype(np.float64)
                    ref = np.zeros((M, N), dtype=np.float64)
                    for b_i in range(N_ACT):
                        k0 = min(max(int(blk_k[b_i]), 0), nb_k - 1) * B_k
                        k1 = min(k0 + B_k, K_phys)
                        ref += Af[:, k0:k1] @ Bf[:, k0:k1].T
                    self.assertLess(float(np.max(np.abs(outs_sk["C"] - ref.astype(np.float32)))), 6e-2)

        # 1D Pattern-2 `tile_fold v` with tile-uniform `k0 = clamp_idx(BlkIdx[v / 32], NB) * 32`
        T_1d, V_1d = 32, 64
        B_1d = 32
        nb_1d = K_phys // B_1d
        nv_blk = V_1d // 32
        A_1d = rng.standard_normal((T_1d, K_phys)).astype(np.float32) * 0.5
        W_1d = rng.standard_normal((V_1d, K_phys)).astype(np.float32) * 0.5
        blk_1d = np.array([2, -5], dtype=np.int32)
        src_sk1d = f"""
bean p2_sparse_k_1d(
  A: bf16[T, K_phys], W: bf16[V, K_phys],
  BlkIdx: i32[NV_BLK], NB_buf: i32[NB]
) -> (Y: f32[T]) {{
  par t in 0..T {{
    let acc = tile_fold v in 0..V using Sum {{
      let k0 = clamp_idx(BlkIdx[clamp_idx(v / 32, NV_BLK)], NB) * {B_1d}
      contract(A[t, k0..k0 + {B_1d}], W[v, k0..k0 + {B_1d}]^T)
    }}
    Y[t] := acc
  }}
}}
"""
        outs_1d, _, _ = _compile_and_run_cuda(
            src_sk1d,
            {"p0.tile_m": 32, "f0.tile_chunk": 32, "f0.split_v": 1, "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "c0.tile_k": 32},
            {"A": A_1d, "W": W_1d, "BlkIdx": blk_1d, "NB_buf": np.zeros(nb_1d, dtype=np.int32)},
            {"T": T_1d, "V": V_1d, "K_phys": K_phys, "NV_BLK": nv_blk, "NB": nb_1d},
            expect_tc_mma=True, expect_cp_async=True,
        )
        if outs_1d:
            Af, Wf = _bf16_round_np(A_1d).astype(np.float64), _bf16_round_np(W_1d).astype(np.float64)
            ref_1d = np.zeros(T_1d, dtype=np.float64)
            for vi in range(V_1d):
                k0 = min(max(int(blk_1d[vi // 32]), 0), nb_1d - 1) * B_1d
                k1 = min(k0 + B_1d, K_phys)
                ref_1d += Af[:, k0:k1] @ Wf[vi, k0:k1]
            self.assertLess(float(np.max(np.abs(outs_1d["Y"] - ref_1d.astype(np.float32)))), 8e-2)

    def test_5_zero_regression_non_block_indirect_fingerprints(self) -> None:
        """Standard non-block-indirect kernels must never declare `sBlk*` or `sIdx_n` and remain deterministic."""
        for ex in ("examples/bf16_linear_gelu.bean", "examples/flash_attn_fwd.bean", "examples/flce_fwd.bean"):
            prog = parse_bean_file(str(ROOT / ex))
            tp = typecheck_program(prog)
            sc = derive_schedule_schema(tp, target="cuda")
            dvec = sc.default_vector()
            dsched = sc.unpack(dvec)
            km = lower_typed_program(tp, "cuda", dsched, dvec)
            smems = {s.name for s in _collect_kir_nodes(km.body, KDeclSmem)}
            self.assertFalse(any(n.startswith("sBlk") or n == "sIdx_n" for n in smems), f"Unexpected {smems} in {ex}")
            fp1 = kernel_ir_fingerprint(km)
            km2 = lower_typed_program(tp, "cuda", dsched, dvec)
            self.assertEqual(fp1, kernel_ir_fingerprint(km2))

    def test_6_p2_fold_local_let_scoping_and_pruned_knobs(self) -> None:
        """Regression tests for Pattern-2 fold-local `let` scoping (`col_var` & `unhoisted_locals`)
        and pruned singleton schedule knobs (`c0.tile_k`, `c0.swz_B`, `c0.unroll`) under `c0.mma_mode='tc_mma'`."""
        rng = np.random.default_rng(530)

        # (a) 2D sparse-K tile_fold with uneliminated fold-local `let e = clamp_idx(Exp[bk], E)` in `A[e, m, k0..k0+16]`
        E_sz, M_sz, N_sz, K_phys, N_ACT = 3, 32, 32, 64, 3
        NB_k = K_phys // 16
        A_e = rng.standard_normal((E_sz, M_sz, K_phys)).astype(np.float32) * 0.5
        B_e = rng.standard_normal((N_sz, K_phys)).astype(np.float32) * 0.5
        Exp_idx = np.array([2, -1, 5], dtype=np.int32)
        BlkK = np.array([1, 3, 0], dtype=np.int32)
        src_2d_e = """
bean p2_fold_local_e(
  A: bf16[E, M, K_phys], B: bf16[N, K_phys],
  Exp: i32[N_ACT], BlkIdx: i32[N_ACT], NB_buf: i32[NB]
) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let acc = tile_fold bk in 0..N_ACT using Sum {
        let e = clamp_idx(Exp[bk], E)
        let k0 = clamp_idx(BlkIdx[bk], NB) * 16
        contract(A[e, m, k0..k0 + 16], B[n, k0..k0 + 16]^T)
      }
      C[m, n] := acc
    }
  }
}
"""
        dims_a = {"E": E_sz, "M": M_sz, "N": N_sz, "K_phys": K_phys, "N_ACT": N_ACT, "NB": NB_k}
        inps_a = {"A": A_e, "B": B_e, "Exp": Exp_idx, "BlkIdx": BlkK, "NB_buf": np.zeros(NB_k, dtype=np.int32)}
        outs_a, _, _ = _compile_and_run_cuda(
            src_2d_e,
            {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"},
            inps_a, dims_a,
            expect_tc_mma=False, expect_cp_async=False,
        )
        # Also verify CPU compilation via emit_cpu + Bean interpreter parity
        prog_a = parse_bean_source(src_2d_e)
        tp_a = typecheck_program(prog_a)
        sc_a_cpu = derive_schedule_schema(tp_a, target="cpu")
        km_a_cpu = lower_typed_program(tp_a, "cpu", sc_a_cpu.unpack(sc_a_cpu.default_vector()), sc_a_cpu.default_vector())
        self.assertIn("void p2_fold_local_e", emit_cpu(km_a_cpu, km_a_cpu.name))
        if outs_a:
            Af, Bf = _bf16_round_np(A_e).astype(np.float64), _bf16_round_np(B_e).astype(np.float64)
            ref_a = np.zeros((M_sz, N_sz), dtype=np.float64)
            for bk in range(N_ACT):
                ev = min(max(int(Exp_idx[bk]), 0), E_sz - 1)
                k0 = min(max(int(BlkK[bk]), 0), NB_k - 1) * 16
                ref_a += Af[ev, :, k0 : k0 + 16] @ Bf[:, k0 : k0 + 16].T
            self.assertLess(float(np.max(np.abs(outs_a["C"] - ref_a.astype(np.float32)))), 4e-2)

        # (b) 2D sparse-K tile_fold with bk-dependent `let pm = clamp_idx(BlkM[bk, clamp_idx(m/8, MB)]*8 + m%8, Mp)`
        Mp_sz = 48
        MB_sz = M_sz // 8
        A_pm = rng.standard_normal((Mp_sz, K_phys)).astype(np.float32) * 0.5
        BlkM = rng.integers(0, Mp_sz // 8, size=(N_ACT, MB_sz), dtype=np.int32)
        BlkM[0, 0] = -1
        BlkM[-1, -1] = Mp_sz // 8 + 3
        src_2d_pm = """
bean p2_fold_local_pm(
  A: bf16[Mp, K_phys], B: bf16[N, K_phys],
  BlkM: i32[N_ACT, MB], BlkIdx: i32[N_ACT], NB_buf: i32[NB]
) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let acc = tile_fold bk in 0..N_ACT using Sum {
        let pm = clamp_idx(BlkM[bk, clamp_idx(m / 8, MB)] * 8 + (m % 8), Mp)
        let k0 = clamp_idx(BlkIdx[bk], NB) * 16
        contract(A[pm, k0..k0 + 16], B[n, k0..k0 + 16]^T)
      }
      C[m, n] := acc
    }
  }
}
"""
        dims_b = {"M": M_sz, "Mp": Mp_sz, "MB": MB_sz, "N": N_sz, "K_phys": K_phys, "N_ACT": N_ACT, "NB": NB_k}
        inps_b = {"A": A_pm, "B": B_e, "BlkM": BlkM, "BlkIdx": BlkK, "NB_buf": np.zeros(NB_k, dtype=np.int32)}
        outs_b, _, _ = _compile_and_run_cuda(
            src_2d_pm,
            {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"},
            inps_b, dims_b,
            expect_tc_mma=False, expect_cp_async=False,
        )
        if outs_b:
            Af, Bf = _bf16_round_np(A_pm).astype(np.float64), _bf16_round_np(B_e).astype(np.float64)
            ref_b = np.zeros((M_sz, N_sz), dtype=np.float64)
            for bk in range(N_ACT):
                k0 = min(max(int(BlkK[bk]), 0), NB_k - 1) * 16
                pm_v = np.clip(BlkM[bk, np.arange(M_sz) // 8] * 8 + (np.arange(M_sz) % 8), 0, Mp_sz - 1)
                ref_b += Af[pm_v, k0 : k0 + 16] @ Bf[:, k0 : k0 + 16].T
            self.assertLess(float(np.max(np.abs(outs_b["C"] - ref_b.astype(np.float32)))), 4e-2)

        # (c) 1D `par t { tile_fold v { let e = clamp_idx(Exp[v], E); contract(A[e, t, 0..16], B[v, 0..16]^T) } }`
        # unpacked directly from `derive_schedule_schema(tp, "cuda")` with `c0.mma_mode="tc_mma"` (no KeyError!).
        T_sz, V_sz = 32, 32
        A_1e = rng.standard_normal((E_sz, T_sz, K_phys)).astype(np.float32) * 0.5
        B_1e = rng.standard_normal((V_sz, K_phys)).astype(np.float32) * 0.5
        Exp_v = rng.integers(-1, E_sz + 2, size=(V_sz,), dtype=np.int32)
        src_1d_e = """
bean p2_1d_fold_local_e(
  A: bf16[E, T, K_phys], B: bf16[V, K_phys], Exp: i32[V]
) -> (Y: f32[T]) {
  par t in 0..T {
    let acc = tile_fold v in 0..V using Sum {
      let e = clamp_idx(Exp[v], E)
      contract(A[e, t, 0..16], B[v, 0..16]^T)
    }
    Y[t] := acc
  }
}
"""
        dims_c = {"E": E_sz, "T": T_sz, "V": V_sz, "K_phys": K_phys}
        inps_c = {"A": A_1e, "B": B_1e, "Exp": Exp_v}
        prog_c = parse_bean_source(src_1d_e)
        tp_c = typecheck_program(prog_c)
        sc_c = derive_schedule_schema(tp_c, target="cuda")
        # Explicitly unpack directly from schema and force c0.mma_mode="tc_mma" without supplying pruned knobs!
        sched_c = sc_c.unpack(sc_c.default_vector())
        sched_c["c0.mma_mode"] = "tc_mma"
        km_c_direct = lower_typed_program(tp_c, "cuda", sched_c, sc_c.pack(sched_c))
        self.assertEqual(len(_collect_kir_nodes(km_c_direct.body, KTcMmaGrid)), 0)
        outs_c, _, _ = _compile_and_run_cuda(
            src_1d_e,
            {"c0.mma_mode": "tc_mma"},
            inps_c, dims_c,
            expect_tc_mma=False, expect_cp_async=False,
        )
        # Verify CPU lowering + compile-free emission too
        sc_c_cpu = derive_schedule_schema(tp_c, target="cpu")
        km_c_cpu = lower_typed_program(tp_c, "cpu", sc_c_cpu.unpack(sc_c_cpu.default_vector()), sc_c_cpu.default_vector())
        self.assertIn("void p2_1d_fold_local_e", emit_cpu(km_c_cpu, km_c_cpu.name))
        if outs_c:
            Af, Bf = _bf16_round_np(A_1e).astype(np.float64), _bf16_round_np(B_1e).astype(np.float64)
            ref_c = np.zeros(T_sz, dtype=np.float64)
            for vi in range(V_sz):
                ev = min(max(int(Exp_v[vi]), 0), E_sz - 1)
                ref_c += Af[ev, :, :16] @ Bf[vi, :16]
            self.assertLess(float(np.max(np.abs(outs_c["Y"] - ref_c.astype(np.float32)))), 4e-2)

        # (d) Direct width-16 1D `use_tc_p2` with pruned `c0.tile_k` unpacked straight from schema -> `tc_mma` + no KeyError!
        src_1d_w16 = """
bean p2_1d_w16_pruned(
  A: bf16[T, K_phys], B: bf16[V, K_phys]
) -> (Y: f32[T]) {
  par t in 0..T {
    let acc = tile_fold v in 0..V using Sum {
      contract(A[t, 0..16], B[v, 0..16]^T)
    }
    Y[t] := acc
  }
}
"""
        outs_d, _, _ = _compile_and_run_cuda(
            src_1d_w16,
            {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"},
            {"A": A_1e[0], "B": B_1e},
            {"T": T_sz, "V": V_sz, "K_phys": K_phys},
            expect_tc_mma=True, expect_cp_async=True,
        )
        if outs_d:
            Af, Bf = _bf16_round_np(A_1e[0]).astype(np.float64), _bf16_round_np(B_1e).astype(np.float64)
            ref_d = (Af[:, :16] @ Bf[:, :16].T).sum(axis=1).astype(np.float32)
            self.assertLess(float(np.max(np.abs(outs_d["Y"] - ref_d))), 4e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
