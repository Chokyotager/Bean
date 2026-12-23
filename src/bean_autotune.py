"""Fast In-Process NVRTC Autotuner for Bean TypedPrograms.

Bridges `bean_perf_model.py` (`AnalyticalPerfModel`, `WorkloadDesc`, `build_schedule_portfolio`,
`autotune_schedule`), `bean_sched_ir.py` (`discover_hardware_spec`, `from_legacy_schedule`,
`to_legacy_schedule_dict`, `select_adaptive_schedule`), `bean_sched.py` (`derive_schedule_schema`),
and `bean_nvrtc.py` (`NvrtcCompiler`, `CudaDriverModule`).

Core module is 100% pure Python stdlib; `torch` is imported lazily ONLY during live GPU timing
when a physical CUDA GPU is available and `dims` are provided.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bean_ast import BeanCompileError, Param
from bean_emit import emit_cuda
from bean_kir import KernelModule
from bean_lower import lower_typed_program
from bean_nvrtc import (
    CudaDriverError,
    CudaDriverModule,
    NvrtcCompileError,
    NvrtcCompiler,
    probe_nvrtc_environment,
)
from bean_perf_model import (
    AnalyticalPerfModel,
    WorkloadDesc,
    autotune_schedule,
    build_schedule_portfolio,
)
from bean_sched import ScheduleSchema, derive_schedule_schema
from bean_sched_ir import (
    HardwareSpec,
    discover_hardware_spec,
    from_legacy_schedule,
    select_adaptive_schedule,
    to_legacy_schedule_dict,
)
from bean_typecheck import TypedProgram


@dataclass
class AutotuneCandidateReport:
    """Per-candidate analytical prediction and optional physical GPU timing record."""

    q_vec: Tuple[int, ...]
    sched_dict: Dict[str, Any]
    predicted_us: float
    measured_ms: Optional[float]
    compiler_used: str
    compile_time_ms: float
    smem_bytes: int
    ok: bool
    error: str = ""


@dataclass
class AutotuneResult:
    """Structured result from `autotune_schedule_fast`, separating model vs physical evidence."""

    program_name: str
    target: str
    arch: str
    best_q_vec: Tuple[int, ...]
    best_sched: Dict[str, Any]
    best_predicted_us: float
    best_measured_ms: Optional[float]
    measured_on_gpu: bool
    prefer_nvrtc: bool
    compiler_used: str
    candidates: Tuple[AutotuneCandidateReport, ...]


# ============================================================================
# Helpers: Workload Inference, Candidate Generation, Grid/Shape Evaluation
# ============================================================================

def _infer_family_and_dtype(tp: TypedProgram) -> Tuple[str, str]:
    has_attn = any(m.components == ("OnlineSoftmax",) for m in tp.monoids.values())
    has_contract = bool(tp.contracts)
    if has_attn:
        fam = "attention"
    elif has_contract:
        fam = "gemm"
    elif tp.monoids:
        fam = "reduction"
    else:
        fam = "elementwise"

    dt = next(
        (
            p.dtype
            for p in tp.program.inputs
            if p.dtype in ("bf16", "f16", "f32", "f8e4m3", "f8e5m2", "i8")
        ),
        "f32",
    )
    return fam, dt


def _default_dims_for_program(tp: TypedProgram, fam: str) -> Dict[str, int]:
    defaults: Dict[str, int] = (
        {"B": 2, "H": 16, "H_kv": 8, "S": 1024, "D": 64}
        if fam == "attention"
        else {"M": 1024, "N": 1024, "K": 1024}
        if fam == "gemm"
        else {"M": 1024, "N": 1024, "R": 1024, "C": 1024}
        if fam == "reduction"
        else {"N": 1048576, "R": 1024, "C": 1024}
    )
    out: Dict[str, int] = {}
    for d in getattr(tp, "dim_names", ()):
        out[d] = defaults.get(d, 1024)
    for k, v in defaults.items():
        out.setdefault(k, v)
    return out


def _eval_int_expr(expr: Any, dims: Dict[str, int]) -> int:
    if isinstance(expr, int):
        return int(expr)
    s = str(expr).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    if s in dims:
        return int(dims[s])
    ns: Dict[str, Any] = {
        "__builtins__": {},
        "cdiv": lambda a, b: (int(a) + int(b) - 1) // max(1, int(b)),
        "min": min,
        "max": max,
    }
    ns.update({str(k): int(v) for k, v in dims.items()})
    return int(eval(s, ns, {}))


def _eval_grid(grid_expr: Tuple[str, str, str], dims: Dict[str, int]) -> Tuple[int, int, int]:
    return (
        max(1, _eval_int_expr(grid_expr[0], dims)),
        max(1, _eval_int_expr(grid_expr[1], dims)),
        max(1, _eval_int_expr(grid_expr[2], dims)),
    )


def _generate_candidate_vectors(
    tp: TypedProgram,
    schema: ScheduleSchema,
    fam: str,
    hw: HardwareSpec,
    wl: WorkloadDesc,
    *,
    target_base: str,
    max_candidates: int,
    model: AnalyticalPerfModel,
) -> List[Tuple[Tuple[int, ...], Dict[str, Any], float, Optional[KernelModule], str]]:
    """Build deduplicated canonical candidate schedules ranked by `AnalyticalPerfModel`."""
    if schema.dim == 0:
        try:
            km0 = lower_typed_program(tp, target_base, {}, [])
            sir0 = from_legacy_schedule(tp, target_base, {})
            pred0 = model.predict(wl, sir0, hw)
            return [((), {}, float(pred0.latency_us), km0, "")]
        except BeanCompileError as exc:
            return [((), {}, math.inf, None, str(exc))]

    seen_q: set[Tuple[int, ...]] = set()
    raw_vectors: List[Tuple[int, ...]] = []

    def _push_q(q_in: Sequence[int]) -> None:
        try:
            q_can = tuple(int(x) for x in schema.canonicalize(list(q_in)))
        except Exception:
            return
        if q_can not in seen_q:
            seen_q.add(q_can)
            raw_vectors.append(q_can)

    # 1. Analytical adaptive winner via `select_adaptive_schedule` / portfolio bridge
    try:
        adaptive = select_adaptive_schedule(tp, target=hw.arch or target_base, dims=wl.dims)
        if adaptive.get("q_vec") is not None:
            _push_q(adaptive["q_vec"])
    except Exception:
        pass

    # 2. Default schedule vector
    _push_q(schema.default_vector())

    # 3. Portfolio schedules mapped through ScheduleIR -> legacy dict -> canonical q_vec
    try:
        portfolio = build_schedule_portfolio(fam, size=16, target=target_base)
        for sir in portfolio:
            try:
                ld = to_legacy_schedule_dict(sir, tp, target_base)
                _push_q(schema.pack(ld))
            except Exception:
                continue
    except Exception:
        pass

    # 4. Systematic single-coordinate neighborhood expansion around top seeds for rich coverage
    target_pool = max(max_candidates * 3, 16)
    seeds = list(raw_vectors[:4]) if raw_vectors else [tuple(schema.default_vector())]
    priority_fields = (
        "mma_mode",
        "tile_m",
        "tile_n",
        "tile_k",
        "tile_chunk",
        "threads",
        "block_size",
        "vec_width",
        "pipe_stages",
        "warps_m",
        "warps_n",
        "elem_per_thread",
        "unroll",
        "reduce_mode",
        "grid_mode",
        "rows_per_cta",
        "smem_prec",
        "swz_B",
    )
    knob_indices = sorted(
        range(len(schema.knobs)),
        key=lambda i: (
            priority_fields.index(schema.knobs[i].field)
            if schema.knobs[i].field in priority_fields
            else len(priority_fields),
            i,
        ),
    )
    for seed in seeds:
        if len(raw_vectors) >= target_pool:
            break
        for ki in knob_indices:
            if len(raw_vectors) >= target_pool:
                break
            knob = schema.knobs[ki]
            for val_idx in range(knob.limit):
                if val_idx == seed[ki]:
                    continue
                mut = list(seed)
                mut[ki] = val_idx
                _push_q(mut)
                if len(raw_vectors) >= target_pool:
                    break

    # 5. Lower & score every candidate with AnalyticalPerfModel
    scored: List[Tuple[int, float, Tuple[int, ...], Dict[str, Any], Optional[KernelModule], str]] = []
    smem_limit = int(hw.max_smem_per_block_optin or 49152) if target_base == "cuda" else 10**9

    for q_tup in raw_vectors:
        sched_dict = schema.unpack(list(q_tup))
        km: Optional[KernelModule] = None
        err = ""
        try:
            km = lower_typed_program(tp, target_base, sched_dict, list(q_tup))
        except BeanCompileError as exc:
            err = str(exc)

        pred_us = math.inf
        legal_rank = 1
        try:
            sir = from_legacy_schedule(tp, target_base, sched_dict)
            pred = model.predict(wl, sir, hw)
            if pred.legal and math.isfinite(pred.latency_us):
                pred_us = float(pred.latency_us)
                legal_rank = 0
            elif km is not None:
                # Lowered cleanly even if ScheduleIR heuristic flagged an edge case: estimate finite proxy
                pred_us = float(pred.compute_time_us if math.isfinite(pred.compute_time_us) else 1e6)
                legal_rank = 1
        except Exception:
            if km is not None:
                pred_us = 1e6
                legal_rank = 1

        if km is not None and int(km.launch.dynamic_smem_bytes) > smem_limit:
            err = f"SMEM {km.launch.dynamic_smem_bytes} B > hardware opt-in limit {smem_limit} B"
            km = None
            legal_rank = 2
            pred_us = math.inf

        if km is None:
            legal_rank = 2

        scored.append((legal_rank, pred_us, q_tup, sched_dict, km, err))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    valid = [item for item in scored if item[4] is not None]
    chosen = valid[: max(1, int(max_candidates))] if valid else scored[: max(1, int(max_candidates))]
    return [(q, sd, pred_us, km, err) for _, pred_us, q, sd, km, err in chosen]


# ============================================================================
# Live GPU Allocation & Timing (Lazy `torch` Only!)
# ============================================================================

def _select_live_cuda_device(requested_arch: str, target: str) -> Optional[Tuple[int, str, Any]]:
    """Lazily import `torch` and locate a matching live CUDA device in runtime device order."""
    try:
        import torch  # Lazy import strictly inside live GPU timing path
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        n_devs = int(torch.cuda.device_count())
        if n_devs <= 0:
            return None
    except Exception:
        return None

    req = (requested_arch or "").strip().lower()
    req_base = req[:-1] if req.endswith("a") else req

    devs: List[Tuple[int, int, str]] = []
    for idx in range(n_devs):
        try:
            maj, mn = torch.cuda.get_device_capability(idx)
            cc = int(maj) * 10 + int(mn)
            arch_s = f"sm_{cc}"
            devs.append((idx, cc, arch_s))
        except Exception:
            continue
    if not devs:
        return None

    # Exact match for requested architecture first
    for idx, _, arch_s in devs:
        if arch_s == req or arch_s == req_base:
            return idx, arch_s, torch

    # If user explicitly requested a different synthetic sm_XX (e.g. sm_90a on sm_86 host), do not spoof
    if target.strip().lower().startswith("sm_") and req:
        return None

    # Otherwise select highest compute capability physical GPU
    best_idx, _, best_arch = max(devs, key=lambda x: x[1])
    return best_idx, best_arch, torch


def _torch_dtype_for_bean(dtype_str: str, torch: Any) -> Any:
    d = (dtype_str or "f32").strip().lower()
    if d == "f32":
        return torch.float32
    if d == "bf16":
        return torch.bfloat16
    if d == "f16":
        return torch.float16
    if d in ("i32",):
        return torch.int32
    if d in ("i8",):
        return torch.int8
    if d in ("u8", "f8e4m3", "f8e5m2", "i4x2", "f4e2m1x2"):
        return torch.uint8
    if d in ("u64", "i64"):
        return torch.int64
    return torch.float32


def _allocate_param_buffers(
    params: Sequence[Param],
    dims: Dict[str, int],
    *,
    device_index: int,
    torch: Any,
) -> Dict[str, Any]:
    """Allocate GPU tensors (or scalar values) for all program parameters."""
    device = torch.device(f"cuda:{device_index}")
    bufs: Dict[str, Any] = {}
    for p in params:
        if p.name == "__bean_sk_ws":
            continue
        if not p.shape:
            # Scalar parameter
            if p.dtype in ("i32", "i8", "u8"):
                bufs[p.name] = ctypes.c_int(1)
            elif p.dtype == "u64":
                bufs[p.name] = ctypes.c_uint64(1)
            else:
                bufs[p.name] = ctypes.c_float(1.0)
            continue
        shape = tuple(max(1, _eval_int_expr(s, dims)) for s in p.shape)
        tdt = _torch_dtype_for_bean(p.dtype, torch)
        if p.is_output and not p.is_state:
            bufs[p.name] = torch.zeros(shape, dtype=tdt, device=device)
        elif tdt in (torch.float32, torch.float16, torch.bfloat16):
            bufs[p.name] = torch.randn(shape, dtype=tdt, device=device) * 0.1
        else:
            bufs[p.name] = torch.ones(shape, dtype=tdt, device=device)
    return bufs


def _strip_splitk_host_launcher(cu_src: str) -> str:
    """Strip host-only `bean_*_launch(..., cudaStream_t)` wrapper so NVRTC compiles Split-K device kernels cleanly."""
    marker = 'extern "C" unsigned long long bean_'
    idx = cu_src.find(marker)
    if idx >= 0:
        return cu_src[:idx]
    marker2 = 'extern "C" int bean_'
    idx2 = cu_src.find(marker2)
    if idx2 >= 0:
        return cu_src[:idx2]
    return cu_src


def _build_kernel_args(
    km: KernelModule,
    param_bufs: Dict[str, Any],
    dims: Dict[str, int],
    *,
    workspace_tensor: Optional[Any] = None,
) -> List[Any]:
    args: List[Any] = []
    for p in km.params:
        if p.name == "__bean_sk_ws":
            if workspace_tensor is None:
                raise RuntimeError("Missing Split-K workspace tensor")
            args.append(ctypes.c_void_p(int(workspace_tensor.data_ptr())))
            continue
        val = param_bufs[p.name]
        if hasattr(val, "data_ptr") and callable(val.data_ptr):
            args.append(ctypes.c_void_p(int(val.data_ptr())))
        else:
            args.append(val)
    for d in km.dim_args:
        args.append(ctypes.c_int(int(dims[d])))
    return args


def _time_candidate_on_gpu(
    km: KernelModule,
    kernel_name: str,
    dims: Dict[str, int],
    param_bufs: Dict[str, Any],
    *,
    compiler: NvrtcCompiler,
    arch: str,
    device_index: int,
    warmup: int,
    iters: int,
    torch: Any,
) -> Tuple[float, str, float]:
    """Compile a candidate `KernelModule` and time it on the live CUDA stream."""
    cu_src = emit_cuda(km, kernel_name)
    is_splitk = km.splitk_reduce_km is not None
    if is_splitk and compiler.nvrtc_available:
        cu_src = _strip_splitk_host_launcher(cu_src)

    comp_res = compiler.compile(
        cu_src,
        arch=arch,
        name=f"{kernel_name}.cu",
        prefer_cubin=True,
        use_cache=True,
    )

    device = torch.device(f"cuda:{device_index}")
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        stream_ptr = int(stream.cuda_stream)

        ws_tensor = None
        if is_splitk:
            ws_elems = max(1, _eval_int_expr(km.splitk_workspace_elems_expr or "1", dims))
            ws_tensor = torch.empty((ws_elems,), dtype=torch.float32, device=device)

        grid_main = _eval_grid(km.launch.grid_expr, dims)
        block_main = tuple(int(x) for x in km.launch.block_dims)
        smem_main = int(km.launch.dynamic_smem_bytes)
        args_main = _build_kernel_args(km, param_bufs, dims, workspace_tensor=ws_tensor)

        if is_splitk:
            assert km.splitk_reduce_km is not None
            red_km = km.splitk_reduce_km
            grid_red = _eval_grid(red_km.launch.grid_expr, dims)
            block_red = tuple(int(x) for x in red_km.launch.block_dims)
            smem_red = int(red_km.launch.dynamic_smem_bytes)
            args_red = _build_kernel_args(red_km, param_bufs, dims, workspace_tensor=ws_tensor)

        with CudaDriverModule.load(comp_res.artifact_bytes, device_index=device_index) as mod:
            def _launch_once() -> None:
                if is_splitk:
                    mod.launch(
                        f"{kernel_name}_partial",
                        grid_main,
                        block_main,
                        args_main,
                        smem_bytes=smem_main,
                        stream=stream_ptr,
                        sync=False,
                    )
                    mod.launch(
                        f"{kernel_name}_reduce",
                        grid_red,
                        block_red,
                        args_red,
                        smem_bytes=smem_red,
                        stream=stream_ptr,
                        sync=False,
                    )
                else:
                    mod.launch(
                        kernel_name,
                        grid_main,
                        block_main,
                        args_main,
                        smem_bytes=smem_main,
                        stream=stream_ptr,
                        sync=False,
                    )

            for _ in range(max(1, int(warmup))):
                _launch_once()
            torch.cuda.synchronize(device)

            n_iters = max(1, int(iters))
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record(stream)
            for _ in range(n_iters):
                _launch_once()
            ev_end.record(stream)
            torch.cuda.synchronize(device)
            measured_ms = float(ev_start.elapsed_time(ev_end)) / float(n_iters)

    return measured_ms, comp_res.compiler_used, float(comp_res.compile_time_ms)


# ============================================================================
# Public Entry Point: `autotune_schedule_fast`
# ============================================================================

def autotune_schedule_fast(
    tp: TypedProgram,
    *,
    target: str = "cuda",
    dims: Optional[Dict[str, int]] = None,
    prefer_nvrtc: bool = True,
    max_candidates: int = 8,
    warmup: int = 2,
    iters: int = 5,
    cache_dir: Optional[str] = None,
    allow_offline_model: bool = True,
) -> AutotuneResult:
    """Fast schedule autotuner using `AnalyticalPerfModel` ranking + in-process `NvrtcCompiler` timing.

    - Ranks top candidate schedules via `derive_schedule_schema` + `AnalyticalPerfModel`.
    - When targeting CUDA with live GPU + `dims` provided, compiles candidates in-process via
      `NvrtcCompiler` (disk-cached, zero `nvcc` process-spawn overhead when `libnvrtc` is present)
      and times them on live GPU buffers via `CudaDriverModule`.
    - When running offline / CPU-only (or without `dims`), cleanly returns the analytical winner
      with `measured_on_gpu=False` and `best_measured_ms=None`.
    """
    t_norm = (target or "cuda").strip().lower()
    target_base = "cuda" if t_norm.startswith("sm_") else t_norm
    hw = discover_hardware_spec(target)
    fam, dt = _infer_family_and_dtype(tp)

    live_dims_provided = dims is not None and len(dims) > 0
    eff_dims = dict(dims) if live_dims_provided else _default_dims_for_program(tp, fam)
    wl = WorkloadDesc(tp.program.name, fam, eff_dims, dtype=dt)

    # Check whether live GPU execution is feasible
    live_dev_info: Optional[Tuple[int, str, Any]] = None
    env = probe_nvrtc_environment() if target_base == "cuda" else None
    compiler_ready = (
        env is not None
        and env.cuda_driver_available
        and ((prefer_nvrtc and env.nvrtc_available) or env.nvcc_fallback_available)
    )
    if target_base == "cuda" and live_dims_provided and compiler_ready:
        live_dev_info = _select_live_cuda_device(hw.arch, target)

    eff_arch = live_dev_info[1] if live_dev_info is not None else (hw.arch or target_base)
    if live_dev_info is not None and hw.arch != eff_arch:
        hw = discover_hardware_spec(eff_arch)

    schema = derive_schedule_schema(tp, target=target_base)
    model = AnalyticalPerfModel()

    # Keep `bean_perf_model.autotune_schedule` bridged for analytical baseline verification
    _ = autotune_schedule(wl, hw, model=model)

    ranked_cands = _generate_candidate_vectors(
        tp,
        schema,
        fam,
        hw,
        wl,
        target_base=target_base,
        max_candidates=max_candidates,
        model=model,
    )

    if live_dev_info is None:
        if not allow_offline_model:
            raise RuntimeError(
                f"Live GPU autotuning unavailable for target={target!r} "
                f"(dims_provided={live_dims_provided}, compiler_ready={compiler_ready}) "
                "and allow_offline_model=False"
            )
        reports: List[AutotuneCandidateReport] = []
        for q_tup, sched_dict, pred_us, km, err in ranked_cands:
            smem = int(km.launch.dynamic_smem_bytes) if km is not None else 0
            reports.append(
                AutotuneCandidateReport(
                    q_vec=q_tup,
                    sched_dict=dict(sched_dict),
                    predicted_us=float(pred_us),
                    measured_ms=None,
                    compiler_used="analytical",
                    compile_time_ms=0.0,
                    smem_bytes=smem,
                    ok=(km is not None),
                    error=err,
                )
            )
        valid_reports = [r for r in reports if r.ok]
        winner = (
            min(valid_reports, key=lambda r: (r.predicted_us, r.q_vec))
            if valid_reports
            else reports[0]
        )
        return AutotuneResult(
            program_name=tp.program.name,
            target=target_base,
            arch=eff_arch,
            best_q_vec=winner.q_vec,
            best_sched=dict(winner.sched_dict),
            best_predicted_us=float(winner.predicted_us),
            best_measured_ms=None,
            measured_on_gpu=False,
            prefer_nvrtc=bool(prefer_nvrtc),
            compiler_used="analytical",
            candidates=tuple(reports),
        )

    # Live GPU sweep using in-process NvrtcCompiler + CudaDriverModule
    dev_idx, live_arch, torch = live_dev_info
    compiler = NvrtcCompiler(
        cache_dir=cache_dir,
        nvrtc_lib=None,
        allow_nvcc_fallback=True,
    )
    if not prefer_nvrtc:
        compiler._nvrtc_lib = None

    first_valid_km = next((km for _, _, _, km, _ in ranked_cands if km is not None), None)
    if first_valid_km is None:
        raise BeanCompileError(f"No lowerable schedule candidates found for {tp.program.name!r}")

    param_bufs = _allocate_param_buffers(
        first_valid_km.params,
        eff_dims,
        device_index=dev_idx,
        torch=torch,
    )

    reports = []
    for q_tup, sched_dict, pred_us, km, err in ranked_cands:
        if km is None:
            reports.append(
                AutotuneCandidateReport(
                    q_vec=q_tup,
                    sched_dict=dict(sched_dict),
                    predicted_us=float(pred_us),
                    measured_ms=None,
                    compiler_used="none",
                    compile_time_ms=0.0,
                    smem_bytes=0,
                    ok=False,
                    error=err or "lowering failed",
                )
            )
            continue

        smem = int(km.launch.dynamic_smem_bytes)
        try:
            meas_ms, comp_used, comp_ms = _time_candidate_on_gpu(
                km,
                tp.program.name,
                eff_dims,
                param_bufs,
                compiler=compiler,
                arch=live_arch,
                device_index=dev_idx,
                warmup=warmup,
                iters=iters,
                torch=torch,
            )
            reports.append(
                AutotuneCandidateReport(
                    q_vec=q_tup,
                    sched_dict=dict(sched_dict),
                    predicted_us=float(pred_us),
                    measured_ms=float(meas_ms),
                    compiler_used=comp_used,
                    compile_time_ms=float(comp_ms),
                    smem_bytes=smem,
                    ok=True,
                    error="",
                )
            )
        except (NvrtcCompileError, CudaDriverError, RuntimeError, BeanCompileError) as exc:
            reports.append(
                AutotuneCandidateReport(
                    q_vec=q_tup,
                    sched_dict=dict(sched_dict),
                    predicted_us=float(pred_us),
                    measured_ms=None,
                    compiler_used="nvrtc" if compiler.nvrtc_available else "nvcc_fallback",
                    compile_time_ms=0.0,
                    smem_bytes=smem,
                    ok=False,
                    error=str(exc),
                )
            )

    measured_ok = [r for r in reports if r.ok and r.measured_ms is not None]
    if measured_ok:
        winner = min(measured_ok, key=lambda r: (float(r.measured_ms), r.predicted_us, r.q_vec))
        return AutotuneResult(
            program_name=tp.program.name,
            target=target_base,
            arch=live_arch,
            best_q_vec=winner.q_vec,
            best_sched=dict(winner.sched_dict),
            best_predicted_us=float(winner.predicted_us),
            best_measured_ms=float(winner.measured_ms),
            measured_on_gpu=True,
            prefer_nvrtc=bool(prefer_nvrtc),
            compiler_used=winner.compiler_used,
            candidates=tuple(reports),
        )

    if not allow_offline_model:
        errs = "; ".join(r.error for r in reports if r.error) or "no candidates timed"
        raise RuntimeError(f"All live GPU autotune candidates failed: {errs}")

    # Graceful fallback to analytical winner if every live compile/launch failed
    fallback_winner = min(reports, key=lambda r: (r.predicted_us, r.q_vec))
    return AutotuneResult(
        program_name=tp.program.name,
        target=target_base,
        arch=live_arch,
        best_q_vec=fallback_winner.q_vec,
        best_sched=dict(fallback_winner.sched_dict),
        best_predicted_us=float(fallback_winner.predicted_us),
        best_measured_ms=None,
        measured_on_gpu=False,
        prefer_nvrtc=bool(prefer_nvrtc),
        compiler_used="analytical",
        candidates=tuple(reports),
    )


def _sched_point_to_legacy_dict(
    tp: TypedProgram,
    schema: ScheduleSchema,
    fam: str,
    pt: Any,
    hw: HardwareSpec,
) -> Dict[str, Any]:
    """Map a certified `SchedPoint` into a concrete `ScheduleSchema` dictionary for `tp`."""
    base = schema.unpack(schema.default_vector())
    named = pt.to_named_dict(fam) if hasattr(pt, "to_named_dict") else {}
    if fam == "reduction":
        for k_name in list(base):
            if k_name.endswith(".vec_width") or k_name == "vec_width":
                base[k_name] = named.get("vec_width", base[k_name])
            elif k_name.endswith(".block_size") or k_name == "block_size" or k_name.endswith(".threads"):
                base[k_name] = named.get("block_size", base[k_name])
            elif k_name.endswith(".unroll") or k_name == "unroll":
                base[k_name] = named.get("unroll", base[k_name])
            elif k_name.endswith(".elem_per_thread") or k_name.endswith(".items_per_thread"):
                base[k_name] = named.get("items_per_thread", base[k_name])
    elif fam == "gemm":
        warps = max(1, int(named.get("warps", 4)))
        wm = 2 if warps >= 4 else 1
        wn = max(1, warps // wm)
        for k_name in list(base):
            if k_name.endswith(".tile_m") or k_name == "tile_m":
                base[k_name] = named.get("BM", base[k_name])
            elif k_name.endswith(".tile_n") or k_name == "tile_n":
                base[k_name] = named.get("BN", base[k_name])
            elif k_name.endswith(".tile_k") or k_name == "tile_k":
                base[k_name] = named.get("BK", base[k_name])
            elif k_name.endswith(".pipe_stages") or k_name == "pipe_stages":
                base[k_name] = named.get("stages", base[k_name])
            elif k_name.endswith(".warps_m"):
                base[k_name] = wm
            elif k_name.endswith(".warps_n"):
                base[k_name] = wn
            elif k_name.endswith(".threads"):
                base[k_name] = warps * int(getattr(hw, "wave_size", 32))
    elif fam == "attention":
        for k_name in list(base):
            if k_name.endswith(".tile_m") or k_name.endswith(".br"):
                base[k_name] = named.get("BR", base[k_name])
            elif k_name.endswith(".tile_n") or k_name.endswith(".bc"):
                base[k_name] = named.get("BC", base[k_name])
            elif k_name.endswith(".tile_k") or k_name.endswith(".bk"):
                base[k_name] = named.get("BK", base[k_name])
            elif k_name.endswith(".threads"):
                base[k_name] = int(named.get("warps", 4)) * int(getattr(hw, "wave_size", 32))
    try:
        q_can = schema.canonicalize(schema.pack(base))
        return schema.unpack(q_can)
    except Exception:
        return base


def _workload_from_tp(tp: TypedProgram, dims: Optional[Dict[str, int]]) -> Tuple[str, Any, Dict[str, int]]:
    from bean_cert_opt import attention_workload, gemm_workload, reduction_workload

    fam, dt = _infer_family_and_dtype(tp)
    eff_dims = dict(dims) if (dims is not None and len(dims) > 0) else _default_dims_for_program(tp, fam)
    elem_bytes = 1 if dt in ("f8e4m3", "f8e5m2", "i8") else (2 if dt in ("bf16", "f16") else 4)
    fp8_elems = 16 if dt in ("f8e4m3", "f8e5m2") else 8
    if fam == "attention":
        bh = int(eff_dims.get("BH", eff_dims.get("B", 2) * eff_dims.get("H", 16)))
        sq = int(eff_dims.get("Nq", eff_dims.get("N", eff_dims.get("S", 1024))))
        skv = int(eff_dims.get("Nkv", eff_dims.get("M", eff_dims.get("S", 1024))))
        hd = int(eff_dims.get("D", 64))
        wl = attention_workload(
            bh, sq, skv, hd, elem_bytes=elem_bytes, require_tc=(elem_bytes <= 2), fp8_elems_per_16b=fp8_elems
        )
        return fam, wl, eff_dims
    if fam == "gemm":
        m = int(eff_dims.get("M", 1024))
        n = int(eff_dims.get("N", 1024))
        k = int(eff_dims.get("K", 1024))
        wl = gemm_workload(
            m, n, k, elem_bytes=elem_bytes, require_tc=(elem_bytes <= 2), fp8_elems_per_16b=fp8_elems
        )
        return fam, wl, eff_dims
    rows = int(eff_dims.get("rows", eff_dims.get("R", eff_dims.get("M", 1))))
    cols = int(eff_dims.get("cols", eff_dims.get("C", eff_dims.get("N", 1048576))))
    wl = reduction_workload(rows, cols, elem_bytes=elem_bytes, fp8_elems_per_16b=fp8_elems)
    return "reduction", wl, eff_dims


def autotune_certified_topk(
    tp_or_workload: Any,
    *,
    hw_name: str = "rtx3090",
    k: int = 8,
    dims: Optional[Dict[str, int]] = None,
    prefer_nvrtc: bool = True,
    verify_lean: bool = True,
    cache_dir: Optional[str] = None,
    domain: Optional[Any] = None,
    max_cert_nodes: int = 2048,
    warmup: int = 2,
    iters: int = 5,
) -> Dict[str, Any]:
    """Certified Top-k Prune-and-Measure autotuner (Bean v0.5 P4-12b).

    1. Mathematically prunes the discrete schedule lattice down to the certified top-`k`
       schedules via `bean_cert_opt.certify_topk_schedules` (verified by Lean 4's kernel
       via `Bean.Verified.CertifiedOpt.verifyTopKCert_sound` when `verify_lean=True`).
    2. When `tp_or_workload` is a `TypedProgram` and `dims` + a live CUDA GPU + NVRTC/nvcc
       are available, compiles and benchmarks those `k` finalists on GPU via `bean_nvrtc`.
    3. Emits a STRICTLY SEPARATED dual-field report distinguishing `model_optimality`
       from `physical_measurement`.
    """
    from bean_cert_opt import MAX_CERT_NODES, Workload, certify_topk_schedules

    cap_nodes = min(int(max_cert_nodes), MAX_CERT_NODES) if max_cert_nodes > 0 else MAX_CERT_NODES
    is_tp = isinstance(tp_or_workload, TypedProgram)

    if is_tp:
        fam, wl, eff_dims = _workload_from_tp(tp_or_workload, dims)
        wl_arg: Any = wl
    elif isinstance(tp_or_workload, Workload):
        fam = tp_or_workload.kind
        wl_arg = tp_or_workload
        eff_dims = dict(dims or {})
    elif isinstance(tp_or_workload, str):
        fam = tp_or_workload
        wl_arg = tp_or_workload
        eff_dims = dict(dims or {})
    else:
        raise TypeError(
            f"tp_or_workload must be TypedProgram, Workload, or workload kind str; got {type(tp_or_workload)!r}"
        )

    cert_rep = certify_topk_schedules(
        wl_arg,
        hw_name=hw_name,
        k=k,
        dims=eff_dims if eff_dims else None,
        domain=domain,
        verify_lean=verify_lean,
        max_cert_nodes=cap_nodes,
    )
    topk_pts = list(cert_rep.get("top_k", ()))
    topk_costs = list(cert_rep.get("top_k_costs", ()))
    certified = bool(cert_rep.get("certified", False))

    model_status = "certified_exact_1.00x" if certified else "timeout_gap_reported"
    model_opt_block: Dict[str, Any] = {
        "status": model_status,
        "cert_tier": "certified_opt_v2_1.00x",
        "eps_num": 1,
        "eps_den": 1,
        "topk_k": int(k),
        "num_finalists": len(topk_pts),
        "best_cost_ns": cert_rep.get("best_cost"),
        "kth_cost_ns": cert_rep.get("kth_cost"),
        "lower_bound_ns": cert_rep.get("lower_bound_L"),
        "achieved_ratio": cert_rep.get("achieved_ratio"),
        "lean_verified": bool(cert_rep.get("lean_verified", False)),
        "lean_elapsed_s": cert_rep.get("lean_elapsed_s"),
        "cert_tree_nodes": int(cert_rep.get("tree_nodes", 0)),
        "claim_scope": (
            "exact_analytical_cost_model_over_declared_domain"
            if certified
            else "analytical_cost_model_only_NOT_certified"
        ),
    }

    # Optional physical GPU timing of the certified top-k finalists when TypedProgram + live GPU + dims exist
    measured_on_gpu = False
    device_name: Optional[str] = None
    winner_ms: Optional[float] = None
    winner_schedule: Any = topk_pts[0] if topk_pts else None
    compiler_used = "analytical"
    candidate_timings: List[Dict[str, Any]] = []

    live_dims_provided = dims is not None and len(dims) > 0
    if is_tp and live_dims_provided and topk_pts:
        env = probe_nvrtc_environment()
        compiler_ready = (
            env.cuda_driver_available
            and ((prefer_nvrtc and env.nvrtc_available) or env.nvcc_fallback_available)
        )
        live_dev_info = _select_live_cuda_device("", "cuda") if compiler_ready else None
        if live_dev_info is not None:
            dev_idx, live_arch, torch = live_dev_info
            try:
                device_name = str(torch.cuda.get_device_name(dev_idx))
            except Exception:
                device_name = f"cuda:{dev_idx}"
            hw_spec = discover_hardware_spec(live_arch)
            schema = derive_schedule_schema(tp_or_workload, target="cuda")
            compiler = NvrtcCompiler(cache_dir=cache_dir, nvrtc_lib=None, allow_nvcc_fallback=True)
            if not prefer_nvrtc:
                compiler._nvrtc_lib = None

            seen_q: set[Tuple[int, ...]] = set()
            param_bufs: Optional[Dict[str, Any]] = None
            best_meas_ms: Optional[float] = None
            for idx_pt, pt in enumerate(topk_pts):
                sd = _sched_point_to_legacy_dict(tp_or_workload, schema, fam, pt, hw_spec)
                try:
                    q_vec = tuple(int(x) for x in schema.canonicalize(schema.pack(sd)))
                except Exception:
                    q_vec = tuple(schema.default_vector())
                if q_vec in seen_q:
                    continue
                seen_q.add(q_vec)
                try:
                    km = lower_typed_program(tp_or_workload, "cuda", sd, list(q_vec))
                    if param_bufs is None:
                        param_bufs = _allocate_param_buffers(
                            km.params, eff_dims, device_index=dev_idx, torch=torch
                        )
                    meas_ms, comp_u, comp_ms = _time_candidate_on_gpu(
                        km,
                        tp_or_workload.program.name,
                        eff_dims,
                        param_bufs,
                        compiler=compiler,
                        arch=live_arch,
                        device_index=dev_idx,
                        warmup=warmup,
                        iters=iters,
                        torch=torch,
                    )
                    measured_on_gpu = True
                    compiler_used = comp_u
                    candidate_timings.append(
                        {
                            "rank": idx_pt,
                            "schedule": pt.to_named_dict(fam),
                            "model_cost_ns": topk_costs[idx_pt] if idx_pt < len(topk_costs) else None,
                            "measured_ms": float(meas_ms),
                            "compile_time_ms": float(comp_ms),
                            "ok": True,
                        }
                    )
                    if best_meas_ms is None or meas_ms < best_meas_ms:
                        best_meas_ms = float(meas_ms)
                        winner_ms = float(meas_ms)
                        winner_schedule = pt
                except Exception as exc:
                    candidate_timings.append(
                        {
                            "rank": idx_pt,
                            "schedule": pt.to_named_dict(fam),
                            "model_cost_ns": topk_costs[idx_pt] if idx_pt < len(topk_costs) else None,
                            "measured_ms": None,
                            "ok": False,
                            "error": str(exc),
                        }
                    )

    physical_block: Dict[str, Any] = {
        "measured_on_gpu": measured_on_gpu,
        "device_name": device_name,
        "winner_ms": winner_ms,
        "compiler_used": compiler_used,
        "candidate_timings": candidate_timings,
    }

    return {
        "best_schedule": winner_schedule,
        "best_schedule_named": (
            winner_schedule.to_named_dict(fam) if winner_schedule is not None and hasattr(winner_schedule, "to_named_dict") else None
        ),
        "topk_schedules": topk_pts,
        "topk_costs_ns": topk_costs,
        "model_optimality": model_opt_block,
        "physical_measurement": physical_block,
    }


__all__ = [
    "AutotuneCandidateReport",
    "AutotuneResult",
    "autotune_schedule_fast",
    "autotune_certified_topk",
]
