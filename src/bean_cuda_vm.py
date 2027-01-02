"""Python ctypes bridge to the Compile-Once CUDA-Resident Compositional Bytecode VM.

Loads `build/libbean_alg_vm.so` ONCE per process (zero per-candidate compilation!) and
executes batches of B candidate algorithmic `.gbean` genomes x T frozen device-side tasks
in parallel in a single RTX 3090 GPU kernel launch.
"""

from __future__ import annotations
import ctypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from bean_ast import BeanCompileError, OracleDecl, Param
from bean_alg_isa import VM_INSTR_WORDS, decode_algorithmic_bytecode, pack_vm_instrs_u32
from bean_hw import detect_gpu_hardware
from bean_interp import ResourceBudget, domain_fault_penalty

# Must match runtime/bean_alg_vm.cu
OBJ_KIND_MAP: Dict[str, int] = {
    "quadratic": 0,
    "rosenbrock": 1,
    "rastrigin": 2,
    "ackley": 3,
    "schedule_landscape": 4,
}

FAULT_CODE_TO_NAME: Dict[int, Optional[str]] = {
    0: None,
    1: "step_budget_exceeded",
    2: "oracle_budget_exceeded",
    3: "state_budget_exceeded",
    4: "wall_budget_exceeded",
    9: "invalid_pc",
    10: "div_by_zero",
    11: "log_domain",
    12: "sqrt_domain",
    13: "rsqrt_domain",
    14: "exp_overflow",
    15: "nonfinite_output",
}


class _CDeviceTaskSpec(ctypes.Structure):
    _fields_ = [
        ("P", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("steps", ctypes.c_int32),
        ("seed", ctypes.c_int32),
        ("obj_kind", ctypes.c_int32),
        ("alpha", ctypes.c_float),
        ("param_offset", ctypes.c_int32),
        ("init_pop_offset", ctypes.c_int32),
    ]


class _CSlotResult(ctypes.Structure):
    _fields_ = [
        ("verified_obj", ctypes.c_float),
        ("reported_f", ctypes.c_float),
        ("fault_code", ctypes.c_int32),
        ("steps_used", ctypes.c_int32),
        ("evals_used", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


@dataclass
class CudaVMSlotOutcome:
    ok: bool
    verified_obj: float
    reported_f: float
    fault_name: Optional[str]
    steps_used: int
    evals_used: int
    penalty: float
    out_x: Tuple[float, ...] = ()


@dataclass
class CudaVMBatchOutput:
    gpu_ms: float
    slot_outcomes: List[List[CudaVMSlotOutcome]]  # [B][T]


_CACHED_LIBS: Dict[str, ctypes.CDLL] = {}


def _resolve_vm_backend(backend: str = "cuda") -> str:
    if backend in ("cuda", "rocm"):
        return backend
    if backend == "auto":
        root = Path(__file__).resolve().parent.parent
        cu = detect_gpu_hardware("cuda", root=root)
        if cu.available and cu.vm_lib_path is not None:
            return "cuda"
        ro = detect_gpu_hardware("rocm", root=root)
        if ro.available and ro.vm_lib_path is not None:
            return "rocm"
        raise BeanCompileError(
            f"No GPU algorithmic VM backend available for backend='auto' "
            f"(cuda: {cu.detail}, lib={cu.vm_lib_path}; rocm: {ro.detail}, lib={ro.vm_lib_path})"
        )
    raise BeanCompileError(f"Unsupported GPU VM backend {backend!r} (expected 'cuda', 'rocm', or 'auto')")


def _get_vm_lib(backend: str = "cuda") -> Tuple[str, ctypes.CDLL]:
    resolved = _resolve_vm_backend(backend)
    if resolved in _CACHED_LIBS:
        return resolved, _CACHED_LIBS[resolved]
    root = Path(__file__).resolve().parent.parent
    hw = detect_gpu_hardware(resolved, root=root)
    so_name = "libbean_alg_vm.so" if resolved == "cuda" else "libbean_alg_vm_rocm.so"
    make_tgt = "runtime" if resolved == "cuda" else "runtime_rocm"
    so_path = root / "build" / so_name
    if not hw.available:
        raise BeanCompileError(f"{resolved.upper()} GPU hardware unavailable: {hw.detail}")
    if not so_path.exists():
        raise BeanCompileError(f"{resolved.upper()} VM library not found at {so_path}; run `make {make_tgt}` first")
    lib = ctypes.CDLL(str(so_path))
    lib.bean_vm_run_batch.argtypes = [
        ctypes.c_int32,                       # B
        ctypes.c_int32,                       # T
        ctypes.POINTER(ctypes.c_uint32),      # h_instrs
        ctypes.c_int32,                       # total_instr_words
        ctypes.POINTER(ctypes.c_int32),       # h_prog_offsets
        ctypes.POINTER(ctypes.c_int32),       # h_prog_lens
        ctypes.POINTER(_CDeviceTaskSpec),     # h_tasks
        ctypes.POINTER(ctypes.c_float),       # h_init_pops
        ctypes.c_int32,                       # total_init_pop_floats
        ctypes.POINTER(ctypes.c_float),       # h_shifts
        ctypes.POINTER(ctypes.c_float),       # h_scales
        ctypes.POINTER(ctypes.c_float),       # h_weights
        ctypes.c_int32,                       # total_param_floats
        ctypes.c_int32,                       # max_steps
        ctypes.c_int32,                       # max_evals
        ctypes.c_int32,                       # max_state_bytes
        ctypes.c_double,                      # max_wall_ms
        ctypes.POINTER(_CSlotResult),         # h_results
        ctypes.POINTER(ctypes.c_float),       # h_out_xs
        ctypes.c_int32,                       # max_D
        ctypes.POINTER(ctypes.c_double),      # out_gpu_ms
    ]
    lib.bean_vm_run_batch.restype = ctypes.c_int
    _CACHED_LIBS[resolved] = lib
    return resolved, lib


class CudaAlgVM:
    """Compile-once GPU-resident batched bytecode interpreter for Bean algorithmic genomes (`cuda` | `rocm` | `auto`)."""

    def __init__(self, backend: str = "cuda") -> None:
        self.backend, self._lib = _get_vm_lib(backend)

    def run_batch(
        self,
        genomes: Sequence[Sequence[int]],
        sig_inputs: List[Param],
        sig_outputs: List[Param],
        sig_states: List[Param],
        sig_oracles: List[OracleDecl],
        device_tasks: Sequence[Tuple[int, int, int, int, str, float, Sequence[float], Sequence[float], Sequence[float], Sequence[float]]],
        budget: ResourceBudget = ResourceBudget(),
        return_out_x: bool = True,
        optimize_bytecode_ir: bool = False,
    ) -> CudaVMBatchOutput:
        """Execute B genomes x T frozen device-side tasks in ONE GPU kernel launch.

        Each entry in `device_tasks` is:
          `(P, D, steps, seed, obj_kind, alpha, init_pop, shifts, scales, weights)`
        """
        budget.validate()
        B = len(genomes)
        T = len(device_tasks)
        if B == 0:
            raise BeanCompileError("CUDA VM run_batch requires at least one candidate genome")
        if T == 0:
            raise BeanCompileError("CUDA VM run_batch requires at least one device task")

        # Pack all B candidate compositional bytecode programs into one flat uint32 buffer
        all_words: List[int] = []
        prog_offsets: List[int] = []
        prog_lens: List[int] = []
        for g in genomes:
            cb = decode_algorithmic_bytecode(sig_inputs, sig_outputs, sig_states, sig_oracles, list(g))
            if optimize_bytecode_ir:
                from bean_opt import optimize_bytecode
                cb = optimize_bytecode(cb, g).optimized_bytecode
            prog_offsets.append(len(all_words) // VM_INSTR_WORDS)
            prog_lens.append(len(cb.instrs))
            all_words.extend(pack_vm_instrs_u32(cb))

        # Pack all T frozen device tasks & read-only parameter buffers
        c_tasks_list: List[_CDeviceTaskSpec] = []
        all_init_pops: List[float] = []
        all_shifts: List[float] = []
        all_scales: List[float] = []
        all_weights: List[float] = []
        max_D = 1

        for P, D, steps, seed, obj_kind, alpha, init_pop, shifts, scales, weights in device_tasks:
            if obj_kind not in OBJ_KIND_MAP:
                raise BeanCompileError(f"Objective kind {obj_kind!r} is not supported on CUDA VM device")
            if D > max_D:
                max_D = D
            c_tasks_list.append(_CDeviceTaskSpec(
                P=int(P), D=int(D), steps=int(steps), seed=int(seed),
                obj_kind=OBJ_KIND_MAP[obj_kind], alpha=float(alpha),
                param_offset=len(all_shifts), init_pop_offset=len(all_init_pops),
            ))
            all_init_pops.extend(float(v) for v in init_pop)
            sh = list(shifts) + [0.0] * max(0, D - len(shifts))
            sc = list(scales) + [1.0] * max(0, D - len(scales))
            wt = list(weights) + [1.0] * max(0, D - len(weights))
            all_shifts.extend(float(v) for v in sh[:D])
            all_scales.extend(float(v) for v in sc[:D])
            all_weights.extend(float(v) for v in wt[:D])

        c_instrs = (ctypes.c_uint32 * max(len(all_words), 1))(*all_words) if all_words else (ctypes.c_uint32 * 1)(0)
        c_poff   = (ctypes.c_int32 * B)(*prog_offsets)
        c_plen   = (ctypes.c_int32 * B)(*prog_lens)
        c_tasks  = (_CDeviceTaskSpec * T)(*c_tasks_list)
        c_init   = (ctypes.c_float * max(len(all_init_pops), 1))(*all_init_pops) if all_init_pops else (ctypes.c_float * 1)(0.0)
        c_sh     = (ctypes.c_float * max(len(all_shifts), 1))(*all_shifts) if all_shifts else (ctypes.c_float * 1)(0.0)
        c_sc     = (ctypes.c_float * max(len(all_scales), 1))(*all_scales) if all_scales else (ctypes.c_float * 1)(1.0)
        c_wt     = (ctypes.c_float * max(len(all_weights), 1))(*all_weights) if all_weights else (ctypes.c_float * 1)(1.0)

        total_slots = B * T
        c_res = (_CSlotResult * total_slots)()
        c_out_xs = (ctypes.c_float * (total_slots * max_D))() if return_out_x else None
        gpu_ms = ctypes.c_double(0.0)

        rc = self._lib.bean_vm_run_batch(
            B, T,
            c_instrs, len(all_words),
            c_poff, c_plen,
            c_tasks,
            c_init, len(all_init_pops),
            c_sh, c_sc, c_wt, len(all_shifts),
            int(budget.max_steps), int(budget.max_oracle_evals), int(budget.max_state_bytes),
            float(budget.max_wall_ms),
            c_res,
            c_out_xs if c_out_xs is not None else ctypes.POINTER(ctypes.c_float)(),
            max_D,
            ctypes.byref(gpu_ms),
        )
        if rc != 0:
            raise BeanCompileError(f"CUDA VM kernel launch failed with CUDA error code {rc}")

        wall_over = float(gpu_ms.value) > budget.max_wall_ms
        grid_out: List[List[CudaVMSlotOutcome]] = []
        for b_i in range(B):
            row: List[CudaVMSlotOutcome] = []
            for t_i in range(T):
                slot = b_i * T + t_i
                sr = c_res[slot]
                if wall_over and sr.fault_code == 0:
                    fname: Optional[str] = "wall_budget_exceeded"
                    ok = False
                else:
                    fname = FAULT_CODE_TO_NAME.get(int(sr.fault_code), "nonfinite_output")
                    ok = (int(sr.fault_code) == 0)
                pen = 0.0 if ok else domain_fault_penalty(fname)
                D_t = device_tasks[t_i][1]
                ox = tuple(float(c_out_xs[slot * max_D + k]) for k in range(D_t)) if c_out_xs is not None else ()
                row.append(CudaVMSlotOutcome(
                    ok=ok,
                    verified_obj=float(sr.verified_obj) if ok else pen,
                    reported_f=float(sr.reported_f),
                    fault_name=fname,
                    steps_used=int(sr.steps_used),
                    evals_used=int(sr.evals_used),
                    penalty=pen,
                    out_x=ox,
                ))
            grid_out.append(row)

        return CudaVMBatchOutput(gpu_ms=float(gpu_ms.value), slot_outcomes=grid_out)


GpuAlgVM = CudaAlgVM


def RocmAlgVM() -> CudaAlgVM:
    """Convenience constructor for the ROCm/HIP batched algorithmic VM."""
    return CudaAlgVM(backend="rocm")


# ============================================================================
# Bean v0.7 M7.2: High-Level Public Batched Candidate VM Evaluation API
# ============================================================================

@dataclass(frozen=True)
class BatchTaskSpec:
    """Ergonomic device-task descriptor for batched candidate genome evaluation."""

    pop_size: int = 8
    dim: int = 4
    steps: int = 6
    seed: int = 42
    obj_kind: str = "quadratic"
    alpha: float = 10.0
    init_pop: Optional[Tuple[float, ...]] = None
    shifts: Optional[Tuple[float, ...]] = None
    scales: Optional[Tuple[float, ...]] = None
    weights: Optional[Tuple[float, ...]] = None

    def to_raw_tuple(self) -> Tuple[int, int, int, int, str, float, Sequence[float], Sequence[float], Sequence[float], Sequence[float]]:
        from bean_interp import prng_norm
        P, D = int(self.pop_size), int(self.dim)
        if self.init_pop is not None:
            ip = tuple(float(v) for v in self.init_pop)
        else:
            ip = tuple(prng_norm(int(self.seed), p + 1, d) for p in range(P) for d in range(D))
        sh = self.shifts if self.shifts is not None else tuple(0.0 for _ in range(D))
        sc = self.scales if self.scales is not None else tuple(1.0 for _ in range(D))
        wt = self.weights if self.weights is not None else tuple(1.0 for _ in range(D))
        return (P, D, int(self.steps), int(self.seed), self.obj_kind, float(self.alpha), ip, sh, sc, wt)


@dataclass(frozen=True)
class BatchEvalSummary:
    backend_used: str            # "cuda" | "rocm" | "cpu"
    single_gpu_launch: bool
    elapsed_ms: float
    batch_size: int
    num_tasks: int
    candidates_per_sec: float
    output: CudaVMBatchOutput


def default_algorithmic_vm_signature() -> Tuple[List[Param], List[Param], List[Param], List[OracleDecl]]:
    """Standard algorithmic optimization signature matching `runtime/bean_alg_vm.cu`."""
    sig_in = [
        Param("InitPop", "f32", ["P", "D"]),
        Param("steps", "i32", []),
        Param("seed", "i32", []),
    ]
    sig_out = [
        Param("OutX", "f32", ["D"], is_output=True),
        Param("OutF", "f32", ["1"], is_output=True),
    ]
    sig_st = [
        Param("Pop", "f32", ["P", "D"], is_state=True),
        Param("Fit", "f32", ["P"], is_state=True),
        Param("Cand", "f32", ["D"], is_state=True),
    ]
    sig_or = [OracleDecl("obj", "f32", "D", "f32")]
    return sig_in, sig_out, sig_st, sig_or


def _eval_batch_cpu_fallback(
    genomes: Sequence[Sequence[int]],
    sig_inputs: List[Param],
    sig_outputs: List[Param],
    sig_states: List[Param],
    sig_oracles: List[OracleDecl],
    raw_tasks: Sequence[Tuple[int, int, int, int, str, float, Sequence[float], Sequence[float], Sequence[float], Sequence[float]]],
    budget: ResourceBudget,
) -> CudaVMBatchOutput:
    """Deterministic per-candidate CPU reference fallback with failure isolation."""
    import time
    from bean_gbean import decode_total_genome
    from bean_interp import interpret_bean_safe
    from bean_meta import FrozenObjective
    from bean_typecheck import typecheck_program

    t0 = time.perf_counter()
    grid_out: List[List[CudaVMSlotOutcome]] = []
    for b_i, g in enumerate(genomes):
        prog = decode_total_genome(
            f"cand_{b_i}",
            sig_inputs,
            sig_outputs,
            list(g),
            states=sig_states,
            oracles=sig_oracles,
        )
        typed = typecheck_program(prog)
        row: List[CudaVMSlotOutcome] = []
        for P, D, steps, seed, obj_kind, alpha, init_pop, shifts, scales, weights in raw_tasks:
            fobj = FrozenObjective(obj_kind, shift=shifts, scale=scales, weights=weights, alpha=alpha)
            ev = interpret_bean_safe(
                typed,
                {"InitPop": list(init_pop), "steps": steps, "seed": seed},
                {"P": P, "D": D, "1": 1},
                oracles={"obj": fobj},
                budget=budget,
            )
            if ev.ok:
                ox = tuple(float(v) for v in ev.outputs.get("OutX", [0.0] * D)[:D])
                rep_f = float(ev.outputs.get("OutF", [0.0])[0])
                vobj = float(fobj(ox))
                row.append(
                    CudaVMSlotOutcome(
                        ok=True,
                        verified_obj=vobj,
                        reported_f=rep_f,
                        fault_name=None,
                        steps_used=ev.steps_used,
                        evals_used=ev.oracle_evals_used,
                        penalty=0.0,
                        out_x=ox,
                    )
                )
            else:
                pen = domain_fault_penalty(ev.domain_fault)
                row.append(
                    CudaVMSlotOutcome(
                        ok=False,
                        verified_obj=pen,
                        reported_f=pen,
                        fault_name=ev.domain_fault,
                        steps_used=ev.steps_used,
                        evals_used=ev.oracle_evals_used,
                        penalty=pen,
                        out_x=(),
                    )
                )
        grid_out.append(row)
    ms = (time.perf_counter() - t0) * 1000.0
    return CudaVMBatchOutput(gpu_ms=ms, slot_outcomes=grid_out)


def evaluate_candidate_batch(
    genomes: Sequence[Sequence[int]],
    tasks: Sequence[BatchTaskSpec],
    *,
    backend: str = "auto",
    budget: ResourceBudget = ResourceBudget(),
    sig_inputs: Optional[List[Param]] = None,
    sig_outputs: Optional[List[Param]] = None,
    sig_states: Optional[List[Param]] = None,
    sig_oracles: Optional[List[OracleDecl]] = None,
    optimize_bytecode_ir: bool = False,
) -> BatchEvalSummary:
    """High-level public entry point to evaluate B independent candidate genomes in one batched launch!

    Supports `backend="auto"` (prefers single-launch physical CUDA/ROCm VM, falls back cleanly to
    isolated CPU execution), `"cuda"`, `"rocm"`, or `"cpu"`.
    """
    import time

    if not genomes:
        raise BeanCompileError("evaluate_candidate_batch requires at least one candidate genome")
    if not tasks:
        raise BeanCompileError("evaluate_candidate_batch requires at least one BatchTaskSpec")
    d_in, d_out, d_st, d_or = default_algorithmic_vm_signature()
    s_in = sig_inputs if sig_inputs is not None else d_in
    s_out = sig_outputs if sig_outputs is not None else d_out
    s_st = sig_states if sig_states is not None else d_st
    s_or = sig_oracles if sig_oracles is not None else d_or
    raw_tasks = [t.to_raw_tuple() for t in tasks]

    use_gpu_backend: Optional[str] = None
    if backend in ("cuda", "rocm"):
        use_gpu_backend = backend
    elif backend == "auto":
        try:
            use_gpu_backend = _resolve_vm_backend("auto")
        except BeanCompileError:
            use_gpu_backend = None
    elif backend != "cpu":
        raise BeanCompileError(f"Unsupported backend {backend!r}; expected 'auto', 'cuda', 'rocm', or 'cpu'")

    t0 = time.perf_counter()
    if use_gpu_backend is not None:
        vm = CudaAlgVM(backend=use_gpu_backend)
        out = vm.run_batch(
            genomes,
            s_in,
            s_out,
            s_st,
            s_or,
            raw_tasks,
            budget=budget,
            return_out_x=True,
            optimize_bytecode_ir=optimize_bytecode_ir,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cps = (len(genomes) * len(tasks)) / max(elapsed_ms / 1000.0, 1e-9)
        return BatchEvalSummary(
            backend_used=use_gpu_backend,
            single_gpu_launch=True,
            elapsed_ms=elapsed_ms,
            batch_size=len(genomes),
            num_tasks=len(tasks),
            candidates_per_sec=cps,
            output=out,
        )

    out = _eval_batch_cpu_fallback(genomes, s_in, s_out, s_st, s_or, raw_tasks, budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cps = (len(genomes) * len(tasks)) / max(elapsed_ms / 1000.0, 1e-9)
    return BatchEvalSummary(
        backend_used="cpu",
        single_gpu_launch=False,
        elapsed_ms=elapsed_ms,
        batch_size=len(genomes),
        num_tasks=len(tasks),
        candidates_per_sec=cps,
        output=out,
    )
