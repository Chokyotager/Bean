"""Nested Meta-Optimization Runtime & Campaign Isolation for Bean.

Allows arbitrary candidate algorithms expressed in `.bean` or `.gbean` to be:
  1. Formally certified in Lean 4 (bounded termination, safe dynamic indexing,
     counter-PRNG determinism, and read-only external oracle isolation — 0 sorry).
  2. Compiled to native C++17 shared libraries with enforced `ResourceBudget`
     (max_steps, max_oracle_evals, max_state_bytes, max_wall_ms) and read-only
     isolated external objective callbacks.
  3. Evaluated and evolved against independently defined, SHA-256-frozen
     `TaskDistribution`s and `MetaFitnessSpec`s, ALWAYS independently re-scoring
     the candidate's returned solution `out_x` on the task's own frozen oracle
     (preventing self-reported score spoofing).

Contains ZERO hardcoded optimization algorithm or search strategy.
"""

from __future__ import annotations
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from bean_ast import BeanCompileError, BeanProgram
from bean_gbean import GBeanFile
from bean_typecheck import TypedProgram, check_signature_match, typecheck_program
from bean_interp import (
    EvalOutcome, ResourceBudget, domain_fault_penalty, interpret_bean_safe,
    tensor_size,
)
from bean_lower import lower_typed_program
from bean_emit import emit_cpu, emit_lean


# ============================================================================
# Native C++17 Algorithmic Compiler & Budget-Enforced Execution Harness
# ============================================================================

class _CBeanAlgBudget(ctypes.Structure):
    _fields_ = [
        ("steps_used", ctypes.c_int64),
        ("max_steps", ctypes.c_int64),
        ("evals_used", ctypes.c_int64),
        ("max_evals", ctypes.c_int64),
        ("fault_code", ctypes.c_int32),
    ]


_ORACLE_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_float,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_void_p,
)


class CompiledBeanAlgorithm:
    """Native compiled C++17 `.so` + optional Lean 4 certificate for any algorithmic BeanProgram."""

    def __init__(
        self,
        prog: BeanProgram,
        check_lean: bool = False,
        lean_dir: Optional[Path] = None,
    ):
        self.program = prog
        self.typed = typecheck_program(prog)
        if not prog.is_algorithmic:
            raise BeanCompileError(f"Program {prog.name!r} is not an algorithmic/stateful BeanProgram")
        self.km = lower_typed_program(self.typed, "cpu", {}, [])
        self._tmp = tempfile.TemporaryDirectory(prefix="bean_alg_")
        self._work = Path(self._tmp.name)
        self.lean_verified = False

        if check_lean:
            ldir = lean_dir or (Path(__file__).resolve().parent.parent / "lean")
            mod = f"BeanAlgCert_{prog.name}"
            lp = self._work / f"{mod}.lean"
            lp.write_text(emit_lean(self.km, mod), encoding="utf-8")
            lr = subprocess.run(["lake", "env", "lean", str(lp)], cwd=str(ldir), capture_output=True, text=True)
            if lr.returncode != 0 or "sorryAx" in lr.stdout or "sorryAx" in lr.stderr:
                raise BeanCompileError(f"Lean verification failed for {prog.name}:\n{lr.stdout}\n{lr.stderr}")
            self.lean_verified = True

        self.fn_name = f"bean_alg_{prog.name}"
        cpp_path = self._work / f"{prog.name}.cpp"
        so_path = self._work / f"{prog.name}.so"
        cpp_path.write_text(emit_cpu(self.km, self.fn_name), encoding="utf-8")
        gr = subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
            capture_output=True, text=True,
        )
        if gr.returncode != 0:
            raise BeanCompileError(f"Native C++ compilation failed for {prog.name}:\n{gr.stderr}")
        self._lib = ctypes.CDLL(str(so_path))
        self._dispatch = getattr(self._lib, f"{self.fn_name}_dispatch")
        self._dispatch.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._dispatch.restype = None

    def close(self) -> None:
        self._tmp.cleanup()

    def run_native(
        self,
        inputs: Dict[str, Any],
        dims: Dict[str, int],
        oracles: Optional[Dict[str, Callable[[Tuple[float, ...]], float]]] = None,
        budget: ResourceBudget = ResourceBudget(),
        states: Optional[Dict[str, List[Any]]] = None,
    ) -> EvalOutcome:
        """Execute compiled native C++ algorithm with enforced budget & read-only oracle isolation."""
        budget.validate()
        prog = self.program
        oracle_fns = oracles or {}
        for o in prog.oracles:
            if o.name not in oracle_fns:
                raise BeanCompileError(f"Missing external oracle callback for {o.name!r}")

        # Check state byte budget before allocating
        state_bytes = 0
        for p in prog.states:
            sz = tensor_size(p.shape, dims)
            state_bytes += sz * (2 if p.dtype in ("f16", "bf16") else 4)
        if state_bytes > budget.max_state_bytes:
            return EvalOutcome(
                ok=False,
                domain_fault="state_budget_exceeded",
                detail=f"State footprint {state_bytes}B > budget {budget.max_state_bytes}B",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("state_budget_exceeded"),
            )

        keepalive: List[Any] = []
        arg_ptrs: List[int] = []
        out_arrays: Dict[str, Tuple[Any, str]] = {}
        state_arrays: Dict[str, Tuple[Any, str]] = {}

        for p in self.km.params:
            if not p.shape:
                if p.dtype == "i32":
                    val_c = ctypes.c_int(int(inputs[p.name]))
                else:
                    val_c = ctypes.c_float(float(inputs[p.name]))
                keepalive.append(val_c)
                arg_ptrs.append(ctypes.addressof(val_c))
            else:
                sz = tensor_size(p.shape, dims)
                ctype = ctypes.c_int if p.dtype == "i32" else ctypes.c_float
                arr_t = ctype * max(sz, 1)
                if p.is_output:
                    arr = arr_t()
                    out_arrays[p.name] = (arr, p.dtype)
                elif p.is_state:
                    if states is not None and p.name in states:
                        src = states[p.name]
                        if len(src) != sz:
                            raise BeanCompileError(f"State {p.name!r} length {len(src)} != expected {sz}")
                        arr = arr_t(*(int(v) if p.dtype == "i32" else float(v) for v in src))
                    else:
                        arr = arr_t()
                    state_arrays[p.name] = (arr, p.dtype)
                else:
                    src = inputs[p.name]
                    arr = arr_t(*(int(v) if p.dtype == "i32" else float(v) for v in src))
                keepalive.append(arr)
                arg_ptrs.append(ctypes.addressof(arr))

        for d in self.km.dim_args:
            dc = ctypes.c_int(int(dims[d]))
            keepalive.append(dc)
            arg_ptrs.append(ctypes.addressof(dc))

        c_budget = _CBeanAlgBudget(
            steps_used=0,
            max_steps=budget.max_steps,
            evals_used=0,
            max_evals=budget.max_oracle_evals,
            fault_code=0,
        )
        t0 = time.perf_counter()
        wall_exceeded = [False]

        for o in prog.oracles:
            fn_py = oracle_fns[o.name]

            def make_cb(f_py: Callable[[Tuple[float, ...]], float]) -> Any:
                def _cb(ptr: Any, n: int, _ctx: Any) -> float:
                    if (time.perf_counter() - t0) * 1000.0 > budget.max_wall_ms:
                        wall_exceeded[0] = True
                        c_budget.fault_code = 4
                        return 0.0
                    # Strict read-only copy passed to external objective!
                    ro_vec = tuple(float(ptr[i]) for i in range(n))
                    try:
                        val = float(f_py(ro_vec))
                    except Exception:
                        c_budget.fault_code = 3
                        return 0.0
                    if not math.isfinite(val):
                        c_budget.fault_code = 3
                        return 0.0
                    return val
                return _ORACLE_CB_TYPE(_cb)

            cb = make_cb(fn_py)
            keepalive.append(cb)
            arg_ptrs.append(ctypes.cast(cb, ctypes.c_void_p).value or 0)
            arg_ptrs.append(0)  # ctx = nullptr

        keepalive.append(c_budget)
        arg_ptrs.append(ctypes.addressof(c_budget))

        c_args = (ctypes.c_void_p * len(arg_ptrs))(*arg_ptrs)
        self._dispatch(c_args)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if wall_exceeded[0] or elapsed_ms > budget.max_wall_ms:
            return EvalOutcome(
                ok=False,
                domain_fault="wall_budget_exceeded",
                detail=f"Wall time {elapsed_ms:.1f}ms > budget {budget.max_wall_ms:.1f}ms",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("wall_budget_exceeded"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )
        if c_budget.fault_code == 1:
            return EvalOutcome(
                ok=False,
                domain_fault="step_budget_exceeded",
                detail=f"Step budget exceeded ({c_budget.steps_used} > {budget.max_steps})",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("step_budget_exceeded"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )
        if c_budget.fault_code == 2:
            return EvalOutcome(
                ok=False,
                domain_fault="oracle_budget_exceeded",
                detail=f"Oracle eval budget exceeded ({c_budget.evals_used} > {budget.max_oracle_evals})",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("oracle_budget_exceeded"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )
        if c_budget.fault_code == 3:
            return EvalOutcome(
                ok=False,
                domain_fault="nonfinite_output",
                detail="Non-finite value produced during native algorithmic execution",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("nonfinite_output"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )

        outs: Dict[str, List[float]] = {}
        for pname, (arr, _dt) in out_arrays.items():
            sz = tensor_size(self.typed.output_map[pname].shape, dims)
            vals = [float(arr[i]) for i in range(sz)]
            if any(not math.isfinite(v) for v in vals):
                return EvalOutcome(
                    ok=False,
                    domain_fault="nonfinite_output",
                    detail=f"Non-finite output in {pname}",
                    nonfinite_count=1,
                    fitness_penalty=domain_fault_penalty("nonfinite_output"),
                    steps_used=int(c_budget.steps_used),
                    oracle_evals_used=int(c_budget.evals_used),
                )
            outs[pname] = vals

        fstates: Dict[str, List[float]] = {}
        for pname, (arr, dt) in state_arrays.items():
            sz = tensor_size(self.typed.state_map[pname].shape, dims)
            fstates[pname] = [int(arr[i]) if dt == "i32" else float(arr[i]) for i in range(sz)]

        return EvalOutcome(
            ok=True,
            outputs=outs,
            steps_used=int(c_budget.steps_used),
            oracle_evals_used=int(c_budget.evals_used),
            final_states=fstates,
        )


# ============================================================================
# Independent Task Distributions & Meta-Optimization Campaign
# ============================================================================

@dataclass(frozen=True)
class TaskInstance:
    """Single isolated optimization task with read-only external objective."""

    task_id: str
    dims: Dict[str, int]
    inputs: Dict[str, Any]
    oracle_fn: Callable[[Tuple[float, ...]], float]
    oracle_name: str = "eval_obj"
    solution_output: str = "out_x"
    spec_metadata: Dict[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        payload = json.dumps(
            {
                "task_id": self.task_id,
                "dims": self.dims,
                "inputs": self.inputs,
                "oracle_name": self.oracle_name,
                "solution_output": self.solution_output,
                "spec_metadata": self.spec_metadata,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TaskDistribution:
    """Independent distribution of tasks for meta-evaluating candidate Bean algorithms."""

    name: str
    tasks: Tuple[TaskInstance, ...]

    def __post_init__(self) -> None:
        if not self.tasks:
            raise BeanCompileError(f"TaskDistribution {self.name!r} must contain at least one TaskInstance")

    def sha256(self) -> str:
        payload = json.dumps(
            {"name": self.name, "task_digests": [t.digest() for t in self.tasks]},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MetaFitnessSpec:
    """Independent meta-fitness aggregation (lower meta_loss is better)."""

    eval_cost_weight: float = 0.0
    max_allowed_failure_rate: float = 0.0
    reverify_solution_on_oracle: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eval_cost_weight": self.eval_cost_weight,
            "max_allowed_failure_rate": self.max_allowed_failure_rate,
            "reverify_solution_on_oracle": self.reverify_solution_on_oracle,
        }


@dataclass
class TaskEvalDetail:
    task_id: str
    ok: bool
    verified_objective: float
    steps_used: int
    oracle_evals_used: int
    domain_fault: Optional[str] = None
    penalty: float = 0.0


@dataclass
class MetaEvalReport:
    passed: bool
    status: str  # 'PASS' | 'DOMAIN_VIOLATION' | 'BUDGET_EXCEEDED' | 'COMPILE_FAIL' | 'SIGNATURE_MISMATCH' | 'REPRO_MISMATCH'
    meta_loss: float
    mean_objective: float
    total_steps: int
    total_oracle_evals: int
    lean_verified: bool
    task_details: List[TaskEvalDetail] = field(default_factory=list)
    detail: str = ""


class MetaOptimizationCampaign:
    """Frozen, tamper-evident meta-optimization campaign for evolving arbitrary Bean algorithms.

    Pins:
      - Signature template (inputs, states, oracles, outputs)
      - Independent `TaskDistribution` (SHA-256 verified before every evaluation)
      - Enforced `ResourceBudget` (max_steps, max_oracle_evals, max_state_bytes, max_wall_ms)
      - Independent `MetaFitnessSpec` (re-evaluates returned `out_x` directly on frozen task oracle!)

    Embeds ZERO search strategy or optimization algorithm.
    """

    _IMMUTABLE_ATTRS = frozenset({
        "_sig_json",
        "_sig_sha256",
        "_dist",
        "_dist_sha256",
        "_budget",
        "_fitness_spec",
        "distribution",
        "budget",
        "fitness_spec",
    })

    def __init__(
        self,
        signature_template: BeanProgram,
        distribution: TaskDistribution,
        budget: ResourceBudget = ResourceBudget(),
        fitness_spec: MetaFitnessSpec = MetaFitnessSpec(),
    ):
        object.__setattr__(self, "_frozen_ready", False)
        budget.validate()
        if not distribution.tasks:
            raise BeanCompileError("MetaOptimizationCampaign requires a non-empty TaskDistribution")
        sig_tp = typecheck_program(signature_template)
        from bean_evo_api import program_to_dict
        sig_json = json.dumps(program_to_dict(sig_tp.program), sort_keys=True)
        sig_sha = hashlib.sha256(sig_json.encode("utf-8")).hexdigest()
        dist_sha = distribution.sha256()

        object.__setattr__(self, "_sig_json", sig_json)
        object.__setattr__(self, "_sig_sha256", sig_sha)
        object.__setattr__(self, "_dist", distribution)
        object.__setattr__(self, "_dist_sha256", dist_sha)
        object.__setattr__(self, "_budget", budget)
        object.__setattr__(self, "_fitness_spec", fitness_spec)
        object.__setattr__(self, "_frozen_ready", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen_ready", False) and name in self._IMMUTABLE_ATTRS:
            raise AttributeError(f"MetaOptimizationCampaign attribute {name!r} is immutable")
        object.__setattr__(self, name, value)

    def _verify_integrity(self) -> TypedProgram:
        actual_sig_sha = hashlib.sha256(self._sig_json.encode("utf-8")).hexdigest()
        if actual_sig_sha != self._sig_sha256:
            raise BeanCompileError("MetaOptimizationCampaign signature template SHA-256 integrity failure")
        actual_dist_sha = self._dist.sha256()
        if actual_dist_sha != self._dist_sha256:
            raise BeanCompileError("MetaOptimizationCampaign TaskDistribution SHA-256 integrity failure")
        from bean_evo_api import program_from_dict
        return typecheck_program(program_from_dict(json.loads(self._sig_json)))

    @property
    def distribution(self) -> TaskDistribution:
        return self._dist

    @property
    def budget(self) -> ResourceBudget:
        return self._budget

    @property
    def fitness_spec(self) -> MetaFitnessSpec:
        return self._fitness_spec

    def evaluate_algorithm(
        self,
        candidate: Union[BeanProgram, GBeanFile],
        mode: str = "native",  # 'native' | 'interpreter' | 'both'
        check_lean: bool = False,
        repro_tol: float = 1e-3,
    ) -> MetaEvalReport:
        """Compile, execute, and independently score ANY candidate Bean algorithm under enforced budgets."""
        if mode not in ("native", "interpreter", "both"):
            raise BeanCompileError(f"Unsupported meta-evaluation mode {mode!r}")
        sig_tp = self._verify_integrity()

        try:
            prog = candidate.program if isinstance(candidate, GBeanFile) else candidate
            cand_tp = typecheck_program(prog)
        except BeanCompileError as err:
            return MetaEvalReport(
                passed=False, status="COMPILE_FAIL", meta_loss=1e7, mean_objective=1e7,
                total_steps=0, total_oracle_evals=0, lean_verified=False, detail=str(err),
            )

        sig_err = check_signature_match(cand_tp, sig_tp)
        if sig_err is not None:
            return MetaEvalReport(
                passed=False, status="SIGNATURE_MISMATCH", meta_loss=1e7, mean_objective=1e7,
                total_steps=0, total_oracle_evals=0, lean_verified=False, detail=sig_err,
            )

        compiled: Optional[CompiledBeanAlgorithm] = None
        lean_ok = False
        try:
            if mode in ("native", "both") or check_lean:
                compiled = CompiledBeanAlgorithm(prog, check_lean=check_lean)
                lean_ok = compiled.lean_verified
        except BeanCompileError as err:
            return MetaEvalReport(
                passed=False, status="COMPILE_FAIL", meta_loss=1e7, mean_objective=1e7,
                total_steps=0, total_oracle_evals=0, lean_verified=False, detail=str(err),
            )

        try:
            details: List[TaskEvalDetail] = []
            tot_steps = 0
            tot_evals = 0
            objs: List[float] = []
            penalties: List[float] = []
            first_fault: Optional[str] = None

            for task in self._dist.tasks:
                # Fresh isolated inputs copy + read-only oracle wrapper per task!
                task_inputs = {
                    k: (list(v) if isinstance(v, list) else v)
                    for k, v in task.inputs.items()
                }
                oracles = {task.oracle_name: task.oracle_fn}

                if mode == "interpreter":
                    out = interpret_bean_safe(cand_tp, task_inputs, task.dims, oracles=oracles, budget=self._budget)
                elif mode == "native":
                    assert compiled is not None
                    out = compiled.run_native(task_inputs, task.dims, oracles=oracles, budget=self._budget)
                else:
                    assert compiled is not None
                    out_nat = compiled.run_native(task_inputs, task.dims, oracles=oracles, budget=self._budget)
                    out_int = interpret_bean_safe(cand_tp, task_inputs, task.dims, oracles=oracles, budget=self._budget)
                    if out_nat.ok != out_int.ok:
                        return MetaEvalReport(
                            passed=False, status="REPRO_MISMATCH", meta_loss=1e7, mean_objective=1e7,
                            total_steps=out_nat.steps_used, total_oracle_evals=out_nat.oracle_evals_used,
                            lean_verified=lean_ok,
                            detail=f"Native ({out_nat.domain_fault}) vs Interpreter ({out_int.domain_fault}) mismatch on {task.task_id}",
                        )
                    if out_nat.ok:
                        for oname in out_nat.outputs:
                            err = max((abs(a - b) for a, b in zip(out_nat.outputs[oname], out_int.outputs[oname])), default=0.0)
                            if err > repro_tol:
                                return MetaEvalReport(
                                    passed=False, status="REPRO_MISMATCH", meta_loss=1e7, mean_objective=1e7,
                                    total_steps=out_nat.steps_used, total_oracle_evals=out_nat.oracle_evals_used,
                                    lean_verified=lean_ok,
                                    detail=f"Native vs Interpreter output {oname} diverged by {err:.3e} on {task.task_id}",
                                )
                    out = out_nat

                tot_steps += out.steps_used
                tot_evals += out.oracle_evals_used

                if not out.ok:
                    if first_fault is None:
                        first_fault = out.domain_fault or "domain_fault"
                    penalties.append(out.fitness_penalty)
                    details.append(TaskEvalDetail(
                        task_id=task.task_id, ok=False, verified_objective=out.fitness_penalty,
                        steps_used=out.steps_used, oracle_evals_used=out.oracle_evals_used,
                        domain_fault=out.domain_fault, penalty=out.fitness_penalty,
                    ))
                    continue

                # Independently re-evaluate returned `out_x` on the task's frozen oracle (anti-spoofing!)
                sol_vec = tuple(float(v) for v in out.outputs[task.solution_output])
                if self._fitness_spec.reverify_solution_on_oracle:
                    ver_obj = float(task.oracle_fn(sol_vec))
                else:
                    ver_obj = float(out.outputs["out_f"][0])
                if not math.isfinite(ver_obj):
                    pen = domain_fault_penalty("nonfinite_output")
                    penalties.append(pen)
                    if first_fault is None:
                        first_fault = "nonfinite_output"
                    details.append(TaskEvalDetail(
                        task_id=task.task_id, ok=False, verified_objective=pen,
                        steps_used=out.steps_used, oracle_evals_used=out.oracle_evals_used,
                        domain_fault="nonfinite_output", penalty=pen,
                    ))
                    continue

                objs.append(ver_obj)
                details.append(TaskEvalDetail(
                    task_id=task.task_id, ok=True, verified_objective=ver_obj,
                    steps_used=out.steps_used, oracle_evals_used=out.oracle_evals_used,
                ))

            n_tasks = len(self._dist.tasks)
            fail_rate = len(penalties) / float(n_tasks)
            mean_obj = sum(d.verified_objective for d in details) / float(n_tasks)
            meta_loss = mean_obj + self._fitness_spec.eval_cost_weight * (tot_evals / float(n_tasks))
            if fail_rate > self._fitness_spec.max_allowed_failure_rate:
                status = (
                    "BUDGET_EXCEEDED"
                    if first_fault in ("step_budget_exceeded", "oracle_budget_exceeded", "state_budget_exceeded", "wall_budget_exceeded")
                    else "DOMAIN_VIOLATION"
                )
                return MetaEvalReport(
                    passed=False, status=status, meta_loss=meta_loss, mean_objective=mean_obj,
                    total_steps=tot_steps, total_oracle_evals=tot_evals, lean_verified=lean_ok,
                    task_details=details, detail=f"Task failure rate {fail_rate:.2f} (first fault: {first_fault})",
                )
            return MetaEvalReport(
                passed=True, status="PASS", meta_loss=meta_loss, mean_objective=mean_obj,
                total_steps=tot_steps, total_oracle_evals=tot_evals, lean_verified=lean_ok,
                task_details=details,
            )
        finally:
            if compiled is not None:
                compiled.close()
