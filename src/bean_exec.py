"""Unified Backend-Independent Native Execution API for Bean v0.7 (`bean_exec.py`).

Provides one clean, stdlib-first public lifecycle across CPU and CUDA/NVRTC backends:

    import bean_exec as bean

    artifact = bean.compile(program, target="cpu")   # or target="cuda" / "auto"
    handle = artifact.load()
    result = handle.execute(inputs, dims=dims)
    handle.release()

Eliminates downstream boilerplate: no private compiler imports, no manual C++/CUDA
compilation commands, and no manual launch-string parsing (`LaunchMeta.resolve_grid`,
`resolve_block`, `resolve_shared_memory` are used natively).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from bean_ast import BeanCompileError, BeanProgram, parse_bean_source
from bean_cpu_runner import (
    CpuCompileOptions,
    CpuCompileResult,
    CpuKernelHandle,
    CpuRunnerEngine,
    get_default_cpu_engine,
)
from bean_emit import emit_cuda
from bean_kir import KernelModule, LaunchMeta
from bean_launch import ArgABIMeta, TensorLayoutMeta, eval_sym_expr, parse_sym_expr
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import TypedProgram, typecheck_program


@dataclass
class ExecutionResult:
    target: str
    outputs: Dict[str, Any]
    states: Dict[str, Any]
    elapsed_ms: float
    dims: Dict[str, int]
    grid: Optional[Tuple[int, int, int]] = None
    block: Optional[Tuple[int, int, int]] = None
    shared_memory_bytes: int = 0


class ExecutionHandle:
    """Backend-independent loaded executable handle supporting repeated execution & cleanup."""

    def __init__(
        self,
        artifact: "CompiledArtifact",
        cpu_handle: Optional[CpuKernelHandle] = None,
        cuda_module: Any = None,
    ) -> None:
        self._artifact = artifact
        self._cpu_handle = cpu_handle
        self._cuda_module = cuda_module
        self._released = False
        self._invocations = 0

    @property
    def target(self) -> str:
        return self._artifact.target

    @property
    def launch(self) -> LaunchMeta:
        return self._artifact.launch

    @property
    def abi(self) -> ArgABIMeta:
        return self._artifact.abi

    @property
    def released(self) -> bool:
        return self._released

    def _ensure_alive(self) -> None:
        if self._released:
            raise BeanCompileError(f"ExecutionHandle for {self._artifact.name!r} has been released")

    def init_state(self, dims: Mapping[str, int], initial_states: Optional[Mapping[str, Any]] = None) -> None:
        self._ensure_alive()
        if self._cpu_handle is not None:
            self._cpu_handle.init_state(dims, initial_states=initial_states)
        else:
            raise BeanCompileError("Persistent handle state is currently supported directly on CPU handles; use bean_stateflow for stateful CUDA arenas")

    def reset_state(self) -> None:
        self._ensure_alive()
        if self._cpu_handle is not None:
            self._cpu_handle.reset_state()

    def get_state(self, output_as: str = "list") -> Dict[str, Any]:
        self._ensure_alive()
        if self._cpu_handle is not None:
            return self._cpu_handle.get_state(output_as=output_as)
        return {}

    def execute(
        self,
        inputs: Mapping[str, Any],
        dims: Mapping[str, int],
        *,
        states: Optional[Mapping[str, Any]] = None,
        use_persistent_state: bool = False,
        output_as: str = "list",
    ) -> ExecutionResult:
        self._ensure_alive()
        if self._artifact.target == "cpu":
            assert self._cpu_handle is not None
            res = self._cpu_handle.execute(
                inputs,
                dims,
                states=states,
                use_persistent_state=use_persistent_state,
                output_as=output_as,
            )
            self._invocations += 1
            return ExecutionResult(
                target="cpu",
                outputs=res.outputs,
                states=res.states,
                elapsed_ms=res.elapsed_ms,
                dims=res.dims,
            )

        if self._artifact.target == "cuda":
            return self._execute_cuda(inputs, dims, states=states, output_as=output_as)

        raise BeanCompileError(f"Unsupported execution target {self._artifact.target!r}")

    def _execute_cuda(
        self,
        inputs: Mapping[str, Any],
        dims: Mapping[str, int],
        *,
        states: Optional[Mapping[str, Any]] = None,
        output_as: str = "list",
    ) -> ExecutionResult:
        import bean_nvrtc
        try:
            import torch
        except ImportError as exc:
            raise BeanCompileError("CUDA execution through bean_exec requires PyTorch with CUDA") from exc
        if not torch.cuda.is_available():
            raise BeanCompileError("CUDA device is not available")

        km = self._artifact.km
        norm_dims = {k: int(v) for k, v in dims.items()}
        self._artifact.abi.validate_assumptions(norm_dims)

        # Structured LaunchMeta resolution (zero string eval!)
        grid = km.launch.resolve_grid(norm_dims)
        block = km.launch.resolve_block(norm_dims)
        smem = km.launch.resolve_shared_memory(norm_dims)

        dtype_map = {
            "f32": torch.float32,
            "f16": torch.float16,
            "bf16": torch.bfloat16,
            "i32": torch.int32,
            "u32": torch.int32,
            "i8": torch.int8,
            "u8": torch.uint8,
            "bool": torch.bool,
        }
        args: list[Any] = []
        out_tensors: Dict[str, Any] = {}
        state_tensors: Dict[str, Any] = {}

        for p in km.params:
            if not p.shape:
                val = inputs[p.name]
                args.append(int(val) if p.dtype in ("i32", "u32") else float(val))
            else:
                shape = tuple(eval_sym_expr(d, norm_dims, min_val=0) for d in p.shape)
                tdtype = dtype_map.get(p.dtype, torch.float32)
                if p.is_output:
                    t = torch.zeros(shape, dtype=tdtype, device="cuda")
                    out_tensors[p.name] = t
                    args.append(t)
                elif p.is_state:
                    if states is not None and p.name in states:
                        src = states[p.name]
                        t = src.to(device="cuda", dtype=tdtype).contiguous() if isinstance(src, torch.Tensor) else torch.tensor(src, dtype=tdtype, device="cuda").reshape(shape)
                    else:
                        t = torch.zeros(shape, dtype=tdtype, device="cuda")
                    state_tensors[p.name] = t
                    args.append(t)
                else:
                    src = inputs[p.name]
                    t = src.to(device="cuda", dtype=tdtype).contiguous() if isinstance(src, torch.Tensor) else torch.tensor(src, dtype=tdtype, device="cuda").reshape(shape)
                    args.append(t)

        for d in km.dim_args:
            args.append(int(norm_dims[d]))

        t0 = time.perf_counter()
        if grid[0] > 0 and grid[1] > 0 and grid[2] > 0:
            bean_nvrtc.execute(
                self._cuda_module,
                self._artifact.fn_name,
                grid,
                block,
                args,
                smem_bytes=smem,
                sync=True,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._invocations += 1

        if output_as == "torch":
            outs = out_tensors
            sts = state_tensors
        else:
            outs = {k: v.detach().cpu().reshape(-1).tolist() for k, v in out_tensors.items()}
            sts = {k: v.detach().cpu().reshape(-1).tolist() for k, v in state_tensors.items()}

        return ExecutionResult(
            target="cuda",
            outputs=outs,
            states=sts,
            elapsed_ms=elapsed_ms,
            dims=norm_dims,
            grid=grid,
            block=block,
            shared_memory_bytes=smem,
        )

    def synchronize(self) -> None:
        self._ensure_alive()
        if self._cpu_handle is not None:
            self._cpu_handle.synchronize()
        elif self._artifact.target == "cuda":
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    def inspect(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "target": self._artifact.target,
            "name": self._artifact.name,
            "fn_name": self._artifact.fn_name,
            "invocations": self._invocations,
            "released": self._released,
            "launch": self._artifact.launch.to_structured_dict(),
        }
        if self._cpu_handle is not None:
            ci = self._cpu_handle.inspect()
            info["compiler_id"] = ci.compiler_id
            info["openmp_enabled"] = ci.openmp_enabled
            info["persistent_state_bytes"] = ci.persistent_state_bytes
        return info

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._cpu_handle is not None:
            self._cpu_handle.release()
            self._cpu_handle = None
        if self._cuda_module is not None:
            try:
                if hasattr(self._cuda_module, "unload"):
                    self._cuda_module.unload()
            except Exception:
                pass
            self._cuda_module = None

    def __enter__(self) -> "ExecutionHandle":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


@dataclass
class CompiledArtifact:
    target: str
    name: str
    fn_name: str
    km: KernelModule
    abi: ArgABIMeta
    launch: LaunchMeta
    source: str
    from_cache: bool
    compile_ms: float
    _cpu_result: Optional[CpuCompileResult] = None
    _cuda_result: Any = None
    _cpu_engine: Optional[CpuRunnerEngine] = None

    def load(self) -> ExecutionHandle:
        if self.target == "cpu":
            assert self._cpu_result is not None
            eng = self._cpu_engine or get_default_cpu_engine()
            return ExecutionHandle(self, cpu_handle=eng.load(self._cpu_result))
        if self.target == "cuda":
            import bean_nvrtc
            mod = bean_nvrtc.load(self._cuda_result)
            return ExecutionHandle(self, cuda_module=mod)
        raise BeanCompileError(f"Unsupported artifact target {self.target!r}")

    def inspect(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "name": self.name,
            "fn_name": self.fn_name,
            "from_cache": self.from_cache,
            "compile_ms": self.compile_ms,
            "launch": self.launch.to_structured_dict(),
            "dim_args": list(self.abi.dim_args),
            "tensors": [t.name for t in self.abi.tensors],
            "scalars": [s[0] for s in self.abi.scalars],
        }


def _resolve_target(target: str) -> str:
    t = target.lower()
    if t in ("cpu", "cuda"):
        return t
    if t == "auto":
        try:
            import bean_nvrtc
            avail = bean_nvrtc.probe_nvrtc_environment()
            if avail.nvrtc_available and avail.cuda_driver_available:
                return "cuda"
        except Exception:
            pass
        return "cpu"
    raise BeanCompileError(f"Unsupported execution target {target!r}; expected 'cpu', 'cuda', or 'auto'")


def compile(
    program: Union[str, BeanProgram, TypedProgram, KernelModule],
    *,
    target: str = "cpu",
    schedule: Optional[Dict[str, Any]] = None,
    cpu_options: Optional[CpuCompileOptions] = None,
    cpu_engine: Optional[CpuRunnerEngine] = None,
    cuda_arch: Optional[str] = None,
    fn_name: Optional[str] = None,
) -> CompiledArtifact:
    """Compile a Bean program to a loadable, backend-independent `CompiledArtifact`."""
    resolved = _resolve_target(target)

    if resolved == "cpu":
        eng = cpu_engine or get_default_cpu_engine()
        cr = eng.compile(program, options=cpu_options, schedule=schedule, fn_name=fn_name)
        return CompiledArtifact(
            target="cpu",
            name=cr.km.name,
            fn_name=cr.fn_name,
            km=cr.km,
            abi=cr.abi,
            launch=cr.launch,
            source=cr.cpp_source,
            from_cache=cr.from_cache,
            compile_ms=cr.compile_ms,
            _cpu_result=cr,
            _cpu_engine=eng,
        )

    # CUDA via bean_nvrtc
    import bean_nvrtc
    if isinstance(program, KernelModule):
        km = program
    else:
        if isinstance(program, str):
            tp = typecheck_program(parse_bean_source(program))
        elif isinstance(program, BeanProgram):
            tp = typecheck_program(program)
        elif isinstance(program, TypedProgram):
            tp = program
        else:
            raise BeanCompileError(f"Unsupported program type: {type(program).__name__}")
        schema = derive_schedule_schema(tp, "cuda")
        q_vec = schema.default_vector()
        sdict = schema.unpack(q_vec)
        if schedule:
            sdict.update(schedule)
        km = lower_typed_program(tp, "cuda", sdict, q_vec)

    kname = fn_name or f"bean_cuda_{km.name}"
    cu_src = emit_cuda(km, kname)
    t0 = time.perf_counter()
    arch_str = cuda_arch or "sm_86"
    nvrtc_res = bean_nvrtc.compile(cu_src, arch=arch_str, name=f"{kname}.cu")
    compile_ms = (time.perf_counter() - t0) * 1000.0

    from bean_cpu_runner import _build_arg_abi
    abi = _build_arg_abi(km, kname)
    abi_cuda = ArgABIMeta(
        kernel_name=abi.kernel_name,
        target="cuda",
        tensors=abi.tensors,
        scalars=abi.scalars,
        dim_args=abi.dim_args,
        uses_atomic=abi.uses_atomic,
        atomic_outputs=abi.atomic_outputs,
        workspace_bytes_expr=abi.workspace_bytes_expr,
        assumptions=abi.assumptions,
    )
    km.launch.arg_abi = abi_cuda
    return CompiledArtifact(
        target="cuda",
        name=km.name,
        fn_name=kname,
        km=km,
        abi=abi_cuda,
        launch=km.launch,
        source=cu_src,
        from_cache=bool(getattr(nvrtc_res, "from_cache", False)),
        compile_ms=compile_ms,
        _cuda_result=nvrtc_res,
    )
