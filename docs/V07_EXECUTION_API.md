# Bean v0.7 — Public Execution, Launch Metadata & Persistent Machine APIs

## 1. Unified Native Execution (`bean_exec.py`)

External Python consumers can compile, load, execute, inspect, and release any Bean program without private compiler imports, launch-string parsing, or manual C++/CUDA invocation:

```python
import bean_exec as bean

src = """
bean dot_add(A: f32[M, N], B: f32[M, N]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := A[m, n] * 2.0 + B[m, n]
    }
  }
}
"""

artifact = bean.compile(src, target="cpu")   # "cpu", "cuda", or "auto"
with artifact.load() as handle:
    res = handle.execute({"A": a_vals, "B": b_vals}, dims={"M": 16, "N": 24})
    y = res.outputs["C"]
```

## 2. Stdlib-Only Native CPU Runner (`bean_cpu_runner.py`)

Mirrors `bean_nvrtc.py` with zero mandatory NumPy or PyTorch dependencies:
- `probe_cpu_environment()` — probes `g++`/`clang++` and OpenMP support.
- `CpuRunnerEngine(cache_dir=...)` — content-addressed disk + memory cache with atomic `os.replace` and `fcntl.flock` concurrent compilation safety.
- `CpuKernelHandle`: `execute(...)`, `init_state(...)`, `get_state()`, `reset_state()`, `inspect()`, `synchronize()`, `release()`.
- Strict ABI validation: detects missing dims, negative dims, `assume` contract violations, buffer length mismatches, and use-after-release.

## 3. Structured `LaunchMeta` (`bean_launch.py` + `bean_kir.py`)

Every `KernelModule.launch` exposes validated, overflow-checked symbolic resolution with **zero `eval()`**:

```python
grid = artifact.launch.resolve_grid({"M": 130, "H": 8, "B": 2})      # -> (3, 8, 2)
block = artifact.launch.resolve_block({"M": 130})                    # -> (128, 1, 1)
smem = artifact.launch.resolve_shared_memory({"K": 256})             # -> 5120
dims_needed = artifact.launch.free_dims()                            # -> ('B', 'H', 'K', 'M')
```

Supports `+`, `-`, `*`, `//`, `%`, `cdiv`, `min`, `max`, strict missing-dim diagnostics, signed 64-bit overflow detection, and per-target hardware limits (`CUDA_LAUNCH_LIMITS`, `ROCM_LAUNCH_LIMITS`, `CPU_LAUNCH_LIMITS`).

## 4. Stateful Multi-Stage Plans & CUDA Graphs (`bean_stateflow.py`)

- `compile_stateflow_cpu(graph, dims)` — compiles an entire multi-stage loop graph into ONE native C++ shared library call with persistent arena + tamper-evident `snapshot()`/`restore()`.
- `NativeCudaGraphStateFlowHandle(graph, dims, use_cuda_graph=True)` — allocates a persistent GPU arena, compiles every stage once via `bean_nvrtc`, captures a CUDA Graph, and replays the full multi-stage loop in a single graph replay.

## 5. Persistent Computational Machines & Batched GPU VM (`bean_machines.py`, `bean_cuda_vm.py`)

```python
machine = spec.instantiate(seed=42)
candidates = machine.ask(batch_size=32)
machine.tell(scores)
ckpt = machine.snapshot()
machine.restore(ckpt)

# Single-launch batched GPU VM evaluation (with automatic deterministic CPU fallback)
summary = evaluate_candidate_batch(genomes, [BatchTaskSpec(pop_size=8, dim=4, steps=10)], backend="auto")
```
