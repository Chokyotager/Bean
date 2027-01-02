# Bean v0.6 → v0.7 Migration & Compatibility Guide

## 1. Backward Compatibility Guarantees

Bean v0.7 preserves **100% backward compatibility** with the frozen v0.6 compatibility corpus (`tests/test_v07_m0_foundations.py`):

- **`.bean` source programs**: All existing v0.3–v0.6 `.bean` programs parse, typecheck, lower, emit, and verify identically.
- **`.gbean` v1 and v2 genomes**: Unmodified wire formats and decoders (`decode_total_genome`, `decode_gbean_v2`). The new universal genomic encoding lives cleanly in a strictly versioned `version=3` format (`bean_genome_v3.GenomeV3`) with lossless JSON serialization.
- **`.cbean` capsules, `MegaGraph`, `KernelIR`, `TileProgramIR`**: All existing constructors and fields remain compatible. `LaunchMeta` retains every existing positional/keyword argument (`target`, `grid_expr`, `block_dims`, `dynamic_smem_bytes`, `threads_per_cta`, `uses_atomic`, `atomic_outputs`, `warp_size`, `min_blocks_per_sm`) while adding structured symbolic resolution methods (`resolve_grid`, `resolve_block`, `resolve_shared_memory`).
- **v0.6 Verification & Cache Boundaries**: Authoritative Lean replay (`verify_evidence_mode="authoritative"`), HMAC-protected `trusted_local_cache`, sound `bean_approx` bounds, and `bean_cost` structural-recursion proofs are preserved intact.

## 2. Recommended Downstream Upgrades

| v0.6 Pattern | v0.7 Recommended Public API |
|---|---|
| Manual `emit_cpu` + `subprocess.run(["g++", ...])` + `ctypes` | `bean_exec.compile(src, target="cpu").load().execute(inputs, dims)` or `bean_cpu_runner` |
| Parsing `km.launch.grid_expr` strings manually | `km.launch.resolve_grid(dims)`, `resolve_block(dims)`, `resolve_shared_memory(dims)` |
| Manual 2D loops for 4D attention / MoE contractions | `bean_tensor.lower_einsum_to_bean("attn", "bhtd,bhsd->bhts")` |
| Python-per-stage loop over multi-stage kernels | `bean_stateflow.compile_stateflow_cpu(...)` or `NativeCudaGraphStateFlowHandle(...)` |
| Single-order `bean_grad` only | `bean_ad.jvp`, `vjp`, `hvp`, `grad_of_grad`, `reverse_over_forward`, `nth_order_jvp` |
| Low-level `CudaAlgVM.run_batch(...)` plumbing | `bean_cuda_vm.evaluate_candidate_batch(genomes, [BatchTaskSpec(...)], backend="auto")` |
| Manual `FrozenObjective` with NumPy 2.x warning workarounds | Fixed natively in `bean_meta._lookup_module_attr` via safe `vars(mod)` inspection (zero warnings) |
