NVCC  ?= /usr/local/cuda/bin/nvcc
HIPCC ?= hipcc
CXX   ?= g++
ARCH  ?= native
BUILD := build

.PHONY: all lean_core runtime runtime_rocm compile test test_v06 test_v07 clean

all: lean_core runtime compile test

$(BUILD):
	mkdir -p $(BUILD)

lean_core:
	cd lean && lake build && lake build Bean.Verified Bean.Verified.MegaSound Bean.Verified.NextGenHW Bean.Verified.MultiGPU

runtime: $(BUILD)/bean_run_cuda $(BUILD)/bean_run_cpu $(BUILD)/libbean_alg_vm.so

$(BUILD)/bean_run_cuda: runtime/bean_run_cuda.cu | $(BUILD)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) $< -o $@ -lnvrtc -lcuda

$(BUILD)/bean_run_cpu: runtime/bean_run_cpu.cpp | $(BUILD)
	$(CXX) -O3 -std=c++17 -march=native -fopenmp $< -o $@ -ldl

$(BUILD)/libbean_alg_vm.so: runtime/bean_alg_vm.cu | $(BUILD)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC $< -o $@

runtime_rocm: $(BUILD)/bean_run_rocm $(BUILD)/libbean_alg_vm_rocm.so

$(BUILD)/bean_run_rocm: runtime/bean_run_rocm.cpp | $(BUILD)
	$(HIPCC) -O3 -std=c++17 $< -o $@ -lhiprtc

$(BUILD)/libbean_alg_vm_rocm.so: runtime/bean_alg_vm_rocm.cpp | $(BUILD)
	$(HIPCC) -O3 -std=c++17 -shared -fPIC $< -o $@

compile: lean_core
	mkdir -p out
	python3 src/beanc.py compile examples/flce_fwd.gbean --targets lean,cuda,cpu --check-lean
	python3 src/beanc.py compile examples/rmsnorm_swiglu.gbean --targets lean,cuda,cpu --check-lean
	python3 src/beanc.py compile examples/layernorm_gelu.bean --targets lean,cuda,cpu --check-lean
	python3 src/beanc.py compile examples/online_softmax.bean --targets lean,cuda,cpu --check-lean
	python3 src/beanc.py compile examples/fused_swiglu_linear.bean --targets lean,cuda,cpu --check-lean

test: runtime lean_core
	python3 tests/test_bean_suite.py
	python3 tests/test_bean_opt.py
	python3 tests/test_verified_compiler.py
	python3 tests/test_bean_extensions.py
	python3 tests/test_gbean_v2.py
	python3 tests/test_gbean_v2_differential.py
	python3 tests/test_v03_extensions.py
	python3 tests/test_audit_v03.py
	python3 tests/test_numerical_unification.py
	python3 tests/test_hw_and_bundles_v03.py
	python3 tests/test_ws7_gpu_lowering.py
	python3 tests/test_p4_attention_fast.py
	python3 tests/test_nextgen_legacy_hw.py
	python3 tests/test_bean_grad.py
	python3 tests/test_bean_scans.py
	python3 tests/test_triton_emitter.py
	python3 tests/test_bean_fuzz.py
	python3 tests/test_section1_correctness_v03.py
	python3 tests/test_tile_scan_and_fp4_v03.py
	python3 tests/test_sched_ir_and_perf_v03.py
	python3 tests/test_certified_opt_v03.py
	python3 tests/test_adversarial_v03.py
	python3 tests/test_strict_v1_batched_moe_fp8.py
	python3 tests/test_strict_v1_exec_coverage.py
	python3 tests/test_vjp_soundness_v03.py
	python3 tests/test_universal_perf_and_backends_v03.py
	python3 tests/test_release_gate_v03.py
	python3 tests/test_v04_m1_foundations.py
	python3 tests/test_v04_m2_device_tiles_and_envelope.py
	python3 tests/test_v04_m3_mega_ir_emit_verify.py
	python3 tests/test_v04_m4_genome_and_cache.py
	python3 tests/test_v04_m5_companion_lowerings.py
	python3 tests/test_v04_m6_llama_e2e_bench.py
	python3 tests/test_v04_m7_adversarial_fuzz_and_gates.py
	python3 tests/test_v04_audit_remediation.py
	python3 tests/test_v04_alpha2_p0.py
	python3 tests/test_v04_alpha2_p1_kernels.py
	python3 tests/test_v04_alpha2_p1_mega.py
	python3 tests/test_v04_alpha2_p2_mutable.py
	python3 tests/test_v04_p0_remediation.py
	python3 tests/test_v04_p0_footprint.py
	python3 tests/test_v04_p0_spills.py
	python3 tests/test_v04_p1_contract_general.py
	python3 tests/test_v04_p1_causal_pairbias.py
	python3 tests/test_v04_p1_mega_splitk_handoff.py
	python3 tests/test_v04_p1_fp8_tc.py
	python3 tests/test_v04_p2_strict_lean.py
	python3 tests/test_v04_p2_evolution.py
	python3 tests/test_v04_p3_nextgen_multigpu.py
	python3 tests/test_v04_surgical_additions.py
	python3 tests/test_v04_p4_validation_and_sanitizer.py
	python3 tests/test_v04_audit_36dda71_regressions.py
	python3 tests/test_v05_p0_foundations.py
	python3 tests/test_v05_p1_sparse_ragged_fp8.py
	python3 tests/test_v05_p2_cute_pallas.py
	python3 tests/test_v05_p3_hybrid_mega_nvrtc.py
	python3 tests/test_v05_p4_certified_opt_and_release.py
	python3 tests/test_v05_cbean_capsule.py
	python3 tests/test_v052_compiler_features.py
	python3 tests/test_v052_block_indirect_tc.py
	python3 tests/test_p0_packaging_lean_torch_cpp.py
	python3 tests/test_p1_nvrtc_throughput.py
	python3 tests/test_p2_equiv_cert.py
	python3 tests/test_v06_p0_splitk_fp4_hardening.py
	python3 tests/test_v06_p1_sparse.py
	python3 tests/test_v06_p2_stochastic.py
	python3 tests/test_v06_p3_numrepr.py
	python3 tests/test_v06_p4_cost_algebra.py
	python3 tests/test_v06_p5_vocab_expansion.py
	python3 tests/test_v06_p6_incremental.py
	python3 tests/test_v06_p7_acceptance.py
	python3 tests/test_v06_audit_p0_incremental_and_composition.py
	python3 tests/test_v06_audit_p0_cost_depths.py
	python3 tests/test_v06_audit_p0_equiv_soundness.py
	python3 tests/test_v06_audit_p1_stochastic_numrepr_cuda.py
	python3 tests/test_v06_e1_semantic_transforms.py
	python3 tests/test_v06_e2_approx_contracts.py
	python3 tests/test_v06_e3_lifetimes.py
	python3 tests/test_v06_e4_introspection.py
	python3 tests/test_v06_e5_composable_interfaces.py
	python3 tests/test_v06_e7_compositional_acceptance.py
	python3 tests/test_v06_release_falsification.py
	python3 tests/test_v07_m0_foundations.py
	python3 tests/test_v07_m71_exec_and_launch.py
	python3 tests/test_v07_m1_abstraction.py
	python3 tests/test_v07_m11_tensor_nd.py
	python3 tests/test_v07_m12_stateflow_scans.py
	python3 tests/test_v07_m13_higher_order_ad.py
	python3 tests/test_v07_m2_m3_reflect_ext.py
	python3 tests/test_v07_m4_m5_selfhost_bootstrap.py
	python3 tests/test_v07_m6_m7_m8.py
	python3 tests/test_v07_m9_acceptance_and_adversarial.py

test_v06: lean_core
	python3 scripts/ci_lean_axiom_audit.py
	python3 tests/test_p2_equiv_cert.py
	python3 tests/test_v06_p0_splitk_fp4_hardening.py
	python3 tests/test_v06_p1_sparse.py
	python3 tests/test_v06_p2_stochastic.py
	python3 tests/test_v06_p3_numrepr.py
	python3 tests/test_v06_p4_cost_algebra.py
	python3 tests/test_v06_p5_vocab_expansion.py
	python3 tests/test_v06_p6_incremental.py
	python3 tests/test_v06_p7_acceptance.py
	python3 tests/test_v06_audit_p0_incremental_and_composition.py
	python3 tests/test_v06_audit_p0_cost_depths.py
	python3 tests/test_v06_audit_p0_equiv_soundness.py
	python3 tests/test_v06_audit_p1_stochastic_numrepr_cuda.py
	python3 tests/test_v06_e1_semantic_transforms.py
	python3 tests/test_v06_e2_approx_contracts.py
	python3 tests/test_v06_e3_lifetimes.py
	python3 tests/test_v06_e4_introspection.py
	python3 tests/test_v06_e5_composable_interfaces.py
	python3 tests/test_v06_e7_compositional_acceptance.py
	python3 tests/test_v06_release_falsification.py

test_v07: runtime lean_core
	python3 scripts/ci_lean_axiom_audit.py
	python3 tests/test_v07_m0_foundations.py
	python3 tests/test_v07_m71_exec_and_launch.py
	python3 tests/test_v07_m1_abstraction.py
	python3 tests/test_v07_m11_tensor_nd.py
	python3 tests/test_v07_m12_stateflow_scans.py
	python3 tests/test_v07_m13_higher_order_ad.py
	python3 tests/test_v07_m2_m3_reflect_ext.py
	python3 tests/test_v07_m4_m5_selfhost_bootstrap.py
	python3 tests/test_v07_m6_m7_m8.py
	python3 tests/test_v07_m9_acceptance_and_adversarial.py

test_fast: runtime lean_core
	python3 scripts/run_tests_parallel.py

clean:
	rm -rf $(BUILD) out src/__pycache__ runtime/__pycache__
