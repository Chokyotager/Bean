#!/usr/bin/env python3
"""Bean v0.7 M0 — Architectural Foundations, Frozen v0.6 Compatibility Corpus & Safe Module Hashing."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import types
import warnings

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_meta
from bean_meta import FrozenObjective, _hash_callable_impl, _hash_value_recursive, _lookup_module_attr
from bean_ast import Param, parse_bean_file, parse_bean_source
from bean_typecheck import typecheck_program
from bean_gbean import parse_gbean_any_file, format_bean
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_emit import emit_cpu, emit_cuda
from bean_cbean import (
    CBeanCapsule, CapsuleDagSpec, CapsuleIOSig, CapsuleStage, format_cbean, parse_cbean_text,
)
from bean_gbean import GBeanFile
from bean_mega_ir import MegaGraph, MegaBuffer, MegaNode
from bean_kir import KernelModule, LaunchMeta
from bean_tile_ir import TileProgramIR


def test_numpy_module_hashing_warning_free() -> None:
    """_hash_value_recursive & FrozenObjective must never emit NumPy FutureWarning on deprecated aliases."""
    try:
        import numpy as np
    except ImportError:
        print("  [skip] numpy not installed")
        return

    def obj_using_numpy_and_builtins(x):
        # Co-names deliberately include deprecated NumPy scalar aliases: str, bool, int, float, object, complex
        _tag = str(len(x))
        _flag = bool(len(x) > 0)
        _n = int(len(x))
        _c = complex(1.0, 0.0)
        _o = object.__name__
        arr = np.asarray(x, dtype=np.float32)
        return float(np.sum(arr * arr)) + float(_n * 0 + (1 if _flag and _tag and _o and _c.real > 0 else 0) * 0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        h1 = _hash_callable_impl(obj_using_numpy_and_builtins)
        h2 = _hash_callable_impl(obj_using_numpy_and_builtins)
        fobj = FrozenObjective("host_callable", host_fn=obj_using_numpy_and_builtins)
        fobj.verify_integrity()
        val = fobj((1.0, 2.0, 3.0))
        assert abs(val - 14.0) < 1e-5

        # Also exercise _hash_value_recursive directly with explicit deprecated attr_hints
        h_direct = hashlib.sha256()
        _hash_value_recursive(
            np,
            h_direct,
            set(),
            {},
            0,
            attr_hints={"sum", "asarray", "float32", "str", "bool", "int", "float", "object", "complex", "long", "bool8", "str0"},
        )

    assert caught == [], f"Unexpected warnings during NumPy hashing: {[(w.category.__name__, str(w.message)) for w in caught]}"
    assert h1 == h2 and len(h1) == 64

    # Verify real attributes in vars(np) ARE still found and hashed
    found_sum, val_sum = _lookup_module_attr(np, "sum")
    assert found_sum and val_sum is np.sum
    found_str, _ = _lookup_module_attr(np, "str")
    assert not found_str, "Deprecated numpy.str alias must not be resolved via __getattr__"
    print("  [PASS] NumPy module hashing is warning-free and preserves real attribute discovery")


def test_simulated_numpy2_futurewarning_module() -> None:
    """Simulated NumPy 2.x PEP 562 module emitting FutureWarning on deprecated aliases must stay silent."""
    sim_np = types.ModuleType("sim_numpy2")
    sim_np.scale = 2.0
    sim_np.__all__ = ["scale", "lazy_factor"]

    state = {"lazy_factor": 3.0}

    def _sim_getattr(name: str):
        if name in ("str", "bool", "int", "float", "object", "complex", "long"):
            warnings.warn(f"In NumPy 2.x `sim_numpy2.{name}` is deprecated", FutureWarning)
            return str
        if name == "lazy_factor":
            return state["lazy_factor"]
        raise AttributeError(name)

    sim_np.__getattr__ = _sim_getattr

    def fn(x):
        _s = str(x[0])
        return float(x[0]) * sim_np.scale * sim_np.lazy_factor + (0.0 if _s else 0.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        h_before = _hash_callable_impl(fn)
        # Mutate exported dynamic attribute -> hash MUST change!
        state["lazy_factor"] = 7.0
        h_after = _hash_callable_impl(fn)
        # Mutate normal vars() attribute -> hash MUST change!
        sim_np.scale = 5.0
        h_after2 = _hash_callable_impl(fn)

    assert caught == [], f"Unexpected warnings on simulated NumPy 2.x module: {caught}"
    assert h_before != h_after, "Mutating exported dynamic attribute must change hash"
    assert h_after != h_after2, "Mutating module dict attribute must change hash"
    print("  [PASS] Simulated NumPy 2.x module: zero warnings + full dynamic/static tamper sensitivity")


def test_dynamic_module_attributes_and_subclasses() -> None:
    """PEP 562 modules without __all__ and ModuleType subclasses preserve dynamic dependency hashing."""
    # 1. PEP 562 dynamic module without __all__
    dyn_state = {"ALPHA": 1.25}
    dyn_mod = types.ModuleType("bean_test_dyn_mod")

    def _dyn_getattr(name: str):
        if name == "ALPHA":
            return dyn_state["ALPHA"]
        raise AttributeError(name)

    dyn_mod.__getattr__ = _dyn_getattr

    def fn_dyn(x):
        return float(x[0]) * dyn_mod.ALPHA

    h1 = _hash_callable_impl(fn_dyn)
    dyn_state["ALPHA"] = 2.5
    h2 = _hash_callable_impl(fn_dyn)
    assert h1 != h2, "PEP 562 dynamic attribute mutation must be detected"

    # 2. Custom ModuleType subclass with property descriptor
    class PropModule(types.ModuleType):
        def __init__(self, name: str, val: float):
            super().__init__(name)
            self._val = val

        @property
        def GAIN(self) -> float:
            return self._val

    pm = PropModule("bean_test_prop_mod", 4.0)

    def fn_prop(x):
        return float(x[0]) * pm.GAIN

    hp1 = _hash_callable_impl(fn_prop)
    pm._val = 9.0
    hp2 = _hash_callable_impl(fn_prop)
    assert hp1 != hp2, "ModuleType subclass @property mutation must be detected"

    # 3. Plain ModuleType without __getattr__
    plain_mod = types.ModuleType("bean_test_plain_mod")
    plain_mod.K = 10
    assert _lookup_module_attr(plain_mod, "K") == (True, 10)
    assert _lookup_module_attr(plain_mod, "MISSING") == (False, None)
    print("  [PASS] Dynamic PEP 562 modules, ModuleType subclasses, and plain modules verified")


def test_frozen_v06_compatibility_corpus() -> None:
    """Verify frozen v0.6 compatibility across .bean, .gbean v1/v2, .cbean, KIR, MegaGraph, and v0.6 APIs."""
    # 1. .bean source corpus -> parse -> typecheck -> lower -> emit CPU/CUDA
    bean_examples = [
        "examples/flce_fwd.bean",
        "examples/bf16_linear_gelu.bean",
        "examples/online_softmax.bean",
        "examples/fused_swiglu_linear.bean",
        "examples/layernorm_gelu.bean",
    ]
    for rel in bean_examples:
        p = ROOT / rel
        assert p.is_file(), f"Missing frozen v0.6 example: {rel}"
        prog = parse_bean_file(str(p))
        typed = typecheck_program(prog)
        sc_cpu = derive_schedule_schema(typed, "cpu")
        sc_cuda = derive_schedule_schema(typed, "cuda")
        q_cpu = sc_cpu.default_vector()
        q_cuda = sc_cuda.default_vector()
        km_cpu = lower_typed_program(typed, "cpu", sc_cpu.unpack(q_cpu), q_cpu)
        km_cuda = lower_typed_program(typed, "cuda", sc_cuda.unpack(q_cuda), q_cuda)
        assert isinstance(km_cpu, KernelModule) and isinstance(km_cpu.launch, LaunchMeta)
        assert isinstance(km_cuda, KernelModule) and isinstance(km_cuda.launch, LaunchMeta)
        cpp = emit_cpu(km_cpu, prog.name)
        cu = emit_cuda(km_cuda, prog.name)
        assert len(cpp) > 100 and len(cu) > 100
        # Source round-trip
        re_prog = parse_bean_source(format_bean(prog))
        assert re_prog.name == prog.name

    # 2. .gbean v1 and v2 genome corpus
    gbean_examples = [
        "examples/flce_fwd.gbean",
        "examples/flce_fwd_v2.gbean",
        "examples/rmsnorm_swiglu.gbean",
    ]
    for rel in gbean_examples:
        p = ROOT / rel
        assert p.is_file(), f"Missing frozen v0.6 genome: {rel}"
        gbf = parse_gbean_any_file(str(p))
        prog = gbf.program
        typed = typecheck_program(prog)
        assert typed.program.name == prog.name

    # 3. .cbean capsule round-trip
    src = (
        "bean v06_stage(X: f32[M, N]) -> (Y: f32[M, N]) {\n"
        "  par m in 0..M {\n"
        "    par n in 0..N {\n"
        "      Y[m, n] := X[m, n] + 1.0\n"
        "    }\n"
        "  }\n"
        "}\n"
    )
    gbf_stage = GBeanFile.from_program_v2(parse_bean_source(src))
    cap = CBeanCapsule(
        name="v06_compat_cap",
        io_sig=CapsuleIOSig(
            inputs=(Param("X", "f32", ["M", "N"]),),
            outputs=(Param("Y", "f32", ["M", "N"], is_output=True),),
        ),
        state_sig=(),
        fwd_dag=CapsuleDagSpec(
            name="fwd",
            stages=(
                CapsuleStage(
                    stage_id="s0",
                    kind="gbean_v2",
                    inputs={"X": "X"},
                    outputs={"Y": "Y"},
                    gbean_v2=gbf_stage,
                ),
            ),
        ),
    )
    txt = format_cbean(cap)
    cap2 = parse_cbean_text(txt)
    assert cap2.name == cap.name and len(cap2.fwd_dag.stages) == 1

    # 4. MegaGraph & TileProgramIR compatibility
    mg = MegaGraph(
        name="v06_compat_mg",
        buffers={
            "X": MegaBuffer(name="X", dtype="f32", shape=("M", "N"), kind="input"),
            "Y": MegaBuffer(name="Y", dtype="f32", shape=("M", "N"), kind="output"),
        },
        nodes=[],
        edges=[],
    )
    assert len(mg.buffers) == 2
    assert TileProgramIR is not None

    # 5. Core v0.6 public APIs import and execute cleanly
    import bean_equiv
    import bean_transform
    import bean_approx
    import bean_cost
    import bean_lifetime
    import bean_introspect
    import bean_compose
    import bean_incremental
    import bean_vocab
    import bean_sparse
    import bean_stochastic
    import bean_numrepr

    src_ref = (
        "bean v06_f(A: f32[M, N], B: f32[M, N], C: f32[M, N]) -> (Y: f32[M, N]) {\n"
        "  par m in 0..M {\n"
        "    par n in 0..N {\n"
        "      Y[m, n] := A[m, n] * C[m, n] + B[m, n] * C[m, n]\n"
        "    }\n"
        "  }\n"
        "}\n"
    )
    cost_r = bean_cost.analyze_program_cost(src_ref)
    assert cost_r is not None
    trs = bean_transform.enumerate_transformations(src_ref)
    assert len(trs) >= 1
    fp = bean_introspect.introspect_bean(src_ref)
    assert fp.identities.canonical_ast_sha256 and fp.identities.raw_genome_sha256
    rcp_spec = bean_approx.make_rcp_newton_approx(iterations=1)
    assert rcp_spec.contract.abs_error >= 0.08, "v0.6 sound rcp(1) bound must remain preserved"
    print("  [PASS] Frozen v0.6 compatibility corpus (.bean, .gbean v1/v2, .cbean, KIR, MegaGraph, v0.6 APIs)")


if __name__ == "__main__":
    print("=== Bean v0.7 M0: Foundations, Safe Module Hashing & Frozen v0.6 Corpus ===")
    test_numpy_module_hashing_warning_free()
    test_simulated_numpy2_futurewarning_module()
    test_dynamic_module_attributes_and_subclasses()
    test_frozen_v06_compatibility_corpus()
    print("ALL M0 TESTS PASSED!")
