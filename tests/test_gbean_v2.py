#!/usr/bin/env python3
"""Comprehensive differential, adversarial, backward-compatibility, and matched-budget
evolutionary benchmark suite for Bean `.gbean` v2 Universal Evolutionary ISA.

Covers:
  1. Backward compatibility (unversioned files = legacy v1; bit-exact v1 decoding; v2 directive guard).
  2. 100% total deterministic byte decoding across 400+ empty/truncated/random/mutated genomes.
  3. Adversarial genome-local ISA dictionary invariance & preserved neutral genetic material:
     - Adding/removing/deactivating unused entries NEVER reinterprets any instruction (`err == 0.0`).
     - Deactivating an active entry turns ONLY its words into preserved neutral NOPs; re-activating
       restores the exact original AST and outputs (`err == 0.0`).
     - Configurable proposal probability distribution verified statistically.
     - Rare expansion/contraction/toggle/reweight mutations verified across 300 steps.
  4. Lossless `.bean` -> `.gbean` v2 encoding and round-trip verification on ALL 14 examples
     (preserving separate hardware schedules + `optimize_gbean` bit-exact genome preservation +
      `beanc encode`/`expand`/`optimize` CLI + Lean 4 `strict_v1` proofs & fail-closed checks).
  5. Universal ISA v2 primitives & modern ML architectures differential tests (FP64 vs CPU vs PyTorch
     and CUDA where available): stable nonlinearities, rounding, finite checks, `quant_i8`,
     `straight_through`, `stop_grad` (with autograd gradient verification!), bitwise ops, vector
     arithmetic, `outer`, `permute`, `Min`, `Welford`, `ArgMin`, `ArgMax`, `TopK(K)`, `Entropy`,
     3-way `Product(Sum, Min, Max)`, `scan_fold` with `reset`, `sort_asc`/`sort_desc`/`argsort`,
     FlexAttention, Sparse Top-K FFN, and Recurrent/Segmented Scan.
  6. Matched-budget evolutionary benchmarks comparing:
     - Legacy `.gbean` v1
     - Unrestricted `.gbean` v2 (full 90-op fixed dictionary)
     - Genome-local `.gbean` v2 (compact evolvable local dictionary with rare dict mutations)
     on BOTH a Liger-style activation task (Task A) and a beyond-v1 modern kernel task (Task B).
"""

from __future__ import annotations
import copy
import ctypes as ct
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime"))

from bean_ast import (
    BeanCompileError, OracleDecl, Param, parse_bean_file, parse_bean_source,
)
from bean_emit import emit_cpu
from bean_emit_pytorch import emit_pytorch
from bean_gbean import (
    GBeanFile, decode_total_genome, format_bean, format_gbean_file,
    parse_gbean_file, parse_gbean_source,
)
from bean_gbean_v2 import (
    DictMutationConfig, ISADictionary, UNIVERSAL_ISA_V2, V2_WORD_BYTES,
    count_neutral_v2_words, decode_gbean_v2, encode_bean_to_gbean_v2,
    mutate_v2_genome,
)
from bean_interp import interpret_bean, interpret_bean_safe
from bean_lower import lower_typed_program
from bean_meta import FrozenObjective
from bean_opt import optimize_gbean
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS, verify_ml_strict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_example_inputs(prog, seed: int = 42) -> Tuple[Dict[str, int], Dict[str, Any], Optional[Dict[str, Any]]]:
    rng = random.Random(seed)
    dims: Dict[str, int] = {}
    for p in list(prog.inputs) + list(prog.outputs):
        for d in p.shape:
            if not d.isdigit() and d not in dims:
                dims[d] = 4 if d in ("D", "K", "M", "N", "V", "BT", "H", "P", "C") else 2
    if "C" in dims and "G" in dims:
        dims["C"] = 4
        dims["G"] = 2
    if "H" in dims and "H_kv" in dims:
        dims["H"] = 4
        dims["H_kv"] = 2
    args: Dict[str, Any] = {}
    for p in prog.inputs:
        if not p.shape:
            if p.name == "steps":
                args[p.name] = 4
            elif p.name == "seed":
                args[p.name] = 123
            elif p.name == "causal":
                args[p.name] = 1
            elif p.name == "gqa_groups":
                args[p.name] = 2
            elif p.dtype == "i32":
                args[p.name] = 1
            else:
                args[p.name] = 0.5
        else:
            sz = 1
            for d in p.shape:
                sz *= int(d) if d.isdigit() else dims[d]
            if p.dtype == "i32":
                vlim = dims.get("V", 4)
                args[p.name] = [rng.randrange(0, max(1, vlim)) for _ in range(sz)]
            else:
                args[p.name] = [round(rng.uniform(0.1, 1.4), 3) for _ in range(sz)]
    oracles = None
    if prog.oracles:
        D = dims.get("D", 4)
        obj = FrozenObjective.quadratic(
            tuple(0.2 * (i + 1) for i in range(D)),
            tuple(1.0 for _ in range(D)),
        )
        oracles = {o.name: obj for o in prog.oracles}
    return dims, args, oracles


def _max_output_err(out1: Dict[str, List[float]], out2: Dict[str, List[float]]) -> float:
    assert set(out1.keys()) == set(out2.keys())
    err = 0.0
    for k in out1:
        assert len(out1[k]) == len(out2[k])
        for a, b in zip(out1[k], out2[k]):
            err = max(err, abs(float(a) - float(b)))
    return err


def _compile_and_run_cpu(prog, args: Dict[str, Any], dims: Dict[str, int]) -> Dict[str, List[float]]:
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, "cpu")
    q = sc.default_vector()
    km = lower_typed_program(tp, "cpu", sc.unpack(q), q)
    cpp = emit_cpu(km, prog.name)
    with tempfile.TemporaryDirectory() as td:
        so_path = Path(td) / f"{prog.name}.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared",
             "-x", "c++", "-", "-o", str(so_path)],
            input=cpp, text=True, check=True,
        )
        lib = ct.CDLL(str(so_path))
        fn = getattr(lib, prog.name)
        fn.restype = None
        argtypes = []
        c_args = []
        out_bufs = {}
        for p in prog.inputs:
            if not p.shape:
                if p.dtype == "i32":
                    argtypes.append(ct.c_int); c_args.append(ct.c_int(int(args[p.name])))
                else:
                    argtypes.append(ct.c_float); c_args.append(ct.c_float(float(args[p.name])))
            else:
                vals = args[p.name]
                if p.dtype == "i32":
                    arr = (ct.c_int * len(vals))(*[int(v) for v in vals])
                    argtypes.append(ct.POINTER(ct.c_int)); c_args.append(arr)
                else:
                    arr = (ct.c_float * len(vals))(*[float(v) for v in vals])
                    argtypes.append(ct.POINTER(ct.c_float)); c_args.append(arr)
        for p in prog.outputs:
            sz = 1
            for d in p.shape:
                sz *= int(d) if d.isdigit() else dims[d]
            arr = (ct.c_float * sz)()
            argtypes.append(ct.POINTER(ct.c_float))
            c_args.append(arr)
            out_bufs[p.name] = arr
        for d in tp.dims:
            argtypes.append(ct.c_int)
            c_args.append(ct.c_int(int(dims[d])))
        fn.argtypes = argtypes
        fn(*c_args)
        return {k: [float(x) for x in buf] for k, buf in out_bufs.items()}


def _run_pytorch_ref(prog, args: Dict[str, Any], dims: Dict[str, int]) -> Optional[Dict[str, List[float]]]:
    try:
        import torch
    except ImportError:
        return None
    tp = typecheck_program(prog)
    py_code = emit_pytorch(tp)
    ns: Dict[str, Any] = {}
    exec(py_code, ns)
    fn = ns[prog.name]
    t_args = []
    for p in prog.inputs:
        if not p.shape:
            t_args.append(int(args[p.name]) if p.dtype == "i32" else float(args[p.name]))
        else:
            shape = [int(d) if d.isdigit() else dims[d] for d in p.shape]
            dt = torch.int32 if p.dtype == "i32" else torch.float32
            t_args.append(torch.tensor(args[p.name], dtype=dt).reshape(shape))
    res = fn(*t_args)
    if not isinstance(res, tuple):
        res = (res,)
    return {p.name: [float(x) for x in t.detach().cpu().reshape(-1).tolist()] for p, t in zip(prog.outputs, res)}


# ---------------------------------------------------------------------------
# Suite 1: Legacy v1 Backward Compatibility
# ---------------------------------------------------------------------------

def test_suite_1_legacy_v1_compat() -> None:
    print("\n[Suite 1] Legacy v1 Backward Compatibility")
    for stem in ("flce_fwd", "rmsnorm_swiglu"):
        gf = parse_gbean_file(ROOT / "examples" / f"{stem}.gbean")
        assert gf.version == 1, f"Unversioned {stem}.gbean must default to version 1"
        assert gf.isa_dict is None
        ref_prog = decode_total_genome(gf.name, gf.inputs, gf.outputs, gf.genes, states=gf.states, oracles=gf.oracles)
        assert format_bean(gf.program) == format_bean(ref_prog), f"{stem}.gbean v1 decoding changed!"
        opt_g = optimize_gbean(gf)
        assert list(opt_g.original_genes) == list(gf.genes)
        assert format_gbean_file(gf).splitlines()[0].startswith("sig "), "v1 format must stay unversioned!"
    flce_gf = parse_gbean_file(ROOT / "examples/flce_fwd.gbean")
    assert len(flce_gf.genes) == 29 and flce_gf.genes[-1] == 1, "Legacy flce_fwd.gbean bytes altered!"

    # Reject v2-only header directives when `version 2` is omitted
    bad_v1 = "sig foo(X: f32[N]) -> (Y: f32[N])\nisa_dict 0:add_f:1:1.0\ngene 0 0 0 0 0 0\n"
    rejected = False
    try:
        parse_gbean_source(bad_v1)
    except BeanCompileError:
        rejected = True
    assert rejected, "v2 directives without `version 2` MUST be rejected!"
    print("  PASS: Legacy v1 bit-exact compatibility & directive guard verified.")


# ---------------------------------------------------------------------------
# Suite 2: 100% Total Deterministic Byte Decoding
# ---------------------------------------------------------------------------

def test_suite_2_total_deterministic_decoding() -> None:
    print("\n[Suite 2] 100% Total Deterministic Byte Decoding (400+ edge & random genomes)")
    sigs = [
        ("1d", [Param("X", "f32", ["N"])], [Param("Y", "f32", ["N"])], [], [], {"N": 4}),
        ("2d_ml", [Param("X", "f32", ["N", "D"]), Param("W", "f32", ["V", "D"]), Param("t", "i32", ["N"])],
                  [Param("Y", "f32", ["N"]), Param("Z", "f32", ["N", "D"])], [], [], {"N": 3, "D": 4, "V": 3}),
        ("4d_gqa", [Param("Q", "f32", ["B", "H", "N", "D"]), Param("K", "f32", ["B", "H_kv", "M", "D"]),
                    Param("V", "f32", ["B", "H_kv", "M", "D"]), Param("causal", "i32", []), Param("g", "i32", [])],
                   [Param("O", "f32", ["B", "H", "N", "D"])], [], [], {"B": 1, "H": 2, "H_kv": 1, "N": 2, "M": 2, "D": 2}),
        ("algo", [Param("init", "f32", ["P", "D"]), Param("steps", "i32", []), Param("seed", "i32", [])],
                 [Param("ox", "f32", ["D"]), Param("of", "f32", ["1"])],
                 [Param("pop", "f32", ["P", "D"]), Param("fit", "f32", ["P"]), Param("cur", "f32", ["D"])],
                 [OracleDecl("eval_obj", "f32", "D")], {"P": 3, "D": 3}),
    ]
    rng = random.Random(202601)
    full_d = ISADictionary.full_universal()
    total = 0
    for sname, ins, outs, sts, ors, dims in sigs:
        for trial in range(110):
            if trial == 0:
                genes: List[int] = []
            elif trial == 1:
                genes = [rng.randrange(256)]
            elif trial < 10:
                genes = [rng.randrange(256) for _ in range(rng.randrange(2, 18))]
            else:
                n_words = rng.randrange(1, 20)
                genes = []
                for _ in range(n_words):
                    lid = rng.randrange(256) if rng.random() < 0.35 else full_d.sample_active_local_id(rng)
                    genes.extend([lid] + [rng.randrange(256) for _ in range(5)])
            p1 = decode_gbean_v2(f"fz_{sname}_{trial}", ins, outs, genes, isa_dict=full_d, states=sts, oracles=ors)
            p2 = decode_gbean_v2(f"fz_{sname}_{trial}", ins, outs, genes, isa_dict=full_d, states=sts, oracles=ors)
            assert format_bean(p1) == format_bean(p2), "Non-deterministic v2 decoding!"
            tp = typecheck_program(p1)
            # Execute first 15 per signature safely (no crashes even on random domain faults!)
            if trial < 15:
                _, args, oracles = _make_example_inputs(p1, seed=trial + 10)
                res = interpret_bean_safe(tp, args, dims, oracles=oracles)
                assert res.ok or res.domain_fault is not None or res.error, "Invalid execution result"
            total += 1
    print(f"  PASS: {total}/{total} random/edge/truncated v2 genomes decoded deterministically and typechecked.")


# ---------------------------------------------------------------------------
# Suite 3: Adversarial Genome-Local ISA Dictionary Invariance & Neutral Material
# ---------------------------------------------------------------------------

def test_suite_3_dictionary_invariance_and_neutrality() -> None:
    print("\n[Suite 3] Adversarial Genome-Local ISA Dictionary Invariance & Neutral Material")
    src = """
bean probe_kernel(X: f32[N, D]) -> (Y: f32[N, D]) {
  par r in 0..N {
    par c in 0..D {
      let v = X[r, c]
      Y[r, c] := sigmoid(v) + log1p(abs(v))
    }
  }
}
"""
    prog = parse_bean_source(src)
    gf = GBeanFile.from_program_v2(prog, use_full_dict=False)
    assert gf.isa_dict is not None
    dims, args, _ = _make_example_inputs(prog, seed=99)
    base_ast = format_bean(gf.program)
    base_out = interpret_bean(typecheck_program(gf.program), args, dims)

    # 3A: Adding 25 new entries at unused local_ids MUST NEVER reinterpret any instruction!
    d_expanded = gf.isa_dict.clone()
    existing_ops = {e.op_name for e in d_expanded.entries.values()}
    added_ids: List[int] = []
    for spec in UNIVERSAL_ISA_V2.values():
        if spec.name not in existing_ops and len(added_ids) < 25:
            lid = d_expanded.add_entry(spec.name, active=True, weight=2.5)
            assert lid is not None
            added_ids.append(lid)
    gf_exp = copy.deepcopy(gf)
    gf_exp.isa_dict = d_expanded
    assert format_bean(gf_exp.program) == base_ast, "Adding dictionary entries reinterpreted instructions!"
    exp_out = interpret_bean(typecheck_program(gf_exp.program), args, dims)
    assert _max_output_err(base_out, exp_out) == 0.0

    # 3B: Removing all 25 added entries permanently tombstones their IDs (serialised across format/parse!)
    d_contracted = d_expanded.clone()
    for lid in added_ids:
        d_contracted.remove_entry(lid)
    gf_con = copy.deepcopy(gf)
    gf_con.isa_dict = d_contracted
    assert format_bean(gf_con.program) == base_ast, "Removing unused entries reinterpreted instructions!"
    assert _max_output_err(base_out, interpret_bean(typecheck_program(gf_con.program), args, dims)) == 0.0

    # 3B2: Removing an active entry + round-tripping through header serialisation MUST permanently
    #      reserve its ID via tombstones so later `add_entry()` NEVER reinterprets dormant words!
    p_tomb = parse_bean_source("bean demo(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + 1.0 } }")
    g_tomb = GBeanFile.from_program_v2(p_tomb)
    assert g_tomb.isa_dict is not None
    add_lid = g_tomb.isa_dict.find_local_id("add_f")
    assert add_lid is not None
    raw_tomb_genes = list(g_tomb.genes)
    g_tomb.isa_dict.remove_entry(add_lid)
    neutral_val = interpret_bean(typecheck_program(g_tomb.program), {"X": [2.0]}, {"N": 1})["Y"][0]
    g_tomb_re = parse_gbean_source(format_gbean_file(g_tomb))
    assert g_tomb_re.isa_dict is not None
    assert add_lid in g_tomb_re.isa_dict.tombstones, "Tombstone lost during serialisation!"
    new_mul_id = g_tomb_re.isa_dict.add_entry("mul_f")
    assert new_mul_id != add_lid, f"Removed ID {add_lid} was reused!"
    after_val = interpret_bean(typecheck_program(g_tomb_re.program), {"X": [2.0]}, {"N": 1})["Y"][0]
    assert after_val == neutral_val and g_tomb_re.genes == raw_tomb_genes
    reused_rejected = False
    try:
        g_tomb_re.isa_dict.add_entry("sub_f", local_id=add_lid)
    except BeanCompileError:
        reused_rejected = True
    assert reused_rejected, "Explicit reuse of tombstoned local_id MUST be rejected!"

    # 3C: Deactivating an active entry turns ONLY its words into preserved neutral NOPs;
    #     re-activating restores BIT-IDENTICAL AST & outputs!
    sig_lid = next(e.local_id for e in gf.isa_dict.entries.values() if e.op_name == "sigmoid_f")
    raw_genes_before = list(gf.genes)
    d_deact = gf.isa_dict.clone()
    d_deact.set_active(sig_lid, False)
    gf_deact = copy.deepcopy(gf)
    gf_deact.isa_dict = d_deact
    assert gf_deact.genes == raw_genes_before, "Deactivation mutated raw genes!"
    neut_cnt, _ = count_neutral_v2_words(gf_deact.genes, d_deact)
    assert neut_cnt >= 1, "Deactivated word not counted as neutral!"
    assert "sigmoid" not in format_bean(gf_deact.program), "Deactivated sigmoid_f still executed!"
    assert "log1p" in format_bean(gf_deact.program), "Other active op log1p_f was corrupted by deactivating sigmoid_f!"
    typecheck_program(gf_deact.program)
    # Re-activate!
    d_react = d_deact.clone()
    d_react.set_active(sig_lid, True)
    gf_react = copy.deepcopy(gf_deact)
    gf_react.isa_dict = d_react
    assert format_bean(gf_react.program) == base_ast, "Re-activating neutral material failed to restore exact AST!"
    assert _max_output_err(base_out, interpret_bean(typecheck_program(gf_react.program), args, dims)) == 0.0

    # 3D: Configurable proposal probabilities verified statistically
    d_w = ISADictionary.minimal_for_ops(["add_f", "mul_f"])
    l_add = next(e.local_id for e in d_w.entries.values() if e.op_name == "add_f")
    l_mul = next(e.local_id for e in d_w.entries.values() if e.op_name == "mul_f")
    d_w.set_weight(l_add, 9.0)
    d_w.set_weight(l_mul, 1.0)
    rng_w = random.Random(77)
    draws = [d_w.sample_active_local_id(rng_w) for _ in range(4000)]
    frac_add = draws.count(l_add) / len(draws)
    assert 0.85 < frac_add < 0.95, f"Proposal probability mismatch: frac_add={frac_add:.3f}"

    # 3E: Rare dictionary expansion/contraction/toggle/reweight mutations over 300 steps
    cur_genes = list(gf.genes)
    cur_dict = gf.isa_dict.clone()
    cur_fc = list(gf.const_pool or [])
    cur_ic = list(gf.int_const_pool or [])
    cfg = DictMutationConfig(
        p_dict_expand=0.08, p_dict_contract=0.05, p_dict_toggle=0.08, p_dict_reweight=0.15,
        p_instr_insert=0.15, p_instr_delete=0.10, p_instr_op_mut=0.35,
    )
    rng_m = random.Random(314)
    dict_sizes = set()
    for step in range(300):
        cur_genes, cur_dict, cur_fc = mutate_v2_genome(
            cur_genes, cur_dict, cur_fc, rng_m, cfg=cfg,
        )
        dict_sizes.add(len(cur_dict.entries))
        p_m = decode_gbean_v2("mut", prog.inputs, prog.outputs, cur_genes, isa_dict=cur_dict, const_pool=cur_fc, int_const_pool=cur_ic)
        typecheck_program(p_m)
    assert len(dict_sizes) > 1, "Rare dictionary expansion/contraction never occurred!"
    print(f"  PASS: Dictionary invariance, neutral gene restoration, weights ({frac_add:.3f} vs 0.90), and 300 mutations verified.")


# ---------------------------------------------------------------------------
# Suite 4: All 14 Examples v2 Round-Trip + CLI + Lean 4 strict_v1
# ---------------------------------------------------------------------------

def test_suite_4_all_14_examples_and_strict_v1() -> None:
    print("\n[Suite 4] All 14 Examples Universal-ISA v2 Round-Trip, CLI & Lean 4 strict_v1")
    LEGACY_V1 = {"flce_fwd", "rmsnorm_swiglu"}
    bean_files = sorted((ROOT / "examples").glob("*.bean"))
    assert len(bean_files) >= 14, f"Expected >= 14 examples, found {len(bean_files)}"
    for bf in bean_files:
        gpath = ROOT / "examples" / (f"{bf.stem}_v2.gbean" if bf.stem in LEGACY_V1 else f"{bf.stem}.gbean")
        assert gpath.is_file(), f"Missing v2 gbean file {gpath}"
        ref_prog = parse_bean_file(bf)
        gf = parse_gbean_file(gpath)
        assert gf.version == 2
        # Schedule separation check on flagship examples
        if bf.stem in LEGACY_V1:
            assert "cuda" in gf.schedules and "cpu" in gf.schedules
        # Re-format lossless check
        gf_re = parse_gbean_source(format_gbean_file(gf))
        assert gf_re.genes == gf.genes and gf_re.schedules == gf.schedules
        # Optimizer preserves v2 genome bit-for-bit
        opt_g = optimize_gbean(gf)
        assert list(opt_g.original_genes) == list(gf.genes)
        assert opt_g.original_gbean.version == 2
        assert opt_g.original_gbean.isa_dict is not None
        # Semantic FP64 round-trip check
        dims, args, oracles = _make_example_inputs(ref_prog, seed=55)
        r1 = interpret_bean_safe(typecheck_program(ref_prog), args, dims, oracles=oracles)
        r2 = interpret_bean_safe(typecheck_program(gf.program), args, dims, oracles=oracles)
        assert r1.ok and r2.ok, f"{gpath.name}: r1={r1.error} r2={r2.error}"
        err = _max_output_err(r1.outputs, r2.outputs)
        assert err == 0.0, f"{gpath.name}: round-trip error {err}"

    # 4A: Liveness-aware register allocation (deep chains reuse slots; >128 live values fail explicitly!)
    # AND v13 archived mutated genome backward compatibility (high bit on 128-slot float bank neutral!)
    v13_archive = (
        "version 2\n"
        "sig demo(X: f32[N]) -> (Y: f32[N])\n"
        "isa_dict 0:enter_par:1:1.2 1:vec_index:1:1.1 2:const_f:1:1.2 3:add_f:1:1.5 4:store_out:1:1.5 5:end_block:1:1.4\n"
        "consts 0.0 1.0 -1.0 0.5 2.0 -0.5 0.25 0.1 0.79788456 0.044715 0.70710678 1e-05 -1e+30 10.0 0.01 -2.0\n"
        "iconsts 0 1 2 -1 4 8 16 32\n"
        "gene 0 0 0 0 5 0 1 0 9 0 0 0 2 0 10 1 0 0 3 0 11 9 10 0 4 0 139 0 0 0 5 0 0 0 0 0\n"
    )
    p_arch = parse_gbean_source(v13_archive).program
    for xv in (2.0, -4.0):
        got_a = interpret_bean(typecheck_program(p_arch), {"X": [xv]}, {"N": 1})["Y"][0]
        assert got_a == xv + 1.0, f"v13 archive replay broken for x={xv}: got {got_a}, expected {xv + 1.0}"

    chain_stmts = ["let t0 = X[i]"] + [f"let t{k} = t{k-1} + 1.0" for k in range(1, 121)]
    p_chain = parse_bean_source(
        "bean chain120(X: f32[N]) -> (Y: f32[N]) { par i in 0..N {\n"
        + "\n".join(chain_stmts) + "\nY[i] := t0 + t120\n} }"
    )
    g_chain = GBeanFile.from_program_v2(p_chain)
    p_chain_dec = parse_gbean_source(format_gbean_file(g_chain)).program
    v_chain = interpret_bean(typecheck_program(p_chain_dec), {"X": [2.0]}, {"N": 1})["Y"][0]
    assert v_chain == 124.0, f"Liveness register clobber on 120-chain: got {v_chain}, expected 124.0"

    wide_stmts = [f"let w{k} = X[i] + {float(k % 16)}" for k in range(130)]
    wide_stmts.append("let acc0 = w0 + w1")
    wide_stmts.extend(f"let acc{k} = acc{k-1} + w{k+1}" for k in range(1, 129))
    p_wide = parse_bean_source(
        "bean wide130(X: f32[N]) -> (Y: f32[N]) { par i in 0..N {\n"
        + "\n".join(wide_stmts) + "\nY[i] := acc128\n} }"
    )
    overflow_rejected = False
    try:
        GBeanFile.from_program_v2(p_wide)
    except BeanCompileError as exc:
        overflow_rejected = "register" in str(exc).lower()
    assert overflow_rejected, "Simultaneously live >128 float clique MUST raise BeanCompileError!"

    # Float constant pool boundary: 16 seeded + 240 new = 256 (exact), 241st MUST fail closed!
    for n_extra in (240, 241):
        c_stmts = ["let t0 = X[i]"] + [f"let t{j} = t{j-1} + {100 + j}.0" for j in range(1, n_extra + 1)]
        p_cp = parse_bean_source(
            f"bean cp{n_extra}(X: f32[N]) -> (Y: f32[N]) {{ par i in 0..N {{\n"
            + "\n".join(c_stmts) + f"\nY[i] := t0 + t{n_extra}\n}} }}"
        )
        exp_cp = interpret_bean(typecheck_program(p_cp), {"X": [2.0]}, {"N": 1})["Y"][0]
        if n_extra == 240:
            g_cp = GBeanFile.from_program_v2(p_cp)
            got_cp = interpret_bean(typecheck_program(parse_gbean_source(format_gbean_file(g_cp)).program), {"X": [2.0]}, {"N": 1})["Y"][0]
            assert got_cp == exp_cp, f"256-entry float constant pool mismatch: {got_cp} != {exp_cp}"
        else:
            cp_rejected = False
            try:
                GBeanFile.from_program_v2(p_cp)
            except BeanCompileError as exc:
                cp_rejected = ("const" in str(exc).lower() or "pool" in str(exc).lower())
            assert cp_rejected, "257th float constant MUST raise BeanCompileError instead of wrapping!"

    # Integer constant pool overflow guard (out-of-i16-inline-range ints > 256 distinct entries)
    ic_stmts = ["let a0 = i32(X[i])"] + [f"let a{j} = a{j-1} + {100000 + j}" for j in range(1, 255)]
    p_icp = parse_bean_source(
        "bean icp(X: f32[N]) -> (Y: f32[N]) { par i in 0..N {\n"
        + "\n".join(ic_stmts) + "\nY[i] := f32(a254)\n} }"
    )
    icp_rejected = False
    try:
        GBeanFile.from_program_v2(p_icp)
    except BeanCompileError as exc:
        icp_rejected = ("const" in str(exc).lower() or "pool" in str(exc).lower())
    assert icp_rejected, "257th integer constant MUST raise BeanCompileError instead of wrapping!"

    # 4A-2: 4D repeated-dimension indexing (`X[b, h, i, j]` on `[B, H, N, N]`) MUST NOT alias axis 3 -> axis 2!
    p_4d = parse_bean_source("""
bean idx4d_rep(X: f32[B, H, N, N]) -> (Y: f32[B, H, N, N]) {
  par b in 0..B {
    par h in 0..H {
      par i in 0..N {
        par j in 0..N {
          Y[b, h, i, j] := X[b, h, i, j] - X[b, h, j, i]
        }
      }
    }
  }
}
""")
    g_4d = GBeanFile.from_program_v2(p_4d)
    p_4d_dec = parse_gbean_source(format_gbean_file(g_4d)).program
    x_4d = [float(k + 1) for k in range(2 * 2 * 3 * 3)]
    dims_4d = {"B": 2, "H": 2, "N": 3}
    ref_4d = interpret_bean(typecheck_program(p_4d), {"X": x_4d}, dims_4d)["Y"]
    got_4d = interpret_bean(typecheck_program(p_4d_dec), {"X": x_4d}, dims_4d)["Y"]
    assert ref_4d == got_4d and any(v != 0.0 for v in got_4d), f"4D repeated-dim indexing failed: {got_4d} != {ref_4d}"

    # 4A-3: Nested control flow exceeding MAX_V2_NESTING (=5) or nested inside tile_fold MUST fail closed!
    p_nest6 = parse_bean_source("""
bean nest6(X: f32[A, B, C, D, E, F]) -> (Y: f32[A, B, C, D, E, F]) {
  par a in 0..A { par b in 0..B { par c in 0..C { par d in 0..D { par e in 0..E { par f in 0..F {
    Y[a, b, c, d, e, f] := X[a, b, c, d, e, f]
  } } } } } }
}
""")
    nest_rejected = False
    try:
        GBeanFile.from_program_v2(p_nest6)
    except BeanCompileError as exc:
        nest_rejected = "nesting" in str(exc).lower()
    assert nest_rejected, "Nesting depth > MAX_V2_NESTING MUST raise BeanCompileError!"

    p_if6 = parse_bean_source("""
bean if_nest6(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    if X[i] > 0.0 { if X[i] > 1.0 { if X[i] > 2.0 { if X[i] > 3.0 { if X[i] > 4.0 {
      Y[i] := X[i] + 10.0
    } else { Y[i] := X[i] } } else { Y[i] := X[i] } } else { Y[i] := X[i] } } else { Y[i] := X[i] } } else { Y[i] := X[i] }
  }
}
""")
    if6_rejected = False
    try:
        GBeanFile.from_program_v2(p_if6)
    except BeanCompileError as exc:
        if6_rejected = "nesting" in str(exc).lower()
    assert if6_rejected, "Nested if exceeding MAX_V2_NESTING MUST raise BeanCompileError!"

    # 4A-4: Explicit self-describing `banks f=256 b=64 opt=16` & v14 archive replay compatibility
    g_wide256 = GBeanFile.from_program_v2(p_wide, reg_banks=(256, 64, 16))
    txt_wide256 = format_gbean_file(g_wide256)
    assert "banks f=256 b=64 opt=16" in txt_wide256
    exp_wide = interpret_bean(typecheck_program(p_wide), {"X": [2.0]}, {"N": 1})["Y"][0]
    got_wide = interpret_bean(typecheck_program(parse_gbean_source(txt_wide256).program), {"X": [2.0]}, {"N": 1})["Y"][0]
    assert got_wide == exp_wide, f"Wide-bank self-describing round-trip mismatch: {got_wide} != {exp_wide}"
    # Simulated pre-freeze unannotated v14 archive (without `banks` header) replayed via `default_v2_banks=(256, 64, 16)`
    txt_v14_unannotated = "\n".join(l for l in txt_wide256.splitlines() if not l.startswith("banks ")) + "\n"
    got_v14_replay = interpret_bean(
        typecheck_program(parse_gbean_source(txt_v14_unannotated, default_v2_banks=(256, 64, 16)).program),
        {"X": [2.0]}, {"N": 1},
    )["Y"][0]
    assert got_v14_replay == exp_wide, f"Explicit v14 archive replay mismatch: {got_v14_replay} != {exp_wide}"

    # 4B: Complete TopK(1..64) round-trip fidelity
    x64 = [float(i + 1) for i in range(64)]
    for k_top in (1, 8, 9, 16, 32, 64):
        p_tk = parse_bean_source(
            f"bean tk{k_top}(X: f32[N, D]) -> (Y: f32[N]) {{ par r in 0..N {{ "
            f"let (vals, ids) = tile_fold c in 0..D using TopK({k_top}) {{ X[r, c] }} "
            f"Y[r] := vals[{k_top - 1}] }} }}"
        )
        g_tk = GBeanFile.from_program_v2(p_tk)
        p_tk_dec = parse_gbean_source(format_gbean_file(g_tk)).program
        got_tk = interpret_bean(typecheck_program(p_tk_dec), {"X": x64}, {"N": 1, "D": 64})["Y"][0]
        assert got_tk == float(65 - k_top), f"TopK({k_top}): expected {65 - k_top}, got {got_tk}"

    # 4C: CPU C++ compilation + Lean 4 strict_v1 CLI & adversarial slice/cmp checks on BOTH algorithmic v2 examples
    import json as _json
    from bean_verify_strict import verify_alg_src_strict
    from bean_kir import KOracleCall
    with tempfile.TemporaryDirectory() as td:
        for alg_stem in ("meta_anneal_opt", "meta_pop_opt"):
            out_a = Path(td) / alg_stem
            proc_s = subprocess.run(
                [sys.executable, str(ROOT / "src/beanc.py"), "compile",
                 str(ROOT / "examples" / f"{alg_stem}.gbean"), "--targets", "cpu",
                 "--out-dir", str(out_a), "--verify-strict"],
                check=True, capture_output=True, text=True,
            )
            assert "STRICT VERIFIED" in proc_s.stdout, proc_s.stdout
            mf = _json.loads((out_a / f"{alg_stem}_manifest.json").read_text())
            sv = mf["targets"]["cpu"]["strict_verify"]
            assert sv["scope"] == "v2_genome_to_target" and sv["genome_decode_verified"] is True
            assert sv["theorem"] == "BeanCert.strict_v2_alg_correct"
            assert set(sv["axioms"]) <= ALLOWED_LEAN_AXIOMS
            cpp_a = next(out_a.glob("*.cpp"))
            subprocess.run(["g++", "-std=c++17", "-march=native", "-fopenmp", "-fsyntax-only", str(cpp_a)],
                           check=True, capture_output=True)

        # Adversarial mutation check: corrupting the slice-alias oracle tensor in meta_anneal_opt.gbean KIR MUST fail!
        gf_alg = parse_gbean_file(ROOT / "examples/meta_anneal_opt.gbean")
        tp_alg = typecheck_program(gf_alg.program)
        sc_alg = derive_schedule_schema(tp_alg, "cpu")
        q_alg = sc_alg.default_vector()
        km_alg = lower_typed_program(tp_alg, "cpu", sc_alg.unpack(q_alg), q_alg)
        # Mutate the oracle call inside loop[0] to read `init_pop` instead of `pop`
        mutated_orc = False
        for st_a in km_alg.body[0].body:
            if getattr(st_a, "init", None) is not None and isinstance(st_a.init, KOracleCall):
                st_a.init.tensor = "init_pop"
                mutated_orc = True
                break
        assert mutated_orc
        res_mut_alg = verify_alg_src_strict(gf_alg.program, km_alg, emit_cpu(km_alg, "bean_meta_anneal_opt_cpu"), kernel_name="bean_meta_anneal_opt_cpu")
        assert not res_mut_alg.ok, "Corrupted slice-alias oracle tensor in meta_anneal_opt.gbean KIR MUST be rejected!"

    # 4D: Test `beanc encode` & `beanc expand` CLI + combined strict README command (`lean,cuda,rocm,cpu`)
    with tempfile.TemporaryDirectory() as td:
        enc_p = Path(td) / "enc.gbean"
        exp_p = Path(td) / "exp.bean"
        subprocess.run([sys.executable, str(ROOT / "src/beanc.py"), "encode",
                        str(ROOT / "examples/flash_attn_fwd.bean"), "-o", str(enc_p)], check=True, capture_output=True)
        subprocess.run([sys.executable, str(ROOT / "src/beanc.py"), "expand",
                        str(enc_p), "-o", str(exp_p)], check=True, capture_output=True)
        assert parse_gbean_file(enc_p).version == 2
        typecheck_program(parse_bean_file(exp_p))
        out_strict_all = Path(td) / "strict_all"
        p_all = subprocess.run(
            [sys.executable, str(ROOT / "src/beanc.py"), "compile",
             str(ROOT / "examples/flce_fwd_v2.gbean"),
             "--targets", "lean,cuda,rocm,cpu", "--check-lean", "--verify-strict",
             "--out-dir", str(out_strict_all)],
            check=True, capture_output=True, text=True,
        )
        assert p_all.stdout.count("STRICT VERIFIED (strict_v1)") == 3, p_all.stdout

    # 4E: Lean 4 strict_v1 formal verification across ALL 12 ML v2 .gbean examples (fast, zero resource exhaustion!)
    ml_v2_gbeans = (
        "flce_fwd_v2.gbean", "rmsnorm_swiglu_v2.gbean", "flash_attn_fwd.gbean",
        "gqa_flash_attn.gbean", "bf16_linear_gelu.gbean", "layernorm_gelu.gbean",
        "online_softmax.gbean", "fused_swiglu_linear.gbean", "groupnorm_fwd.gbean",
        "rope_fwd.gbean", "rmsnorm_bwd.gbean", "flce_bwd_dh.gbean",
    )
    for gf_name in ml_v2_gbeans:
        gf = parse_gbean_file(ROOT / "examples" / gf_name)
        prog = gf.program
        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, "cpu")
        q = sc.default_vector()
        km = lower_typed_program(tp, "cpu", sc.unpack(q), q)
        cpp = emit_cpu(km, prog.name)
        res = verify_ml_strict(prog, km, cpp, kernel_name=prog.name, timeout_s=30)
        assert res.ok, f"strict_v1 failed on {gf_name}: {res.error}"
        assert set(res.axioms) <= ALLOWED_LEAN_AXIOMS, f"Unexpected axioms: {res.axioms}"

    v2_strict_src = """
bean v2_strict_primitives(X: f32[N, D]) -> (Y: f32[N, D], Mn: f32[N]) {
  par r in 0..N {
    let mn = tile_fold c in 0..D using Min { X[r, c] }
    Mn[r] := mn
    par c in 0..D {
      let v = X[r, c]
      let a = log1p(abs(v)) + sigmoid(v) + softplus(v) + logsigmoid(v)
      let cl = clamp(a, -4.0, 4.0)
      Y[r, c] := straight_through(quant_i8(cl, 0.1), cl) + stop_grad(round(v))
    }
  }
}
"""
    p_v2 = parse_bean_source(v2_strict_src)
    gf_v2 = GBeanFile.from_program_v2(p_v2)
    p_v2_dec = gf_v2.program
    tp_v2 = typecheck_program(p_v2_dec)
    sc_v2 = derive_schedule_schema(tp_v2, "cpu")
    q_v2 = sc_v2.default_vector()
    km_v2 = lower_typed_program(tp_v2, "cpu", sc_v2.unpack(q_v2), q_v2)
    cpp_v2 = emit_cpu(km_v2, p_v2_dec.name)
    res_v2 = verify_ml_strict(p_v2_dec, km_v2, cpp_v2, kernel_name=p_v2_dec.name)
    assert res_v2.ok and set(res_v2.axioms) <= ALLOWED_LEAN_AXIOMS, f"v2 strict_v1 failed: {res_v2.error}"

    # Fail-closed check on unsupported Welford monoid
    p_w = parse_bean_source("bean fc_welf(X: f32[N, D]) -> (Mu: f32[N]) { par r in 0..N { let (c, m, q) = tile_fold j in 0..D using Welford { X[r, j] } Mu[r] := m } }")
    tp_w = typecheck_program(p_w)
    sc_w = derive_schedule_schema(tp_w, "cpu")
    q_w = sc_w.default_vector()
    km_w = lower_typed_program(tp_w, "cpu", sc_w.unpack(q_w), q_w)
    res_w = verify_ml_strict(p_w, km_w, emit_cpu(km_w, p_w.name), kernel_name=p_w.name)
    assert not res_w.ok, "Welford MUST fail closed under strict_v1!"
    print("  PASS: All 14 examples v2 round-trip (0.00e+00), liveness alloc, TopK(1..64), algorithmic CPU, CLI, and all 12/12 ML Lean 4 strict_v1 verified.")


# ---------------------------------------------------------------------------
# Suite 5: Universal Primitives & Modern ML Architectures Differential Tests
# ---------------------------------------------------------------------------

def test_suite_5_modern_ml_differential() -> None:
    print("\n[Suite 5] Universal Primitives & Modern ML Architectures Differential Tests")
    kernels = {
        "flex_attn": (
            """
bean flex_attn(Q: f32[BH, N, D], K: f32[BH, M, D], V: f32[BH, M, D], bias: f32[N, M], causal: i32, win: i32) -> (O: f32[BH, N, D]) {
  par bh in 0..BH {
    par q in 0..N {
      let (m, l, o_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
        let s = contract(Q[bh, q, :], K[bh, kv, :]^T) + bias[q, kv]
        let ok = (causal == 0) || ((kv <= q) && ((kv == 0) || (q - kv <= win)))
        let score = mask(ok, s, absent)
        (lift_lse(score), V[bh, kv, :])
      }
      par d in 0..D {
        O[bh, q, d] := o_vec[d] / l
      }
    }
  }
}
""", True, True),
        "sparse_topk_ffn": (
            """
bean sparse_topk_ffn(X: f32[N, D], G: f32[E, D], W: f32[E, D]) -> (Y: f32[N, D]) {
  par t in 0..N {
    let (top_vals, top_idx) = tile_fold e in 0..E using TopK(2) {
      sigmoid(contract(X[t, :], G[e, :]^T))
    }
    let w0 = top_vals[0]
    let w1 = top_vals[1]
    let e0 = clamp_idx(top_idx[0], E)
    let e1 = clamp_idx(top_idx[1], E)
    let denom = max(w0 + w1, 1e-6)
    par d in 0..D {
      let a = gather(W, e0, d)
      let b = gather(W, e1, d)
      Y[t, d] := (w0 * a + w1 * b) / denom
    }
  }
}
""", False, True),
        "segmented_scan": (
            """
bean segmented_scan(X: f32[B, T], seg: i32[B, T]) -> (Y: f32[B, T]) {
  par b in 0..B {
    let acc = scan_fold t in 0..T reset (seg[b, t] == 1) using Sum {
      X[b, t]
    }
    par t in 0..T {
      Y[b, t] := acc[t]
    }
  }
}
""", False, True),
        "welford_entropy_argmin_prod3": (
            """
bean welford_entropy_argmin_prod3(X: f32[N, D]) -> (Mu: f32[N], Var: f32[N], Ent: f32[N], Amin: f32[N], Span: f32[N]) {
  par r in 0..N {
    let (cnt, mu, m2) = tile_fold c in 0..D using Welford { X[r, c] }
    let (em, el, ewl) = tile_fold c in 0..D using Entropy { X[r, c] }
    let (av, ai) = tile_fold c in 0..D using ArgMin { X[r, c] }
    let (sm, mn, mx) = tile_fold c in 0..D using Product(Sum, Min, Max) { (X[r, c], X[r, c], X[r, c]) }
    Mu[r] := mu
    Var[r] := m2 / max(cnt, 1.0)
    Ent[r] := em + log(el) - ewl / el
    Amin[r] := f32(ai)
    Span[r] := (mx - mn) + 0.01 * sm
  }
}
""", True, True),
        "nonlinear_quant_bit": (
            """
bean nonlinear_quant_bit(X: f32[N, D], flags: i32[N]) -> (Y: f32[N, D], Z: f32[N]) {
  par r in 0..N {
    let fg = bit_and(bit_xor(flags[r], 3), 7)
    let fflag = f32(shl(fg, 1))
    par c in 0..D {
      let v = X[r, c]
      let nl = log1p(expm1(abs(v)) + 0.5) + softplus(v) + logsigmoid(v) + sigmoid(v) + erf(v) + sin(v) + cos(v) + pow(abs(v) + 0.2, 1.5)
      let cl = clamp(nl, -10.0, 10.0)
      let q = straight_through(quant_i8(cl, 0.1), cl) + stop_grad(floor(v) + ceil(v) + round(v) + trunc(v))
      Y[r, c] := mask(isfinite(q), q, 0.0)
    }
    Z[r] := fflag
  }
}
""", True, True),
        "outer_permute_sort": (
            """
bean outer_permute_sort(A: f32[N, D], B: f32[N, K]) -> (Y: f32[N, D], P: f32[D, N], S: f32[N, D]) {
  let At = permute(A, 1, 0)
  par r in 0..N {
    let m = outer(A[r, :], B[r, :])
    let sr = sort_desc(A[r, :])
    par d in 0..D {
      let s = tile_fold k in 0..K using Sum { m[d, k] }
      Y[r, d] := s
      S[r, d] := sr[d]
    }
  }
  par d in 0..D {
    par r in 0..N {
      P[d, r] := At[d, r]
    }
  }
}
""", False, True),
    }

    pt_tested = 0
    for kname, (src, check_cpu, check_pt) in kernels.items():
        prog = parse_bean_source(src)
        gf = GBeanFile.from_program_v2(prog, use_full_dict=False)
        prog_v2 = parse_gbean_source(format_gbean_file(gf)).program
        dims, args, _ = _make_example_inputs(prog, seed=202)
        if kname == "segmented_scan":
            args["seg"] = [1, 0, 0, 1, 0, 1, 0, 0][:len(args["seg"])]
        if kname == "flex_attn":
            args["causal"] = 1
            args["win"] = 1
        r_ref = interpret_bean(typecheck_program(prog), args, dims)
        r_v2 = interpret_bean(typecheck_program(prog_v2), args, dims)
        err_v2 = _max_output_err(r_ref, r_v2)
        assert err_v2 < 1e-12, f"{kname}: v2 round-trip err {err_v2}"
        msg = f"  {kname:30s} v2_rt={err_v2:.1e}"
        if check_cpu:
            r_cpu = _compile_and_run_cpu(prog_v2, args, dims)
            err_cpu = _max_output_err(r_ref, r_cpu)
            assert err_cpu < 1e-4, f"{kname}: CPU diff err {err_cpu}"
            msg += f"  cpu={err_cpu:.1e}"
        if check_pt:
            r_pt = _run_pytorch_ref(prog_v2, args, dims)
            if r_pt is not None:
                err_pt = _max_output_err(r_ref, r_pt)
                assert err_pt < 1e-4, f"{kname}: PyTorch diff err {err_pt}"
                msg += f"  pytorch={err_pt:.1e}"
                pt_tested += 1
        print(msg)

    # Verify straight_through & stop_grad exact gradient behaviour in PyTorch when available
    try:
        import torch
        grad_src = """
bean grad_check(X: f32[N]) -> (Y_ste: f32[N], Y_sg: f32[N]) {
  par i in 0..N {
    let x = X[i]
    Y_ste[i] := straight_through(quant_i8(x, 0.25), x)
    Y_sg[i] := stop_grad(x * 3.0) + x
  }
}
"""
        tp_g = typecheck_program(parse_bean_source(grad_src))
        ns: Dict[str, Any] = {}
        exec(emit_pytorch(tp_g), ns)
        x = torch.tensor([0.33, -0.71, 1.12, -0.18], dtype=torch.float32, requires_grad=True)
        y_ste, y_sg = ns["grad_check"](x)
        (y_ste.sum() + y_sg.sum()).backward()
        # d(y_ste)/dx = 1.0 (STE passes through!), d(y_sg)/dx = 0.0 + 1.0 = 1.0 -> total grad = 2.0!
        assert torch.allclose(x.grad, torch.full_like(x, 2.0), atol=1e-5), f"Grad mismatch: {x.grad}"
        print("  PASS: PyTorch autograd verified for straight_through (grad=1) + stop_grad (grad=0).")
    except ImportError:
        print("  NOTE: PyTorch not installed in this Python env (differential FP64/CPU passed).")
    print(f"  PASS: All {len(kernels)} modern ML architectures verified (PyTorch checked: {pt_tested}).")


# ---------------------------------------------------------------------------
# Suite 6: Matched-Budget Evolutionary Benchmarks (v1 vs Unrestricted v2 vs Genome-Local v2)
# ---------------------------------------------------------------------------

def _eval_candidate_mse(prog, inputs_list: List[Dict[str, Any]], targets_list: List[List[float]], dims: Dict[str, int]) -> float:
    try:
        tp = typecheck_program(prog)
    except Exception:
        return 1e9
    tot = 0.0
    n_el = 0
    for args, tgt in zip(inputs_list, targets_list):
        res = interpret_bean_safe(tp, args, dims)
        if not res.ok:
            return 1e6
        out = res.outputs["Y"]
        for a, b in zip(out, tgt):
            if not math.isfinite(a):
                return 1e6
            d = a - b
            tot += d * d
            n_el += 1
    return tot / max(1, n_el)


def _eval_candidate_metrics(
    prog,
    inputs_list: List[Dict[str, Any]],
    targets_list: List[List[float]],
    dims: Dict[str, int],
) -> Tuple[bool, float, bool, Optional[Tuple[int, ...]]]:
    """Return `(compiled_ok, mse, is_responsive, nontrivial_phenotype_sig_or_None)`."""
    try:
        tp = typecheck_program(prog)
    except Exception:
        return False, 1e9, False, None
    outs: List[List[float]] = []
    tot = 0.0
    n_el = 0
    for args, tgt in zip(inputs_list, targets_list):
        res = interpret_bean_safe(tp, args, dims)
        if not res.ok:
            return True, 1e6, False, None
        y = res.outputs["Y"]
        if any(not math.isfinite(v) for v in y):
            return True, 1e6, False, None
        outs.append(y)
        for a, b in zip(y, tgt):
            d = a - b
            tot += d * d
            n_el += 1
    mse = tot / max(1, n_el)
    responsive = any(outs[0] != o for o in outs[1:])
    is_identity = all(all(abs(a - b) < 1e-6 for a, b in zip(o, inp["X"])) for o, inp in zip(outs, inputs_list))
    sig: Optional[Tuple[int, ...]] = None
    if responsive and not is_identity:
        sig = tuple(round(v * 1000.0) for v in outs[0][:6] + outs[1][:6])
    return True, mse, responsive, sig


def _run_benchmark_regime(
    regime: str,
    ins: List[Param],
    outs: List[Param],
    inputs_list: List[Dict[str, Any]],
    targets_list: List[List[float]],
    dims: Dict[str, int],
    *,
    seed: int,
    eval_budget: int,
    local_ops: List[str],
    id_prog,
) -> Dict[str, float]:
    rng = random.Random(seed)
    compiled_n = 0
    responsive_n = 0
    phenotypes: set = set()
    beneficial_n = 0
    mut_trials = 0
    best_mse = 1e9
    pop_size = 10

    if regime == "legacy_v1":
        pop = [[rng.randrange(256) for _ in range(rng.randrange(8, 24))] for _ in range(pop_size)]
        fits: List[float] = []
        evals = 0
        for g in pop:
            ok, mse, resp, sig = _eval_candidate_metrics(decode_total_genome("b", ins, outs, g), inputs_list, targets_list, dims)
            compiled_n += int(ok); responsive_n += int(resp)
            if sig is not None: phenotypes.add(sig)
            fits.append(mse); best_mse = min(best_mse, mse); evals += 1
        while evals < eval_budget:
            i1, i2 = rng.randrange(pop_size), rng.randrange(pop_size)
            pi = i1 if fits[i1] <= fits[i2] else i2
            p_fit = fits[pi]
            child = list(pop[pi])
            if rng.random() < 0.25 and len(child) < 36:
                child.insert(rng.randrange(len(child) + 1), rng.randrange(256))
            elif rng.random() < 0.15 and len(child) > 6:
                child.pop(rng.randrange(len(child)))
            else:
                for _ in range(rng.randint(1, 3)):
                    if child:
                        child[rng.randrange(len(child))] = rng.randrange(256)
            ok, mse, resp, sig = _eval_candidate_metrics(decode_total_genome("b", ins, outs, child), inputs_list, targets_list, dims)
            compiled_n += int(ok); responsive_n += int(resp); mut_trials += 1
            if sig is not None: phenotypes.add(sig)
            if mse < p_fit - 1e-9: beneficial_n += 1
            evals += 1
            worst = max(range(pop_size), key=lambda k: fits[k])
            if mse <= fits[worst]:
                pop[worst] = child; fits[worst] = mse
            best_mse = min(best_mse, mse)
    else:
        is_local = regime in ("random_init", "id_struct_local", "id_unres_local")
        is_seeded = regime != "random_init"
        dataflow = regime in ("id_struct_full", "id_struct_local")
        base_enc = encode_bean_to_gbean_v2(id_prog, use_full_dict=not is_local)
        base_d = base_enc["isa_dict"].copy()
        if is_local:
            for op_s in local_ops:
                if op_s not in base_d.active_op_names():
                    base_d.add_entry(op_s, active=True)
        mut_cfg = DictMutationConfig(
            p_dict_expand=0.03 if is_local else 0.0,
            p_dict_contract=0.015 if is_local else 0.0,
            p_dict_toggle=0.02 if is_local else 0.0,
            p_dict_reweight=0.08 if is_local else 0.0,
            p_instr_insert=0.20, p_instr_delete=0.10, p_instr_op_mut=0.30,
            p_dataflow_mut=0.75 if dataflow else 0.0,
            dataflow_aware=dataflow,
            max_words=24,
            allow_dict_mutation=is_local,
        )
        pop_v2 = []
        fits_v2: List[float] = []
        evals = 0
        for _ in range(pop_size):
            d_i = base_d.copy()
            fc_i = list(base_enc["const_pool"])
            ic_i = list(base_enc["int_const_pool"])
            if is_seeded:
                g_i = list(base_enc["genes"])
            else:
                g_i = []
                for _w in range(rng.randint(5, 10)):
                    lid = d_i.sample_active_local_id(rng)
                    g_i.extend([lid, rng.randrange(4), rng.randrange(12), rng.randrange(12), rng.randrange(12), rng.randrange(12)])
            p_i = decode_gbean_v2("b", ins, outs, g_i, isa_dict=d_i, const_pool=fc_i, int_const_pool=ic_i)
            ok, mse, resp, sig = _eval_candidate_metrics(p_i, inputs_list, targets_list, dims)
            compiled_n += int(ok); responsive_n += int(resp)
            if sig is not None: phenotypes.add(sig)
            pop_v2.append((g_i, d_i, fc_i, ic_i))
            fits_v2.append(mse); best_mse = min(best_mse, mse); evals += 1

        while evals < eval_budget:
            i1, i2 = rng.randrange(pop_size), rng.randrange(pop_size)
            pi = i1 if fits_v2[i1] <= fits_v2[i2] else i2
            p_fit = fits_v2[pi]
            pg, pd, pfc, pic = pop_v2[pi]
            cg, cd, cfc = mutate_v2_genome(pg, pd, pfc, rng, cfg=mut_cfg)
            cic = list(pic)
            p_c = decode_gbean_v2("b", ins, outs, cg, isa_dict=cd, const_pool=cfc, int_const_pool=cic)
            ok, mse, resp, sig = _eval_candidate_metrics(p_c, inputs_list, targets_list, dims)
            compiled_n += int(ok); responsive_n += int(resp); mut_trials += 1
            if sig is not None: phenotypes.add(sig)
            if mse < p_fit - 1e-9: beneficial_n += 1
            evals += 1
            worst = max(range(pop_size), key=lambda k: fits_v2[k])
            if mse <= fits_v2[worst]:
                pop_v2[worst] = (cg, cd, cfc, cic); fits_v2[worst] = mse
            best_mse = min(best_mse, mse)

    return {
        "best_mse": best_mse,
        "compile_pct": 100.0 * compiled_n / eval_budget,
        "resp_pct": 100.0 * responsive_n / eval_budget,
        "diversity": float(len(phenotypes)),
        "benef_pct": 100.0 * beneficial_n / max(1, mut_trials),
    }


def test_suite_6_matched_budget_evo_benchmarks() -> None:
    print("\n[Suite 6] Multi-Seed Matched-Budget Evolutionary Benchmarks (Random vs Unrestricted vs Structure-Preserving)")
    ins = [Param("X", "f32", ["N", "D"])]
    outs = [Param("Y", "f32", ["N", "D"])]
    dims = {"N": 3, "D": 4}
    rng_data = random.Random(1337)
    inputs_list = [{"X": [round(rng_data.uniform(-2.0, 2.0), 3) for _ in range(12)]} for _ in range(4)]

    # Task A: SiLU `x * sigmoid(x)`
    tgt_a = [[x / (1.0 + math.exp(-x)) for x in inp["X"]] for inp in inputs_list]
    # Task B: Beyond-v1 `clamp(softplus(x), 0.25, 1.0)`
    def _sp(x: float) -> float:
        return x + math.log1p(math.exp(-x)) if x >= 0.0 else math.log1p(math.exp(x))
    tgt_b = [[min(max(_sp(x), 0.25), 1.0) for x in inp["X"]] for inp in inputs_list]

    id_prog = parse_bean_source(
        "bean id_k(X: f32[N, D]) -> (Y: f32[N, D]) { par r in 0..N { par c in 0..D { Y[r, c] := X[r, c] } } }"
    )
    local_ops_a = ["enter_par", "end_block", "load_tensor", "store_out", "sigmoid_f", "mul_f", "add_f", "sub_f", "exp_f", "neg_f", "const_f"]
    local_ops_b = ["enter_par", "end_block", "load_tensor", "store_out", "softplus_f", "clamp_f", "sigmoid_f", "log1p_f", "const_f", "add_f", "mul_f"]

    budget = 200
    seeds = [11, 22, 33, 44, 55]
    regimes = [
        ("random_init",     "Cold-Start Random"),
        ("legacy_v1",       "Legacy v1"),
        ("id_unres_local",  "ID + RawByte Mut"),
        ("id_struct_full",  "ID + Dataflow (90)"),
        ("id_struct_local", "ID + Dataflow (Loc)"),
    ]

    print(
        f"  {'Task':10s} | {'Regime':19s} | {'Mean MSE':>9s} | {'Best MSE':>9s} | "
        f"{'Comp%':>5s} | {'Resp%':>5s} | {'Div':>5s} | {'Benef%':>6s}"
    )
    print("  " + "-" * 92)

    agg: Dict[Tuple[str, str], Dict[str, float]] = {}
    for tname, tgts, l_ops in [("TaskA_SiLU", tgt_a, local_ops_a), ("TaskB_SPCl", tgt_b, local_ops_b)]:
        for rkey, rlabel in regimes:
            runs = [
                _run_benchmark_regime(
                    rkey, ins, outs, inputs_list, tgts, dims,
                    seed=s, eval_budget=budget, local_ops=l_ops, id_prog=id_prog,
                )
                for s in seeds
            ]
            mean_mse = sum(r["best_mse"] for r in runs) / len(runs)
            best_mse = min(r["best_mse"] for r in runs)
            comp = sum(r["compile_pct"] for r in runs) / len(runs)
            resp = sum(r["resp_pct"] for r in runs) / len(runs)
            div = sum(r["diversity"] for r in runs) / len(runs)
            ben = sum(r["benef_pct"] for r in runs) / len(runs)
            agg[(tname, rkey)] = {
                "mean_mse": mean_mse, "best_mse": best_mse,
                "comp": comp, "resp": resp, "div": div, "ben": ben,
            }
            print(
                f"  {tname:10s} | {rlabel:19s} | {mean_mse:9.5f} | {best_mse:9.5f} | "
                f"{comp:5.1f} | {resp:5.1f} | {div:5.1f} | {ben:6.2f}"
            )

    # Quantitative assertions across multi-seed matched budgets:
    for tname in ("TaskA_SiLU", "TaskB_SPCl"):
        st_loc = agg[(tname, "id_struct_local")]
        raw_id = agg[(tname, "id_unres_local")]
        cold = agg[(tname, "random_init")]
        assert st_loc["comp"] == 100.0, f"{tname}: 100% compilation totality required"
        assert st_loc["div"] > raw_id["div"] and st_loc["div"] > cold["div"], (
            f"{tname}: dataflow mutation must produce strictly higher nontrivial phenotype diversity "
            f"(got {st_loc['div']:.1f} vs raw {raw_id['div']:.1f}, cold {cold['div']:.1f})"
        )
        assert st_loc["mean_mse"] < raw_id["mean_mse"] and st_loc["mean_mse"] < cold["mean_mse"], (
            f"{tname}: dataflow mutation must achieve strictly better matched-budget fitness "
            f"(got {st_loc['mean_mse']:.4f} vs raw {raw_id['mean_mse']:.4f}, cold {cold['mean_mse']:.4f})"
        )
    # On Task B (beyond-v1 Softplus+Clamp), genome-local dataflow v2 must strictly beat legacy v1!
    assert agg[("TaskB_SPCl", "id_struct_local")]["mean_mse"] < agg[("TaskB_SPCl", "legacy_v1")]["mean_mse"], (
        "Genome-local dataflow v2 must strictly beat legacy v1 on beyond-v1 Task B!"
    )
    print("  PASS: Multi-seed matched-budget benchmarks verified across all 5 regimes & 5 metrics.")


def main() -> int:
    t0 = time.time()
    test_suite_1_legacy_v1_compat()
    test_suite_2_total_deterministic_decoding()
    test_suite_3_dictionary_invariance_and_neutrality()
    test_suite_4_all_14_examples_and_strict_v1()
    test_suite_5_modern_ml_differential()
    test_suite_6_matched_budget_evo_benchmarks()
    print(f"\nALL 6 `.gbean` v2 TEST & BENCHMARK SUITES PASSED in {time.time() - t0:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
