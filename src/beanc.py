#!/usr/bin/env python3
"""beanc — Semantics-driven simultaneous Lean 4 + CUDA + CPU compiler CLI for `.bean`/`.gbean`."""

from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

__version__ = "0.6.0"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bean_ast import BeanProgram, parse_bean_file
from bean_gbean import GBeanFile, format_bean, format_gbean_file, parse_gbean_file
from bean_typecheck import typecheck_program
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_analyze import kernel_ir_fingerprint
from bean_emit import emit_cpu, emit_cuda, emit_lean, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_opt import OptConfig, optimize_gbean, optimize_kernel_ir, optimize_program


def _load_program(path: str) -> Tuple[BeanProgram, Dict[str, List[int]]]:
    if path.endswith(".gbean"):
        gf = parse_gbean_file(path)
        return gf.program, gf.schedules
    return parse_bean_file(path), {}


def cmd_expand(args: argparse.Namespace) -> int:
    gf = parse_gbean_file(args.gbean_file)
    typecheck_program(gf.program)
    text = format_bean(gf.program)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[beanc] expanded {args.gbean_file} -> {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    prog = parse_bean_file(args.bean_file)
    typecheck_program(prog)
    gf = GBeanFile.from_program_v2(prog, use_full_dict=getattr(args, "full_dict", False))
    typecheck_program(gf.program)
    text = format_gbean_file(gf)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[beanc] encoded {args.bean_file} -> {args.out} (v2, {len(gf.genes)} bytes, {len(gf.isa_dict.entries)} ops)")
    else:
        sys.stdout.write(text)
    return 0


def _is_cbean_file(path: str) -> bool:
    return path.endswith(".cbean")


def _decompile_cbean(path: str) -> str:
    from bean_cbean import parse_cbean_file

    cap = parse_cbean_file(path)
    io_in = ", ".join(f"{p.name}: {p.dtype}[{', '.join(p.shape)}]" for p in cap.io_sig.inputs)
    io_out = ", ".join(f"{p.name}: {p.dtype}[{', '.join(p.shape)}]" for p in cap.io_sig.outputs)
    st_s = ", ".join(f"{p.name}: {p.dtype}[{', '.join(p.shape)}] (init={p.init_kind})" for p in cap.state_sig)
    mut_s = ", ".join(f"{m.name}: {m.dtype}[{', '.join(m.shape)}] (align={m.alignment_bytes}B)" for m in cap.mut_state)
    lines: List[str] = [
        f"// Bean .cbean Operator Capsule: {cap.name}",
        f"// io_sig:    ({io_in}) -> ({io_out})",
        f"// state_sig: ({st_s or 'none'})",
        f"// mut_state: ({mut_s or 'none'})",
        "",
    ]

    def _fmt_dag(tag: str, dag: Any) -> None:
        lines.append(f"// === {tag}: {dag.name} ({len(dag.stages)} stage(s)) ===")
        for idx, st in enumerate(dag.stages):
            if st.kind == "gbean_v2" and st.gbean_v2 is not None:
                lines.append(
                    f"// Stage [{idx}] {st.stage_id} (gbean_v2, fuse_group={st.smem_fuse_group}, "
                    f"in={st.inputs}, out={st.outputs})"
                )
                lines.append(format_bean(st.gbean_v2.program).rstrip())
            else:
                lines.append(
                    f"// Stage [{idx}] {st.stage_id} (extern={st.extern_kind}, "
                    f"workspace={st.workspace_bytes}B, in={st.inputs}, out={st.outputs}, desc={st.extern_desc})"
                )
            lines.append("")

    _fmt_dag("fwd_dag", cap.fwd_dag)
    if cap.bwd_dag is not None:
        _fmt_dag("bwd_dag", cap.bwd_dag)
    return "\n".join(lines).rstrip() + "\n"


def _compile_cbean(args: argparse.Namespace) -> int:
    from bean_cbean import parse_cbean_file, verify_cbean_strict
    from bean_mega_emit import emit_mega_hybrid_cuda
    from bean_mega_plan import plan_mega_hybrid_graph
    from bean_sched import MegaEnvelope
    from bean_sched_ir import discover_hardware_spec

    cap = parse_cbean_file(args.bean_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Default concrete dims for arena/hybrid emission (overridable via --sched M=...,N=...,K=...)
    dims: Dict[str, int] = {d: 16 for d in cap.inferred_dim_args()}
    if getattr(args, "sched", ""):
        for item in args.sched.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                k, v = k.strip(), v.strip()
                if v.isdigit():
                    dims[k] = int(v)

    arch = (getattr(args, "cuda_arch", "") or "").strip() or "sm_86"
    hw = discover_hardware_spec(arch)
    env = MegaEnvelope.for_arch(arch if arch.startswith("sm_") else "sm_86")

    verify_info: Any = None
    if getattr(args, "verify_strict", False):
        vrep = verify_cbean_strict(cap, dims, hw=hw, verify_lean=True, verify_hybrid_plan=True)
        if not vrep.passed:
            print(
                f"[beanc] STRICT .cbean VERIFICATION FAILED for {cap.name}:\n"
                + "\n".join(vrep.errors),
                file=sys.stderr,
            )
            return 1
        verify_info = {
            "passed": True,
            "lean_verified": bool(vrep.lean_verified),
            "cert_tier": vrep.cert_tier,
            "lean_elapsed_s": vrep.lean_elapsed_s,
            "persistent_bytes": int(vrep.persistent_bytes),
            "scratch_bytes": int(vrep.scratch_bytes),
            "hybrid_arena_verified": bool(vrep.hybrid_arena_verified),
            "leaves_strict_v1_verified": bool(vrep.leaves_strict_v1_verified),
            "extern_nodes_assumed_abi": list(vrep.extern_nodes_assumed_abi),
            "prepare_outside_tcb": True,
        }

    mg_fwd = cap.to_mega_graph("fwd", dims=dims)
    hp_fwd = plan_mega_hybrid_graph(mg_fwd, dims, envelope=env)
    he_fwd = emit_mega_hybrid_cuda(mg_fwd, dims, envelope=env, plan=hp_fwd)
    fwd_path = out_dir / f"{cap.name}_fwd_hybrid.cu"
    fwd_path.write_text(he_fwd.combined_cu_source, encoding="utf-8")
    print(f"[beanc] wrote .cbean fwd hybrid CUDA: {fwd_path}")

    bwd_path_str: Optional[str] = None
    if cap.bwd_dag is not None:
        mg_bwd = cap.to_mega_graph("bwd", dims=dims)
        hp_bwd = plan_mega_hybrid_graph(mg_bwd, dims, envelope=env)
        he_bwd = emit_mega_hybrid_cuda(mg_bwd, dims, envelope=env, plan=hp_bwd)
        bwd_path = out_dir / f"{cap.name}_bwd_hybrid.cu"
        bwd_path.write_text(he_bwd.combined_cu_source, encoding="utf-8")
        bwd_path_str = str(bwd_path)
        print(f"[beanc] wrote .cbean bwd hybrid CUDA: {bwd_path}")

    manifest_cb: Dict[str, Any] = {
        "format": "cbean",
        "version": 1,
        "capsule": cap.name,
        "io_sig": cap.io_sig.to_dict(),
        "state_sig": [sp.to_dict() for sp in cap.state_sig],
        "mut_state": [ms.to_dict() for ms in cap.mut_state],
        "dims": dims,
        "fwd_hybrid_cu": str(fwd_path),
        "bwd_hybrid_cu": bwd_path_str,
        "extern_nodes_assumed_abi": list(he_fwd.extern_nodes_assumed_abi),
    }
    if verify_info is not None:
        manifest_cb["strict_verify"] = verify_info

    mpath = out_dir / f"{cap.name}_cbean_manifest.json"
    mpath.write_text(json.dumps(manifest_cb, indent=2), encoding="utf-8")
    print(f"[beanc] wrote .cbean manifest:        {mpath}")
    return 0


def cmd_decompile(args: argparse.Namespace) -> int:
    if _is_cbean_file(args.bean_file):
        text = _decompile_cbean(args.bean_file)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"[beanc] decompiled .cbean capsule {args.bean_file} -> {args.out}")
        else:
            sys.stdout.write(text)
        return 0
    prog, g_scheds = _load_program(args.bean_file)
    if getattr(args, "opt", False):
        opt_res = optimize_program(prog, original_schedules=g_scheds)
        prog = opt_res.canonical_program if getattr(args, "canonical", False) else opt_res.optimized_program
    tp = typecheck_program(prog)
    if args.to == "pytorch":
        text = emit_pytorch(tp)
    elif args.to == "cute":
        from bean_emit_cute import emit_cute_module
        text = emit_cute_module(tp)
    elif args.to == "pallas":
        from bean_emit_pallas import emit_pallas_module
        text = emit_pallas_module(tp)
    else:
        text = format_bean(prog)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[beanc] decompiled {args.bean_file} ({args.to}) -> {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    if args.bean_file.endswith(".gbean"):
        gf = parse_gbean_file(args.bean_file)
        opt_g = optimize_gbean(gf)
        opt_res = opt_g.program_result
        chosen = opt_g.canonical_program if args.canonical else opt_g.optimized_program
        genome_info = {
            "original_genome_bytes": list(opt_g.original_genes),
            "original_genome_len": len(opt_g.original_genes),
            "original_genome_preserved": (list(gf.genes) == list(opt_g.original_genes)),
        }
    else:
        prog = parse_bean_file(args.bean_file)
        opt_res = optimize_program(prog)
        chosen = opt_res.canonical_program if args.canonical else opt_res.optimized_program
        genome_info = {"original_genome_preserved": True}

    if args.json:
        payload = {
            "program": chosen.name,
            "canonical_hash": opt_res.canonical_hash,
            "stats": opt_res.stats.to_dict(),
            **genome_info,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    text = format_bean(chosen)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(
            f"[beanc] optimized {args.bean_file} -> {args.out} "
            f"(canonical_hash={opt_res.canonical_hash}, changes={opt_res.stats.total_changes}, "
            f"genome_preserved={genome_info['original_genome_preserved']})"
        )
    else:
        sys.stdout.write(text)
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    prog, _ = _load_program(args.bean_file)
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target=args.target, prune_inactive=True)
    print(f"Program: {prog.name} (target={schema.target}, active_dim={schema.dim}, pruned={len(schema.pruned_knobs)})")
    for i, k in enumerate(schema.knobs):
        print(f"  q[{i:2d}]  {k.key:<22s}  domain={k.values}  default={k.values[k.default_idx]}")
    if schema.pruned_knobs:
        print(f"  Auto-pruned inactive knobs: {schema.pruned_knobs}")
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    if _is_cbean_file(args.bean_file):
        return _compile_cbean(args)
    raw_genes = None
    gbean_version = None
    gbean_file = None
    if args.bean_file.endswith(".gbean"):
        gf = parse_gbean_file(args.bean_file)
        gbean_file = gf
        prog, g_scheds = gf.program, gf.schedules
        raw_genes = list(gf.genes)
        gbean_version = gf.version
    else:
        prog, g_scheds = parse_bean_file(args.bean_file), {}

    orig_prog = prog
    opt_info = None
    if getattr(args, "opt", False):
        opt_res = optimize_program(prog, original_genome=raw_genes, original_schedules=g_scheds)
        prog = opt_res.optimized_program
        opt_info = {
            "canonical_hash": opt_res.canonical_hash,
            "stats": opt_res.stats.to_dict(),
            "original_genome_preserved": True,
        }
    tp = typecheck_program(prog)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    valid_targets = ("cpu", "cuda", "rocm", "lean", "pytorch", "triton", "cute", "pallas")
    if not targets:
        print(
            "[beanc] ERROR: --targets must specify at least one compilation target "
            f"(valid targets: {', '.join(valid_targets)}).",
            file=sys.stderr,
        )
        return 1
    unknown_tgts = [t for t in targets if t not in valid_targets]
    if unknown_tgts:
        print(
            f"[beanc] ERROR: unknown compilation target(s) {unknown_tgts} "
            f"(valid targets: {', '.join(valid_targets)}).",
            file=sys.stderr,
        )
        return 1
    dsl_targets = ("triton", "cute", "pallas")
    allow_dsl_cert = bool(getattr(args, "allow_structural_dsl_cert", False))
    if getattr(args, "verify_strict", False):
        # Fail closed for any emitted target without a Lean 4 TargetValidator certificate!
        if "pytorch" in targets:
            print(
                "[beanc] STRICT VERIFICATION (strict_v1) FAILED: target ['pytorch'] has no Lean 4 "
                "TargetValidator certificate (fail-closed).",
                file=sys.stderr,
            )
            return 1
        req_dsl = [t for t in targets if t in dsl_targets]
        if req_dsl and not allow_dsl_cert:
            print(
                f"[beanc] STRICT VERIFICATION (strict_v1) FAILED: Python DSL target(s) {req_dsl} "
                "have no Lean 4 TargetValidator machine-code certificate (applies to cpu,cuda,rocm,lean). "
                "Pass --allow-structural-dsl-cert to opt into static DSL AST + Lean CuTeLayout "
                "('structural_dsl_v1') certification (fail-closed).",
                file=sys.stderr,
            )
            return 1
        unsupported_tgts = [t for t in targets if t not in ("cpu", "cuda", "rocm", "lean", *dsl_targets)]
        if unsupported_tgts:
            print(
                f"[beanc] STRICT VERIFICATION (strict_v1) FAILED: unsupported targets {unsupported_tgts} (fail-closed).",
                file=sys.stderr,
            )
            return 1
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overrides = {}
    if args.sched:
        for item in args.sched.split(","):
            if not item.strip():
                continue
            k, v = item.split("=", 1)
            k, v = k.strip(), v.strip()
            try:
                overrides[k] = int(v)
            except ValueError:
                overrides[k] = v

    exec_targets = [t for t in targets if t in ("cuda", "rocm", "cpu")]
    if not exec_targets and "lean" in targets:
        exec_targets = ["cuda"]

    manifest: Dict = {
        "program": prog.name,
        "inputs": [{"name": p.name, "dtype": p.dtype, "shape": p.shape} for p in prog.inputs],
        "outputs": [{"name": p.name, "dtype": p.dtype, "shape": p.shape} for p in prog.outputs],
        "dims": tp.dims,
        "targets": {},
    }
    contract_kdims = {cid: ci.k_dim for cid, ci in tp.contracts.items()}

    if "pytorch" in targets:
        py_path = out_dir / f"{prog.name}_pytorch.py"
        py_path.write_text(emit_pytorch(tp), encoding="utf-8")
        manifest["targets"]["pytorch"] = {"path": str(py_path), "function": prog.name}
        print(f"[beanc] wrote PyTorch:     {py_path}")

    if "triton" in targets:
        from bean_emit_triton import emit_triton
        import ast as _ast
        tr_src = emit_triton(tp, prog.name)
        tr_entry: Dict[str, Any] = {"path": str(out_dir / f"{prog.name}_triton.py"), "function": f"run_{prog.name}"}
        if getattr(args, "verify_strict", False) and allow_dsl_cert:
            tr_errs: List[str] = []
            try:
                tree = _ast.parse(tr_src)
                fn_names = {n.name for n in tree.body if isinstance(n, _ast.FunctionDef)}
                if f"run_{prog.name}" not in fn_names:
                    tr_errs.append(f"Missing Triton launcher function 'run_{prog.name}'")
                if "@triton.jit" not in tr_src:
                    tr_errs.append("Missing @triton.jit kernel decorator")
            except SyntaxError as exc:
                tr_errs.append(f"Triton syntax error: {exc}")
            if tr_errs:
                print(
                    f"[beanc] STRICT DSL VERIFICATION (structural_dsl_v1) FAILED for {prog.name} [triton]:\n"
                    + "\n".join(tr_errs),
                    file=sys.stderr,
                )
                return 1
            tr_entry["strict_verify"] = {
                "cert_tier": "structural_dsl_v1",
                "passed": True,
                "errors": [],
            }
        tr_path = out_dir / f"{prog.name}_triton.py"
        tr_path.write_text(tr_src, encoding="utf-8")
        manifest["targets"]["triton"] = tr_entry
        print(f"[beanc] wrote Triton:      {tr_path}")

    if "cute" in targets:
        from bean_emit_cute import emit_cute_module, verify_cute_strict
        from bean_tile_ir import classify_tile_program
        cute_src = emit_cute_module(tp, prog.name)
        cute_path = out_dir / f"{prog.name}_cute.py"
        cute_entry: Dict[str, Any] = {"path": str(cute_path), "function": f"launch_{prog.name}"}
        if getattr(args, "verify_strict", False) and allow_dsl_cert:
            tile_ir = classify_tile_program(tp)
            crep = verify_cute_strict(tile_ir, cute_src, run_lean_layout_check=True)
            lean_missing = bool(crep.layouts_checked) and not bool(crep.lean_layout_verified)
            if (not crep.passed) or lean_missing:
                details: List[str] = list(crep.errors)
                if lean_missing:
                    details.extend(crep.warnings)
                    details.append(
                        "Fail-closed: Lean 4 CuTeLayout verification did not complete "
                        "(ensure `lake` is on PATH and `BEAN_LEAN_DIR` points to a built Bean Lean 4 workspace)."
                    )
                print(
                    f"[beanc] STRICT DSL VERIFICATION (structural_dsl_v1+cute_layout_lean_v1) FAILED for {prog.name} [cute]:\n"
                    + "\n".join(details),
                    file=sys.stderr,
                )
                return 1
            cute_entry["strict_verify"] = {
                "cert_tier": crep.cert_tier,
                "lean_layout_verified": bool(crep.lean_layout_verified),
                "layouts_checked": len(crep.layouts_checked),
                "passed": True,
                "errors": [],
            }
        cute_path.write_text(cute_src, encoding="utf-8")
        manifest["targets"]["cute"] = cute_entry
        print(f"[beanc] wrote CuTe DSL:    {cute_path}")

    if "pallas" in targets:
        from bean_emit_pallas import emit_pallas_module, verify_pallas_strict
        from bean_tile_ir import classify_tile_program
        pallas_src = emit_pallas_module(tp, prog.name)
        pallas_path = out_dir / f"{prog.name}_pallas.py"
        pallas_entry: Dict[str, Any] = {"path": str(pallas_path), "function": f"run_{prog.name}"}
        if getattr(args, "verify_strict", False) and allow_dsl_cert:
            tile_ir = classify_tile_program(tp)
            prep = verify_pallas_strict(tile_ir, pallas_src)
            if not prep.passed:
                print(
                    f"[beanc] STRICT DSL VERIFICATION (structural_dsl_v1) FAILED for {prog.name} [pallas]:\n"
                    + "\n".join(prep.errors),
                    file=sys.stderr,
                )
                return 1
            pallas_entry["strict_verify"] = {
                "cert_tier": "structural_dsl_v1",
                "grid_arity": int(prep.grid_arity),
                "block_specs_checked": int(prep.block_specs_checked),
                "float32_accum_verified": bool(prep.float32_accum_verified),
                "passed": True,
                "errors": [],
            }
        pallas_path.write_text(pallas_src, encoding="utf-8")
        manifest["targets"]["pallas"] = pallas_entry
        print(f"[beanc] wrote Pallas:      {pallas_path}")

    for et in exec_targets:
        schema = derive_schedule_schema(tp, target=et, prune_inactive=True)
        # Total modulo-wrapped schedule byte decoding: ANY byte list length/values are valid!
        if et in g_scheds and schema.dim > 0:
            raw_q = g_scheds[et]
            q = [(raw_q[i] if i < len(raw_q) else schema.knobs[i].default_idx) % schema.knobs[i].limit
                 for i in range(schema.dim)]
        else:
            q = schema.default_vector()
        if overrides:
            cur = schema.unpack(q)
            for k, v in overrides.items():
                if k in cur:
                    cur[k] = v
            q = schema.pack(cur)
        if getattr(args, "auto_sched", False) and not overrides and et not in g_scheds:
            from bean_sched_ir import select_adaptive_schedule
            auto_sel = select_adaptive_schedule(tp, target=et)
            if auto_sel["q_vec"]:
                q = auto_sel["q_vec"]
                print(
                    f"[beanc] auto-sched [{et}]: family={auto_sel['family']}, "
                    f"pred={auto_sel['predicted_latency_us']:.2f}us ({auto_sel['bottleneck']})"
                )
        q = schema.canonicalize(q)
        sched = schema.unpack(q)
        km = lower_typed_program(tp, et, sched, q)
        if getattr(args, "opt", False):
            km, _ = optimize_kernel_ir(km)
        fp = kernel_ir_fingerprint(km)

        if et == "cuda":
            cu_code = emit_cuda(km, f"bean_{prog.name}_cuda")
            cu_path = out_dir / f"{prog.name}_cuda.cu"
            cu_path.write_text(cu_code, encoding="utf-8")
            cu_entry: Dict[str, Any] = {
                "path": str(cu_path),
                "kernel": f"bean_{prog.name}_cuda",
                "q": q,
                "sched": sched,
                "fingerprint": fp,
                "grid_expr": list(km.launch.grid_expr),
                "block_dims": list(km.launch.block_dims),
                "smem_bytes": km.launch.dynamic_smem_bytes,
                "uses_atomic": km.launch.uses_atomic,
                "atomic_outputs": list(km.launch.atomic_outputs),
            }
            max_sp = getattr(args, "max_spill_bytes", None)
            if getattr(args, "zero_spill", False):
                max_sp = 0
            if max_sp is not None:
                from bean_hw import check_cuda_spill_gate
                sg = check_cuda_spill_gate(cu_code, arch=(getattr(args, "cuda_arch", "") or None), max_spill_bytes=int(max_sp))
                cu_entry["spill_gate"] = {
                    "ok": sg.ok, "arch": sg.arch, "registers": sg.registers,
                    "stack_frame_bytes": sg.stack_frame_bytes,
                    "spill_store_bytes": sg.spill_store_bytes,
                    "spill_load_bytes": sg.spill_load_bytes,
                    "max_spill_bytes": sg.max_spill_bytes,
                }
                if not sg.ok:
                    print(f"[beanc] SPILL GATE FAILED: {sg.error}", file=sys.stderr)
                    return 1
                print(f"[beanc] SPILL GATE PASSED ({sg.arch}): regs={sg.registers}, spill_stores={sg.spill_store_bytes}B, spill_loads={sg.spill_load_bytes}B <= {sg.max_spill_bytes}B")
            manifest["targets"]["cuda"] = cu_entry
            print(f"[beanc] wrote CUDA kernel: {cu_path}  (fp={fp}, {schema.summary(q)})")

        if et == "rocm":
            hip_code = emit_rocm(km, f"bean_{prog.name}_rocm")
            hip_path = out_dir / f"{prog.name}_rocm.hip"
            hip_path.write_text(hip_code, encoding="utf-8")
            manifest["targets"]["rocm"] = {
                "path": str(hip_path),
                "kernel": f"bean_{prog.name}_rocm",
                "q": q,
                "sched": sched,
                "fingerprint": fp,
                "grid_expr": list(km.launch.grid_expr),
                "block_dims": list(km.launch.block_dims),
                "smem_bytes": km.launch.dynamic_smem_bytes,
                "wave_size": km.launch.warp_size,
                "uses_atomic": km.launch.uses_atomic,
                "atomic_outputs": list(km.launch.atomic_outputs),
            }
            print(f"[beanc] wrote ROCm kernel: {hip_path}  (fp={fp}, wave={km.launch.warp_size}, {schema.summary(q)})")

        if et == "cpu":
            cpp_code = emit_cpu(km, f"bean_{prog.name}_cpu")
            cpp_path = out_dir / f"{prog.name}_cpu.cpp"
            cpp_path.write_text(cpp_code, encoding="utf-8")
            manifest["targets"]["cpu"] = {
                "path": str(cpp_path),
                "symbol": f"bean_{prog.name}_cpu",
                "q": q,
                "sched": sched,
                "fingerprint": fp,
                "uses_atomic": km.launch.uses_atomic,
                "atomic_outputs": list(km.launch.atomic_outputs),
            }
            print(f"[beanc] wrote CPU kernel:  {cpp_path}  (fp={fp}, {schema.summary(q)})")

        if getattr(args, "verify_strict", False):
            from bean_verify_strict import verify_ml_strict, verify_alg_strict, verify_alg_src_strict
            from bean_alg_isa import decode_algorithmic_bytecode, pack_vm_instrs_u32
            emitted_src = cu_code if et == "cuda" else hip_code if et == "rocm" else cpp_code
            fn_sym = f"bean_{prog.name}_{et}"
            fp_c = getattr(args, "fp_contract", "auto")
            hw_c = getattr(args, "hw_contract", "auto")
            is_alg = bool(prog.states or prog.oracles or getattr(tp, "has_algorithmic", False))
            v2_gf = gbean_file if (gbean_file is not None and gbean_version == 2) else None
            lean_dir_arg = getattr(args, "lean_dir", "") or None
            if is_alg:
                if raw_genes is not None and gbean_version == 1:
                    if getattr(args, "opt", False):
                        print(
                            "[beanc] STRICT VERIFICATION (strict_v1) FAILED: `--opt --verify-strict` "
                            "is not certified for legacy v1 bytecode genomes (fail-closed).",
                            file=sys.stderr,
                        )
                        return 1
                    bc = decode_algorithmic_bytecode(
                        prog.inputs, prog.outputs, prog.states, prog.oracles, raw_genes
                    )
                    sres = verify_alg_strict(
                        prog, bc, km, emitted_src,
                        genome_bytes=bytes(raw_genes),
                        packed_words=pack_vm_instrs_u32(bc),
                        kernel_name=fn_sym,
                        fp_contract=fp_c,
                        hw_contract=hw_c,
                        lean_dir=lean_dir_arg,
                    )
                else:
                    sres = verify_alg_src_strict(
                        prog, km, emitted_src,
                        orig_prog=(orig_prog if getattr(args, "opt", False) else None),
                        v2_genome=v2_gf,
                        kernel_name=fn_sym,
                        fp_contract=fp_c,
                        hw_contract=hw_c,
                        lean_dir=lean_dir_arg,
                    )
            else:
                sres = verify_ml_strict(
                    prog, km, emitted_src,
                    orig_prog=(orig_prog if getattr(args, "opt", False) else None),
                    v2_genome=v2_gf,
                    kernel_name=fn_sym,
                    fp_contract=fp_c,
                    hw_contract=hw_c,
                    lean_dir=lean_dir_arg,
                )
            if not sres.ok:
                print(
                    f"[beanc] STRICT VERIFICATION ({sres.version}) FAILED for {prog.name} [{et}]:\n{sres.error}",
                    file=sys.stderr,
                )
                return 1
            manifest["targets"][et]["strict_verify"] = {
                "version": sres.version,
                "mode": sres.mode,
                "scope": sres.scope,
                "genome_decode_verified": sres.genome_decode_verified,
                "exec_simulation_verified": sres.exec_simulation_verified,
                "theorem": sres.theorem_name,
                "axioms": sres.axioms,
                "fp_contract": sres.fp_contract,
                "hw_contract": sres.hw_contract,
            }
            print(
                f"[beanc] STRICT VERIFIED ({sres.version}): {prog.name} [{et}] "
                f"scope={sres.scope} thm={sres.theorem_name} axioms={sres.axioms}"
            )

        if "lean" in targets:
            mod_name = f"BeanCert_{prog.name}_{et}"
            lean_path = out_dir / f"{mod_name}.lean"
            lean_path.write_text(emit_lean(km, mod_name, contract_kdims), encoding="utf-8")
            manifest["targets"][f"lean_{et}"] = {"path": str(lean_path), "module": mod_name, "fingerprint": fp}
            print(f"[beanc] wrote Lean cert:   {lean_path}")

            if args.check_lean:
                from bean_lean_runner import resolve_lean_dir, run_lean
                bean_lean_dir = resolve_lean_dir(getattr(args, "lean_dir", "") or None, anchor=__file__)
                res = run_lean([str(lean_path.resolve())], bean_lean_dir, timeout_s=120.0)
                if res.returncode != 0:
                    print(f"[beanc] LEAN CHECK FAILED for {lean_path}:\n{res.stdout}\n{res.stderr}", file=sys.stderr)
                    return 1
                if "sorryAx" in res.stdout or "sorryAx" in res.stderr:
                    print(f"[beanc] REJECTED: sorryAx detected in {lean_path}!", file=sys.stderr)
                    return 1
                print(f"[beanc] LEAN VERIFIED (0 sorry, standard axioms only): {mod_name}")
                for line in res.stdout.strip().splitlines():
                    print(f"        {line}")

    if not manifest["targets"]:
        print(
            "[beanc] ERROR: compilation produced an empty target manifest; refusing to report success.",
            file=sys.stderr,
        )
        return 1
    if opt_info is not None:
        manifest["optimization"] = opt_info
    manifest_path = out_dir / f"{prog.name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    from bean_bundle import (
        build_default_pareto_archive,
        export_cpp_torch_extension,
        export_cuh_bundle,
        export_pytorch_bundle,
        export_so_bundle,
    )
    prog, _ = _load_program(args.bean_file)
    orig_genes = tuple(parse_gbean_file(args.bean_file).genes) if str(args.bean_file).endswith(".gbean") else None
    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    mode_specs: List[Dict[str, int]] = []
    if args.modes:
        for grp in args.modes.split(";"):
            grp = grp.strip()
            if not grp:
                continue
            md: Dict[str, int] = {}
            for kv in grp.split(","):
                k, v = kv.split("=", 1)
                md[k.strip()] = int(v.strip())
            mode_specs.append(md)

    archive = build_default_pareto_archive(
        prog, target=args.target, dtypes=dtypes, mode_specs=mode_specs or None, original_genome=orig_genes,
    )
    if args.verify_strict:
        rep = archive.verify_all_strict(
            fp_contract=args.fp_contract,
            hw_contract=args.hw_contract,
            lean_dir=getattr(args, "lean_dir", "") or None,
        )
        if not rep["all_strict_verified"]:
            print(f"[beanc] STRICT BUNDLE VERIFICATION FAILED: {json.dumps(rep, indent=2)}", file=sys.stderr)
            return 1

    cpp_ext_dir = getattr(args, "export_cpp_torch_ext", "")
    if cpp_ext_dir:
        ext_art = export_cpp_torch_extension(
            archive,
            cpp_ext_dir,
            require_strict=args.verify_strict,
            required_dtypes=dtypes,
            cpp_std=getattr(args, "cpp_std", "auto"),
        )
        print(f"[beanc] wrote {ext_art.cpp_standard.upper()} TORCH_LIBRARY ext: {ext_art.output_dir} ({ext_art.torch_namespace})")
        print(f"[beanc]   header: {ext_art.header_path}")
        print(f"[beanc]   source: {ext_art.cuda_source_path}")
        print(f"[beanc]   setup:  {ext_art.setup_py_path}")
        print(f"[beanc]   cmake:  {ext_art.cmake_path}")
        for w in ext_art.cpp_standard_warnings:
            print(f"[beanc]   warning: {w}", file=sys.stderr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.target == "cpu":
        art = export_so_bundle(archive, out_dir, require_strict=args.verify_strict, required_dtypes=dtypes)
        print(f"[beanc] wrote CPU .so bundle:      {art.binary_path} ({len(art.variant_ids)} variants)")
        print(f"[beanc] wrote PyTorch wrapper:     {art.pytorch_path}")
        print(f"[beanc] wrote bundle manifest:     {art.manifest_path}")
    else:
        cuh = export_cuh_bundle(
            archive, out_dir / f"{prog.name}_bundle.cuh",
            require_strict=args.verify_strict, required_dtypes=dtypes,
        )
        py_w = export_pytorch_bundle(archive, out_dir, cuh_path=cuh)
        print(f"[beanc] wrote {args.target.upper()} .cuh bundle:    {cuh} ({len(archive.variants)} variants)")
        print(f"[beanc] wrote PyTorch wrapper:     {py_w}")
    return 0


def cmd_hw_info(args: argparse.Namespace) -> int:
    from bean_sched_ir import calibrate_hardware_spec, discover_hardware_spec
    hw = discover_hardware_spec(args.target, device_index=args.device)
    if args.calibrate and not hw.synthetic:
        hw = calibrate_hardware_spec(hw, run_live_bench=True)
    info = {
        "backend": hw.backend,
        "arch": hw.arch,
        "device_name": hw.device_name,
        "sm_count": hw.sm_count,
        "max_smem_optin_bytes": hw.max_smem_per_block_optin,
        "hbm_bandwidth_gbps": round(hw.hbm_bandwidth_gbps, 2),
        "fp32_tflops": round(hw.fp32_tflops, 2),
        "fp16_tflops": round(hw.fp16_tflops, 2),
        "bf16_tflops": round(hw.bf16_tflops, 2),
        "measured": hw.measured,
        "synthetic": hw.synthetic,
        "calibration_source": hw.calibration_source,
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_certify_opt(args: argparse.Namespace) -> int:
    from bean_cert_opt import certify_workload_near_optimal
    eps_num = int(round(args.eps * 100))
    rep = certify_workload_near_optimal(
        args.workload,
        hw_name=args.hw,
        eps_num=eps_num,
        eps_den=100,
        verify_lean=args.verify_lean,
        timeout_s=args.timeout,
    )
    print(json.dumps(rep, indent=2, default=str))
    if args.verify_lean and not rep["lean_verified"]:
        return 1
    return 0 if rep["certified"] else 2


def cmd_introspect(args: argparse.Namespace) -> int:
    import bean_introspect as intro

    path = args.input_file
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".cbean"):
        rep = intro.introspect_cbean(text, target=args.target)
    elif path.endswith(".gbean"):
        rep = intro.introspect_gbean(text, target=args.target)
    else:
        rep = intro.introspect_bean(text, target=args.target)
    payload = {
        "artifact_kind": rep.artifact_kind,
        "name": rep.name,
        "identities": rep.identities.to_dict(),
        "total_genes": rep.total_genes,
        "active_genes": rep.active_genes,
        "dead_genes": rep.dead_genes,
        "dead_gene_indices": list(rep.dead_gene_indices),
        "unused_const_pool_indices": list(rep.unused_const_pool_indices),
        "unused_int_const_pool_indices": list(rep.unused_int_const_pool_indices),
        "active_schedule_knobs": list(rep.active_schedule_knobs),
        "inactive_schedule_knobs": list(rep.inactive_schedule_knobs),
        "redundant_ops": list(rep.redundant_ops),
        "structural_complexity": rep.structural_complexity,
        "operator_frequencies": rep.operator_frequencies,
        "computational_subgraphs": list(rep.computational_subgraphs),
        "resource_summary": rep.resource_summary,
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_cost(args: argparse.Namespace) -> int:
    import bean_cost as cost_mod

    prog, _ = _load_program(args.bean_file)
    rep = cost_mod.analyze_program_cost(prog)
    dims: Dict[str, int] = {}
    if getattr(args, "dims", ""):
        for item in args.dims.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                dims[k.strip()] = int(v.strip())
    total_ops = (
        rep.fp_add_sub
        + rep.fp_mul
        + rep.fp_div
        + rep.fp_special
        + rep.int_arith
        + rep.bit_ops
        + rep.comparisons
    )
    payload = {
        "program_name": rep.program_name,
        "layer": rep.layer.value,
        "fp_add_sub": rep.fp_add_sub.format(),
        "fp_mul": rep.fp_mul.format(),
        "fp_div": rep.fp_div.format(),
        "fp_special": rep.fp_special.format(),
        "int_arith": rep.int_arith.format(),
        "bit_ops": rep.bit_ops.format(),
        "comparisons": rep.comparisons.format(),
        "total_arithmetic_ops": total_ops.format(),
        "gmem_reads": rep.gmem_reads.format(),
        "gmem_writes": rep.gmem_writes.format(),
        "evaluated": {"dims": dims, "total_arithmetic_ops": total_ops.eval(dims)} if dims else None,
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_transforms(args: argparse.Namespace) -> int:
    import bean_equiv as eq
    import bean_transform as tr

    prog, _ = _load_program(args.bean_file)
    model_map = {
        "bitwise_ieee": eq.ArithmeticModel.BITWISE_IEEE,
        "ieee_finite": eq.ArithmeticModel.IEEE_FINITE,
        "real_algebraic": eq.ArithmeticModel.REAL_ALGEBRAIC,
        "fp_refinement": eq.ArithmeticModel.FP_REFINEMENT,
    }
    contract = tr.TransformContract(arithmetic_model=model_map[args.model])
    tfs = tr.enumerate_transformations(prog, contract)
    payload = [
        {
            "transform_id": t.transform_id,
            "kind": t.kind,
            "name": t.name,
            "stmt_path": list(t.stmt_path),
            "expr_path": list(t.expr_path),
            "description": t.description,
            "cost_delta_hint": t.cost_delta_hint,
            "reversible": t.reversible,
            "supported_models": [m.value for m in t.supported_models],
            "verifiable_in_lean": t.verifiable_in_lean,
        }
        for t in tfs
    ]
    print(json.dumps({"program": prog.name, "model": args.model, "count": len(payload), "transformations": payload}, indent=2))
    return 0


def cmd_equiv(args: argparse.Namespace) -> int:
    import bean_equiv as eq

    ref_prog, _ = _load_program(args.ref_file)
    cand_prog, _ = _load_program(args.cand_file)
    model_map = {
        "bitwise_ieee": eq.ArithmeticModel.BITWISE_IEEE,
        "ieee_finite": eq.ArithmeticModel.IEEE_FINITE,
        "real_algebraic": eq.ArithmeticModel.REAL_ALGEBRAIC,
        "fp_refinement": eq.ArithmeticModel.FP_REFINEMENT,
    }
    lean_dir = Path(args.lean_dir) if getattr(args, "lean_dir", "") else None
    res = eq.prove_equivalence(
        ref_prog,
        cand_prog,
        arithmetic_model=model_map[args.model],
        lean_dir=lean_dir,
    )
    payload = {
        "status": res.status.value,
        "verified": res.verified,
        "mechanism": res.mechanism,
        "arithmetic_model": res.arithmetic_model.value,
        "relation_kind": res.relation_kind.value,
        "certificate_sha256": res.certificate.certificate_sha256 if res.certificate else None,
        "error": res.error,
    }
    print(json.dumps(payload, indent=2))
    return 0 if res.verified else 1


def main() -> int:
    ap = argparse.ArgumentParser(prog="beanc", description="Bean Semantics-Driven Lean4+CUDA+ROCm+CPU+PyTorch+Triton+CuTe+Pallas Compiler")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_ex = sub.add_parser("expand", help="Translate compact .gbean genome to readable .bean")
    sp_ex.add_argument("gbean_file")
    sp_ex.add_argument("-o", "--out", default="")
    sp_ex.set_defaults(func=cmd_expand)

    sp_en = sub.add_parser("encode", help="Encode a .bean program losslessly into universal-ISA v2 .gbean")
    sp_en.add_argument("bean_file")
    sp_en.add_argument("--full-dict", action="store_true", help="Emit full universal ISA dictionary instead of compact active subset")
    sp_en.add_argument("-o", "--out", default="")
    sp_en.set_defaults(func=cmd_encode)

    sp_dc = sub.add_parser("decompile", help="Decompile .gbean or .bean into standalone readable PyTorch, CuTe, Pallas, or .bean")
    sp_dc.add_argument("bean_file")
    sp_dc.add_argument("--to", choices=["pytorch", "bean", "cute", "pallas"], default="pytorch")
    sp_dc.add_argument("--opt", action="store_true", help="Apply semantics-preserving DCE/folding/canonicalisation")
    sp_dc.add_argument("--canonical", action="store_true", help="With --opt, output alpha-canonicalised form")
    sp_dc.add_argument("-o", "--out", default="")
    sp_dc.set_defaults(func=cmd_decompile)

    sp_opt = sub.add_parser("optimize", help="Optimize and canonicalise .bean/.gbean while preserving original genome")
    sp_opt.add_argument("bean_file")
    sp_opt.add_argument("--canonical", action="store_true", help="Output alpha-renamed canonical form")
    sp_opt.add_argument("--json", action="store_true", help="Print optimization stats & canonical hash as JSON")
    sp_opt.add_argument("-o", "--out", default="")
    sp_opt.set_defaults(func=cmd_optimize)

    sp_sc = sub.add_parser("schema", help="Inspect active ScheduleSchema (auto-pruned)")
    sp_sc.add_argument("bean_file")
    sp_sc.add_argument("--target", choices=["cuda", "rocm", "cpu"], default="cuda")
    sp_sc.set_defaults(func=cmd_schema)

    sp_co = sub.add_parser("compile", help="Compile .bean/.gbean simultaneously to Lean 4, CUDA, ROCm, CPU, PyTorch, Triton, CuTe, and/or Pallas")
    sp_co.add_argument("bean_file")
    sp_co.add_argument("--targets", default="lean,cuda,cpu")
    sp_co.add_argument("--sched", default="")
    sp_co.add_argument("--auto-sched", action="store_true", help="Select hardware-adaptive schedule via ScheduleIR + AnalyticalPerfModel")
    sp_co.add_argument("--zero-spill", action="store_true", help="Hard compile gate: fail if CUDA ptxas spill_stores > 0 or spill_loads > 0")
    sp_co.add_argument("--max-spill-bytes", type=int, default=None, help="Fail if CUDA ptxas spill bytes exceed N (0 = zero spill)")
    sp_co.add_argument("--cuda-arch", default="", help="Optional CUDA arch for --zero-spill / --max-spill-bytes (e.g. sm_86, sm_89)")
    sp_co.add_argument("--out-dir", default="out")
    sp_co.add_argument("--opt", action="store_true", help="Apply semantics-preserving optimization before lowering")
    sp_co.add_argument("--check-lean", action="store_true")
    sp_co.add_argument("--verify-strict", action="store_true", help="Opt-in end-to-end Lean 4 formal translation validation (strict_v1)")
    sp_co.add_argument(
        "--allow-structural-dsl-cert",
        action="store_true",
        help="With --verify-strict, allow static DSL AST + Lean CuTeLayout ('structural_dsl_v1') verification for triton/cute/pallas",
    )
    sp_co.add_argument("--fp-contract", choices=["auto", "exact", "ieee", "mixed", "fast"], default="auto")
    sp_co.add_argument("--hw-contract", choices=["auto", "cpu", "cuda", "rocm_cdna", "rocm_rdna"], default="auto")
    sp_co.add_argument("--lean-dir", default="", help="Optional explicit Lean 4 Lake workspace directory (overrides BEAN_LEAN_DIR)")
    sp_co.set_defaults(func=cmd_compile)

    sp_bu = sub.add_parser("bundle", help="Export specialized multi-schedule Pareto archive (.so / .cuh + PyTorch)")
    sp_bu.add_argument("bean_file")
    sp_bu.add_argument("--target", choices=["cpu", "cuda", "rocm"], default="cpu")
    sp_bu.add_argument("--dtypes", default="f32,f16,bf16", help="Comma-separated float dtypes (e.g. f32,f16,bf16)")
    sp_bu.add_argument("--modes", default="", help="Semicolon-separated mode specs (e.g. 'causal=0;causal=1')")
    sp_bu.add_argument("--out-dir", default="out_bundle")
    sp_bu.add_argument("--export-cpp-torch-ext", default="", help="Also export self-contained C++ TORCH_LIBRARY (CUDA+Meta) + pure C ABI tree to this directory")
    sp_bu.add_argument("--cpp-std", choices=["auto", "c++17", "c++20"], default="auto", help="C++ standard for exported Torch extension (default: auto-detect from PyTorch)")
    sp_bu.add_argument("--verify-strict", action="store_true", help="Require strict_v1 Lean verification on every variant")
    sp_bu.add_argument("--fp-contract", choices=["auto", "exact", "ieee", "mixed", "fast"], default="auto")
    sp_bu.add_argument("--hw-contract", choices=["auto", "cpu", "cuda", "rocm_cdna", "rocm_rdna"], default="auto")
    sp_bu.add_argument("--lean-dir", default="", help="Optional explicit Lean 4 Lake workspace directory (overrides BEAN_LEAN_DIR)")
    sp_bu.set_defaults(func=cmd_bundle)

    sp_hw = sub.add_parser("hw-info", help="Discover and optionally calibrate live or synthetic HardwareSpec (JSON)")
    sp_hw.add_argument("--target", default="auto", help="auto | cuda | cpu | sm_86 | sm_89 | sm_90a | sm_120 | gfx942")
    sp_hw.add_argument("--device", type=int, default=None, help="Physical GPU index")
    sp_hw.add_argument("--calibrate", action="store_true", help="Run live CUDA/cuBLAS microbenchmark calibration")
    sp_hw.set_defaults(func=cmd_hw_info)

    sp_cert = sub.add_parser("certify-opt", help="Run proof-producing CertifiedOpt v2 optimality search (default exact 1.00x)")
    sp_cert.add_argument("--workload", choices=["reduction", "gemm", "attention"], required=True)
    sp_cert.add_argument("--hw", choices=["rtx3090", "rtx4080super", "rtx5070", "h100", "b200", "mi300x", "gtx1070ti"], default="rtx3090")
    sp_cert.add_argument("--eps", type=float, default=1.00, help="Approximation factor (default: 1.00 for exact global optimality)")
    sp_cert.add_argument("--timeout", type=float, default=10.0)
    sp_cert.add_argument("--verify-lean", action="store_true", help="Independently check generated certificate via Lean 4")
    sp_cert.set_defaults(func=cmd_certify_opt)

    sp_in = sub.add_parser("introspect", help="Inspect 10-level identity spectrum, dead genes, and neutrality of .bean/.gbean/.cbean")
    sp_in.add_argument("input_file")
    sp_in.add_argument("--target", choices=["cpu", "cuda", "rocm"], default="cpu")
    sp_in.set_defaults(func=cmd_introspect)

    sp_cs = sub.add_parser("cost", help="Analyze symbolic computational cost algebra of a .bean/.gbean program")
    sp_cs.add_argument("bean_file")
    sp_cs.add_argument("--dims", default="", help="Optional concrete dims for evaluation, e.g. N=64,K=32")
    sp_cs.set_defaults(func=cmd_cost)

    sp_tr = sub.add_parser("transforms", help="Enumerate proof-producing semantic transformations under an arithmetic contract")
    sp_tr.add_argument("bean_file")
    sp_tr.add_argument("--model", choices=["bitwise_ieee", "ieee_finite", "real_algebraic", "fp_refinement"], default="real_algebraic")
    sp_tr.set_defaults(func=cmd_transforms)

    sp_eq = sub.add_parser("equiv", help="Prove Lean-4-checked cross-program semantic equivalence between two .bean/.gbean files")
    sp_eq.add_argument("ref_file")
    sp_eq.add_argument("cand_file")
    sp_eq.add_argument("--model", choices=["bitwise_ieee", "ieee_finite", "real_algebraic", "fp_refinement"], default="real_algebraic")
    sp_eq.add_argument("--lean-dir", default="", help="Optional explicit Lean 4 workspace directory")
    sp_eq.set_defaults(func=cmd_equiv)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
