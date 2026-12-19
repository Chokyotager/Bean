#!/usr/bin/env python3
"""beanc — Semantics-driven simultaneous Lean 4 + CUDA + CPU compiler CLI for `.bean`/`.gbean`."""

from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bean_ast import BeanProgram, parse_bean_file
from bean_gbean import format_bean, parse_gbean_file
from bean_typecheck import typecheck_program
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_analyze import kernel_ir_fingerprint
from bean_emit import emit_cpu, emit_cuda, emit_lean, emit_rocm
from bean_emit_pytorch import emit_pytorch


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


def cmd_decompile(args: argparse.Namespace) -> int:
    prog, _ = _load_program(args.bean_file)
    tp = typecheck_program(prog)
    if args.to == "pytorch":
        text = emit_pytorch(tp)
    else:
        text = format_bean(prog)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[beanc] decompiled {args.bean_file} ({args.to}) -> {args.out}")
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
    prog, g_scheds = _load_program(args.bean_file)
    tp = typecheck_program(prog)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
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
        q = schema.canonicalize(q)
        sched = schema.unpack(q)
        km = lower_typed_program(tp, et, sched, q)
        fp = kernel_ir_fingerprint(km)

        if et == "cuda":
            cu_path = out_dir / f"{prog.name}_cuda.cu"
            cu_path.write_text(emit_cuda(km, f"bean_{prog.name}_cuda"), encoding="utf-8")
            manifest["targets"]["cuda"] = {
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
            print(f"[beanc] wrote CUDA kernel: {cu_path}  (fp={fp}, {schema.summary(q)})")

        if et == "rocm":
            hip_path = out_dir / f"{prog.name}_rocm.hip"
            hip_path.write_text(emit_rocm(km, f"bean_{prog.name}_rocm"), encoding="utf-8")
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
            cpp_path = out_dir / f"{prog.name}_cpu.cpp"
            cpp_path.write_text(emit_cpu(km, f"bean_{prog.name}_cpu"), encoding="utf-8")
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

        if "lean" in targets:
            mod_name = f"BeanCert_{prog.name}_{et}"
            lean_path = out_dir / f"{mod_name}.lean"
            lean_path.write_text(emit_lean(km, mod_name, contract_kdims), encoding="utf-8")
            manifest["targets"][f"lean_{et}"] = {"path": str(lean_path), "module": mod_name, "fingerprint": fp}
            print(f"[beanc] wrote Lean cert:   {lean_path}")

            if args.check_lean:
                bean_lean_dir = Path(__file__).resolve().parent.parent / "lean"
                cmd = ["lake", "env", "lean", str(lean_path.resolve())]
                res = subprocess.run(cmd, cwd=str(bean_lean_dir), capture_output=True, text=True)
                if res.returncode != 0:
                    print(f"[beanc] LEAN CHECK FAILED for {lean_path}:\n{res.stdout}\n{res.stderr}", file=sys.stderr)
                    return 1
                if "sorryAx" in res.stdout or "sorryAx" in res.stderr:
                    print(f"[beanc] REJECTED: sorryAx detected in {lean_path}!", file=sys.stderr)
                    return 1
                print(f"[beanc] LEAN VERIFIED (0 sorry, standard axioms only): {mod_name}")
                for line in res.stdout.strip().splitlines():
                    print(f"        {line}")

    manifest_path = out_dir / f"{prog.name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="beanc", description="Bean Semantics-Driven Lean4+CUDA+ROCm+CPU+PyTorch Compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_ex = sub.add_parser("expand", help="Translate compact .gbean genome to readable .bean")
    sp_ex.add_argument("gbean_file")
    sp_ex.add_argument("-o", "--out", default="")
    sp_ex.set_defaults(func=cmd_expand)

    sp_dc = sub.add_parser("decompile", help="Decompile .gbean or .bean into standalone readable PyTorch or .bean")
    sp_dc.add_argument("bean_file")
    sp_dc.add_argument("--to", choices=["pytorch", "bean"], default="pytorch")
    sp_dc.add_argument("-o", "--out", default="")
    sp_dc.set_defaults(func=cmd_decompile)

    sp_sc = sub.add_parser("schema", help="Inspect active ScheduleSchema (auto-pruned)")
    sp_sc.add_argument("bean_file")
    sp_sc.add_argument("--target", choices=["cuda", "rocm", "cpu"], default="cuda")
    sp_sc.set_defaults(func=cmd_schema)

    sp_co = sub.add_parser("compile", help="Compile .bean/.gbean simultaneously to Lean 4, CUDA, ROCm, CPU, and/or PyTorch")
    sp_co.add_argument("bean_file")
    sp_co.add_argument("--targets", default="lean,cuda,cpu")
    sp_co.add_argument("--sched", default="")
    sp_co.add_argument("--out-dir", default="out")
    sp_co.add_argument("--check-lean", action="store_true")
    sp_co.set_defaults(func=cmd_compile)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
