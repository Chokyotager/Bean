#!/usr/bin/env python3
"""beanc — Minimal simultaneous Lean 4 + CUDA + CPU compiler CLI for `.bean` programs."""

from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bean_ast import parse_bean_file
from bean_sched import derive_schedule_schema, lower_to_schedule_ir
from bean_emit import emit_cpu, emit_cuda, emit_lean


def cmd_schema(args: argparse.Namespace) -> int:
    prog = parse_bean_file(args.bean_file)
    schema = derive_schedule_schema(prog, target=args.target)
    print(f"Program: {prog.name} (target={schema.target}, dim={schema.dim})")
    for i, k in enumerate(schema.knobs):
        print(f"  q[{i:2d}]  {k.key:<22s}  domain={k.values}  default={k.values[k.default_idx]}")
    if schema.coupled_moves:
        print("Coupled reversible macro-moves:")
        for cm in schema.coupled_moves:
            print(f"  (q[{cm.coord_a}] {cm.delta_a:+d}, q[{cm.coord_b}] {cm.delta_b:+d})  [{cm.reason}]")
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    prog = parse_bean_file(args.bean_file)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parse optional schedule overrides `key=val,key2=val2`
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

    # Determine execution target(s)
    exec_targets = [t for t in targets if t in ("cuda", "cpu")]
    if not exec_targets:
        exec_targets = ["cuda"]

    manifest = {"program": prog.name, "outputs": {}}

    for et in exec_targets:
        schema = derive_schedule_schema(prog, target=et)
        q = schema.default_vector()
        if overrides:
            cur = schema.unpack(q)
            for k, v in overrides.items():
                if k in cur:
                    cur[k] = v
            q = schema.pack(cur)
        sir = lower_to_schedule_ir(prog, schema, q)

        if et == "cuda":
            cu_path = out_dir / f"{prog.name}_cuda.cu"
            cu_src = emit_cuda(sir, f"bean_{prog.name}_cuda")
            cu_path.write_text(cu_src, encoding="utf-8")
            manifest["outputs"]["cuda"] = {
                "path": str(cu_path),
                "kernel": f"bean_{prog.name}_cuda",
                "q": q,
                "sched": sir.sched,
                "smem_bytes": sir.smem_bytes,
            }
            print(f"[beanc] wrote CUDA kernel: {cu_path}  ({schema.summary(q)})")

        if et == "cpu":
            cpp_path = out_dir / f"{prog.name}_cpu.cpp"
            cpp_src = emit_cpu(sir, f"bean_{prog.name}_cpu")
            cpp_path.write_text(cpp_src, encoding="utf-8")
            manifest["outputs"]["cpu"] = {
                "path": str(cpp_path),
                "symbol": f"bean_{prog.name}_cpu",
                "q": q,
                "sched": sir.sched,
            }
            print(f"[beanc] wrote CPU kernel:  {cpp_path}  ({schema.summary(q)})")

        if "lean" in targets:
            mod_name = f"BeanCert_{prog.name}_{et}"
            lean_path = out_dir / f"{mod_name}.lean"
            lean_src = emit_lean(sir, mod_name)
            lean_path.write_text(lean_src, encoding="utf-8")
            manifest["outputs"][f"lean_{et}"] = {"path": str(lean_path), "module": mod_name}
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
    ap = argparse.ArgumentParser(prog="beanc", description="Bean Simultaneous Lean4+CUDA+CPU Compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_sc = sub.add_parser("schema", help="Inspect dynamically derived ScheduleSchema (no frozen genome)")
    sp_sc.add_argument("bean_file")
    sp_sc.add_argument("--target", choices=["cuda", "cpu"], default="cuda")
    sp_sc.set_defaults(func=cmd_schema)

    sp_co = sub.add_parser("compile", help="Compile .bean simultaneously to Lean 4, CUDA, and/or CPU")
    sp_co.add_argument("bean_file")
    sp_co.add_argument("--targets", default="lean,cuda,cpu")
    sp_co.add_argument("--sched", default="", help="Optional schedule overrides, e.g. p0.block_size=128,f0.math_mode=fast")
    sp_co.add_argument("--out-dir", default="out")
    sp_co.add_argument("--check-lean", action="store_true", help="Run unmodified Lean 4 on generated certificates")
    sp_co.set_defaults(func=cmd_compile)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
