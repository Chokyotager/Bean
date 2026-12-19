#!/usr/bin/env python3
"""100% Generic Bean Verifier — Uses the FP64 AST Interpreter as the Reference Oracle.

Works for ANY `.bean` or `.gbean` program with ZERO operator-specific logic:
  1. Compiles to Lean 4 (checked), CUDA, and CPU via `beanc.py`.
  2. Generates aligned, non-divisible, and bimodal cross-tile-spike input tensors.
  3. Runs `interpret_bean()` (FP64 AST oracle) to produce ground-truth outputs.
  4. Runs generic `bean_run_cuda` and `bean_run_cpu` and checks every numerical & safety gate.
"""

from __future__ import annotations
import array
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bean_ast import BeanProgram, parse_bean_file
from bean_gbean import parse_gbean_file
from bean_typecheck import TypedProgram, typecheck_program
from bean_interp import interpret_bean


def _eval_grid_expr(expr: str, dims: Dict[str, int]) -> int:
    return int(eval(expr, {"__builtins__": {}}, dims))


def _tensor_size(shape: List[str], dims: Dict[str, int]) -> int:
    sz = 1
    for s in shape:
        sz *= int(s) if s.isdigit() else dims[s]
    return sz


def generate_inputs(tp: TypedProgram, dims: Dict[str, int], seed: int, spike: bool = False) -> Dict[str, Any]:
    rng = random.Random(seed)
    inputs: Dict[str, Any] = {}
    for p in tp.program.inputs:
        if not p.shape:
            # Positive scalar (e.g. eps / inv_temp / scale)
            inputs[p.name] = 1e-5 if "eps" in p.name else 0.75
            continue
        sz = _tensor_size(p.shape, dims)
        if p.dtype == "i32":
            # Choose valid index in [0, bound) using the largest non-batch dim symbol
            non_first = [dims[d] for d in tp.dims if d not in p.shape]
            vmax = non_first[0] if non_first else 16
            inputs[p.name] = [rng.randrange(vmax) for _ in range(sz)]
        else:
            scale = 0.25 if tp.contracts else 1.0
            vals = [rng.gauss(0.0, scale) for _ in range(sz)]
            if spike and sz > 0:
                stride = dims[p.shape[-1]] if not p.shape[-1].isdigit() else int(p.shape[-1])
                rows = sz // max(stride, 1)
                for r in range(rows):
                    vals[r * stride + ((r * 29 + 13) % stride)] = (12.0 if (r & 1) else -12.0) * scale
            inputs[p.name] = vals
    return inputs


def write_bin_f32(path: Path, vals: List[float]) -> None:
    a = array.array("f", vals)
    path.write_bytes(a.tobytes())


def write_bin_i32(path: Path, vals: List[int]) -> None:
    a = array.array("i", vals)
    path.write_bytes(a.tobytes())


def verify_compiled_program(
    bean_path: str,
    dim_cases: List[Tuple[str, Dict[str, int], bool]],
    targets: Tuple[str, ...] = ("cuda", "cpu"),
    tol: float = 1e-3,
    sched: str = "",
    check_lean: bool = True,
    ref_override_tp: Optional[TypedProgram] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile and verify ANY .bean/.gbean program against the FP64 AST oracle."""
    tmp_ctx = None
    if out_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="bean_verify_")
        work = Path(tmp_ctx.name)
    else:
        work = out_dir
        work.mkdir(parents=True, exist_ok=True)

    try:
        cmd = [
            sys.executable, str(ROOT / "src" / "beanc.py"), "compile", str(bean_path),
            "--targets", ",".join(("lean",) + targets) if check_lean else ",".join(targets),
            "--out-dir", str(work),
        ]
        if sched:
            cmd.extend(["--sched", sched])
        if check_lean:
            cmd.append("--check-lean")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return {"passed": False, "stage": "compile_or_lean", "stdout": res.stdout, "stderr": res.stderr}

        prog = parse_gbean_file(bean_path).program if bean_path.endswith(".gbean") else parse_bean_file(bean_path)
        tp = typecheck_program(prog)
        oracle_tp = ref_override_tp if ref_override_tp is not None else tp
        manifest = json.loads((work / f"{prog.name}_manifest.json").read_text(encoding="utf-8"))

        results: Dict[str, Any] = {"passed": True, "program": prog.name, "cases": {}}
        for idx, (label, dims, spike) in enumerate(dim_cases):
            inputs = generate_inputs(tp, dims, seed=101 + idx * 97, spike=spike)
            ref_outs = interpret_bean(oracle_tp, inputs, dims)

            # Write inputs & reference binaries
            in_files: Dict[str, Path] = {}
            for p in prog.inputs:
                if p.shape:
                    fpath = work / f"in_{label}_{p.name}.bin"
                    if p.dtype == "i32":
                        write_bin_i32(fpath, inputs[p.name])
                    else:
                        write_bin_f32(fpath, inputs[p.name])
                    in_files[p.name] = fpath
            ref_files: Dict[str, Path] = {}
            for p in prog.outputs:
                fpath = work / f"ref_{label}_{p.name}.bin"
                write_bin_f32(fpath, ref_outs[p.name])
                ref_files[p.name] = fpath

            case_res: Dict[str, Any] = {}
            for tgt in targets:
                tmeta = manifest["targets"][tgt]
                if tgt == "cuda":
                    gx, gy, gz = [_eval_grid_expr(e, dims) for e in tmeta["grid_expr"]]
                    bx, by, bz = tmeta["block_dims"]
                    rcmd = [
                        str(ROOT / "build" / "bean_run_cuda"),
                        "--cu", tmeta["path"],
                        "--kernel", tmeta["kernel"],
                        "--grid", f"{gx},{gy},{gz}",
                        "--block", f"{bx},{by},{bz}",
                        "--smem", str(tmeta["smem_bytes"]),
                        "--tol", str(tol),
                        "--atomic", "1" if tmeta["uses_atomic"] else "0",
                    ]
                else:
                    rcmd = [
                        str(ROOT / "build" / "bean_run_cpu"),
                        "--cpp", tmeta["path"],
                        "--sym", tmeta["symbol"],
                        "--tol", str(tol),
                        "--atomic", "1" if tmeta["uses_atomic"] else "0",
                    ]
                for p in prog.inputs:
                    if not p.shape:
                        rcmd.extend(["--in-scalar-f32", repr(float(inputs[p.name]))])
                    elif p.dtype == "i32":
                        rcmd.extend(["--in-i32", str(in_files[p.name])])
                    else:
                        rcmd.extend(["--in-f32", str(in_files[p.name])])
                for p in prog.outputs:
                    cnt = _tensor_size(p.shape, dims)
                    rcmd.extend(["--out-f32", f"{cnt}:{ref_files[p.name]}"])
                for d in tp.dims:
                    rcmd.extend(["--dim", str(dims[d])])

                r = subprocess.run(rcmd, capture_output=True, text=True)
                line = (r.stdout.strip().splitlines() or ["{}"])[-1]
                rep = json.loads(line)
                case_res[tgt] = rep
                if not rep.get("passed"):
                    results["passed"] = False
            results["cases"][label] = case_res
        return results
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def benchmark_program(
    bean_path: str,
    dims: Dict[str, int],
    target: str,
    iters: int = 11,
    sched: str = "",
) -> Dict[str, Any]:
    """Run L2/LLC-flushed timing on large shapes using the generic runner."""
    with tempfile.TemporaryDirectory(prefix="bean_bench_") as td:
        work = Path(td)
        cmd = [
            sys.executable, str(ROOT / "src" / "beanc.py"), "compile", str(bean_path),
            "--targets", target, "--out-dir", str(work),
        ]
        if sched:
            cmd.extend(["--sched", sched])
        subprocess.run(cmd, check=True, capture_output=True, text=True)

        prog = parse_gbean_file(bean_path).program if bean_path.endswith(".gbean") else parse_bean_file(bean_path)
        tp = typecheck_program(prog)
        manifest = json.loads((work / f"{prog.name}_manifest.json").read_text(encoding="utf-8"))
        tmeta = manifest["targets"][target]

        in_files: Dict[str, Path] = {}
        for p in prog.inputs:
            if p.shape:
                sz = _tensor_size(p.shape, dims)
                fpath = work / f"in_{p.name}.bin"
                if p.dtype == "i32":
                    write_bin_i32(fpath, [7] * sz)
                else:
                    write_bin_f32(fpath, [0.05] * sz)
                in_files[p.name] = fpath

        if target == "cuda":
            gx, gy, gz = [_eval_grid_expr(e, dims) for e in tmeta["grid_expr"]]
            bx, by, bz = tmeta["block_dims"]
            rcmd = [
                str(ROOT / "build" / "bean_run_cuda"),
                "--cu", tmeta["path"], "--kernel", tmeta["kernel"],
                "--grid", f"{gx},{gy},{gz}", "--block", f"{bx},{by},{bz}",
                "--smem", str(tmeta["smem_bytes"]), "--iters", str(iters),
                "--atomic", "1" if tmeta["uses_atomic"] else "0",
            ]
        else:
            rcmd = [
                str(ROOT / "build" / "bean_run_cpu"),
                "--cpp", tmeta["path"], "--sym", tmeta["symbol"],
                "--iters", str(iters), "--atomic", "1" if tmeta["uses_atomic"] else "0",
            ]
        for p in prog.inputs:
            if not p.shape:
                rcmd.extend(["--in-scalar-f32", "1e-5"])
            elif p.dtype == "i32":
                rcmd.extend(["--in-i32", str(in_files[p.name])])
            else:
                rcmd.extend(["--in-f32", str(in_files[p.name])])
        for p in prog.outputs:
            rcmd.extend(["--out-f32", f"{_tensor_size(p.shape, dims)}:-"])
        for d in tp.dims:
            rcmd.extend(["--dim", str(dims[d])])

        r = subprocess.run(rcmd, capture_output=True, text=True)
        line = (r.stdout.strip().splitlines() or ["{}"])[-1]
        return json.loads(line)
