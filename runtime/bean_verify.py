#!/usr/bin/env python3
"""100% Generic Bean Verifier — Uses the FP64 AST Interpreter as the Reference Oracle.

Explicitly separates TWO distinct verification roles with ZERO operator-specific logic:
  1. `verify_compiler_lowering(bean_path, ...)`:
     Compiler self-consistency check — verifies that Lean 4, CUDA, and CPU faithfully
     implement `bean_path`'s OWN AST. Appropriate for compiler testing.
  2. `verify_against_spec(candidate_path, frozen_spec_tp, ...)`:
     Independent task-oracle verification — verifies a candidate `.bean`/`.gbean`
     against a mandatory, immutable `frozen_spec_tp` across EVERY output tensor, with
     numerical-domain totality via `interpret_bean_safe()` and finite fitness penalties.
     Required for evolutionary campaigns so AST/gene mutations cannot game the oracle.
"""

from __future__ import annotations
import array
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bean_ast import BeanCompileError, parse_bean_file
from bean_gbean import parse_gbean_file
from bean_typecheck import TypedProgram, check_signature_match, typecheck_program
from bean_interp import (
    IntDomain, f32_to_bf16_u16, f32_to_f16_u16, f32_to_f8e4m3_u8, f32_to_f8e5m2_u8,
    generate_inputs, interpret_bean_safe, quantize_i8_int, quantize_u8_int, tensor_size,
)
from bean_hw import detect_gpu_hardware, validate_wave_size_compat


def _eval_grid_expr(expr: str, dims: Dict[str, int]) -> int:
    return int(eval(expr, {"__builtins__": {}}, dims))


def write_bin_f32(path: Path, vals: List[float]) -> None:
    a = array.array("f", vals)
    path.write_bytes(a.tobytes())


def write_bin_i32(path: Path, vals: List[int]) -> None:
    a = array.array("i", vals)
    path.write_bytes(a.tobytes())


def write_bin_f16(path: Path, vals: List[float]) -> None:
    a = array.array("H", (f32_to_f16_u16(v) for v in vals))
    path.write_bytes(a.tobytes())


def write_bin_bf16(path: Path, vals: List[float]) -> None:
    a = array.array("H", (f32_to_bf16_u16(v) for v in vals))
    path.write_bytes(a.tobytes())


def write_bin_f8e4m3(path: Path, vals: List[float]) -> None:
    path.write_bytes(bytes(f32_to_f8e4m3_u8(v) for v in vals))


def write_bin_f8e5m2(path: Path, vals: List[float]) -> None:
    path.write_bytes(bytes(f32_to_f8e5m2_u8(v) for v in vals))


def write_bin_i8(path: Path, vals: List[int]) -> None:
    a = array.array("b", (quantize_i8_int(v) for v in vals))
    path.write_bytes(a.tobytes())


def write_bin_u8(path: Path, vals: List[int]) -> None:
    path.write_bytes(bytes(int(v) & 0xFF for v in vals))


def _per_output_max_err(
    cand_outs: Dict[str, List[float]], spec_outs: Dict[str, List[float]]
) -> Dict[str, float]:
    errs: Dict[str, float] = {}
    for name, svals in spec_outs.items():
        cvals = cand_outs[name]
        errs[name] = max((abs(a - b) for a, b in zip(cvals, svals)), default=0.0)
    return errs


def _verify_core(
    candidate_path: str,
    oracle_tp: Optional[TypedProgram],
    dim_cases: List[Tuple[str, Dict[str, int], bool]],
    targets: Tuple[str, ...] = ("cuda", "cpu"),
    tol: float = 1e-3,
    sched: str = "",
    check_lean: bool = True,
    out_dir: Optional[Path] = None,
    require_independent_spec: bool = False,
    input_domains: Optional[Dict[str, IntDomain]] = None,
    verify_mode: str = "standard",
    fp_contract: str = "auto",
    hw_contract: str = "auto",
) -> Dict[str, Any]:
    if verify_mode not in ("standard", "strict_v1"):
        raise ValueError(f"Unsupported verify_mode {verify_mode!r}; expected 'standard' or 'strict_v1'")
    if require_independent_spec and not isinstance(oracle_tp, TypedProgram):
        raise TypeError("verify_against_spec requires an explicit immutable TypedProgram as frozen_spec_tp")
    if not dim_cases:
        raise BeanCompileError("Verification requires at least one non-empty dimension case")
    for label, dims, _spike in dim_cases:
        if not dims or any(int(v) <= 0 for v in dims.values()):
            raise BeanCompileError(f"Verification case {label!r} must have positive dimensions, got {dims}")
    if not targets:
        raise BeanCompileError("Hardware verification requires at least one target ('cuda', 'rocm', or 'cpu')")
    for t in targets:
        if t not in ("cuda", "rocm", "cpu"):
            raise BeanCompileError(f"Unsupported hardware verification target {t!r}")

    # Parse and typecheck candidate first (catches syntax/dimension/index errors cleanly)
    try:
        prog = (
            parse_gbean_file(candidate_path).program
            if str(candidate_path).endswith(".gbean")
            else parse_bean_file(candidate_path)
        )
        cand_tp = typecheck_program(prog)
    except BeanCompileError as err:
        return {
            "passed": False,
            "status": "COMPILE_OR_LEAN_FAIL",
            "stage": "typecheck",
            "detail": str(err),
            "fitness_penalty": 1e7,
        }

    spec_tp = oracle_tp if oracle_tp is not None else cand_tp
    if require_independent_spec:
        sig_err = check_signature_match(cand_tp, spec_tp)
        if sig_err is not None:
            return {
                "passed": False,
                "status": "SIGNATURE_MISMATCH",
                "program": prog.name,
                "detail": sig_err,
                "fitness_penalty": 1e7,
            }

    # Check numerical totality of candidate AST and compute independent spec oracle outputs
    case_inputs: List[Tuple[str, Dict[str, int], Dict[str, Any], Dict[str, List[float]], Dict[str, float]]] = []
    worst_ast_per_out: Dict[str, float] = {p.name: 0.0 for p in spec_tp.program.outputs}
    for idx, (label, dims, spike) in enumerate(dim_cases):
        inputs = generate_inputs(
            spec_tp,
            dims,
            seed=101 + idx * 97,
            spike=spike,
            input_domains=input_domains,
            require_int_domains=require_independent_spec,
        )

        spec_outcome = interpret_bean_safe(spec_tp, inputs, dims)
        if not spec_outcome.ok:
            return {
                "passed": False,
                "status": "DOMAIN_VIOLATION",
                "program": prog.name,
                "case": label,
                "domain_fault": spec_outcome.domain_fault,
                "detail": f"Oracle/spec domain violation: {spec_outcome.detail}",
                "fitness_penalty": spec_outcome.fitness_penalty,
            }

        cand_outcome = spec_outcome if (spec_tp is cand_tp) else interpret_bean_safe(cand_tp, inputs, dims)
        if not cand_outcome.ok:
            return {
                "passed": False,
                "status": "DOMAIN_VIOLATION",
                "program": prog.name,
                "case": label,
                "domain_fault": cand_outcome.domain_fault,
                "detail": f"Candidate numerical domain violation: {cand_outcome.detail}",
                "fitness_penalty": cand_outcome.fitness_penalty,
            }

        per_out = _per_output_max_err(cand_outcome.outputs, spec_outcome.outputs)
        for k, v in per_out.items():
            if v > worst_ast_per_out[k]:
                worst_ast_per_out[k] = v
        case_inputs.append((label, dims, inputs, spec_outcome.outputs, per_out))

    tmp_ctx = None
    if out_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="bean_verify_")
        work = Path(tmp_ctx.name)
    else:
        work = out_dir
        work.mkdir(parents=True, exist_ok=True)

    try:
        cmd = [
            sys.executable, str(ROOT / "src" / "beanc.py"), "compile", str(candidate_path),
            "--targets", ",".join(("lean",) + targets) if check_lean else ",".join(targets),
            "--out-dir", str(work),
        ]
        if sched:
            cmd.extend(["--sched", sched])
        if check_lean:
            cmd.append("--check-lean")
        if verify_mode == "strict_v1":
            cmd.extend(["--verify-strict", "--fp-contract", fp_contract, "--hw-contract", hw_contract])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return {
                "passed": False,
                "status": "COMPILE_OR_LEAN_FAIL",
                "stage": "compile_or_lean",
                "program": prog.name,
                "stdout": res.stdout,
                "stderr": res.stderr,
                "fitness_penalty": 1e7,
            }

        manifest = json.loads((work / f"{prog.name}_manifest.json").read_text(encoding="utf-8"))
        results: Dict[str, Any] = {
            "passed": True,
            "status": "PASS",
            "program": prog.name,
            "independent_spec": require_independent_spec,
            "ast_per_output_err": worst_ast_per_out,
            "max_abs_err": 0.0,
            "fitness_penalty": 0.0,
            "cases": {},
        }
        worst_hw_err = 0.0
        fail_reason: Optional[str] = None

        for label, dims, inputs, ref_outs, _per_out in case_inputs:
            in_files: Dict[str, Path] = {}
            for p in prog.inputs:
                if p.shape:
                    fpath = work / f"in_{label}_{p.name}.bin"
                    if p.dtype == "i32":
                        write_bin_i32(fpath, inputs[p.name])
                    elif p.dtype == "f16":
                        write_bin_f16(fpath, inputs[p.name])
                    elif p.dtype == "bf16":
                        write_bin_bf16(fpath, inputs[p.name])
                    elif p.dtype == "f8e4m3":
                        write_bin_f8e4m3(fpath, inputs[p.name])
                    elif p.dtype == "f8e5m2":
                        write_bin_f8e5m2(fpath, inputs[p.name])
                    elif p.dtype == "i8":
                        write_bin_i8(fpath, inputs[p.name])
                    elif p.dtype in ("u8", "i4x2"):
                        write_bin_u8(fpath, inputs[p.name])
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
                atomic_outs = set(tmeta.get("atomic_outputs", []))
                if tgt in ("cuda", "rocm"):
                    hw = detect_gpu_hardware(tgt, root=ROOT)
                    runner_bin = ROOT / "build" / ("bean_run_cuda" if tgt == "cuda" else "bean_run_rocm")
                    if not hw.available or not runner_bin.exists():
                        reason_detail = (
                            f"{tgt.upper()} hardware/runner unavailable: {hw.detail}"
                            + ("" if runner_bin.exists() else f" (missing {runner_bin})")
                        )
                        rep = {"passed": False, "reason": "HARDWARE_UNAVAILABLE", "detail": reason_detail}
                        case_res[tgt] = rep
                        results["passed"] = False
                        if fail_reason is None:
                            fail_reason = "HARDWARE_UNAVAILABLE"
                            results["detail"] = reason_detail
                        continue
                    ws = int(tmeta.get("wave_size", 32))
                    ws_err = validate_wave_size_compat(tgt, ws, hw.supported_wave_sizes)
                    if ws_err is not None:
                        rep = {"passed": False, "reason": "UNSUPPORTED_WAVE_SIZE", "detail": ws_err}
                        case_res[tgt] = rep
                        results["passed"] = False
                        if fail_reason is None:
                            fail_reason = "UNSUPPORTED_WAVE_SIZE"
                            results["detail"] = ws_err
                        continue
                    gx, gy, gz = [_eval_grid_expr(e, dims) for e in tmeta["grid_expr"]]
                    bx, by, bz = tmeta["block_dims"]
                    src_flag = "--cu" if tgt == "cuda" else "--hip"
                    rcmd = [
                        str(runner_bin),
                        src_flag, tmeta["path"],
                        "--kernel", tmeta["kernel"],
                        "--grid", f"{gx},{gy},{gz}",
                        "--block", f"{bx},{by},{bz}",
                        "--smem", str(tmeta["smem_bytes"]),
                        "--tol", str(tol),
                        "--atomic", "0",
                    ]
                else:
                    rcmd = [
                        str(ROOT / "build" / "bean_run_cpu"),
                        "--cpp", tmeta["path"],
                        "--sym", tmeta["symbol"],
                        "--tol", str(tol),
                        "--atomic", "0",
                    ]
                for p in prog.inputs:
                    if not p.shape:
                        if p.dtype == "i32":
                            rcmd.extend(["--in-scalar-i32", str(int(inputs[p.name]))])
                        else:
                            rcmd.extend(["--in-scalar-f32", repr(float(inputs[p.name]))])
                    elif p.dtype in ("i32", "f16", "bf16", "f8e4m3", "f8e5m2", "i8", "u8", "i4x2"):
                        rcmd.extend([f"--in-{p.dtype}", str(in_files[p.name])])
                    else:
                        rcmd.extend(["--in-f32", str(in_files[p.name])])
                for p in prog.outputs:
                    cnt = tensor_size(p.shape, dims)
                    if p.name in atomic_outs:
                        rcmd.extend(["--out-f32-atomic", f"{cnt}:{ref_files[p.name]}"])
                    elif p.dtype in ("f16", "bf16", "f8e4m3", "f8e5m2", "i8", "u8", "i4x2", "i32"):
                        rcmd.extend([f"--out-{p.dtype}", f"{cnt}:{ref_files[p.name]}"])
                    else:
                        rcmd.extend(["--out-f32", f"{cnt}:{ref_files[p.name]}"])
                for d in cand_tp.dims:
                    rcmd.extend(["--dim", str(dims[d])])

                r = subprocess.run(rcmd, capture_output=True, text=True)
                line = (r.stdout.strip().splitlines() or ["{}"])[-1]
                rep = json.loads(line)
                case_res[tgt] = rep
                if "max_abs_err" in rep and math.isfinite(float(rep["max_abs_err"])):
                    worst_hw_err = max(worst_hw_err, float(rep["max_abs_err"]))
                if not rep.get("passed"):
                    results["passed"] = False
                    if fail_reason is None:
                        fail_reason = str(rep.get("reason", "HARDWARE_GATE_FAIL"))
            results["cases"][label] = case_res

        results["max_abs_err"] = worst_hw_err
        if not results["passed"]:
            if fail_reason == "ERR_EXCEEDS_TOL":
                results["status"] = "SPEC_MISMATCH" if require_independent_spec else "LOWERING_MISMATCH"
                results["fitness_penalty"] = 1e4 + min(worst_hw_err, 1e6)
            elif fail_reason == "NAN_OR_UNWRITTEN":
                results["status"] = "DOMAIN_VIOLATION"
                results["domain_fault"] = "nonfinite_output"
                results["fitness_penalty"] = 1e6
            elif fail_reason == "HARDWARE_UNAVAILABLE":
                results["status"] = "HARDWARE_UNAVAILABLE"
                results["fitness_penalty"] = 1e5
            elif fail_reason == "UNSUPPORTED_WAVE_SIZE":
                results["status"] = "UNSUPPORTED_WAVE_SIZE"
                results["fitness_penalty"] = 1e5
            else:
                results["status"] = "HARDWARE_GATE_FAIL"
                results["detail"] = fail_reason or "hardware gate failed"
                results["fitness_penalty"] = 1e5
        return results
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def verify_compiler_lowering(
    bean_path: str,
    dim_cases: List[Tuple[str, Dict[str, int], bool]],
    targets: Tuple[str, ...] = ("cuda", "cpu"),
    tol: float = 1e-3,
    sched: str = "",
    check_lean: bool = True,
    out_dir: Optional[Path] = None,
    input_domains: Optional[Dict[str, IntDomain]] = None,
    verify_mode: str = "standard",
    fp_contract: str = "auto",
    hw_contract: str = "auto",
) -> Dict[str, Any]:
    """Verify that the Bean compiler faithfully lowers `bean_path` to Lean 4, CUDA, and CPU.

    NOTE: Compares compiled binaries against `bean_path`'s OWN AST oracle (self-consistency).
    For evolutionary fitness verification against a fixed task, use `verify_against_spec()`
    or `CompilationCampaign.evaluate_candidate()` instead.
    """
    return _verify_core(
        candidate_path=bean_path,
        oracle_tp=None,
        dim_cases=dim_cases,
        targets=targets,
        tol=tol,
        sched=sched,
        check_lean=check_lean,
        out_dir=out_dir,
        require_independent_spec=False,
        input_domains=input_domains,
        verify_mode=verify_mode,
        fp_contract=fp_contract,
        hw_contract=hw_contract,
    )


def verify_against_spec(
    candidate_path: str,
    frozen_spec_tp: TypedProgram,
    dim_cases: List[Tuple[str, Dict[str, int], bool]],
    targets: Tuple[str, ...] = ("cuda", "cpu"),
    tol: float = 1e-3,
    sched: str = "",
    check_lean: bool = True,
    out_dir: Optional[Path] = None,
    input_domains: Optional[Dict[str, IntDomain]] = None,
    verify_mode: str = "standard",
    fp_contract: str = "auto",
    hw_contract: str = "auto",
) -> Dict[str, Any]:
    """Verify ANY candidate `.bean`/`.gbean` against an explicit, immutable `frozen_spec_tp`.

    Never falls back to the candidate's own AST: checks signature compatibility, explicit
    integer-tensor domains, numerical domain totality across all inputs, and every output
    tensor of the compiled binaries against `frozen_spec_tp`'s independent FP64 AST oracle.
    """
    return _verify_core(
        candidate_path=candidate_path,
        oracle_tp=frozen_spec_tp,
        dim_cases=dim_cases,
        targets=targets,
        tol=tol,
        sched=sched,
        check_lean=check_lean,
        out_dir=out_dir,
        require_independent_spec=True,
        input_domains=input_domains,
        verify_mode=verify_mode,
        fp_contract=fp_contract,
        hw_contract=hw_contract,
    )


def verify_compiled_program(
    bean_path: str,
    dim_cases: List[Tuple[str, Dict[str, int], bool]],
    targets: Tuple[str, ...] = ("cuda", "cpu"),
    tol: float = 1e-3,
    sched: str = "",
    check_lean: bool = True,
    ref_override_tp: Optional[TypedProgram] = None,
    out_dir: Optional[Path] = None,
    input_domains: Optional[Dict[str, IntDomain]] = None,
) -> Dict[str, Any]:
    """Compatibility wrapper: dispatches to `verify_against_spec` or `verify_compiler_lowering`."""
    if ref_override_tp is not None:
        return verify_against_spec(
            candidate_path=bean_path,
            frozen_spec_tp=ref_override_tp,
            dim_cases=dim_cases,
            targets=targets,
            tol=tol,
            sched=sched,
            check_lean=check_lean,
            out_dir=out_dir,
            input_domains=input_domains,
        )
    return verify_compiler_lowering(
        bean_path=bean_path,
        dim_cases=dim_cases,
        targets=targets,
        tol=tol,
        sched=sched,
        check_lean=check_lean,
        out_dir=out_dir,
        input_domains=input_domains,
    )


def benchmark_program(
    bean_path: str,
    dims: Dict[str, int],
    target: str,
    iters: int = 11,
    sched: str = "",
    scalar_inputs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run L2/LLC-flushed timing on large shapes using the generic runner (`cuda`, `rocm`, or `cpu`)."""
    if target not in ("cuda", "rocm", "cpu"):
        raise BeanCompileError(f"Unsupported benchmark target {target!r} (expected 'cuda', 'rocm', or 'cpu')")
    if target in ("cuda", "rocm"):
        hw = detect_gpu_hardware(target, root=ROOT)
        runner_bin = ROOT / "build" / ("bean_run_cuda" if target == "cuda" else "bean_run_rocm")
        if not hw.available or not runner_bin.exists():
            raise BeanCompileError(
                f"Cannot benchmark on {target.upper()}: {hw.detail}"
                + ("" if runner_bin.exists() else f" (missing {runner_bin}; build with `make runtime{'_rocm' if target == 'rocm' else ''}`)")
            )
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

        if target in ("cuda", "rocm"):
            hw = detect_gpu_hardware(target, root=ROOT)
            ws = int(tmeta.get("wave_size", 32))
            ws_err = validate_wave_size_compat(target, ws, hw.supported_wave_sizes)
            if ws_err is not None:
                raise BeanCompileError(ws_err)

        in_files: Dict[str, Path] = {}
        for p in prog.inputs:
            if p.shape:
                sz = tensor_size(p.shape, dims)
                fpath = work / f"in_{p.name}.bin"
                if p.dtype == "i32":
                    write_bin_i32(fpath, [7] * sz)
                elif p.dtype == "f16":
                    write_bin_f16(fpath, [0.05] * sz)
                elif p.dtype == "bf16":
                    write_bin_bf16(fpath, [0.05] * sz)
                else:
                    write_bin_f32(fpath, [0.05] * sz)
                in_files[p.name] = fpath

        if target in ("cuda", "rocm"):
            gx, gy, gz = [_eval_grid_expr(e, dims) for e in tmeta["grid_expr"]]
            bx, by, bz = tmeta["block_dims"]
            runner_bin = ROOT / "build" / ("bean_run_cuda" if target == "cuda" else "bean_run_rocm")
            src_flag = "--cu" if target == "cuda" else "--hip"
            rcmd = [
                str(runner_bin),
                src_flag, tmeta["path"], "--kernel", tmeta["kernel"],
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
        sc_in = scalar_inputs or {}
        for p in prog.inputs:
            if not p.shape:
                if p.dtype == "i32":
                    rcmd.extend(["--in-scalar-i32", str(int(sc_in.get(p.name, 1)))])
                else:
                    rcmd.extend(["--in-scalar-f32", repr(float(sc_in.get(p.name, 1e-5)))])
            elif p.dtype == "i32":
                rcmd.extend(["--in-i32", str(in_files[p.name])])
            elif p.dtype == "f16":
                rcmd.extend(["--in-f16", str(in_files[p.name])])
            elif p.dtype == "bf16":
                rcmd.extend(["--in-bf16", str(in_files[p.name])])
            else:
                rcmd.extend(["--in-f32", str(in_files[p.name])])
        for p in prog.outputs:
            cnt = tensor_size(p.shape, dims)
            if p.dtype == "f16":
                rcmd.extend(["--out-f16", f"{cnt}:-"])
            elif p.dtype == "bf16":
                rcmd.extend(["--out-bf16", f"{cnt}:-"])
            else:
                rcmd.extend(["--out-f32", f"{cnt}:-"])
        for d in tp.dims:
            rcmd.extend(["--dim", str(dims[d])])

        r = subprocess.run(rcmd, capture_output=True, text=True)
        line = (r.stdout.strip().splitlines() or ["{}"])[-1]
        return json.loads(line)
