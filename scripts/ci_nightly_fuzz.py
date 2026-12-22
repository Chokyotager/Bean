#!/usr/bin/env python3
"""Nightly BeanFuzz & MegaFuzz Evolutionary + Adversarial Falsification Campaign.

Runs on CPU GitHub Actions runners (nightly schedule + manual dispatch):
  1. Multi-seed `BeanFuzzEngine` evolutionary campaign + blind historical defect
     rediscovery (`run_historical_defect_rediscovery`),
  2. Multi-seed `MegaFuzzEngine` Lean 4 `MegaSound` campaign (all 12 families,
     composed mutations, no-op equivalence probes),
  3. Real-emitted-CUDA & joint certificate adversarial suite
     (`run_real_cuda_mega_adversarial_suite`) on the 32-layer Llama-3 8B megakernel.

Fails closed on ANY false acceptance, soundness counterexample, baseline rejection,
watchdog timeout, or infrastructure error. Writes `nightly_fuzz_report.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from bean_fuzz import (
    BeanFuzzEngine,
    run_historical_defect_rediscovery,
    run_mega_fuzz_campaign,
    run_real_cuda_mega_adversarial_suite,
)
from bean_sched import MegaEnvelope
from mega_llama_decode import build_llama_decode_megagraph


def main() -> int:
    t0 = time.perf_counter()
    summary: Dict[str, Any] = {
        "beanfuzz_campaigns": [],
        "historical_defect_rediscovery": None,
        "megafuzz_lean_campaigns": [],
        "real_cuda_llama3_8b_adversarial": None,
    }
    failures: list[str] = []

    # 1. Multi-seed BeanFuzz evolutionary campaign (CPU + Lean strict_v1)
    for seed in (2026, 4242):
        print(f"[Nightly] Running BeanFuzz evolutionary campaign (seed={seed})...")
        rep = BeanFuzzEngine(seed=seed).run_campaign(
            mode="ci", budget=24, strict_budget=8, run_native_exec=False
        )
        m = rep.metrics.to_dict()
        summary["beanfuzz_campaigns"].append({"seed": seed, "metrics": m})
        print(
            f"  seed={seed}: evals={m['total_evaluations']} "
            f"false_accept={m['verifier_false_acceptances']} ce={m['soundness_counterexamples']}"
        )
        if m["verifier_false_acceptances"] != 0 or m["soundness_counterexamples"] != 0:
            failures.append(f"BeanFuzz seed={seed} found soundness counterexample / false acceptance!")

    # 2. Blind historical defect rediscovery (3/3 CPU defects on CPU runner; 4/4 when CUDA GPU available)
    print("[Nightly] Running blind historical defect rediscovery...")
    import shutil
    has_cuda_exec = False
    try:
        import torch
        has_cuda_exec = bool(shutil.which("nvcc") and torch.cuda.is_available())
    except Exception:
        has_cuda_exec = False
    req_defects = (
        ("defect_1_lossy_ratlit", "defect_2_dropped_loop_stride", "defect_3_dropped_vec_lane_id", "defect_4_dropped_sub_order")
        if has_cuda_exec
        else ("defect_1_lossy_ratlit", "defect_2_dropped_loop_stride", "defect_4_dropped_sub_order")
    )
    hist = run_historical_defect_rediscovery(seed=2026, max_steps_per_defect=24)
    summary["historical_defect_rediscovery"] = {
        "has_cuda_exec": has_cuda_exec,
        "required_defects": list(req_defects),
        "total_defects": hist.get("total_defects"),
        "rediscovered_count": hist.get("rediscovered_count"),
        "all_rediscovered": hist.get("all_rediscovered"),
        "production_strict_v1_false_acceptances": hist.get("production_strict_v1_false_acceptances"),
    }
    missing_req = [d for d in req_defects if not hist.get("defects", {}).get(d, {}).get("rediscovered", False)]
    if missing_req or hist.get("production_strict_v1_false_acceptances", 1) != 0:
        failures.append(f"Historical defect rediscovery failed (missing={missing_req}): {summary['historical_defect_rediscovery']}")
    else:
        print(
            f"  [PASS] Historical defects rediscovered: "
            f"{hist.get('rediscovered_count')}/{hist.get('total_defects')} "
            f"(required={len(req_defects)}/{len(req_defects)}, 0 prod false acceptances)"
        )

    # 3. Multi-seed MegaFuzz Lean 4 campaigns (all 12 families + composed + no-op probes)
    for seed in (2026, 9001):
        print(f"[Nightly] Running MegaFuzz Lean 4 campaign (seed={seed}, budget=32)...")
        mrep = run_mega_fuzz_campaign(
            seed=seed,
            budget=32,
            timeout_s_per_case=60.0,
            use_lean=True,
            include_composed=True,
            include_noop_probes=True,
            include_cuda_src=True,
            max_workers=4,
        )
        summary["megafuzz_lean_campaigns"].append({
            "seed": seed,
            "total_cases": mrep.total_cases,
            "baseline_accepted": mrep.baseline_accepted,
            "baseline_rejected": mrep.baseline_rejected,
            "verified_rejected": mrep.verified_rejected,
            "soundness_counterexamples": mrep.soundness_counterexamples,
            "unknown_equivalence": mrep.unknown_equivalence,
            "watchdog_timeouts": mrep.watchdog_timeouts,
            "infra_errors": mrep.infra_errors,
            "kill_rate": mrep.kill_rate,
        })
        print(
            f"  seed={seed}: kill_rate={mrep.kill_rate:.3f} ver_rej={mrep.verified_rejected} "
            f"ce={mrep.soundness_counterexamples} to={mrep.watchdog_timeouts} infra={mrep.infra_errors}"
        )
        if (
            mrep.soundness_counterexamples != 0
            or mrep.baseline_rejected != 0
            or mrep.watchdog_timeouts != 0
            or mrep.infra_errors != 0
            or mrep.kill_rate < 1.0
        ):
            failures.append(f"MegaFuzz Lean seed={seed} failed gate: {summary['megafuzz_lean_campaigns'][-1]}")

    # 4. Real emitted CUDA + joint certificate adversarial suite on 32-layer Llama-3 8B!
    print("[Nightly] Running real-CUDA & joint certificate adversarial suite on 32-layer Llama-3 8B...")
    env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)
    dims_8b = dict(
        B=1, D=4096, NKV=1024, HQ=32, HKV=8, HD=128, I=14336,
        MAX_S=2048, POS=17, SEQ_LEN=18, NUM_LAYERS=32,
    )
    g8b = build_llama_decode_megagraph(num_layers=32, dtype="bf16", use_layer_loop=True)
    real_suite = run_real_cuda_mega_adversarial_suite(g8b, dims_8b, env, num_ctas=32, timeout_s=120.0)
    summary["real_cuda_llama3_8b_adversarial"] = real_suite
    print(
        f"  Llama-3 8B real-CUDA adversarial: baseline={real_suite['baseline_accepted']} "
        f"kills={real_suite['verified_rejected']}/{real_suite['total_mutations']} "
        f"ce={real_suite['soundness_counterexamples']} to={real_suite['watchdog_timeouts']} infra={real_suite['infra_errors']}"
    )
    if (
        not real_suite["baseline_accepted"]
        or real_suite["soundness_counterexamples"] != 0
        or real_suite["watchdog_timeouts"] != 0
        or real_suite["infra_errors"] != 0
        or real_suite["kill_rate"] < 1.0
    ):
        failures.append(f"Llama-3 8B real-CUDA adversarial suite failed: {real_suite}")

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    summary["passed"] = (len(failures) == 0)
    summary["failures"] = failures

    out_path = ROOT / "nightly_fuzz_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} in {summary['elapsed_s']}s (passed={summary['passed']}).")
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
