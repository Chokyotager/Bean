#!/usr/bin/env python3
"""Bean v0.6 Part 5 (Hardened P1-2) — Equal-Evaluation & Wall-Clock Budget Evolutionary Experiment:
Fixed-Vocabulary vs Static-Expanded vs Adaptive-Expanded (`AdaptiveVocabController`).

Evaluates across TWO genuinely distinct held-out task families (zero motif-specific hardcoding!):
  - Family A (Gated Smooth Activations): mined from SiLU training tasks -> evaluated on
    `heldout_bilin_silu`, `heldout_silu_of_sum_gated`, `heldout_swiglu_residual`
    (prior negative-transfer case), and `heldout_ood_gaussian_bump` (OOD control).
  - Family B (Quadratic Residual Polynomials): mined from `(x*x + x)` training tasks -> evaluated on
    `heldout_quad_mix` (`(X*X + X) * Y + Z`) and `heldout_quad_ood_tanh` (`tanh(X) - Y`, OOD control).

Tracks BOTH equal evaluation count (`budget_evals=800`) AND measured wall-clock time per condition
across 10 independent RNG seeds, reporting every win, tie, and loss honestly.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_vocab as vocab
from bean_gbean import format_bean
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program


FAMILY_A_TRAIN = [
    "bean ta1(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := (X[i] * sigmoid(X[i])) * Y[i] } }",
    "bean ta2(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := (X[i] * sigmoid(X[i])) + Y[i] } }",
    "bean ta3(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := (X[i] * sigmoid(X[i])) - (Y[i] * sigmoid(Y[i])) } }",
]

FAMILY_B_TRAIN = [
    "bean tb1(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := (X[i] * X[i] + X[i]) * Y[i] } }",
    "bean tb2(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := (X[i] * X[i] + X[i]) + Y[i] } }",
    "bean tb3(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := (X[i] * X[i] + X[i]) - (Y[i] * Y[i] + Y[i]) } }",
]


def _sigmoid(x: float) -> float:
    return (1.0 / (1.0 + math.exp(-x))) if x >= 0 else (math.exp(x) / (1.0 + math.exp(x)))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _quad(x: float) -> float:
    return x * x + x


@dataclass(frozen=True)
class HeldOutTask:
    family: str
    name: str
    description: str
    in_distribution: bool
    fn: Callable[[float, float, float], float]


TASKS: Tuple[HeldOutTask, ...] = (
    HeldOutTask("A", "heldout_bilin_silu", "silu(X) * silu(Y)", True, lambda x, y, z: _silu(x) * _silu(y)),
    HeldOutTask("A", "heldout_silu_of_sum_gated", "silu(X + Y) * Z", True, lambda x, y, z: _silu(x + y) * z),
    HeldOutTask("A", "heldout_swiglu_residual", "silu(X) * Y + Z", True, lambda x, y, z: _silu(x) * y + z),
    HeldOutTask("A", "heldout_ood_gaussian_bump", "exp(-(X*X)) + Y [OOD]", False, lambda x, y, z: math.exp(-(x * x)) + y),
    HeldOutTask("B", "heldout_quad_mix", "(X*X + X) * Y + Z", True, lambda x, y, z: _quad(x) * y + z),
    HeldOutTask("B", "heldout_quad_ood_tanh", "tanh(X) - Y [OOD]", False, lambda x, y, z: math.tanh(x) - y),
)

XS = [-2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.9, 1.3, 1.7, 2.0]
YS = [1.2, -0.8, 0.5, 1.5, -1.2, 0.3, -0.4, 1.1, -0.6, 0.8, -1.5, 0.9]
ZS = [-0.5, 0.7, -1.1, 0.2, 0.9, -0.3, 1.4, -0.8, 0.4, -0.2, 0.6, -1.0]


def _make_seed_program() -> ast.BeanProgram:
    return ast.parse_bean_source("""
bean evo_cand(X: f32[N], Y: f32[N], Z: f32[N]) -> (OUT: f32[N]) {
    par i in 0..N {
        OUT[i] := X[i]
    }
}
""")


def _eval_mse(prog: ast.BeanProgram, target_vals: List[float]) -> float:
    try:
        tp = typecheck_program(prog)
        out = interpret_bean(tp, {"X": XS, "Y": YS, "Z": ZS}, {"N": len(XS)})["OUT"]
        err = 0.0
        for a, b in zip(out, target_vals):
            if not math.isfinite(a):
                return 1e9
            d = a - b
            err += d * d
        return err / len(target_vals)
    except Exception:
        return 1e9


def run_evolution(
    task: HeldOutTask,
    *,
    mode: str,  # "fixed" | "static_expanded" | "adaptive_expanded"
    budget_evals: int,
    seed: int,
    local_vocab: Optional[vocab.LocalVocabulary],
    pop_size: int = 8,
    solve_tol: float = 1e-6,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    target_vals = [task.fn(x, y, z) for x, y, z in zip(XS, YS, ZS)]

    ctrl: Optional[vocab.AdaptiveVocabController] = (
        vocab.AdaptiveVocabController(local_vocab, init_vocab_share=0.35, learning_rate=0.6, prune_after_trials=35)
        if mode == "adaptive_expanded"
        else None
    )
    use_vocab = local_vocab if mode != "fixed" else None

    base = _make_seed_program()
    base_loss = _eval_mse(base, target_vals)
    pop: List[Tuple[float, ast.BeanProgram]] = [(base_loss, base)]
    evals = 1

    while len(pop) < pop_size and evals < budget_evals:
        if ctrl is not None:
            cand, arm, _ = ctrl.mutate(base, rng)
            loss = _eval_mse(cand, target_vals)
            ctrl.record_outcome(arm, base_loss, loss)
        else:
            cand, _ = vocab.mutate_program_with_vocab(base, use_vocab, rng, vocab_prob=0.45)
            loss = _eval_mse(cand, target_vals)
        evals += 1
        pop.append((loss, cand))

    best_loss, best_prog = min(pop, key=lambda x: x[0])
    solved_at: Optional[int] = evals if best_loss <= solve_tol else None

    while evals < budget_evals and solved_at is None:
        p1_loss, p1 = min(rng.sample(pop, k=min(3, len(pop))), key=lambda x: x[0])
        if rng.random() < 0.25 and len(pop) >= 2:
            p2 = min(rng.sample(pop, k=min(3, len(pop))), key=lambda x: x[0])[1]
            parent = vocab.crossover_programs_with_vocab(p1, p2, rng)
            parent_loss = p1_loss
        else:
            parent, parent_loss = p1, p1_loss

        if ctrl is not None:
            child, arm, _ = ctrl.mutate(parent, rng)
            loss = _eval_mse(child, target_vals)
            ctrl.record_outcome(arm, parent_loss, loss)
        else:
            child, _ = vocab.mutate_program_with_vocab(parent, use_vocab, rng, vocab_prob=0.45)
            loss = _eval_mse(child, target_vals)
        evals += 1

        worst_idx = max(range(len(pop)), key=lambda i: pop[i][0])
        if loss <= pop[worst_idx][0] or rng.random() < 0.05:
            pop[worst_idx] = (loss, child)
        if loss < best_loss:
            best_loss, best_prog = loss, child
            if best_loss <= solve_tol:
                solved_at = evals

    return {
        "solved": solved_at is not None,
        "solved_at": solved_at,
        "best_mse": best_loss,
        "evals_used": evals,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
        "pruned_count": len(ctrl.pruned_capsules) if ctrl is not None else 0,
    }


def _mine_family(name: str, progs: Sequence[str]) -> vocab.LocalVocabulary:
    tv = vocab.LocalVocabulary(f"train_{name}")
    tv.mine_from_programs(progs, min_ops=2, max_ops=4, min_arity=1, max_arity=2, min_frequency=2, max_new_capsules=6, semantic_dedup=False)
    tv.prune(max_active=4, min_utility=1.0)
    hv = vocab.LocalVocabulary(f"heldout_{name}")
    vocab.transplant_vocabulary(tv, hv, semantic_dedup=False)
    return hv


def main() -> int:
    t0 = time.perf_counter()
    vocabs = {
        "A": _mine_family("family_A", FAMILY_A_TRAIN),
        "B": _mine_family("family_B", FAMILY_B_TRAIN),
    }

    print("=== Bean v0.6 P1-2: Fixed vs Static-Expanded vs Adaptive-Expanded Vocabulary Evolution ===")
    for fam, hv in vocabs.items():
        print(f"Family {fam} transplanted capsules ({len(hv.active_capsules())}): {[c.canonical_sexpr for c in hv.active_capsules()]}")

    seeds = list(range(100, 110))
    budget = 800
    summary: Dict[str, object] = {"budget_evals": budget, "num_seeds": len(seeds), "tasks": {}}

    for task in TASKS:
        hv = vocabs[task.family]
        task_res: Dict[str, object] = {"family": task.family, "description": task.description, "in_distribution": task.in_distribution}
        print(f"\n[Family {task.family}] {task.name} ({task.description})")
        for mode in ("fixed", "static_expanded", "adaptive_expanded"):
            runs = [run_evolution(task, mode=mode, budget_evals=budget, seed=s, local_vocab=hv) for s in seeds]
            solved = [r for r in runs if r["solved"]]
            mses = [float(r["best_mse"]) for r in runs]
            walls = [float(r["wall_ms"]) for r in runs]
            ev_s = [int(r["solved_at"]) for r in solved]
            pruned = sum(int(r["pruned_count"]) for r in runs)
            agg = {
                "solved": len(solved),
                "total": len(runs),
                "median_mse": round(statistics.median(mses), 6),
                "mean_mse": round(statistics.mean(mses), 6),
                "mean_wall_ms": round(statistics.mean(walls), 1),
                "mean_evals_solved": round(statistics.mean(ev_s), 1) if ev_s else None,
                "pruned_events": pruned,
            }
            task_res[mode] = agg
            print(
                f"  {mode:18s}: solved={agg['solved']:2d}/{agg['total']}, median_mse={agg['median_mse']:.6g}, "
                f"mean_wall={agg['mean_wall_ms']:5.1f}ms, mean_evals_solved={agg['mean_evals_solved']}, pruned={pruned}"
            )
        summary["tasks"][task.name] = task_res

    elapsed = time.perf_counter() - t0
    summary["elapsed_s"] = round(elapsed, 2)
    print(f"\nTotal benchmark elapsed: {elapsed:.2f}s")
    print("JSON_SUMMARY=" + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
