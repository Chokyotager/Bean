#!/usr/bin/env python3
"""Bean v0.6 Part 5 — Equal-Compute-Budget Evolutionary Experiment:
Fixed-Vocabulary Search vs Adaptive-Vocabulary Search on Held-Out Tasks.

Protocol:
  Phase 1 (Source tasks): Given 3 solved training programs sharing compositional motifs
    (SiLU gating `x * sigmoid(x)` and smooth residual gating), automatically mine repeated
    subgraphs via `bean_vocab.LocalVocabulary.mine_from_programs` with Lean-4-certified
    semantic deduplication and complexity-aware pruning.
  Phase 2 (Held-out tasks): Run hill-climbing + population evolutionary search under
    STRICTLY EQUAL compute budgets (identical evaluation cap per task, identical RNG seeds,
    identical fitness function executing real Bean ASTs via `interpret_bean`) comparing:
      - `fixed`: primitive AST mutations only (`vocab=None`)
      - `adaptive`: primitive + transplanted discovered capsules (`vocab=mined_vocab`)
  Includes 3 compositional held-out tasks AND 1 out-of-distribution control task
  (`gaussian_bump`: `exp(-(x * x))`) where the mined SiLU motif does NOT apply,
  so negative/neutral results are measured and reported transparently!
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
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_vocab as vocab
from bean_gbean import format_bean
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program


TRAINING_PROGRAMS = [
    """
bean train_silu_scale(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := (X[i] * sigmoid(X[i])) * Y[i]
    }
}
""",
    """
bean train_silu_shift(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := (X[i] * sigmoid(X[i])) + Y[i]
    }
}
""",
    """
bean train_silu_diff(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
    par i in 0..N {
        Z[i] := (X[i] * sigmoid(X[i])) - (Y[i] * sigmoid(Y[i]))
    }
}
""",
]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _silu(x: float) -> float:
    return x * _sigmoid(x)


@dataclass(frozen=True)
class HeldOutTask:
    name: str
    description: str
    in_distribution: bool
    fn: Callable[[float, float, float], float]


HELD_OUT_TASKS: Tuple[HeldOutTask, ...] = (
    HeldOutTask(
        name="heldout_swiglu_residual",
        description="silu(X) * Y + Z",
        in_distribution=True,
        fn=lambda x, y, z: _silu(x) * y + z,
    ),
    HeldOutTask(
        name="heldout_silu_of_sum_gated",
        description="silu(X + Y) * Z",
        in_distribution=True,
        fn=lambda x, y, z: _silu(x + y) * z,
    ),
    HeldOutTask(
        name="heldout_bilin_silu",
        description="silu(X) * silu(Y)",
        in_distribution=True,
        fn=lambda x, y, z: _silu(x) * _silu(y),
    ),
    HeldOutTask(
        name="heldout_ood_gaussian_bump",
        description="exp(-(X * X)) + Y  [OOD control: SiLU motif absent]",
        in_distribution=False,
        fn=lambda x, y, z: math.exp(-(x * x)) + y,
    ),
)

# Deterministic test grid (12 input points across [-2.0, 2.0])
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
    budget_evals: int,
    seed: int,
    local_vocab: Optional[vocab.LocalVocabulary],
    pop_size: int = 8,
    solve_tol: float = 1e-6,
) -> Dict[str, object]:
    """Steady-state tournament evolutionary search under a strict evaluation budget."""
    rng = random.Random(seed)
    target_vals = [task.fn(x, y, z) for x, y, z in zip(XS, YS, ZS)]

    base = _make_seed_program()
    pop: List[Tuple[float, ast.BeanProgram]] = [(_eval_mse(base, target_vals), base)]
    evals = 1

    # Initialize diverse small population within the same budget
    while len(pop) < pop_size and evals < budget_evals:
        cand, _ = vocab.mutate_program_with_vocab(base, local_vocab, rng, vocab_prob=0.45)
        loss = _eval_mse(cand, target_vals)
        evals += 1
        pop.append((loss, cand))

    best_loss, best_prog = min(pop, key=lambda x: x[0])
    solved_at: Optional[int] = evals if best_loss <= solve_tol else None

    while evals < budget_evals and solved_at is None:
        # Tournament select parent(s)
        t1 = min(rng.sample(pop, k=min(3, len(pop))), key=lambda x: x[0])[1]
        if rng.random() < 0.25 and len(pop) >= 2:
            t2 = min(rng.sample(pop, k=min(3, len(pop))), key=lambda x: x[0])[1]
            child = vocab.crossover_programs_with_vocab(t1, t2, rng)
            child, _ = vocab.mutate_program_with_vocab(child, local_vocab, rng, vocab_prob=0.45)
        else:
            child, _ = vocab.mutate_program_with_vocab(t1, local_vocab, rng, vocab_prob=0.45)

        loss = _eval_mse(child, target_vals)
        evals += 1

        # Replace worst in population if better or with small exploration probability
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
        "best_bean": format_bean(best_prog),
    }


def main() -> int:
    t0 = time.perf_counter()
    # Phase 1: Mine vocabulary from training programs (with Lean semantic dedup & pruning)
    train_vocab = vocab.LocalVocabulary("phase1_train")
    mined = train_vocab.mine_from_programs(
        TRAINING_PROGRAMS,
        min_ops=2,
        max_ops=4,
        min_arity=1,
        max_arity=2,
        min_frequency=2,
        max_new_capsules=6,
        source_task="phase1_silu_tasks",
        semantic_dedup=True,
    )
    train_vocab.prune(max_active=4, min_utility=1.0)
    heldout_vocab = vocab.LocalVocabulary("phase2_heldout")
    vocab.transplant_vocabulary(train_vocab, heldout_vocab, semantic_dedup=False)

    print("=== Bean v0.6 Part 5: Fixed vs Adaptive Vocabulary Evolution Benchmark ===")
    print(f"Mined & transplanted capsules ({len(heldout_vocab.active_capsules())}):")
    for c in heldout_vocab.active_capsules():
        print(f"  - [{c.vocab_id}] {c.name}: {c.canonical_sexpr} (arity={c.arity}, ops={c.op_count}, freq={c.frequency}, util={c.utility_score:.1f})")

    seeds = list(range(100, 110))  # 10 independent seeds
    budget = 800
    summary: Dict[str, object] = {
        "budget_evals": budget,
        "num_seeds": len(seeds),
        "transplanted_capsules": [c.canonical_sexpr for c in heldout_vocab.active_capsules()],
        "tasks": {},
    }

    for task in HELD_OUT_TASKS:
        fixed_runs = [run_evolution(task, budget_evals=budget, seed=s, local_vocab=None) for s in seeds]
        adapt_runs = [run_evolution(task, budget_evals=budget, seed=s, local_vocab=heldout_vocab) for s in seeds]

        def _agg(runs: List[Dict[str, object]]) -> Dict[str, object]:
            solved = [r for r in runs if r["solved"]]
            mses = [float(r["best_mse"]) for r in runs]
            evals_solved = [int(r["solved_at"]) for r in solved]
            return {
                "solve_rate": len(solved) / len(runs),
                "solved_count": len(solved),
                "total_seeds": len(runs),
                "median_mse": round(statistics.median(mses), 8),
                "mean_mse": round(statistics.mean(mses), 8),
                "mean_evals_when_solved": round(statistics.mean(evals_solved), 1) if evals_solved else None,
            }

        fa = _agg(fixed_runs)
        aa = _agg(adapt_runs)
        summary["tasks"][task.name] = {
            "description": task.description,
            "in_distribution": task.in_distribution,
            "fixed": fa,
            "adaptive": aa,
        }
        print(f"\nTask: {task.name} ({task.description})")
        print(f"  Fixed   : solved={fa['solved_count']}/{fa['total_seeds']} ({fa['solve_rate']*100:.0f}%), median_mse={fa['median_mse']:.6g}, mean_evals_solved={fa['mean_evals_when_solved']}")
        print(f"  Adaptive: solved={aa['solved_count']}/{aa['total_seeds']} ({aa['solve_rate']*100:.0f}%), median_mse={aa['median_mse']:.6g}, mean_evals_solved={aa['mean_evals_when_solved']}")

    elapsed = time.perf_counter() - t0
    summary["elapsed_s"] = round(elapsed, 2)
    print(f"\nTotal benchmark elapsed: {elapsed:.2f}s")
    print("\nJSON_SUMMARY=" + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
