"""Persistent Computational Machines & Resumable Ask/Tell Execution for Bean v0.7 (`bean_machines.py`).

Provides algorithm-independent resumable execution handles preserving COMPLETE state:
  - Seeded construction (`instantiate(seed=...)`)
  - Incremental `step()` execution
  - Host-controlled pause/resume & generic `ask(batch_size)` / `tell(scores)` external-oracle loop
  - Tamper-evident SHA-256 `snapshot()` / `restore(checkpoint)`
  - State isolation (`clone()`), `reset()`, resource budgets & evaluation accounting
  - Guaranteed exact deterministic equivalence across uninterrupted execution, step-by-step
    execution, ask/tell execution, and checkpoint-resumed execution!

Zero hardcoded optimization strategy or search policy: callers supply any Bean-compiled or
stateless transition rule; the machine provides the persistent, deterministic state container.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from bean_ast import BeanCompileError
from bean_interp import prng_norm, prng_u01


class MachineStateError(BeanCompileError):
    """Raised on invalid ask/tell protocol, corrupted checkpoint, budget exhaustion, or use-after-release."""


@dataclass(frozen=True)
class MachineCheckpoint:
    """Tamper-evident immutable snapshot of a ComputationalMachine's complete state."""

    machine_name: str
    seed: int
    step_index: int
    rng_counter: int
    evals_used: int
    max_steps: int
    max_evals: int
    dim: int
    population: Tuple[Tuple[float, ...], ...]
    best_candidate: Optional[Tuple[float, ...]]
    best_score: Optional[float]
    pending_candidates: Tuple[Tuple[float, ...], ...]
    custom_state: Tuple[Tuple[str, Any], ...]
    sha256: str

    @staticmethod
    def build(
        *,
        machine_name: str,
        seed: int,
        step_index: int,
        rng_counter: int,
        evals_used: int,
        max_steps: int,
        max_evals: int,
        dim: int,
        population: Sequence[Sequence[float]],
        best_candidate: Optional[Sequence[float]],
        best_score: Optional[float],
        pending_candidates: Sequence[Sequence[float]],
        custom_state: Mapping[str, Any],
    ) -> "MachineCheckpoint":
        pop_t = tuple(tuple(float(v) for v in c) for c in population)
        best_t = tuple(float(v) for v in best_candidate) if best_candidate is not None else None
        pend_t = tuple(tuple(float(v) for v in c) for c in pending_candidates)
        cs_t = tuple(sorted((str(k), v) for k, v in custom_state.items()))
        payload = {
            "machine_name": machine_name,
            "seed": int(seed),
            "step_index": int(step_index),
            "rng_counter": int(rng_counter),
            "evals_used": int(evals_used),
            "max_steps": int(max_steps),
            "max_evals": int(max_evals),
            "dim": int(dim),
            "population": pop_t,
            "best_candidate": best_t,
            "best_score": best_score,
            "pending_candidates": pend_t,
            "custom_state": cs_t,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return MachineCheckpoint(
            machine_name=machine_name,
            seed=int(seed),
            step_index=int(step_index),
            rng_counter=int(rng_counter),
            evals_used=int(evals_used),
            max_steps=int(max_steps),
            max_evals=int(max_evals),
            dim=int(dim),
            population=pop_t,
            best_candidate=best_t,
            best_score=best_score,
            pending_candidates=pend_t,
            custom_state=cs_t,
            sha256=digest,
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "machine_name": self.machine_name,
                "seed": self.seed,
                "step_index": self.step_index,
                "rng_counter": self.rng_counter,
                "evals_used": self.evals_used,
                "max_steps": self.max_steps,
                "max_evals": self.max_evals,
                "dim": self.dim,
                "population": self.population,
                "best_candidate": self.best_candidate,
                "best_score": self.best_score,
                "pending_candidates": self.pending_candidates,
                "custom_state": self.custom_state,
                "sha256": self.sha256,
            },
            sort_keys=True,
        )

    @staticmethod
    def from_json(text: str) -> "MachineCheckpoint":
        try:
            d = json.loads(text)
            ck = MachineCheckpoint(
                machine_name=str(d["machine_name"]),
                seed=int(d["seed"]),
                step_index=int(d["step_index"]),
                rng_counter=int(d["rng_counter"]),
                evals_used=int(d["evals_used"]),
                max_steps=int(d["max_steps"]),
                max_evals=int(d["max_evals"]),
                dim=int(d["dim"]),
                population=tuple(tuple(float(v) for v in c) for c in d["population"]),
                best_candidate=tuple(float(v) for v in d["best_candidate"]) if d["best_candidate"] is not None else None,
                best_score=float(d["best_score"]) if d["best_score"] is not None else None,
                pending_candidates=tuple(tuple(float(v) for v in c) for c in d["pending_candidates"]),
                custom_state=tuple((str(k), v) for k, v in d["custom_state"]),
                sha256=str(d["sha256"]),
            )
        except Exception as exc:
            raise MachineStateError(f"Malformed MachineCheckpoint JSON: {exc}") from exc
        ck.verify()
        return ck

    def verify(self, expected_name: Optional[str] = None, expected_dim: Optional[int] = None) -> None:
        if expected_name is not None and self.machine_name != expected_name:
            raise MachineStateError(
                f"Checkpoint machine mismatch: {self.machine_name!r} != {expected_name!r}"
            )
        if expected_dim is not None and self.dim != expected_dim:
            raise MachineStateError(f"Checkpoint dim mismatch: {self.dim} != {expected_dim}")
        rebuilt = MachineCheckpoint.build(
            machine_name=self.machine_name,
            seed=self.seed,
            step_index=self.step_index,
            rng_counter=self.rng_counter,
            evals_used=self.evals_used,
            max_steps=self.max_steps,
            max_evals=self.max_evals,
            dim=self.dim,
            population=self.population,
            best_candidate=self.best_candidate,
            best_score=self.best_score,
            pending_candidates=self.pending_candidates,
            custom_state=dict(self.custom_state),
        )
        if rebuilt.sha256 != self.sha256:
            raise MachineStateError("Corrupted MachineCheckpoint: SHA-256 integrity verification failed")


@dataclass(frozen=True)
class MachineProgramSpec:
    """Algorithm-independent program descriptor instantiable into isolated `ComputationalMachine`s.

    Callers supply pure deterministic `propose_fn` and `update_fn` hooks (which may invoke compiled
    Bean kernels or arbitrary user-defined state transitions).
    """

    name: str
    dim: int
    propose_fn: Callable[[Tuple[Tuple[float, ...], ...], int, int, int, Dict[str, Any]], Tuple[List[Tuple[float, ...]], int]]
    update_fn: Callable[[Tuple[Tuple[float, ...], ...], Sequence[Tuple[float, ...]], Sequence[float], Dict[str, Any]], Tuple[List[Tuple[float, ...]], Dict[str, Any]]]
    init_pop_size: int = 8
    max_steps: int = 1000
    max_evals: int = 100_000

    def instantiate(self, *, seed: int = 42, initial_state: Optional[Mapping[str, Any]] = None) -> "ComputationalMachine":
        return ComputationalMachine(self, seed=seed, initial_state=initial_state)


class ComputationalMachine:
    """Resumable, isolated persistent computational machine supporting step/ask/tell/snapshot/restore/clone."""

    def __init__(
        self,
        spec: MachineProgramSpec,
        *,
        seed: int = 42,
        initial_state: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.spec = spec
        self.seed = int(seed)
        self._released = False
        self._init_custom = dict(initial_state or {})
        self.reset()

    def _ensure_alive(self) -> None:
        if self._released:
            raise MachineStateError(f"ComputationalMachine {self.spec.name!r} has been released")

    def reset(self, *, seed: Optional[int] = None) -> None:
        self._ensure_alive()
        if seed is not None:
            self.seed = int(seed)
        self.step_index: int = 0
        self.rng_counter: int = 0
        self.evals_used: int = 0
        self.best_candidate: Optional[Tuple[float, ...]] = None
        self.best_score: Optional[float] = None
        self.pending_candidates: List[Tuple[float, ...]] = []
        self.custom_state: Dict[str, Any] = json.loads(json.dumps(self._init_custom))
        # Deterministic counter-PRNG initial population
        pop: List[Tuple[float, ...]] = []
        for p in range(self.spec.init_pop_size):
            vec = tuple(prng_norm(self.seed, p + 1, d) for d in range(self.spec.dim))
            pop.append(vec)
        self.rng_counter = self.spec.init_pop_size * self.spec.dim
        self.population: List[Tuple[float, ...]] = pop

    def ask(self, batch_size: int) -> List[Tuple[float, ...]]:
        """Generate a deterministic batch of candidate vectors awaiting external oracle evaluation."""
        self._ensure_alive()
        if batch_size < 1:
            raise MachineStateError("batch_size must be >= 1")
        if self.pending_candidates:
            raise MachineStateError("Cannot call ask() while previous candidates await tell()")
        if self.step_index >= self.spec.max_steps:
            raise MachineStateError(f"Machine {self.spec.name!r} step budget exhausted ({self.spec.max_steps})")
        if self.evals_used + batch_size > self.spec.max_evals:
            raise MachineStateError(f"Machine {self.spec.name!r} evaluation budget exceeded ({self.spec.max_evals})")
        cands, next_rng = self.spec.propose_fn(
            tuple(self.population),
            batch_size,
            self.seed,
            self.rng_counter,
            self.custom_state,
        )
        if len(cands) != batch_size:
            raise MachineStateError(f"propose_fn returned {len(cands)} candidates != requested {batch_size}")
        self.rng_counter = int(next_rng)
        self.pending_candidates = [tuple(float(v) for v in c) for c in cands]
        return list(self.pending_candidates)

    def tell(self, scores: Sequence[float]) -> None:
        """Supply externally evaluated objective scores (lower is better) for pending candidates."""
        self._ensure_alive()
        if not self.pending_candidates:
            raise MachineStateError("Cannot call tell() without an outstanding ask()")
        if len(scores) != len(self.pending_candidates):
            raise MachineStateError(
                f"tell() received {len(scores)} scores != {len(self.pending_candidates)} pending candidates"
            )
        norm_scores: List[float] = []
        for s in scores:
            fs = float(s)
            if not math.isfinite(fs):
                fs = 1e30
            norm_scores.append(fs)
        self.evals_used += len(norm_scores)
        for cand, sc in zip(self.pending_candidates, norm_scores):
            if self.best_score is None or sc < self.best_score:
                self.best_score = sc
                self.best_candidate = cand
        new_pop, new_state = self.spec.update_fn(
            tuple(self.population),
            self.pending_candidates,
            norm_scores,
            dict(self.custom_state),
        )
        self.population = [tuple(float(v) for v in c) for c in new_pop]
        self.custom_state = dict(new_state)
        self.pending_candidates = []
        self.step_index += 1

    def step(self, oracle_fn: Callable[[Tuple[float, ...]], float], *, batch_size: int = 8) -> float:
        """Execute one complete ask -> oracle_fn -> tell step and return current best score."""
        cands = self.ask(batch_size)
        scores = [float(oracle_fn(c)) for c in cands]
        self.tell(scores)
        assert self.best_score is not None
        return self.best_score

    def run(self, oracle_fn: Callable[[Tuple[float, ...]], float], *, steps: int, batch_size: int = 8) -> float:
        """Run `steps` uninterrupted iterations."""
        for _ in range(steps):
            self.step(oracle_fn, batch_size=batch_size)
        assert self.best_score is not None
        return self.best_score

    def snapshot(self) -> MachineCheckpoint:
        self._ensure_alive()
        return MachineCheckpoint.build(
            machine_name=self.spec.name,
            seed=self.seed,
            step_index=self.step_index,
            rng_counter=self.rng_counter,
            evals_used=self.evals_used,
            max_steps=self.spec.max_steps,
            max_evals=self.spec.max_evals,
            dim=self.spec.dim,
            population=self.population,
            best_candidate=self.best_candidate,
            best_score=self.best_score,
            pending_candidates=self.pending_candidates,
            custom_state=self.custom_state,
        )

    def restore(self, checkpoint: MachineCheckpoint) -> None:
        self._ensure_alive()
        checkpoint.verify(expected_name=self.spec.name, expected_dim=self.spec.dim)
        self.seed = checkpoint.seed
        self.step_index = checkpoint.step_index
        self.rng_counter = checkpoint.rng_counter
        self.evals_used = checkpoint.evals_used
        self.population = [tuple(c) for c in checkpoint.population]
        self.best_candidate = checkpoint.best_candidate
        self.best_score = checkpoint.best_score
        self.pending_candidates = [tuple(c) for c in checkpoint.pending_candidates]
        self.custom_state = json.loads(json.dumps(dict(checkpoint.custom_state)))

    def clone(self) -> "ComputationalMachine":
        """Create a completely isolated deep copy of this machine (zero cross-instance state leakage)."""
        snap = self.snapshot()
        copy_m = self.spec.instantiate(seed=self.seed, initial_state=self._init_custom)
        copy_m.restore(snap)
        return copy_m

    def release(self) -> None:
        self._released = True
        self.population = []
        self.pending_candidates = []
        self.custom_state = {}
