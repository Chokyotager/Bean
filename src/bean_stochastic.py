"""Bean v0.6 Part 2 — First-Class Stochastic Computation & Estimator Contracts (`bean_stochastic.py`).

Makes randomized algorithms first-class mathematical computations with explicit
contracts for expectation, unbiasedness, variance, concentration, independence,
and counter-based reproducibility.

Supports:
  - Reproducible counter-based randomness (`CounterRNG` aligned with Bean's
    `rand_u01(seed, stream, step)`, `rand_norm`, `rand_idx(seed, stream, step, Dim)`)
  - Explicit random stream declarations & disjointness / independence validation
  - Sampling with replacement & without replacement
  - Importance sampling & Horvitz-Thompson estimators
  - Stratified and correlated sampling
  - Control variates & antithetic variates
  - Evolvable sampling distributions (simplex-preserving, support-preserving mutation)
  - Randomized forward & backward executable Bean matrix/dot estimators
  - Lean 4 machine-checked unbiasedness certification (`Bean.Verified.Stochastic`)
    strictly separating exact mathematical unbiasedness from floating-point error.

Zero external dependencies (100% Python stdlib core).
"""

from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import bean_ast as ast
from bean_interp import interpret_bean
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS, _lean_int, _lean_list, _run_lean_certificate


# ---------------------------------------------------------------------------
# 1. Counter-Based Deterministic RNG & Explicit Stream Independence Contracts
# ---------------------------------------------------------------------------

def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def counter_u01(seed: int, stream_id: int, step: int) -> float:
    """Deterministic counter-based uniform float in [0, 1) keyed by `(seed, stream_id, step)`."""
    h = _splitmix64((int(seed) & 0xFFFFFFFFFFFFFFFF) ^ _splitmix64(int(stream_id) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ (int(step) & 0xFFFFFFFFFFFFFFFF))
    return ((h >> 11) & ((1 << 53) - 1)) / float(1 << 53)


def counter_idx(seed: int, stream_id: int, step: int, bound: int) -> int:
    if bound <= 0:
        raise ValueError(f"bound must be positive, got {bound}")
    u = counter_u01(seed, stream_id, step)
    return min(bound - 1, int(u * bound))


def counter_idx_unbiased(seed: int, stream_id: int, step: int, bound: int) -> int:
    """Exact unbiased counter-based integer draw in `[0, bound)` via 64-bit Lemire rejection
    sampling — eliminates modulo bias for arbitrary non-power-of-two `bound`!"""
    if bound <= 0:
        raise ValueError(f"bound must be positive, got {bound}")
    if bound == 1:
        return 0
    mask64 = 0xFFFFFFFFFFFFFFFF
    base = _splitmix64((int(seed) & mask64) ^ _splitmix64(int(stream_id) & mask64))
    threshold = (1 << 64) % bound
    attempt = 0
    while True:
        # Derive independent counter key `(step, attempt)` deterministically
        key = ((int(step) & mask64) ^ _splitmix64((attempt + 0xA5A5A5A5) & mask64)) & mask64
        x = _splitmix64(base ^ key)
        prod = x * bound
        lo = prod & mask64
        if lo >= threshold:
            return prod >> 64
        attempt += 1


def quantization_bias_bound(dist: "DiscreteDistribution", values: Sequence[float]) -> Dict[str, float]:
    """Quantify the finite-precision float32 probability quantisation discrepancy between
    the exact rational distribution proved unbiased in `Bean.Verified.Stochastic` and
    float32 inverse-probability weights `1.0f / float32(p_i)` executed on GPU/CPU."""
    if len(dist.probs) != len(values):
        raise ValueError("probs and values length mismatch")
    exact_sum = sum(float(v) for v in values)
    f32_expected = 0.0
    max_weight_rel_err = 0.0
    for p, v in zip(dist.probs, values):
        pf = float(p)
        if pf == 0.0:
            continue
        p32 = struct.unpack("<f", struct.pack("<f", pf))[0]
        inv_p32 = struct.unpack("<f", struct.pack("<f", 1.0 / p32))[0]
        exact_inv = 1.0 / pf
        max_weight_rel_err = max(max_weight_rel_err, abs(inv_p32 - exact_inv) / max(abs(exact_inv), 1e-30))
        f32_expected += pf * (float(v) * inv_p32)
    return {
        "exact_target": exact_sum,
        "f32_weight_expected": f32_expected,
        "abs_quant_bias": abs(f32_expected - exact_sum),
        "max_inv_prob_rel_err": max_weight_rel_err,
    }


@dataclass(frozen=True)
class RandomStream:
    """Explicit counter-based random stream identifier."""

    name: str
    seed: int
    stream_id: int

    def u01(self, step: int) -> float:
        return counter_u01(self.seed, self.stream_id, step)

    def idx(self, step: int, bound: int) -> int:
        return counter_idx(self.seed, self.stream_id, step, bound)

    def to_lean(self) -> str:
        return f"{{ seed := {_lean_int(self.seed)}, streamId := {_lean_int(self.stream_id)} }}"


def check_streams_independent(streams: Sequence[RandomStream]) -> Tuple[bool, str]:
    """Validate that declared independent streams have pairwise distinct `(seed, stream_id)`."""
    seen: Dict[Tuple[int, int], str] = {}
    for s in streams:
        key = (int(s.seed), int(s.stream_id))
        if key in seen:
            return (
                False,
                f"Independence violation: stream {s.name!r} aliases {seen[key]!r} on (seed={s.seed}, stream_id={s.stream_id})",
            )
        seen[key] = s.name
    return True, "ok"


# ---------------------------------------------------------------------------
# 2. Finite Discrete Distributions, Validation & Evolvable Proposal Mutation
# ---------------------------------------------------------------------------

class EstimatorKind(str, Enum):
    IMPORTANCE_SAMPLING = "importance_sampling"
    HORVITZ_THOMPSON = "horvitz_thompson"
    STRATIFIED_IMPORTANCE = "stratified_importance"
    CONTROL_VARIATE = "control_variate"
    ANTITHETIC = "antithetic"

    def to_lean(self) -> str:
        return {
            EstimatorKind.IMPORTANCE_SAMPLING: "EstimatorKind.importanceSampling",
            EstimatorKind.HORVITZ_THOMPSON: "EstimatorKind.horvitzThompson",
            EstimatorKind.STRATIFIED_IMPORTANCE: "EstimatorKind.stratifiedImportance",
            EstimatorKind.CONTROL_VARIATE: "EstimatorKind.controlVariate",
            EstimatorKind.ANTITHETIC: "EstimatorKind.antithetic",
        }[self]


@dataclass(frozen=True)
class DiscreteDistribution:
    """Exact finite discrete probability distribution over `0..N-1` (stored as exact Fractions)."""

    probs: Tuple[Fraction, ...]

    @classmethod
    def from_floats(cls, raw: Sequence[Union[float, int, Fraction]]) -> "DiscreteDistribution":
        fracs = tuple(x if isinstance(x, Fraction) else Fraction(repr(float(x))) for x in raw)
        return cls(probs=fracs)

    @classmethod
    def normalized_from_weights(cls, weights: Sequence[float]) -> "DiscreteDistribution":
        if not weights:
            raise ValueError("Cannot build distribution from empty weights")
        fracs = [Fraction(repr(float(w))) for w in weights]
        if any(f < 0 for f in fracs):
            raise ValueError("Weights must be non-negative")
        tot = sum(fracs, Fraction(0))
        if tot <= 0:
            raise ValueError("Sum of weights must be strictly positive")
        return cls(probs=tuple(f / tot for f in fracs))

    def validate(self) -> Tuple[bool, str]:
        if not self.probs:
            return False, "Empty probability distribution"
        for i, p in enumerate(self.probs):
            if p.denominator <= 0 or p < 0:
                return False, f"Invalid negative probability p[{i}]={p}"
        total = sum(self.probs, Fraction(0))
        if total != Fraction(1):
            return False, f"Distribution probabilities sum to {total} != 1"
        return True, "ok"

    def check_support(self, values: Sequence[Union[float, Fraction]]) -> Tuple[bool, str]:
        if len(values) != len(self.probs):
            return False, f"Length mismatch: probs({len(self.probs)}) != values({len(values)})"
        for i, (p, v) in enumerate(zip(self.probs, values)):
            fv = v if isinstance(v, Fraction) else Fraction(repr(float(v)))
            if fv != 0 and p <= 0:
                return False, f"Missing support at index {i}: value={fv} != 0 but p[{i}]={p}"
        return True, "ok"

    def sample_with_replacement(self, stream: RandomStream, num_samples: int, step_offset: int = 0) -> List[int]:
        ok, err = self.validate()
        if not ok:
            raise ValueError(f"Invalid distribution: {err}")
        cdf: List[float] = []
        acc = 0.0
        for p in self.probs:
            acc += float(p)
            cdf.append(acc)
        cdf[-1] = 1.0
        out: List[int] = []
        for s in range(num_samples):
            u = stream.u01(step_offset + s)
            lo, hi = 0, len(cdf) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if u < cdf[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            out.append(lo)
        return out

    def sample_without_replacement(self, stream: RandomStream, k: int, step_offset: int = 0) -> List[int]:
        """Deterministic weighted/uniform sampling without replacement via counter-based keys."""
        ok, err = self.validate()
        if not ok:
            raise ValueError(f"Invalid distribution: {err}")
        n = len(self.probs)
        if k < 0 or k > n:
            raise ValueError(f"Cannot sample k={k} without replacement from n={n}")
        # Efraimidis-Spirakis key u^(1/p_i) for positive-probability support items
        scored: List[Tuple[float, int]] = []
        for i, p in enumerate(self.probs):
            if p > 0:
                u = max(1e-15, stream.u01(step_offset + i))
                key = math.log(u) / float(p)
                scored.append((key, i))
        if len(scored) < k:
            raise ValueError(f"Support size {len(scored)} < requested k={k}")
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [idx for _, idx in scored[:k]]


def mutate_sampling_distribution(
    dist: DiscreteDistribution,
    rng: Optional[random.Random] = None,
    *,
    min_prob_floor: Fraction = Fraction(1, 1000),
) -> DiscreteDistribution:
    """Evolvable sampling-distribution mutation that preserves simplex sum==1 and full positive support."""
    ok, err = dist.validate()
    if not ok:
        raise ValueError(f"Cannot mutate invalid distribution: {err}")
    r = rng or random.Random()
    n = len(dist.probs)
    if n <= 1:
        return dist
    weights = [float(p) for p in dist.probs]
    idx = r.randrange(n)
    factor = r.choice([0.5, 0.75, 1.25, 1.5, 2.0])
    weights[idx] = max(float(min_prob_floor), weights[idx] * factor)
    # Use exact rational re-normalization with integer granularity so Lean checks fast!
    scaled = [max(1, int(round(w * 1000))) for w in weights]
    tot = sum(scaled)
    return DiscreteDistribution(probs=tuple(Fraction(s, tot) for s in scaled))


# ---------------------------------------------------------------------------
# 3. Estimator Contracts & Exact Variance / Concentration Bounds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EstimatorContract:
    """Explicit statistical & numerical contract separating mathematical correctness
    from floating-point implementation error."""

    kind: EstimatorKind
    exact_expectation: Fraction
    exact_variance: Optional[Fraction]
    hoeffding_bound_range: Optional[float]  # [a, b] width `b - a` per sample
    num_samples: int
    reproducible_streams: Tuple[RandomStream, ...]
    mathematically_unbiased: bool
    fp_impl_error_ulp: int  # Explicitly separated from mathematical bias!

    def hoeffding_tail_prob(self, epsilon: float) -> Optional[float]:
        """Exact Hoeffding upper bound `P(|X_hat - E[X]| >= eps) <= 2 exp(-2 S eps^2 / range^2)`."""
        if self.hoeffding_bound_range is None or self.hoeffding_bound_range <= 0 or epsilon <= 0:
            return None
        r = self.hoeffding_bound_range
        return min(1.0, 2.0 * math.exp(-2.0 * self.num_samples * (epsilon ** 2) / (r ** 2)))

    def chebyshev_tail_prob(self, epsilon: float) -> Optional[float]:
        """Exact Chebyshev upper bound `P(|X_hat - E[X]| >= eps) <= Var[X_hat] / eps^2`."""
        if self.exact_variance is None or epsilon <= 0:
            return None
        return min(1.0, float(self.exact_variance) / (epsilon ** 2))


def evaluate_importance_estimator(
    dist: DiscreteDistribution,
    values: Sequence[float],
    stream: RandomStream,
    num_samples: int,
    *,
    step_offset: int = 0,
) -> Tuple[float, EstimatorContract]:
    """Evaluate importance-weighted Monte Carlo sum estimator `(1/S) * sum_s val[I_s] / p[I_s]`
    and compute its exact analytical expectation, variance, and Hoeffding range."""
    ok, err = dist.validate()
    if not ok:
        raise ValueError(f"Invalid distribution: {err}")
    sok, serr = dist.check_support(values)
    if not sok:
        raise ValueError(f"Invalid support: {serr}")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    val_fracs = [Fraction(repr(float(v))) for v in values]
    exact_sum = sum(val_fracs, Fraction(0))
    # Single-sample importance estimator Y_i = val_i / p_i (0 if val_i == 0)
    y_vals = [Fraction(0) if v == 0 else (v / p) for p, v in zip(dist.probs, val_fracs)]
    e_y2 = sum((p * (y * y) for p, y in zip(dist.probs, y_vals)), Fraction(0))
    var_single = e_y2 - exact_sum * exact_sum
    var_avg = var_single / num_samples
    y_floats = [float(y) for p, y in zip(dist.probs, y_vals) if p > 0]
    rng_width = (max(y_floats) - min(y_floats)) if y_floats else 0.0

    idxs = dist.sample_with_replacement(stream, num_samples, step_offset=step_offset)
    est = sum(float(values[i]) / float(dist.probs[i]) for i in idxs) / float(num_samples)

    contract = EstimatorContract(
        kind=EstimatorKind.IMPORTANCE_SAMPLING,
        exact_expectation=exact_sum,
        exact_variance=var_avg,
        hoeffding_bound_range=rng_width,
        num_samples=num_samples,
        reproducible_streams=(stream,),
        mathematically_unbiased=True,
        fp_impl_error_ulp=max(2, num_samples),
    )
    return est, contract


def evaluate_horvitz_thompson(
    inclusion_probs: Sequence[Union[float, Fraction]],
    values: Sequence[float],
    stream: RandomStream,
    *,
    step_offset: int = 0,
) -> Tuple[float, EstimatorContract]:
    """Horvitz-Thompson estimator `sum_i I_i * (y_i / pi_i)` using independent Bernoulli
    inclusion draws `I_i ~ Bernoulli(pi_i)`."""
    if not inclusion_probs or len(inclusion_probs) != len(values):
        raise ValueError("inclusion_probs and values must be non-empty and same length")
    pis = [x if isinstance(x, Fraction) else Fraction(repr(float(x))) for x in inclusion_probs]
    v_fr = [Fraction(repr(float(v))) for v in values]
    for i, (pi, v) in enumerate(zip(pis, v_fr)):
        if pi < 0 or pi > 1:
            raise ValueError(f"Inclusion probability pi[{i}]={pi} out of [0, 1]")
        if v != 0 and pi <= 0:
            raise ValueError(f"Missing support in Horvitz-Thompson at index {i}: pi[{i}]=0 for value={v}")
    exact_sum = sum(v_fr, Fraction(0))
    # Independent Bernoulli variance: sum_i (1 - pi_i) / pi_i * y_i^2
    var = sum(
        ((Fraction(1) - pi) / pi) * (v * v) for pi, v in zip(pis, v_fr) if v != 0
    )
    est = 0.0
    for i, (pi, v) in enumerate(zip(pis, values)):
        if stream.u01(step_offset + i) < float(pi):
            est += float(v) / float(pi)
    contract = EstimatorContract(
        kind=EstimatorKind.HORVITZ_THOMPSON,
        exact_expectation=exact_sum,
        exact_variance=var,
        hoeffding_bound_range=sum(abs(float(v) / float(pi)) for pi, v in zip(pis, v_fr) if v != 0),
        num_samples=1,
        reproducible_streams=(stream,),
        mathematically_unbiased=True,
        fp_impl_error_ulp=len(values),
    )
    return est, contract


def evaluate_stratified_estimator(
    strata_indices: Sequence[Sequence[int]],
    values: Sequence[float],
    streams: Sequence[RandomStream],
    samples_per_stratum: int,
    *,
    step_offset: int = 0,
) -> Tuple[float, EstimatorContract]:
    """Stratified sampling estimator over disjoint strata covering `0..len(values)-1`."""
    ok_ind, err_ind = check_streams_independent(streams)
    if not ok_ind:
        raise ValueError(err_ind)
    if len(strata_indices) != len(streams):
        raise ValueError("One independent stream required per stratum")
    seen: set[int] = set()
    for st in strata_indices:
        if not st:
            raise ValueError("Empty stratum not allowed")
        for i in st:
            if i in seen or i < 0 or i >= len(values):
                raise ValueError(f"Strata must be disjoint valid indices; invalid/duplicate {i}")
            seen.add(i)
    if len(seen) != len(values):
        raise ValueError("Strata do not cover all indices")

    total_est = 0.0
    total_var = Fraction(0)
    exact_sum = sum((Fraction(repr(float(v))) for v in values), Fraction(0))
    for st, stream in zip(strata_indices, streams):
        m = len(st)
        unif = DiscreteDistribution(probs=tuple(Fraction(1, m) for _ in range(m)))
        st_vals = [float(values[i]) for i in st]
        e_st, c_st = evaluate_importance_estimator(unif, st_vals, stream, samples_per_stratum, step_offset=step_offset)
        total_est += e_st
        assert c_st.exact_variance is not None
        total_var += c_st.exact_variance

    contract = EstimatorContract(
        kind=EstimatorKind.STRATIFIED_IMPORTANCE,
        exact_expectation=exact_sum,
        exact_variance=total_var,
        hoeffding_bound_range=None,
        num_samples=samples_per_stratum * len(strata_indices),
        reproducible_streams=tuple(streams),
        mathematically_unbiased=True,
        fp_impl_error_ulp=max(2, samples_per_stratum * len(strata_indices)),
    )
    return total_est, contract


def evaluate_control_variate_estimator(
    dist: DiscreteDistribution,
    f_values: Sequence[float],
    g_values: Sequence[float],
    c_coeff: float,
    stream: RandomStream,
    num_samples: int,
    *,
    step_offset: int = 0,
) -> Tuple[float, EstimatorContract]:
    """Control variate estimator `f_hat + c * (mu_g - g_hat)` using shared samples."""
    ok, err = dist.validate()
    if not ok:
        raise ValueError(err)
    sok, serr = dist.check_support(f_values)
    if not sok:
        raise ValueError(serr)
    sok_g, serr_g = dist.check_support(g_values)
    if not sok_g:
        raise ValueError(serr_g)
    mu_f = sum((Fraction(repr(float(v))) for v in f_values), Fraction(0))
    mu_g = sum((Fraction(repr(float(v))) for v in g_values), Fraction(0))
    c_fr = Fraction(repr(float(c_coeff)))
    idxs = dist.sample_with_replacement(stream, num_samples, step_offset=step_offset)
    f_hat = sum(float(f_values[i]) / float(dist.probs[i]) for i in idxs) / float(num_samples)
    g_hat = sum(float(g_values[i]) / float(dist.probs[i]) for i in idxs) / float(num_samples)
    est = f_hat + float(c_coeff) * (float(mu_g) - g_hat)

    # Exact variance of single draw Y = (f_i - c g_i)/p_i + c mu_g
    y_vals = [
        (Fraction(0) if (f == 0 and g == 0) else (Fraction(repr(float(f))) - c_fr * Fraction(repr(float(g)))) / p) + c_fr * mu_g
        for p, f, g in zip(dist.probs, f_values, g_values)
    ]
    e_y2 = sum((p * y * y for p, y in zip(dist.probs, y_vals)), Fraction(0))
    var_avg = (e_y2 - mu_f * mu_f) / num_samples
    contract = EstimatorContract(
        kind=EstimatorKind.CONTROL_VARIATE,
        exact_expectation=mu_f,
        exact_variance=var_avg,
        hoeffding_bound_range=None,
        num_samples=num_samples,
        reproducible_streams=(stream,),
        mathematically_unbiased=True,
        fp_impl_error_ulp=max(4, num_samples * 2),
    )
    return est, contract


def evaluate_antithetic_estimator(
    fn: Callable[[float], float],
    stream: RandomStream,
    num_pairs: int,
    *,
    step_offset: int = 0,
) -> float:
    """Antithetic variate estimator `(1/M) * sum_{m=0..M-1} 0.5 * (fn(u_m) + fn(1 - u_m))`."""
    if num_pairs <= 0:
        raise ValueError("num_pairs must be positive")
    acc = 0.0
    for m in range(num_pairs):
        u = stream.u01(step_offset + m)
        acc += 0.5 * (fn(u) + fn(1.0 - u))
    return acc / float(num_pairs)


# ---------------------------------------------------------------------------
# 4. Executable Randomized Bean Forward & Backward Matrix Estimator Generators
# ---------------------------------------------------------------------------

def build_importance_sparse_matmul_bean(*, name: str = "importance_sparse_matmul") -> str:
    """Real executable Bean randomized importance-weighted sparse matmul estimator:
        C_hat[m, n] = (1 / S) * sum_{s in 0..S} (A[m, KIdx[s]] * W[n, KIdx[s]]) * InvProb[s]
    where `KIdx[s]` are sampled from proposal distribution `p_k` and `InvProb[s] = 1 / p_{KIdx[s]}`.
    Physically skips all `K - S` unsampled K coordinates!"""
    return f"""
bean {name}(
    A: f32[M, K],
    W: f32[N, K],
    KIdx: i32[S],
    InvProb: f32[S]
) -> (C: f32[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let raw = tile_fold s in 0..S using Sum {{
        let k = clamp_idx(KIdx[s], K)
        (A[m, k] * W[n, k]) * InvProb[s]
      }}
      C[m, n] := raw / f32(S)
    }}
  }}
}}
""".strip()


def build_importance_sparse_matmul_bwd_bean(*, name: str = "importance_sparse_matmul_bwd_da") -> str:
    """Real executable Bean randomized sparse backward gradient estimator wrt `A`:
        dA_hat[m, KIdx[s]] += (InvProb[s] / S) * sum_n dC[m, n] * W[n, KIdx[s]]
    Unbiased estimator of the true dense gradient `dA = dC @ W`, physically touching
    ONLY the `S` sampled K coordinates!"""
    return f"""
bean {name}(
    dC: f32[M, N],
    W: f32[N, K],
    KIdx: i32[S],
    InvProb: f32[S]
) -> (dA: f32[M, K]) {{
  par m in 0..M {{
    par s in 0..S {{
      let k = clamp_idx(KIdx[s], K)
      let scale = InvProb[s] / f32(S)
      let g = tile_fold n in 0..N using Sum {{
        dC[m, n] * W[n, k]
      }}
      scatter_add dA[m, k] += g * scale
    }}
  }}
}}
""".strip()


# ---------------------------------------------------------------------------
# 5. Lean 4 Machine-Checked Unbiasedness Certification (`Bean.Verified.Stochastic`)
# ---------------------------------------------------------------------------

def _frac_to_ratq_lean(f: Fraction) -> str:
    return f"⟨{_lean_int(f.numerator)}, {int(f.denominator)}⟩"


@dataclass(frozen=True)
class StochasticCertResult:
    ok: bool
    kind: EstimatorKind
    axioms: List[str] = field(default_factory=list)
    fp_impl_error_ulp: int = 0
    error: str = ""
    lean_source: str = ""


def certify_sparse_estimator_lean(
    kind: EstimatorKind,
    probs: Sequence[Union[Fraction, float]],
    values: Sequence[Union[Fraction, float]],
    claimed_weights: Sequence[Union[Fraction, float]],
    streams: Sequence[RandomStream],
    num_samples: int,
    *,
    fp_impl_error_ulp: int = 4,
    lean_dir: Optional[Union[str, Path]] = None,
    timeout_s: int = 60,
) -> StochasticCertResult:
    """Machine-check an importance-weighted or Horvitz-Thompson sparse estimator in Lean 4
    (`Bean.Verified.Stochastic.validateSparseEstimatorCert_sound`).

    Rejects:
      - Invalid probability distributions (negative or sum != 1)
      - Missing support (`val_i != 0` with `p_i == 0`)
      - Incorrect importance weights / inclusion probabilities (`p_i * w_i != 1`)
      - Unjustified independence assumptions (aliased `(seed, stream_id)` streams)
    """
    p_fr = [x if isinstance(x, Fraction) else Fraction(repr(float(x))) for x in probs]
    v_fr = [x if isinstance(x, Fraction) else Fraction(repr(float(x))) for x in values]
    w_fr = [x if isinstance(x, Fraction) else Fraction(repr(float(x))) for x in claimed_weights]

    thm = "bean_stochastic_estimator_unbiased"
    lean_src = "\n".join([
        "import Bean.Verified.Stochastic",
        "open Bean.Verified.Stochastic",
        "",
        "def estCert : SparseEstimatorCertificate := {",
        f"  kind := {kind.to_lean()},",
        f"  probs := {_lean_list([_frac_to_ratq_lean(f) for f in p_fr])},",
        f"  values := {_lean_list([_frac_to_ratq_lean(f) for f in v_fr])},",
        f"  claimedWeights := {_lean_list([_frac_to_ratq_lean(f) for f in w_fr])},",
        f"  streams := {_lean_list([s.to_lean() for s in streams])},",
        f"  numSamples := {int(num_samples)},",
        f"  fpImplErrorUlp := {int(fp_impl_error_ulp)}",
        "}",
        "",
        "theorem estCert_valid : validateSparseEstimatorCert estCert = true := by decide",
        "",
        f"def {thm} := validateSparseEstimatorCert_sound estCert estCert_valid",
        "",
        f"#print axioms {thm}",
        "",
    ])
    ok, axioms, err = _run_lean_certificate(lean_src, thm, timeout_s=timeout_s, lean_dir=lean_dir)
    return StochasticCertResult(
        ok=ok,
        kind=kind,
        axioms=axioms,
        fp_impl_error_ulp=fp_impl_error_ulp,
        error=err,
        lean_source=lean_src,
    )


__all__ = [
    "counter_u01",
    "counter_idx",
    "counter_idx_unbiased",
    "quantization_bias_bound",
    "RandomStream",
    "check_streams_independent",
    "EstimatorKind",
    "DiscreteDistribution",
    "mutate_sampling_distribution",
    "EstimatorContract",
    "evaluate_importance_estimator",
    "evaluate_horvitz_thompson",
    "evaluate_stratified_estimator",
    "evaluate_control_variate_estimator",
    "evaluate_antithetic_estimator",
    "build_importance_sparse_matmul_bean",
    "build_importance_sparse_matmul_bwd_bean",
    "StochasticCertResult",
    "certify_sparse_estimator_lean",
]
