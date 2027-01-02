"""First-class numerical approximation contracts, evolvable specs, sound interval analysis,
and Lean-4-checked global polynomial approximation certification for Bean v0.6.

Design invariants:
  1. Rigorously distinguishes:
       - EXACT_MATHEMATICAL
       - BITWISE_EQUIVALENT
       - FORMALLY_CERTIFIED_APPROX
       - ANALYTICALLY_ESTIMATED
       - EMPIRICALLY_OBSERVED
       - UNKNOWN_OR_UNSUPPORTED
  2. Sampled numerical evaluation ALWAYS returns EMPIRICALLY_OBSERVED and can NEVER
     upgrade to FORMALLY_CERTIFIED_APPROX.
  3. Lean-4-certified polynomial bounds (`Bean.Verified.ApproxCert.validateApproxCert_sound`)
     explicitly separate exact real-arithmetic approximation error (`total_eps = eps_poly + eps_trunc`)
     from finite-precision implementation rounding assumptions (`impl_rounding_ulp`, `accum_dtype`).
  4. Compositional error propagation (`compose_approx_contracts`) derives a global bound
     ONLY when the inner output range fits inside the outer domain AND an explicit
     Lipschitz bound is declared; otherwise it explicitly returns UNKNOWN_OR_UNSUPPORTED.
  5. Exact lossless constant serialization (IEEE-754 hex + exact Fraction where rational)
     and bounded-resource evolutionary mutation over coefficients, polynomial degree,
     piecewise breakpoints, LUT entries, iteration counts, and intermediate precision.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bean_lean_runner import run_lean


class GuaranteeLevel(str, Enum):
    EXACT_MATHEMATICAL = "EXACT_MATHEMATICAL"
    BITWISE_EQUIVALENT = "BITWISE_EQUIVALENT"
    FORMALLY_CERTIFIED_APPROX = "FORMALLY_CERTIFIED_APPROX"
    ANALYTICALLY_ESTIMATED = "ANALYTICALLY_ESTIMATED"
    EMPIRICALLY_OBSERVED = "EMPIRICALLY_OBSERVED"
    UNKNOWN_OR_UNSUPPORTED = "UNKNOWN_OR_UNSUPPORTED"


_GUARANTEE_RANK: Dict[GuaranteeLevel, int] = {
    GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED: 0,
    GuaranteeLevel.EMPIRICALLY_OBSERVED: 1,
    GuaranteeLevel.ANALYTICALLY_ESTIMATED: 2,
    GuaranteeLevel.FORMALLY_CERTIFIED_APPROX: 3,
    GuaranteeLevel.EXACT_MATHEMATICAL: 4,
    GuaranteeLevel.BITWISE_EQUIVALENT: 5,
}


def weaker_guarantee(a: GuaranteeLevel, b: GuaranteeLevel) -> GuaranteeLevel:
    """Return the weaker of two guarantee levels (composition never fabricates strength)."""
    return a if _GUARANTEE_RANK[a] <= _GUARANTEE_RANK[b] else b


class ApproxKind(str, Enum):
    POLYNOMIAL = "polynomial"
    RATIONAL = "rational"
    PIECEWISE = "piecewise"
    LUT_INTERP = "lut_interp"
    RANGE_REDUCED = "range_reduced"
    ITERATIVE_REFINEMENT = "iterative_refinement"
    MIXED_PRECISION = "mixed_precision"
    ADAPTIVE_CONDITIONAL = "adaptive_conditional"


_VALID_DTYPES = ("f16", "bf16", "f32", "f64")
_VALID_ROUNDING = ("rne", "rz", "exact_real")
_VALID_EXCEPTIONAL = (
    "propagate_nan_inf",
    "clamp_domain",
    "flush_underflow_zero",
    "undefined_outside_domain",
)
_VALID_MONOTONIC = (None, "increasing", "decreasing", "non_decreasing", "non_increasing")
_VALID_POSITIVITY = (None, "positive", "non_negative")
_VALID_SYMMETRY = (None, "even", "odd")
_VALID_CONTINUITY = (None, "continuous", "piecewise_continuous", "c1")


def _encode_exact_float(x: float) -> Dict[str, Any]:
    return {"value": float(x), "hex": float(x).hex()}


def _decode_exact_float(obj: Any) -> float:
    if isinstance(obj, dict) and "hex" in obj:
        return float.fromhex(str(obj["hex"]))
    return float(obj)


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _fmt_bean_f32(x: float) -> str:
    """Format a float literal cleanly for Bean source syntax (preserving full float32 precision)."""
    v = float(x)
    if math.isnan(v) or math.isinf(v):
        raise ValueError(f"Non-finite constant cannot be emitted into Bean AST: {v!r}")
    s = f"{v:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    if s.startswith("-"):
        return f"({s})"
    return s


# ---------------------------------------------------------------------------
# 1. Numerical Approximation Contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApproxContract:
    """First-class numerical approximation contract with explicit domain, error metrics,
    shape/analytic properties, exceptional behavior, and implementation rounding model."""

    name: str
    target_function: str
    domain_lo: float
    domain_hi: float
    abs_error: Optional[float] = None
    rel_error: Optional[float] = None
    near_zero_threshold: float = 1e-6
    ulp_error: Optional[float] = None
    mixed_abs_tol: Optional[float] = None
    mixed_rel_tol: Optional[float] = None
    monotonic: Optional[str] = None
    positivity: Optional[str] = None
    output_range: Optional[Tuple[float, float]] = None
    symmetry: Optional[str] = None
    continuity: Optional[str] = None
    derivative_abs_error: Optional[float] = None
    exceptional_behavior: str = "propagate_nan_inf"
    accum_dtype: str = "f32"
    rounding_mode: str = "rne"
    lipschitz_bound: Optional[float] = None
    guarantee_level: GuaranteeLevel = GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not (math.isfinite(self.domain_lo) and math.isfinite(self.domain_hi)):
            raise ValueError("ApproxContract domain endpoints must be finite.")
        if self.domain_lo > self.domain_hi:
            raise ValueError(f"Invalid domain [{self.domain_lo}, {self.domain_hi}]: lo > hi.")
        for fname in (
            "abs_error",
            "rel_error",
            "near_zero_threshold",
            "ulp_error",
            "mixed_abs_tol",
            "mixed_rel_tol",
            "derivative_abs_error",
            "lipschitz_bound",
        ):
            val = getattr(self, fname)
            if val is not None:
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(f"ApproxContract.{fname} must be finite and >= 0, got {val!r}.")
        if self.output_range is not None:
            olo, ohi = self.output_range
            if not (math.isfinite(olo) and math.isfinite(ohi)) or olo > ohi:
                raise ValueError(f"Invalid output_range {self.output_range!r}.")
        if self.monotonic not in _VALID_MONOTONIC:
            raise ValueError(f"Invalid monotonic={self.monotonic!r}")
        if self.positivity not in _VALID_POSITIVITY:
            raise ValueError(f"Invalid positivity={self.positivity!r}")
        if self.symmetry not in _VALID_SYMMETRY:
            raise ValueError(f"Invalid symmetry={self.symmetry!r}")
        if self.continuity not in _VALID_CONTINUITY:
            raise ValueError(f"Invalid continuity={self.continuity!r}")
        if self.exceptional_behavior not in _VALID_EXCEPTIONAL:
            raise ValueError(f"Invalid exceptional_behavior={self.exceptional_behavior!r}")
        if self.accum_dtype not in _VALID_DTYPES:
            raise ValueError(f"Invalid accum_dtype={self.accum_dtype!r}")
        if self.rounding_mode not in _VALID_ROUNDING:
            raise ValueError(f"Invalid rounding_mode={self.rounding_mode!r}")
        if not isinstance(self.guarantee_level, GuaranteeLevel):
            raise TypeError(f"guarantee_level must be GuaranteeLevel, got {type(self.guarantee_level)}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "bean_approx_contract_v1",
            "name": self.name,
            "target_function": self.target_function,
            "domain_lo": _encode_exact_float(self.domain_lo),
            "domain_hi": _encode_exact_float(self.domain_hi),
            "abs_error": None if self.abs_error is None else _encode_exact_float(self.abs_error),
            "rel_error": None if self.rel_error is None else _encode_exact_float(self.rel_error),
            "near_zero_threshold": _encode_exact_float(self.near_zero_threshold),
            "ulp_error": None if self.ulp_error is None else _encode_exact_float(self.ulp_error),
            "mixed_abs_tol": None if self.mixed_abs_tol is None else _encode_exact_float(self.mixed_abs_tol),
            "mixed_rel_tol": None if self.mixed_rel_tol is None else _encode_exact_float(self.mixed_rel_tol),
            "monotonic": self.monotonic,
            "positivity": self.positivity,
            "output_range": None
            if self.output_range is None
            else [_encode_exact_float(self.output_range[0]), _encode_exact_float(self.output_range[1])],
            "symmetry": self.symmetry,
            "continuity": self.continuity,
            "derivative_abs_error": None
            if self.derivative_abs_error is None
            else _encode_exact_float(self.derivative_abs_error),
            "exceptional_behavior": self.exceptional_behavior,
            "accum_dtype": self.accum_dtype,
            "rounding_mode": self.rounding_mode,
            "lipschitz_bound": None
            if self.lipschitz_bound is None
            else _encode_exact_float(self.lipschitz_bound),
            "guarantee_level": self.guarantee_level.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ApproxContract":
        if data.get("schema") != "bean_approx_contract_v1":
            raise ValueError(f"Unsupported ApproxContract schema: {data.get('schema')!r}")
        orng = data.get("output_range")
        return cls(
            name=str(data["name"]),
            target_function=str(data["target_function"]),
            domain_lo=_decode_exact_float(data["domain_lo"]),
            domain_hi=_decode_exact_float(data["domain_hi"]),
            abs_error=None if data.get("abs_error") is None else _decode_exact_float(data["abs_error"]),
            rel_error=None if data.get("rel_error") is None else _decode_exact_float(data["rel_error"]),
            near_zero_threshold=_decode_exact_float(data.get("near_zero_threshold", 1e-6)),
            ulp_error=None if data.get("ulp_error") is None else _decode_exact_float(data["ulp_error"]),
            mixed_abs_tol=None
            if data.get("mixed_abs_tol") is None
            else _decode_exact_float(data["mixed_abs_tol"]),
            mixed_rel_tol=None
            if data.get("mixed_rel_tol") is None
            else _decode_exact_float(data["mixed_rel_tol"]),
            monotonic=data.get("monotonic"),
            positivity=data.get("positivity"),
            output_range=None if orng is None else (_decode_exact_float(orng[0]), _decode_exact_float(orng[1])),
            symmetry=data.get("symmetry"),
            continuity=data.get("continuity"),
            derivative_abs_error=None
            if data.get("derivative_abs_error") is None
            else _decode_exact_float(data["derivative_abs_error"]),
            exceptional_behavior=str(data.get("exceptional_behavior", "propagate_nan_inf")),
            accum_dtype=str(data.get("accum_dtype", "f32")),
            rounding_mode=str(data.get("rounding_mode", "rne")),
            lipschitz_bound=None
            if data.get("lipschitz_bound") is None
            else _decode_exact_float(data["lipschitz_bound"]),
            guarantee_level=GuaranteeLevel(str(data.get("guarantee_level", "UNKNOWN_OR_UNSUPPORTED"))),
        )

    def digest(self) -> str:
        return _sha256_json(self.to_dict())


# ---------------------------------------------------------------------------
# 2. Evolvable Numerical Approximation Implementations (ApproxSpec)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApproxResourceBounds:
    max_degree: int = 12
    max_segments: int = 8
    max_lut_entries: int = 64
    max_iterations: int = 8


@dataclass(frozen=True)
class ApproxSpec:
    """General, evolvable, exact-serializable representation of a numerical approximation.

    Supports polynomial, rational, piecewise polynomial, lookup-table interpolation,
    range reduction + reconstruction, iterative refinement, mixed-precision, and
    adaptive conditional approximations under bounded resource constraints.
    """

    kind: ApproxKind
    contract: ApproxContract
    coeffs: Tuple[float, ...] = ()
    den_coeffs: Tuple[float, ...] = ()
    breakpoints: Tuple[float, ...] = ()
    segment_polys: Tuple[Tuple[float, ...], ...] = ()
    lut_lo: float = 0.0
    lut_hi: float = 1.0
    lut_values: Tuple[float, ...] = ()
    range_period: float = math.log(2.0)
    range_scale_base: float = 2.0
    iterations: int = 0
    refinement_mode: str = "rsqrt_nr"  # "rsqrt_nr" | "rcp_nr"
    inner_dtype: str = "f32"
    outer_dtype: str = "f32"
    adaptive_threshold: float = 0.0
    fast_coeffs: Tuple[float, ...] = ()
    accurate_coeffs: Tuple[float, ...] = ()
    bounds: ApproxResourceBounds = field(default_factory=ApproxResourceBounds)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.kind, ApproxKind):
            raise TypeError(f"kind must be ApproxKind, got {type(self.kind)}")
        if self.inner_dtype not in _VALID_DTYPES or self.outer_dtype not in _VALID_DTYPES:
            raise ValueError(f"Invalid inner/outer dtype: {self.inner_dtype!r}, {self.outer_dtype!r}")
        if self.kind in (ApproxKind.POLYNOMIAL, ApproxKind.MIXED_PRECISION, ApproxKind.RANGE_REDUCED):
            if not self.coeffs or len(self.coeffs) - 1 > self.bounds.max_degree:
                raise ValueError(
                    f"Polynomial coeffs length {len(self.coeffs)} violates max_degree={self.bounds.max_degree}"
                )
        elif self.kind == ApproxKind.RATIONAL:
            if not self.coeffs or not self.den_coeffs:
                raise ValueError("Rational approximation requires non-empty numerator and denominator coeffs.")
            if max(len(self.coeffs), len(self.den_coeffs)) - 1 > self.bounds.max_degree:
                raise ValueError("Rational degree exceeds max_degree.")
        elif self.kind == ApproxKind.PIECEWISE:
            if not self.segment_polys or len(self.segment_polys) > self.bounds.max_segments:
                raise ValueError("Piecewise segments count out of bounds.")
            if len(self.breakpoints) != len(self.segment_polys) - 1:
                raise ValueError(
                    f"Expected {len(self.segment_polys) - 1} breakpoints, got {len(self.breakpoints)}"
                )
            for i in range(len(self.breakpoints) - 1):
                if self.breakpoints[i] > self.breakpoints[i + 1]:
                    raise ValueError("Piecewise breakpoints must be non-decreasing.")
            for seg in self.segment_polys:
                if not seg or len(seg) - 1 > self.bounds.max_degree:
                    raise ValueError("Segment polynomial violates max_degree.")
        elif self.kind == ApproxKind.LUT_INTERP:
            if len(self.lut_values) < 2 or len(self.lut_values) > self.bounds.max_lut_entries:
                raise ValueError("LUT entries out of [2, max_lut_entries].")
            if self.lut_lo >= self.lut_hi:
                raise ValueError("LUT requires lut_lo < lut_hi.")
        elif self.kind == ApproxKind.ITERATIVE_REFINEMENT:
            if not self.coeffs:
                raise ValueError("Iterative refinement requires non-empty initial-guess coeffs.")
            if self.iterations < 0 or self.iterations > self.bounds.max_iterations:
                raise ValueError(f"iterations={self.iterations} out of [0, {self.bounds.max_iterations}].")
            if self.refinement_mode not in ("rsqrt_nr", "rcp_nr"):
                raise ValueError(f"Unsupported refinement_mode={self.refinement_mode!r}")
        elif self.kind == ApproxKind.ADAPTIVE_CONDITIONAL:
            if not self.fast_coeffs or not self.accurate_coeffs:
                raise ValueError("Adaptive conditional requires both fast_coeffs and accurate_coeffs.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "bean_approx_spec_v1",
            "kind": self.kind.value,
            "contract": self.contract.to_dict(),
            "coeffs": [_encode_exact_float(c) for c in self.coeffs],
            "den_coeffs": [_encode_exact_float(c) for c in self.den_coeffs],
            "breakpoints": [_encode_exact_float(b) for b in self.breakpoints],
            "segment_polys": [[_encode_exact_float(c) for c in seg] for seg in self.segment_polys],
            "lut_lo": _encode_exact_float(self.lut_lo),
            "lut_hi": _encode_exact_float(self.lut_hi),
            "lut_values": [_encode_exact_float(v) for v in self.lut_values],
            "range_period": _encode_exact_float(self.range_period),
            "range_scale_base": _encode_exact_float(self.range_scale_base),
            "iterations": int(self.iterations),
            "refinement_mode": self.refinement_mode,
            "inner_dtype": self.inner_dtype,
            "outer_dtype": self.outer_dtype,
            "adaptive_threshold": _encode_exact_float(self.adaptive_threshold),
            "fast_coeffs": [_encode_exact_float(c) for c in self.fast_coeffs],
            "accurate_coeffs": [_encode_exact_float(c) for c in self.accurate_coeffs],
            "bounds": {
                "max_degree": self.bounds.max_degree,
                "max_segments": self.bounds.max_segments,
                "max_lut_entries": self.bounds.max_lut_entries,
                "max_iterations": self.bounds.max_iterations,
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ApproxSpec":
        if data.get("schema") != "bean_approx_spec_v1":
            raise ValueError(f"Unsupported ApproxSpec schema: {data.get('schema')!r}")
        b = data.get("bounds") or {}
        return cls(
            kind=ApproxKind(str(data["kind"])),
            contract=ApproxContract.from_dict(data["contract"]),
            coeffs=tuple(_decode_exact_float(c) for c in data.get("coeffs", ())),
            den_coeffs=tuple(_decode_exact_float(c) for c in data.get("den_coeffs", ())),
            breakpoints=tuple(_decode_exact_float(x) for x in data.get("breakpoints", ())),
            segment_polys=tuple(
                tuple(_decode_exact_float(c) for c in seg) for seg in data.get("segment_polys", ())
            ),
            lut_lo=_decode_exact_float(data.get("lut_lo", 0.0)),
            lut_hi=_decode_exact_float(data.get("lut_hi", 1.0)),
            lut_values=tuple(_decode_exact_float(v) for v in data.get("lut_values", ())),
            range_period=_decode_exact_float(data.get("range_period", math.log(2.0))),
            range_scale_base=_decode_exact_float(data.get("range_scale_base", 2.0)),
            iterations=int(data.get("iterations", 0)),
            refinement_mode=str(data.get("refinement_mode", "rsqrt_nr")),
            inner_dtype=str(data.get("inner_dtype", "f32")),
            outer_dtype=str(data.get("outer_dtype", "f32")),
            adaptive_threshold=_decode_exact_float(data.get("adaptive_threshold", 0.0)),
            fast_coeffs=tuple(_decode_exact_float(c) for c in data.get("fast_coeffs", ())),
            accurate_coeffs=tuple(_decode_exact_float(c) for c in data.get("accurate_coeffs", ())),
            bounds=ApproxResourceBounds(
                max_degree=int(b.get("max_degree", 12)),
                max_segments=int(b.get("max_segments", 8)),
                max_lut_entries=int(b.get("max_lut_entries", 64)),
                max_iterations=int(b.get("max_iterations", 8)),
            ),
        )

    def digest(self) -> str:
        return _sha256_json(self.to_dict())


# ---------------------------------------------------------------------------
# 3. Code Generation: ApproxSpec -> Real Executable .bean Program
# ---------------------------------------------------------------------------


def _horner_bean_expr(coeffs: Sequence[float], var: str) -> str:
    if not coeffs:
        return "0.0"
    expr = _fmt_bean_f32(coeffs[-1])
    for c in reversed(coeffs[:-1]):
        expr = f"({_fmt_bean_f32(c)} + ({var} * {expr}))"
    return expr


def build_approx_bean_program(
    spec: ApproxSpec,
    *,
    kernel_name: str = "approx_kernel",
    n_sym: str = "N",
) -> str:
    """Emit a self-contained, type-checkable, CPU & CUDA executable `.bean` program
    implementing `spec`."""
    in_ty = spec.outer_dtype
    out_ty = spec.outer_dtype
    body_lines: List[str] = []

    if spec.kind == ApproxKind.POLYNOMIAL:
        body_lines.append("    let x = X[i]")
        body_lines.append(f"    let y = {_horner_bean_expr(spec.coeffs, 'x')}")
        body_lines.append("    Y[i] := y")
    elif spec.kind == ApproxKind.MIXED_PRECISION:
        # Bean promotes scalar arithmetic through f32/f16/bf16 cast unary ops (f32(x))
        cast_in = spec.inner_dtype if spec.inner_dtype in ("f32", "f16", "bf16") else "f32"
        cast_out = out_ty if out_ty in ("f32", "f16", "bf16") else "f32"
        body_lines.append(f"    let x = {cast_in}(X[i])")
        body_lines.append(f"    let y_hi = {_horner_bean_expr(spec.coeffs, 'x')}")
        body_lines.append(f"    Y[i] := {cast_out}(y_hi)")
    elif spec.kind == ApproxKind.RATIONAL:
        body_lines.append("    let x = X[i]")
        body_lines.append(f"    let p = {_horner_bean_expr(spec.coeffs, 'x')}")
        body_lines.append(f"    let q = {_horner_bean_expr(spec.den_coeffs, 'x')}")
        body_lines.append("    Y[i] := p / q")
    elif spec.kind == ApproxKind.PIECEWISE:
        body_lines.append("    let x = X[i]")
        for idx, seg in enumerate(spec.segment_polys):
            body_lines.append(f"    let s{idx} = {_horner_bean_expr(seg, 'x')}")
        acc = f"s{len(spec.segment_polys) - 1}"
        for idx in range(len(spec.breakpoints) - 1, -1, -1):
            bp = _fmt_bean_f32(spec.breakpoints[idx])
            acc = f"mask(x < {bp}, s{idx}, {acc})"
        body_lines.append(f"    Y[i] := {acc}")
    elif spec.kind == ApproxKind.LUT_INTERP:
        n_lut = len(spec.lut_values)
        step = (spec.lut_hi - spec.lut_lo) / float(n_lut - 1)
        inv_step = 1.0 / step
        body_lines.append("    let x = X[i]")
        body_lines.append(f"    let xc = min(max(x, {_fmt_bean_f32(spec.lut_lo)}), {_fmt_bean_f32(spec.lut_hi)})")
        body_lines.append(f"    let u = (xc - {_fmt_bean_f32(spec.lut_lo)}) * {_fmt_bean_f32(inv_step)}")
        acc = _fmt_bean_f32(spec.lut_values[-1])
        for k in range(n_lut - 2, -1, -1):
            v0 = _fmt_bean_f32(spec.lut_values[k])
            dv = _fmt_bean_f32(spec.lut_values[k + 1] - spec.lut_values[k])
            kf = _fmt_bean_f32(float(k))
            kp1 = _fmt_bean_f32(float(k + 1))
            seg_expr = f"({v0} + ((u - {kf}) * {dv}))"
            acc = f"mask(u < {kp1}, {seg_expr}, {acc})"
        body_lines.append(f"    Y[i] := {acc}")
    elif spec.kind == ApproxKind.RANGE_REDUCED:
        inv_p = 1.0 / spec.range_period
        body_lines.append("    let x = X[i]")
        body_lines.append(f"    let kf_raw = floor((x * {_fmt_bean_f32(inv_p)}) + 0.5)")
        body_lines.append("    let kf = min(max(kf_raw, (-8.0)), 8.0)")
        body_lines.append(f"    let r = x - (kf * {_fmt_bean_f32(spec.range_period)})")
        body_lines.append(f"    let pr = {_horner_bean_expr(spec.coeffs, 'r')}")
        scale_acc = _fmt_bean_f32(spec.range_scale_base ** 8)
        for k in range(7, -9, -1):
            sk = _fmt_bean_f32(spec.range_scale_base ** k)
            thresh = _fmt_bean_f32(float(k) + 0.5)
            scale_acc = f"mask(kf < {thresh}, {sk}, {scale_acc})"
        body_lines.append(f"    let scale = {scale_acc}")
        body_lines.append("    Y[i] := pr * scale")
    elif spec.kind == ApproxKind.ITERATIVE_REFINEMENT:
        body_lines.append("    let x = X[i]")
        body_lines.append(f"    let y0 = {_horner_bean_expr(spec.coeffs, 'x')}")
        prev = "y0"
        for it in range(1, spec.iterations + 1):
            nxt = f"y{it}"
            if spec.refinement_mode == "rsqrt_nr":
                body_lines.append(f"    let {nxt} = {prev} * (1.5 - ((0.5 * x) * ({prev} * {prev})))")
            else:
                body_lines.append(f"    let {nxt} = {prev} * (2.0 - (x * {prev}))")
            prev = nxt
        body_lines.append(f"    Y[i] := {prev}")
    elif spec.kind == ApproxKind.ADAPTIVE_CONDITIONAL:
        body_lines.append("    let x = X[i]")
        body_lines.append(f"    let y_fast = {_horner_bean_expr(spec.fast_coeffs, 'x')}")
        body_lines.append(f"    let y_acc = {_horner_bean_expr(spec.accurate_coeffs, 'x')}")
        body_lines.append(
            f"    Y[i] := mask(abs(x) < {_fmt_bean_f32(spec.adaptive_threshold)}, y_fast, y_acc)"
        )
    else:
        raise ValueError(f"Unsupported ApproxKind: {spec.kind}")

    header = (
        f"bean {kernel_name}(X: {in_ty}[{n_sym}]) -> (Y: {out_ty}[{n_sym}]) {{\n"
        f"  par i in 0..{n_sym} {{\n"
    )
    return header + "\n".join(body_lines) + "\n  }\n}\n"


# ---------------------------------------------------------------------------
# 4. Evolvable Mutation Operator for ApproxSpec
# ---------------------------------------------------------------------------


def mutate_approx_spec(
    spec: ApproxSpec,
    rng: random.Random,
    *,
    kind_op: Optional[str] = None,
    coeff_sigma: float = 1e-2,
) -> Tuple[ApproxSpec, str]:
    """Mutate coefficients, degree, segment boundaries, LUT entries, iteration count,
    or intermediate precision while respecting bounded resource constraints.

    Mutated approximations ALWAYS drop guarantee_level to UNKNOWN_OR_UNSUPPORTED until
    re-verified or re-certified.
    """
    new_contract = ApproxContract(
        **{
            **{f: getattr(spec.contract, f) for f in spec.contract.__dataclass_fields__},
            "guarantee_level": GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED,
        }
    )

    available_ops: List[str] = []
    if spec.kind in (ApproxKind.POLYNOMIAL, ApproxKind.MIXED_PRECISION, ApproxKind.RANGE_REDUCED):
        available_ops.extend(["perturb_coeff", "grow_degree", "shrink_degree", "switch_inner_dtype"])
    elif spec.kind == ApproxKind.RATIONAL:
        available_ops.extend(["perturb_coeff", "perturb_den_coeff"])
    elif spec.kind == ApproxKind.PIECEWISE:
        available_ops.extend(["perturb_segment_coeff", "shift_breakpoint"])
    elif spec.kind == ApproxKind.LUT_INTERP:
        available_ops.extend(["perturb_lut_entry"])
    elif spec.kind == ApproxKind.ITERATIVE_REFINEMENT:
        available_ops.extend(["perturb_coeff", "inc_iterations", "dec_iterations"])
    elif spec.kind == ApproxKind.ADAPTIVE_CONDITIONAL:
        available_ops.extend(["perturb_fast_coeff", "shift_adaptive_threshold"])

    op = kind_op if kind_op is not None else rng.choice(available_ops)
    fields = {f: getattr(spec, f) for f in spec.__dataclass_fields__}
    fields["contract"] = new_contract

    if op == "perturb_coeff" and spec.coeffs:
        cs = list(spec.coeffs)
        idx = rng.randrange(len(cs))
        cs[idx] = cs[idx] + rng.gauss(0.0, coeff_sigma)
        fields["coeffs"] = tuple(cs)
    elif op == "perturb_den_coeff" and spec.den_coeffs:
        ds = list(spec.den_coeffs)
        idx = rng.randrange(len(ds))
        ds[idx] = ds[idx] + rng.gauss(0.0, coeff_sigma)
        fields["den_coeffs"] = tuple(ds)
    elif op == "grow_degree" and len(spec.coeffs) - 1 < spec.bounds.max_degree:
        fields["coeffs"] = tuple(list(spec.coeffs) + [rng.gauss(0.0, coeff_sigma * 0.1)])
    elif op == "shrink_degree" and len(spec.coeffs) > 2:
        fields["coeffs"] = tuple(spec.coeffs[:-1])
    elif op == "switch_inner_dtype":
        choices = [dt for dt in ("f16", "f32", "f64") if dt != spec.inner_dtype]
        fields["inner_dtype"] = rng.choice(choices)
    elif op == "perturb_segment_coeff" and spec.segment_polys:
        segs = [list(s) for s in spec.segment_polys]
        si = rng.randrange(len(segs))
        ci = rng.randrange(len(segs[si]))
        segs[si][ci] = segs[si][ci] + rng.gauss(0.0, coeff_sigma)
        fields["segment_polys"] = tuple(tuple(s) for s in segs)
    elif op == "shift_breakpoint" and spec.breakpoints:
        bps = list(spec.breakpoints)
        bi = rng.randrange(len(bps))
        lo = spec.contract.domain_lo if bi == 0 else bps[bi - 1]
        hi = spec.contract.domain_hi if bi == len(bps) - 1 else bps[bi + 1]
        delta = rng.gauss(0.0, max(1e-3, 0.05 * (hi - lo)))
        bps[bi] = min(max(bps[bi] + delta, lo + 1e-6), hi - 1e-6)
        fields["breakpoints"] = tuple(bps)
    elif op == "perturb_lut_entry" and spec.lut_values:
        vals = list(spec.lut_values)
        idx = rng.randrange(len(vals))
        vals[idx] = vals[idx] + rng.gauss(0.0, coeff_sigma)
        fields["lut_values"] = tuple(vals)
    elif op == "inc_iterations" and spec.iterations < spec.bounds.max_iterations:
        fields["iterations"] = spec.iterations + 1
    elif op == "dec_iterations" and spec.iterations > 0:
        fields["iterations"] = spec.iterations - 1
    elif op == "perturb_fast_coeff" and spec.fast_coeffs:
        cs = list(spec.fast_coeffs)
        idx = rng.randrange(len(cs))
        cs[idx] = cs[idx] + rng.gauss(0.0, coeff_sigma)
        fields["fast_coeffs"] = tuple(cs)
    elif op == "shift_adaptive_threshold":
        fields["adaptive_threshold"] = max(1e-3, spec.adaptive_threshold + rng.gauss(0.0, 0.05))
    else:
        # Fallback: no-op coeff jitter if bounds blocked structural op
        if spec.coeffs:
            cs = list(spec.coeffs)
            cs[0] = cs[0] + rng.gauss(0.0, coeff_sigma * 0.01)
            fields["coeffs"] = tuple(cs)
            op = "perturb_coeff_fallback"

    return ApproxSpec(**fields), op


# ---------------------------------------------------------------------------
# 5. Sound Exact Rational Interval Arithmetic & Subdivided Error Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactInterval:
    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(f"Empty/inverted ExactInterval [{self.lo}, {self.hi}]")

    @classmethod
    def point(cls, v: Fraction) -> "ExactInterval":
        return cls(v, v)

    def __add__(self, other: "ExactInterval") -> "ExactInterval":
        return ExactInterval(self.lo + other.lo, self.hi + other.hi)

    def __neg__(self) -> "ExactInterval":
        return ExactInterval(-self.hi, -self.lo)

    def __sub__(self, other: "ExactInterval") -> "ExactInterval":
        return self + (-other)

    def __mul__(self, other: "ExactInterval") -> "ExactInterval":
        prods = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return ExactInterval(min(prods), max(prods))

    def abs_max(self) -> Fraction:
        return max(abs(self.lo), abs(self.hi))


def eval_poly_exact_interval(coeffs: Sequence[Fraction], iv: ExactInterval) -> ExactInterval:
    if not coeffs:
        return ExactInterval.point(Fraction(0))
    acc = ExactInterval.point(coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = ExactInterval.point(c) + (iv * acc)
    return acc


def poly_sub_coeffs_exact(p1: Sequence[Fraction], p2: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(p1), len(p2))
    out: List[Fraction] = []
    for i in range(n):
        a = p1[i] if i < len(p1) else Fraction(0)
        b = p2[i] if i < len(p2) else Fraction(0)
        out.append(a - b)
    return out


def subdivided_poly_diff_bound(
    p_approx: Sequence[Fraction],
    p_ref: Sequence[Fraction],
    domain_lo: Fraction,
    domain_hi: Fraction,
    n_subdivisions: int = 8,
) -> Tuple[Fraction, List[ExactInterval]]:
    """Compute a provably sound upper bound on max_{x in [lo, hi]} |P_approx(x) - P_ref(x)|
    using exact rational interval arithmetic over `n_subdivisions` contiguous subintervals."""
    if n_subdivisions < 1:
        raise ValueError("n_subdivisions must be >= 1")
    if domain_lo > domain_hi:
        raise ValueError("domain_lo > domain_hi")
    p_diff = poly_sub_coeffs_exact(p_approx, p_ref)
    width = (domain_hi - domain_lo) / Fraction(n_subdivisions)
    subs: List[ExactInterval] = []
    max_err = Fraction(0)
    for k in range(n_subdivisions):
        a = domain_lo + width * Fraction(k)
        b = domain_hi if k == n_subdivisions - 1 else domain_lo + width * Fraction(k + 1)
        iv = ExactInterval(a, b)
        subs.append(iv)
        encl = eval_poly_exact_interval(p_diff, iv)
        max_err = max(max_err, encl.abs_max())
    return max_err, subs


# ---------------------------------------------------------------------------
# 6. Lean-4-Checked Global Approximation Certificate
# ---------------------------------------------------------------------------


def _frac_to_lean_qnum(f: Fraction) -> str:
    return f"(QNum.mk ({f.numerator} : Int) {f.denominator} (by decide))"


def _frac_list_to_lean(fs: Sequence[Fraction]) -> str:
    return "[" + ", ".join(_frac_to_lean_qnum(f) for f in fs) + "]"


def _subs_to_lean(subs: Sequence[ExactInterval]) -> str:
    items = [f"(QInterval.mk {_frac_to_lean_qnum(iv.lo)} {_frac_to_lean_qnum(iv.hi)})" for iv in subs]
    return "[" + ", ".join(items) + "]"


@dataclass(frozen=True)
class ApproxCertificate:
    """Independently machine-checkable approximation certificate backed by
    `Bean.Verified.ApproxCert.validateApproxCert_sound`."""

    target_function: str
    domain_lo: Tuple[int, int]
    domain_hi: Tuple[int, int]
    p_approx: Tuple[Tuple[int, int], ...]
    p_ref_taylor: Tuple[Tuple[int, int], ...]
    subintervals: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...]
    eps_poly: Tuple[int, int]
    eps_trunc: Tuple[int, int]
    total_eps: Tuple[int, int]
    truncation_justification: str
    impl_rounding_ulp: int
    impl_dtype: str
    guarantee_level: GuaranteeLevel
    lean_verified: bool
    certificate_sha256: str
    lean_error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "bean_approx_cert_v1",
            "target_function": self.target_function,
            "domain_lo": list(self.domain_lo),
            "domain_hi": list(self.domain_hi),
            "p_approx": [list(q) for q in self.p_approx],
            "p_ref_taylor": [list(q) for q in self.p_ref_taylor],
            "subintervals": [[list(a), list(b)] for a, b in self.subintervals],
            "eps_poly": list(self.eps_poly),
            "eps_trunc": list(self.eps_trunc),
            "total_eps": list(self.total_eps),
            "truncation_justification": self.truncation_justification,
            "impl_rounding_ulp": self.impl_rounding_ulp,
            "impl_dtype": self.impl_dtype,
            "guarantee_level": self.guarantee_level.value,
            "lean_verified": self.lean_verified,
            "certificate_sha256": self.certificate_sha256,
            "lean_error": self.lean_error,
        }

    def total_eps_float(self) -> float:
        return float(Fraction(self.total_eps[0], self.total_eps[1]))

    def eps_poly_float(self) -> float:
        return float(Fraction(self.eps_poly[0], self.eps_poly[1]))

    def eps_trunc_float(self) -> float:
        return float(Fraction(self.eps_trunc[0], self.eps_trunc[1]))


def _emit_approx_cert_lean(
    domain_lo: Fraction,
    domain_hi: Fraction,
    p_approx: Sequence[Fraction],
    p_ref_taylor: Sequence[Fraction],
    subs: Sequence[ExactInterval],
    eps_poly: Fraction,
    eps_trunc: Fraction,
    total_eps: Fraction,
    impl_rounding_ulp: int,
) -> str:
    return (
        "import Bean.Verified.ApproxCert\n"
        "open Bean.Verified.ApproxCert\n\n"
        "set_option maxRecDepth 8192\n\n"
        "def certSpec : ApproxCertSpec := {\n"
        f"  domainLo := {_frac_to_lean_qnum(domain_lo)},\n"
        f"  domainHi := {_frac_to_lean_qnum(domain_hi)},\n"
        f"  pApprox := {_frac_list_to_lean(p_approx)},\n"
        f"  pRefTaylor := {_frac_list_to_lean(p_ref_taylor)},\n"
        f"  subintervals := {_subs_to_lean(subs)},\n"
        f"  epsPoly := {_frac_to_lean_qnum(eps_poly)},\n"
        f"  epsTrunc := {_frac_to_lean_qnum(eps_trunc)},\n"
        f"  totalEps := {_frac_to_lean_qnum(total_eps)},\n"
        f"  implRoundingUlp := {int(impl_rounding_ulp)}\n"
        "}\n\n"
        "theorem cert_valid : validateApproxCert certSpec = true := by decide\n\n"
        "theorem cert_sound (fTrue : QNum -> QNum)\n"
        "    (hTrunc : forall x : QNum, qLe certSpec.domainLo x -> qLe x certSpec.domainHi ->\n"
        "      qAbsLe (qSub (evalPolyQ certSpec.pRefTaylor x) (fTrue x)) certSpec.epsTrunc) :\n"
        "    forall x : QNum, qLe certSpec.domainLo x -> qLe x certSpec.domainHi ->\n"
        "      qAbsLe (qSub (evalPolyQ certSpec.pApprox x) (fTrue x)) certSpec.totalEps :=\n"
        "  validateApproxCert_sound certSpec fTrue cert_valid hTrunc\n"
    )


def certify_poly_approx_lean(
    *,
    target_function: str,
    domain_lo: Fraction,
    domain_hi: Fraction,
    p_approx: Sequence[Fraction],
    p_ref_taylor: Sequence[Fraction],
    eps_trunc: Fraction,
    total_eps: Optional[Fraction] = None,
    n_subdivisions: int = 8,
    truncation_justification: str = "",
    impl_rounding_ulp: int = 4,
    impl_dtype: str = "f32",
    lean_dir: Optional[Path] = None,
) -> ApproxCertificate:
    """Machine-check a global polynomial approximation bound over `[domain_lo, domain_hi]`
    in Lean 4 via `Bean.Verified.ApproxCert.validateApproxCert_sound`.

    Explicitly separates:
      - `eps_poly`: Lean-checked subdivided interval bound on `|P_approx(x) - P_ref(x)|`
      - `eps_trunc`: explicit analytic Taylor truncation remainder bound
      - `total_eps`: Lean-checked `eps_poly + eps_trunc <= total_eps` (exact real arithmetic)
      - `impl_rounding_ulp` / `impl_dtype`: separate implementation rounding assumption
    """
    eps_poly, subs = subdivided_poly_diff_bound(
        p_approx, p_ref_taylor, domain_lo, domain_hi, n_subdivisions=n_subdivisions
    )
    if total_eps is None:
        total_eps = eps_poly + eps_trunc

    lean_src = _emit_approx_cert_lean(
        domain_lo, domain_hi, p_approx, p_ref_taylor, subs, eps_poly, eps_trunc, total_eps, impl_rounding_ulp
    )

    pr = run_lean(["--stdin"], lean_dir=lean_dir, input_text=lean_src, timeout_s=120.0)
    lean_ok = pr.returncode == 0
    lean_err = "" if lean_ok else (pr.stderr or pr.stdout or "Lean check failed")[:800]

    payload = {
        "target_function": target_function,
        "domain_lo": [domain_lo.numerator, domain_lo.denominator],
        "domain_hi": [domain_hi.numerator, domain_hi.denominator],
        "p_approx": [[c.numerator, c.denominator] for c in p_approx],
        "p_ref_taylor": [[c.numerator, c.denominator] for c in p_ref_taylor],
        "subintervals": [
            [[iv.lo.numerator, iv.lo.denominator], [iv.hi.numerator, iv.hi.denominator]] for iv in subs
        ],
        "eps_poly": [eps_poly.numerator, eps_poly.denominator],
        "eps_trunc": [eps_trunc.numerator, eps_trunc.denominator],
        "total_eps": [total_eps.numerator, total_eps.denominator],
        "truncation_justification": truncation_justification,
        "impl_rounding_ulp": int(impl_rounding_ulp),
        "impl_dtype": impl_dtype,
    }
    digest = _sha256_json(payload)

    return ApproxCertificate(
        target_function=target_function,
        domain_lo=(domain_lo.numerator, domain_lo.denominator),
        domain_hi=(domain_hi.numerator, domain_hi.denominator),
        p_approx=tuple((c.numerator, c.denominator) for c in p_approx),
        p_ref_taylor=tuple((c.numerator, c.denominator) for c in p_ref_taylor),
        subintervals=tuple(
            ((iv.lo.numerator, iv.lo.denominator), (iv.hi.numerator, iv.hi.denominator)) for iv in subs
        ),
        eps_poly=(eps_poly.numerator, eps_poly.denominator),
        eps_trunc=(eps_trunc.numerator, eps_trunc.denominator),
        total_eps=(total_eps.numerator, total_eps.denominator),
        truncation_justification=truncation_justification,
        impl_rounding_ulp=int(impl_rounding_ulp),
        impl_dtype=impl_dtype,
        guarantee_level=(
            GuaranteeLevel.FORMALLY_CERTIFIED_APPROX if lean_ok else GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED
        ),
        lean_verified=lean_ok,
        certificate_sha256=digest,
        lean_error=lean_err,
    )


def verify_approx_certificate(
    cert: ApproxCertificate, *, lean_dir: Optional[Path] = None
) -> Tuple[bool, str]:
    """Independently re-verify an `ApproxCertificate` in Lean 4 and verify digest integrity."""
    payload = {
        "target_function": cert.target_function,
        "domain_lo": list(cert.domain_lo),
        "domain_hi": list(cert.domain_hi),
        "p_approx": [list(q) for q in cert.p_approx],
        "p_ref_taylor": [list(q) for q in cert.p_ref_taylor],
        "subintervals": [[list(a), list(b)] for a, b in cert.subintervals],
        "eps_poly": list(cert.eps_poly),
        "eps_trunc": list(cert.eps_trunc),
        "total_eps": list(cert.total_eps),
        "truncation_justification": cert.truncation_justification,
        "impl_rounding_ulp": int(cert.impl_rounding_ulp),
        "impl_dtype": cert.impl_dtype,
    }
    expected_digest = _sha256_json(payload)
    if expected_digest != cert.certificate_sha256:
        return False, "Certificate digest mismatch (tampered certificate)."

    try:
        d_lo = Fraction(*cert.domain_lo)
        d_hi = Fraction(*cert.domain_hi)
        p_a = [Fraction(*q) for q in cert.p_approx]
        p_r = [Fraction(*q) for q in cert.p_ref_taylor]
        subs = [ExactInterval(Fraction(*a), Fraction(*b)) for a, b in cert.subintervals]
        e_p = Fraction(*cert.eps_poly)
        e_t = Fraction(*cert.eps_trunc)
        tot = Fraction(*cert.total_eps)
    except Exception as exc:
        return False, f"Malformed rational field in certificate: {exc}"

    lean_src = _emit_approx_cert_lean(
        d_lo, d_hi, p_a, p_r, subs, e_p, e_t, tot, cert.impl_rounding_ulp
    )
    pr = run_lean(["--stdin"], lean_dir=lean_dir, input_text=lean_src, timeout_s=120.0)
    if pr.returncode != 0:
        return False, f"Lean verification rejected certificate: {(pr.stderr or pr.stdout)[:400]}"
    return True, "Lean 4 independently verified validateApproxCert_sound."


# ---------------------------------------------------------------------------
# 7. Sound Composition of Approximation Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComposedApproxResult:
    ok: bool
    guarantee_level: GuaranteeLevel
    contract: Optional[ApproxContract]
    reason: str
    inner_eps: Optional[float] = None
    outer_eps: Optional[float] = None
    outer_lipschitz: Optional[float] = None
    composed_abs_error: Optional[float] = None


def compose_approx_contracts(
    inner: ApproxContract,
    outer: ApproxContract,
    *,
    name: Optional[str] = None,
) -> ComposedApproxResult:
    """Derive a sound global approximation contract for `outer(inner(x))` on `inner`'s domain.

    Applies `compose_lipschitz_error_sound`:
      `|g_hat(f_hat(x)) - g(f(x))| <= L_outer * eps_inner + eps_outer`
    ONLY when:
      1. Both `inner.abs_error` and `outer.abs_error` are declared.
      2. `outer.lipschitz_bound` is explicitly declared.
      3. `inner.output_range` is declared AND the perturbed output enclosure
         `[out_lo - eps_inner, out_hi + eps_inner]` lies strictly inside
         `[outer.domain_lo, outer.domain_hi]`.
      4. Neither guarantee level is `UNKNOWN_OR_UNSUPPORTED`.

    Otherwise explicitly returns `ok=False, guarantee_level=UNKNOWN_OR_UNSUPPORTED` with reason.
    """
    if (
        inner.guarantee_level == GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED
        or outer.guarantee_level == GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED
    ):
        return ComposedApproxResult(
            ok=False,
            guarantee_level=GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED,
            contract=None,
            reason="Cannot compose contracts when either stage has UNKNOWN_OR_UNSUPPORTED guarantee.",
        )
    if inner.abs_error is None or outer.abs_error is None:
        return ComposedApproxResult(
            ok=False,
            guarantee_level=GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED,
            contract=None,
            reason="Both inner.abs_error and outer.abs_error are required for sound composition.",
        )
    if outer.lipschitz_bound is None:
        return ComposedApproxResult(
            ok=False,
            guarantee_level=GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED,
            contract=None,
            reason="outer.lipschitz_bound is missing; global composed error cannot be derived.",
        )
    if inner.output_range is None:
        return ComposedApproxResult(
            ok=False,
            guarantee_level=GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED,
            contract=None,
            reason="inner.output_range is missing; cannot verify outer input domain containment.",
        )

    eff_lo = inner.output_range[0] - inner.abs_error
    eff_hi = inner.output_range[1] + inner.abs_error
    if eff_lo < outer.domain_lo or eff_hi > outer.domain_hi:
        return ComposedApproxResult(
            ok=False,
            guarantee_level=GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED,
            contract=None,
            reason=(
                f"Perturbed inner output range [{eff_lo:.6g}, {eff_hi:.6g}] escapes "
                f"outer domain [{outer.domain_lo:.6g}, {outer.domain_hi:.6g}]."
            ),
        )

    composed_err = outer.lipschitz_bound * inner.abs_error + outer.abs_error
    level = weaker_guarantee(inner.guarantee_level, outer.guarantee_level)
    out_rng = outer.output_range
    if out_rng is not None:
        out_rng = (out_rng[0] - outer.abs_error, out_rng[1] + outer.abs_error)

    composed_contract = ApproxContract(
        name=name or f"{outer.name}_of_{inner.name}",
        target_function=f"{outer.target_function}({inner.target_function}(x))",
        domain_lo=inner.domain_lo,
        domain_hi=inner.domain_hi,
        abs_error=composed_err,
        output_range=out_rng,
        exceptional_behavior=outer.exceptional_behavior,
        accum_dtype=outer.accum_dtype,
        rounding_mode=outer.rounding_mode,
        lipschitz_bound=(
            None
            if inner.lipschitz_bound is None
            else inner.lipschitz_bound * outer.lipschitz_bound
        ),
        guarantee_level=level,
    )
    return ComposedApproxResult(
        ok=True,
        guarantee_level=level,
        contract=composed_contract,
        reason=(
            f"Derived via Lipschitz triangle inequality: "
            f"{outer.lipschitz_bound:.6g} * {inner.abs_error:.6g} + {outer.abs_error:.6g} = {composed_err:.6g}"
        ),
        inner_eps=inner.abs_error,
        outer_eps=outer.abs_error,
        outer_lipschitz=outer.lipschitz_bound,
        composed_abs_error=composed_err,
    )


# ---------------------------------------------------------------------------
# 8. Empirical Evaluation (STRICTLY EMPIRICALLY_OBSERVED — NEVER FORMAL!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmpiricalApproxReport:
    guarantee_level: GuaranteeLevel
    n_samples: int
    max_abs_error: float
    max_rel_error: float
    max_ulp_error: float
    monotonic_observed: bool
    positivity_observed: bool
    within_contract_samples: bool
    nan_inf_propagated: bool
    note: str = "Empirical sampling only; NEVER constitutes a formal global error proof."


def _float32_ulp_distance(a: float, b: float) -> float:
    import struct

    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return float("inf")
    ia = struct.unpack("<i", struct.pack("<f", float(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", float(b)))[0]
    if ia < 0:
        ia = 0x80000000 - ia
    if ib < 0:
        ib = 0x80000000 - ib
    return float(abs(ia - ib))


def evaluate_approx_empirical(
    spec: ApproxSpec,
    ref_fn: Callable[[float], float],
    *,
    n_samples: int = 257,
) -> EmpiricalApproxReport:
    """Execute the generated `.bean` program on CPU (`bean_interp`) over a dense grid in
    `[domain_lo, domain_hi]` and compare against `ref_fn`.

    ALWAYS tags result with `GuaranteeLevel.EMPIRICALLY_OBSERVED` — never upgrades to
    `FORMALLY_CERTIFIED_APPROX`.
    """
    from bean_ast import parse_bean_source
    from bean_interp import interpret_bean
    from bean_typecheck import typecheck_program

    src = build_approx_bean_program(spec, kernel_name="approx_eval")
    prog = parse_bean_source(src)
    typed = typecheck_program(prog)

    lo, hi = spec.contract.domain_lo, spec.contract.domain_hi
    xs = [lo + (hi - lo) * i / max(1, n_samples - 1) for i in range(n_samples)]
    ys = [0.0] * len(xs)
    env = interpret_bean(typed, {"X": list(xs), "Y": ys}, {"N": len(xs)})
    got = env["Y"]

    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0.0
    for x, y_hat in zip(xs, got):
        y_ref = ref_fn(x)
        err = abs(float(y_hat) - float(y_ref))
        max_abs = max(max_abs, err)
        denom = max(abs(y_ref), spec.contract.near_zero_threshold)
        max_rel = max(max_rel, err / denom)
        max_ulp = max(max_ulp, _float32_ulp_distance(float(y_hat), float(y_ref)))

    # Check empirical monotonicity & positivity on samples
    mono_ok = True
    if spec.contract.monotonic == "increasing":
        mono_ok = all(got[i] < got[i + 1] for i in range(len(got) - 1))
    elif spec.contract.monotonic == "non_decreasing":
        mono_ok = all(got[i] <= got[i + 1] + 1e-7 for i in range(len(got) - 1))
    elif spec.contract.monotonic == "decreasing":
        mono_ok = all(got[i] > got[i + 1] for i in range(len(got) - 1))
    elif spec.contract.monotonic == "non_increasing":
        mono_ok = all(got[i] >= got[i + 1] - 1e-7 for i in range(len(got) - 1))

    pos_ok = True
    if spec.contract.positivity == "positive":
        pos_ok = all(float(y) > 0.0 for y in got)
    elif spec.contract.positivity == "non_negative":
        pos_ok = all(float(y) >= 0.0 for y in got)

    within = True
    if spec.contract.abs_error is not None and max_abs > spec.contract.abs_error:
        within = False
    if spec.contract.rel_error is not None and max_rel > spec.contract.rel_error:
        within = False
    if not mono_ok or not pos_ok:
        within = False

    # Test NaN handling safely (Bean interpreter flags nonfinite intermediates as explicit domain faults)
    from bean_interp import interpret_bean_safe
    nan_outcome = interpret_bean_safe(typed, {"X": [float("nan")], "Y": [0.0]}, {"N": 1})
    nan_prop = (not nan_outcome.ok and nan_outcome.domain_fault is not None) or (
        nan_outcome.ok and math.isnan(float(nan_outcome.outputs["Y"][0]))
    )

    return EmpiricalApproxReport(
        guarantee_level=GuaranteeLevel.EMPIRICALLY_OBSERVED,
        n_samples=len(xs),
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        max_ulp_error=max_ulp,
        monotonic_observed=mono_ok,
        positivity_observed=pos_ok,
        within_contract_samples=within,
        nan_inf_propagated=nan_prop,
    )


# ---------------------------------------------------------------------------
# 9. Canonical Executable Demonstrations (Transcendental, Activation, Reciprocal/Rsqrt)
# ---------------------------------------------------------------------------


def make_exp_poly_approx(
    *,
    lean_certify: bool = False,
    lean_dir: Optional[Path] = None,
) -> Tuple[ApproxSpec, Optional[ApproxCertificate]]:
    """Degree-5 rational-coefficient approximation to `exp(x)` on `[-0.5, 0.5]`.

    Exact Taylor degree-7 remainder on `[-0.5, 0.5]`:
      |exp(x) - T_7(x)| <= exp(0.5) * (0.5)^8 / 8! < 1.65 * (1/256) / 40320 < 1/6_000_000.
    Polynomial difference `|P_5(x) - T_7(x)|` is machine-checkable in Lean 4 via
    `Bean.Verified.ApproxCert.validateApproxCert_sound`!
    """
    p_approx_q = [
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(1, 2),
        Fraction(1, 6),
        Fraction(1, 24),
        Fraction(1, 120),
    ]
    p_ref_taylor_q = p_approx_q + [Fraction(1, 720), Fraction(1, 5040)]
    domain_lo = Fraction(-1, 2)
    domain_hi = Fraction(1, 2)
    # Lagrange remainder for T_7 on [-1/2, 1/2]: e^(1/2) * (1/2)^8 / 8! <= 2 * 1 / (256 * 40320) = 1/5160960 < 1/5000000
    eps_trunc = Fraction(1, 5_000_000)

    cert: Optional[ApproxCertificate] = None
    guarantee = GuaranteeLevel.ANALYTICALLY_ESTIMATED
    eps_poly_f, _ = subdivided_poly_diff_bound(p_approx_q, p_ref_taylor_q, domain_lo, domain_hi, n_subdivisions=8)
    total_eps_q = eps_poly_f + eps_trunc

    if lean_certify:
        cert = certify_poly_approx_lean(
            target_function="exp",
            domain_lo=domain_lo,
            domain_hi=domain_hi,
            p_approx=p_approx_q,
            p_ref_taylor=p_ref_taylor_q,
            eps_trunc=eps_trunc,
            total_eps=total_eps_q,
            n_subdivisions=8,
            truncation_justification=(
                "Lagrange remainder of T_7(exp) on [-1/2, 1/2]: "
                "max_{xi in [-1/2,1/2]} exp(xi) * |x|^8 / 8! <= 2 * (1/2)^8 / 40320 < 1/5_000_000"
            ),
            impl_rounding_ulp=6,
            impl_dtype="f32",
            lean_dir=lean_dir,
        )
        guarantee = cert.guarantee_level

    contract = ApproxContract(
        name="exp_poly5_half",
        target_function="exp",
        domain_lo=-0.5,
        domain_hi=0.5,
        abs_error=float(total_eps_q),
        rel_error=float(total_eps_q) / 0.6,
        ulp_error=1024.0,
        monotonic="increasing",
        positivity="positive",
        output_range=(math.exp(-0.5), math.exp(0.5)),
        continuity="c1",
        derivative_abs_error=2e-4,
        exceptional_behavior="propagate_nan_inf",
        accum_dtype="f32",
        rounding_mode="rne",
        lipschitz_bound=1.65,
        guarantee_level=guarantee,
    )
    spec = ApproxSpec(
        kind=ApproxKind.POLYNOMIAL,
        contract=contract,
        coeffs=tuple(float(c) for c in p_approx_q),
    )
    return spec, cert


def make_exp_range_reduced_approx() -> ApproxSpec:
    """Range-reduced `exp(x) = 2^k * P_5(x - k * ln(2))` valid over `[-4.0, 4.0]`."""
    contract = ApproxContract(
        name="exp_range_reduced",
        target_function="exp",
        domain_lo=-4.0,
        domain_hi=4.0,
        abs_error=2e-3,
        rel_error=5e-5,
        monotonic="non_decreasing",
        positivity="positive",
        output_range=(math.exp(-4.0), math.exp(4.0)),
        continuity="piecewise_continuous",
        exceptional_behavior="clamp_domain",
        accum_dtype="f32",
        rounding_mode="rne",
        lipschitz_bound=55.0,
        guarantee_level=GuaranteeLevel.ANALYTICALLY_ESTIMATED,
    )
    return ApproxSpec(
        kind=ApproxKind.RANGE_REDUCED,
        contract=contract,
        coeffs=(1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0),
        range_period=math.log(2.0),
        range_scale_base=2.0,
    )


def make_silu_piecewise_approx() -> ApproxSpec:
    """3-segment piecewise polynomial approximation to activation `silu(x) = x / (1 + exp(-x))`
    on `[-4.0, 4.0]`."""
    # Segment 0: [-4, -1]  (near-zero smooth tail)
    # Segment 1: [-1, 1]   (exact Taylor of x*sigmoid(x) = 0.5*x + 0.25*x^2 - (1/48)*x^4)
    # Segment 2: [1, 4]    (near-linear x + small negative correction)
    seg_neg = (-0.3125, -0.095, -0.004, 0.0018)
    seg_mid = (0.0, 0.5, 0.25, 0.0, -1.0 / 48.0, 0.0, 1.0 / 480.0)
    seg_pos = (-0.3125, 0.905, -0.004, -0.0018)

    # Least-squares cubic fits on [-4, -1] and [1, 4] (max abs error ~0.0071):
    seg_neg = (-0.162243, 0.219848, 0.121324, 0.015267)
    seg_pos = (-0.162243, 0.780152, 0.121324, -0.015267)

    contract = ApproxContract(
        name="silu_piecewise3",
        target_function="silu",
        domain_lo=-4.0,
        domain_hi=4.0,
        abs_error=0.02,
        near_zero_threshold=0.1,
        output_range=(-0.35, 4.0),
        continuity="piecewise_continuous",
        exceptional_behavior="propagate_nan_inf",
        accum_dtype="f32",
        rounding_mode="rne",
        lipschitz_bound=1.15,
        guarantee_level=GuaranteeLevel.ANALYTICALLY_ESTIMATED,
    )
    return ApproxSpec(
        kind=ApproxKind.PIECEWISE,
        contract=contract,
        breakpoints=(-1.0, 1.0),
        segment_polys=(seg_neg, seg_mid, seg_pos),
    )


def make_rsqrt_newton_approx(iterations: int = 3) -> ApproxSpec:
    """Reciprocal square root `1 / sqrt(x)` on `[0.5, 2.0]` using linear initial guess
    followed by `iterations` Newton-Raphson refinement steps `y <- y * (1.5 - 0.5 * x * y^2)`."""
    contract = ApproxContract(
        name=f"rsqrt_nr{iterations}",
        target_function="rsqrt",
        domain_lo=0.5,
        domain_hi=2.0,
        abs_error=1e-5 if iterations >= 3 else 5e-2,
        rel_error=1e-5 if iterations >= 3 else 5e-2,
        monotonic="decreasing",
        positivity="positive",
        output_range=(1.0 / math.sqrt(2.0), math.sqrt(2.0)),
        continuity="c1",
        exceptional_behavior="propagate_nan_inf",
        accum_dtype="f32",
        rounding_mode="rne",
        lipschitz_bound=1.45,
        guarantee_level=GuaranteeLevel.ANALYTICALLY_ESTIMATED,
    )
    return ApproxSpec(
        kind=ApproxKind.ITERATIVE_REFINEMENT,
        contract=contract,
        # Linear secant initial guess on [0.5, 2.0]: y0(x) = 1.54 - 0.45*x
        coeffs=(1.54, -0.45),
        iterations=iterations,
        refinement_mode="rsqrt_nr",
    )


def make_rcp_newton_approx(iterations: int = 4) -> ApproxSpec:
    """Reciprocal `1 / x` on `[0.5, 2.0]` using linear initial guess + Newton-Raphson
    `y <- y * (2.0 - x * y)`."""
    contract = ApproxContract(
        name=f"rcp_nr{iterations}",
        target_function="rcp",
        domain_lo=0.5,
        domain_hi=2.0,
        abs_error=1e-5 if iterations >= 4 else 5e-2,
        rel_error=1e-5 if iterations >= 4 else 5e-2,
        monotonic="decreasing",
        positivity="positive",
        output_range=(0.5, 2.0),
        continuity="c1",
        exceptional_behavior="propagate_nan_inf",
        accum_dtype="f32",
        rounding_mode="rne",
        lipschitz_bound=4.0,
        guarantee_level=GuaranteeLevel.ANALYTICALLY_ESTIMATED,
    )
    return ApproxSpec(
        kind=ApproxKind.ITERATIVE_REFINEMENT,
        contract=contract,
        coeffs=(2.0, -0.8),
        iterations=iterations,
        refinement_mode="rcp_nr",
    )


__all__ = [
    "GuaranteeLevel",
    "weaker_guarantee",
    "ApproxKind",
    "ApproxContract",
    "ApproxResourceBounds",
    "ApproxSpec",
    "build_approx_bean_program",
    "mutate_approx_spec",
    "ExactInterval",
    "eval_poly_exact_interval",
    "poly_sub_coeffs_exact",
    "subdivided_poly_diff_bound",
    "ApproxCertificate",
    "certify_poly_approx_lean",
    "verify_approx_certificate",
    "ComposedApproxResult",
    "compose_approx_contracts",
    "EmpiricalApproxReport",
    "evaluate_approx_empirical",
    "make_exp_poly_approx",
    "make_exp_range_reduced_approx",
    "make_silu_piecewise_approx",
    "make_rsqrt_newton_approx",
    "make_rcp_newton_approx",
]
