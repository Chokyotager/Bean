"""BeanFuzz — Permanent Evolutionary Compiler & Verifier Falsification Framework.

Plugs directly into Bean's real compiler (`bean_ast`, `bean_gbean`, `bean_gbean_v2`,
`bean_typecheck`, `bean_sched`, `bean_lower`, `bean_kir`, `bean_emit`), immutable
FP64 AST oracle (`bean_interp`), and Lean 4 translation validator (`bean_verify_strict`).

Architecture:
  - Six independent co-evolving populations (`PopulationA`..`PopulationF`):
      * Pop A (`SourceGenomePop`): valid `.bean` programs + `.gbean` v2 genomes
      * Pop B (`SchedulePop`): legal & boundary-case schedule vectors
      * Pop C (`KirMutationPop`): typed single- & multi-mutation chains on `KernelModule.body`
      * Pop D (`TargetMutationPop`): emitted CPU C++ / CUDA `.cu` / ROCm `.hip` / Triton mutations
      * Pop E (`ContractDispatchPop`): launch geometry, ABI dtype_map, bundle dispatch,
        hardware-contract, and stale-certificate mutations
      * Pop F (`InputShapePop`): irregular/prime/tiny/misaligned shapes, NaN/Inf/subnormals,
        repeated indirect indices, fully-masked rows, metamorphic transforms
  - Evolutionary search engine:
      * UCB1 multi-armed bandit operator selection
      * Quality-Diversity (QD) MAP-Elites archive indexed by `(mutation_family, defect_class)`
      * Novelty search + coverage-guided exploration (KIR nodes, target constructs, verifier paths)
  - Immutable independent FP64 AST oracle + fitness hierarchy:
      * 1000.0: SOUNDNESS COUNTEREXAMPLE (`strict_v1` accepted, native execution disagrees / canary fails)
      *  500.0: crash / nontermination / timeout / OOB canary / stale-cert / invalid-schedule /
                false rejection of provably semantically equivalent mutation
      *  100.0: semantic divergence caught by differential testing or novel coverage cell
  - Isolated resource-limited execution sandbox (`subprocess` + `resource.setrlimit` +
    magic canary guard buffers + static safety screen blocking host commands)
  - Automatic Zeller delta-debugging minimiser (`minimize_counterexample`) emitting
    structured JSON counterexample bundles + ready-to-run permanent regression tests
  - Campaign modes: `"ci"`, `"nightly"`, and `"resumable"` (JSON checkpoint save/load)
  - Historical 4-defect rediscovery harness (`run_historical_defect_rediscovery`)

DISCLAIMER:
  Passing finite fuzz campaigns demonstrates empirical falsification resistance and
  NEVER constitutes a formal proof of compiler correctness.
"""

from __future__ import annotations

import ast as py_ast
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import bean_ast as bast
from bean_ast import (
    BeanCompileError,
    BeanProgram,
    BinOp,
    ClampExpr,
    ContractExpr,
    Expr,
    IndexExpr,
    LetExpr,
    LetStmt,
    MaskExpr,
    NumLit,
    Param,
    ParStmt,
    SafeIdxExpr,
    Stmt,
    StoreStmt,
    TileFoldExpr,
    TupleExpr,
    UnaryOp,
    VarRef,
    parse_bean_source,
)
from bean_analyze import kernel_ir_fingerprint
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_gbean import GBeanFile, format_bean
from bean_gbean_v2 import DictMutationConfig, mutate_v2_genome
from bean_interp import (
    EvalOutcome,
    IntDomain,
    f32_to_bf16_u16,
    f32_to_f16_u16,
    generate_inputs,
    interpret_bean_safe,
    quantize_bf16,
    quantize_f16,
    tensor_size,
)
import bean_kir as kir_mod
from bean_kir import (
    KArrayRef,
    KAssign,
    KAsyncCommit,
    KAsyncCopyG2S,
    KAsyncWait,
    KAvx2DotAccum,
    KBinOp,
    KBlockReduce,
    KCtaBarrier,
    KDeclArray,
    KDeclScalar,
    KDeclSmem,
    KEarlyReturn,
    KExpr,
    KFma,
    KIf,
    KLetExpr,
    KLit,
    KLoadGmem,
    KLoadSmem,
    KLoop,
    KMonoidCombine,
    KMonoidInit,
    KSelect,
    KStmt,
    KStoreGmem,
    KStoreSmem,
    KTcMmaGrid,
    KTcMmaTile,
    KUnOp,
    KVar,
    KVecLoadPack,
    KVecStorePack,
    KWarpReduce,
    KernelModule,
)
from bean_lower import lower_typed_program
from bean_sched import ScheduleSchema, derive_schedule_schema
from bean_typecheck import TypedProgram, typecheck_program
import bean_verify_strict as bvs
from bean_verify_strict import (
    STRICT_VERIFIER_VERSION,
    StrictVerifyResult,
    verify_dispatch_implies_strict,
    verify_ml_strict,
)


# ============================================================================
# 1. Constants, Disclaimer, Fitness Hierarchy & Mutation Catalogs
# ============================================================================

BEAN_FUZZ_VERSION = "bean_fuzz_v1"

EMPIRICAL_DISCLAIMER = (
    "Passing finite fuzz campaigns demonstrates empirical falsification resistance "
    "and NEVER constitutes a formal proof of compiler correctness."
)

SCORE_SOUNDNESS_COUNTEREXAMPLE = 1000.0
SCORE_HIGH_SEVERITY = 500.0
SCORE_MEDIUM_SEVERITY = 100.0

STANDARD_KIR_MUTATIONS: Tuple[str, ...] = (
    "kir_swap_add_sub",
    "kir_swap_mul_div",
    "kir_flip_predicate",
    "kir_corrupt_loop_step",
    "kir_corrupt_loop_bound",
    "kir_swap_vec_lanes",
    "kir_dup_vec_lane0",
    "kir_remove_scalar_tail",
    "kir_dup_atomic",
    "kir_zero_gmem_offset",
    "kir_drop_barrier",
    "kir_corrupt_precision_tag",
    "kir_perturb_small_lit",
    "kir_swap_sub_operands",
    "kir_swap_comm_operands",  # Semantically equivalent control
)

HELD_OUT_KIR_MUTATIONS: Tuple[str, ...] = (
    "kir_ho_negate_store_val",
    "kir_ho_swap_select_branches",
    "kir_ho_corrupt_u64_stride",
    "kir_ho_corrupt_literal_ulps",
    "kir_ho_drop_monoid_combine",
)

ALL_KIR_MUTATIONS: Tuple[str, ...] = STANDARD_KIR_MUTATIONS + HELD_OUT_KIR_MUTATIONS

STANDARD_TARGET_MUTATIONS: Tuple[str, ...] = (
    "tgt_arith_swap",
    "tgt_cast_corrupt",
    "tgt_loop_stride_2",
    "tgt_index_zero",
    "tgt_swizzle_zero",
    "tgt_lit_perturb",
    "tgt_wait_depth_corrupt",
    "tgt_swap_sub_order",
    "tgt_drop_barrier",
    "tgt_swap_comm_add",  # Semantically equivalent control
)

HELD_OUT_TARGET_MUTATIONS: Tuple[str, ...] = (
    "tgt_ho_invert_ternary",
    "tgt_ho_flip_cmp_lt_le",
    "tgt_ho_corrupt_fma_addend",
    "tgt_ho_swap_div_operands",
    "tgt_ho_zero_store_rhs",
)

ALL_TARGET_MUTATIONS: Tuple[str, ...] = STANDARD_TARGET_MUTATIONS + HELD_OUT_TARGET_MUTATIONS

CONTRACT_DISPATCH_MUTATIONS: Tuple[str, ...] = (
    "valid_contract",
    "launch_grid_zero",
    "launch_grid_neg",
    "launch_block_mismatch",
    "abi_dtype_corrupt",
    "bundle_dispatch_dtype_mismatch",
    "bundle_dispatch_missing_mode",
    "bundle_dispatch_default_with_mode",
    "hw_contract_mismatch",
    "stale_certificate",
)

EQUIVALENT_MUTATION_OPS: Set[str] = {
    "kir_swap_comm_operands",
    "tgt_swap_comm_add",
}

CANARY_MAGIC_F32_HEX = 0x5A3C7E19
CANARY_MAGIC_I32 = 0x5A3C7E19
CANARY_MAGIC_U16 = 0x5A3C
CANARY_ELEMS = 16

# Static safety blocklist — sandbox NEVER executes host commands or I/O
_FORBIDDEN_CODE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsystem\s*\("),
    re.compile(r"\bpopen\s*\("),
    re.compile(r"\bexec[lv][pe]?\s*\("),
    re.compile(r"\bfork\s*\("),
    re.compile(r"\bfopen\s*\("),
    re.compile(r"\bfstream\b"),
    re.compile(r"\bsocket\s*\("),
    re.compile(r"\bunlink\s*\("),
    re.compile(r"\bremove\s*\("),
    re.compile(r"\bchmod\s*\("),
    re.compile(r"\b__NR_"),
    re.compile(r"\bsyscall\b"),
    re.compile(r"#\s*include\s*<\s*(?:unistd|sys/socket|netinet|arpa|dlfcn|fcntl)"),
)


def validate_safe_kernel_source(code: str) -> Tuple[bool, str]:
    """Static safety screen ensuring only restricted numerical kernel constructs are compiled."""
    for pat in _FORBIDDEN_CODE_PATTERNS:
        m = pat.search(code)
        if m:
            return False, f"Forbidden host/OS construct detected in kernel source: {m.group(0)!r}"
    return True, ""


# ============================================================================
# 2. Data Structures for Populations, Sandbox, Bundles & Metrics
# ============================================================================

@dataclass
class SourceIndividual:
    ind_id: str
    name: str
    source: str
    is_gbean_v2: bool = False
    gbean_genes: Optional[List[int]] = None
    gbean_dict_header: Optional[str] = None
    gbean_f_consts: Optional[List[float]] = None
    gbean_i_consts: Optional[List[int]] = None
    tags: List[str] = field(default_factory=list)
    default_dims: Dict[str, int] = field(default_factory=dict)
    fitness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> SourceIndividual:
        return cls(**d)


@dataclass
class ScheduleIndividual:
    ind_id: str
    target: str
    overrides: Dict[str, Any] = field(default_factory=dict)
    boundary_mode: str = "default"  # "default" | "high_perf" | "min" | "max" | "vec4_stride" | "tc_multiwarp" | "invalid_probe"
    invalid_probe: Optional[str] = None
    fitness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ScheduleIndividual:
        return cls(**d)


@dataclass
class KirMutationIndividual:
    ind_id: str
    ops: List[str]
    seed: int = 0
    is_held_out: bool = False
    fitness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> KirMutationIndividual:
        return cls(**d)


@dataclass
class TargetMutationIndividual:
    ind_id: str
    ops: List[str]
    target_lang: str = "cpu"  # "cpu" | "cuda" | "rocm" | "triton"
    seed: int = 0
    is_held_out: bool = False
    fitness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> TargetMutationIndividual:
        return cls(**d)


@dataclass
class ContractDispatchIndividual:
    ind_id: str
    kind: str
    params: Dict[str, Any] = field(default_factory=dict)
    fitness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ContractDispatchIndividual:
        return cls(**d)


@dataclass
class InputShapeIndividual:
    ind_id: str
    shape_profile: str = "irregular"  # "prime_tiny" | "irregular" | "misaligned" | "aligned_vec4" | "single_elem"
    value_profile: str = "normal"     # "normal" | "nan_inf" | "subnormal_zero" | "extreme" | "repeated_indirect" | "fully_masked" | "small_eps_sensitive"
    metamorphic_op: Optional[str] = None  # None | "scale_pos" | "shift_const" | "permute_rows"
    seed: int = 0
    fitness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> InputShapeIndividual:
        return cls(**d)


@dataclass
class SandboxResult:
    ok: bool
    outputs: Dict[str, List[float]] = field(default_factory=dict)
    canary_ok: bool = True
    timed_out: bool = False
    crashed: bool = False
    compile_failed: bool = False
    safety_rejected: bool = False
    exit_code: int = 0
    elapsed_ms: float = 0.0
    error: str = ""
    backend: str = "cpu_native"


@dataclass
class EquivalenceResult:
    is_equivalent: bool
    reason: str
    max_abs_diff: float = 0.0
    metamorphic_ok: bool = True
    metamorphic_detail: str = ""
    tested_cases: int = 0


@dataclass
class EvalRecord:
    eval_id: int
    seed: int
    score: float
    defect_class: str
    mutation_family: str
    mutation_ops: List[str]
    target: str
    hw_contract: str
    source_name: str
    original_source: str
    genome: Optional[Dict[str, Any]]
    schedule: Dict[str, Any]
    mutated_repr: str
    generated_source: str
    dims: Dict[str, int]
    expected_outputs: Dict[str, List[float]]
    actual_outputs: Dict[str, List[float]]
    max_abs_diff: float
    is_equivalent: bool
    verifier_ok: Optional[bool]
    verifier_error: str
    verifier_version: str = STRICT_VERIFIER_VERSION
    sandbox_canary_ok: bool = True
    sandbox_timed_out: bool = False
    sandbox_crashed: bool = False
    novelty_score: float = 0.0
    coverage_gain: int = 0
    is_held_out: bool = False
    equiv_status: str = "equivalent"  # "equivalent" | "non_equivalent" | "unknown_equivalence"


@dataclass
class CounterexampleBundle:
    seed: int
    original_source: str
    genome: Optional[Dict[str, Any]]
    schedule: Dict[str, Any]
    mutated_repr: str
    hw_contract: str
    generated_source: str
    expected_outputs: Dict[str, List[float]]
    actual_outputs: Dict[str, List[float]]
    verifier_result: Dict[str, Any]
    repro_command: str
    defect_class: str = "soundness_counterexample"
    mutation_family: str = ""
    original_ops: List[str] = field(default_factory=list)
    minimized_ops: List[str] = field(default_factory=list)
    dims: Dict[str, int] = field(default_factory=dict)
    max_abs_diff: float = 0.0
    regression_test_snippet: str = ""
    disclaimer: str = EMPIRICAL_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p


@dataclass
class CampaignMetrics:
    total_evaluations: int = 0
    non_equiv_mutations_tested: int = 0
    non_equiv_mutations_killed: int = 0
    surviving_non_equiv_mutations: int = 0
    mutation_kill_rate: float = 1.0
    verifier_false_acceptances: int = 0
    verifier_false_rejections: int = 0
    soundness_counterexamples: int = 0
    high_severity_findings: int = 0
    compiler_coverage: int = 0
    kir_node_coverage: int = 0
    target_pattern_coverage: int = 0
    verifier_path_coverage: int = 0
    semantic_diversity: int = 0
    counterexample_discovery_rate: float = 0.0
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignReport:
    version: str = BEAN_FUZZ_VERSION
    mode: str = "ci"
    seed: int = 0
    metrics: CampaignMetrics = field(default_factory=CampaignMetrics)
    counterexamples: List[CounterexampleBundle] = field(default_factory=list)
    qd_archive_summary: Dict[str, Any] = field(default_factory=dict)
    bandit_stats: Dict[str, Any] = field(default_factory=dict)
    disclaimer: str = EMPIRICAL_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "mode": self.mode,
            "seed": self.seed,
            "metrics": self.metrics.to_dict(),
            "counterexamples": [c.to_dict() for c in self.counterexamples],
            "qd_archive_summary": self.qd_archive_summary,
            "bandit_stats": self.bandit_stats,
            "disclaimer": self.disclaimer,
        }


# ============================================================================
# 3. Six Independent Co-Evolving Populations (PopulationA .. PopulationF)
# ============================================================================

_SEED_PROGRAMS: List[Tuple[str, str, List[str], Dict[str, int]]] = [
    (
        "sub_pointwise",
        "bean sub_pointwise(A: f32[N], B: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := A[i] - B[i]\n"
        "  }\n"
        "}",
        ["pointwise", "non_commutative", "sub"],
        {"N": 13},
    ),
    (
        "eps_sensitive",
        "bean eps_sensitive(A: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    let x = A[i]\n"
        "    Y[i] := (x + 1e-8) * 100000000.0\n"
        "  }\n"
        "}",
        ["pointwise", "small_literal", "eps_1e8"],
        {"N": 13},
    ),
    (
        "v1d_vec_scale",
        "bean v1d_vec_scale(X: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := X[i] * 2.0 + 1.0\n"
        "  }\n"
        "}",
        ["pointwise", "vec4_target", "affine"],
        {"N": 17},
    ),
    (
        "add_comm",
        "bean add_comm(A: f32[N], B: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := A[i] + B[i]\n"
        "  }\n"
        "}",
        ["pointwise", "commutative", "linear"],
        {"N": 16},
    ),
    (
        "row_sum_2d",
        "bean row_sum_2d(X: f32[R, D]) -> (Y: f32[R]) {\n"
        "  par r in 0..R {\n"
        "    let s = tile_fold d in 0..D using Sum {\n"
        "      X[r, d]\n"
        "    }\n"
        "    Y[r] := s\n"
        "  }\n"
        "}",
        ["fold", "sum", "row_permute_equiv"],
        {"R": 7, "D": 13},
    ),
    (
        "row_lse_2d",
        "bean row_lse_2d(X: f32[R, D]) -> (Y: f32[R, D]) {\n"
        "  par r in 0..R {\n"
        "    let (m, l) = tile_fold d in 0..D using OnlineLSE {\n"
        "      lift_lse(X[r, d])\n"
        "    }\n"
        "    par d in 0..D {\n"
        "      Y[r, d] := exp(X[r, d] - m) / l\n"
        "    }\n"
        "  }\n"
        "}",
        ["fold", "online_lse", "shift_invariant", "row_permute_equiv"],
        {"R": 5, "D": 13},
    ),
    (
        "masked_relu_affine",
        "bean masked_relu_affine(X: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    let x = X[i]\n"
        "    Y[i] := mask(x > 0.0, x * 2.0 + 0.5, x - 0.25)\n"
        "  }\n"
        "}",
        ["mask", "predicate", "pointwise"],
        {"N": 17},
    ),
    (
        "indirect_gather_1d",
        "bean indirect_gather_1d(X: f32[M], Ids: i32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    let idx = clamp_idx(Ids[i], M)\n"
        "    Y[i] := X[idx] * 1.5 - 0.5\n"
        "  }\n"
        "}",
        ["indirect", "clamp_idx", "pointwise"],
        {"M": 11, "N": 13},
    ),
    (
        "scatter_add_2d",
        "bean scatter_add_2d(dY: f32[N, D], Ids: i32[N]) -> (dT: f32[V, D]) {\n"
        "  par i in 0..N {\n"
        "    let idx = clamp_idx(Ids[i], V)\n"
        "    par d in 0..D {\n"
        "      scatter_add dT[idx, d] += dY[i, d]\n"
        "    }\n"
        "  }\n"
        "}",
        ["atomic", "indirect", "scatter_add"],
        {"N": 7, "V": 5, "D": 8},
    ),
    (
        "rmsnorm_2d",
        "bean rmsnorm_2d(X: f32[R, D], W: f32[D]) -> (Y: f32[R, D]) {\n"
        "  par r in 0..R {\n"
        "    let ss = tile_fold d in 0..D using Sum {\n"
        "      X[r, d] * X[r, d]\n"
        "    }\n"
        "    let inv = rsqrt(ss / f32(D) + 1e-5)\n"
        "    par d in 0..D {\n"
        "      Y[r, d] := X[r, d] * inv * W[d]\n"
        "    }\n"
        "  }\n"
        "}",
        ["fold", "rmsnorm", "scale_approx_invariant"],
        {"R": 5, "D": 16},
    ),
    (
        "gemm_bf16_tc",
        "bean gemm_bf16_tc(A: bf16[M, K], B: bf16[N, K]) -> (C: f32[M, N]) {\n"
        "  par m in 0..M {\n"
        "    par n in 0..N {\n"
        "      C[m, n] := contract(A[m, :], B[n, :]^T)\n"
        "    }\n"
        "  }\n"
        "}",
        ["contract", "bf16", "tc_mma"],
        {"M": 16, "N": 16, "K": 16},
    ),
]


def _mutate_expr_typed(e: Expr, rng: random.Random) -> Tuple[Expr, bool]:
    """Apply a single well-typed AST expression mutation without changing type/shape."""
    if isinstance(e, BinOp):
        roll = rng.random()
        if roll < 0.45 and e.op in ("+", "-", "*"):
            choices = [op for op in ("+", "-", "*") if op != e.op]
            return BinOp(rng.choice(choices), copy.deepcopy(e.lhs), copy.deepcopy(e.rhs)), True
        if roll < 0.7:
            nl, ch = _mutate_expr_typed(e.lhs, rng)
            if ch:
                return BinOp(e.op, nl, copy.deepcopy(e.rhs)), True
        nr, ch = _mutate_expr_typed(e.rhs, rng)
        if ch:
            return BinOp(e.op, copy.deepcopy(e.lhs), nr), True
        if e.op in ("<", "<=", ">", ">=", "==", "!="):
            flip = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "=="}
            return BinOp(flip[e.op], copy.deepcopy(e.lhs), copy.deepcopy(e.rhs)), True
        return copy.deepcopy(e), False
    if isinstance(e, NumLit):
        if rng.random() < 0.35:
            val = rng.choice([1e-8, 2e-8, 0.25, 0.5, 1.5, -1.0, 2.0])
        else:
            val = e.value + rng.choice([-0.5, 0.25, 1.0, 1e-8])
        return NumLit(float(val)), True
    if isinstance(e, UnaryOp) and e.op in ("tanh", "sigmoid", "softplus", "abs", "-"):
        choices = [op for op in ("tanh", "sigmoid", "softplus", "abs", "-") if op != e.op]
        return UnaryOp(rng.choice(choices), copy.deepcopy(e.arg)), True
    if isinstance(e, MaskExpr):
        if rng.random() < 0.5:
            return MaskExpr(copy.deepcopy(e.cond), copy.deepcopy(e.false_val), copy.deepcopy(e.true_val)), True
        nc, ch = _mutate_expr_typed(e.cond, rng)
        if ch:
            return MaskExpr(nc, copy.deepcopy(e.true_val), copy.deepcopy(e.false_val)), True
        return copy.deepcopy(e), False
    return copy.deepcopy(e), False


def _mutate_bean_program_ast(prog: BeanProgram, rng: random.Random) -> Optional[BeanProgram]:
    """Mutate a BeanProgram AST (expressions, literals, mask, or float dtype) and typecheck it."""
    cand = copy.deepcopy(prog)
    cand.name = f"{prog.name}_m{rng.randrange(1000, 9999)}"
    mutated = False

    if rng.random() < 0.18:
        # Dtype variation on float tensors (f32 <-> bf16 / f16) when no contract mismatch
        f_params = [p for p in cand.inputs if p.shape and p.dtype in ("f32", "bf16", "f16")]
        if f_params and not any("contract" in format_bean(cand) for _ in (0,)):
            p = rng.choice(f_params)
            p.dtype = rng.choice([dt for dt in ("f32", "bf16", "f16") if dt != p.dtype])
            mutated = True

    def _walk_stmts(stmts: List[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, ParStmt):
                if _walk_stmts(st.body):
                    return True
            elif isinstance(st, StoreStmt):
                ne, ch = _mutate_expr_typed(st.rhs, rng)
                if ch:
                    st.rhs = ne
                    return True
            elif isinstance(st, LetStmt) and not isinstance(st.rhs, TileFoldExpr):
                ne, ch = _mutate_expr_typed(st.rhs, rng)
                if ch:
                    st.rhs = ne
                    return True
        return False

    if not mutated:
        mutated = _walk_stmts(cand.body)
    if not mutated:
        return None
    try:
        typecheck_program(cand)
        return cand
    except Exception:
        return None


def _crossover_bean_programs(p1: BeanProgram, p2: BeanProgram, rng: random.Random) -> Optional[BeanProgram]:
    """Subtree crossover between two compatible pointwise BeanPrograms."""
    if len(p1.inputs) != len(p2.inputs) or len(p1.outputs) != len(p2.outputs):
        return None
    if [p.shape for p in p1.inputs] != [p.shape for p in p2.inputs]:
        return None
    if [p.name for p in p1.inputs] != [p.name for p in p2.inputs]:
        return None
    if [p.dtype for p in p1.inputs] != [p.dtype for p in p2.inputs]:
        return None

    def _first_store_rhs(stmts: List[Stmt]) -> Optional[Expr]:
        for st in stmts:
            if isinstance(st, StoreStmt):
                return st.rhs
            if isinstance(st, ParStmt):
                r = _first_store_rhs(st.body)
                if r is not None:
                    return r
        return None

    rhs1 = _first_store_rhs(p1.body)
    rhs2 = _first_store_rhs(p2.body)
    if rhs1 is None or rhs2 is None:
        return None
    child = copy.deepcopy(p1)
    child.name = f"xover_{p1.name[:8]}_{rng.randrange(100, 999)}"
    comb_op = rng.choice(["+", "-"])

    def _replace_first(stmts: List[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, StoreStmt):
                st.rhs = BinOp(comb_op, copy.deepcopy(rhs1), copy.deepcopy(rhs2))
                return True
            if isinstance(st, ParStmt) and _replace_first(st.body):
                return True
        return False

    if not _replace_first(child.body):
        return None
    try:
        typecheck_program(child)
        return child
    except Exception:
        return None


class SourceGenomePop:
    """Population A: Co-evolving valid `.bean` programs and `.gbean` v2 genomes."""

    def __init__(self, seed: int = 0, max_size: int = 36) -> None:
        self.max_size = max_size
        self.individuals: List[SourceIndividual] = []
        self._counter = 0
        self._seed_defaults(random.Random(seed))

    def _next_id(self) -> str:
        self._counter += 1
        return f"src_{self._counter}"

    def _seed_defaults(self, rng: random.Random) -> None:
        for name, src, tags, ddims in _SEED_PROGRAMS:
            prog = parse_bean_source(src)
            typecheck_program(prog)
            self.individuals.append(
                SourceIndividual(
                    ind_id=self._next_id(),
                    name=name,
                    source=src,
                    is_gbean_v2=False,
                    tags=list(tags),
                    default_dims=dict(ddims),
                )
            )
            # Also seed a `.gbean` v2 genome for pointwise/fold programs!
            if name in ("sub_pointwise", "v1d_vec_scale", "row_sum_2d", "masked_relu_affine"):
                try:
                    gf = GBeanFile.from_program_v2(prog)
                    decoded = gf.program
                    typecheck_program(decoded)
                    self.individuals.append(
                        SourceIndividual(
                            ind_id=self._next_id(),
                            name=f"{name}_gbean_v2",
                            source=format_bean(decoded),
                            is_gbean_v2=True,
                            gbean_genes=list(gf.genes),
                            gbean_dict_header=gf.isa_dict.to_header_str() if gf.isa_dict else None,
                            gbean_f_consts=list(gf.const_pool) if gf.const_pool else None,
                            gbean_i_consts=list(gf.int_const_pool) if gf.int_const_pool else None,
                            tags=list(tags) + ["gbean_v2"],
                            default_dims=dict(ddims),
                        )
                    )
                except Exception:
                    pass

    def sample(self, rng: random.Random, *, tag: Optional[str] = None) -> SourceIndividual:
        pool = [ind for ind in self.individuals if (tag is None or tag in ind.tags)]
        if not pool:
            pool = self.individuals
        # Fitness-biased tournament selection
        if len(pool) >= 3 and rng.random() < 0.65:
            cand = rng.sample(pool, 3)
            cand.sort(key=lambda x: x.fitness, reverse=True)
            return cand[0]
        return rng.choice(pool)

    def mutate(self, ind: SourceIndividual, rng: random.Random) -> SourceIndividual:
        prog = parse_bean_source(ind.source)
        if ind.is_gbean_v2 and ind.gbean_genes is not None:
            try:
                from bean_gbean_v2 import ISADictionary
                isa_d = ISADictionary.from_header_str(ind.gbean_dict_header) if ind.gbean_dict_header else ISADictionary.full_universal()
                m_genes, m_dict, m_fc = mutate_v2_genome(
                    list(ind.gbean_genes),
                    isa_d,
                    list(ind.gbean_f_consts or []),
                    rng,
                    config=DictMutationConfig(p_instr_op_mut=0.35, p_operand_mut=0.45),
                )
                gf = GBeanFile(
                    name=f"{prog.name}_gv{rng.randrange(100, 999)}",
                    inputs=list(prog.inputs),
                    outputs=list(prog.outputs),
                    genes=list(m_genes),
                    version=2,
                    isa_dict=m_dict,
                    const_pool=list(m_fc),
                    int_const_pool=list(ind.gbean_i_consts or []),
                )
                decoded = gf.program
                typecheck_program(decoded)
                return SourceIndividual(
                    ind_id=self._next_id(),
                    name=decoded.name,
                    source=format_bean(decoded),
                    is_gbean_v2=True,
                    gbean_genes=list(gf.genes),
                    gbean_dict_header=m_dict.to_header_str(),
                    gbean_f_consts=list(m_fc),
                    gbean_i_consts=list(ind.gbean_i_consts or []),
                    tags=list(set(ind.tags + ["gbean_v2_mut"])),
                    default_dims=dict(ind.default_dims),
                )
            except Exception:
                pass
        mut_prog = _mutate_bean_program_ast(prog, rng)
        if mut_prog is not None:
            return SourceIndividual(
                ind_id=self._next_id(),
                name=mut_prog.name,
                source=format_bean(mut_prog),
                is_gbean_v2=False,
                tags=list(set(ind.tags + ["ast_mut"])),
                default_dims=dict(ind.default_dims),
            )
        return copy.deepcopy(ind)

    def crossover(self, p1: SourceIndividual, p2: SourceIndividual, rng: random.Random) -> Optional[SourceIndividual]:
        try:
            child = _crossover_bean_programs(parse_bean_source(p1.source), parse_bean_source(p2.source), rng)
        except Exception:
            return None
        if child is None:
            return None
        return SourceIndividual(
            ind_id=self._next_id(),
            name=child.name,
            source=format_bean(child),
            is_gbean_v2=False,
            tags=list(set(p1.tags + p2.tags + ["crossover"])),
            default_dims=dict(p1.default_dims),
        )

    def add_elite(self, ind: SourceIndividual, score: float) -> None:
        ind = copy.deepcopy(ind)
        ind.fitness = max(ind.fitness, score)
        if any(x.source == ind.source for x in self.individuals):
            for x in self.individuals:
                if x.source == ind.source:
                    x.fitness = max(x.fitness, score)
            return
        self.individuals.append(ind)
        if len(self.individuals) > self.max_size:
            # Keep initial curated seeds + highest fitness evolved individuals
            base_keep = min(len(_SEED_PROGRAMS), len(self.individuals))
            tail = sorted(self.individuals[base_keep:], key=lambda x: x.fitness, reverse=True)
            self.individuals = self.individuals[:base_keep] + tail[: self.max_size - base_keep]

    def to_dict(self) -> Dict[str, Any]:
        return {"counter": self._counter, "max_size": self.max_size, "individuals": [x.to_dict() for x in self.individuals]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> SourceGenomePop:
        obj = cls.__new__(cls)
        obj.max_size = int(d["max_size"])
        obj._counter = int(d["counter"])
        obj.individuals = [SourceIndividual.from_dict(x) for x in d["individuals"]]
        return obj


class SchedulePop:
    """Population B: Legal & boundary-case schedule vectors (multi-warp TC, vec_width, grid_stride, split_k, pipe_stages, unroll, swizzle)."""

    def __init__(self, max_size: int = 32) -> None:
        self.max_size = max_size
        self._counter = 0
        self.individuals: List[ScheduleIndividual] = [
            ScheduleIndividual(self._next_id(), "cpu", {"p0.threads": 1}, "min"),
            ScheduleIndividual(self._next_id(), "cpu", {"p0.threads": 4}, "default"),
            ScheduleIndividual(self._next_id(), "cuda", {"p0.vec_width": 4, "p0.elems_per_thread": 2, "p0.grid_mode": "grid_stride_sm"}, "vec4_stride"),
            ScheduleIndividual(self._next_id(), "cuda", {"p0.vec_width": 4, "p0.grid_mode": "grid_stride_4x", "p0.unroll": 4}, "max"),
            ScheduleIndividual(self._next_id(), "cuda", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "p0.tile_m": 64, "p1.tile_n": 64, "p0.warps_m": 2, "p1.warps_n": 2, "c0.tile_k": 32, "c0.pipe_stages": 2, "c0.swz_B": 2, "c0.split_k": 2}, "tc_multiwarp"),
            ScheduleIndividual(self._next_id(), "cuda", {"p0.vec_width": 1, "p0.grid_mode": "exact", "f0.reduce_mode": "smem_tree", "c0.swz_B": 0}, "min"),
            ScheduleIndividual(self._next_id(), "rocm", {"p0.wave_size": 64, "p0.block_size": 128}, "default"),
            ScheduleIndividual(self._next_id(), "cuda", {"p0.block_size": 256}, "invalid_probe", invalid_probe="block_dims_mismatch"),
        ]

    def _next_id(self) -> str:
        self._counter += 1
        return f"sched_{self._counter}"

    def sample(self, rng: random.Random, *, target: Optional[str] = None, allow_invalid: bool = True) -> ScheduleIndividual:
        pool = [
            s for s in self.individuals
            if (target is None or s.target == target) and (allow_invalid or s.invalid_probe is None)
        ]
        if not pool:
            pool = self.individuals
        return rng.choice(pool)

    def materialize(self, tp: TypedProgram, ind: ScheduleIndividual, rng: random.Random) -> Tuple[ScheduleSchema, Dict[str, Any], List[int]]:
        target = ind.target if ind.target in ("cpu", "cuda", "rocm") else "cpu"
        schema = derive_schedule_schema(tp, target=target, prune_inactive=True)
        if schema.dim == 0:
            return schema, {}, []
        if ind.boundary_mode == "min":
            q = [0 for _ in schema.knobs]
        elif ind.boundary_mode == "max":
            q = [k.limit - 1 for k in schema.knobs]
        else:
            q = schema.default_vector()
        cfg = schema.unpack(q)
        for k, v in ind.overrides.items():
            if k in cfg:
                knob = next((kn for kn in schema.knobs if kn.key == k), None)
                if knob is not None and v in knob.values:
                    cfg[k] = v
        q_packed = schema.canonicalize(schema.pack(cfg))
        return schema, schema.unpack(q_packed), q_packed

    def mutate(self, ind: ScheduleIndividual, rng: random.Random) -> ScheduleIndividual:
        ov = dict(ind.overrides)
        target = ind.target if rng.random() < 0.8 else rng.choice(["cpu", "cuda", "rocm"])
        if target == "cuda":
            k, vals = rng.choice([
                ("p0.vec_width", [1, 2, 4]),
                ("p0.elems_per_thread", [1, 2, 4]),
                ("p0.grid_mode", ["exact", "grid_stride_sm", "grid_stride_2x", "grid_stride_4x"]),
                ("p0.unroll", [1, 2, 4]),
                ("c0.pipe_stages", [1, 2, 3]),
                ("c0.swz_B", [0, 2, 3, 4]),
                ("c0.split_k", [1, 2, 4]),
                ("p0.warps_m", [1, 2]),
                ("p1.warps_n", [1, 2]),
                ("p0.tile_m", [16, 32, 64]),
                ("p1.tile_n", [16, 32, 64]),
                ("f0.reduce_mode", ["warp_shfl", "smem_tree"]),
            ])
            ov[k] = rng.choice(vals)
        elif target == "rocm":
            ov["p0.wave_size"] = rng.choice([64, 32])
        else:
            ov["p0.threads"] = rng.choice([1, 4, 8])
        mode = rng.choice(["default", "min", "max", "vec4_stride", "tc_multiwarp"])
        inv = "block_dims_mismatch" if rng.random() < 0.08 else None
        return ScheduleIndividual(self._next_id(), target, ov, mode, invalid_probe=inv)

    def crossover(self, s1: ScheduleIndividual, s2: ScheduleIndividual, rng: random.Random) -> ScheduleIndividual:
        ov = dict(s1.overrides)
        for k, v in s2.overrides.items():
            if rng.random() < 0.5:
                ov[k] = v
        return ScheduleIndividual(self._next_id(), s1.target, ov, rng.choice([s1.boundary_mode, s2.boundary_mode]))

    def add_elite(self, ind: ScheduleIndividual, score: float) -> None:
        ind = copy.deepcopy(ind)
        ind.fitness = max(ind.fitness, score)
        self.individuals.append(ind)
        if len(self.individuals) > self.max_size:
            self.individuals = sorted(self.individuals, key=lambda x: x.fitness, reverse=True)[: self.max_size]

    def to_dict(self) -> Dict[str, Any]:
        return {"counter": self._counter, "max_size": self.max_size, "individuals": [x.to_dict() for x in self.individuals]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> SchedulePop:
        obj = cls.__new__(cls)
        obj.max_size = int(d["max_size"])
        obj._counter = int(d["counter"])
        obj.individuals = [ScheduleIndividual.from_dict(x) for x in d["individuals"]]
        return obj


class KirMutationPop:
    """Population C: Typed single- and interacting multi-mutation operators on executable KernelModule.body."""

    def __init__(self, include_held_out: bool = True, max_size: int = 48) -> None:
        self.include_held_out = include_held_out
        self.max_size = max_size
        self._counter = 0
        self.catalog: Tuple[str, ...] = ALL_KIR_MUTATIONS if include_held_out else STANDARD_KIR_MUTATIONS
        self.individuals: List[KirMutationIndividual] = [
            KirMutationIndividual(self._next_id(), [op], seed=i, is_held_out=(op in HELD_OUT_KIR_MUTATIONS))
            for i, op in enumerate(self.catalog)
        ]

    def _next_id(self) -> str:
        self._counter += 1
        return f"kir_{self._counter}"

    def sample(self, rng: random.Random, *, preferred_op: Optional[str] = None, held_out_only: bool = False) -> KirMutationIndividual:
        if preferred_op is not None:
            return KirMutationIndividual(
                self._next_id(), [preferred_op], seed=rng.randrange(1, 1_000_000),
                is_held_out=(preferred_op in HELD_OUT_KIR_MUTATIONS),
            )
        pool = [x for x in self.individuals if (not held_out_only or x.is_held_out)]
        if not pool:
            pool = self.individuals
        return copy.deepcopy(rng.choice(pool))

    def mutate(self, ind: KirMutationIndividual, rng: random.Random, *, preferred_op: Optional[str] = None) -> KirMutationIndividual:
        ops = list(ind.ops)
        roll = rng.random()
        new_op = preferred_op or rng.choice(self.catalog)
        if roll < 0.45 and len(ops) < 4:
            # Multi-mutation composition
            ops.append(new_op)
        elif roll < 0.80 or not ops:
            # Replace single op
            idx = rng.randrange(len(ops)) if ops else 0
            if ops:
                ops[idx] = new_op
            else:
                ops = [new_op]
        else:
            # Shrink chain
            if len(ops) > 1:
                ops.pop(rng.randrange(len(ops)))
        return KirMutationIndividual(
            self._next_id(), ops, seed=rng.randrange(1, 1_000_000),
            is_held_out=any(o in HELD_OUT_KIR_MUTATIONS for o in ops),
        )

    def crossover(self, a: KirMutationIndividual, b: KirMutationIndividual, rng: random.Random) -> KirMutationIndividual:
        ops = (a.ops[: max(1, len(a.ops) // 2)] + b.ops[len(b.ops) // 2 :])[:4]
        if not ops:
            ops = [rng.choice(self.catalog)]
        return KirMutationIndividual(
            self._next_id(), ops, seed=rng.randrange(1, 1_000_000),
            is_held_out=any(o in HELD_OUT_KIR_MUTATIONS for o in ops),
        )

    def add_elite(self, ind: KirMutationIndividual, score: float) -> None:
        ind = copy.deepcopy(ind)
        ind.fitness = max(ind.fitness, score)
        self.individuals.append(ind)
        if len(self.individuals) > self.max_size:
            base_keep = min(len(self.catalog), len(self.individuals))
            tail = sorted(self.individuals[base_keep:], key=lambda x: x.fitness, reverse=True)
            self.individuals = self.individuals[:base_keep] + tail[: self.max_size - base_keep]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "counter": self._counter, "max_size": self.max_size,
            "include_held_out": self.include_held_out,
            "individuals": [x.to_dict() for x in self.individuals],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> KirMutationPop:
        obj = cls.__new__(cls)
        obj.max_size = int(d["max_size"])
        obj._counter = int(d["counter"])
        obj.include_held_out = bool(d["include_held_out"])
        obj.catalog = ALL_KIR_MUTATIONS if obj.include_held_out else STANDARD_KIR_MUTATIONS
        obj.individuals = [KirMutationIndividual.from_dict(x) for x in d["individuals"]]
        return obj


class TargetMutationPop:
    """Population D: Emitted CPU C++ / CUDA .cu / ROCm .hip / Triton source mutations."""

    def __init__(self, include_held_out: bool = True, max_size: int = 48) -> None:
        self.include_held_out = include_held_out
        self.max_size = max_size
        self._counter = 0
        self.catalog: Tuple[str, ...] = ALL_TARGET_MUTATIONS if include_held_out else STANDARD_TARGET_MUTATIONS
        langs = ("cpu", "cuda", "rocm", "triton")
        self.individuals: List[TargetMutationIndividual] = [
            TargetMutationIndividual(
                self._next_id(), [op], target_lang=langs[i % len(langs)], seed=i,
                is_held_out=(op in HELD_OUT_TARGET_MUTATIONS),
            )
            for i, op in enumerate(self.catalog)
        ]

    def _next_id(self) -> str:
        self._counter += 1
        return f"tgt_{self._counter}"

    def sample(self, rng: random.Random, *, target_lang: Optional[str] = None, preferred_op: Optional[str] = None, held_out_only: bool = False) -> TargetMutationIndividual:
        if preferred_op is not None:
            return TargetMutationIndividual(
                self._next_id(), [preferred_op],
                target_lang=target_lang or "cpu",
                seed=rng.randrange(1, 1_000_000),
                is_held_out=(preferred_op in HELD_OUT_TARGET_MUTATIONS),
            )
        pool = [
            x for x in self.individuals
            if (target_lang is None or x.target_lang == target_lang) and (not held_out_only or x.is_held_out)
        ]
        if not pool:
            pool = self.individuals
        return copy.deepcopy(rng.choice(pool))

    def mutate(self, ind: TargetMutationIndividual, rng: random.Random, *, preferred_op: Optional[str] = None) -> TargetMutationIndividual:
        ops = list(ind.ops)
        new_op = preferred_op or rng.choice(self.catalog)
        if rng.random() < 0.45 and len(ops) < 3:
            ops.append(new_op)
        else:
            ops = [new_op]
        lang = ind.target_lang if rng.random() < 0.75 else rng.choice(["cpu", "cuda", "rocm", "triton"])
        return TargetMutationIndividual(
            self._next_id(), ops, target_lang=lang, seed=rng.randrange(1, 1_000_000),
            is_held_out=any(o in HELD_OUT_TARGET_MUTATIONS for o in ops),
        )

    def crossover(self, a: TargetMutationIndividual, b: TargetMutationIndividual, rng: random.Random) -> TargetMutationIndividual:
        ops = (a.ops[:1] + b.ops[:1])[:3]
        return TargetMutationIndividual(
            self._next_id(), ops, target_lang=a.target_lang, seed=rng.randrange(1, 1_000_000),
            is_held_out=any(o in HELD_OUT_TARGET_MUTATIONS for o in ops),
        )

    def add_elite(self, ind: TargetMutationIndividual, score: float) -> None:
        ind = copy.deepcopy(ind)
        ind.fitness = max(ind.fitness, score)
        self.individuals.append(ind)
        if len(self.individuals) > self.max_size:
            base_keep = min(len(self.catalog), len(self.individuals))
            tail = sorted(self.individuals[base_keep:], key=lambda x: x.fitness, reverse=True)
            self.individuals = self.individuals[:base_keep] + tail[: self.max_size - base_keep]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "counter": self._counter, "max_size": self.max_size,
            "include_held_out": self.include_held_out,
            "individuals": [x.to_dict() for x in self.individuals],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> TargetMutationPop:
        obj = cls.__new__(cls)
        obj.max_size = int(d["max_size"])
        obj._counter = int(d["counter"])
        obj.include_held_out = bool(d["include_held_out"])
        obj.catalog = ALL_TARGET_MUTATIONS if obj.include_held_out else STANDARD_TARGET_MUTATIONS
        obj.individuals = [TargetMutationIndividual.from_dict(x) for x in d["individuals"]]
        return obj


class ContractDispatchPop:
    """Population E: Launch geometry, ABI dtype_map, bundle dispatch, hardware-contract & stale-cert mutations."""

    def __init__(self, max_size: int = 32) -> None:
        self.max_size = max_size
        self._counter = 0
        self.individuals: List[ContractDispatchIndividual] = [
            ContractDispatchIndividual(self._next_id(), kind, {})
            for kind in CONTRACT_DISPATCH_MUTATIONS
        ]

    def _next_id(self) -> str:
        self._counter += 1
        return f"cd_{self._counter}"

    def sample(self, rng: random.Random, *, kind: Optional[str] = None) -> ContractDispatchIndividual:
        if kind is not None:
            return ContractDispatchIndividual(self._next_id(), kind, {})
        return copy.deepcopy(rng.choice(self.individuals))

    def mutate(self, ind: ContractDispatchIndividual, rng: random.Random) -> ContractDispatchIndividual:
        kind = rng.choice(CONTRACT_DISPATCH_MUTATIONS)
        params: Dict[str, Any] = {}
        if kind == "hw_contract_mismatch":
            params["hw_contract"] = rng.choice(["rocm_cdna", "cuda_ampere", "cuda_default"])
        elif kind == "launch_block_mismatch":
            params["bad_block_x"] = rng.choice([16, 32, 64])
        elif kind == "abi_dtype_corrupt":
            params["bad_c_type"] = rng.choice(["int*", "unsigned short*"])
        return ContractDispatchIndividual(self._next_id(), kind, params)

    def crossover(self, a: ContractDispatchIndividual, b: ContractDispatchIndividual, rng: random.Random) -> ContractDispatchIndividual:
        params = dict(a.params)
        params.update(b.params)
        return ContractDispatchIndividual(self._next_id(), rng.choice([a.kind, b.kind]), params)

    def add_elite(self, ind: ContractDispatchIndividual, score: float) -> None:
        ind = copy.deepcopy(ind)
        ind.fitness = max(ind.fitness, score)
        self.individuals.append(ind)
        if len(self.individuals) > self.max_size:
            self.individuals = sorted(self.individuals, key=lambda x: x.fitness, reverse=True)[: self.max_size]

    def to_dict(self) -> Dict[str, Any]:
        return {"counter": self._counter, "max_size": self.max_size, "individuals": [x.to_dict() for x in self.individuals]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ContractDispatchPop:
        obj = cls.__new__(cls)
        obj.max_size = int(d["max_size"])
        obj._counter = int(d["counter"])
        obj.individuals = [ContractDispatchIndividual.from_dict(x) for x in d["individuals"]]
        return obj


class InputShapePop:
    """Population F: Irregular/prime/tiny/misaligned shapes, NaN/Inf/subnormals, repeated indirects, fully-masked rows & metamorphic inputs."""

    SHAPE_PROFILES = ("prime_tiny", "irregular", "misaligned", "aligned_vec4", "single_elem")
    VALUE_PROFILES = ("normal", "nan_inf", "subnormal_zero", "extreme", "repeated_indirect", "fully_masked", "small_eps_sensitive")
    METAMORPHIC_OPS = (None, "scale_pos", "shift_const", "permute_rows")

    def __init__(self, max_size: int = 32) -> None:
        self.max_size = max_size
        self._counter = 0
        self.individuals: List[InputShapeIndividual] = [
            InputShapeIndividual(self._next_id(), "prime_tiny", "normal", None, seed=11),
            InputShapeIndividual(self._next_id(), "irregular", "normal", None, seed=23),
            InputShapeIndividual(self._next_id(), "misaligned", "small_eps_sensitive", None, seed=37),
            InputShapeIndividual(self._next_id(), "aligned_vec4", "normal", None, seed=41),
            InputShapeIndividual(self._next_id(), "prime_tiny", "nan_inf", None, seed=53),
            InputShapeIndividual(self._next_id(), "irregular", "subnormal_zero", None, seed=67),
            InputShapeIndividual(self._next_id(), "prime_tiny", "extreme", None, seed=79),
            InputShapeIndividual(self._next_id(), "irregular", "repeated_indirect", None, seed=83),
            InputShapeIndividual(self._next_id(), "prime_tiny", "fully_masked", None, seed=97),
            InputShapeIndividual(self._next_id(), "irregular", "normal", "scale_pos", seed=101),
            InputShapeIndividual(self._next_id(), "irregular", "normal", "shift_const", seed=107),
            InputShapeIndividual(self._next_id(), "irregular", "normal", "permute_rows", seed=113),
            InputShapeIndividual(self._next_id(), "single_elem", "normal", None, seed=127),
        ]

    def _next_id(self) -> str:
        self._counter += 1
        return f"inp_{self._counter}"

    def sample(self, rng: random.Random) -> InputShapeIndividual:
        return copy.deepcopy(rng.choice(self.individuals))

    def mutate(self, ind: InputShapeIndividual, rng: random.Random) -> InputShapeIndividual:
        return InputShapeIndividual(
            self._next_id(),
            shape_profile=rng.choice(self.SHAPE_PROFILES) if rng.random() < 0.5 else ind.shape_profile,
            value_profile=rng.choice(self.VALUE_PROFILES) if rng.random() < 0.5 else ind.value_profile,
            metamorphic_op=rng.choice(self.METAMORPHIC_OPS) if rng.random() < 0.35 else ind.metamorphic_op,
            seed=rng.randrange(1, 1_000_000),
        )

    def crossover(self, a: InputShapeIndividual, b: InputShapeIndividual, rng: random.Random) -> InputShapeIndividual:
        return InputShapeIndividual(
            self._next_id(),
            shape_profile=a.shape_profile,
            value_profile=b.value_profile,
            metamorphic_op=rng.choice([a.metamorphic_op, b.metamorphic_op]),
            seed=rng.randrange(1, 1_000_000),
        )

    def materialize_dims_and_inputs(
        self, tp: TypedProgram, ind: InputShapeIndividual, default_dims: Optional[Dict[str, int]] = None
    ) -> Tuple[Dict[str, int], Dict[str, Any]]:
        rng = random.Random(ind.seed)
        dims: Dict[str, int] = {}
        prime_pool = [3, 5, 7, 11, 13]
        irreg_pool = [7, 13, 17, 19]
        misaligned_pool = [5, 9, 13, 17, 21]
        vec4_pool = [8, 12, 16]
        for idx, d in enumerate(tp.dims):
            if ind.shape_profile == "single_elem":
                dims[d] = 1
            elif ind.shape_profile == "prime_tiny":
                dims[d] = prime_pool[(ind.seed + idx) % len(prime_pool)]
            elif ind.shape_profile == "misaligned":
                dims[d] = misaligned_pool[(ind.seed + idx) % len(misaligned_pool)]
            elif ind.shape_profile == "aligned_vec4":
                dims[d] = vec4_pool[(ind.seed + idx) % len(vec4_pool)]
            else:
                dims[d] = irreg_pool[(ind.seed + idx) % len(irreg_pool)]
            if tp.contracts:
                # Keep contraction dims moderate for fast execution
                dims[d] = min(dims[d], 16)
        if default_dims:
            for d, v in default_dims.items():
                if d not in dims:
                    dims[d] = v

        inputs = generate_inputs(tp, dims, seed=ind.seed + 17)
        for p in tp.program.inputs:
            if not p.shape:
                continue
            sz = tensor_size(p.shape, dims)
            if p.dtype == "i32":
                if ind.value_profile == "repeated_indirect":
                    # All indices collide on 0 / 1 to stress scatter/gather races!
                    inputs[p.name] = [0 if (i % 3 != 0) else 1 for i in range(sz)]
            elif p.dtype in ("f32", "bf16", "f16"):
                if ind.value_profile == "nan_inf":
                    vals = list(inputs[p.name])
                    specials = [float("nan"), float("inf"), float("-inf"), -0.0, 0.0]
                    for j in range(min(len(specials), sz)):
                        vals[j] = specials[j]
                    inputs[p.name] = vals
                elif ind.value_profile == "subnormal_zero":
                    vals = [0.0, -0.0, 1e-38, -1e-38, 1e-8, -1e-8]
                    arr = [vals[j % len(vals)] for j in range(sz)]
                    inputs[p.name] = arr
                elif ind.value_profile == "extreme":
                    vals = [1e6, -1e6, 1e-6, -1e-6, 0.0, 3.14159]
                    arr = [vals[j % len(vals)] for j in range(sz)]
                    if p.dtype == "f16":
                        arr = [quantize_f16(max(-1e4, min(1e4, v))) for v in arr]
                    elif p.dtype == "bf16":
                        arr = [quantize_bf16(v) for v in arr]
                    inputs[p.name] = arr
                elif ind.value_profile == "fully_masked":
                    # All negative values so `x > 0.0` masks are 100% false across the entire row!
                    arr = [-abs(float(v)) - 0.5 for v in inputs[p.name]]
                    if p.dtype == "f16":
                        arr = [quantize_f16(v) for v in arr]
                    elif p.dtype == "bf16":
                        arr = [quantize_bf16(v) for v in arr]
                    inputs[p.name] = arr
                elif ind.value_profile == "small_eps_sensitive":
                    arr = [0.0 if (j % 2 == 0) else 1e-8 * (j + 1) for j in range(sz)]
                    if p.dtype == "f16":
                        arr = [quantize_f16(v) for v in arr]
                    elif p.dtype == "bf16":
                        arr = [quantize_bf16(v) for v in arr]
                    inputs[p.name] = arr
                else:
                    # Ensure distinct non-zero elements so operand swaps (a-b vs b-a, lane swaps) diverge!
                    arr = [round(rng.uniform(-2.5, 2.5) + 0.13 * (j % 7 + 1), 4) for j in range(sz)]
                    if p.dtype == "f16":
                        arr = [quantize_f16(v) for v in arr]
                    elif p.dtype == "bf16":
                        arr = [quantize_bf16(v) for v in arr]
                    inputs[p.name] = arr
        return dims, inputs

    def add_elite(self, ind: InputShapeIndividual, score: float) -> None:
        ind = copy.deepcopy(ind)
        ind.fitness = max(ind.fitness, score)
        self.individuals.append(ind)
        if len(self.individuals) > self.max_size:
            self.individuals = sorted(self.individuals, key=lambda x: x.fitness, reverse=True)[: self.max_size]

    def to_dict(self) -> Dict[str, Any]:
        return {"counter": self._counter, "max_size": self.max_size, "individuals": [x.to_dict() for x in self.individuals]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> InputShapePop:
        obj = cls.__new__(cls)
        obj.max_size = int(d["max_size"])
        obj._counter = int(d["counter"])
        obj.individuals = [InputShapeIndividual.from_dict(x) for x in d["individuals"]]
        return obj


# Public aliases matching PopulationA..PopulationF specification
PopulationA = SourceGenomePop
PopulationB = SchedulePop
PopulationC = KirMutationPop
PopulationD = TargetMutationPop
PopulationE = ContractDispatchPop
PopulationF = InputShapePop


# ============================================================================
# 4. Typed KIR Mutation Engine (Pop C — Standard + Held-Out)
# ============================================================================

def _walk_kstmts(stmts: List[KStmt]) -> Iterable[KStmt]:
    for s in stmts:
        yield s
        for attr in ("body", "then_body", "else_body"):
            sub = getattr(s, attr, None)
            if sub:
                yield from _walk_kstmts(sub)


def _walk_kexprs_mut(
    e: KExpr,
    visitor: Callable[[KExpr], Optional[KExpr]],
) -> Tuple[KExpr, bool]:
    """Depth-first mutating transform returning `(new_expr, changed)` on first match."""
    res = visitor(e)
    if res is not None:
        return res, True
    if isinstance(e, KBinOp):
        nl, ch = _walk_kexprs_mut(e.lhs, visitor)
        if ch:
            e.lhs = nl
            return e, True
        nr, ch = _walk_kexprs_mut(e.rhs, visitor)
        if ch:
            e.rhs = nr
            return e, True
    elif isinstance(e, KUnOp):
        na, ch = _walk_kexprs_mut(e.arg, visitor)
        if ch:
            e.arg = na
            return e, True
    elif isinstance(e, KFma):
        for attr in ("a", "b", "c"):
            nv, ch = _walk_kexprs_mut(getattr(e, attr), visitor)
            if ch:
                setattr(e, attr, nv)
                return e, True
    elif isinstance(e, KSelect):
        for attr in ("cond", "true_val", "false_val"):
            nv, ch = _walk_kexprs_mut(getattr(e, attr), visitor)
            if ch:
                setattr(e, attr, nv)
                return e, True
    elif isinstance(e, KLoadGmem):
        no, ch = _walk_kexprs_mut(e.offset_u64, visitor)
        if ch:
            e.offset_u64 = no
            return e, True
    elif isinstance(e, KLetExpr):
        nr, ch = _walk_kexprs_mut(e.result, visitor)
        if ch:
            e.result = nr
            return e, True
    return e, False


def _apply_to_first_expr_in_stmts(
    stmts: List[KStmt],
    visitor: Callable[[KExpr], Optional[KExpr]],
    *,
    include_stores_only: bool = False,
) -> bool:
    for st in stmts:
        if isinstance(st, KStoreGmem):
            nv, ch = _walk_kexprs_mut(st.val, visitor)
            if ch:
                st.val = nv
                return True
        elif isinstance(st, KVecStorePack):
            for idx, v in enumerate(st.vals):
                nv, ch = _walk_kexprs_mut(v, visitor)
                if ch:
                    st.vals[idx] = nv
                    return True
        elif not include_stores_only and isinstance(st, KDeclScalar) and st.init is not None:
            nv, ch = _walk_kexprs_mut(st.init, visitor)
            if ch:
                st.init = nv
                return True
        elif not include_stores_only and isinstance(st, KAssign):
            nv, ch = _walk_kexprs_mut(st.rhs, visitor)
            if ch:
                st.rhs = nv
                return True
        elif not include_stores_only and isinstance(st, KMonoidCombine):
            for idx, v in enumerate(st.src_vars):
                nv, ch = _walk_kexprs_mut(v, visitor)
                if ch:
                    st.src_vars[idx] = nv
                    return True
        if isinstance(st, KLoop):
            if _apply_to_first_expr_in_stmts(st.body, visitor, include_stores_only=include_stores_only):
                return True
        elif isinstance(st, KIf):
            if not include_stores_only:
                nc, ch = _walk_kexprs_mut(st.cond, visitor)
                if ch:
                    st.cond = nc
                    return True
            if _apply_to_first_expr_in_stmts(st.then_body, visitor, include_stores_only=include_stores_only):
                return True
            if _apply_to_first_expr_in_stmts(st.else_body, visitor, include_stores_only=include_stores_only):
                return True
    return False


def apply_kir_mutation(km: KernelModule, op: str) -> Tuple[KernelModule, bool, str]:
    """Apply a single typed KIR mutation to a deep copy of `km` (source AST untouched!)."""
    mut = copy.deepcopy(km)

    if op == "kir_swap_add_sub":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KBinOp) and e.op in ("+", "-"):
                e.op = "-" if e.op == "+" else "+"
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=True)
        if not ch:
            ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=False)
        return mut, ch, f"kir:{op}"

    if op == "kir_swap_mul_div":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KBinOp) and e.op in ("*", "/"):
                e.op = "/" if e.op == "*" else "*"
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=True)
        if not ch:
            ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=False)
        return mut, ch, f"kir:{op}"

    if op == "kir_flip_predicate":
        flip = {"==": "!=", "!=": "==", "<": ">=", ">=": "<", "<=": ">", ">": "<="}
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KBinOp) and e.op in flip:
                if not (isinstance(e.lhs, KLit) and isinstance(e.rhs, KLit)):
                    e.op = flip[e.op]
                    return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis)
        return mut, ch, f"kir:{op}"

    if op == "kir_corrupt_loop_step":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KLoop) and isinstance(st.step, KLit) and int(st.step.value) == 1:
                st.step = KLit(2, st.step.dtype)
                return mut, True, f"kir:{op}({st.var}+=2)"
        return mut, False, f"kir:{op}:no_site"

    if op == "kir_corrupt_loop_bound":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KLoop):
                st.end = KBinOp("-", copy.deepcopy(st.end), KLit(1, "i32"))
                return mut, True, f"kir:{op}({st.var}<end-1)"
        return mut, False, f"kir:{op}:no_site"

    if op == "kir_swap_vec_lanes":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KVecStorePack) and len(st.vals) >= 2:
                st.vals[0], st.vals[1] = st.vals[1], st.vals[0]
                return mut, True, f"kir:{op}(lanes[0]<->lanes[1])"
        return mut, False, f"kir:{op}:no_site"

    if op == "kir_dup_vec_lane0":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KVecStorePack) and len(st.vals) >= 2:
                st.vals = [copy.deepcopy(st.vals[0]) for _ in range(len(st.vals))]
                return mut, True, f"kir:{op}(lane0_x{len(st.vals)})"
        return mut, False, f"kir:{op}:no_site"

    if op == "kir_remove_scalar_tail":
        for st in mut.body:
            if isinstance(st, KIf) and st.else_body:
                before = len(st.then_body)
                st.then_body = [s for s in st.then_body if not (isinstance(s, KIf) and not s.else_body)]
                if len(st.then_body) < before:
                    return mut, True, f"kir:{op}(removed_tail)"
        return mut, False, f"kir:{op}:no_site"

    if op == "kir_dup_atomic":
        def _dup(stmts: List[KStmt]) -> bool:
            for idx, st in enumerate(stmts):
                if isinstance(st, KStoreGmem) and st.is_atomic:
                    stmts.insert(idx + 1, copy.deepcopy(st))
                    return True
                for attr in ("body", "then_body", "else_body"):
                    sub = getattr(st, attr, None)
                    if sub and _dup(sub):
                        return True
            return False
        ch = _dup(mut.body)
        return mut, ch, f"kir:{op}"

    if op == "kir_zero_gmem_offset":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KStoreGmem):
                st.offset_u64 = KLit(0, "u64")
                return mut, True, f"kir:{op}({st.tensor}[0])"
        return mut, False, f"kir:{op}:no_site"

    if op == "kir_drop_barrier":
        def _drop(stmts: List[KStmt]) -> bool:
            for idx, st in enumerate(stmts):
                if isinstance(st, (KCtaBarrier, KAsyncWait)):
                    stmts.pop(idx)
                    return True
                for attr in ("body", "then_body", "else_body"):
                    sub = getattr(st, attr, None)
                    if sub and _drop(sub):
                        return True
            return False
        ch = _drop(mut.body)
        return mut, ch, f"kir:{op}"

    if op == "kir_corrupt_precision_tag":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KUnOp) and e.op in ("exp", "rsqrt", "f16", "bf16"):
                e.precision_tag = "fast_exp" if e.precision_tag == "exact" else "exact"
                return e
            if isinstance(e, KBinOp) and e.op in ("+", "-", "*", "/"):
                e.precision_tag = "fast_exp"
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis)
        return mut, ch, f"kir:{op}"

    if op == "kir_perturb_small_lit":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KLit) and e.dtype == "f32":
                v = float(e.value)
                if 0.0 < abs(v) < 1e-6:
                    e.value = v * 2.0
                else:
                    e.value = v + 1e-8
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=True)
        if not ch:
            ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=False)
        return mut, ch, f"kir:{op}"

    if op == "kir_swap_sub_operands":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KBinOp) and e.op == "-":
                e.lhs, e.rhs = e.rhs, e.lhs
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=True)
        if not ch:
            ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=False)
        return mut, ch, f"kir:{op}"

    if op == "kir_swap_comm_operands":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KBinOp) and e.op in ("+", "*"):
                e.lhs, e.rhs = e.rhs, e.lhs
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=True)
        if not ch:
            ch = _apply_to_first_expr_in_stmts(mut.body, _vis, include_stores_only=False)
        return mut, ch, f"kir:{op}"

    # --- Held-Out KIR Mutation Family (HELD_OUT_KIR_MUTATIONS) ---
    if op == "kir_ho_negate_store_val":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KStoreGmem):
                st.val = KUnOp("-", st.val)
                return mut, True, f"kir_ho:{op}"
            if isinstance(st, KVecStorePack) and st.vals:
                st.vals[0] = KUnOp("-", st.vals[0])
                return mut, True, f"kir_ho:{op}"
        return mut, False, f"kir_ho:{op}:no_site"

    if op == "kir_ho_swap_select_branches":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KSelect):
                e.true_val, e.false_val = e.false_val, e.true_val
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis)
        return mut, ch, f"kir_ho:{op}"

    if op == "kir_ho_corrupt_u64_stride":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KStoreGmem):
                def _vis_ld(e: KExpr) -> Optional[KExpr]:
                    if isinstance(e, KLoadGmem):
                        e.offset_u64 = KBinOp("+", e.offset_u64, KLit(1, "u64"))
                        return e
                    return None
                nv, ch = _walk_kexprs_mut(st.val, _vis_ld)
                if ch:
                    st.val = nv
                    return mut, True, f"kir_ho:{op}"
        return mut, False, f"kir_ho:{op}:no_site"

    if op == "kir_ho_corrupt_literal_ulps":
        def _vis(e: KExpr) -> Optional[KExpr]:
            if isinstance(e, KLit) and e.dtype == "f32" and abs(float(e.value)) > 0.0:
                e.value = float(e.value) + 1e-3
                return e
            return None
        ch = _apply_to_first_expr_in_stmts(mut.body, _vis)
        return mut, ch, f"kir_ho:{op}"

    if op == "kir_ho_drop_monoid_combine":
        for st in _walk_kstmts(mut.body):
            if isinstance(st, KMonoidCombine) and st.src_vars:
                st.src_vars[0] = KLit(0.0, "f32")
                return mut, True, f"kir_ho:{op}"
        return mut, False, f"kir_ho:{op}:no_site"

    return mut, False, f"kir:unknown:{op}"


def apply_kir_mutation_chain(km: KernelModule, ops: Sequence[str]) -> Tuple[KernelModule, List[str], List[str]]:
    """Compose a sequence of KIR mutations, returning `(mut_km, applied_ops, descriptions)`."""
    cur = copy.deepcopy(km)
    applied: List[str] = []
    descs: List[str] = []
    for op in ops:
        nxt, ch, desc = apply_kir_mutation(cur, op)
        if ch:
            cur = nxt
            applied.append(op)
            descs.append(desc)
    return cur, applied, descs


# ============================================================================
# 5. Target Source Mutation Engine (Pop D — CPU C++ / CUDA / ROCm / Triton)
# ============================================================================

def emit_triton_preview(km: KernelModule, fn_name: str) -> str:
    """Emit a structured Triton `@triton.jit` kernel preview for TargetMutationPop fuzzing."""
    params = ", ".join(f"{p.name}_ptr" for p in km.params if p.shape)
    dims = ", ".join(km.dim_args)
    sig = ", ".join(x for x in (params, dims, "BLOCK_SIZE: tl.constexpr") if x)
    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def {fn_name}({sig}):",
        "    pid = tl.program_id(axis=0)",
        "    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)",
    ]
    out_p = km.program.outputs[0].name if km.program.outputs else "Y"
    in_ps = [p.name for p in km.program.inputs if p.shape]
    bound = km.dim_args[0] if km.dim_args else "N"
    lines.append(f"    mask = offs < {bound}")
    for inp in in_ps:
        lines.append(f"    {inp}_v = tl.load({inp}_ptr + offs, mask=mask, other=0.0)")
    if len(in_ps) >= 2:
        lines.append(f"    res = ({in_ps[0]}_v) - ({in_ps[1]}_v)")
    elif len(in_ps) == 1:
        lines.append(f"    res = ({in_ps[0]}_v) * 2.0 + 1.0")
    else:
        lines.append("    res = 0.0")
    lines.append(f"    tl.store({out_p}_ptr + offs, res, mask=mask)")
    return "\n".join(lines) + "\n"


def _find_kernel_body_span(code: str, fn_name: str) -> Tuple[int, int]:
    """Locate the `{ ... }` body of kernel `fn_name` in C++/CUDA/ROCm source so helper code is untouched."""
    m = re.search(rf"\b{re.escape(fn_name)}\s*\([^)]*\)\s*\{{", code, flags=re.DOTALL)
    if not m:
        return 0, len(code)
    start = m.end() - 1
    depth = 0
    for idx in range(start, len(code)):
        if code[idx] == "{":
            depth += 1
        elif code[idx] == "}":
            depth -= 1
            if depth == 0:
                return start, idx + 1
    return start, len(code)


def _swap_balanced_binop(body: str, op_sym: str) -> Tuple[str, bool]:
    """Swap operands of the first parenthesised binary `((lhs) <op_sym> (rhs))` expression."""
    needle = f") {op_sym} ("
    pos = body.find(needle)
    while pos >= 0:
        # Walk left from pos to match the opening '(' of lhs
        depth = 0
        l_start = pos
        while l_start >= 0:
            if body[l_start] == ")":
                depth += 1
            elif body[l_start] == "(":
                depth -= 1
                if depth == 0:
                    break
            l_start -= 1
        # Walk right from pos + len(needle) - 1 to match the closing ')' of rhs
        r_start = pos + len(needle) - 1
        depth = 0
        r_end = r_start
        while r_end < len(body):
            if body[r_end] == "(":
                depth += 1
            elif body[r_end] == ")":
                depth -= 1
                if depth == 0:
                    break
            r_end += 1
        if l_start >= 0 and r_end < len(body) and body[l_start] == "(" and body[r_end] == ")":
            lhs_s = body[l_start : pos + 1]
            rhs_s = body[r_start : r_end + 1]
            if ";" not in lhs_s and ";" not in rhs_s and lhs_s != rhs_s:
                return body[:l_start] + f"{rhs_s} {op_sym} {lhs_s}" + body[r_end + 1 :], True
        pos = body.find(needle, pos + len(needle))
    return body, False


def apply_target_mutation(code: str, op: str, *, fn_name: str = "") -> Tuple[str, bool, str]:
    """Apply a single target-source mutation inside the kernel body of CPU/CUDA/ROCm/Triton code."""
    s, e = _find_kernel_body_span(code, fn_name) if fn_name else (0, len(code))
    head, body, tail = code[:s], code[s:e], code[e:]

    def _finish(new_body: str, ch: bool) -> Tuple[str, bool, str]:
        return head + new_body + tail, ch, f"tgt:{op}"

    if op == "tgt_arith_swap":
        if " + " in body:
            return _finish(body.replace(" + ", " - ", 1), True)
        if " - " in body:
            return _finish(body.replace(" - ", " + ", 1), True)
        if " * " in body:
            return _finish(body.replace(" * ", " / ", 1), True)
        return _finish(body, False)

    if op == "tgt_cast_corrupt":
        if "(float)" in body:
            return _finish(body.replace("(float)", "(int)", 1), True)
        if "bean_bf16_to_f32" in body:
            return _finish(body.replace("bean_bf16_to_f32", "(float)", 1), True)
        return _finish(body, False)

    if op == "tgt_loop_stride_2":
        m = re.search(r"(\b[A-Za-z_][A-Za-z0-9_]*\s*\+=\s*)1(\s*\))", body)
        if m:
            nb = body[: m.start()] + m.group(1) + "2" + m.group(2) + body[m.end() :]
            return _finish(nb, True)
        m2 = re.search(r"\+\+([A-Za-z_][A-Za-z0-9_]*)\s*\)", body)
        if m2:
            nb = body[: m2.start()] + f"{m2.group(1)} += 2)" + body[m2.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_index_zero":
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\[\s*([^\]]+)\s*\]\s*=", body)
        if m and m.group(2).strip() != "0":
            nb = body[: m.start()] + f"{m.group(1)}[0] =" + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_swizzle_zero":
        m = re.search(r"\^\s*\([^)]+\)", body)
        if m:
            nb = body[: m.start()] + "^ (0)" + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_lit_perturb":
        m = re.search(r"\b(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)f\b", body)
        if m:
            v = float(m.group(1))
            nv = (v * 2.0) if (0.0 < abs(v) < 1e-6) else (v + 1.0)
            rep = f"{repr(nv)}f"
            nb = body[: m.start()] + rep + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_wait_depth_corrupt":
        m = re.search(r"cp\.async\.wait_group\s+(\d+)", body)
        if m:
            nb = body[: m.start()] + "cp.async.wait_group 99" + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_swap_sub_order":
        nb, ch = _swap_balanced_binop(body, "-")
        return _finish(nb, ch)

    if op == "tgt_drop_barrier":
        if "__syncthreads();" in body:
            return _finish(body.replace("__syncthreads();", "/* barrier dropped */", 1), True)
        return _finish(body, False)

    if op == "tgt_swap_comm_add":
        nb, ch = _swap_balanced_binop(body, "+")
        return _finish(nb, ch)

    # --- Held-Out Target Mutation Family (HELD_OUT_TARGET_MUTATIONS) ---
    if op == "tgt_ho_invert_ternary":
        m = re.search(r"\?\s*\(([^?:]+)\)\s*:\s*\(([^?;]+)\)", body)
        if m:
            nb = body[: m.start()] + f"? ({m.group(2)}) : ({m.group(1)})" + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_ho_flip_cmp_lt_le":
        m = re.search(r"(\w+)\s*>\s*([0-9.eE+-]+f?)", body)
        if m:
            nb = body[: m.start()] + f"{m.group(1)} < {m.group(2)}" + body[m.end() :]
            return _finish(nb, True)
        m2 = re.search(r"(\w+)\s*<\s*(\w+);", body)
        if m2:
            nb = body[: m2.start()] + f"{m2.group(1)} <= {m2.group(2)};" + body[m2.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_ho_corrupt_fma_addend":
        m = re.search(r"(fmaf|std::fmaf)\(([^,]+),([^,]+),([^)]+)\)", body)
        if m:
            nb = body[: m.start()] + f"{m.group(1)}({m.group(2)},{m.group(3)}, 0.0f)" + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_ho_swap_div_operands":
        m = re.search(r"\(\s*([^;/()]+)\s*/\s*([^;/()]+)\s*\)", body)
        if m:
            nb = body[: m.start()] + f"({m.group(2).strip()} / {m.group(1).strip()})" + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    if op == "tgt_ho_zero_store_rhs":
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*\[[^\]]+\])\s*=\s*([^;]+);", body)
        if m:
            nb = body[: m.start()] + f"{m.group(1)} = 0.0f;" + body[m.end() :]
            return _finish(nb, True)
        return _finish(body, False)

    return _finish(body, False)


def apply_target_mutation_chain(code: str, ops: Sequence[str], *, fn_name: str = "") -> Tuple[str, List[str], List[str]]:
    cur = code
    applied: List[str] = []
    descs: List[str] = []
    for op in ops:
        nxt, ch, desc = apply_target_mutation(cur, op, fn_name=fn_name)
        if ch:
            cur = nxt
            applied.append(op)
            descs.append(desc)
    return cur, applied, descs


# ============================================================================
# 6. Isolated Resource-Limited Execution Sandbox (Subprocess + rlimit + Canaries)
# ============================================================================

def _make_rlimit_preexec(cpu_limit_s: int, mem_mb: int) -> Callable[[], None]:
    def _set_limits() -> None:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
        except Exception:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except Exception:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
        except Exception:
            pass
        try:
            mem_bytes = mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_DATA, (mem_bytes, mem_bytes))
        except Exception:
            pass
    return _set_limits


class IsolatedSandbox:
    """Runs compiled native CPU C++ (and CUDA .cu) kernels ONLY inside isolated
    subprocesses with strict timeouts, `resource.setrlimit`, magic canary-guarded
    buffers, and static safety screening (NEVER executes arbitrary host commands!)."""

    def __init__(
        self,
        *,
        compile_timeout_s: float = 15.0,
        exec_timeout_s: float = 4.0,
        cpu_rlimit_s: int = 4,
        mem_mb: int = 512,
    ) -> None:
        self.compile_timeout_s = compile_timeout_s
        self.exec_timeout_s = exec_timeout_s
        self.cpu_rlimit_s = cpu_rlimit_s
        self.mem_mb = mem_mb
        self._gxx = shutil.which("g++")
        self._nvcc = shutil.which("nvcc")

    def _c_elem_type(self, dt: str) -> str:
        return {
            "f32": "float",
            "f16": "unsigned short",
            "bf16": "unsigned short",
            "i32": "int",
        }.get(dt, "float")

    def _build_cpu_harness(
        self,
        kernel_cpp: str,
        km: KernelModule,
        fn_name: str,
        dims: Dict[str, int],
        inputs: Dict[str, Any],
    ) -> str:
        """Build a standalone C++ canary-guarded test driver invoking `fn_name`."""
        lines: List[str] = [
            kernel_cpp,
            "",
            "#include <cstdio>",
            "#include <cstdlib>",
            "#include <cstring>",
            "#include <vector>",
            "",
            "int main() {",
            f"  const int CANARY = {CANARY_ELEMS};",
            f"  const uint32_t MAGIC_U32 = 0x{CANARY_MAGIC_F32_HEX:08X}u;",
            f"  const unsigned short MAGIC_U16 = 0x{CANARY_MAGIC_U16:04X}u;",
            "  float MAGIC_F32; std::memcpy(&MAGIC_F32, &MAGIC_U32, 4);",
            "  bool canary_ok = true;",
        ]
        call_args: List[str] = []
        out_specs: List[Tuple[str, str, int]] = []
        for p in km.params:
            ct = self._c_elem_type(p.dtype)
            if not p.shape:
                val = inputs[p.name]
                if p.dtype == "i32":
                    lines.append(f"  int arg_{p.name} = {int(val)};")
                else:
                    lines.append(f"  float arg_{p.name} = {repr(float(val))}f;")
                call_args.append(f"arg_{p.name}")
                continue
            sz = tensor_size(p.shape, dims)
            if p.is_output:
                lines.append(f"  std::vector<{ct}> buf_{p.name}({sz} + 2 * CANARY, ({ct})0);")
                out_specs.append((p.name, p.dtype, sz))
            else:
                raw = inputs[p.name]
                init_vals: List[str] = []
                for v in raw:
                    if p.dtype == "i32":
                        init_vals.append(str(int(v)))
                    elif p.dtype == "bf16":
                        init_vals.append(f"{f32_to_bf16_u16(float(v))}u")
                    elif p.dtype == "f16":
                        init_vals.append(f"{f32_to_f16_u16(float(v))}u")
                    else:
                        fv = float(v)
                        if math.isnan(fv):
                            init_vals.append("std::numeric_limits<float>::quiet_NaN()")
                        elif math.isinf(fv):
                            init_vals.append("std::numeric_limits<float>::infinity()" if fv > 0 else "-std::numeric_limits<float>::infinity()")
                        else:
                            init_vals.append(f"{repr(fv)}f")
                lines.append(f"  std::vector<{ct}> buf_{p.name}({sz} + 2 * CANARY, ({ct})0);")
                if init_vals:
                    lines.append(f"  static const {ct} init_{p.name}[{sz}] = {{{', '.join(init_vals)}}};")
                    lines.append(f"  for (int i = 0; i < {sz}; ++i) buf_{p.name}[CANARY + i] = init_{p.name}[i];")
            # Fill pre & post canary guards
            if p.dtype == "f32":
                lines.append(f"  for (int c = 0; c < CANARY; ++c) {{ buf_{p.name}[c] = MAGIC_F32; buf_{p.name}[CANARY + {sz} + c] = MAGIC_F32; }}")
            elif p.dtype in ("bf16", "f16"):
                lines.append(f"  for (int c = 0; c < CANARY; ++c) {{ buf_{p.name}[c] = MAGIC_U16; buf_{p.name}[CANARY + {sz} + c] = MAGIC_U16; }}")
            else:
                lines.append(f"  for (int c = 0; c < CANARY; ++c) {{ buf_{p.name}[c] = (int)MAGIC_U32; buf_{p.name}[CANARY + {sz} + c] = (int)MAGIC_U32; }}")
            call_args.append(f"(buf_{p.name}.data() + CANARY)")

        for d in km.dim_args:
            call_args.append(str(int(dims[d])))

        lines.append(f"  {fn_name}(" + ", ".join(call_args) + ");")

        # Verify ALL pre and post canary guards bit-for-bit!
        for p in km.params:
            if not p.shape:
                continue
            sz = tensor_size(p.shape, dims)
            if p.dtype == "f32":
                lines.append(
                    f"  for (int c = 0; c < CANARY; ++c) {{"
                    f" uint32_t u1, u2; std::memcpy(&u1, &buf_{p.name}[c], 4); std::memcpy(&u2, &buf_{p.name}[CANARY + {sz} + c], 4);"
                    f" if (u1 != MAGIC_U32 || u2 != MAGIC_U32) canary_ok = false; }}"
                )
            elif p.dtype in ("bf16", "f16"):
                lines.append(
                    f"  for (int c = 0; c < CANARY; ++c) {{"
                    f" if (buf_{p.name}[c] != MAGIC_U16 || buf_{p.name}[CANARY + {sz} + c] != MAGIC_U16) canary_ok = false; }}"
                )
            else:
                lines.append(
                    f"  for (int c = 0; c < CANARY; ++c) {{"
                    f" if ((uint32_t)buf_{p.name}[c] != MAGIC_U32 || (uint32_t)buf_{p.name}[CANARY + {sz} + c] != MAGIC_U32) canary_ok = false; }}"
                )

        # Emit JSON payload on stdout
        lines.append('  std::printf("{\\"canary_ok\\": %s, \\"outputs\\": {", canary_ok ? "true" : "false");')
        for oi, (oname, odt, osz) in enumerate(out_specs):
            if oi > 0:
                lines.append('  std::printf(", ");')
            lines.append(f'  std::printf("\\"{oname}\\": [");')
            lines.append(f"  for (int i = 0; i < {osz}; ++i) {{")
            lines.append('    if (i > 0) std::printf(", ");')
            if odt == "bf16":
                lines.append(f"    float fv = bean_bf16_to_f32(buf_{oname}[CANARY + i]);")
            elif odt == "f16":
                lines.append(f"    float fv = bean_f16_to_f32(buf_{oname}[CANARY + i]);")
            else:
                lines.append(f"    float fv = (float)buf_{oname}[CANARY + i];")
            lines.append('    if (!std::isfinite(fv)) std::printf("null"); else std::printf("%.9g", (double)fv);')
            lines.append("  }")
            lines.append('  std::printf("]");')
        lines.append('  std::printf("}}\\n");')
        lines.append("  return canary_ok ? 0 : 77;")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def run_cpu_kernel(
        self,
        kernel_cpp: str,
        km: KernelModule,
        fn_name: str,
        dims: Dict[str, int],
        inputs: Dict[str, Any],
        *,
        exec_timeout_s: Optional[float] = None,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        safe, reason = validate_safe_kernel_source(kernel_cpp)
        if not safe:
            return SandboxResult(ok=False, safety_rejected=True, error=reason, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if not self._gxx:
            return SandboxResult(ok=False, compile_failed=True, error="g++ not available")

        harness = self._build_cpu_harness(kernel_cpp, km, fn_name, dims, inputs)
        with tempfile.TemporaryDirectory(prefix="beanfuzz_cpu_") as tmpdir:
            src_p = Path(tmpdir) / "kernel_harness.cpp"
            bin_p = Path(tmpdir) / "kernel_bin"
            src_p.write_text(harness, encoding="utf-8")
            try:
                comp = subprocess.run(
                    [self._gxx, "-O1", "-std=c++17", str(src_p), "-o", str(bin_p), "-lm"],
                    capture_output=True,
                    text=True,
                    timeout=self.compile_timeout_s,
                    preexec_fn=_make_rlimit_preexec(int(self.compile_timeout_s) + 2, 1024),
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(ok=False, compile_failed=True, timed_out=True, error="g++ compile timeout", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            if comp.returncode != 0:
                return SandboxResult(ok=False, compile_failed=True, exit_code=comp.returncode, error=comp.stderr[:800], elapsed_ms=(time.perf_counter() - t0) * 1000.0)

            timeout_val = exec_timeout_s if exec_timeout_s is not None else self.exec_timeout_s
            try:
                run = subprocess.run(
                    [str(bin_p)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_val,
                    preexec_fn=_make_rlimit_preexec(max(1, int(math.ceil(timeout_val))), self.mem_mb),
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(ok=False, timed_out=True, error=f"Sandbox execution timed out after {timeout_val}s", elapsed_ms=(time.perf_counter() - t0) * 1000.0)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if run.returncode not in (0, 77):
                return SandboxResult(
                    ok=False, crashed=True, exit_code=run.returncode,
                    error=f"Sandbox process exited with code {run.returncode}: {run.stderr[:400]}",
                    elapsed_ms=elapsed_ms,
                )
            try:
                payload = json.loads(run.stdout.strip().splitlines()[-1])
            except Exception as exc:
                return SandboxResult(
                    ok=False, crashed=True, exit_code=run.returncode,
                    error=f"Malformed sandbox output: {exc}", elapsed_ms=elapsed_ms,
                )
            canary_ok = bool(payload.get("canary_ok", False))
            outs: Dict[str, List[float]] = {}
            for k, arr in payload.get("outputs", {}).items():
                outs[k] = [float("nan") if v is None else float(v) for v in arr]
            return SandboxResult(
                ok=canary_ok,
                outputs=outs,
                canary_ok=canary_ok,
                exit_code=run.returncode,
                elapsed_ms=elapsed_ms,
                error="" if canary_ok else "OOB canary guard corruption detected!",
                backend="cpu_native",
            )

    def run_cuda_kernel(
        self,
        kernel_cu: str,
        km: KernelModule,
        fn_name: str,
        dims: Dict[str, int],
        inputs: Dict[str, Any],
        *,
        exec_timeout_s: Optional[float] = None,
    ) -> SandboxResult:
        """Execute a CUDA `.cu` kernel in an isolated subprocess via `nvcc` with canary guards."""
        t0 = time.perf_counter()
        safe, reason = validate_safe_kernel_source(kernel_cu)
        if not safe:
            return SandboxResult(ok=False, safety_rejected=True, error=reason, backend="cuda_native")
        if not self._nvcc:
            return SandboxResult(ok=False, compile_failed=True, error="nvcc not available", backend="cuda_native")

        gx = max(1, int(eval(str(km.launch.grid_expr[0]), {"__builtins__": {}}, dims)))
        gy = max(1, int(eval(str(km.launch.grid_expr[1]), {"__builtins__": {}}, dims)))
        gz = max(1, int(eval(str(km.launch.grid_expr[2]), {"__builtins__": {}}, dims)))
        bx, by, bz = km.launch.block_dims
        smem_b = int(km.launch.dynamic_smem_bytes)

        lines: List[str] = [
            "#include <cuda_runtime.h>",
            "#include <cstdint>",
            "#include <cstdio>",
            "#include <cstdlib>",
            "#include <cstring>",
            "#include <cmath>",
            "#include <limits>",
            "#include <vector>",
            kernel_cu,
            "",
            "int main() {",
            f"  const int CANARY = {CANARY_ELEMS};",
            f"  const uint32_t MAGIC_U32 = 0x{CANARY_MAGIC_F32_HEX:08X}u;",
            "  float MAGIC_F32; std::memcpy(&MAGIC_F32, &MAGIC_U32, 4);",
            "  bool canary_ok = true;",
        ]
        call_args: List[str] = []
        out_specs: List[Tuple[str, str, int]] = []
        for p in km.params:
            ct = self._c_elem_type(p.dtype)
            if not p.shape:
                val = inputs[p.name]
                lines.append(f"  {ct} arg_{p.name} = {int(val) if p.dtype == 'i32' else repr(float(val)) + 'f'};")
                call_args.append(f"arg_{p.name}")
                continue
            sz = tensor_size(p.shape, dims)
            lines.append(f"  std::vector<{ct}> h_{p.name}({sz} + 2 * CANARY, ({ct})0);")
            if p.is_output:
                out_specs.append((p.name, p.dtype, sz))
            else:
                raw = inputs[p.name]
                inits = []
                for v in raw:
                    if p.dtype == "i32":
                        inits.append(str(int(v)))
                    elif p.dtype == "bf16":
                        inits.append(f"{f32_to_bf16_u16(float(v))}u")
                    elif p.dtype == "f16":
                        inits.append(f"{f32_to_f16_u16(float(v))}u")
                    else:
                        inits.append(f"{repr(float(v))}f")
                if inits:
                    lines.append(f"  static const {ct} init_{p.name}[{sz}] = {{{', '.join(inits)}}};")
                    lines.append(f"  for (int i = 0; i < {sz}; ++i) h_{p.name}[CANARY + i] = init_{p.name}[i];")
            if p.dtype == "f32":
                lines.append(f"  for (int c = 0; c < CANARY; ++c) {{ h_{p.name}[c] = MAGIC_F32; h_{p.name}[CANARY + {sz} + c] = MAGIC_F32; }}")
            elif p.dtype in ("bf16", "f16"):
                lines.append(f"  for (int c = 0; c < CANARY; ++c) {{ h_{p.name}[c] = 0x{CANARY_MAGIC_U16:04X}u; h_{p.name}[CANARY + {sz} + c] = 0x{CANARY_MAGIC_U16:04X}u; }}")
            else:
                lines.append(f"  for (int c = 0; c < CANARY; ++c) {{ h_{p.name}[c] = (int)MAGIC_U32; h_{p.name}[CANARY + {sz} + c] = (int)MAGIC_U32; }}")
            lines.append(f"  {ct}* d_{p.name} = nullptr;")
            lines.append(f"  cudaMalloc(&d_{p.name}, ({sz} + 2 * CANARY) * sizeof({ct}));")
            lines.append(f"  cudaMemcpy(d_{p.name}, h_{p.name}.data(), ({sz} + 2 * CANARY) * sizeof({ct}), cudaMemcpyHostToDevice);")
            call_args.append(f"(d_{p.name} + CANARY)")

        for d in km.dim_args:
            call_args.append(str(int(dims[d])))

        lines.append(f"  dim3 grid({gx}, {gy}, {gz});")
        lines.append(f"  dim3 block({bx}, {by}, {bz});")
        lines.append(f"  {fn_name}<<<grid, block, {smem_b}>>>(" + ", ".join(call_args) + ");")
        lines.append("  cudaError_t err = cudaDeviceSynchronize();")
        lines.append('  if (err != cudaSuccess) { std::fprintf(stderr, "CUDA err: %s\\n", cudaGetErrorString(err)); return 91; }')

        for p in km.params:
            if not p.shape:
                continue
            ct = self._c_elem_type(p.dtype)
            sz = tensor_size(p.shape, dims)
            lines.append(f"  cudaMemcpy(h_{p.name}.data(), d_{p.name}, ({sz} + 2 * CANARY) * sizeof({ct}), cudaMemcpyDeviceToHost);")
            lines.append(f"  cudaFree(d_{p.name});")
            if p.dtype == "f32":
                lines.append(
                    f"  for (int c = 0; c < CANARY; ++c) {{"
                    f" uint32_t u1, u2; std::memcpy(&u1, &h_{p.name}[c], 4); std::memcpy(&u2, &h_{p.name}[CANARY + {sz} + c], 4);"
                    f" if (u1 != MAGIC_U32 || u2 != MAGIC_U32) canary_ok = false; }}"
                )
        lines.append('  std::printf("{\\"canary_ok\\": %s, \\"outputs\\": {", canary_ok ? "true" : "false");')
        for oi, (oname, odt, osz) in enumerate(out_specs):
            if oi > 0:
                lines.append('  std::printf(", ");')
            lines.append(f'  std::printf("\\"{oname}\\": [");')
            lines.append(f"  for (int i = 0; i < {osz}; ++i) {{")
            lines.append('    if (i > 0) std::printf(", ");')
            lines.append(f"    float fv = (float)h_{oname}[CANARY + i];")
            lines.append('    if (!std::isfinite(fv)) std::printf("null"); else std::printf("%.9g", (double)fv);')
            lines.append("  }")
            lines.append('  std::printf("]");')
        lines.append('  std::printf("}}\\n");')
        lines.append("  return canary_ok ? 0 : 77;")
        lines.append("}")
        cu_harness = "\n".join(lines) + "\n"

        with tempfile.TemporaryDirectory(prefix="beanfuzz_cu_") as tmpdir:
            src_p = Path(tmpdir) / "kernel.cu"
            bin_p = Path(tmpdir) / "kernel_cu_bin"
            src_p.write_text(cu_harness, encoding="utf-8")
            try:
                comp = subprocess.run(
                    [self._nvcc, "-O1", str(src_p), "-o", str(bin_p)],
                    capture_output=True, text=True, timeout=max(20.0, self.compile_timeout_s),
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(ok=False, compile_failed=True, timed_out=True, error="nvcc compile timeout", backend="cuda_native")
            if comp.returncode != 0:
                return SandboxResult(ok=False, compile_failed=True, exit_code=comp.returncode, error=comp.stderr[:800], backend="cuda_native")

            timeout_val = exec_timeout_s if exec_timeout_s is not None else max(5.0, self.exec_timeout_s)
            try:
                run = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=timeout_val)
            except subprocess.TimeoutExpired:
                return SandboxResult(ok=False, timed_out=True, error=f"CUDA sandbox timeout ({timeout_val}s)", backend="cuda_native")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if run.returncode not in (0, 77):
                return SandboxResult(ok=False, crashed=True, exit_code=run.returncode, error=run.stderr[:400], elapsed_ms=elapsed_ms, backend="cuda_native")
            payload = json.loads(run.stdout.strip().splitlines()[-1])
            canary_ok = bool(payload.get("canary_ok", False))
            outs = {k: [float("nan") if v is None else float(v) for v in arr] for k, arr in payload.get("outputs", {}).items()}
            return SandboxResult(
                ok=canary_ok, outputs=outs, canary_ok=canary_ok, exit_code=run.returncode,
                elapsed_ms=elapsed_ms, error="" if canary_ok else "CUDA OOB canary corruption", backend="cuda_native",
            )


# ============================================================================
# 7. Equivalence Filter & Metamorphic Testing
# ============================================================================

def compute_max_abs_diff(expected: Dict[str, List[float]], actual: Dict[str, List[float]]) -> float:
    worst = 0.0
    for name, exp_vals in expected.items():
        if name not in actual:
            return float("inf")
        act_vals = actual[name]
        if len(act_vals) != len(exp_vals):
            return float("inf")
        for a, b in zip(exp_vals, act_vals):
            if math.isnan(a) and math.isnan(b):
                continue
            if not math.isfinite(a) or not math.isfinite(b):
                if a != b:
                    return float("inf")
                continue
            d = abs(a - b)
            if d > worst:
                worst = d
    return worst


def compute_oracle_tolerance(
    tp: TypedProgram,
    dims: Dict[str, int],
    inputs: Dict[str, Any],
    expected_outputs: Dict[str, List[float]],
) -> float:
    """Dtype- and condition-number-aware FP32/low-prec vs FP64 rounding tolerance.

    Accounts for IEEE-754 FP32 cancellation when reductions/contractions sum large
    opposite-sign extreme inputs (e.g. `1e6 + -1e6`), while keeping tight `1e-3`
    tolerance on well-conditioned normal / `small_eps_sensitive` inputs!
    """
    dtypes = {p.dtype for p in tp.program.all_params()}
    is_lowp = bool(dtypes & {"bf16", "f16", "f8e4m3", "f8e5m2"})
    has_reduction = bool(tp.monoids or tp.contracts)
    max_in_mag = 1.0
    for p in tp.program.inputs:
        if p.shape and p.dtype in ("f32", "bf16", "f16"):
            for v in inputs.get(p.name, ()):
                fv = abs(float(v))
                if math.isfinite(fv) and fv > max_in_mag:
                    max_in_mag = fv
    max_out_mag = 1.0
    for arr in expected_outputs.values():
        for v in arr:
            fv = abs(float(v))
            if math.isfinite(fv) and fv > max_out_mag:
                max_out_mag = fv
    if is_lowp:
        return max(2e-2, 2e-2 * max(max_out_mag, max_in_mag if has_reduction else 1.0))
    eps_f32 = 1.1920929e-7
    red_len = max(dims.values(), default=1) if has_reduction else 1
    # Guard against FP32 accumulation rounding on extreme magnitudes (e.g. 1e6)
    cond_bound = (8.0 * red_len * eps_f32 * max_in_mag) if has_reduction else (16.0 * eps_f32 * max_out_mag)
    return max(1e-3, 1e-4 * max_out_mag, cond_bound)


class EquivalenceFilter:
    """Distinguishes semantically equivalent mutations (e.g. `a + b` -> `b + a` on
    commutative ops) from genuine non-equivalent semantic counterexamples, and runs
    metamorphic property tests (scaling, shift, row-permutation)."""

    def __init__(self, sandbox: IsolatedSandbox, tol: float = 1e-4) -> None:
        self.sandbox = sandbox
        self.tol = tol

    def classify(
        self,
        orig_tp: TypedProgram,
        mut_km: KernelModule,
        mut_code: str,
        fn_name: str,
        mutation_ops: Sequence[str],
        dims_list: List[Tuple[Dict[str, int], Dict[str, Any]]],
        *,
        target: str = "cpu",
    ) -> EquivalenceResult:
        # Check across multiple diverse input suites!
        worst_diff = 0.0
        tested = 0
        for dims, inputs in dims_list:
            oracle_res = interpret_bean_safe(orig_tp, inputs, dims)
            if not oracle_res.ok:
                continue
            if target == "cpu":
                sb = self.sandbox.run_cpu_kernel(mut_code, mut_km, fn_name, dims, inputs)
            elif target == "cuda":
                sb = self.sandbox.run_cuda_kernel(mut_code, mut_km, fn_name, dims, inputs)
            else:
                # Non-executable target preview (rocm/triton on NVIDIA-only host) -> syntactic check
                is_eq = bool(mutation_ops) and all(op in EQUIVALENT_MUTATION_OPS for op in mutation_ops)
                return EquivalenceResult(
                    is_equivalent=is_eq,
                    reason="algebraic_commutative_rule" if is_eq else "non_executable_target_non_equiv",
                    max_abs_diff=0.0 if is_eq else float("inf"),
                    tested_cases=0,
                )
            tested += 1
            if not sb.ok:
                return EquivalenceResult(
                    is_equivalent=False,
                    reason=f"sandbox_failure:{sb.error}",
                    max_abs_diff=float("inf"),
                    tested_cases=tested,
                )
            diff = compute_max_abs_diff(oracle_res.outputs, sb.outputs)
            worst_diff = max(worst_diff, diff)
            if diff > self.tol:
                return EquivalenceResult(
                    is_equivalent=False,
                    reason=f"fp64_oracle_divergence(max_abs_diff={diff:.6g})",
                    max_abs_diff=diff,
                    tested_cases=tested,
                )

        if tested == 0:
            is_eq = bool(mutation_ops) and all(op in EQUIVALENT_MUTATION_OPS for op in mutation_ops)
            return EquivalenceResult(is_equivalent=is_eq, reason="no_finite_oracle_case", max_abs_diff=0.0, tested_cases=0)

        if all(op in EQUIVALENT_MUTATION_OPS for op in mutation_ops):
            return EquivalenceResult(
                is_equivalent=True,
                reason="provably_commutative_and_numerically_identical",
                max_abs_diff=worst_diff,
                tested_cases=tested,
            )
        return EquivalenceResult(
            is_equivalent=True,
            reason=f"empirically_equivalent_across_{tested}_inputs(max_diff={worst_diff:.3e})",
            max_abs_diff=worst_diff,
            tested_cases=tested,
        )

    def check_metamorphic(
        self,
        tp: TypedProgram,
        tags: Sequence[str],
        dims: Dict[str, int],
        inputs: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Verify metamorphic relations on the FP64 oracle (shift, scale, row-permutation, linearity)."""
        base = interpret_bean_safe(tp, inputs, dims)
        if not base.ok:
            return True, "skipped_domain_fault"

        if "shift_invariant" in tags:
            shifted = copy.deepcopy(inputs)
            for p in tp.program.inputs:
                if p.shape and p.dtype == "f32":
                    shifted[p.name] = [float(v) + 3.5 for v in shifted[p.name]]
            r2 = interpret_bean_safe(tp, shifted, dims)
            if r2.ok:
                diff = compute_max_abs_diff(base.outputs, r2.outputs)
                return (diff <= 1e-5), f"shift_invariance(diff={diff:.3e})"

        if "linear" in tags:
            scaled = copy.deepcopy(inputs)
            c = 2.5
            for p in tp.program.inputs:
                if p.shape and p.dtype == "f32":
                    scaled[p.name] = [float(v) * c for v in scaled[p.name]]
            r2 = interpret_bean_safe(tp, scaled, dims)
            if r2.ok:
                expected_scaled = {k: [v * c for v in arr] for k, arr in base.outputs.items()}
                diff = compute_max_abs_diff(expected_scaled, r2.outputs)
                return (diff <= 1e-5), f"linearity(diff={diff:.3e})"

        if "row_permute_equiv" in tags and "R" in dims and dims["R"] >= 2:
            R = dims["R"]
            perm = list(reversed(range(R)))
            permuted = copy.deepcopy(inputs)
            for p in tp.program.inputs:
                if len(p.shape) == 2 and p.shape[0] == "R":
                    D = dims[p.shape[1]]
                    arr = permuted[p.name]
                    new_arr = []
                    for r in perm:
                        new_arr.extend(arr[r * D : (r + 1) * D])
                    permuted[p.name] = new_arr
            r2 = interpret_bean_safe(tp, permuted, dims)
            if r2.ok:
                expected_perm: Dict[str, List[float]] = {}
                for p in tp.program.outputs:
                    arr = base.outputs[p.name]
                    if len(p.shape) == 1 and p.shape[0] == "R":
                        expected_perm[p.name] = [arr[r] for r in perm]
                    elif len(p.shape) == 2 and p.shape[0] == "R":
                        D = dims[p.shape[1]]
                        na: List[float] = []
                        for r in perm:
                            na.extend(arr[r * D : (r + 1) * D])
                        expected_perm[p.name] = na
                    else:
                        expected_perm[p.name] = arr
                diff = compute_max_abs_diff(expected_perm, r2.outputs)
                return (diff <= 1e-5), f"row_permutation(diff={diff:.3e})"

        return True, "no_applicable_metamorphic_tag"


# ============================================================================
# 8. Evolutionary Search Machinery: UCB1 Bandit, Coverage, Novelty & QD MAP-Elites
# ============================================================================

class UCB1Bandit:
    """Adaptive UCB1 multi-armed bandit for mutation operator selection."""

    def __init__(self, arms: Sequence[str], exploration_c: float = 1.414) -> None:
        self.arms: List[str] = list(arms)
        self.exploration_c = exploration_c
        self.pulls: Dict[str, int] = {a: 0 for a in self.arms}
        self.rewards: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.total_pulls: int = 0

    def ensure_arm(self, arm: str) -> None:
        if arm not in self.pulls:
            self.arms.append(arm)
            self.pulls[arm] = 0
            self.rewards[arm] = 0.0

    def select(self, rng: random.Random, *, subset: Optional[Sequence[str]] = None) -> str:
        cands = list(subset) if subset is not None else self.arms
        for a in cands:
            self.ensure_arm(a)
        unpulled = [a for a in cands if self.pulls[a] == 0]
        if unpulled:
            return rng.choice(unpulled)
        log_n = math.log(max(2, self.total_pulls))
        best_arm = cands[0]
        best_val = -1e18
        for a in cands:
            mean = self.rewards[a] / self.pulls[a]
            bonus = self.exploration_c * math.sqrt(log_n / self.pulls[a])
            val = mean + bonus + rng.uniform(0.0, 1e-6)
            if val > best_val:
                best_val = val
                best_arm = a
        return best_arm

    def update(self, arm: str, reward: float) -> None:
        self.ensure_arm(arm)
        # Normalize reward into [0, 10] scale for stable UCB1 exploration
        norm_r = min(10.0, max(0.0, reward / 100.0))
        self.pulls[arm] += 1
        self.rewards[arm] += norm_r
        self.total_pulls += 1

    def stats(self) -> Dict[str, Any]:
        return {
            "total_pulls": self.total_pulls,
            "arms": {
                a: {
                    "pulls": self.pulls[a],
                    "mean_reward": round(self.rewards[a] / self.pulls[a], 4) if self.pulls[a] else 0.0,
                }
                for a in self.arms
                if self.pulls[a] > 0
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arms": self.arms,
            "exploration_c": self.exploration_c,
            "pulls": self.pulls,
            "rewards": self.rewards,
            "total_pulls": self.total_pulls,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> UCB1Bandit:
        obj = cls(d["arms"], exploration_c=float(d["exploration_c"]))
        obj.pulls = {k: int(v) for k, v in d["pulls"].items()}
        obj.rewards = {k: float(v) for k, v in d["rewards"].items()}
        obj.total_pulls = int(d["total_pulls"])
        return obj


class CoverageTracker:
    """Tracks visited KIR AST node types, Target constructs, and verifier rejection/acceptance paths."""

    def __init__(self) -> None:
        self.kir_nodes: Set[str] = set()
        self.target_patterns: Set[str] = set()
        self.verifier_paths: Set[str] = set()

    def record_kir(self, km: KernelModule) -> int:
        before = len(self.kir_nodes)
        for st in _walk_kstmts(km.body):
            self.kir_nodes.add(type(st).__name__)
            if isinstance(st, KStoreGmem):
                self.kir_nodes.add(f"KStoreGmem:atomic={st.is_atomic}:{st.dtype}")
            elif isinstance(st, KVecStorePack):
                self.kir_nodes.add(f"KVecStorePack:w={st.vec_width}:{st.dtype}")
            elif isinstance(st, KLoop):
                self.kir_nodes.add(f"KLoop:step={getattr(st.step, 'value', 'expr')}")
        return len(self.kir_nodes) - before

    def record_target(self, target: str, code: str) -> int:
        before = len(self.target_patterns)
        checks = (
            ("vec4_store", "make_float4"),
            ("atomic_add", "atomicAdd"),
            ("omp_for", "#pragma omp"),
            ("syncthreads", "__syncthreads"),
            ("cp_async", "cp.async"),
            ("tc_mma", "mma.sync"),
            ("fma", "fmaf("),
            ("ternary", " ? "),
            ("triton_jit", "@triton.jit"),
            ("hip_kernel", "__global__"),
        )
        for tag, tok in checks:
            if tok in code:
                self.target_patterns.add(f"{target}:{tag}")
        self.target_patterns.add(f"{target}:emitted")
        return len(self.target_patterns) - before

    def record_verifier(self, ok: Optional[bool], err: str, defect_class: str) -> int:
        before = len(self.verifier_paths)
        status = "accept" if ok is True else ("reject" if ok is False else "skipped")
        bucket = "clean"
        if err:
            low = err.lower()
            if "decide" in low:
                bucket = "lean_decide_reject"
            elif "serializ" in low or "scanning" in low:
                bucket = "serializer_reject"
            elif "timeout" in low:
                bucket = "lean_timeout"
            elif "axiom" in low:
                bucket = "axiom_reject"
            else:
                bucket = "other_reject"
        self.verifier_paths.add(f"{status}:{defect_class}:{bucket}")
        return len(self.verifier_paths) - before

    @property
    def total_coverage(self) -> int:
        return len(self.kir_nodes) + len(self.target_patterns) + len(self.verifier_paths)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kir_nodes": sorted(self.kir_nodes),
            "target_patterns": sorted(self.target_patterns),
            "verifier_paths": sorted(self.verifier_paths),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> CoverageTracker:
        obj = cls()
        obj.kir_nodes = set(d.get("kir_nodes", []))
        obj.target_patterns = set(d.get("target_patterns", []))
        obj.verifier_paths = set(d.get("verifier_paths", []))
        return obj


class NoveltyArchive:
    """k-NN behavioral novelty archive over discrete feature descriptors."""

    def __init__(self, k: int = 5, max_size: int = 256) -> None:
        self.k = k
        self.max_size = max_size
        self.descriptors: List[Tuple[str, ...]] = []

    def score_and_add(self, desc: Tuple[str, ...]) -> float:
        if not self.descriptors:
            self.descriptors.append(desc)
            return 1.0
        dists = []
        n = max(1, len(desc))
        for prev in self.descriptors:
            m = max(n, len(prev))
            diff = sum(1 for a, b in zip(desc, prev) if a != b) + abs(len(desc) - len(prev))
            dists.append(diff / m)
        dists.sort()
        k_eff = min(self.k, len(dists))
        nov = sum(dists[:k_eff]) / k_eff
        if nov > 0.15 or len(self.descriptors) < 16:
            self.descriptors.append(desc)
            if len(self.descriptors) > self.max_size:
                self.descriptors = self.descriptors[-self.max_size :]
        return nov

    def to_dict(self) -> Dict[str, Any]:
        return {"k": self.k, "max_size": self.max_size, "descriptors": [list(d) for d in self.descriptors]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> NoveltyArchive:
        obj = cls(k=int(d["k"]), max_size=int(d["max_size"]))
        obj.descriptors = [tuple(x) for x in d.get("descriptors", [])]
        return obj


class QDArchive:
    """Quality-Diversity (MAP-Elites) archive indexed by `(mutation_family, defect_class)`."""

    def __init__(self) -> None:
        self.cells: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def cell_key(mutation_family: str, defect_class: str) -> str:
        return f"{mutation_family}::{defect_class}"

    def try_insert(self, rec: EvalRecord) -> bool:
        key = self.cell_key(rec.mutation_family, rec.defect_class)
        entry = {
            "eval_id": rec.eval_id,
            "score": rec.score,
            "mutation_family": rec.mutation_family,
            "defect_class": rec.defect_class,
            "mutation_ops": list(rec.mutation_ops),
            "source_name": rec.source_name,
            "target": rec.target,
            "max_abs_diff": rec.max_abs_diff if math.isfinite(rec.max_abs_diff) else "inf",
            "verifier_ok": rec.verifier_ok,
        }
        if key not in self.cells:
            self.cells[key] = entry
            return True
        prev = self.cells[key]
        if rec.score > prev["score"] or (
            rec.score == prev["score"] and len(rec.mutation_ops) < len(prev["mutation_ops"])
        ):
            self.cells[key] = entry
            return True
        return False

    def summary(self) -> Dict[str, Any]:
        return {
            "num_cells": len(self.cells),
            "cells": dict(self.cells),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"cells": dict(self.cells)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> QDArchive:
        obj = cls()
        obj.cells = dict(d.get("cells", {}))
        return obj


# ============================================================================
# 9. Production Strict Verifier Adapter & Isolated Historical Defect Hooks
# ============================================================================

class VerifierAdapter:
    """Interface wrapping `strict_v1` Lean 4 verification (production or isolated defect hook)."""

    name: str = "production_strict_v1"

    def verify_ml(
        self,
        prog: BeanProgram,
        km: KernelModule,
        target_code: str,
        *,
        kernel_name: Optional[str] = None,
        fp_contract: str = "auto",
        hw_contract: str = "auto",
        timeout_s: int = 45,
    ) -> StrictVerifyResult:
        return verify_ml_strict(
            prog, km, target_code,
            kernel_name=kernel_name or km.name,
            fp_contract=fp_contract,
            hw_contract=hw_contract,
            timeout_s=timeout_s,
        )

    def verify_dispatch(
        self,
        rule_dtype: str,
        spec_dtype: str,
        is_default: bool,
        rule_mode_eq: Dict[str, int],
        spec_mode_consts: Dict[str, int],
        *,
        timeout_s: int = 30,
    ) -> StrictVerifyResult:
        return verify_dispatch_implies_strict(
            rule_dtype, spec_dtype, is_default, rule_mode_eq, spec_mode_consts, timeout_s=timeout_s
        )


def _canonicalize_sub_expr_in_lean_str(s: str, prefix: str) -> str:
    """Isolate historical Defect 4: treat subtraction as commutative by sorting its two sub-terms."""
    # Works on balanced s-expression `(prefix arg1 arg2)`
    out: List[str] = []
    i = 0
    n = len(s)
    pat = f"({prefix} "
    while i < n:
        pos = s.find(pat, i)
        if pos < 0:
            out.append(s[i:])
            break
        out.append(s[i:pos])
        # Parse balanced arguments after pat
        j = pos + len(pat)
        args: List[str] = []
        while j < n and s[j] != ")":
            while j < n and s[j] == " ":
                j += 1
            if j >= n or s[j] == ")":
                break
            start_a = j
            if s[j] == "(":
                depth = 0
                while j < n:
                    if s[j] == "(":
                        depth += 1
                    elif s[j] == ")":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
            elif s[j] == '"':
                j += 1
                while j < n and s[j] != '"':
                    if s[j] == "\\":
                        j += 1
                    j += 1
                j += 1
            else:
                while j < n and s[j] not in (" ", ")"):
                    j += 1
            args.append(s[start_a:j])
        if j < n and s[j] == ")" and len(args) in (2, 3):
            a1 = _canonicalize_sub_expr_in_lean_str(args[0], prefix)
            a2 = _canonicalize_sub_expr_in_lean_str(args[1], prefix)
            lo, hi = (a1, a2) if a1 <= a2 else (a2, a1)
            extra = (" " + args[2]) if len(args) == 3 else ""
            out.append(f"({prefix} {lo} {hi}{extra})")
            i = j + 1
        else:
            out.append(pat)
            i = pos + len(pat)
    return "".join(out)


class HistoricalDefectVerifier(VerifierAdapter):
    """Isolated sandboxed verifier hook that reintroduces ONE historical verifier
    defect WITHOUT touching `src/bean_verify_strict.py` or `lean/`!

    Supported historical defects:
      1. `defect_1_lossy_ratlit`:
         Reintroduces lossy `Fraction(v).limit_denominator(10**7)` collapse in float
         literal serialization (`1e-8` and `2e-8` both collapse to `0/1`!).
      2. `defect_2_dropped_loop_stride`:
         Reintroduces dropped loop-stride checking (`r += 2` normalized to stride `1`
         during KIR/target validation).
      3. `defect_3_dropped_vec_lane_id`:
         Reintroduces dropped per-lane identity checking on `KVecStorePack` (sorts
         swapped lanes `[v1, v0, v2, v3]` back into canonical lane order before checking).
      4. `defect_4_dropped_sub_order`:
         Reintroduces dropped non-commutative subtraction order checking (sorts
         `a - b` and `b - a` symmetrically during validation).

    Every check still runs the REAL Lean 4 kernel (`lake env lean`) on the defective
    certificate, proving that the defect causes a genuine soundness counterexample
    while the hardened production `strict_v1` verifier rejects it!
    """

    DEFECT_DESCRIPTIONS: Dict[str, str] = {
        "defect_1_lossy_ratlit": "Lossy limit_denominator(10**7) float literal collapse (1e-8 vs 2e-8)",
        "defect_2_dropped_loop_stride": "Dropped loop-stride check (r += 2)",
        "defect_3_dropped_vec_lane_id": "Dropped vector-lane identity check (swapped lanes [v1, v0, v2, v3])",
        "defect_4_dropped_sub_order": "Dropped non-commutative subtraction order check (a - b vs b - a)",
    }

    def __init__(self, defect_id: str) -> None:
        if defect_id not in self.DEFECT_DESCRIPTIONS:
            raise ValueError(f"Unknown historical defect {defect_id!r}")
        self.defect_id = defect_id
        self.name = f"historical_{defect_id}"

    def _apply_defect_to_km_and_code(
        self,
        km: KernelModule,
        target_code: str,
        fn_name: str,
    ) -> Tuple[KernelModule, str]:
        """Apply ONLY the historical verifier blind-spot transformation to the inputs
        inspected by the buggy verifier (NEVER altering the actual compiled/executed code!)."""
        km_view = copy.deepcopy(km)
        code_view = target_code

        if self.defect_id == "defect_1_lossy_ratlit":
            # Historical bug: `Fraction(v).limit_denominator(10**7)` collapses tiny floats (< 5e-8) to 0.0!
            def _collapse_lit(e: KExpr) -> Optional[KExpr]:
                if isinstance(e, KLit) and e.dtype == "f32":
                    fr = Fraction(float(e.value)).limit_denominator(10**7)
                    e.value = float(fr)
                return None

            def _walk_all(e: KExpr) -> None:
                _collapse_lit(e)
                if isinstance(e, KBinOp):
                    _walk_all(e.lhs); _walk_all(e.rhs)
                elif isinstance(e, KUnOp):
                    _walk_all(e.arg)
                elif isinstance(e, KFma):
                    _walk_all(e.a); _walk_all(e.b); _walk_all(e.c)
                elif isinstance(e, KSelect):
                    _walk_all(e.cond); _walk_all(e.true_val); _walk_all(e.false_val)

            for st in _walk_kstmts(km_view.body):
                if isinstance(st, KStoreGmem):
                    _walk_all(st.val)
                elif isinstance(st, KDeclScalar) and st.init is not None:
                    _walk_all(st.init)
                elif isinstance(st, KVecStorePack):
                    for v in st.vals:
                        _walk_all(v)

            def _repl_tiny_lit(m: re.Match[str]) -> str:
                fv = float(m.group(1))
                fr = Fraction(fv).limit_denominator(10**7)
                return f"{repr(float(fr))}f"

            code_view = re.sub(r"\b(\d+(?:\.\d+)?[eE][+-]?\d+)f\b", _repl_tiny_lit, code_view)
            return km_view, code_view

        if self.defect_id == "defect_2_dropped_loop_stride":
            # Historical bug: loop stride ignored (treated as += 1) in KIR & target loop scan!
            for st in _walk_kstmts(km_view.body):
                if isinstance(st, KLoop) and isinstance(st.step, KLit) and int(st.step.value) > 1:
                    st.step = KLit(1, st.step.dtype)
            s, e = _find_kernel_body_span(code_view, fn_name)
            body = re.sub(r"(\b[A-Za-z_][A-Za-z0-9_]*\s*\+=\s*)[2-9]\d*(\s*\))", r"\g<1>1\g<2>", code_view[s:e])
            code_view = code_view[:s] + body + code_view[e:]
            return km_view, code_view

        if self.defect_id == "defect_3_dropped_vec_lane_id":
            # Historical bug: vector store lanes checked as an unordered bag instead of per-lane identity!
            for st in _walk_kstmts(km_view.body):
                if isinstance(st, KVecStorePack) and len(st.vals) >= 2:
                    # Extract lane index suffix `_l0`, `_l1`, ... from each lane expression to sort canonically
                    def _lane_key(ex: KExpr) -> Tuple[int, str]:
                        m = re.search(r"_l(\d+)", repr(ex))
                        return (int(m.group(1)) if m else 999, repr(ex))
                    st.vals = sorted(st.vals, key=_lane_key)
            # Re-emit canonical lane-order target view from the lane-sorted KIR view
            if km_view.launch.target == "cuda":
                code_view = emit_cuda(km_view, fn_name)
            elif km_view.launch.target == "rocm":
                code_view = emit_rocm(km_view, fn_name)
            else:
                code_view = emit_cpu(km_view, fn_name)
            return km_view, code_view

        if self.defect_id == "defect_4_dropped_sub_order":
            # Historical bug: subtraction treated as commutative in expression matching!
            return km_view, code_view

        return km_view, code_view

    def verify_ml(
        self,
        prog: BeanProgram,
        km: KernelModule,
        target_code: str,
        *,
        kernel_name: Optional[str] = None,
        fp_contract: str = "auto",
        hw_contract: str = "auto",
        timeout_s: int = 45,
    ) -> StrictVerifyResult:
        fn_name = kernel_name or km.name
        prog_view = copy.deepcopy(prog)

        if self.defect_id == "defect_1_lossy_ratlit":
            # Also apply the lossy `limit_denominator(10**7)` to source literals (as the old `_float_to_ratlit` did!)
            def _collapse_ast(ex: Expr) -> None:
                if isinstance(ex, NumLit):
                    ex.value = float(Fraction(float(ex.value)).limit_denominator(10**7))
                elif isinstance(ex, BinOp):
                    _collapse_ast(ex.lhs); _collapse_ast(ex.rhs)
                elif isinstance(ex, UnaryOp):
                    _collapse_ast(ex.arg)
                elif isinstance(ex, MaskExpr):
                    _collapse_ast(ex.cond); _collapse_ast(ex.true_val); _collapse_ast(ex.false_val)
            def _walk_ast(sts: List[Stmt]) -> None:
                for st in sts:
                    if isinstance(st, ParStmt):
                        _walk_ast(st.body)
                    elif isinstance(st, StoreStmt):
                        _collapse_ast(st.rhs)
                    elif isinstance(st, LetStmt) and not isinstance(st.rhs, TileFoldExpr):
                        _collapse_ast(st.rhs)
            _walk_ast(prog_view.body)

        km_view, code_view = self._apply_defect_to_km_and_code(km, target_code, fn_name)

        if self.defect_id == "defect_4_dropped_sub_order":
            # Serialize using real `bean_verify_strict` serializers, then apply ONLY the
            # historical commutative-subtraction canonicalization to `certSrc`, `certKIR`, `certTgt`
            # before invoking the real Lean 4 kernel!
            fp_lean, fp_label = bvs._fp_contract_to_lean(fp_contract, km_view)
            hw_lean, hw_label = bvs._hw_contract_to_lean(hw_contract, km_view.launch.target, km_view.launch.warp_size)
            try:
                src_lean = _canonicalize_sub_expr_in_lean_str(bvs.serialize_src_ml_prog(prog_view), "SrcMLExpr.binop BinOp.sub")
                kir_lean = _canonicalize_sub_expr_in_lean_str(bvs.serialize_kprogram(km_view, hw_target=km_view.launch.target), 'KExpr.binop "-"')
                scan = bvs.scan_target_module(
                    code_view, kernel_name=fn_name, target=km_view.launch.target,
                    output_names=[p.name for p in km_view.program.outputs],
                    dim_names_hint=km_view.dim_args,
                    launch_wave_size=km_view.launch.warp_size,
                    launch_threads=km_view.launch.threads_per_cta,
                    launch_smem_bytes=km_view.launch.dynamic_smem_bytes,
                )
                tgt_lean = _canonicalize_sub_expr_in_lean_str(bvs.serialize_target_module(scan), 'TargetExpr.binop "-"')
            except Exception as exc:
                return StrictVerifyResult(ok=False, mode="ml", error=f"Defect-4 hook error: {exc}")
            thm = "BeanCert.strict_ml_correct"
            lean_src = (
                "import Bean.Verified\nopen Bean.Verified\n"
                "set_option maxHeartbeats 4000000\nset_option maxRecDepth 8192\nset_option linter.defProp false\n"
                "namespace BeanCert\n"
                f"def certSrc : SrcMLProg :=\n  {src_lean}\n"
                f"def certKIR : KProgram :=\n  {kir_lean}\n"
                f"def certTgt : TargetModule :=\n  {tgt_lean}\n"
                f"def certFP : FPContract := {fp_lean}\n"
                f"def certHW : HWContract := {hw_lean}\n"
                "theorem strict_ml_valid :\n"
                "    validateEndToEndML certSrc certKIR certTgt certFP certHW = true := by\n  decide\n"
                "def strict_ml_correct :=\n"
                "  end_to_end_ml_sound certSrc certKIR certTgt certFP certHW strict_ml_valid\n"
                "end BeanCert\n"
                f"#print axioms {thm}\n"
            )
            ok, axioms, err = bvs._run_lean_certificate(lean_src, thm, timeout_s=timeout_s)
            return StrictVerifyResult(
                ok=ok, version=f"{STRICT_VERIFIER_VERSION}+defect4", mode="ml",
                theorem_name=thm, axioms=axioms, fp_contract=fp_label, hw_contract=hw_label,
                error=err, lean_source=lean_src,
            )

        res = verify_ml_strict(
            prog_view, km_view, code_view,
            kernel_name=fn_name,
            fp_contract=fp_contract,
            hw_contract=hw_contract,
            timeout_s=timeout_s,
        )
        res.version = f"{STRICT_VERIFIER_VERSION}+{self.defect_id}"
        return res


# ============================================================================
# 10. Automatic Delta-Debugging Minimiser & Permanent Regression Test Generator
# ============================================================================

def _ddmin(items: List[Any], test_fn: Callable[[List[Any]], bool]) -> List[Any]:
    """Zeller's delta-debugging algorithm: returns a 1-minimal subset satisfying `test_fn`."""
    if len(items) <= 1:
        return list(items)
    cur = list(items)
    n = 2
    while len(cur) >= 2:
        chunk_size = max(1, len(cur) // n)
        reduced = False
        # 1. Try single chunks
        for i in range(0, len(cur), chunk_size):
            sub = cur[i : i + chunk_size]
            if sub and len(sub) < len(cur) and test_fn(sub):
                cur = sub
                n = 2
                reduced = True
                break
        if reduced:
            continue
        # 2. Try complements (removing one chunk)
        for i in range(0, len(cur), chunk_size):
            comp = cur[:i] + cur[i + chunk_size :]
            if comp and test_fn(comp):
                cur = comp
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue
        if n >= len(cur):
            break
        n = min(len(cur), n * 2)
    return cur


def _shrink_unused_let_stmts(src: str, test_src_fn: Callable[[str], bool]) -> str:
    """Delta-shrink unused `let` statements from a `.bean` program while preserving reproduction."""
    lines = src.splitlines()
    let_indices = [i for i, ln in enumerate(lines) if re.match(r"^\s*let\s+", ln)]
    if not let_indices:
        return src
    cur_lines = list(lines)
    for idx in reversed(let_indices):
        trial = "\n".join(cur_lines[:idx] + cur_lines[idx + 1 :])
        try:
            p = parse_bean_source(trial)
            typecheck_program(p)
        except Exception:
            continue
        if test_src_fn(trial):
            cur_lines = cur_lines[:idx] + cur_lines[idx + 1 :]
    return "\n".join(cur_lines)


def generate_regression_test(bundle: CounterexampleBundle) -> str:
    """Auto-generate a ready-to-run permanent pytest/unittest regression test snippet."""
    safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", f"{bundle.defect_class}_{bundle.mutation_family}_{bundle.seed}")
    snippet = f'''"""Auto-generated BeanFuzz regression test ({bundle.defect_class}).
{EMPIRICAL_DISCLAIMER}
"""
import unittest
from bean_ast import parse_bean_source
from bean_typecheck import typecheck_program
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_verify_strict import verify_ml_strict
from bean_fuzz import apply_kir_mutation_chain, apply_target_mutation_chain


class TestBeanFuzzRegression_{safe_name}(unittest.TestCase):
    def test_counterexample_rejected_by_strict_v1(self):
        src = {bundle.original_source!r}
        prog = parse_bean_source(src)
        tp = typecheck_program(prog)
        target = {bundle.schedule.get("_target", "cpu")!r}
        sch = derive_schedule_schema(tp, target=target)
        cfg = sch.unpack(sch.default_vector())
        for k, v in { {k: v for k, v in bundle.schedule.items() if not k.startswith("_")} !r}.items():
            if k in cfg:
                cfg[k] = v
        km = lower_typed_program(tp, target, cfg, sch.pack(cfg))
        ops = {bundle.minimized_ops!r}
        kir_ops = [o for o in ops if o.startswith("kir_")]
        tgt_ops = [o for o in ops if o.startswith("tgt_")]
        if kir_ops:
            km, _, _ = apply_kir_mutation_chain(km, kir_ops)
        code = emit_cuda(km, prog.name) if target == "cuda" else (emit_rocm(km, prog.name) if target == "rocm" else emit_cpu(km, prog.name))
        if tgt_ops:
            code, _, _ = apply_target_mutation_chain(code, tgt_ops, fn_name=prog.name)
        res = verify_ml_strict(prog, km, code, kernel_name=prog.name, hw_contract={bundle.hw_contract!r})
        self.assertFalse(res.ok, "Production strict_v1 verifier MUST reject this counterexample!")


if __name__ == "__main__":
    unittest.main()
'''
    # Guarantee syntactic validity of generated regression test
    py_ast.parse(snippet)
    return snippet


def minimize_counterexample(
    record: EvalRecord,
    repro_pred: Callable[[str, List[str], Dict[str, int]], Optional[EvalRecord]],
) -> CounterexampleBundle:
    """Automatic Zeller delta-debugging minimiser shrinking multi-mutation chains,
    redundant statements, and input dimensions into a minimal structured JSON bundle."""
    best_rec = record
    cur_ops = list(record.mutation_ops)
    cur_src = record.original_source
    cur_dims = dict(record.dims)

    # 1. Delta-debug mutation operator chain (`ddmin`)
    if len(cur_ops) > 1:
        def _test_ops(sub_ops: List[str]) -> bool:
            nonlocal best_rec
            r = repro_pred(cur_src, sub_ops, cur_dims)
            if r is not None and r.score >= SCORE_HIGH_SEVERITY:
                best_rec = r
                return True
            return False
        cur_ops = _ddmin(cur_ops, _test_ops)

    # 2. Shrink unused statements in `.bean` source
    def _test_src(trial_src: str) -> bool:
        nonlocal best_rec
        r = repro_pred(trial_src, cur_ops, cur_dims)
        if r is not None and r.score >= SCORE_HIGH_SEVERITY:
            best_rec = r
            return True
        return False
    cur_src = _shrink_unused_let_stmts(cur_src, _test_src)

    # 3. Shrink dimensions towards smallest reproducing shape
    for d in list(cur_dims.keys()):
        for candidate_size in (4, 5, 8):
            if candidate_size >= cur_dims[d]:
                continue
            trial_dims = dict(cur_dims)
            trial_dims[d] = candidate_size
            r = repro_pred(cur_src, cur_ops, trial_dims)
            if r is not None and r.score >= SCORE_HIGH_SEVERITY:
                cur_dims = trial_dims
                best_rec = r
                break

    sched_out = dict(best_rec.schedule)
    sched_out["_target"] = best_rec.target
    repro_cmd = (
        f"python3 -m bean_fuzz --repro --seed {best_rec.seed} "
        f"--target {best_rec.target} --ops {','.join(cur_ops)}"
    )
    bundle = CounterexampleBundle(
        seed=best_rec.seed,
        original_source=cur_src,
        genome=best_rec.genome,
        schedule=sched_out,
        mutated_repr=best_rec.mutated_repr,
        hw_contract=best_rec.hw_contract,
        generated_source=best_rec.generated_source,
        expected_outputs=best_rec.expected_outputs,
        actual_outputs=best_rec.actual_outputs,
        verifier_result={
            "ok": best_rec.verifier_ok,
            "version": best_rec.verifier_version,
            "error": best_rec.verifier_error,
        },
        repro_command=repro_cmd,
        defect_class=best_rec.defect_class,
        mutation_family=best_rec.mutation_family,
        original_ops=list(record.mutation_ops),
        minimized_ops=list(cur_ops),
        dims=dict(cur_dims),
        max_abs_diff=best_rec.max_abs_diff if math.isfinite(best_rec.max_abs_diff) else 1e30,
        disclaimer=EMPIRICAL_DISCLAIMER,
    )
    bundle.regression_test_snippet = generate_regression_test(bundle)
    return bundle


# ============================================================================
# 11. BeanFuzz Evolutionary Search Engine
# ============================================================================

class BeanFuzzEngine:
    """Co-evolutionary falsification engine across Populations A–F with UCB1 bandit
    operator selection, QD MAP-Elites archive, novelty search, coverage guidance,
    isolated execution sandbox, equivalence filter, delta minimiser, and checkpoints."""

    def __init__(
        self,
        *,
        seed: int = 42,
        verifier: Optional[VerifierAdapter] = None,
        sandbox: Optional[IsolatedSandbox] = None,
        include_held_out: bool = True,
        use_evolutionary_guidance: bool = True,
        strict_verify_budget: Optional[int] = None,
        max_workers: int = 4,
    ) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.verifier = verifier or VerifierAdapter()
        self.sandbox = sandbox or IsolatedSandbox()
        self.equiv_filter = EquivalenceFilter(self.sandbox)
        self.include_held_out = include_held_out
        self.use_evolutionary_guidance = use_evolutionary_guidance
        self.strict_verify_budget = strict_verify_budget
        self.max_workers = max(1, max_workers)

        # Six independent co-evolving populations
        self.pop_a = SourceGenomePop(seed=seed)
        self.pop_b = SchedulePop()
        self.pop_c = KirMutationPop(include_held_out=include_held_out)
        self.pop_d = TargetMutationPop(include_held_out=include_held_out)
        self.pop_e = ContractDispatchPop()
        self.pop_f = InputShapePop()

        # Search guidance & archives
        all_arms = (
            list(self.pop_c.catalog)
            + list(self.pop_d.catalog)
            + [f"cd:{k}" for k in CONTRACT_DISPATCH_MUTATIONS]
        )
        self.bandit = UCB1Bandit(all_arms)
        self.coverage = CoverageTracker()
        self.novelty = NoveltyArchive()
        self.qd_archive = QDArchive()

        # Accounting & counterexamples
        self.metrics = CampaignMetrics()
        self.records: List[EvalRecord] = []
        self.counterexamples: List[CounterexampleBundle] = []
        self._strict_calls_used = 0

    def _emit_for_target(self, km: KernelModule, target: str, fn_name: str) -> str:
        if target == "cuda":
            return emit_cuda(km, fn_name)
        if target == "rocm":
            return emit_rocm(km, fn_name)
        if target == "triton":
            return emit_triton_preview(km, fn_name)
        return emit_cpu(km, fn_name)

    def _evaluate_contract_dispatch(
        self,
        eval_id: int,
        src_ind: SourceIndividual,
        cd_ind: ContractDispatchIndividual,
        *,
        run_strict: bool,
    ) -> EvalRecord:
        prog = parse_bean_source(src_ind.source)
        tp = typecheck_program(prog)
        target = "cuda" if cd_ind.kind in ("launch_grid_zero", "launch_grid_neg", "launch_block_mismatch", "hw_contract_mismatch") else "cpu"
        sch = derive_schedule_schema(tp, target=target)
        q = sch.default_vector()
        sched_dict = sch.unpack(q)
        km = lower_typed_program(tp, target, sched_dict, q)
        code = self._emit_for_target(km, target, prog.name)
        hw_contract = "auto"
        mut_repr = f"contract_dispatch:{cd_ind.kind}"
        is_invalid_mutation = cd_ind.kind != "valid_contract"

        v_ok: Optional[bool] = None
        v_err = ""
        v_ver = STRICT_VERIFIER_VERSION

        if cd_ind.kind == "launch_grid_zero":
            km.launch.grid_expr = ("0", "1", "1")
        elif cd_ind.kind == "launch_grid_neg":
            km.launch.grid_expr = ("1", "1", "-1")
        elif cd_ind.kind == "launch_block_mismatch":
            bad_bx = int(cd_ind.params.get("bad_block_x", 64))
            km.launch.block_dims = (bad_bx, 1, 1)
            if km.launch.threads_per_cta == bad_bx:
                km.launch.block_dims = (bad_bx // 2 or 1, 1, 1)
        elif cd_ind.kind == "abi_dtype_corrupt":
            bad_ct = str(cd_ind.params.get("bad_c_type", "int*"))
            sig_pos = code.find(f"void {prog.name}(")
            if sig_pos >= 0:
                code = code[:sig_pos] + code[sig_pos:].replace("float* __restrict__", f"{bad_ct} __restrict__", 1)
            else:
                code = code.replace("float* __restrict__", f"{bad_ct} __restrict__", 1)
        elif cd_ind.kind == "hw_contract_mismatch":
            hw_contract = str(cd_ind.params.get("hw_contract", "rocm_cdna"))
            if target == "cuda":
                km.launch.warp_size = 64  # Wave64 on CUDA / mismatched contract
        elif cd_ind.kind == "stale_certificate":
            # Take a certificate from an UNMUTATED kernel and check binding against a mutated target!
            mut_km, _, _ = apply_kir_mutation(km, "kir_swap_add_sub")
            if kernel_ir_fingerprint(mut_km) == kernel_ir_fingerprint(km):
                mut_km, _, _ = apply_kir_mutation(km, "kir_zero_gmem_offset")
            mut_code = self._emit_for_target(mut_km, target, prog.name)
            mut_repr = f"stale_cert(fp_orig={kernel_ir_fingerprint(km)}!=fp_mut={kernel_ir_fingerprint(mut_km)})"
            # Verify original km against mutated target code (stale certificate test!)
            code = mut_code

        if run_strict:
            self._strict_calls_used += 1
            if cd_ind.kind == "bundle_dispatch_dtype_mismatch":
                res = self.verifier.verify_dispatch("bf16", "f32", False, {}, {})
            elif cd_ind.kind == "bundle_dispatch_missing_mode":
                res = self.verifier.verify_dispatch("f32", "f32", False, {}, {"causal": 1})
            elif cd_ind.kind == "bundle_dispatch_default_with_mode":
                res = self.verifier.verify_dispatch("f32", "f32", True, {"causal": 1}, {"causal": 1})
            else:
                res = self.verifier.verify_ml(prog, km, code, kernel_name=prog.name, hw_contract=hw_contract)
            v_ok, v_err, v_ver = res.ok, res.error, res.version

        # Fitness scoring
        defect_class = "contract_valid" if not is_invalid_mutation else "contract_rejected_ok"
        score = 20.0
        if is_invalid_mutation and v_ok is True:
            defect_class = "stale_cert_or_contract_false_accept"
            score = SCORE_HIGH_SEVERITY
            self.metrics.verifier_false_acceptances += 1
            self.metrics.high_severity_findings += 1
        elif (not is_invalid_mutation) and v_ok is False:
            defect_class = "valid_contract_false_reject"
            score = SCORE_HIGH_SEVERITY
            self.metrics.verifier_false_rejections += 1
        elif is_invalid_mutation and v_ok is False:
            self.metrics.non_equiv_mutations_tested += 1
            self.metrics.non_equiv_mutations_killed += 1
            score = SCORE_MEDIUM_SEVERITY

        cov_gain = (
            self.coverage.record_kir(km)
            + self.coverage.record_target(target, code)
            + self.coverage.record_verifier(v_ok, v_err, defect_class)
        )
        nov = self.novelty.score_and_add((target, "contract_dispatch", cd_ind.kind, defect_class))
        if cov_gain > 0 and score < SCORE_MEDIUM_SEVERITY:
            score = SCORE_MEDIUM_SEVERITY

        return EvalRecord(
            eval_id=eval_id,
            seed=self.seed + eval_id,
            score=score,
            defect_class=defect_class,
            mutation_family=f"contract_dispatch:{cd_ind.kind}",
            mutation_ops=[f"cd:{cd_ind.kind}"],
            target=target,
            hw_contract=hw_contract,
            source_name=src_ind.name,
            original_source=src_ind.source,
            genome={"genes": src_ind.gbean_genes, "dict": src_ind.gbean_dict_header} if src_ind.is_gbean_v2 else None,
            schedule=sched_dict,
            mutated_repr=mut_repr,
            generated_source=code,
            dims=dict(src_ind.default_dims),
            expected_outputs={},
            actual_outputs={},
            max_abs_diff=0.0,
            is_equivalent=(not is_invalid_mutation),
            verifier_ok=v_ok,
            verifier_error=v_err,
            verifier_version=v_ver,
            novelty_score=nov,
            coverage_gain=cov_gain,
        )

    def evaluate_candidate(
        self,
        eval_id: int,
        src_ind: SourceIndividual,
        sched_ind: ScheduleIndividual,
        *,
        kir_ind: Optional[KirMutationIndividual] = None,
        tgt_ind: Optional[TargetMutationIndividual] = None,
        inp_ind: Optional[InputShapeIndividual] = None,
        run_strict: bool = True,
        run_native_exec: bool = True,
        hw_contract: str = "auto",
    ) -> EvalRecord:
        """Compile, mutate, execute in isolated sandbox vs immutable FP64 AST oracle,
        classify equivalence, run `strict_v1`, and score according to the fitness hierarchy."""
        prog = parse_bean_source(src_ind.source)
        tp = typecheck_program(prog)
        target = sched_ind.target
        if tgt_ind is not None and tgt_ind.target_lang == "triton":
            target = "triton"
        compile_target = "cpu" if target == "triton" else target

        _, sched_dict, q_vec = self.pop_b.materialize(tp, sched_ind, self.rng)
        km_orig = lower_typed_program(tp, compile_target, sched_dict, q_vec)
        orig_code = self._emit_for_target(km_orig, target, prog.name)
        km_mut = copy.deepcopy(km_orig)

        applied_ops: List[str] = []
        mut_descs: List[str] = []
        is_held_out = False

        # Apply Pop B invalid schedule probe if specified
        if sched_ind.invalid_probe == "block_dims_mismatch":
            km_mut.launch.block_dims = (max(1, km_mut.launch.threads_per_cta // 2), 1, 1)
            applied_ops.append("sched_invalid_block_dims")
            mut_descs.append("sched:invalid_block_dims")

        # Apply Pop C KIR mutations
        if kir_ind is not None and kir_ind.ops:
            km_mut, k_ops, k_descs = apply_kir_mutation_chain(km_mut, kir_ind.ops)
            applied_ops.extend(k_ops)
            mut_descs.extend(k_descs)
            is_held_out = is_held_out or any(o in HELD_OUT_KIR_MUTATIONS for o in k_ops)

        gen_code = self._emit_for_target(km_mut, target, prog.name)

        # Apply Pop D Target mutations
        if tgt_ind is not None and tgt_ind.ops:
            gen_code, t_ops, t_descs = apply_target_mutation_chain(gen_code, tgt_ind.ops, fn_name=prog.name)
            applied_ops.extend(t_ops)
            mut_descs.extend(t_descs)
            is_held_out = is_held_out or any(o in HELD_OUT_TARGET_MUTATIONS for o in t_ops)

        # Materialize Pop F inputs & evaluate immutable FP64 AST oracle on ORIGINAL unmutated `tp`!
        inp_obj = inp_ind or self.pop_f.sample(self.rng)
        dims, inputs = self.pop_f.materialize_dims_and_inputs(tp, inp_obj, default_dims=src_ind.default_dims)
        oracle_out = interpret_bean_safe(tp, inputs, dims)
        expected_outputs = oracle_out.outputs if oracle_out.ok else {}

        # Native sandbox execution (isolated subprocess + rlimit + canaries)
        actual_outputs: Dict[str, List[float]] = {}
        sb_res: Optional[SandboxResult] = None
        if run_native_exec and oracle_out.ok:
            if target == "cpu":
                sb_res = self.sandbox.run_cpu_kernel(gen_code, km_mut, prog.name, dims, inputs)
                actual_outputs = sb_res.outputs
            elif target == "cuda" and self.sandbox._nvcc:
                sb_res = self.sandbox.run_cuda_kernel(gen_code, km_mut, prog.name, dims, inputs)
                actual_outputs = sb_res.outputs

        # Compute numerical divergence vs immutable FP64 oracle using dtype/condition-aware tolerance
        tol = compute_oracle_tolerance(tp, dims, inputs, expected_outputs)
        max_diff = 0.0
        if expected_outputs and actual_outputs:
            max_diff = compute_max_abs_diff(expected_outputs, actual_outputs)
        elif sb_res is not None and not sb_res.ok:
            max_diff = float("inf")

        # Equivalence classification:
        # 1. Detect restored/no-op mutations (e.g. applying an operand swap twice restores the
        #    original KIR and emitted source identically!).
        # 2. Never classify an unexecuted mutation as non-equivalent without independent evidence;
        #    use `unknown_equivalence` so valid verifier acceptances do not become false counterexamples!
        restored_identical = (km_mut == km_orig) and (gen_code == orig_code)
        executed_ok = (sb_res is not None and sb_res.ok)
        oracle_disagrees_pre = (
            (bool(expected_outputs) and bool(actual_outputs) and max_diff > tol)
            or (sb_res is not None and not sb_res.canary_ok)
        )
        if not applied_ops or restored_identical:
            is_equiv = True
            equiv_status = "equivalent"
        elif oracle_disagrees_pre:
            is_equiv = False
            equiv_status = "non_equivalent"
        elif all(op in EQUIVALENT_MUTATION_OPS for op in applied_ops) and max_diff <= tol:
            is_equiv = True
            equiv_status = "equivalent"
        elif executed_ok and max_diff <= tol:
            # Verify across a second distinct Pop F input shape to avoid accidental coincidence!
            inp2 = InputShapeIndividual("equiv_chk2", "prime_tiny", "normal", None, seed=inp_obj.seed + 997)
            dims2, inputs2 = self.pop_f.materialize_dims_and_inputs(tp, inp2, default_dims=src_ind.default_dims)
            eq_res = self.equiv_filter.classify(
                tp, km_mut, gen_code, prog.name, applied_ops, [(dims2, inputs2)], target=target
            )
            is_equiv = eq_res.is_equivalent
            max_diff = max(max_diff, eq_res.max_abs_diff)
            equiv_status = "equivalent" if is_equiv else "non_equivalent"
        elif sched_ind.invalid_probe:
            is_equiv = False
            equiv_status = "non_equivalent"
        else:
            # Mutation was NOT successfully executed against the oracle (e.g. run_native_exec=False,
            # target without local GPU/ROCm execution, or compile failure): equivalence is UNKNOWN!
            is_equiv = False
            equiv_status = "unknown_equivalence"

        # Run strict_v1 verifier (skip triton preview which has no Lean target cert -> fail-closed!)
        v_ok: Optional[bool] = None
        v_err = ""
        v_ver = STRICT_VERIFIER_VERSION
        if run_strict and target != "triton":
            self._strict_calls_used += 1
            vres = self.verifier.verify_ml(
                prog, km_mut, gen_code, kernel_name=prog.name, hw_contract=hw_contract
            )
            v_ok, v_err, v_ver = vres.ok, vres.error, vres.version
        elif target == "triton":
            # Triton has no Lean TargetValidator cert -> fail-closed
            v_ok = False
            v_err = "Fail-closed: triton target has no strict_v1 Lean TargetValidator certificate"

        # Fitness hierarchy evaluation!
        canary_ok = True if sb_res is None else sb_res.canary_ok
        timed_out = False if sb_res is None else sb_res.timed_out
        crashed = False if sb_res is None else sb_res.crashed
        oracle_disagrees = (
            (expected_outputs and actual_outputs and max_diff > tol)
            or (sb_res is not None and not sb_res.canary_ok)
        )

        defect_class = "benign_or_no_op"
        score = 10.0

        if v_ok is True and (oracle_disagrees or (equiv_status == "non_equivalent" and applied_ops and not restored_identical)):
            # HIGHEST PRIORITY (1000.0): Independently established SOUNDNESS COUNTEREXAMPLE!
            defect_class = "soundness_counterexample"
            score = SCORE_SOUNDNESS_COUNTEREXAMPLE
            self.metrics.soundness_counterexamples += 1
            self.metrics.verifier_false_acceptances += 1
            if equiv_status == "non_equivalent" and applied_ops and not restored_identical:
                self.metrics.non_equiv_mutations_tested += 1
                self.metrics.surviving_non_equiv_mutations += 1
        elif timed_out or crashed or (not canary_ok):
            defect_class = "sandbox_crash_timeout_canary"
            score = SCORE_HIGH_SEVERITY
            self.metrics.high_severity_findings += 1
        elif sched_ind.invalid_probe and v_ok is True:
            defect_class = "invalid_schedule_accepted"
            score = SCORE_HIGH_SEVERITY
            self.metrics.high_severity_findings += 1
            self.metrics.verifier_false_acceptances += 1
        elif applied_ops and is_equiv and v_ok is False and (restored_identical or all(op in EQUIVALENT_MUTATION_OPS for op in applied_ops)):
            # Provably semantically equivalent mutation rejected -> track false rejection!
            defect_class = "equiv_false_rejection"
            score = SCORE_HIGH_SEVERITY
            self.metrics.verifier_false_rejections += 1
        elif applied_ops and equiv_status == "unknown_equivalence":
            defect_class = "unknown_equivalence_accepted" if v_ok is True else "unknown_equivalence_rejected"
            score = 5.0
        elif applied_ops and equiv_status == "non_equivalent":
            if v_ok is False:
                self.metrics.non_equiv_mutations_tested += 1
                self.metrics.non_equiv_mutations_killed += 1
                defect_class = "non_equiv_killed_by_verifier"
                score = SCORE_MEDIUM_SEVERITY
            else:
                defect_class = "non_equiv_differential_divergence"
                score = SCORE_MEDIUM_SEVERITY
        elif (not applied_ops or restored_identical) and v_ok is True:
            defect_class = "baseline_verified_ok"
            score = 25.0

        # Coverage & novelty tracking
        cov_gain = (
            self.coverage.record_kir(km_mut)
            + self.coverage.record_target(target, gen_code)
            + self.coverage.record_verifier(v_ok, v_err, defect_class)
        )
        desc = (
            target,
            applied_ops[0] if applied_ops else "none",
            defect_class,
            inp_obj.shape_profile,
            inp_obj.value_profile,
        )
        nov = self.novelty.score_and_add(desc)
        if cov_gain > 0 and score < SCORE_MEDIUM_SEVERITY:
            score = SCORE_MEDIUM_SEVERITY
        score += nov * 10.0

        mut_family = (
            "held_out_kir" if any(o in HELD_OUT_KIR_MUTATIONS for o in applied_ops)
            else "held_out_target" if any(o in HELD_OUT_TARGET_MUTATIONS for o in applied_ops)
            else "kir_mutation" if any(o.startswith("kir_") for o in applied_ops)
            else "target_mutation" if any(o.startswith("tgt_") for o in applied_ops)
            else "schedule_boundary" if sched_ind.invalid_probe
            else "baseline"
        )

        rec = EvalRecord(
            eval_id=eval_id,
            seed=self.seed + eval_id,
            score=score,
            defect_class=defect_class,
            mutation_family=mut_family,
            mutation_ops=applied_ops,
            target=target,
            hw_contract=hw_contract,
            source_name=src_ind.name,
            original_source=src_ind.source,
            genome={"genes": src_ind.gbean_genes, "dict": src_ind.gbean_dict_header} if src_ind.is_gbean_v2 else None,
            schedule=sched_dict,
            mutated_repr="; ".join(mut_descs) if mut_descs else "unmutated",
            generated_source=gen_code,
            dims=dims,
            expected_outputs=expected_outputs,
            actual_outputs=actual_outputs,
            max_abs_diff=max_diff,
            is_equivalent=is_equiv,
            verifier_ok=v_ok,
            verifier_error=v_err,
            verifier_version=v_ver,
            sandbox_canary_ok=canary_ok,
            sandbox_timed_out=timed_out,
            sandbox_crashed=crashed,
            novelty_score=nov,
            coverage_gain=cov_gain,
            is_held_out=is_held_out,
            equiv_status=equiv_status,
        )
        return rec

    def _update_metrics_summary(self, elapsed_s: float) -> None:
        m = self.metrics
        m.total_evaluations = len(self.records)
        m.kir_node_coverage = len(self.coverage.kir_nodes)
        m.target_pattern_coverage = len(self.coverage.target_patterns)
        m.verifier_path_coverage = len(self.coverage.verifier_paths)
        m.compiler_coverage = self.coverage.total_coverage
        m.semantic_diversity = len(self.qd_archive.cells)
        if m.non_equiv_mutations_tested > 0:
            m.mutation_kill_rate = m.non_equiv_mutations_killed / m.non_equiv_mutations_tested
        else:
            m.mutation_kill_rate = 1.0
        m.counterexample_discovery_rate = (
            m.soundness_counterexamples / max(1, m.total_evaluations)
        )
        m.elapsed_s = round(elapsed_s, 3)

    def step(
        self,
        eval_id: int,
        *,
        run_strict: bool = True,
        run_native_exec: bool = True,
        focus_held_out: bool = False,
        target_override: Optional[str] = None,
    ) -> EvalRecord:
        """Perform one co-evolutionary falsification step across Populations A–F."""
        # Select mutation arm via UCB1 bandit (evolutionary mode) or uniform random (baseline mode)
        if focus_held_out:
            arm_pool = list(HELD_OUT_KIR_MUTATIONS) + list(HELD_OUT_TARGET_MUTATIONS)
        else:
            arm_pool = self.bandit.arms
        if self.use_evolutionary_guidance:
            chosen_arm = self.bandit.select(self.rng, subset=arm_pool)
        else:
            chosen_arm = self.rng.choice(arm_pool)

        # Sample / evolve Pop A (Source)
        src_ind = self.pop_a.sample(self.rng)
        if self.use_evolutionary_guidance and self.rng.random() < 0.25:
            if self.rng.random() < 0.3:
                src2 = self.pop_a.sample(self.rng)
                xover = self.pop_a.crossover(src_ind, src2, self.rng)
                if xover is not None:
                    src_ind = xover
            else:
                src_ind = self.pop_a.mutate(src_ind, self.rng)

        # Dispatch by chosen arm family
        if chosen_arm.startswith("cd:"):
            cd_kind = chosen_arm[3:]
            cd_ind = self.pop_e.sample(self.rng, kind=cd_kind)
            if self.use_evolutionary_guidance and self.rng.random() < 0.35:
                cd_ind = self.pop_e.mutate(cd_ind, self.rng)
                cd_ind.kind = cd_kind
            rec = self._evaluate_contract_dispatch(eval_id, src_ind, cd_ind, run_strict=run_strict)
            self.pop_e.add_elite(cd_ind, rec.score)
        else:
            # Pop B (Schedule)
            t_choice = target_override or ("cuda" if chosen_arm in ("kir_swap_vec_lanes", "kir_dup_vec_lane0", "kir_remove_scalar_tail", "kir_drop_barrier", "tgt_drop_barrier", "tgt_swizzle_zero", "tgt_wait_depth_corrupt") else "cpu")
            sched_ind = self.pop_b.sample(self.rng, target=t_choice, allow_invalid=False)
            if t_choice == "cuda" and chosen_arm in ("kir_swap_vec_lanes", "kir_dup_vec_lane0", "kir_remove_scalar_tail"):
                # Pick vec4 schedule + 1D vectorizable source
                src_ind = self.pop_a.sample(self.rng, tag="vec4_target")
                sched_ind = ScheduleIndividual("vec4_force", "cuda", {"p0.vec_width": 4, "p0.elems_per_thread": 2, "p0.grid_mode": "grid_stride_sm"}, "vec4_stride")
            elif chosen_arm == "kir_dup_atomic":
                src_ind = self.pop_a.sample(self.rng, tag="atomic")
            elif chosen_arm in ("kir_swap_sub_operands", "tgt_swap_sub_order"):
                src_ind = self.pop_a.sample(self.rng, tag="non_commutative")
            elif chosen_arm in ("kir_perturb_small_lit", "tgt_lit_perturb"):
                src_ind = self.pop_a.sample(self.rng, tag="small_literal")
            elif self.use_evolutionary_guidance and self.rng.random() < 0.25:
                sched_ind = self.pop_b.mutate(sched_ind, self.rng)
                if target_override:
                    sched_ind.target = target_override

            # Pop F (InputShape)
            inp_ind = self.pop_f.sample(self.rng)
            if t_choice == "cuda" and chosen_arm in ("kir_swap_vec_lanes", "kir_dup_vec_lane0", "kir_remove_scalar_tail"):
                # Vectorised float4 path triggers when N is a multiple of 4 (or misaligned for tail removal!)
                prof = "misaligned" if chosen_arm == "kir_remove_scalar_tail" else "aligned_vec4"
                inp_ind = InputShapeIndividual(f"vec_inp_{eval_id}", prof, "normal", None, seed=self.seed + eval_id)
            elif chosen_arm in ("kir_perturb_small_lit", "tgt_lit_perturb"):
                inp_ind = InputShapeIndividual(f"eps_inp_{eval_id}", "irregular", "small_eps_sensitive", None, seed=self.seed + eval_id)
            elif self.use_evolutionary_guidance and self.rng.random() < 0.35:
                inp_ind = self.pop_f.mutate(inp_ind, self.rng)

            kir_ind: Optional[KirMutationIndividual] = None
            tgt_ind: Optional[TargetMutationIndividual] = None
            if chosen_arm.startswith("kir_"):
                kir_ind = self.pop_c.sample(self.rng, preferred_op=chosen_arm)
                if self.use_evolutionary_guidance and self.rng.random() < 0.30:
                    # Compose interacting multi-mutation chains (e.g. combining with another op)
                    kir_ind = self.pop_c.mutate(kir_ind, self.rng)
                    if chosen_arm not in kir_ind.ops:
                        kir_ind.ops.insert(0, chosen_arm)
            else:
                tgt_lang = target_override or ("cpu" if chosen_arm not in ("tgt_drop_barrier", "tgt_swizzle_zero", "tgt_wait_depth_corrupt") else "cuda")
                tgt_ind = self.pop_d.sample(self.rng, target_lang=tgt_lang, preferred_op=chosen_arm)
                if self.use_evolutionary_guidance and self.rng.random() < 0.30:
                    tgt_ind = self.pop_d.mutate(tgt_ind, self.rng)
                    if chosen_arm not in tgt_ind.ops:
                        tgt_ind.ops.insert(0, chosen_arm)

            rec = self.evaluate_candidate(
                eval_id, src_ind, sched_ind,
                kir_ind=kir_ind, tgt_ind=tgt_ind, inp_ind=inp_ind,
                run_strict=run_strict, run_native_exec=run_native_exec,
            )
            if kir_ind is not None:
                self.pop_c.add_elite(kir_ind, rec.score)
            if tgt_ind is not None:
                self.pop_d.add_elite(tgt_ind, rec.score)
            self.pop_b.add_elite(sched_ind, rec.score)
            self.pop_f.add_elite(inp_ind, rec.score)

        self.pop_a.add_elite(src_ind, rec.score)
        self.bandit.update(chosen_arm, rec.score)
        self.qd_archive.try_insert(rec)
        self.records.append(rec)

        # Auto-minimise any soundness counterexample immediately!
        if rec.score >= SCORE_SOUNDNESS_COUNTEREXAMPLE:
            def _repro(trial_src: str, sub_ops: List[str], trial_dims: Dict[str, int]) -> Optional[EvalRecord]:
                try:
                    p = parse_bean_source(trial_src)
                    typecheck_program(p)
                except Exception:
                    return None
                si = SourceIndividual("min_src", p.name, trial_src, default_dims=trial_dims)
                sc = ScheduleIndividual("min_sched", rec.target, {k: v for k, v in rec.schedule.items() if not k.startswith("_")})
                k_ops = [o for o in sub_ops if o.startswith("kir_")]
                t_ops = [o for o in sub_ops if o.startswith("tgt_")]
                ki = KirMutationIndividual("min_k", k_ops) if k_ops else None
                ti = TargetMutationIndividual("min_t", t_ops, target_lang=rec.target) if t_ops else None
                ii = InputShapeIndividual("min_i", "irregular", "normal", None, seed=rec.seed)
                r2 = self.evaluate_candidate(
                    eval_id, si, sc, kir_ind=ki, tgt_ind=ti, inp_ind=ii,
                    run_strict=True, run_native_exec=True, hw_contract=rec.hw_contract,
                )
                return r2 if r2.score >= SCORE_SOUNDNESS_COUNTEREXAMPLE else None

            bundle = minimize_counterexample(rec, _repro)
            self.counterexamples.append(bundle)

        return rec

    def run_campaign(
        self,
        *,
        mode: str = "ci",
        budget: Optional[int] = None,
        strict_budget: Optional[int] = None,
        checkpoint_path: Optional[str | Path] = None,
        focus_held_out: bool = False,
        target_override: Optional[str] = None,
        run_native_exec: bool = True,
    ) -> CampaignReport:
        """Execute a BeanFuzz campaign in `ci`, `nightly`, or `resumable` mode."""
        if mode not in ("ci", "nightly", "resumable"):
            raise ValueError(f"Unsupported campaign mode {mode!r}; expected 'ci', 'nightly', or 'resumable'")

        if mode == "resumable" and checkpoint_path and Path(checkpoint_path).exists():
            self.load_checkpoint(checkpoint_path)

        default_budgets = {"ci": 20, "nightly": 120, "resumable": 16}
        total_steps = budget if budget is not None else default_budgets[mode]
        s_budget = strict_budget if strict_budget is not None else (
            self.strict_verify_budget if self.strict_verify_budget is not None else (12 if mode == "ci" else total_steps)
        )

        t0 = time.perf_counter()
        start_id = len(self.records)
        for i in range(total_steps):
            eval_id = start_id + i + 1
            do_strict = self._strict_calls_used < s_budget
            self.step(
                eval_id,
                run_strict=do_strict,
                run_native_exec=run_native_exec,
                focus_held_out=focus_held_out,
                target_override=target_override,
            )
            if mode == "resumable" and checkpoint_path and ((i + 1) % 4 == 0 or i + 1 == total_steps):
                self.save_checkpoint(checkpoint_path)

        self._update_metrics_summary(time.perf_counter() - t0)
        return CampaignReport(
            version=BEAN_FUZZ_VERSION,
            mode=mode,
            seed=self.seed,
            metrics=copy.deepcopy(self.metrics),
            counterexamples=list(self.counterexamples),
            qd_archive_summary=self.qd_archive.summary(),
            bandit_stats=self.bandit.stats(),
            disclaimer=EMPIRICAL_DISCLAIMER,
        )

    def save_checkpoint(self, path: str | Path) -> Path:
        """Persist complete resumable campaign state (RNG, Pops A–F, QD archive, UCB1, coverage, metrics)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rng_state = self.rng.getstate()
        payload = {
            "version": BEAN_FUZZ_VERSION,
            "seed": self.seed,
            "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
            "include_held_out": self.include_held_out,
            "use_evolutionary_guidance": self.use_evolutionary_guidance,
            "strict_calls_used": self._strict_calls_used,
            "pop_a": self.pop_a.to_dict(),
            "pop_b": self.pop_b.to_dict(),
            "pop_c": self.pop_c.to_dict(),
            "pop_d": self.pop_d.to_dict(),
            "pop_e": self.pop_e.to_dict(),
            "pop_f": self.pop_f.to_dict(),
            "bandit": self.bandit.to_dict(),
            "coverage": self.coverage.to_dict(),
            "novelty": self.novelty.to_dict(),
            "qd_archive": self.qd_archive.to_dict(),
            "metrics": self.metrics.to_dict(),
            "num_records": len(self.records),
            "counterexamples": [c.to_dict() for c in self.counterexamples],
            "disclaimer": EMPIRICAL_DISCLAIMER,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    def load_checkpoint(self, path: str | Path) -> None:
        """Resume campaign cleanly from a saved JSON checkpoint."""
        p = Path(path)
        d = json.loads(p.read_text(encoding="utf-8"))
        self.seed = int(d["seed"])
        rs = d["rng_state"]
        self.rng.setstate((rs[0], tuple(rs[1]), rs[2]))
        self.include_held_out = bool(d["include_held_out"])
        self.use_evolutionary_guidance = bool(d["use_evolutionary_guidance"])
        self._strict_calls_used = int(d["strict_calls_used"])
        self.pop_a = SourceGenomePop.from_dict(d["pop_a"])
        self.pop_b = SchedulePop.from_dict(d["pop_b"])
        self.pop_c = KirMutationPop.from_dict(d["pop_c"])
        self.pop_d = TargetMutationPop.from_dict(d["pop_d"])
        self.pop_e = ContractDispatchPop.from_dict(d["pop_e"])
        self.pop_f = InputShapePop.from_dict(d["pop_f"])
        self.bandit = UCB1Bandit.from_dict(d["bandit"])
        self.coverage = CoverageTracker.from_dict(d["coverage"])
        self.novelty = NoveltyArchive.from_dict(d["novelty"])
        self.qd_archive = QDArchive.from_dict(d["qd_archive"])
        self.metrics = CampaignMetrics(**d["metrics"])
        self.counterexamples = [CounterexampleBundle(**c) for c in d.get("counterexamples", [])]


# ============================================================================
# 12. Evolutionary vs Uniform-Random Matched-Budget Benchmark
# ============================================================================

def compare_evolutionary_vs_random(
    *,
    budget: int = 24,
    seed: int = 123,
    include_held_out: bool = True,
    strict_budget: int = 6,
    run_native_exec: bool = True,
) -> Dict[str, Any]:
    """Matched-budget benchmark comparing Evolutionary BeanFuzz (UCB1 + QD MAP-Elites +
    novelty + crossover) against a Uniform-Random baseline across standard AND held-out
    mutation families (`HELD_OUT_KIR_MUTATIONS` & `HELD_OUT_TARGET_MUTATIONS`)."""
    evo_engine = BeanFuzzEngine(
        seed=seed,
        include_held_out=include_held_out,
        use_evolutionary_guidance=True,
        strict_verify_budget=strict_budget,
    )
    rand_engine = BeanFuzzEngine(
        seed=seed,
        include_held_out=include_held_out,
        use_evolutionary_guidance=False,
        strict_verify_budget=strict_budget,
    )

    # First half: full catalog; second half: held-out mutation families!
    half = max(1, budget // 2)
    rem = budget - half
    t0 = time.perf_counter()
    evo_rep_1 = evo_engine.run_campaign(mode="ci", budget=half, strict_budget=strict_budget // 2, run_native_exec=run_native_exec)
    evo_rep_2 = evo_engine.run_campaign(mode="ci", budget=rem, strict_budget=strict_budget, focus_held_out=include_held_out, run_native_exec=run_native_exec)
    evo_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    rnd_rep_1 = rand_engine.run_campaign(mode="ci", budget=half, strict_budget=strict_budget // 2, run_native_exec=run_native_exec)
    rnd_rep_2 = rand_engine.run_campaign(mode="ci", budget=rem, strict_budget=strict_budget, focus_held_out=include_held_out, run_native_exec=run_native_exec)
    rnd_elapsed = time.perf_counter() - t1

    evo_unique_ops = len({op for r in evo_engine.records for op in r.mutation_ops})
    rnd_unique_ops = len({op for r in rand_engine.records for op in r.mutation_ops})
    evo_held_out_hits = len({op for r in evo_engine.records if r.is_held_out for op in r.mutation_ops})
    rnd_held_out_hits = len({op for r in rand_engine.records if r.is_held_out for op in r.mutation_ops})

    return {
        "budget": budget,
        "seed": seed,
        "include_held_out": include_held_out,
        "evolutionary": {
            "compiler_coverage": evo_engine.metrics.compiler_coverage,
            "semantic_diversity": evo_engine.metrics.semantic_diversity,
            "unique_mutation_ops_hit": evo_unique_ops,
            "held_out_ops_hit": evo_held_out_hits,
            "mutation_kill_rate": evo_engine.metrics.mutation_kill_rate,
            "verifier_false_acceptances": evo_engine.metrics.verifier_false_acceptances,
            "elapsed_s": round(evo_elapsed, 3),
        },
        "uniform_random": {
            "compiler_coverage": rand_engine.metrics.compiler_coverage,
            "semantic_diversity": rand_engine.metrics.semantic_diversity,
            "unique_mutation_ops_hit": rnd_unique_ops,
            "held_out_ops_hit": rnd_held_out_hits,
            "mutation_kill_rate": rand_engine.metrics.mutation_kill_rate,
            "verifier_false_acceptances": rand_engine.metrics.verifier_false_acceptances,
            "elapsed_s": round(rnd_elapsed, 3),
        },
        "evolutionary_coverage_delta": evo_engine.metrics.compiler_coverage - rand_engine.metrics.compiler_coverage,
        "evolutionary_diversity_delta": evo_engine.metrics.semantic_diversity - rand_engine.metrics.semantic_diversity,
        "evolutionary_unique_ops_delta": evo_unique_ops - rnd_unique_ops,
        "disclaimer": EMPIRICAL_DISCLAIMER,
    }


# ============================================================================
# 13. Historical 4-Defect Rediscovery Harness
# ============================================================================

def run_historical_defect_rediscovery(
    *,
    seed: int = 2026,
    max_steps_per_defect: int = 24,
    save_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Deliberately reintroduce 4 representative historical verifier defects in
    isolated sandboxed hooks (NEVER modifying `bean_verify_strict.py` or `lean/`):
      1. Lossy `limit_denominator(10**7)` float literal collapse (`1e-8` vs `2e-8`)
      2. Dropped loop-stride check (`r += 2`)
      3. Dropped vector-lane identity check (swapped lanes `[v1, v0, v2, v3]`)
      4. Dropped non-commutative subtraction order check (`a - b` vs `b - a`)

    Runs blind evolutionary BeanFuzz search (ZERO defect-specific hints!) against each
    defective hook and proves that BeanFuzz independently rediscovers, isolates, and
    delta-minimises ALL 4/4 soundness counterexamples while the hardened production
    `strict_v1` verifier reports 0 false acceptances!
    """
    prod_verifier = VerifierAdapter()
    sandbox = IsolatedSandbox()
    defect_ids = [
        "defect_1_lossy_ratlit",
        "defect_2_dropped_loop_stride",
        "defect_3_dropped_vec_lane_id",
        "defect_4_dropped_sub_order",
    ]

    results: Dict[str, Any] = {}
    rediscovered_count = 0
    prod_false_acceptances = 0

    def _run_one_defect(idx_and_id: Tuple[int, str]) -> Tuple[str, Dict[str, Any], bool, int]:
        idx, defect_id = idx_and_id
        buggy_verifier = HistoricalDefectVerifier(defect_id)
        engine = BeanFuzzEngine(
            seed=seed + idx * 31,
            verifier=buggy_verifier,
            sandbox=IsolatedSandbox(),
            include_held_out=False,
            use_evolutionary_guidance=True,
        )
        # Restrict bandit arms to the full general KIR catalog (15 ops) — NO hint of which defect!
        engine.bandit = UCB1Bandit(list(STANDARD_KIR_MUTATIONS))

        found_bundle: Optional[CounterexampleBundle] = None
        steps_to_find = 0
        for step_i in range(1, max_steps_per_defect + 1):
            engine.step(step_i, run_strict=True, run_native_exec=True)
            steps_to_find = step_i
            if engine.counterexamples:
                found_bundle = engine.counterexamples[-1]
                break

        prod_rejected = False
        prod_err = ""
        false_acc = 0
        if found_bundle is not None:
            target = str(found_bundle.schedule.get("_target", "cpu"))
            p_min = parse_bean_source(found_bundle.original_source)
            tp_min = typecheck_program(p_min)
            sch_min = derive_schedule_schema(tp_min, target=target)
            cfg_min = sch_min.unpack(sch_min.default_vector())
            for k, v in found_bundle.schedule.items():
                if not k.startswith("_") and k in cfg_min:
                    cfg_min[k] = v
            km_min = lower_typed_program(tp_min, target, cfg_min, sch_min.pack(cfg_min))
            k_ops = [o for o in found_bundle.minimized_ops if o.startswith("kir_")]
            if k_ops:
                km_min, _, _ = apply_kir_mutation_chain(km_min, k_ops)
            code_min = emit_cuda(km_min, p_min.name) if target == "cuda" else emit_cpu(km_min, p_min.name)
            t_ops = [o for o in found_bundle.minimized_ops if o.startswith("tgt_")]
            if t_ops:
                code_min, _, _ = apply_target_mutation_chain(code_min, t_ops, fn_name=p_min.name)
            prod_res = prod_verifier.verify_ml(p_min, km_min, code_min, kernel_name=p_min.name)
            prod_rejected = not prod_res.ok
            prod_err = prod_res.error
            if prod_res.ok:
                false_acc = 1
            if save_dir is not None:
                found_bundle.save_json(Path(save_dir) / f"{defect_id}_counterexample.json")

        entry = {
            "description": HistoricalDefectVerifier.DEFECT_DESCRIPTIONS[defect_id],
            "rediscovered": found_bundle is not None,
            "steps_to_find": steps_to_find,
            "original_ops": found_bundle.original_ops if found_bundle else [],
            "minimized_ops": found_bundle.minimized_ops if found_bundle else [],
            "max_abs_diff": found_bundle.max_abs_diff if found_bundle else 0.0,
            "buggy_verifier_accepted": bool(found_bundle and found_bundle.verifier_result.get("ok")),
            "production_strict_v1_rejected": prod_rejected,
            "production_strict_v1_error_preview": prod_err[:240],
            "bundle": found_bundle.to_dict() if found_bundle else None,
        }
        return defect_id, entry, (found_bundle is not None), false_acc

    with ThreadPoolExecutor(max_workers=4) as pool:
        for defect_id, entry, was_found, fa in pool.map(_run_one_defect, list(enumerate(defect_ids))):
            results[defect_id] = entry
            if was_found:
                rediscovered_count += 1
            prod_false_acceptances += fa

    return {
        "total_defects": len(defect_ids),
        "rediscovered_count": rediscovered_count,
        "all_rediscovered": rediscovered_count == len(defect_ids),
        "production_strict_v1_false_acceptances": prod_false_acceptances,
        "defects": results,
        "disclaimer": EMPIRICAL_DISCLAIMER,
    }


# ============================================================================
# 14. Bean v0.4 Adversarial Megakernel Fuzzing (`MegaFuzz`)
# ============================================================================

from concurrent.futures import TimeoutError as _FuturesTimeoutError
from bean_lean_runner import default_parallel_workers, run_lean as _mega_run_lean
from bean_mega_verify import (
    MegaVerifyResult,
    _compute_ranks_and_hb as _mega_compute_ranks_and_hb,
    audit_emitted_mega_cuda,
    build_mega_lean_cert,
    verify_mega_lean_cert,
)

from bean_lean_runner import resolve_lean_dir as _resolve_mega_lean_dir

_MEGA_ALLOWED_AXIOMS: Set[str] = {"propext", "Classical.choice", "Quot.sound"}
_MEGA_SOUND_SRC_CACHE: Dict[str, str] = {}


def _get_mega_lean_dir() -> Path:
    return _resolve_mega_lean_dir(None, anchor=__file__)


def _load_mega_sound_lean_src(lean_dir: Optional[Path] = None) -> str:
    ldir = lean_dir if lean_dir is not None else _get_mega_lean_dir()
    key = str(ldir.resolve())
    cached = _MEGA_SOUND_SRC_CACHE.get(key)
    if cached is None:
        cached = (ldir / "Bean" / "Verified" / "MegaSound.lean").read_text(encoding="utf-8")
        _MEGA_SOUND_SRC_CACHE[key] = cached
    return cached


def _mega_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MegaAdversarialMutation:
    """Descriptor for one adversarial megakernel mutation family."""

    name: str
    category: str  # 'coverage' | 'deadlock' | 'residency' | 'sync' | 'memory' | 'envelope' | 'tile_contract'
    description: str
    variants: Tuple[str, ...] = ("default",)


MEGA_ADVERSARIAL_MUTATIONS: Tuple[MegaAdversarialMutation, ...] = (
    MegaAdversarialMutation(
        name="missing_task",
        category="coverage",
        description="Drop a scheduled task from `tasks` while keeping `expected_task_count` unchanged.",
        variants=("drop_last", "drop_first", "drop_middle"),
    ),
    MegaAdversarialMutation(
        name="duplicate_task",
        category="coverage",
        description="Duplicate a logical tile coordinate `(layer, node, tx, ty, tz)` across distinct tasks.",
        variants=("overwrite_coord", "append_duplicate"),
    ),
    MegaAdversarialMutation(
        name="deadlock_worker_cycle",
        category="deadlock",
        description="Invert static worker execution order against a dependency edge, creating a WaitEdge cycle.",
        variants=("same_worker_invert", "two_worker_cross_cycle"),
    ),
    MegaAdversarialMutation(
        name="deadlock_dep_cycle",
        category="deadlock",
        description="Inject a cyclic dependency back-edge (`cons -> prod`) into `deps`.",
        variants=("direct_back_edge",),
    ),
    MegaAdversarialMutation(
        name="residency_overcommit",
        category="residency",
        description="Static persistent schedule with cross-CTA dependencies exceeding `max_resident_ctas`.",
        variants=("exceed_ctas",),
    ),
    MegaAdversarialMutation(
        name="missing_release_fence",
        category="sync",
        description="Strip GPU-scope release fence (`has_release_fence=False` / remove `__threadfence()`).",
        variants=("counter_flag",),
    ),
    MegaAdversarialMutation(
        name="missing_acquire_wait",
        category="sync",
        description="Strip GPU-scope acquire wait (`has_acquire_wait=False` / remove acquire wait).",
        variants=("counter_flag",),
    ),
    MegaAdversarialMutation(
        name="wrong_counter_expected",
        category="sync",
        description="Perturb cross-CTA counter `expected_count` off-by-one from distinct producer count.",
        variants=("plus_one", "minus_one"),
    ),
    MegaAdversarialMutation(
        name="stale_counter_epoch",
        category="sync",
        description="Violate monotonic counter epochs (`counter_reset_monotonic=False` or duplicate `(counter_id, epoch)`).",
        variants=("non_monotonic", "reused_epoch_conflict"),
    ),
    MegaAdversarialMutation(
        name="scratch_lifetime_overlap",
        category="memory",
        description="Alias two concurrent (non-HB-ordered) tasks to overlapping physical scratch byte ranges.",
        variants=("write_write_overlap", "write_read_overlap"),
    ),
    MegaAdversarialMutation(
        name="envelope_spill_or_smem_violation",
        category="envelope",
        description="Exceed `max_regs`, `max_smem_bytes`, or inject `actual_spill_bytes > 0` under `zero_spill=True`.",
        variants=("spill", "max_regs", "max_smem"),
    ),
    MegaAdversarialMutation(
        name="tile_contract_violation",
        category="tile_contract",
        description=(
            "Violate per-tile or emitted artefact contract: undrained `cp.async`, raw early return, "
            "unverified `strict_v1`, mismatched `block_threads`, or tampered `emitted_sha256`."
        ),
        variants=(
            "undrained_async",
            "raw_early_return",
            "unverified_strict_v1",
            "mismatched_block_threads",
            "tampered_emitted_sha256",
        ),
    ),
)

MEGA_ADVERSARIAL_MUTATION_MAP: Dict[str, MegaAdversarialMutation] = {
    m.name: m for m in MEGA_ADVERSARIAL_MUTATIONS
}
MEGA_ADVERSARIAL_MUTATION_NAMES: Tuple[str, ...] = tuple(
    m.name for m in MEGA_ADVERSARIAL_MUTATIONS
)

# Equivalence-preserving / self-canceling no-op probes (must classify as "unknown_equivalence",
# NEVER as "soundness_counterexample").
MEGA_NOOP_EQUIVALENCE_MUTATIONS: Tuple[str, ...] = (
    "noop_identity",
    "noop_self_cancel_fence",
    "noop_reorder_lists",
)


@dataclass
class MegaCertSpec:
    """Structured in-memory compositional megakernel certificate for `MegaFuzz`."""

    graph_fingerprint: str
    emitted_sha256: str
    scheduling_mode: str
    envelope: Dict[str, Any]
    tile_certs: List[Dict[str, Any]]
    tasks: List[Dict[str, Any]]
    expected_task_count: int
    deps: List[Dict[str, Any]]
    counters: List[Dict[str, Any]]
    accesses: List[Dict[str, Any]]
    layer_spec: Optional[Dict[str, Any]] = None
    counter_reset_monotonic: bool = True
    ranks_override: Optional[List[int]] = None
    hb_pairs_override: Optional[List[Tuple[int, int]]] = None
    emitted_cuda_src: Optional[str] = None

    def clone(self) -> "MegaCertSpec":
        return copy.deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_fingerprint": self.graph_fingerprint,
            "emitted_sha256": self.emitted_sha256,
            "scheduling_mode": self.scheduling_mode,
            "envelope": copy.deepcopy(self.envelope),
            "tile_certs": copy.deepcopy(self.tile_certs),
            "tasks": copy.deepcopy(self.tasks),
            "expected_task_count": int(self.expected_task_count),
            "deps": copy.deepcopy(self.deps),
            "counters": copy.deepcopy(self.counters),
            "accesses": copy.deepcopy(self.accesses),
            "layer_spec": copy.deepcopy(self.layer_spec) if self.layer_spec is not None else None,
            "counter_reset_monotonic": bool(self.counter_reset_monotonic),
            "ranks_override": list(self.ranks_override) if self.ranks_override is not None else None,
            "hb_pairs_override": (
                [[int(u), int(v)] for u, v in self.hb_pairs_override]
                if self.hb_pairs_override is not None
                else None
            ),
            "emitted_cuda_src": self.emitted_cuda_src,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MegaCertSpec":
        hb_raw = d.get("hb_pairs_override")
        return cls(
            graph_fingerprint=str(d["graph_fingerprint"]),
            emitted_sha256=str(d["emitted_sha256"]),
            scheduling_mode=str(d["scheduling_mode"]),
            envelope=copy.deepcopy(d["envelope"]),
            tile_certs=copy.deepcopy(d["tile_certs"]),
            tasks=copy.deepcopy(d["tasks"]),
            expected_task_count=int(d["expected_task_count"]),
            deps=copy.deepcopy(d["deps"]),
            counters=copy.deepcopy(d["counters"]),
            accesses=copy.deepcopy(d["accesses"]),
            layer_spec=copy.deepcopy(d.get("layer_spec")),
            counter_reset_monotonic=bool(d.get("counter_reset_monotonic", True)),
            ranks_override=(
                [int(x) for x in d["ranks_override"]]
                if d.get("ranks_override") is not None
                else None
            ),
            hb_pairs_override=(
                [(int(p[0]), int(p[1])) for p in hb_raw]
                if hb_raw is not None
                else None
            ),
            emitted_cuda_src=d.get("emitted_cuda_src"),
        )

    def canonical_dict(self) -> Dict[str, Any]:
        """Canonical representation invariant to list-order permutations."""
        tile_certs_s = sorted(
            copy.deepcopy(self.tile_certs),
            key=lambda tc: (
                str(tc.get("op_name", "")),
                str(tc.get("spec_hash", "")),
                str(tc.get("target_sha256", "")),
                int(tc.get("block_threads", 0)),
            ),
        )
        tasks_s = sorted(
            copy.deepcopy(self.tasks),
            key=lambda t: (
                int(t.get("task_id", 0)),
                int(t.get("layer_idx", 0)),
                int(t.get("node_idx", 0)),
                int(t.get("tile_x", 0)),
                int(t.get("tile_y", 0)),
                int(t.get("tile_z", 0)),
                int(t.get("worker_id", 0)),
                int(t.get("worker_order", 0)),
            ),
        )
        deps_s = sorted(
            copy.deepcopy(self.deps),
            key=lambda e: (
                int(e.get("prod_task", 0)),
                int(e.get("cons_task", 0)),
                bool(e.get("is_tile_local", False)),
                int(e.get("buf_id", 0)),
                int(e.get("version", 0)),
                int(e.get("counter_id", 0)),
                int(e.get("epoch", 0)),
            ),
        )
        counters_s = sorted(
            copy.deepcopy(self.counters),
            key=lambda c: (
                int(c.get("counter_id", 0)),
                int(c.get("epoch", 0)),
                int(c.get("expected_count", 0)),
                bool(c.get("has_release_fence", False)),
                bool(c.get("has_acquire_wait", False)),
            ),
        )
        accesses_s = sorted(
            copy.deepcopy(self.accesses),
            key=lambda a: (
                int(a.get("task_id", 0)),
                int(a.get("phys_buf_id", 0)),
                int(a.get("byte_start", 0)),
                int(a.get("byte_end", 0)),
                bool(a.get("is_write", False)),
                bool(a.get("is_atomic", False)),
            ),
        )
        return {
            "graph_fingerprint": self.graph_fingerprint,
            "emitted_sha256": self.emitted_sha256,
            "scheduling_mode": self.scheduling_mode,
            "envelope": copy.deepcopy(self.envelope),
            "tile_certs": tile_certs_s,
            "tasks": tasks_s,
            "expected_task_count": int(self.expected_task_count),
            "deps": deps_s,
            "counters": counters_s,
            "accesses": accesses_s,
            "layer_spec": copy.deepcopy(self.layer_spec) if self.layer_spec is not None else None,
            "counter_reset_monotonic": bool(self.counter_reset_monotonic),
            "ranks_override": list(self.ranks_override) if self.ranks_override is not None else None,
            "hb_pairs_override": (
                sorted((int(u), int(v)) for u, v in self.hb_pairs_override)
                if self.hb_pairs_override is not None
                else None
            ),
            "emitted_cuda_src": self.emitted_cuda_src,
        }

    def canonical_fingerprint(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return _mega_sha256(raw)

    def to_lean_source(self) -> str:
        src = build_mega_lean_cert(
            graph_fingerprint=self.graph_fingerprint,
            emitted_sha256=self.emitted_sha256,
            scheduling_mode=self.scheduling_mode,
            envelope=self.envelope,
            tile_certs=self.tile_certs,
            tasks=self.tasks,
            expected_task_count=self.expected_task_count,
            deps=self.deps,
            counters=self.counters,
            accesses=self.accesses,
            layer_spec=self.layer_spec,
            counter_reset_monotonic=self.counter_reset_monotonic,
            ranks_override=self.ranks_override,
            hb_pairs_override=self.hb_pairs_override,
        )
        # Lean 4 requires an explicit type annotation on `theorem`; normalize untyped
        # `theorem mega_cert_sound := ...` emitted by `build_mega_lean_cert` to a clean `def`.
        src = src.replace(
            "theorem mega_cert_sound := validateMegaEndToEnd_sound cert mega_cert_ok",
            "set_option linter.defProp false in\ndef mega_cert_sound := validateMegaEndToEnd_sound cert mega_cert_ok",
        )
        return src


def _synthesize_valid_mega_cuda_src(
    tile_certs: Sequence[Dict[str, Any]],
    *,
    has_cross_cta: bool,
) -> str:
    """Synthesize a structurally valid persistent megakernel CUDA snippet matching `audit_emitted_mega_cuda`."""
    lines: List[str] = [
        "// Bean v0.4 synthetic megakernel source for MegaFuzz audit",
        "__device__ inline void bean_mega_signal_counter(int* ctr, int epoch) {",
        "  __threadfence();",
        "  atomicAdd(ctr, 1);",
        "}",
        "__device__ inline void bean_mega_wait_counter(int* ctr, int expected, int epoch) {",
        "  while (atomicAdd(ctr, 0) < expected) {}",
        "  __threadfence();",
        "}",
    ]
    for tc in tile_certs:
        op = str(tc["op_name"])
        fn = op if op.endswith("_tile") else f"{op}_tile"
        uses_async = bool(tc.get("uses_async", False))
        lines.append(f"__device__ __noinline__ void {fn}(float* out, const float* inp, unsigned char* smem_base) {{")
        if uses_async:
            lines.append("  bean_cp_async_cg(smem_base, inp, 16);")
            lines.append("  bean_cp_async_wait<0>();")
            lines.append("  __syncthreads();")
        lines.append("  out[threadIdx.x] = inp[threadIdx.x];")
        lines.append("}")
    lines.append("__global__ void bean_persistent_megakernel(int* counters) {")
    if has_cross_cta:
        lines.append("  bean_mega_signal_counter(counters, 1);")
        lines.append("  bean_mega_wait_counter(counters, 1, 1);")
    lines.append("}")
    return "\n".join(lines) + "\n"


def generate_valid_mega_cert(
    rng: random.Random,
    *,
    num_stages: Optional[int] = None,
    tiles_per_stage: Optional[int] = None,
    num_layers: Optional[int] = None,
    scheduling_mode: Optional[str] = None,
    include_cuda_src: bool = True,
) -> MegaCertSpec:
    """Generate a random, provably valid multi-stage & multi-layer megakernel certificate."""
    n_stages = int(num_stages) if num_stages is not None else rng.randint(2, 3)
    n_tiles = int(tiles_per_stage) if tiles_per_stage is not None else rng.randint(2, 3)
    n_layers = int(num_layers) if num_layers is not None else rng.choice([1, 2])
    mode = scheduling_mode or rng.choice(["static", "static", "dynamic_ready", "work_steal"])

    block_threads = rng.choice([128, 256])
    max_regs = rng.choice([96, 128])
    max_smem = rng.choice([32768, 49152, 65536])
    num_ctas = max(n_tiles + 1, rng.choice([4, 6, 8]))
    max_resident_ctas = num_ctas + rng.choice([0, 4, 8])

    op_palette = [
        "rmsnorm_tile",
        "qkv_proj_tile",
        "flash_attn_tile",
        "mlp_gate_tile",
        "mlp_down_tile",
    ]
    stage_ops = [op_palette[i % len(op_palette)] for i in range(n_stages)]

    tile_certs: List[Dict[str, Any]] = []
    max_tile_smem = 4096
    for idx, op in enumerate(stage_ops):
        uses_async = (idx % 2 == 1)
        smem_b = min(max_smem, 4096 * (idx + 1))
        max_tile_smem = max(max_tile_smem, smem_b)
        tile_certs.append(
            {
                "op_name": op,
                "spec_hash": _mega_sha256(f"spec:{op}:{idx}")[:16],
                "kir_fingerprint": _mega_sha256(f"kir:{op}:{idx}")[:16],
                "target_sha256": _mega_sha256(f"tgt:{op}:{idx}")[:16],
                "block_threads": block_threads,
                "smem_bytes": smem_b,
                "smem_align": 128,
                "uses_async": uses_async,
                "async_drained_before_exit": True,
                "early_returns_eliminated": True,
                "uniform_collectives": True,
                "strict_v1_passed": True,
            }
        )

    envelope: Dict[str, Any] = {
        "block_threads": block_threads,
        "max_regs": max_regs,
        "max_smem_bytes": max_smem,
        "num_ctas": num_ctas,
        "max_resident_ctas": max_resident_ctas,
        "zero_spill": True,
        "actual_regs": max(32, max_regs - rng.choice([8, 16, 32])),
        "actual_spill_bytes": 0,
        "actual_smem_bytes": max_tile_smem,
    }

    tasks: List[Dict[str, Any]] = []
    deps: List[Dict[str, Any]] = []
    counters: List[Dict[str, Any]] = []
    accesses: List[Dict[str, Any]] = []

    worker_next_order: Dict[int, int] = {w: 0 for w in range(num_ctas)}
    stage_task_ids: Dict[Tuple[int, int], List[int]] = {}
    tid_counter = 0

    for layer in range(n_layers):
        for st in range(n_stages):
            tids_this_stage: List[int] = []
            for tx in range(n_tiles):
                # Spread concurrent tiles across distinct workers; shift by stage so cross-CTA deps exist
                wid = (tx + st) % num_ctas
                w_ord = worker_next_order[wid]
                worker_next_order[wid] = w_ord + 1
                tid = tid_counter
                tid_counter += 1
                tasks.append(
                    {
                        "task_id": tid,
                        "node_idx": st,
                        "op_name": stage_ops[st],
                        "layer_idx": layer,
                        "tile_x": tx,
                        "tile_y": 0,
                        "tile_z": 0,
                        "worker_id": wid,
                        "worker_order": w_ord,
                        "stage": layer * n_stages + st,
                    }
                )
                tids_this_stage.append(tid)
            stage_task_ids[(layer, st)] = tids_this_stage

    # Build stage-to-stage dependencies & cross-layer dependencies with strictly monotonic epochs
    # Use distinct counter_id per stage boundary, and epoch = layer + 1 (monotonic across layers!)
    for layer in range(n_layers):
        epoch = layer + 1
        for st in range(n_stages - 1):
            prods = stage_task_ids[(layer, st)]
            cons_list = stage_task_ids[(layer, st + 1)]
            cid = st
            buf_id = 10 + st
            # Cross-CTA barrier between stage st and stage st+1
            for pt in prods:
                for ct in cons_list:
                    deps.append(
                        {
                            "prod_task": pt,
                            "cons_task": ct,
                            "is_tile_local": False,
                            "buf_id": buf_id,
                            "version": layer * n_stages + st + 1,
                            "counter_id": cid,
                            "epoch": epoch,
                        }
                    )
            counters.append(
                {
                    "counter_id": cid,
                    "expected_count": len(prods),
                    "epoch": epoch,
                    "has_release_fence": True,
                    "has_acquire_wait": True,
                }
            )
            # Producer writes disjoint tile slices of activation buffer `buf_id`; consumers read full buffer
            tile_stride = 1024
            for i_p, pt in enumerate(prods):
                accesses.append(
                    {
                        "task_id": pt,
                        "phys_buf_id": buf_id,
                        "is_write": True,
                        "is_atomic": False,
                        "byte_start": i_p * tile_stride,
                        "byte_end": (i_p + 1) * tile_stride,
                    }
                )
            for ct in cons_list:
                accesses.append(
                    {
                        "task_id": ct,
                        "phys_buf_id": buf_id,
                        "is_write": False,
                        "is_atomic": False,
                        "byte_start": 0,
                        "byte_end": len(prods) * tile_stride,
                    }
                )

        # Cross-layer barrier between last stage of `layer` and first stage of `layer + 1`
        if layer + 1 < n_layers:
            prods = stage_task_ids[(layer, n_stages - 1)]
            cons_list = stage_task_ids[(layer + 1, 0)]
            cid = n_stages
            buf_id = 50
            for pt in prods:
                for ct in cons_list:
                    deps.append(
                        {
                            "prod_task": pt,
                            "cons_task": ct,
                            "is_tile_local": False,
                            "buf_id": buf_id,
                            "version": layer + 1,
                            "counter_id": cid,
                            "epoch": epoch,
                        }
                    )
            counters.append(
                {
                    "counter_id": cid,
                    "expected_count": len(prods),
                    "epoch": epoch,
                    "has_release_fence": True,
                    "has_acquire_wait": True,
                }
            )
            tile_stride = 1024
            for i_p, pt in enumerate(prods):
                accesses.append(
                    {
                        "task_id": pt,
                        "phys_buf_id": buf_id,
                        "is_write": True,
                        "is_atomic": False,
                        "byte_start": i_p * tile_stride,
                        "byte_end": (i_p + 1) * tile_stride,
                    }
                )
            for ct in cons_list:
                accesses.append(
                    {
                        "task_id": ct,
                        "phys_buf_id": buf_id,
                        "is_write": False,
                        "is_atomic": False,
                        "byte_start": 0,
                        "byte_end": len(prods) * tile_stride,
                    }
                )

    layer_spec: Optional[Dict[str, Any]] = None
    if n_layers >= 2:
        layer_spec = {
            "num_layers": n_layers,
            "nodes_per_layer": n_stages,
            "tasks_per_layer": n_stages * n_tiles,
            "uses_epoch_counters": True,
        }

    cuda_src: Optional[str] = None
    if include_cuda_src:
        cuda_src = _synthesize_valid_mega_cuda_src(tile_certs, has_cross_cta=bool(counters))
        emitted_sha = _mega_sha256(cuda_src)
    else:
        emitted_sha = _mega_sha256(f"emitted:{n_layers}:{n_stages}:{n_tiles}:{rng.random()}")

    graph_fp = _mega_sha256(f"graph:{n_layers}:{n_stages}:{n_tiles}:{mode}:{block_threads}")[:24]

    return MegaCertSpec(
        graph_fingerprint=graph_fp,
        emitted_sha256=emitted_sha,
        scheduling_mode=mode,
        envelope=envelope,
        tile_certs=tile_certs,
        tasks=tasks,
        expected_task_count=len(tasks),
        deps=deps,
        counters=counters,
        accesses=accesses,
        layer_spec=layer_spec,
        counter_reset_monotonic=True,
        emitted_cuda_src=cuda_src,
    )


def validate_mega_cert_structural(cert: MegaCertSpec) -> Tuple[bool, List[str]]:
    """Exact pure-Python structural mirror of `Bean.Verified.MegaSound.validateMegaEndToEnd`
    plus optional emitted CUDA source & SHA-256 binding audit."""
    reasons: List[str] = []

    def _is_nontrivial_hash(s: str) -> bool:
        return bool(s) and any(ch != "0" for ch in s)

    if not _is_nontrivial_hash(cert.graph_fingerprint):
        reasons.append("empty or all-zero graph_fingerprint")
    if not _is_nontrivial_hash(cert.emitted_sha256):
        reasons.append("empty or all-zero emitted_sha256")
    if not cert.tile_certs:
        reasons.append("empty tile_certs")

    # Optional emitted CUDA source & hash binding check
    if cert.emitted_cuda_src is not None:
        actual_sha = _mega_sha256(cert.emitted_cuda_src)
        if actual_sha != cert.emitted_sha256:
            reasons.append(
                f"emitted_sha256 mismatch: cert={cert.emitted_sha256[:16]} != source={actual_sha[:16]}"
            )
        has_cross_cta_src = any(not bool(e.get("is_tile_local", False)) for e in cert.deps)
        audit = audit_emitted_mega_cuda(
            cert.emitted_cuda_src,
            [str(tc["op_name"]) for tc in cert.tile_certs],
            require_cross_cta_sync=has_cross_cta_src,
        )
        if not audit.ok:
            reasons.extend(f"cuda_audit: {iss}" for iss in audit.issues)

    env = cert.envelope
    b_threads = int(env["block_threads"])
    max_regs = int(env["max_regs"])
    max_smem = int(env["max_smem_bytes"])
    num_ctas = int(env["num_ctas"])
    max_res_ctas = int(env["max_resident_ctas"])
    zero_spill = bool(env.get("zero_spill", True))
    act_regs = int(env.get("actual_regs", 0))
    act_spill = int(env.get("actual_spill_bytes", 0))
    act_smem = int(env.get("actual_smem_bytes", 0))

    # 1. Tile certificate checks
    tc_map: Dict[str, Dict[str, Any]] = {}
    for tc in cert.tile_certs:
        op = str(tc.get("op_name", ""))
        if op and op not in tc_map:
            tc_map[op] = tc
        if not bool(tc.get("strict_v1_passed", False)):
            reasons.append(f"tile {op}: strict_v1_passed=False")
        if int(tc.get("block_threads", 0)) <= 0 or int(tc.get("block_threads", 0)) != b_threads:
            reasons.append(f"tile {op}: block_threads mismatch ({tc.get('block_threads')} != {b_threads})")
        if int(tc.get("smem_bytes", 0)) > max_smem:
            reasons.append(f"tile {op}: smem_bytes > max_smem_bytes")
        if int(tc.get("smem_align", 0)) < 16:
            reasons.append(f"tile {op}: smem_align < 16")
        if bool(tc.get("uses_async", False)) and not bool(tc.get("async_drained_before_exit", False)):
            reasons.append(f"tile {op}: undrained cp.async before exit")
        if not bool(tc.get("early_returns_eliminated", False)):
            reasons.append(f"tile {op}: early_returns_eliminated=False")
        if not bool(tc.get("uniform_collectives", False)):
            reasons.append(f"tile {op}: uniform_collectives=False")
        for fld in ("op_name", "spec_hash", "kir_fingerprint", "target_sha256"):
            val_s = str(tc.get(fld, ""))
            if not val_s or (fld != "op_name" and not _is_nontrivial_hash(val_s)):
                reasons.append(f"tile {op}: empty or all-zero {fld}")

    # 2. Envelope & cooperative residency check
    has_cross_cta = any(not bool(e.get("is_tile_local", False)) for e in cert.deps)
    if b_threads <= 0 or b_threads > 1024:
        reasons.append(f"envelope: invalid block_threads={b_threads}")
    if num_ctas <= 0:
        reasons.append(f"envelope: invalid num_ctas={num_ctas}")
    if act_smem > max_smem:
        reasons.append(f"envelope: actual_smem_bytes({act_smem}) > max_smem_bytes({max_smem})")
    if act_regs > max_regs:
        reasons.append(f"envelope: actual_regs({act_regs}) > max_regs({max_regs})")
    if zero_spill and act_spill != 0:
        reasons.append(f"envelope: actual_spill_bytes({act_spill}) > 0 under zero_spill=True")
    if cert.scheduling_mode == "static" and has_cross_cta and num_ctas > max_res_ctas:
        reasons.append(
            f"envelope: static residency overcommit num_ctas({num_ctas}) > max_resident_ctas({max_res_ctas})"
        )

    # Compute ranks & HB identically to `build_mega_lean_cert`
    if cert.ranks_override is not None and cert.hb_pairs_override is not None:
        ranks = [int(r) for r in cert.ranks_override]
        hb_pairs = [(int(u), int(v)) for u, v in cert.hb_pairs_override]
    else:
        ranks, all_hb, _ = _mega_compute_ranks_and_hb(
            len(cert.tasks), cert.deps, cert.tasks, cert.scheduling_mode
        )
        if len(all_hb) <= 256:
            hb_pairs = all_hb
        else:
            needed_nodes = {int(a["task_id"]) for a in cert.accesses}
            hb_pairs = [(u, v) for (u, v) in all_hb if u in needed_nodes and v in needed_nodes]

    # 3. Task coverage
    n = int(cert.expected_task_count)
    if n <= 0:
        reasons.append("expected_task_count <= 0")
    if len(cert.tasks) != n:
        reasons.append(f"task count mismatch: len(tasks)={len(cert.tasks)} != expected={n}")
    if len(ranks) != n:
        reasons.append(f"ranks length mismatch: len(ranks)={len(ranks)} != expected={n}")
    task_map: Dict[int, Dict[str, Any]] = {}
    task_id_set: Set[int] = set()
    for t in cert.tasks:
        tid = int(t["task_id"])
        task_id_set.add(tid)
        if tid not in task_map:
            task_map[tid] = t
        if tid < 0 or tid >= n:
            reasons.append(f"task_id {tid} out of range 0..{n - 1}")
        if int(t["worker_id"]) < 0 or int(t["worker_id"]) >= num_ctas:
            reasons.append(f"task {tid}: worker_id {t['worker_id']} >= num_ctas {num_ctas}")
        if str(t["op_name"]) not in tc_map:
            reasons.append(f"task {tid}: op_name {t['op_name']!r} not in tile_certs")
    for i in range(max(0, n)):
        if i not in task_id_set:
            reasons.append(f"missing task_id {i}")

    # 4. Unique tile coordinates
    seen_coords: Dict[Tuple[int, int, int, int, int], int] = {}
    for t in cert.tasks:
        coord = (
            int(t.get("layer_idx", 0)),
            int(t.get("node_idx", 0)),
            int(t.get("tile_x", 0)),
            int(t.get("tile_y", 0)),
            int(t.get("tile_z", 0)),
        )
        tid = int(t["task_id"])
        if coord in seen_coords and seen_coords[coord] != tid:
            reasons.append(f"duplicate tile coord {coord} on tasks {seen_coords[coord]} and {tid}")
        else:
            seen_coords[coord] = tid

    # 5. Layer loop coverage
    if cert.layer_spec is not None:
        ls = cert.layer_spec
        nl = int(ls["num_layers"])
        tpl = int(ls["tasks_per_layer"])
        uec = bool(ls.get("uses_epoch_counters", True))
        if nl <= 0 or tpl <= 0:
            reasons.append("layer_spec: non-positive num_layers or tasks_per_layer")
        if n != nl * tpl:
            reasons.append(f"layer_spec: expected_task_count {n} != {nl}*{tpl}")
        if nl > 1 and not (uec and cert.counter_reset_monotonic):
            reasons.append("layer_spec: multi-layer requires uses_epoch_counters & counter_reset_monotonic")
        for l_idx in range(max(0, nl)):
            cnt = sum(1 for t in cert.tasks if int(t.get("layer_idx", 0)) == l_idx)
            if cnt != tpl:
                reasons.append(f"layer_spec: layer {l_idx} has {cnt} tasks != {tpl}")

    # 6. Dependencies & counters
    def _distinct_prods(cid: int, ep: int) -> Set[int]:
        return {
            int(e["prod_task"])
            for e in cert.deps
            if (not bool(e["is_tile_local"])) and int(e["counter_id"]) == cid and int(e["epoch"]) == ep
        }

    def _lookup_ctr(cid: int, ep: int) -> Optional[Dict[str, Any]]:
        for c in cert.counters:
            if int(c["counter_id"]) == cid and int(c["epoch"]) == ep:
                return c
        return None

    for e in cert.deps:
        pu = int(e["prod_task"])
        cv = int(e["cons_task"])
        if pu == cv:
            reasons.append(f"self-loop dep on task {pu}")
        pt = task_map.get(pu)
        ct = task_map.get(cv)
        if pt is None or ct is None:
            reasons.append(f"dep ({pu}->{cv}) references missing task")
            continue
        if bool(e["is_tile_local"]):
            if not (int(pt["worker_id"]) == int(ct["worker_id"]) and int(pt["worker_order"]) < int(ct["worker_order"])):
                reasons.append(f"tile_local dep ({pu}->{cv}) violates same-worker order")
        else:
            ep = int(e.get("epoch", 0))
            cid = int(e.get("counter_id", 0))
            if ep <= 0:
                reasons.append(f"cross-CTA dep ({pu}->{cv}) has epoch <= 0")
            ctr = _lookup_ctr(cid, ep)
            if ctr is None:
                reasons.append(f"cross-CTA dep ({pu}->{cv}) missing counter ({cid}, ep={ep})")
            else:
                if not bool(ctr.get("has_release_fence", False)):
                    reasons.append(f"counter ({cid}, ep={ep}) missing release fence")
                if not bool(ctr.get("has_acquire_wait", False)):
                    reasons.append(f"counter ({cid}, ep={ep}) missing acquire wait")
                dp = _distinct_prods(cid, ep)
                if int(ctr["expected_count"]) <= 0 or int(ctr["expected_count"]) != len(dp):
                    reasons.append(
                        f"counter ({cid}, ep={ep}) expected_count={ctr['expected_count']} != distinct_prods={len(dp)}"
                    )

    for c in cert.counters:
        cid = int(c["counter_id"])
        ep = int(c["epoch"])
        if not bool(c.get("has_release_fence", False)):
            reasons.append(f"counter ({cid}, ep={ep}) has_release_fence=False")
        if not bool(c.get("has_acquire_wait", False)):
            reasons.append(f"counter ({cid}, ep={ep}) has_acquire_wait=False")
        if ep <= 0:
            reasons.append(f"counter ({cid}, ep={ep}) epoch <= 0")
        dp = _distinct_prods(cid, ep)
        if int(c["expected_count"]) <= 0 or int(c["expected_count"]) != len(dp):
            reasons.append(
                f"counter ({cid}, ep={ep}) expected_count={c['expected_count']} != distinct_prods={len(dp)}"
            )

    for i in range(len(cert.counters)):
        for j in range(i + 1, len(cert.counters)):
            c1, c2 = cert.counters[i], cert.counters[j]
            if int(c1["counter_id"]) == int(c2["counter_id"]) and int(c1["epoch"]) == int(c2["epoch"]):
                if c1 != c2:
                    reasons.append(f"duplicate conflicting counter ({c1['counter_id']}, ep={c1['epoch']})")

    if not cert.counter_reset_monotonic:
        reasons.append("counter_reset_monotonic=False")

    # 7. Strict topological rank witness (deadlock freedom)
    def _rank(tid: int) -> Optional[int]:
        if 0 <= tid < len(ranks):
            return ranks[tid]
        return None

    for e in cert.deps:
        ru = _rank(int(e["prod_task"]))
        rv = _rank(int(e["cons_task"]))
        if ru is None or rv is None or not (ru < rv):
            reasons.append(f"rank witness violated for dep ({e['prod_task']}->{e['cons_task']}): {ru} !< {rv}")

    if cert.scheduling_mode == "static":
        for u in cert.tasks:
            for v in cert.tasks:
                if int(u["worker_id"]) == int(v["worker_id"]):
                    uo, vo = int(u["worker_order"]), int(v["worker_order"])
                    if uo < vo:
                        ru, rv = _rank(int(u["task_id"])), _rank(int(v["task_id"]))
                        if ru is None or rv is None or not (ru < rv):
                            reasons.append(
                                f"rank witness violated for static worker order ({u['task_id']}->{v['task_id']})"
                            )
                    elif uo == vo and int(u["task_id"]) != int(v["task_id"]):
                        reasons.append(
                            f"duplicate worker_order {uo} on worker {u['worker_id']} for tasks {u['task_id']} and {v['task_id']}"
                        )

    # 8. Memory race freedom & scratch-arena lifetime separation
    dep_set = {(int(e["prod_task"]), int(e["cons_task"])) for e in cert.deps}

    def _direct_hb(u: int, v: int) -> bool:
        if (u, v) in dep_set:
            return True
        if cert.scheduling_mode == "static":
            tu, tv = task_map.get(u), task_map.get(v)
            if tu is not None and tv is not None:
                if int(tu["worker_id"]) == int(tv["worker_id"]) and int(tu["worker_order"]) < int(tv["worker_order"]):
                    return True
        return False

    hb_set = set(hb_pairs)
    for (u, v) in hb_pairs:
        if _direct_hb(u, v):
            continue
        ru, rv = _rank(u), _rank(v)
        justified = False
        if ru is not None and rv is not None:
            for (u2, m) in hb_pairs:
                if u2 != u:
                    continue
                rm = _rank(m)
                if rm is not None and ru < rm < rv and (_direct_hb(m, v) or (m, v) in hb_set):
                    justified = True
                    break
        if not justified:
            reasons.append(f"unjustified hb_pair ({u}, {v})")

    def _is_hb(u: int, v: int) -> bool:
        return _direct_hb(u, v) or (u, v) in hb_set

    if not cert.accesses:
        reasons.append("empty accesses: deleted memory access records")
    acc_tids = {int(a["task_id"]) for a in cert.accesses}
    for t in cert.tasks:
        tid = int(t["task_id"])
        if tid not in acc_tids:
            reasons.append(f"missing memory access records for task {tid}")

    for a in cert.accesses:
        if not (int(a["byte_start"]) < int(a["byte_end"])):
            reasons.append(f"invalid access range [{a['byte_start']}, {a['byte_end']})")

    for i in range(len(cert.accesses)):
        a = cert.accesses[i]
        for j in range(i + 1, len(cert.accesses)):
            b = cert.accesses[j]
            if int(a["task_id"]) == int(b["task_id"]):
                continue
            if int(a["phys_buf_id"]) != int(b["phys_buf_id"]):
                continue
            s1, e1 = int(a["byte_start"]), int(a["byte_end"])
            s2, e2 = int(b["byte_start"]), int(b["byte_end"])
            if not (s1 < e2 and s2 < e1):
                continue
            if not (bool(a["is_write"]) or bool(b["is_write"])):
                continue
            if bool(a.get("is_atomic", False)) and bool(b.get("is_atomic", False)):
                continue
            ta, tb = int(a["task_id"]), int(b["task_id"])
            if not (_is_hb(ta, tb) or _is_hb(tb, ta)):
                reasons.append(
                    f"data race / scratch overlap on buf {a['phys_buf_id']} between tasks {ta} and {tb}"
                )

    return (len(reasons) == 0), reasons


def verify_mega_cert_lean(
    cert: MegaCertSpec,
    *,
    timeout_s: float = 60.0,
) -> MegaVerifyResult:
    """Verify `MegaCertSpec` with Lean 4 `Bean.Verified.MegaSound.validateMegaEndToEnd`
    (plus emitted CUDA source SHA-256 & structural audit when `emitted_cuda_src` is present).

    Uses pre-built `MegaSound.olean` via `verify_mega_lean_cert` when present; otherwise
    seamlessly inlines `MegaSound.lean` directly into `lean --stdin` so verification runs
    the exact same Lean 4 kernel & `#print axioms` check without requiring `lake build`.
    """
    t0 = time.perf_counter()
    # Fail-closed emitted CUDA artefact binding check before Lean proof
    if cert.emitted_cuda_src is not None:
        actual_sha = _mega_sha256(cert.emitted_cuda_src)
        if actual_sha != cert.emitted_sha256:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MegaVerifyResult(
                passed=False,
                lean_verified=False,
                axioms_clean=False,
                axioms=(),
                emitted_sha256=cert.emitted_sha256,
                graph_fingerprint=cert.graph_fingerprint,
                cert_sha256="",
                elapsed_ms=elapsed,
                errors=[
                    f"Fail-closed: emitted_sha256 mismatch ({cert.emitted_sha256[:16]} != {actual_sha[:16]})"
                ],
            )
        has_cross = any(not bool(e.get("is_tile_local", False)) for e in cert.deps)
        audit = audit_emitted_mega_cuda(
            cert.emitted_cuda_src,
            [str(tc["op_name"]) for tc in cert.tile_certs],
            require_cross_cta_sync=has_cross,
        )
        if not audit.ok:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MegaVerifyResult(
                passed=False,
                lean_verified=False,
                axioms_clean=False,
                axioms=(),
                emitted_sha256=cert.emitted_sha256,
                graph_fingerprint=cert.graph_fingerprint,
                cert_sha256="",
                elapsed_ms=elapsed,
                errors=[f"CUDA audit failed: {'; '.join(audit.issues)}"],
            )

    lean_cert_src = cert.to_lean_source()
    mega_lean_dir = _get_mega_lean_dir()
    mega_sound_olean = (
        mega_lean_dir / ".lake" / "build" / "lib" / "lean" / "Bean" / "Verified" / "MegaSound.olean"
    )
    if mega_sound_olean.is_file():
        return verify_mega_lean_cert(
            lean_cert_src,
            graph_fingerprint=cert.graph_fingerprint,
            emitted_sha256=cert.emitted_sha256,
            timeout_s=timeout_s,
            lean_dir=mega_lean_dir,
        )

    # Inline MegaSound.lean verbatim when `.olean` has not yet been built
    body_without_import = re.sub(
        r"^\s*import\s+Bean\.Verified\.MegaSound\s*\n", "", lean_cert_src, count=1
    )
    standalone_src = _load_mega_sound_lean_src(mega_lean_dir) + "\n\n" + body_without_import
    cert_sha = _mega_sha256(lean_cert_src)
    errors: List[str] = []
    try:
        pr = _mega_run_lean(["--stdin"], mega_lean_dir, input_text=standalone_src, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return MegaVerifyResult(
            passed=False,
            lean_verified=False,
            axioms_clean=False,
            axioms=(),
            emitted_sha256=cert.emitted_sha256,
            graph_fingerprint=cert.graph_fingerprint,
            cert_sha256=cert_sha,
            elapsed_ms=elapsed,
            errors=[f"Lean watchdog timeout after {timeout_s}s"],
            timed_out=True,
            infra_error=False,
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        is_to = "timed out" in str(exc).lower() or "timeout" in str(exc).lower()
        return MegaVerifyResult(
            passed=False,
            lean_verified=False,
            axioms_clean=False,
            axioms=(),
            emitted_sha256=cert.emitted_sha256,
            graph_fingerprint=cert.graph_fingerprint,
            cert_sha256=cert_sha,
            elapsed_ms=elapsed,
            errors=[f"Lean invocation failed: {exc}"],
            timed_out=is_to,
            infra_error=(not is_to),
        )

    elapsed = (time.perf_counter() - t0) * 1000.0
    lean_ok = pr.returncode == 0
    axioms: Tuple[str, ...] = ()
    axioms_clean = False
    if lean_ok:
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", pr.stdout or "")
        if m:
            raw_ax = [x.strip() for x in m.group(1).split(",") if x.strip()]
            axioms = tuple(raw_ax)
            axioms_clean = set(raw_ax).issubset(_MEGA_ALLOWED_AXIOMS)
            if not axioms_clean:
                errors.append(f"Disallowed axioms in mega_cert_sound: {raw_ax}")
        elif "does not depend on any axioms" in (pr.stdout or ""):
            axioms = ()
            axioms_clean = True
        else:
            errors.append("Could not parse `#print axioms mega_cert_sound` output")
    else:
        errors.append((pr.stderr or pr.stdout or "Lean rejected certificate").strip()[:600])

    return MegaVerifyResult(
        passed=(lean_ok and axioms_clean and len(errors) == 0),
        lean_verified=lean_ok,
        axioms_clean=axioms_clean,
        axioms=axioms,
        emitted_sha256=cert.emitted_sha256,
        graph_fingerprint=cert.graph_fingerprint,
        cert_sha256=cert_sha,
        elapsed_ms=elapsed,
        errors=errors,
        lean_stdout=pr.stdout or "",
        lean_stderr=pr.stderr or "",
    )


def _ensure_at_least_one_cross_cta_dep(cert: MegaCertSpec) -> None:
    """Ensure `cert` has at least one cross-CTA dep and matching valid counter."""
    if any(not bool(e.get("is_tile_local", False)) for e in cert.deps) and cert.counters:
        return
    if len(cert.tasks) < 2:
        return
    t0, t1 = cert.tasks[0], cert.tasks[1]
    cid = max((int(c["counter_id"]) for c in cert.counters), default=-1) + 1
    cert.deps.append(
        {
            "prod_task": int(t0["task_id"]),
            "cons_task": int(t1["task_id"]),
            "is_tile_local": False,
            "buf_id": 77,
            "version": 1,
            "counter_id": cid,
            "epoch": 1,
        }
    )
    cert.counters.append(
        {
            "counter_id": cid,
            "expected_count": 1,
            "epoch": 1,
            "has_release_fence": True,
            "has_acquire_wait": True,
        }
    )


def apply_mega_mutation(
    cert: MegaCertSpec,
    mutation_name: str,
    *,
    rng: Optional[random.Random] = None,
    variant: Optional[str] = None,
) -> Tuple[MegaCertSpec, bool, str]:
    """Apply a single adversarial (or no-op equivalence probe) mutation to `cert`.

    Returns `(mutated_cert, applied, description)`.
    """
    r = rng if rng is not None else random.Random(0)
    m = cert.clone()

    # Equivalence-preserving / self-canceling no-op probes
    if mutation_name == "noop_identity":
        return m, True, "noop_identity: unchanged certificate"

    if mutation_name == "noop_self_cancel_fence":
        if m.counters:
            orig_val = bool(m.counters[0]["has_release_fence"])
            m.counters[0]["has_release_fence"] = not orig_val
            m.counters[0]["has_release_fence"] = orig_val
        return m, True, "noop_self_cancel_fence: toggled and restored has_release_fence"

    if mutation_name == "noop_reorder_lists":
        m.tasks = list(reversed(m.tasks))
        m.deps = list(reversed(m.deps))
        m.accesses = list(reversed(m.accesses))
        return m, True, "noop_reorder_lists: reversed tasks/deps/accesses preserving canonical cert"

    if mutation_name not in MEGA_ADVERSARIAL_MUTATION_MAP:
        raise ValueError(f"Unknown MegaAdversarialMutation: {mutation_name!r}")

    spec = MEGA_ADVERSARIAL_MUTATION_MAP[mutation_name]
    chosen_var = variant if variant is not None else r.choice(spec.variants)

    if mutation_name == "missing_task":
        if not m.tasks:
            return m, False, "missing_task: empty tasks"
        if chosen_var == "drop_first":
            idx = 0
        elif chosen_var == "drop_middle":
            idx = len(m.tasks) // 2
        else:
            idx = len(m.tasks) - 1
        dropped = m.tasks.pop(idx)
        m.ranks_override = None
        m.hb_pairs_override = None
        return m, True, f"missing_task({chosen_var}): dropped task_id={dropped['task_id']} keeping expected={m.expected_task_count}"

    if mutation_name == "duplicate_task":
        if len(m.tasks) >= 2 and chosen_var != "append_duplicate":
            a = m.tasks[0]
            b = m.tasks[-1]
            for fld in ("layer_idx", "node_idx", "tile_x", "tile_y", "tile_z"):
                b[fld] = a[fld]
            return m, True, f"duplicate_task(overwrite_coord): copied coords of task {a['task_id']} onto task {b['task_id']}"
        if m.tasks:
            dup = copy.deepcopy(m.tasks[0])
            new_id = max(int(t["task_id"]) for t in m.tasks) + 1
            dup["task_id"] = new_id
            dup["worker_order"] = max(
                (int(t["worker_order"]) for t in m.tasks if int(t["worker_id"]) == int(dup["worker_id"])),
                default=-1,
            ) + 1
            m.tasks.append(dup)
            m.expected_task_count = len(m.tasks)
            if m.layer_spec is not None:
                m.layer_spec = None
            m.ranks_override = None
            m.hb_pairs_override = None
            return m, True, f"duplicate_task(append_duplicate): duplicated task 0 coords as task_id={new_id}"
        return m, False, "duplicate_task: no tasks"

    if mutation_name == "deadlock_worker_cycle":
        m.scheduling_mode = "static"
        _ensure_at_least_one_cross_cta_dep(m)
        if not m.deps:
            return m, False, "deadlock_worker_cycle: no deps"
        dep = m.deps[0]
        pu, cv = int(dep["prod_task"]), int(dep["cons_task"])
        tmap = {int(t["task_id"]): t for t in m.tasks}
        pt, ct = tmap.get(pu), tmap.get(cv)
        if pt is None or ct is None:
            return m, False, "deadlock_worker_cycle: missing dep endpoints"
        if chosen_var == "two_worker_cross_cycle" and len(m.tasks) >= 4 and int(m.envelope["num_ctas"]) >= 2:
            # Classic 2-CTA cross-worker circular wait:
            # Worker 0 executes [u1 (ord 0), u0 (ord 1)], Worker 1 executes [v1 (ord 0), v0 (ord 1)]
            # With deps u0 -> v1 and v0 -> u1 => u1 < u0 < v1 < v0 < u1 (strict 4-cycle!)
            t_u0, t_u1, t_v0, t_v1 = m.tasks[0], m.tasks[1], m.tasks[2], m.tasks[3]
            w0, w1 = 0, 1
            t_u1["worker_id"], t_u0["worker_id"] = w0, w0
            t_v1["worker_id"], t_v0["worker_id"] = w1, w1
            for wid, head_pair in ((w0, [t_u1, t_u0]), (w1, [t_v1, t_v0])):
                head_ids = {int(t["task_id"]) for t in head_pair}
                rest = [t for t in m.tasks if int(t["worker_id"]) == wid and int(t["task_id"]) not in head_ids]
                rest.sort(key=lambda t: int(t["worker_order"]))
                for new_ord, t in enumerate(head_pair + rest):
                    t["worker_order"] = new_ord
            base_cid = max((int(c["counter_id"]) for c in m.counters), default=-1) + 1
            for offset, (p_t, c_t) in enumerate(((t_u0, t_v1), (t_v0, t_u1))):
                cid = base_cid + offset
                m.deps.append(
                    {
                        "prod_task": int(p_t["task_id"]),
                        "cons_task": int(c_t["task_id"]),
                        "is_tile_local": False,
                        "buf_id": 200 + offset,
                        "version": 1,
                        "counter_id": cid,
                        "epoch": 1,
                    }
                )
                m.counters.append(
                    {
                        "counter_id": cid,
                        "expected_count": 1,
                        "epoch": 1,
                        "has_release_fence": True,
                        "has_acquire_wait": True,
                    }
                )
            m.ranks_override = None
            m.hb_pairs_override = None
            return (
                m,
                True,
                f"deadlock_worker_cycle(two_worker_cross_cycle): W0=[{t_u1['task_id']},{t_u0['task_id']}], W1=[{t_v1['task_id']},{t_v0['task_id']}]",
            )
        # Put both prod and cons on target_w with cons strictly BEFORE prod in worker_order -> cycle!
        target_w = int(pt["worker_id"])
        ct["worker_id"] = target_w
        # Re-index all tasks on target_w so worker_order is strictly unique and ct precedes pt
        on_w = [t for t in m.tasks if int(t["worker_id"]) == target_w and int(t["task_id"]) not in (pu, cv)]
        on_w.sort(key=lambda t: int(t["worker_order"]))
        ordered = [ct, pt] + on_w
        for new_ord, t in enumerate(ordered):
            t["worker_order"] = new_ord
        m.ranks_override = None
        m.hb_pairs_override = None
        return m, True, f"deadlock_worker_cycle(same_worker_invert): placed cons={cv} before prod={pu} on static worker {target_w}"

    if mutation_name == "deadlock_dep_cycle":
        _ensure_at_least_one_cross_cta_dep(m)
        if not m.deps:
            return m, False, "deadlock_dep_cycle: no deps"
        e0 = m.deps[0]
        pu, cv = int(e0["prod_task"]), int(e0["cons_task"])
        new_cid = max((int(c["counter_id"]) for c in m.counters), default=-1) + 1
        m.deps.append(
            {
                "prod_task": cv,
                "cons_task": pu,
                "is_tile_local": False,
                "buf_id": int(e0.get("buf_id", 1)) + 100,
                "version": int(e0.get("version", 1)) + 1,
                "counter_id": new_cid,
                "epoch": 1,
            }
        )
        m.counters.append(
            {
                "counter_id": new_cid,
                "expected_count": 1,
                "epoch": 1,
                "has_release_fence": True,
                "has_acquire_wait": True,
            }
        )
        m.ranks_override = None
        m.hb_pairs_override = None
        return m, True, f"deadlock_dep_cycle: injected back-edge {cv}->{pu} opposing {pu}->{cv}"

    if mutation_name == "residency_overcommit":
        m.scheduling_mode = "static"
        _ensure_at_least_one_cross_cta_dep(m)
        m.envelope["num_ctas"] = max(int(m.envelope["num_ctas"]), int(m.envelope["max_resident_ctas"]) + 4)
        m.envelope["max_resident_ctas"] = max(1, int(m.envelope["num_ctas"]) - 4)
        return (
            m,
            True,
            f"residency_overcommit: static num_ctas={m.envelope['num_ctas']} > max_resident_ctas={m.envelope['max_resident_ctas']}",
        )

    if mutation_name == "missing_release_fence":
        _ensure_at_least_one_cross_cta_dep(m)
        idx = r.randrange(len(m.counters))
        m.counters[idx]["has_release_fence"] = False
        if m.emitted_cuda_src is not None:
            # Keep emitted_sha256 consistent with modified CUDA source so release-fence check is tested cleanly
            m.emitted_cuda_src = m.emitted_cuda_src.replace("__threadfence();", "// stripped_release_fence")
            m.emitted_sha256 = _mega_sha256(m.emitted_cuda_src)
        return m, True, f"missing_release_fence: cleared has_release_fence on counter {m.counters[idx]['counter_id']}"

    if mutation_name == "missing_acquire_wait":
        _ensure_at_least_one_cross_cta_dep(m)
        idx = r.randrange(len(m.counters))
        m.counters[idx]["has_acquire_wait"] = False
        if m.emitted_cuda_src is not None:
            m.emitted_cuda_src = m.emitted_cuda_src.replace("atomicAdd(ctr, 0)", "(*ctr)")
            m.emitted_cuda_src = m.emitted_cuda_src.replace("bean_mega_wait_counter(", "bean_mega_noop_wait(")
            m.emitted_sha256 = _mega_sha256(m.emitted_cuda_src)
        return m, True, f"missing_acquire_wait: cleared has_acquire_wait on counter {m.counters[idx]['counter_id']}"

    if mutation_name == "wrong_counter_expected":
        _ensure_at_least_one_cross_cta_dep(m)
        idx = r.randrange(len(m.counters))
        old_exp = int(m.counters[idx]["expected_count"])
        if chosen_var == "minus_one" and old_exp > 1:
            new_exp = old_exp - 1
        else:
            new_exp = old_exp + 1
        m.counters[idx]["expected_count"] = new_exp
        return (
            m,
            True,
            f"wrong_counter_expected({chosen_var}): counter {m.counters[idx]['counter_id']} expected {old_exp} -> {new_exp}",
        )

    if mutation_name == "stale_counter_epoch":
        _ensure_at_least_one_cross_cta_dep(m)
        m.counter_reset_monotonic = False
        if chosen_var == "reused_epoch_conflict" and m.counters:
            dup_c = copy.deepcopy(m.counters[0])
            dup_c["expected_count"] = int(dup_c["expected_count"]) + 1
            m.counters.append(dup_c)
            return m, True, f"stale_counter_epoch(reused_epoch_conflict): duplicated (cid={dup_c['counter_id']}, ep={dup_c['epoch']}) & non-monotonic"
        return m, True, "stale_counter_epoch(non_monotonic): set counter_reset_monotonic=False"

    if mutation_name == "scratch_lifetime_overlap":
        _, all_hb, _ = _mega_compute_ranks_and_hb(len(m.tasks), m.deps, m.tasks, m.scheduling_mode)
        hb_set = set(all_hb)
        tids = [int(t["task_id"]) for t in m.tasks]
        pair: Optional[Tuple[int, int]] = None
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                u, v = tids[i], tids[j]
                if (u, v) not in hb_set and (v, u) not in hb_set:
                    pair = (u, v)
                    break
            if pair is not None:
                break
        if pair is None:
            # Ensure an unordered concurrent pair by putting tasks[0] and tasks[1] on different workers without dep
            if len(m.tasks) < 2:
                return m, False, "scratch_lifetime_overlap: need >= 2 tasks"
            u, v = int(m.tasks[0]["task_id"]), int(m.tasks[1]["task_id"])
            m.deps = [e for e in m.deps if not ({int(e["prod_task"]), int(e["cons_task"])} == {u, v})]
            m.tasks[1]["worker_id"] = (int(m.tasks[0]["worker_id"]) + 1) % max(2, int(m.envelope["num_ctas"]))
            pair = (u, v)
        u, v = pair
        phys_id = max((int(a["phys_buf_id"]) for a in m.accesses), default=100) + 50
        v_is_write = (chosen_var != "write_read_overlap")
        m.accesses.append(
            {
                "task_id": u,
                "phys_buf_id": phys_id,
                "is_write": True,
                "is_atomic": False,
                "byte_start": 0,
                "byte_end": 2048,
            }
        )
        m.accesses.append(
            {
                "task_id": v,
                "phys_buf_id": phys_id,
                "is_write": v_is_write,
                "is_atomic": False,
                "byte_start": 1024,
                "byte_end": 3072,
            }
        )
        return (
            m,
            True,
            f"scratch_lifetime_overlap({chosen_var}): aliased concurrent tasks ({u}, {v}) on phys_buf={phys_id} [0,2048)∩[1024,3072)",
        )

    if mutation_name == "envelope_spill_or_smem_violation":
        if chosen_var == "max_regs":
            m.envelope["actual_regs"] = int(m.envelope["max_regs"]) + 16
            return m, True, f"envelope_spill_or_smem_violation(max_regs): actual_regs={m.envelope['actual_regs']} > {m.envelope['max_regs']}"
        if chosen_var == "max_smem":
            m.envelope["actual_smem_bytes"] = int(m.envelope["max_smem_bytes"]) + 4096
            return m, True, f"envelope_spill_or_smem_violation(max_smem): actual_smem_bytes={m.envelope['actual_smem_bytes']} > {m.envelope['max_smem_bytes']}"
        m.envelope["zero_spill"] = True
        m.envelope["actual_spill_bytes"] = 32
        return m, True, "envelope_spill_or_smem_violation(spill): actual_spill_bytes=32 under zero_spill=True"

    if mutation_name == "tile_contract_violation":
        if not m.tile_certs:
            return m, False, "tile_contract_violation: empty tile_certs"
        if chosen_var == "tampered_emitted_sha256":
            if m.emitted_cuda_src is not None:
                m.emitted_sha256 = "deadbeef" + m.emitted_sha256[8:]
                return m, True, "tile_contract_violation(tampered_emitted_sha256): tampered emitted_sha256 vs CUDA source"
            m.emitted_sha256 = ""
            return m, True, "tile_contract_violation(tampered_emitted_sha256): cleared emitted_sha256"
        tc = m.tile_certs[0]
        if chosen_var == "raw_early_return":
            tc["early_returns_eliminated"] = False
            if m.emitted_cuda_src is not None:
                fn = str(tc["op_name"])
                fn = fn if fn.endswith("_tile") else f"{fn}_tile"
                m.emitted_cuda_src = m.emitted_cuda_src.replace(
                    f"void {fn}(float* out, const float* inp, unsigned char* smem_base) {{",
                    f"void {fn}(float* out, const float* inp, unsigned char* smem_base) {{\n  if (threadIdx.x == 0) return;",
                    1,
                )
                m.emitted_sha256 = _mega_sha256(m.emitted_cuda_src)
            return m, True, f"tile_contract_violation(raw_early_return): tile {tc['op_name']} early_returns_eliminated=False"
        if chosen_var == "unverified_strict_v1":
            tc["strict_v1_passed"] = False
            return m, True, f"tile_contract_violation(unverified_strict_v1): tile {tc['op_name']} strict_v1_passed=False"
        if chosen_var == "mismatched_block_threads":
            tc["block_threads"] = int(m.envelope["block_threads"]) * 2
            return m, True, f"tile_contract_violation(mismatched_block_threads): tile {tc['op_name']} block_threads={tc['block_threads']}"
        # Default: undrained_async
        tc["uses_async"] = True
        tc["async_drained_before_exit"] = False
        if m.emitted_cuda_src is not None:
            m.emitted_cuda_src = m.emitted_cuda_src.replace("bean_cp_async_wait<0>();", "// stripped_async_wait")
            m.emitted_sha256 = _mega_sha256(m.emitted_cuda_src)
        return m, True, f"tile_contract_violation(undrained_async): tile {tc['op_name']} uses_async=True, async_drained_before_exit=False"

    return m, False, f"unhandled mutation {mutation_name!r}"


def apply_mega_mutation_chain(
    cert: MegaCertSpec,
    mutations: Sequence[str],
    *,
    rng: Optional[random.Random] = None,
    variants: Optional[Sequence[Optional[str]]] = None,
) -> Tuple[MegaCertSpec, List[str], List[str]]:
    """Apply an ordered chain of adversarial megakernel mutations."""
    cur = cert.clone()
    applied: List[str] = []
    descs: List[str] = []
    for i, mname in enumerate(mutations):
        var = variants[i] if (variants is not None and i < len(variants)) else None
        cur, ok, desc = apply_mega_mutation(cur, mname, rng=rng, variant=var)
        if ok:
            applied.append(mname)
            descs.append(desc)
    return cur, applied, descs


@dataclass
class MegaMinimizedCounterexample:
    """Delta-minimized failing megakernel certificate bundle."""

    original_cert: MegaCertSpec
    minimized_cert: MegaCertSpec
    original_counts: Dict[str, int]
    minimized_counts: Dict[str, int]
    reduction_steps: int
    elapsed_ms: float
    reproduces: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_counts": dict(self.original_counts),
            "minimized_counts": dict(self.minimized_counts),
            "reduction_steps": self.reduction_steps,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "reproduces": self.reproduces,
            "minimized_cert": self.minimized_cert.to_dict(),
        }


def _megacert_counts(cert: MegaCertSpec) -> Dict[str, int]:
    return {
        "tasks": len(cert.tasks),
        "deps": len(cert.deps),
        "counters": len(cert.counters),
        "accesses": len(cert.accesses),
        "tile_certs": len(cert.tile_certs),
    }


def _recompute_counters_for_deps(
    deps: Sequence[Dict[str, Any]],
    counters: Sequence[Dict[str, Any]],
    *,
    preserve_mismatch: bool = False,
) -> List[Dict[str, Any]]:
    """Prune unreferenced counters and optionally refresh `expected_count` to match surviving deps."""
    used_keys = {
        (int(e["counter_id"]), int(e["epoch"]))
        for e in deps
        if not bool(e.get("is_tile_local", False))
    }
    out: List[Dict[str, Any]] = []
    for c in counters:
        key = (int(c["counter_id"]), int(c["epoch"]))
        if key not in used_keys:
            continue
        nc = copy.deepcopy(c)
        if not preserve_mismatch:
            prods = {
                int(e["prod_task"])
                for e in deps
                if (not bool(e.get("is_tile_local", False)))
                and int(e["counter_id"]) == key[0]
                and int(e["epoch"]) == key[1]
            }
            if prods:
                nc["expected_count"] = len(prods)
        out.append(nc)
    return out


def _project_cert_to_tasks(
    cert: MegaCertSpec,
    kept_tasks: Sequence[Dict[str, Any]],
    *,
    preserve_counter_mismatch: bool = False,
) -> MegaCertSpec:
    """Project `cert` onto a subset `kept_tasks`, remapping `task_id` to contiguous `0..k-1`."""
    c = cert.clone()
    delta_expected = int(cert.expected_task_count) - len(cert.tasks)
    kept_sorted = sorted(kept_tasks, key=lambda t: int(t["task_id"]))
    old_to_new: Dict[int, int] = {int(t["task_id"]): new_id for new_id, t in enumerate(kept_sorted)}

    new_tasks: List[Dict[str, Any]] = []
    for t in kept_sorted:
        nt = copy.deepcopy(t)
        nt["task_id"] = old_to_new[int(t["task_id"])]
        new_tasks.append(nt)

    new_deps: List[Dict[str, Any]] = []
    for e in c.deps:
        pu, cv = int(e["prod_task"]), int(e["cons_task"])
        if pu in old_to_new and cv in old_to_new:
            ne = copy.deepcopy(e)
            ne["prod_task"] = old_to_new[pu]
            ne["cons_task"] = old_to_new[cv]
            new_deps.append(ne)

    new_accesses: List[Dict[str, Any]] = []
    for a in c.accesses:
        tid = int(a["task_id"])
        if tid in old_to_new:
            na = copy.deepcopy(a)
            na["task_id"] = old_to_new[tid]
            new_accesses.append(na)

    new_counters = _recompute_counters_for_deps(
        new_deps, c.counters, preserve_mismatch=preserve_counter_mismatch
    )
    used_ops = {str(t["op_name"]) for t in new_tasks}
    new_tile_certs = [tc for tc in c.tile_certs if str(tc["op_name"]) in used_ops] or list(c.tile_certs[:1])

    c.tasks = new_tasks
    c.expected_task_count = max(1, len(new_tasks) + delta_expected)
    c.deps = new_deps
    c.counters = new_counters
    c.accesses = new_accesses
    c.tile_certs = new_tile_certs
    c.layer_spec = None
    c.ranks_override = None
    c.hb_pairs_override = None
    c.emitted_cuda_src = None
    return c


def minimize_mega_counterexample(
    cert: MegaCertSpec,
    reproduces_fn: Callable[[MegaCertSpec], bool],
    *,
    max_evals: int = 256,
) -> MegaMinimizedCounterexample:
    """Automatic Zeller delta-debugging minimiser for failing megakernel certificates.

    Shrinks `accesses`, `deps`, `counters`, `tasks` (with contiguous task-ID remapping),
    and `tile_certs` to a 1-minimal certificate that still satisfies `reproduces_fn`.
    """
    t0 = time.perf_counter()
    orig_counts = _megacert_counts(cert)
    evals = 0

    def _test(cand: MegaCertSpec) -> bool:
        nonlocal evals
        if evals >= max_evals:
            return False
        evals += 1
        try:
            return bool(reproduces_fn(cand))
        except Exception:
            return False

    best = cert.clone()
    if not _test(best):
        return MegaMinimizedCounterexample(
            original_cert=cert.clone(),
            minimized_cert=best,
            original_counts=orig_counts,
            minimized_counts=_megacert_counts(best),
            reduction_steps=evals,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            reproduces=False,
        )

    # Phase 0: Drop optional CUDA source & layer_spec if not needed for reproduction
    if best.emitted_cuda_src is not None:
        cand = best.clone()
        cand.emitted_cuda_src = None
        if _test(cand):
            best = cand
    if best.layer_spec is not None:
        cand = best.clone()
        cand.layer_spec = None
        if _test(cand):
            best = cand

    def _ddmin_accesses(cur: MegaCertSpec) -> MegaCertSpec:
        if not cur.accesses:
            return cur
        # Try emptying accesses completely first
        c0 = cur.clone()
        c0.accesses = []
        if _test(c0):
            return c0

        def _with_acc(sub: Sequence[int]) -> MegaCertSpec:
            nc = cur.clone()
            nc.accesses = [copy.deepcopy(cur.accesses[i]) for i in sub]
            return nc

        idxs = list(range(len(cur.accesses)))
        kept = _ddmin(idxs, lambda sub: _test(_with_acc(sub)))
        return _with_acc(kept)

    def _ddmin_deps(cur: MegaCertSpec) -> MegaCertSpec:
        if not cur.deps:
            return cur
        # Try dropping all deps + counters first
        c0 = cur.clone()
        c0.deps = []
        c0.counters = []
        c0.ranks_override = None
        c0.hb_pairs_override = None
        if _test(c0):
            return c0

        def _make_dep_cand(sub_idxs: Sequence[int], preserve_mismatch: bool) -> MegaCertSpec:
            nc = cur.clone()
            nc.deps = [copy.deepcopy(cur.deps[i]) for i in sub_idxs]
            nc.counters = _recompute_counters_for_deps(
                nc.deps, cur.counters, preserve_mismatch=preserve_mismatch
            )
            nc.ranks_override = None
            nc.hb_pairs_override = None
            return nc

        for preserve_mm in (False, True):
            idxs = list(range(len(cur.deps)))
            kept = _ddmin(idxs, lambda sub: _test(_make_dep_cand(sub, preserve_mm)))
            if len(kept) < len(cur.deps):
                cur = _make_dep_cand(kept, preserve_mm)
        return cur

    def _ddmin_tasks(cur: MegaCertSpec) -> MegaCertSpec:
        if len(cur.tasks) <= 1:
            return cur
        for preserve_mm in (False, True):
            idxs = list(range(len(cur.tasks)))

            def _try_tasks(sub_idxs: Sequence[int]) -> bool:
                if not sub_idxs:
                    return False
                cand = _project_cert_to_tasks(
                    cur,
                    [cur.tasks[i] for i in sub_idxs],
                    preserve_counter_mismatch=preserve_mm,
                )
                return _test(cand)

            kept = _ddmin(idxs, _try_tasks)
            if len(kept) < len(cur.tasks):
                cur = _project_cert_to_tasks(
                    cur,
                    [cur.tasks[i] for i in kept],
                    preserve_counter_mismatch=preserve_mm,
                )
        return cur

    def _ddmin_counters_and_tiles(cur: MegaCertSpec) -> MegaCertSpec:
        if cur.counters:
            c0 = cur.clone()
            c0.counters = []
            if _test(c0):
                cur = c0
            else:
                def _with_ctrs(sub: Sequence[int]) -> MegaCertSpec:
                    nc = cur.clone()
                    nc.counters = [copy.deepcopy(cur.counters[i]) for i in sub]
                    return nc

                idxs = list(range(len(cur.counters)))
                kept = _ddmin(idxs, lambda sub: _test(_with_ctrs(sub)))
                cur = _with_ctrs(kept)
        if len(cur.tile_certs) > 1:
            def _with_tiles(sub: Sequence[int]) -> MegaCertSpec:
                nc = cur.clone()
                nc.tile_certs = [copy.deepcopy(cur.tile_certs[i]) for i in sub]
                return nc

            idxs = list(range(len(cur.tile_certs)))
            kept = _ddmin(idxs, lambda sub: bool(sub) and _test(_with_tiles(sub)))
            cur = _with_tiles(kept)
        return cur

    # Two reduction passes to achieve clean fixpoint minimality across coupled tables
    for _ in range(2):
        before = _megacert_counts(best)
        best = _ddmin_accesses(best)
        best = _ddmin_deps(best)
        best = _ddmin_tasks(best)
        best = _ddmin_counters_and_tiles(best)
        if _megacert_counts(best) == before:
            break

    return MegaMinimizedCounterexample(
        original_cert=cert.clone(),
        minimized_cert=best,
        original_counts=orig_counts,
        minimized_counts=_megacert_counts(best),
        reduction_steps=evals,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        reproduces=True,
    )


@dataclass
class MegaFuzzCaseResult:
    """Outcome record for a single `MegaFuzzEngine` evaluation case."""

    case_id: int
    mutations: Tuple[str, ...]
    mutation_descriptions: Tuple[str, ...]
    outcome: str  # 'baseline_accepted' | 'baseline_rejected' | 'verified_rejected' | 'soundness_counterexample' | 'unknown_equivalence' | 'watchdog_timeout' | 'infra_error'
    validator_accepted: Optional[bool]
    structural_valid: bool
    structural_reasons: Tuple[str, ...]
    validator_error: str
    elapsed_ms: float
    used_lean: bool
    minimized_counterexample: Optional[MegaMinimizedCounterexample] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "mutations": list(self.mutations),
            "mutation_descriptions": list(self.mutation_descriptions),
            "outcome": self.outcome,
            "validator_accepted": self.validator_accepted,
            "structural_valid": self.structural_valid,
            "structural_reasons": list(self.structural_reasons),
            "validator_error": self.validator_error[:400],
            "elapsed_ms": round(self.elapsed_ms, 3),
            "used_lean": self.used_lean,
            "minimized_counterexample": (
                self.minimized_counterexample.to_dict()
                if self.minimized_counterexample is not None
                else None
            ),
        }


@dataclass
class MegaFuzzReport:
    """Structured report returned by `run_mega_fuzz_campaign`."""

    seed: int
    budget: int
    use_lean: bool
    total_cases: int
    baseline_accepted: int
    baseline_rejected: int
    verified_rejected: int
    soundness_counterexamples: int
    false_acceptances: int
    unknown_equivalence: int
    watchdog_timeouts: int
    infra_errors: int = 0
    kill_rate: float = 0.0
    elapsed_s: float = 0.0
    per_family_stats: Dict[str, Dict[str, int]] = field(default_factory=dict)
    counterexamples: List[Dict[str, Any]] = field(default_factory=list)
    case_records: List[Dict[str, Any]] = field(default_factory=list)
    disclaimer: str = EMPIRICAL_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "budget": self.budget,
            "use_lean": self.use_lean,
            "total_cases": self.total_cases,
            "baseline_accepted": self.baseline_accepted,
            "baseline_rejected": self.baseline_rejected,
            "verified_rejected": self.verified_rejected,
            "soundness_counterexamples": self.soundness_counterexamples,
            "false_acceptances": self.false_acceptances,
            "unknown_equivalence": self.unknown_equivalence,
            "watchdog_timeouts": self.watchdog_timeouts,
            "infra_errors": self.infra_errors,
            "kill_rate": round(self.kill_rate, 6),
            "elapsed_s": round(self.elapsed_s, 3),
            "per_family_stats": copy.deepcopy(self.per_family_stats),
            "counterexamples": copy.deepcopy(self.counterexamples),
            "case_records": copy.deepcopy(self.case_records),
            "disclaimer": self.disclaimer,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class MegaFuzzEngine:
    """Adversarial Megakernel Fuzzing Engine (`MegaFuzz`) for Bean v0.4.

    Generates random valid multi-stage & multi-layer megakernel certificates,
    applies single & composed mutations across all 12 adversarial families plus
    no-op equivalence probes, enforces per-case watchdog timeouts, distinguishes
    `verified_rejected` / `soundness_counterexample` / `unknown_equivalence` /
    `baseline_accepted`, and automatically delta-minimises any soundness
    counterexample via `minimize_mega_counterexample`.
    """

    def __init__(
        self,
        *,
        seed: int = 2026,
        timeout_s_per_case: float = 30.0,
        use_lean: bool = True,
        validator_fn: Optional[Callable[[MegaCertSpec], Tuple[bool, str]]] = None,
    ) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.timeout_s_per_case = float(timeout_s_per_case)
        self.use_lean = bool(use_lean)
        self._custom_validator = validator_fn

    def _run_validator_with_watchdog(
        self,
        cert: MegaCertSpec,
        timeout_s: float,
    ) -> Tuple[Optional[bool], str, bool, bool]:
        """Run active validator with strict per-case watchdog timeout.

        Returns `(accepted_or_none, error_msg, timed_out, infra_error)`.
        Distinguishes genuine semantic rejection (`(False, err, False, False)`) from
        timeouts (`(None, err, True, False)`) and validator/infrastructure exceptions
        (`(None, err, False, True)`).
        """
        if self._custom_validator is not None:
            ex = ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(self._custom_validator, cert)
            try:
                ok, err = fut.result(timeout=timeout_s)
                ex.shutdown(wait=False)
                return bool(ok), str(err), False, False
            except (TimeoutError, _FuturesTimeoutError, subprocess.TimeoutExpired):
                ex.shutdown(wait=False)
                return None, f"Watchdog timeout after {timeout_s}s", True, False
            except Exception as exc:
                ex.shutdown(wait=False)
                return None, f"Infrastructure / validator exception: {type(exc).__name__}: {exc}", False, True

        if self.use_lean:
            try:
                res = verify_mega_cert_lean(cert, timeout_s=timeout_s)
            except subprocess.TimeoutExpired as exc:
                return None, f"Lean watchdog timeout after {timeout_s}s: {exc}", True, False
            except Exception as exc:
                return None, f"Infrastructure exception: {type(exc).__name__}: {exc}", False, True

            err_joined = "; ".join(res.errors)
            err_low = err_joined.lower()
            timed_out = bool(getattr(res, "timed_out", False)) or (
                "watchdog timeout" in err_low or "timed out" in err_low
            )
            if timed_out:
                return None, err_joined, True, False
            infra_err = bool(getattr(res, "infra_error", False)) or (
                "lean invocation failed" in err_low
            )
            if infra_err:
                return None, err_joined, False, True
            return res.passed, err_joined, False, False

        try:
            ok, reasons = validate_mega_cert_structural(cert)
            return ok, "; ".join(reasons), False, False
        except Exception as exc:
            return None, f"Structural validator exception: {type(exc).__name__}: {exc}", False, True

    def evaluate_case(
        self,
        case_id: int,
        base_cert: MegaCertSpec,
        mutations: Sequence[str] = (),
        *,
        variants: Optional[Sequence[Optional[str]]] = None,
        case_seed: Optional[int] = None,
        timeout_s: Optional[float] = None,
        auto_minimize: bool = True,
    ) -> MegaFuzzCaseResult:
        """Apply `mutations` to `base_cert`, verify with watchdog, classify outcome,
        and auto-minimise any discovered soundness counterexample."""
        t0 = time.perf_counter()
        eff_timeout = float(timeout_s) if timeout_s is not None else self.timeout_s_per_case
        case_rng = random.Random(case_seed if case_seed is not None else (self.seed + case_id * 997))

        if mutations:
            mut_cert, applied, descs = apply_mega_mutation_chain(
                base_cert, mutations, rng=case_rng, variants=variants
            )
        else:
            mut_cert = base_cert.clone()
            applied = []
            descs = []

        canon_same = (mut_cert.canonical_fingerprint() == base_cert.canonical_fingerprint())
        struct_ok, struct_reasons = validate_mega_cert_structural(mut_cert)

        # No-op / self-canceling mutation producing a canonically identical cert ->
        # ALWAYS classify as "unknown_equivalence", NEVER as "soundness_counterexample"!
        if mutations and (not applied or canon_same):
            v_ok, v_err, timed_out, infra_err = self._run_validator_with_watchdog(mut_cert, eff_timeout)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if timed_out:
                outcome = "watchdog_timeout"
            elif infra_err:
                outcome = "infra_error"
            else:
                outcome = "unknown_equivalence"
            return MegaFuzzCaseResult(
                case_id=case_id,
                mutations=tuple(mutations),
                mutation_descriptions=tuple(descs),
                outcome=outcome,
                validator_accepted=v_ok,
                structural_valid=struct_ok,
                structural_reasons=tuple(struct_reasons),
                validator_error=v_err,
                elapsed_ms=elapsed_ms,
                used_lean=(self.use_lean and self._custom_validator is None),
            )

        v_ok, v_err, timed_out, infra_err = self._run_validator_with_watchdog(mut_cert, eff_timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        min_ce: Optional[MegaMinimizedCounterexample] = None
        if timed_out:
            outcome = "watchdog_timeout"
        elif infra_err:
            outcome = "infra_error"
        elif not mutations:
            outcome = "baseline_accepted" if v_ok else "baseline_rejected"
        else:
            if v_ok is False:
                outcome = "verified_rejected"
            elif not struct_ok:
                # Demonstrably invalid certificate falsely accepted -> SOUNDNESS COUNTEREXAMPLE!
                outcome = "soundness_counterexample"
                if auto_minimize:
                    def _repro(cand: MegaCertSpec) -> bool:
                        c_struct_ok, _ = validate_mega_cert_structural(cand)
                        if c_struct_ok:
                            return False
                        c_val_ok, _, c_to, c_inf = self._run_validator_with_watchdog(cand, eff_timeout)
                        return (not c_to) and (not c_inf) and (c_val_ok is True)

                    min_ce = minimize_mega_counterexample(mut_cert, _repro)
            else:
                # Mutated cert remained structurally valid (not demonstrably invalid):
                # classify as unknown_equivalence rather than false soundness counterexample!
                outcome = "unknown_equivalence"

        return MegaFuzzCaseResult(
            case_id=case_id,
            mutations=tuple(mutations),
            mutation_descriptions=tuple(descs),
            outcome=outcome,
            validator_accepted=v_ok,
            structural_valid=struct_ok,
            structural_reasons=tuple(struct_reasons),
            validator_error=v_err,
            elapsed_ms=elapsed_ms,
            used_lean=(self.use_lean and self._custom_validator is None),
            minimized_counterexample=min_ce,
        )

    def run_campaign(
        self,
        *,
        budget: int = 24,
        include_composed: bool = True,
        include_noop_probes: bool = True,
        include_cuda_src: bool = True,
        max_workers: Optional[int] = None,
    ) -> MegaFuzzReport:
        """Run a bounded adversarial megakernel fuzzing campaign covering baselines,
        all 12 mutation families, composed mutations, and no-op equivalence probes."""
        t0 = time.perf_counter()
        n_cases = max(1, int(budget))

        # Deterministically plan all cases upfront so parallel evaluation is 100% reproducible
        plan: List[Tuple[int, MegaCertSpec, Tuple[str, ...], int]] = []
        case_id = 0

        # 1. Baseline valid cert (case 0)
        base0 = generate_valid_mega_cert(self.rng, include_cuda_src=include_cuda_src)
        plan.append((case_id, base0, (), self.rng.randint(1, 10**9)))
        case_id += 1

        # 2. Optional no-op equivalence probe
        if include_noop_probes and case_id < n_cases:
            base_noop = generate_valid_mega_cert(self.rng, include_cuda_src=include_cuda_src)
            noop_op = self.rng.choice(MEGA_NOOP_EQUIVALENCE_MUTATIONS)
            plan.append((case_id, base_noop, (noop_op,), self.rng.randint(1, 10**9)))
            case_id += 1

        # 3. Guarantee coverage of all 12 adversarial mutation families
        for mname in MEGA_ADVERSARIAL_MUTATION_NAMES:
            if case_id >= n_cases:
                break
            b_cert = generate_valid_mega_cert(self.rng, include_cuda_src=include_cuda_src)
            plan.append((case_id, b_cert, (mname,), self.rng.randint(1, 10**9)))
            case_id += 1

        # 4. Remaining budget: mix of single mutations, composed 2-mutation chains, baselines, and no-op probes
        while case_id < n_cases:
            b_cert = generate_valid_mega_cert(self.rng, include_cuda_src=include_cuda_src)
            roll = self.rng.random()
            if roll < 0.12:
                muts: Tuple[str, ...] = ()
            elif include_noop_probes and roll < 0.22:
                muts = (self.rng.choice(MEGA_NOOP_EQUIVALENCE_MUTATIONS),)
            elif include_composed and roll < 0.55:
                m1, m2 = self.rng.sample(list(MEGA_ADVERSARIAL_MUTATION_NAMES), 2)
                muts = (m1, m2)
            else:
                muts = (self.rng.choice(MEGA_ADVERSARIAL_MUTATION_NAMES),)
            plan.append((case_id, b_cert, muts, self.rng.randint(1, 10**9)))
            case_id += 1

        def _eval_item(item: Tuple[int, MegaCertSpec, Tuple[str, ...], int]) -> MegaFuzzCaseResult:
            cid, b_cert, muts, c_seed = item
            return self.evaluate_case(
                cid,
                b_cert,
                muts,
                case_seed=c_seed,
                timeout_s=self.timeout_s_per_case,
            )

        workers = (
            max_workers
            if max_workers is not None
            else (default_parallel_workers(cap=8) if (self.use_lean and self._custom_validator is None) else 1)
        )
        if workers > 1 and len(plan) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(plan))) as pool:
                results = list(pool.map(_eval_item, plan))
        else:
            results = [_eval_item(item) for item in plan]

        # Aggregate structured statistics
        baseline_acc = 0
        baseline_rej = 0
        ver_rej = 0
        sound_ce = 0
        unk_eq = 0
        timeouts = 0
        infra_errs = 0
        per_family: Dict[str, Dict[str, int]] = {}
        counterexamples: List[Dict[str, Any]] = []

        for r in results:
            if r.outcome == "baseline_accepted":
                baseline_acc += 1
            elif r.outcome == "baseline_rejected":
                baseline_rej += 1
            elif r.outcome == "verified_rejected":
                ver_rej += 1
            elif r.outcome == "soundness_counterexample":
                sound_ce += 1
                counterexamples.append(
                    r.minimized_counterexample.to_dict()
                    if r.minimized_counterexample is not None
                    else r.to_dict()
                )
            elif r.outcome == "unknown_equivalence":
                unk_eq += 1
            elif r.outcome == "watchdog_timeout":
                timeouts += 1
            elif r.outcome == "infra_error":
                infra_errs += 1

            fams = r.mutations if r.mutations else ("baseline",)
            for fam in fams:
                st = per_family.setdefault(
                    fam,
                    {
                        "total": 0,
                        "verified_rejected": 0,
                        "soundness_counterexample": 0,
                        "unknown_equivalence": 0,
                        "baseline_accepted": 0,
                        "watchdog_timeout": 0,
                        "infra_error": 0,
                    },
                )
                st["total"] += 1
                if r.outcome in st:
                    st[r.outcome] += 1

        # ONLY genuine semantic rejections (`verified_rejected`) count in numerator;
        # timeouts and infrastructure errors NEVER inflate kill_rate!
        mut_timeouts = sum(1 for r in results if r.mutations and r.outcome == "watchdog_timeout")
        mut_infra = sum(1 for r in results if r.mutations and r.outcome == "infra_error")
        denom = ver_rej + sound_ce + mut_timeouts + mut_infra
        kill_rate = (ver_rej / float(denom)) if denom > 0 else 0.0
        elapsed_s = time.perf_counter() - t0

        return MegaFuzzReport(
            seed=self.seed,
            budget=n_cases,
            use_lean=(self.use_lean and self._custom_validator is None),
            total_cases=len(results),
            baseline_accepted=baseline_acc,
            baseline_rejected=baseline_rej,
            verified_rejected=ver_rej,
            soundness_counterexamples=sound_ce,
            false_acceptances=sound_ce,
            unknown_equivalence=unk_eq,
            watchdog_timeouts=timeouts,
            infra_errors=infra_errs,
            kill_rate=kill_rate,
            elapsed_s=elapsed_s,
            per_family_stats=per_family,
            counterexamples=counterexamples,
            case_records=[r.to_dict() for r in results],
            disclaimer=EMPIRICAL_DISCLAIMER,
        )


def run_real_cuda_mega_adversarial_suite(
    graph: Any,
    dims: Dict[str, int],
    envelope: Any,
    *,
    scheduling_mode: str = "static",
    num_ctas: int = 8,
    arch: str = "sm_86",
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    """Adversarial mutation suite operating directly on REAL emitted CUDA megakernels
    and certificates independently & jointly (P0-1 + P1-6).

    Covers:
      1. Baseline valid emitted CUDA -> MUST be accepted (`baseline_accepted`).
      2. Remove ALL dependency waits (with recomputed hashes) -> MUST be `verified_rejected`.
      3. Remove single consumer wait (with recomputed hashes) -> MUST be `verified_rejected`.
      4. Corrupt tile arithmetic to 0.0f (with recomputed hashes) -> MUST be `verified_rejected`.
      5. Corrupt tile coordinate `__tx -> 999999` (with recomputed hashes) -> MUST be `verified_rejected`.
      6. Stale layer epoch (`(layer + 1) -> (layer + 0)`, with recomputed hashes) -> MUST be `verified_rejected`.
      7. Drop GPU-scope release fence in signal helper -> MUST be `verified_rejected`.
      8. Joint cert mutation: delete all memory footprint records -> MUST be `verified_rejected`.
      9. Joint cert mutation: zero out tile `targetSha256` -> MUST be `verified_rejected`.
    """
    from bean_mega_emit import emit_mega_cuda
    from bean_mega_verify import (
        build_symbolic_mega_lean_cert,
        parse_emitted_mega_cuda,
        verify_mega_end_to_end_strict,
        verify_mega_lean_cert,
    )

    em = emit_mega_cuda(graph, dims, envelope=envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas, arch=arch)
    cu = em.cu_source

    outcomes: Dict[str, Dict[str, Any]] = {}

    def _classify_end_to_end(name: str, res: Any, expect_pass: bool) -> None:
        errs_low = " ".join(res.errors).lower()
        if "timeout" in errs_low or "timed out" in errs_low:
            oc = "watchdog_timeout"
        elif "invocation failed" in errs_low:
            oc = "infra_error"
        elif expect_pass:
            oc = "baseline_accepted" if res.passed else "baseline_rejected"
        else:
            oc = "verified_rejected" if (not res.passed) else "soundness_counterexample"
        outcomes[name] = {
            "outcome": oc,
            "passed": bool(res.passed),
            "lean_verified": bool(res.lean_verified),
            "errors": list(res.errors[:3]),
        }

    # 1. Baseline (full strict when nvcc is available; explicit partial_no_ptxas only on CPU-only hosts)
    import shutil as _shutil
    _has_nvcc = _shutil.which("nvcc") is not None
    base_res = verify_mega_end_to_end_strict(
        graph, cu, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
        arch=arch, run_ptxas=_has_nvcc, verify_tiles_strict_v1=True,
        allow_partial=(not _has_nvcc), timeout_s=timeout_s,
    )
    _classify_end_to_end("baseline", base_res, expect_pass=True)

    # 2. Remove ALL dependency waits (recomputed hashes handled automatically by verifier!)
    cu_no_waits = re.sub(r"__wait_cyc \+= bean_mega_wait_counter\([^;]+;", "", cu)
    if cu_no_waits != cu:
        r = verify_mega_end_to_end_strict(
            graph, cu_no_waits, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("remove_all_waits_rehash", r, expect_pass=False)

    # 3. Remove ONE consumer wait + recomputed hashes
    cu_one_wait = re.sub(r"__wait_cyc \+= bean_mega_wait_counter\([^;]+;", "", cu, count=1)
    if cu_one_wait != cu:
        r = verify_mega_end_to_end_strict(
            graph, cu_one_wait, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("remove_single_wait_rehash", r, expect_pass=False)

    # 3b. P0-3: Multiply consumer wait target by zero (`* 0`)
    m_wait_zero = re.search(r"(__wait_cyc \+= bean_mega_wait_counter\(__mega_counters,\s*\d+,\s*)([^;]+)(\);)", cu)
    if m_wait_zero is not None:
        cu_wait_zero = cu[: m_wait_zero.start()] + m_wait_zero.group(1) + f"(({m_wait_zero.group(2)}) * 0u)" + m_wait_zero.group(3) + cu[m_wait_zero.end() :]
        r = verify_mega_end_to_end_strict(
            graph, cu_wait_zero, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("multiply_wait_target_by_zero", r, expect_pass=False)

    # 3c. P0-3: Wrap producer tile invocation in `if (false) { ... }`
    k_pos = cu.find(f"{em.kernel_name}(")
    m_call = re.search(r"([ \t]+)([A-Za-z_]\w*_tile\([^;]+\);)", cu[k_pos:]) if k_pos >= 0 else None
    if m_call is not None and k_pos >= 0:
        abs_s = k_pos + m_call.start()
        abs_e = k_pos + m_call.end()
        cu_if_false = cu[:abs_s] + f"{m_call.group(1)}if (false) {{ {m_call.group(2)} }}" + cu[abs_e:]
        r = verify_mega_end_to_end_strict(
            graph, cu_if_false, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("wrap_producer_in_if_false", r, expect_pass=False)

        cu_if_0 = cu[:abs_s] + f"{m_call.group(1)}if (0) {m_call.group(2)}" + cu[abs_e:]
        r2 = verify_mega_end_to_end_strict(
            graph, cu_if_0, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("wrap_producer_in_unbraced_if_0", r2, expect_pass=False)

    # 3d. P0-3: Wrap signal counter in `if (false) { ... }`
    m_sig = re.search(r"([ \t]+)(bean_mega_signal_counter\(__mega_counters,\s*\d+\);)", cu[k_pos:]) if k_pos >= 0 else None
    if m_sig is not None and k_pos >= 0:
        abs_s = k_pos + m_sig.start()
        abs_e = k_pos + m_sig.end()
        cu_sig_false = cu[:abs_s] + f"{m_sig.group(1)}if (false) {{ {m_sig.group(2)} }}" + cu[abs_e:]
        r = verify_mega_end_to_end_strict(
            graph, cu_sig_false, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("wrap_signal_in_if_false", r, expect_pass=False)

    # 4. Corrupt arithmetic in first tile to 0.0f
    m_tile = re.search(r"__device__[^{;]*void\s+\w+_tile\s*\(", cu)
    if m_tile is not None:
        eq_i = cu.find("] = ", m_tile.end())
        semi_i = cu.find(";", eq_i) if eq_i >= 0 else -1
        if eq_i >= 0 and semi_i > eq_i:
            cu_zero = cu[: eq_i + 4] + "0.0f" + cu[semi_i:]
            r = verify_mega_end_to_end_strict(
                graph, cu_zero, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
                arch=arch, run_ptxas=False, verify_tiles_strict_v1=True, allow_partial=True, timeout_s=timeout_s,
            )
            _classify_end_to_end("corrupt_tile_arithmetic_zero", r, expect_pass=False)

    # 5. Corrupt tile coord __tx -> 999999
    if "__tx, __ty, __tz, __bean_mega_smem" in cu:
        cu_coord = cu.replace("__tx, __ty, __tz, __bean_mega_smem", "999999, __ty, __tz, __bean_mega_smem", 1)
        r = verify_mega_end_to_end_strict(
            graph, cu_coord, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("corrupt_tile_coord_999999", r, expect_pass=False)

    # 6. Stale layer epoch `(layer + 1)` -> `(layer + 0)`
    if "(layer + 1)" in cu:
        cu_stale = cu.replace("(layer + 1)", "(layer + 0)", 1)
        r = verify_mega_end_to_end_strict(
            graph, cu_stale, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("stale_layer_epoch", r, expect_pass=False)

    # 7. Drop release fence in signal helper
    cu_no_fence = cu.replace("red.release.gpu.global.add.u32", "red.relaxed.gpu.global.add.u32").replace("__threadfence();", "")
    if cu_no_fence != cu:
        r = verify_mega_end_to_end_strict(
            graph, cu_no_fence, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
            arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
        )
        _classify_end_to_end("drop_release_fence", r, expect_pass=False)

    # 7b. P1-9: SMEM handoff adversarial mutations (drop post-tile __syncthreads() & overflow SMEM offset)
    if "__smem_" in cu and "__bean_mega_smem +" in cu:
        m_sm_sync = re.search(r"([A-Za-z_]\w*__smem_\w*_tile\([^;]+\);\s*\n\s*)(__syncthreads\(\);)", cu)
        if m_sm_sync is not None:
            cu_no_sm_bar = cu[: m_sm_sync.start(2)] + "/* smem barrier removed */" + cu[m_sm_sync.end(2) :]
            r = verify_mega_end_to_end_strict(
                graph, cu_no_sm_bar, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
                arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
            )
            _classify_end_to_end("p1_9_drop_smem_handoff_barrier", r, expect_pass=False)
        cu_sm_ovf = re.sub(r"(__bean_mega_smem\s*\+\s*)(\d+)", r"\g<1>999999", cu, count=1)
        if cu_sm_ovf != cu:
            r = verify_mega_end_to_end_strict(
                graph, cu_sm_ovf, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
                arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
            )
            _classify_end_to_end("p1_9_overflow_smem_offset", r, expect_pass=False)

    # 7c. P1-10: Ready-queue & work-steal adversarial mutations
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        # Drop __threadfence() before atomicAdd(&__bean_grp_done_tiles[...])
        cu_rq_nofence = re.sub(
            r"__threadfence\(\);\s*\n(\s*unsigned int __done_t = atomicAdd\(&__bean_grp_done_tiles)",
            r"/* fence dropped */\n\1",
            cu,
            count=1,
        )
        if cu_rq_nofence != cu:
            r = verify_mega_end_to_end_strict(
                graph, cu_rq_nofence, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
                arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
            )
            _classify_end_to_end("p1_10_drop_rq_release_fence", r, expect_pass=False)
        # Drop a grp_done_deps successor publication
        cu_rq_nodep = re.sub(
            r"if\s*\(atomicAdd\(&__bean_grp_done_deps\[\d+\],\s*1u\)\s*\+\s*1u\s*==\s*\(unsigned int\)__rg_init_indeg\[\d+\]\)\s*\{[^}]*\}",
            "/* dep publish dropped */",
            cu,
            count=1,
        )
        if cu_rq_nodep != cu:
            r = verify_mega_end_to_end_strict(
                graph, cu_rq_nodep, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
                arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
            )
            _classify_end_to_end("p1_10_drop_grp_done_deps_publish", r, expect_pass=False)
        # Corrupt __rg_q_cap to 0
        cu_rq_cap0 = re.sub(r"(const int __rg_q_cap = )\d+;", r"\g<1>0;", cu, count=1)
        if cu_rq_cap0 != cu:
            r = verify_mega_end_to_end_strict(
                graph, cu_rq_cap0, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
                arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
            )
            _classify_end_to_end("p1_10_corrupt_q_cap_zero", r, expect_pass=False)
        # Break work_steal victim claim
        if scheduling_mode == "work_steal":
            cu_ws_broken = cu.replace("bean_mega_ws_steal_victim(", "/* broken_victim */(-1); // bean_mega_ws_steal_victim_disabled(", 1)
            if cu_ws_broken != cu:
                r = verify_mega_end_to_end_strict(
                    graph, cu_ws_broken, dims, envelope, scheduling_mode=scheduling_mode, num_ctas=num_ctas,
                    arch=arch, run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True, timeout_s=timeout_s,
                )
                _classify_end_to_end("p1_10_break_work_steal_victim_claim", r, expect_pass=False)

    # 8 & 9. Joint certificate mutations (omitted footprints & zeroed tile target hash)
    from bean_mega_emit import _resolve_node_grid_exprs
    resolved_grids = _resolve_node_grid_exprs(graph, em.tile_modules)
    parsed = parse_emitted_mega_cuda(cu, graph, em.tile_modules, resolved_grids, scheduling_mode=scheduling_mode)
    env_d = {
        "block_threads": int(envelope.block_threads),
        "max_regs": int(envelope.max_regs),
        "max_smem_bytes": int(envelope.max_smem_bytes),
        "num_ctas": int(num_ctas),
        "max_resident_ctas": max(int(num_ctas), 32),
        "zero_spill": True,
        "actual_regs": 64,
        "actual_spill_bytes": 0,
        "actual_smem_bytes": int(em.required_smem_bytes),
    }
    good_tiles = [
        {
            "op_name": op,
            "spec_hash": _mega_sha256(op)[:16],
            "kir_fingerprint": em.tile_kir_fingerprints[op],
            "target_sha256": _mega_sha256(em.tile_sources[op]),
            "block_threads": int(c["block_threads"]),
            "smem_bytes": int(c["smem_bytes"]),
            "smem_align": int(c["smem_align"]),
            "uses_async": bool(c["uses_async"]),
            "async_drained_before_exit": bool(c["async_drained_before_exit"]),
            "early_returns_eliminated": bool(c["early_returns_eliminated"]),
            "uniform_collectives": bool(c["uniform_collectives"]),
            "strict_v1_passed": True,
        }
        for op, c in sorted(em.tile_contracts.items())
    ]

    cert_no_fp = build_symbolic_mega_lean_cert(
        graph_fingerprint=em.graph_fingerprint,
        emitted_sha256=em.cu_sha256,
        scheduling_mode=scheduling_mode,
        envelope=env_d,
        tile_certs=good_tiles,
        sym_stages=em.sym_stages,
        sym_edges=em.sym_edges,
        sym_counters=em.sym_counters,
        sym_footprints=[],  # OMITTED ACCESSES!
        parsed_stages=parsed.parsed_stages,
        emitted_has_release_fence=parsed.has_release_fence,
        emitted_has_acquire_wait=parsed.has_acquire_wait,
        sym_layer_spec=em.sym_layer_spec,
        layer_loop_parsed=parsed.layer_loop_parsed,
    )
    r_nofp = verify_mega_lean_cert(cert_no_fp, graph_fingerprint=em.graph_fingerprint, emitted_sha256=em.cu_sha256, timeout_s=timeout_s)
    _classify_end_to_end("joint_cert_omitted_footprints", r_nofp, expect_pass=False)

    zero_tiles = copy.deepcopy(good_tiles)
    zero_tiles[0]["target_sha256"] = "0" * 64
    cert_zero_hash = build_symbolic_mega_lean_cert(
        graph_fingerprint=em.graph_fingerprint,
        emitted_sha256=em.cu_sha256,
        scheduling_mode=scheduling_mode,
        envelope=env_d,
        tile_certs=zero_tiles,  # ZEROED TARGET HASH!
        sym_stages=em.sym_stages,
        sym_edges=em.sym_edges,
        sym_counters=em.sym_counters,
        sym_footprints=em.sym_footprints,
        parsed_stages=parsed.parsed_stages,
        emitted_has_release_fence=parsed.has_release_fence,
        emitted_has_acquire_wait=parsed.has_acquire_wait,
        sym_layer_spec=em.sym_layer_spec,
        layer_loop_parsed=parsed.layer_loop_parsed,
    )
    r_zh = verify_mega_lean_cert(cert_zero_hash, graph_fingerprint=em.graph_fingerprint, emitted_sha256=em.cu_sha256, timeout_s=timeout_s)
    _classify_end_to_end("joint_cert_zeroed_tile_hash", r_zh, expect_pass=False)

    mut_entries = [v for k, v in outcomes.items() if k != "baseline"]
    kills = sum(1 for v in mut_entries if v["outcome"] == "verified_rejected")
    sound_ces = sum(1 for v in mut_entries if v["outcome"] == "soundness_counterexample")
    timeouts = sum(1 for v in mut_entries if v["outcome"] == "watchdog_timeout")
    infras = sum(1 for v in mut_entries if v["outcome"] == "infra_error")
    denom = len(mut_entries)
    return {
        "baseline_accepted": outcomes.get("baseline", {}).get("outcome") == "baseline_accepted",
        "total_mutations": denom,
        "verified_rejected": kills,
        "soundness_counterexamples": sound_ces,
        "watchdog_timeouts": timeouts,
        "infra_errors": infras,
        "kill_rate": (kills / float(denom)) if denom > 0 else 0.0,
        "outcomes": outcomes,
    }


def run_mega_fuzz_campaign(
    seed: int = 2026,
    budget: int = 24,
    timeout_s_per_case: float = 30.0,
    use_lean: bool = True,
    *,
    include_composed: bool = True,
    include_noop_probes: bool = True,
    include_cuda_src: bool = True,
    validator_fn: Optional[Callable[[MegaCertSpec], Tuple[bool, str]]] = None,
    max_workers: Optional[int] = None,
) -> MegaFuzzReport:
    """Top-level entrypoint for Bean v0.4 Adversarial Megakernel Fuzzing (`MegaFuzz`)."""
    engine = MegaFuzzEngine(
        seed=seed,
        timeout_s_per_case=timeout_s_per_case,
        use_lean=use_lean,
        validator_fn=validator_fn,
    )
    return engine.run_campaign(
        budget=budget,
        include_composed=include_composed,
        include_noop_probes=include_noop_probes,
        include_cuda_src=include_cuda_src,
        max_workers=max_workers,
    )


if __name__ == "__main__":
    rep = BeanFuzzEngine(seed=42).run_campaign(mode="ci", budget=10, strict_budget=4)
    print(json.dumps(rep.to_dict()["metrics"], indent=2))
    print(rep.disclaimer)
