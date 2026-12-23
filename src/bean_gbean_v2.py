"""Bean `.gbean` v2 Universal Evolutionary ISA & Evolvable Genome-Local ISA Dictionary.

Provides a backward-compatible `.gbean` v2 representation capable of expressing the ENTIRE
supported `.bean` language and general ML/algorithmic kernels (Liger-style kernels,
FlashAttention, FlexAttention, sparse FFNs, recurrent/scan architectures, and bounded
meta-optimisers) while keeping hardware scheduling strictly separate from mathematical semantics.

Core Architectural Guarantees:
  1. **100% Total Deterministic Byte Decoding**: Every finite byte sequence `genes: List[int]`
     (empty, truncated, mutated, or completely random `0..255`) deterministically decodes into
     a well-typed, dimension-safe, terminating `BeanProgram` that passes `typecheck_program()`.
  2. **Evolvable Genome-Local ISA Dictionary with Stable Local IDs**:
     - Each dictionary entry binds an immutable `local_id` (`0..255`) to a canonical universal
       opcode `op_name`, an independently mutable `active: bool` flag, and a configurable
       proposal probability `weight: float`.
     - Decoding looks up `isa_dict.entries.get(raw_local_id)` directly (NEVER `b % len(dict)`).
     - Fixed-width 6-byte instruction words `[local_id, subop, dst, a, b, c]` + fixed-slot
       typed register banks guarantee that adding, removing, or deactivating ANY dictionary
       entry NEVER shifts byte offsets, register indices, or silently reinterprets any other
       instruction in the genome!
     - Inactive or unmapped `local_id` words decode as preserved neutral `NOP`s, retaining
       neutral genetic material intact across mutations.
  3. **Type-Compatible Hierarchical Decoding**: Active opcodes whose exact preconditions are
     unavailable in the current lexical/type context deterministically fall back within their
     type-compatible category (or neutral `NOP`) using ONLY local instruction bytes — never
     depending on dictionary cardinality.
  4. **Lossless `.bean` -> `.gbean` v2 Encoding**: `encode_bean_to_gbean_v2(prog)` compiles ANY
     valid `.bean` program into a compact v2 genome with a minimal active genome-local
     dictionary that round-trips semantically identically (`err < 1e-12` / exact AST semantics).
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import random
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

from bean_ast import (
    AbsentExpr, AssumeClause, BeanCompileError, BeanProgram, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr,
    ContractExpr, ContractSp24Expr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr, OracleDecl,
    OuterExpr, Param, ParStmt, PermuteExpr, PopOpExpr, RandExpr, SafeIdxExpr, ScanFoldExpr, SliceRange,
    SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr, UnaryOp, VarRef, WhileTileStmt,
    _is_k_gather_slice,
)

# ============================================================================
# 1. Universal ISA v2 Catalog & Constants
# ============================================================================

V2_WORD_BYTES = 6

DEFAULT_V2_F_CONSTS: Tuple[float, ...] = (
    0.0, 1.0, -1.0, 0.5, 2.0, -0.5, 0.25, 0.1,
    0.79788456, 0.044715, 0.70710678, 1e-5, -1e30, 10.0, 0.01, -2.0,
)
DEFAULT_V2_I_CONSTS: Tuple[int, ...] = (
    0, 1, 2, -1, 4, 8, 16, 32,
)

FLOAT_DTYPES = ("f32", "f16", "bf16", "f8e4m3", "f8e5m2")
CONTRACT_DTYPES_V2 = ("f32", "f16", "bf16", "f8e4m3", "f8e5m2", "i8")
LOW_PREC_DTYPES_V2 = ("f8e4m3", "f8e5m2", "i8", "u8", "i4x2", "f4e2m1x2")

CMP_OPS: Tuple[str, ...] = ("<", "<=", ">", ">=", "==", "!=")
POP_OPS: Tuple[str, ...] = ("argmin", "argmax", "reduce_min", "reduce_max", "reduce_mean", "reduce_sum", "rank_of")
SORT_OPS: Tuple[str, ...] = ("sort_asc", "sort_desc", "argsort_asc", "argsort_desc")
VEC_BINOPS: Tuple[str, ...] = ("+", "-", "*", "/", "max", "min")
VEC_UNOPS: Tuple[str, ...] = ("-", "exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid", "softplus", "abs", "erf", "sin", "cos")
VEC_EXT_BINOPS: Tuple[str, ...] = ("+", "-", "*", "/", "max", "min", "pow", "quant_i8", "straight_through")
VEC_EXT_UNOPS: Tuple[str, ...] = (
    "log1p", "expm1", "logsigmoid", "floor", "ceil", "round", "trunc",
    "f32", "f16", "bf16", "stop_grad",
)
SAFE_IDX_OPS: Tuple[str, ...] = ("clamp_idx", "wrap_idx")
_CV_CAST_OPS: Tuple[str, ...] = ("f8e4m3", "f8e5m2", "i8", "bf16", "f16")
_CV_BLK_SIZES: Tuple[int, ...] = (16, 32, 64, 128)
_CV_LIN_OPS: Tuple[str, ...] = ("+", "-", "*")

SCALAR_MONOIDS: Tuple[str, ...] = ("Sum", "Max", "Min", "OnlineLSE", "Welford", "ArgMin", "ArgMax", "Entropy")

# Monoid family subop tags for `enter_tile_fold` / `enter_scan_fold`
MON_SUM = 0
MON_MAX = 1
MON_MIN = 2
MON_ONLINE_LSE = 3
MON_WELFORD = 4
MON_ARGMIN = 5
MON_ARGMAX = 6
MON_ENTROPY = 7
MON_ONLINE_SOFTMAX = 8
MON_SUM_VEC = 9
MON_TOPK = 10
MON_PRODUCT2 = 11
MON_PRODUCT3 = 12


@dataclass(frozen=True)
class ISAOpSpec:
    name: str
    category: str
    default_id: int
    default_weight: float = 1.0
    optional_family: Optional[str] = None


# Canonical Universal ISA v2 catalog (68 composable, kernel-agnostic primitives)
_ISA_SPECS_LIST: Tuple[ISAOpSpec, ...] = (
    # Control flow & scoping
    ISAOpSpec("enter_par",        "control",         0,  1.2),
    ISAOpSpec("enter_for",        "control",         1,  0.8),
    ISAOpSpec("enter_if",         "control",         2,  0.7),
    ISAOpSpec("else_branch",      "control",         3,  0.5),
    ISAOpSpec("end_block",        "control",         4,  1.4),
    # Reductions & scans
    ISAOpSpec("enter_tile_fold",  "monoid_fold",     5,  1.2),
    ISAOpSpec("enter_scan_fold",  "monoid_fold",     6,  0.6),
    ISAOpSpec("fold_yield",       "monoid_fold",     7,  1.3),
    # Scalar arithmetic
    ISAOpSpec("add_f",            "scalar_arith",    8,  1.5),
    ISAOpSpec("sub_f",            "scalar_arith",    9,  1.4),
    ISAOpSpec("mul_f",            "scalar_arith",    10, 1.6),
    ISAOpSpec("div_f",            "scalar_arith",    11, 1.2),
    ISAOpSpec("max_f",            "scalar_arith",    12, 0.9),
    ISAOpSpec("min_f",            "scalar_arith",    13, 0.9),
    ISAOpSpec("pow_f",            "scalar_arith",    14, 0.6),
    ISAOpSpec("clamp_f",          "scalar_arith",    15, 0.7),
    ISAOpSpec("neg_f",            "scalar_arith",    16, 1.1),
    ISAOpSpec("abs_f",            "scalar_arith",    17, 0.8),
    ISAOpSpec("const_f",          "scalar_arith",    18, 1.2),
    # Stable nonlinearities & rounding
    ISAOpSpec("exp_f",            "nonlinear",       19, 1.2),
    ISAOpSpec("log_f",            "nonlinear",       20, 1.0),
    ISAOpSpec("log1p_f",          "nonlinear",       21, 0.7),
    ISAOpSpec("expm1_f",          "nonlinear",       22, 0.7),
    ISAOpSpec("sqrt_f",           "nonlinear",       23, 0.9),
    ISAOpSpec("rsqrt_f",          "nonlinear",       24, 1.1),
    ISAOpSpec("tanh_f",           "nonlinear",       25, 0.9),
    ISAOpSpec("sigmoid_f",        "nonlinear",       26, 1.0),
    ISAOpSpec("softplus_f",       "nonlinear",       27, 0.7),
    ISAOpSpec("logsigmoid_f",     "nonlinear",       28, 0.7),
    ISAOpSpec("erf_f",            "nonlinear",       29, 0.8),
    ISAOpSpec("sin_f",            "nonlinear",       30, 0.6),
    ISAOpSpec("cos_f",            "nonlinear",       31, 0.6),
    ISAOpSpec("floor_f",          "nonlinear",       32, 0.5),
    ISAOpSpec("ceil_f",           "nonlinear",       33, 0.5),
    ISAOpSpec("round_f",          "nonlinear",       34, 0.5),
    ISAOpSpec("trunc_f",          "nonlinear",       35, 0.5),
    # Precision conversions, quantisation & gradient primitives
    ISAOpSpec("cast_f32",         "precision_quant", 36, 1.0),
    ISAOpSpec("cast_f16",         "precision_quant", 37, 0.6),
    ISAOpSpec("cast_bf16",        "precision_quant", 38, 0.6),
    ISAOpSpec("cast_i32",         "precision_quant", 39, 0.7),
    ISAOpSpec("quant_i8",         "precision_quant", 40, 0.6),
    ISAOpSpec("stop_grad",        "precision_quant", 41, 0.5),
    ISAOpSpec("straight_through", "precision_quant", 42, 0.5),
    # Integer arithmetic & bitwise ops
    ISAOpSpec("add_i",            "int_bitwise",     43, 0.8),
    ISAOpSpec("sub_i",            "int_bitwise",     44, 0.8),
    ISAOpSpec("mul_i",            "int_bitwise",     45, 0.7),
    ISAOpSpec("floordiv_i",       "int_bitwise",     46, 0.8),
    ISAOpSpec("mod_i",            "int_bitwise",     47, 0.8),
    ISAOpSpec("bit_and",          "int_bitwise",     48, 0.4),
    ISAOpSpec("bit_or",           "int_bitwise",     49, 0.4),
    ISAOpSpec("bit_xor",          "int_bitwise",     50, 0.4),
    ISAOpSpec("bit_not",          "int_bitwise",     51, 0.4),
    ISAOpSpec("shl",              "int_bitwise",     52, 0.4),
    ISAOpSpec("shr",              "int_bitwise",     53, 0.4),
    ISAOpSpec("const_i",          "int_bitwise",     54, 0.8),
    # Comparisons, finite checks & Boolean logic
    ISAOpSpec("cmp_f",            "bool_cmp",        55, 0.9),
    ISAOpSpec("cmp_i",            "bool_cmp",        56, 1.0),
    ISAOpSpec("isfinite_f",       "bool_cmp",        57, 0.5),
    ISAOpSpec("isnan_f",          "bool_cmp",        58, 0.4),
    ISAOpSpec("isinf_f",          "bool_cmp",        59, 0.4),
    ISAOpSpec("logic_and",        "bool_cmp",        60, 0.7),
    ISAOpSpec("logic_or",         "bool_cmp",        61, 0.7),
    ISAOpSpec("logic_not",        "bool_cmp",        62, 0.6),
    # Select / mask / absent
    ISAOpSpec("mask_f",           "select_mask",     63, 1.1),
    ISAOpSpec("mask_i",           "select_mask",     64, 0.6),
    ISAOpSpec("mask_vec",         "select_mask",     65, 0.6),
    ISAOpSpec("mask_absent",      "select_mask",     66, 0.8),
    ISAOpSpec("absent_val",       "select_mask",     67, 0.5),
    # Tensor loads, safe indexing, gather, views
    ISAOpSpec("load_tensor",      "tensor_idx",      68, 1.6),
    ISAOpSpec("load_slice",       "tensor_idx",      69, 1.0),
    ISAOpSpec("gather_tensor",    "tensor_idx",      70, 0.8),
    ISAOpSpec("safe_idx",         "tensor_idx",      71, 0.9),
    ISAOpSpec("permute_view",     "tensor_idx",      72, 0.5),
    # Contractions, vector/matrix ops & sorting
    ISAOpSpec("contract",         "vector_tensor",   73, 1.4),
    ISAOpSpec("vec_binop",        "vector_tensor",   74, 0.8),
    ISAOpSpec("vec_unop",         "vector_tensor",   75, 0.7),
    ISAOpSpec("vec_scale",        "vector_tensor",   76, 0.9),
    ISAOpSpec("vec_index",        "vector_tensor",   77, 1.1),
    ISAOpSpec("outer_prod",       "vector_tensor",   78, 0.5),
    ISAOpSpec("mat_index",        "vector_tensor",   79, 0.5),
    ISAOpSpec("sort_vec",         "vector_tensor",   80, 0.5),
    # Stores & scatter
    ISAOpSpec("store_out",        "state_store",     81, 1.5),
    ISAOpSpec("scatter_state",    "state_store",     82, 0.8),
    ISAOpSpec("scatter_add_out",  "state_store",     83, 0.8),
    # Randomness, population ops & external oracles
    ISAOpSpec("rand_u01",         "rand_pop_oracle", 84, 0.5),
    ISAOpSpec("rand_norm",        "rand_pop_oracle", 85, 0.5),
    ISAOpSpec("rand_idx",         "rand_pop_oracle", 86, 0.5),
    ISAOpSpec("pop_op",           "rand_pop_oracle", 87, 0.6),
    ISAOpSpec("oracle_eval",      "rand_pop_oracle", 88, 0.6),
    # Explicit fold lift helper (for lossless encoding of `let lse_v = lift_lse(z)`)
    ISAOpSpec("lift_lse",         "monoid_fold",     89, 0.8),
    # Full vector-scalar broadcasting (both operand orders), extended vector ops & vector clamp
    ISAOpSpec("vec_scalar_op",    "vector_tensor",   90, 0.7),
    ISAOpSpec("vec_binop_ext",    "vector_tensor",   91, 0.5),
    ISAOpSpec("vec_unop_ext",     "vector_tensor",   92, 0.5),
    ISAOpSpec("vec_clamp",        "vector_tensor",   93, 0.5),
    # Lazy-expression scope delimiters for exact mask / && / || short-circuit semantics
    ISAOpSpec("lazy_expr",        "control_flow",    94, 0.4),
    # Optional v0.3 low-precision & packed quantisation family (opted-in via `low_prec_ext` or auto-encoded)
    ISAOpSpec("cast_f8e4m3",      "low_prec_ext",    95, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("cast_f8e5m2",      "low_prec_ext",    96, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("cast_i8",          "low_prec_ext",    97, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("cast_u8",          "low_prec_ext",    98, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("e8m0_scale",       "low_prec_ext",    99, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("unpack_i4_lo",     "low_prec_ext",   100, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("unpack_i4_hi",     "low_prec_ext",   101, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("dequant",          "low_prec_ext",   102, 0.6, optional_family="low_prec_ext"),
    ISAOpSpec("quant_f8e4m3",     "low_prec_ext",   103, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("quant_f8e5m2",     "low_prec_ext",   104, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("pack_i4x2",        "low_prec_ext",   105, 0.5, optional_family="low_prec_ext"),
    # Optional v0.5 FP4 (OCP MXFP4 / NVFP4 E2M1) builtins at tail global IDs (zero legacy ID drift!)
    ISAOpSpec("unpack_f4_lo",     "low_prec_ext",   106, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("unpack_f4_hi",     "low_prec_ext",   107, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("pack_f4e2m1x2",    "low_prec_ext",   108, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("quant_f4e2m1",     "low_prec_ext",   109, 0.5, optional_family="low_prec_ext"),
    ISAOpSpec("dequant_mxfp4",    "low_prec_ext",   110, 0.6, optional_family="low_prec_ext"),
    ISAOpSpec("dequant_nvfp4",    "low_prec_ext",   111, 0.6, optional_family="low_prec_ext"),
    ISAOpSpec("cast_f4e2m1",      "low_prec_ext",   112, 0.5, optional_family="low_prec_ext"),
    # Optional Bitter-Lesson machine atoms family at tail global IDs (zero legacy bloat!)
    ISAOpSpec("popc_u32",         "machine_atoms",  113, 0.5, optional_family="machine_atoms"),
    ISAOpSpec("bfe_u32",          "machine_atoms",  114, 0.5, optional_family="machine_atoms"),
    ISAOpSpec("bfi_u32",          "machine_atoms",  115, 0.5, optional_family="machine_atoms"),
    ISAOpSpec("fshl_u32",         "machine_atoms",  116, 0.5, optional_family="machine_atoms"),
    ISAOpSpec("fshr_u32",         "machine_atoms",  117, 0.5, optional_family="machine_atoms"),
    ISAOpSpec("warp_lut",         "machine_atoms",  118, 0.5, optional_family="machine_atoms"),
    ISAOpSpec("enter_while_tile", "machine_atoms",  119, 0.5, optional_family="machine_atoms"),
    # Optional v0.5.2 operand-view & 2:4 structured-sparse contraction opcodes at tail IDs (zero legacy bloat!)
    ISAOpSpec("contract_view",    "operand_views",  120, 0.5, optional_family="operand_views"),
    ISAOpSpec("contract_sp24",    "sparse_24",      121, 0.5, optional_family="sparse_24"),
)

UNIVERSAL_ISA_V2: Dict[str, ISAOpSpec] = {sp.name: sp for sp in _ISA_SPECS_LIST}
UNIVERSAL_ISA_BY_DEFAULT_ID: Dict[int, ISAOpSpec] = {sp.default_id: sp for sp in _ISA_SPECS_LIST}
OPTIONAL_ISA_FAMILIES: Dict[str, Tuple[str, ...]] = {}
for _sp in _ISA_SPECS_LIST:
    if _sp.optional_family is not None:
        OPTIONAL_ISA_FAMILIES[_sp.optional_family] = OPTIONAL_ISA_FAMILIES.get(_sp.optional_family, ()) + (_sp.name,)
ISA_CATEGORIES: Dict[str, Tuple[str, ...]] = {}
for _sp in _ISA_SPECS_LIST:
    ISA_CATEGORIES[_sp.category] = ISA_CATEGORIES.get(_sp.category, ()) + (_sp.name,)


# ============================================================================
# 2. Evolvable Genome-Local ISA Dictionary (Stable Local IDs!)
# ============================================================================

@dataclass
class ISADictEntry:
    """Single entry in a genome-local ISA dictionary.

    `local_id` is IMMUTABLE once assigned: adding, removing, or toggling other entries
    NEVER renumbers existing `local_id`s and NEVER silently reinterprets existing genes.
    """

    local_id: int
    op_name: str
    active: bool = True
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not (0 <= self.local_id <= 255):
            raise BeanCompileError(f"ISADictEntry local_id must be in 0..255, got {self.local_id}")
        if self.op_name not in UNIVERSAL_ISA_V2:
            raise BeanCompileError(f"Unknown universal ISA v2 op_name {self.op_name!r}")
        if self.weight < 0.0 or not math.isfinite(self.weight):
            raise BeanCompileError(f"Invalid proposal weight {self.weight}")


@dataclass
class ISADictionary:
    """Evolvable genome-local ISA dictionary with stable local identifiers and permanent tombstones."""

    entries: Dict[int, ISADictEntry] = field(default_factory=dict)
    tombstones: Set[int] = field(default_factory=set)

    @classmethod
    def full_universal(cls, include_families: Sequence[str] = ()) -> ISADictionary:
        """Unrestricted v2 dictionary activating core ISA ops plus any opted-in optional families."""
        inc = set(include_families)
        return cls({
            sp.default_id: ISADictEntry(sp.default_id, sp.name, active=True, weight=sp.default_weight)
            for sp in _ISA_SPECS_LIST
            if sp.optional_family is None or sp.optional_family in inc
        })

    def enable_family(self, family: str) -> List[int]:
        """Add every instruction in an optional ISA family (e.g. `low_prec_ext`) using stable unused IDs."""
        if family not in OPTIONAL_ISA_FAMILIES:
            raise BeanCompileError(f"Unknown optional ISA family {family!r} (available: {sorted(OPTIONAL_ISA_FAMILIES)})")
        added: List[int] = []
        for op_name in OPTIONAL_ISA_FAMILIES[family]:
            if self.find_local_id(op_name) is None:
                added.append(self.add_entry(op_name))
        return added

    @classmethod
    def minimal_for_ops(cls, op_names: Sequence[str], *, weights: Optional[Dict[str, float]] = None) -> ISADictionary:
        """Build a compact genome-local dictionary containing ONLY the requested ops with stable IDs."""
        entries: Dict[int, ISADictEntry] = {}
        seen: Set[str] = set()
        next_id = 0
        for op in op_names:
            if op in seen:
                continue
            if op not in UNIVERSAL_ISA_V2:
                raise BeanCompileError(f"Unknown universal ISA v2 op {op!r}")
            seen.add(op)
            w = weights[op] if (weights is not None and op in weights) else UNIVERSAL_ISA_V2[op].default_weight
            entries[next_id] = ISADictEntry(next_id, op, active=True, weight=float(w))
            next_id += 1
        return cls(entries)

    def copy(self) -> ISADictionary:
        return ISADictionary(
            entries={
                lid: ISADictEntry(e.local_id, e.op_name, e.active, e.weight)
                for lid, e in self.entries.items()
            },
            tombstones=set(self.tombstones),
        )

    clone = copy

    def active_entries(self) -> List[ISADictEntry]:
        return [e for _, e in sorted(self.entries.items()) if e.active]

    def active_op_names(self) -> Set[str]:
        return {e.op_name for e in self.entries.values() if e.active}

    def lookup_active(self, local_id: int) -> Optional[ISADictEntry]:
        e = self.entries.get(int(local_id) & 0xFF)
        return e if (e is not None and e.active) else None

    def find_local_id(self, op_name: str, *, active_only: bool = True) -> Optional[int]:
        for lid, e in sorted(self.entries.items()):
            if e.op_name == op_name and (not active_only or e.active):
                return lid
        return None

    def next_unused_local_id(self) -> Optional[int]:
        for lid in range(256):
            if lid not in self.entries and lid not in self.tombstones:
                return lid
        return None

    def add_entry(self, op_name: str, *, active: bool = True, weight: Optional[float] = None, local_id: Optional[int] = None) -> int:
        """Add an entry at a fresh unused, non-tombstoned `local_id` (NEVER renumbering existing entries!)."""
        if op_name not in UNIVERSAL_ISA_V2:
            raise BeanCompileError(f"Unknown universal ISA v2 op {op_name!r}")
        lid = local_id if local_id is not None else self.next_unused_local_id()
        if lid is None:
            raise BeanCompileError("ISADictionary full (all 256 local IDs occupied or tombstoned)")
        if lid in self.tombstones:
            raise BeanCompileError(f"local_id {lid} is permanently tombstoned and cannot be reused")
        if lid in self.entries:
            raise BeanCompileError(f"local_id {lid} is already occupied by {self.entries[lid].op_name!r}")
        w = UNIVERSAL_ISA_V2[op_name].default_weight if weight is None else float(weight)
        self.entries[lid] = ISADictEntry(lid, op_name, active=active, weight=w)
        return lid

    def remove_entry(self, local_id: int) -> Optional[ISADictEntry]:
        """Remove `local_id` and permanently tombstone it so dormant words can never be reinterpreted."""
        lid = int(local_id) & 0xFF
        removed = self.entries.pop(lid, None)
        self.tombstones.add(lid)
        return removed

    def set_active(self, local_id: int, active: bool) -> None:
        if local_id not in self.entries:
            raise BeanCompileError(f"Unknown local_id {local_id}")
        self.entries[local_id].active = bool(active)

    def set_weight(self, local_id: int, weight: float) -> None:
        if local_id not in self.entries:
            raise BeanCompileError(f"Unknown local_id {local_id}")
        if weight < 0.0 or not math.isfinite(weight):
            raise BeanCompileError(f"Invalid weight {weight}")
        self.entries[local_id].weight = float(weight)

    def sample_active_local_id(
        self,
        rng: random.Random,
        *,
        allowed_categories: Optional[Set[str]] = None,
    ) -> Optional[int]:
        cands = [
            e for e in self.active_entries()
            if (allowed_categories is None or UNIVERSAL_ISA_V2[e.op_name].category in allowed_categories)
        ]
        if not cands:
            cands = self.active_entries()
        if not cands:
            return None
        ws = [max(1e-6, e.weight) for e in cands]
        tot = sum(ws)
        r = rng.random() * tot
        acc = 0.0
        for e, w in zip(cands, ws):
            acc += w
            if r <= acc:
                return e.local_id
        return cands[-1].local_id

    def to_header_str(self) -> str:
        parts: List[str] = []
        all_ids = sorted(set(self.entries.keys()) | set(self.tombstones))
        for lid in all_ids:
            if lid in self.entries:
                e = self.entries[lid]
                act_s = "1" if e.active else "0"
                w_s = f"{e.weight:.4g}"
                parts.append(f"{lid}:{e.op_name}:{act_s}:{w_s}")
            else:
                parts.append(f"{lid}:-:0:0")
        return " ".join(parts)

    @classmethod
    def from_header_str(cls, text: str) -> ISADictionary:
        entries: Dict[int, ISADictEntry] = {}
        tombstones: Set[int] = set()
        for tok in text.split():
            parts = tok.split(":")
            if len(parts) < 2 or len(parts) > 4:
                raise BeanCompileError(f"Malformed isa_dict entry {tok!r}")
            lid = int(parts[0])
            op_name = parts[1]
            if lid < 0 or lid > 255:
                raise BeanCompileError(f"local_id {lid} out of range 0..255")
            if lid in entries or lid in tombstones:
                raise BeanCompileError(f"Duplicate local_id {lid} in isa_dict")
            if op_name == "-":
                tombstones.add(lid)
                continue
            active = (parts[2] != "0") if len(parts) >= 3 else True
            weight = float(parts[3]) if len(parts) >= 4 else UNIVERSAL_ISA_V2[op_name].default_weight
            entries[lid] = ISADictEntry(lid, op_name, active=active, weight=weight)
        return cls(entries=entries, tombstones=tombstones)


@dataclass
class DictMutationConfig:
    """Configurable proposal & dictionary-evolution rates for `.gbean` v2 search."""

    p_instr_op_mut: float = 0.35      # replace local_id using active dict proposal probabilities
    p_operand_mut: float = 0.45       # mutate subop/dst/a/b/c bytes
    p_instr_insert: float = 0.12      # insert a 6-byte instruction sampled from active dict
    p_instr_delete: float = 0.08      # delete a 6-byte instruction
    p_const_mut: float = 0.08         # perturb a float constant pool entry
    p_int_const_mut: float = 0.08     # integer constant pool mutation probability
    const_log_sigma: float = 0.25     # log-normal relative scale sigma for multi-scale const_pool perturbation
    p_const_log_scale: float = 0.65   # probability of log-scale multiplicative perturbation vs scale-aware additive
    p_dict_expand: float = 0.02       # rare expansion: add an inactive/missing op at a fresh local_id
    p_dict_contract: float = 0.02     # rare contraction: deactivate an entry (preserving neutral genes!)
    p_dict_toggle: float = 0.02       # toggle active bit of an existing entry
    p_dict_reweight: float = 0.05     # log-normal perturbation of proposal weights
    p_dataflow_mut: float = 0.65      # probability of applying a type-compatible dataflow mutation vs raw byte mutation
    dataflow_aware: bool = True       # set False for pure unrestricted random-byte mutation controls
    max_words: int = 128
    allow_dict_mutation: bool = True  # set False for fixed-dictionary / unrestricted v2 controls


# ============================================================================
# 3. Typed Fixed-Slot Register State & Total Deterministic v2 Decoder
# ============================================================================

MAX_F_SLOTS = 128
MAX_I_SLOTS = 64
IDX_I_MIRROR_BASE = 47  # i_slots[47..62] mirror idx_slots[0..15]; i_slots[63] holds active fold var
MAX_B_SLOTS = 32
MAX_IDX_SLOTS = 16
MAX_VEC_SLOTS = 16
MAX_MAT_SLOTS = 8
MAX_VIEW_SLOTS = 8
MAX_OPT_SLOTS = 8
MAX_V2_NESTING = 5


def _decode_inline_float(a: int, b: int) -> float:
    """Deterministic 2-byte finite float decoding for inline constants (`subop == 1`)."""
    sign = -1.0 if (a & 0x80) else 1.0
    exp_i = ((a >> 3) & 0x0F) - 7  # -7 .. +8
    mant = (((a & 0x07) << 8) | (b & 0xFF)) / 2048.0  # 0.0 .. <1.0
    val = sign * (1.0 + mant) * (2.0 ** exp_i) if (a & 0x7F or b) else 0.0
    return float(val)


def _decode_inline_int(subop: int, a: int, b: int, c: int) -> int:
    if subop == 1:
        raw = ((a & 0xFF) << 8) | (b & 0xFF)
        return raw - 0x10000 if raw >= 0x8000 else raw
    raw = ((a & 0xFF) << 16) | ((b & 0xFF) << 8) | (c & 0xFF)
    return raw - 0x1000000 if raw >= 0x800000 else raw


def _dtypes_contract_compat(l_dt: str, r_dt: str) -> bool:
    return (
        l_dt == r_dt
        or {l_dt, r_dt} <= {"f8e4m3", "f8e5m2"}
        or (l_dt in CONTRACT_DTYPES_V2 and r_dt in LOW_PREC_DTYPES_V2)
        or (r_dt in CONTRACT_DTYPES_V2 and l_dt in LOW_PREC_DTYPES_V2)
    )


def _discover_contract_pairs_nd(inputs: List[Param]) -> List[Tuple[str, str, str]]:
    """Structurally discover ALL legal rank >= 2 contraction pairs `(A, B, k_dim)`."""
    pairs: List[Tuple[str, str, str]] = []
    c_nd = [p for p in inputs if len(p.shape) >= 2 and p.dtype in CONTRACT_DTYPES_V2]
    for a in c_nd:
        k_a = a.shape[-1]
        for b in c_nd:
            if _dtypes_contract_compat(a.dtype, b.dtype) and b.shape[-1] == k_a:
                if (a.name, b.name, k_a) not in pairs:
                    pairs.append((a.name, b.name, k_a))
    return pairs


def _discover_sp24_triples(inputs: List[Param]) -> List[Tuple[str, str, str]]:
    """Structurally discover ALL legal rank >= 2 2:4 sparse contraction triples `(A_nz, A_meta_u32, B)`."""
    triples: List[Tuple[str, str, str]] = []
    c_nd = [p for p in inputs if len(p.shape) >= 2 and p.dtype in CONTRACT_DTYPES_V2]
    m_nd = [p for p in inputs if len(p.shape) >= 2 and p.dtype == "u32"]
    for a in c_nd:
        for am in m_nd:
            if len(am.shape) != len(a.shape):
                continue
            for b in c_nd:
                if b.dtype == a.dtype or {a.dtype, b.dtype} <= {"f8e4m3", "f8e5m2"}:
                    t = (a.name, am.name, b.name)
                    if t not in triples:
                        triples.append(t)
    return triples


def _discover_cv_pairs_any_dtype(inputs: List[Param]) -> List[Tuple[str, str, str]]:
    """Structurally discover rank >= 2 contraction pairs `(A, B, k_dim)` matching on last dim (casts may unify dtypes)."""
    pairs: List[Tuple[str, str, str]] = []
    c_nd = [p for p in inputs if len(p.shape) >= 2 and p.dtype in CONTRACT_DTYPES_V2]
    for a in c_nd:
        k_a = a.shape[-1]
        for b in c_nd:
            if b.shape[-1] == k_a:
                if (a.name, b.name, k_a) not in pairs:
                    pairs.append((a.name, b.name, k_a))
    return pairs


def _discover_kgather_pairs(
    inputs: List[Param],
) -> List[Tuple[str, Optional[str], str, Optional[str], str]]:
    """Structurally discover legal `k_gather` contraction pairs `(A, A_kg_or_None, B, B_kg_or_None, eff_k)`."""
    pairs: List[Tuple[str, Optional[str], str, Optional[str], str]] = []
    c_nd = [p for p in inputs if len(p.shape) >= 2 and p.dtype in CONTRACT_DTYPES_V2]
    kg_1d = [p for p in inputs if len(p.shape) == 1 and p.dtype == "i32"]
    if not c_nd or not kg_1d:
        return pairs
    kg_opts: List[Optional[Param]] = [None] + list(kg_1d)
    for a in c_nd:
        for b in c_nd:
            if not _dtypes_contract_compat(a.dtype, b.dtype):
                continue
            for a_kg in kg_opts:
                eff_ak = a_kg.shape[0] if a_kg is not None else a.shape[-1]
                for b_kg in kg_opts:
                    if a_kg is None and b_kg is None:
                        continue
                    eff_bk = b_kg.shape[0] if b_kg is not None else b.shape[-1]
                    if eff_ak == eff_bk:
                        cand = (
                            a.name,
                            a_kg.name if a_kg is not None else None,
                            b.name,
                            b_kg.name if b_kg is not None else None,
                            eff_ak,
                        )
                        if cand not in pairs:
                            pairs.append(cand)
    return pairs


def _resolve_monoid_spec(
    subop: int,
    b_byte: int,
    c_byte: int,
    dims: List[str],
    *,
    for_scan: bool = False,
) -> Tuple[str, Tuple[str, ...], Optional[str], Optional[int]]:
    """Deterministically decode `(monoid_name, components, vec_dim, topk_k)` from instruction bytes."""
    tag = subop % (8 if for_scan else 13)
    if tag < 8:
        name = SCALAR_MONOIDS[tag]
        return name, (name,), None, None
    if tag == MON_ONLINE_SOFTMAX and dims:
        vd = dims[b_byte % len(dims)]
        return f"OnlineSoftmax({vd})", ("OnlineSoftmax",), vd, None
    if tag == MON_SUM_VEC and dims:
        vd = dims[b_byte % len(dims)]
        return f"SumVec({vd})", ("SumVec",), vd, None
    if tag == MON_TOPK:
        k_val = (b_byte % 64) + 1
        return f"TopK({k_val})", (f"TopK({k_val})",), None, k_val
    if tag == MON_PRODUCT2:
        m0 = SCALAR_MONOIDS[b_byte % len(SCALAR_MONOIDS)]
        m1 = SCALAR_MONOIDS[c_byte % len(SCALAR_MONOIDS)]
        return f"Product({m0}, {m1})", (m0, m1), None, None
    if tag == MON_PRODUCT3:
        m0 = SCALAR_MONOIDS[b_byte % len(SCALAR_MONOIDS)]
        m1 = SCALAR_MONOIDS[(c_byte >> 4) % len(SCALAR_MONOIDS)]
        m2 = SCALAR_MONOIDS[(c_byte & 0x0F) % len(SCALAR_MONOIDS)]
        return f"Product({m0}, {m1}, {m2})", (m0, m1, m2), None, None
    return "Sum", ("Sum",), None, None


def _monoid_state_types_for(comps: Tuple[str, ...], vec_dim: Optional[str]) -> List[str]:
    out: List[str] = []
    for c in comps:
        if c in ("Sum", "Max", "Min"):
            out.append("f32")
        elif c == "OnlineLSE":
            out.extend(["f32", "f32"])
        elif c in ("Welford", "Entropy"):
            out.extend(["f32", "f32", "f32"])
        elif c in ("ArgMin", "ArgMax"):
            out.extend(["f32", "i32"])
        elif c == "OnlineSoftmax":
            assert vec_dim is not None
            out.extend(["f32", "f32", f"vec:{vec_dim}"])
        elif c == "SumVec":
            assert vec_dim is not None
            out.append(f"vec:{vec_dim}")
        elif c.startswith("TopK(") and c.endswith(")"):
            k = c[5:-1]
            out.extend([f"vec:{k}", f"ivec:{k}"])
    return out


CANONICAL_V2_BANKS: Tuple[int, int, int] = (MAX_F_SLOTS, MAX_B_SLOTS, MAX_OPT_SLOTS)
V14_WIDE_V2_BANKS: Tuple[int, int, int] = (256, 64, 16)
MAX_LAZY_EXPR_NODES = 512
MAX_LAZY_EXPR_HEIGHT = 128


def _v2_expr_within_limits(ex: Expr, max_nodes: int, max_height: int) -> bool:
    """Iterative (recursion-free) AST node-count & height check for total decoding safety."""
    nodes = 0
    stack_e: List[Tuple[Expr, int]] = [(ex, 1)]
    while stack_e:
        cur, h = stack_e.pop()
        if h > max_height:
            return False
        nodes += 1
        if nodes > max_nodes:
            return False
        nh = h + 1
        if isinstance(cur, UnaryOp):
            stack_e.append((cur.arg, nh))
        elif isinstance(cur, BinOp):
            stack_e.append((cur.lhs, nh))
            stack_e.append((cur.rhs, nh))
        elif isinstance(cur, MaskExpr):
            stack_e.append((cur.cond, nh))
            stack_e.append((cur.true_val, nh))
            stack_e.append((cur.false_val, nh))
        elif isinstance(cur, ClampExpr):
            stack_e.append((cur.expr, nh))
            stack_e.append((cur.lo, nh))
            stack_e.append((cur.hi, nh))
        elif isinstance(cur, BitOpExpr):
            for a_e in cur.args:
                stack_e.append((a_e, nh))
        elif isinstance(cur, IndexExpr):
            for ix in cur.indices:
                if ix is not None:
                    stack_e.append((ix, nh))
        elif isinstance(cur, GatherExpr):
            for ix in cur.indices:
                stack_e.append((ix, nh))
        elif isinstance(cur, SafeIdxExpr):
            stack_e.append((cur.expr, nh))
        elif isinstance(cur, RandExpr):
            stack_e.append((cur.seed, nh))
            stack_e.append((cur.stream, nh))
            stack_e.append((cur.step, nh))
        elif isinstance(cur, PopOpExpr) and cur.arg is not None:
            stack_e.append((cur.arg, nh))
        elif isinstance(cur, (ContractExpr, OuterExpr)):
            stack_e.append((cur.lhs, nh))
            stack_e.append((cur.rhs, nh))
        elif isinstance(cur, ContractSp24Expr):
            stack_e.append((cur.a_nz, nh))
            stack_e.append((cur.a_meta, nh))
            stack_e.append((cur.b, nh))
        elif isinstance(cur, BlockScaleExpr):
            stack_e.append((cur.expr, nh))
            stack_e.append((cur.scale, nh))
        elif isinstance(cur, SliceRange):
            if cur.start is not None:
                stack_e.append((cur.start, nh))
            if cur.stop is not None:
                stack_e.append((cur.stop, nh))
            if cur.step is not None:
                stack_e.append((cur.step, nh))
        elif isinstance(cur, SortExpr):
            stack_e.append((cur.expr, nh))
        elif isinstance(cur, OracleCallExpr):
            stack_e.append((cur.arg, nh))
        elif isinstance(cur, TupleExpr):
            for el in cur.elems:
                stack_e.append((el, nh))
        elif isinstance(cur, LetExpr):
            for st in cur.stmts:
                stack_e.append((st.rhs, nh))
            stack_e.append((cur.result, nh))
    return True


def _normalize_v2_banks(reg_banks: Optional[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    if reg_banks is None:
        return CANONICAL_V2_BANKS
    mf, mb, mo = (int(reg_banks[0]), int(reg_banks[1]), int(reg_banks[2]))
    if not (1 <= mf <= 256 and 1 <= mb <= 256 and 1 <= mo <= 256):
        raise BeanCompileError(f"Invalid v2 register bank widths {reg_banks!r}: each width must be in 1..256")
    return (mf, mb, mo)


def _unpack_tensor_sels(rank: int, a: int, b: int, c: int) -> Tuple[int, ...]:
    """Decode tensor index selectors from `(a, b, c)`:
    - Ranks 1..3 use full bytes `(a, b, c)` (preserves 0..255 literal dims & bit-exact v2 compat).
    - Ranks 4..6 pack 6×4-bit nibbles `(a&15, b&15, c&15, c>>4, b>>4, a>>4)` so 4D+ tensors
      with repeated dims like `[B, H, N, N]` preserve distinct slots while remaining bit-exact
      for all prior 4D genomes whose axis-3 slot was 0 (`c >> 4 == 0`)."""
    if rank <= 3:
        return (a, b, c)
    return (a & 0x0F, b & 0x0F, c & 0x0F, (c >> 4) & 0x0F, (b >> 4) & 0x0F, (a >> 4) & 0x0F)


def _pack_tensor_sels(shape: Sequence[str], sels: Sequence[int], *, ctx: str) -> Tuple[int, int, int]:
    """Fail-closed encoder counterpart to `_unpack_tensor_sels`."""
    rank = len(shape)
    if rank > 6:
        raise BeanCompileError(f"v2 encoder: {ctx} rank {rank} exceeds 6D index encoding limit")
    if rank <= 3:
        padded = list(sels[:rank])
        for ax, s in enumerate(padded):
            if not (0 <= s < 256):
                raise BeanCompileError(f"v2 encoder: {ctx} axis {ax} index selector {s} out of 0..255")
        while len(padded) < 3:
            padded.append(0)
        return (padded[0], padded[1], padded[2])
    padded = list(sels[:rank])
    for ax, s in enumerate(padded):
        if not (0 <= s < 16):
            raise BeanCompileError(
                f"v2 encoder: {ctx} rank-{rank} axis {ax} selector {s} exceeds 4-bit nibble range 0..15"
            )
    while len(padded) < 6:
        padded.append(0)
    a_b = (padded[0] & 0x0F) | ((padded[5] & 0x0F) << 4)
    b_b = (padded[1] & 0x0F) | ((padded[4] & 0x0F) << 4)
    c_b = (padded[2] & 0x0F) | ((padded[3] & 0x0F) << 4)
    return (a_b, b_b, c_b)


@dataclass
class _V2RegState:
    """Fixed-slot typed register banks (lexical-snapshot safe!)."""

    f_slots: Dict[int, Expr]
    i_slots: Dict[int, Expr]
    b_slots: Dict[int, Expr]
    idx_slots: Dict[str, Dict[int, Expr]]
    vec_slots: Dict[str, Dict[int, Expr]]
    ivec_slots: Dict[str, Dict[int, Expr]]
    mat_slots: Dict[int, Tuple[Expr, str, str]]        # slot -> (VarRef, d1, d2)
    view_slots: Dict[int, Tuple[Expr, str, List[int]]] # slot -> (VarRef, base_tensor, perm)
    opt_slots: Dict[int, Tuple[Expr, str]]             # slot -> (Expr, inner_type)
    lse_slots: Dict[int, Expr]                         # slot -> lse_item Expr
    f_base: List[Expr]
    i_base: List[Expr]
    b_base: List[Expr]
    max_f_slots: int = MAX_F_SLOTS
    max_b_slots: int = MAX_B_SLOTS
    max_opt_slots: int = MAX_OPT_SLOTS

    def snapshot(self) -> _V2RegState:
        return _V2RegState(
            f_slots=dict(self.f_slots),
            i_slots=dict(self.i_slots),
            b_slots=dict(self.b_slots),
            idx_slots={d: dict(m) for d, m in self.idx_slots.items()},
            vec_slots={d: dict(m) for d, m in self.vec_slots.items()},
            ivec_slots={d: dict(m) for d, m in self.ivec_slots.items()},
            mat_slots=dict(self.mat_slots),
            view_slots=dict(self.view_slots),
            opt_slots=dict(self.opt_slots),
            lse_slots=dict(self.lse_slots),
            f_base=self.f_base,
            i_base=self.i_base,
            b_base=self.b_base,
            max_f_slots=self.max_f_slots,
            max_b_slots=self.max_b_slots,
            max_opt_slots=self.max_opt_slots,
        )

    def get_f(self, slot: int) -> Expr:
        s = slot % self.max_f_slots
        if s in self.f_slots:
            return self.f_slots[s]
        return self.f_base[slot % len(self.f_base)]

    def get_i(self, slot: int) -> Expr:
        s = slot % MAX_I_SLOTS
        if s in self.i_slots:
            return self.i_slots[s]
        return self.i_base[slot % len(self.i_base)]

    def get_b(self, slot: int) -> Expr:
        s = slot % self.max_b_slots
        if s in self.b_slots:
            return self.b_slots[s]
        return self.b_base[slot % len(self.b_base)]

    def get_idx(self, dim: str, slot: int, wt_bounds: Optional[Dict[str, int]] = None) -> Optional[Expr]:
        if dim.isdigit():
            lim = int(dim)
            if lim > 0 and slot >= 128 and wt_bounds:
                cand = self.i_slots.get((slot - 128) % MAX_I_SLOTS)
                if isinstance(cand, VarRef) and cand.name in wt_bounds and 0 < wt_bounds[cand.name] <= lim:
                    return cand
            return NumLit(float(slot % lim)) if lim > 0 else None
        m = self.idx_slots.get(dim)
        if not m:
            return None
        s = slot % MAX_IDX_SLOTS
        if s in m:
            return m[s]
        keys = sorted(m.keys())
        return m[keys[slot % len(keys)]]

    def get_vec(self, dim: str, slot: int) -> Optional[Expr]:
        m = self.vec_slots.get(dim)
        if not m:
            return None
        s = slot % MAX_VEC_SLOTS
        if s in m:
            return m[s]
        keys = sorted(m.keys())
        return m[keys[slot % len(keys)]]

    def get_ivec(self, dim: str, slot: int) -> Optional[Expr]:
        m = self.ivec_slots.get(dim)
        if not m:
            return None
        s = slot % MAX_VEC_SLOTS
        if s in m:
            return m[s]
        keys = sorted(m.keys())
        return m[keys[slot % len(keys)]]

    def available_vec_dims(self) -> List[str]:
        return [d for d in sorted(self.vec_slots.keys()) if self.vec_slots[d]]


def _inline_frame_lets(expr: Expr, frame_stmts: List[Stmt]) -> Expr:
    """Substitute any local `LetStmt` bindings defined inside `frame_stmts` into `expr`."""
    local_map: Dict[str, Expr] = {}
    for st in frame_stmts:
        if isinstance(st, LetStmt) and len(st.targets) == 1:
            local_map[st.targets[0]] = st.rhs
    if not local_map:
        return expr

    def _sub(e: Expr, depth: int = 0) -> Expr:
        if depth > 24:
            return e
        if isinstance(e, VarRef) and e.name in local_map:
            return _sub(local_map[e.name], depth + 1)
        if isinstance(e, UnaryOp):
            return UnaryOp(e.op, _sub(e.arg, depth + 1))
        if isinstance(e, BinOp):
            return BinOp(e.op, _sub(e.lhs, depth + 1), _sub(e.rhs, depth + 1))
        if isinstance(e, MaskExpr):
            return MaskExpr(_sub(e.cond, depth + 1), _sub(e.true_val, depth + 1), _sub(e.false_val, depth + 1))
        if isinstance(e, ClampExpr):
            return ClampExpr(_sub(e.expr, depth + 1), _sub(e.lo, depth + 1), _sub(e.hi, depth + 1))
        if isinstance(e, BitOpExpr):
            return BitOpExpr(e.op, [_sub(a_e, depth + 1) for a_e in e.args])
        if isinstance(e, IndexExpr):
            return IndexExpr(e.tensor, [None if ix is None else _sub(ix, depth + 1) for ix in e.indices], e.transposed)
        if isinstance(e, GatherExpr):
            return GatherExpr(e.tensor, [_sub(ix, depth + 1) for ix in e.indices])
        if isinstance(e, SafeIdxExpr):
            return SafeIdxExpr(e.op, _sub(e.expr, depth + 1), e.bound_dim)
        if isinstance(e, SliceRange):
            return SliceRange(
                None if e.start is None else _sub(e.start, depth + 1),
                None if e.stop is None else _sub(e.stop, depth + 1),
                None if e.step is None else _sub(e.step, depth + 1),
            )
        if isinstance(e, BlockScaleExpr):
            return BlockScaleExpr(_sub(e.expr, depth + 1), _sub(e.scale, depth + 1), e.block_size)
        if isinstance(e, ContractExpr):
            return ContractExpr(e.node_id, _sub(e.lhs, depth + 1), _sub(e.rhs, depth + 1))
        if isinstance(e, ContractSp24Expr):
            return ContractSp24Expr(e.node_id, _sub(e.a_nz, depth + 1), _sub(e.a_meta, depth + 1), _sub(e.b, depth + 1))
        if isinstance(e, LetExpr):
            return LetExpr(
                [LetStmt(list(s.targets), _sub(s.rhs, depth + 1)) for s in e.stmts],
                _sub(e.result, depth + 1),
            )
        return e

    return _sub(expr)


@dataclass
class _V2Frame:
    kind: str  # 'root' | 'par' | 'for' | 'if' | 'while_tile' | 'tile_fold' | 'scan_fold'
    stmts: List[Stmt]
    saved_regs: Optional[_V2RegState] = None
    # Control / loop / fold metadata
    node_id: str = ""
    var_name: str = ""
    bound: str = ""
    cond: Optional[Expr] = None
    max_iters: int = 1
    then_stmts: Optional[List[Stmt]] = None
    in_else: bool = False
    # Extended WhileTileStmt metadata
    wt_iter_var: Optional[str] = None
    wt_carry_inits: List[Tuple[str, Expr]] = field(default_factory=list)
    wt_carry_updates: List[Tuple[str, Expr]] = field(default_factory=list)
    wt_carry_meta: List[Tuple[str, str, int]] = field(default_factory=list)  # (cname, bank 'f'|'i', dst_slot)
    wt_cond_set: bool = False
    # Fold metadata
    monoid_name: str = ""
    monoid_comps: Tuple[str, ...] = ()
    monoid_vec_dim: Optional[str] = None
    monoid_topk_k: Optional[int] = None
    fold_dst_base: int = 0
    fold_result: Optional[Expr] = None
    fold_reset_cond: Optional[Expr] = None


def decode_gbean_v2(
    name: str,
    inputs: List[Param],
    outputs: List[Param],
    genes: Sequence[int],
    *,
    isa_dict: Optional[ISADictionary] = None,
    const_pool: Optional[Sequence[float]] = None,
    int_const_pool: Optional[Sequence[int]] = None,
    states: Optional[List[Param]] = None,
    oracles: Optional[List[OracleDecl]] = None,
    reg_banks: Optional[Tuple[int, int, int]] = None,
    assumptions: Optional[Sequence[AssumeClause]] = None,
) -> BeanProgram:
    """100% TOTAL deterministic decoder for `.gbean` v2 universal genomes.

    Guarantees:
      - Every finite byte sequence decodes to a well-typed, terminating `BeanProgram`.
      - Direct `isa_dict.lookup_active(local_id)` lookup ensures adding/removing/toggling
        dictionary entries NEVER silently reinterprets any other instruction.
      - Inactive/unmapped `local_id` words are skipped as neutral `NOP`s (fixed 6B stride).
      - Canonical `version 2` register bank widths are frozen at `(f=128, b=32, opt=8)`;
        pass explicit `reg_banks=(256, 64, 16)` (or header `banks f=256 b=64 opt=16`) to
        replay archived wide-bank v14 genomes.
    """
    if not outputs:
        raise BeanCompileError("Signature must declare at least one output tensor")
    max_f, max_b, max_opt = _normalize_v2_banks(reg_banks)
    sts = list(states or [])
    ors = list(oracles or [])
    idict = isa_dict if isa_dict is not None else ISADictionary.full_universal()
    f_consts = list(const_pool) if const_pool else list(DEFAULT_V2_F_CONSTS)
    i_consts = list(int_const_pool) if int_const_pool else list(DEFAULT_V2_I_CONSTS)
    if not f_consts:
        f_consts = [0.0, 1.0]
    if not i_consts:
        i_consts = [0, 1]

    all_params = inputs + sts + outputs
    dims: List[str] = []
    for p in all_params:
        for d in p.shape:
            if not d.isdigit() and d not in dims:
                dims.append(d)
    for o in ors:
        if not o.arg_dim.isdigit() and o.arg_dim not in dims:
            dims.append(o.arg_dim)
    dim_set = set(dims)

    read_tensors = [p for p in inputs + sts if p.shape]
    state_tensors = [p for p in sts if p.shape]
    pop1d_tensors = [p for p in read_tensors if len(p.shape) == 1 and p.dtype in FLOAT_DTYPES]
    scalar_i32_inputs = [p.name for p in inputs if not p.shape and p.dtype in ("i32", "u32")]
    for_bounds = list(dims) + [s for s in scalar_i32_inputs if s not in dims]
    contract_pairs = _discover_contract_pairs_nd(inputs)
    in_map_dec = {p.name: p for p in inputs}
    in_contract_tensors = [p for p in inputs if len(p.shape) >= 2 and p.dtype in CONTRACT_DTYPES_V2]
    in_all_tensors = [p for p in inputs if len(p.shape) >= 1]
    kg_tensors = [p for p in inputs if len(p.shape) == 1 and p.dtype == "i32"]
    sp24_triples = _discover_sp24_triples(inputs)
    cv_pairs_any = _discover_cv_pairs_any_dtype(inputs)
    kg_pairs = _discover_kgather_pairs(inputs)
    read_map = {p.name: p for p in read_tensors}
    out_map = {p.name: p for p in outputs}

    # Build initial fixed-slot typed register banks
    f_base: List[Expr] = [NumLit(float(c)) for c in f_consts[:8]]
    for p in inputs:
        if not p.shape and p.dtype in FLOAT_DTYPES:
            f_base.append(VarRef(p.name))
    for d in dims:
        f_base.append(UnaryOp("f32", VarRef(d)))
    if not f_base:
        f_base.append(NumLit(0.0))

    i_base: List[Expr] = [UnaryOp("i32", NumLit(int(c))) for c in i_consts[:4]]
    for p in inputs:
        if not p.shape and p.dtype in ("i32", "u32"):
            i_base.append(VarRef(p.name))
    for d in dims:
        i_base.append(VarRef(d))

    b_base: List[Expr] = [
        BinOp("==", NumLit(0.0), NumLit(0.0)),
        BinOp("==", NumLit(0.0), NumLit(1.0)),
    ]

    regs = _V2RegState(
        f_slots={i: e for i, e in enumerate(f_base[:max_f])},
        i_slots={i: e for i, e in enumerate(i_base[:MAX_I_SLOTS])},
        b_slots={i: e for i, e in enumerate(b_base[:max_b])},
        idx_slots={d: {} for d in dims},
        vec_slots={},
        ivec_slots={},
        mat_slots={},
        view_slots={},
        opt_slots={},
        lse_slots={},
        f_base=f_base,
        i_base=i_base,
        b_base=b_base,
        max_f_slots=max_f,
        max_b_slots=max_b,
        max_opt_slots=max_opt,
    )
    # Pre-seed 1D float readable tensors as `vec:D` slots (useful for oracles & vector ops)
    for p in pop1d_tensors:
        vd = p.shape[0]
        regs.vec_slots.setdefault(vd, {})
        slot = len(regs.vec_slots[vd]) % MAX_VEC_SLOTS
        regs.vec_slots[vd][slot] = VarRef(p.name)

    counters = {"v": 0, "lv": 0, "p": 0, "l": 0, "i": 0, "wt": 0, "wt_i": 0, "wc": 0, "f": 0, "sf": 0, "c": 0, "s": 0}

    def fresh(prefix: str) -> str:
        n = counters.get(prefix, 0)
        counters[prefix] = n + 1
        return f"{prefix}{n}"

    stack: List[_V2Frame] = [_V2Frame(kind="root", stmts=[])]
    written_outputs: Set[str] = set()
    active_par_dims: List[str] = []
    lazy_depth = 0
    # Frame-local operand-view & sp24 builder state (cleared on every frame push/pop/else)
    cv_slots: Dict[int, Expr] = {}
    cv_meta: Dict[int, Dict[str, Any]] = {}
    cv_scale_slots: Dict[int, IndexExpr] = {}
    pending_sp24_cfg: Optional[Tuple[int, int, int, int, int, int, bool, bool]] = None

    def _clear_cv_state() -> None:
        nonlocal pending_sp24_cfg
        cv_slots.clear()
        cv_meta.clear()
        cv_scale_slots.clear()
        pending_sp24_cfg = None
    # Branch-local SSA bindings created when a lazy expression exceeds inline size/height limits:
    #   lv_name -> (LetStmt([lv_name], rhs), direct_lv_deps, def_depth, creation_order)
    lazy_defs: Dict[str, Tuple[LetStmt, FrozenSet[str], int, int]] = {}
    materialized_lvs: Set[str] = set()
    scalar_i32_set = set(scalar_i32_inputs)
    let_defs: Dict[str, Expr] = {}

    def _slice_expr_info(ex: Expr, *, allow_outer_for: bool, depth: int = 0) -> Tuple[bool, Optional[int]]:
        """Verify an integer SliceRange bound/step is CTA-uniform (no `par`/fold/while_tile vars)
        and fold any statically known integer value."""
        if depth > 16:
            return (False, None)
        if isinstance(ex, NumLit):
            return (True, int(ex.value)) if math.isfinite(ex.value) else (False, None)
        if isinstance(ex, VarRef):
            nm = ex.name
            if nm in dim_set or nm in scalar_i32_set:
                return (True, None)
            if allow_outer_for:
                for _fr in stack:
                    if _fr.kind == "par":
                        break
                    if _fr.kind == "for" and _fr.var_name == nm:
                        return (True, None)
            if nm in let_defs:
                return _slice_expr_info(let_defs[nm], allow_outer_for=allow_outer_for, depth=depth + 1)
            if nm in lazy_defs:
                return _slice_expr_info(lazy_defs[nm][0].rhs, allow_outer_for=allow_outer_for, depth=depth + 1)
            return (False, None)
        if isinstance(ex, UnaryOp):
            u_ok, u_val = _slice_expr_info(ex.arg, allow_outer_for=allow_outer_for, depth=depth + 1)
            if not u_ok:
                return (False, None)
            if ex.op == "i32":
                return (True, u_val)
            if ex.op == "-":
                return (True, -u_val if u_val is not None else None)
            if ex.op == "abs":
                return (True, abs(u_val) if u_val is not None else None)
            return (True, None)
        if isinstance(ex, BinOp):
            l_ok, l_val = _slice_expr_info(ex.lhs, allow_outer_for=allow_outer_for, depth=depth + 1)
            r_ok, r_val = _slice_expr_info(ex.rhs, allow_outer_for=allow_outer_for, depth=depth + 1)
            if not (l_ok and r_ok):
                return (False, None)
            if l_val is not None and r_val is not None:
                if ex.op == "+":
                    return (True, l_val + r_val)
                if ex.op == "-":
                    return (True, l_val - r_val)
                if ex.op == "*":
                    return (True, l_val * r_val)
                if ex.op == "floordiv" and r_val != 0:
                    return (True, l_val // r_val)
                if ex.op == "mod" and r_val != 0:
                    return (True, l_val % r_val)
            return (True, None)
        return (False, None)

    def in_fold() -> bool:
        return any(fr.kind in ("tile_fold", "scan_fold") for fr in stack)

    def _collect_free_lvs(ex: Expr) -> Set[str]:
        if not lazy_defs:
            return set()
        found: Set[str] = set()
        work: List[Tuple[Expr, FrozenSet[str]]] = [(ex, frozenset())]
        while work:
            cur, bnd = work.pop()
            if isinstance(cur, VarRef):
                if cur.name in lazy_defs and cur.name not in bnd:
                    found.add(cur.name)
            elif isinstance(cur, (NumLit, AbsentExpr, PermuteExpr)):
                pass
            elif isinstance(cur, UnaryOp):
                work.append((cur.arg, bnd))
            elif isinstance(cur, BinOp):
                work.append((cur.lhs, bnd))
                work.append((cur.rhs, bnd))
            elif isinstance(cur, MaskExpr):
                work.append((cur.cond, bnd))
                work.append((cur.true_val, bnd))
                work.append((cur.false_val, bnd))
            elif isinstance(cur, ClampExpr):
                work.append((cur.expr, bnd))
                work.append((cur.lo, bnd))
                work.append((cur.hi, bnd))
            elif isinstance(cur, BitOpExpr):
                for a_e in cur.args:
                    work.append((a_e, bnd))
            elif isinstance(cur, IndexExpr):
                if cur.tensor in lazy_defs and cur.tensor not in bnd:
                    found.add(cur.tensor)
                for ix in cur.indices:
                    if ix is not None:
                        work.append((ix, bnd))
            elif isinstance(cur, GatherExpr):
                if cur.tensor in lazy_defs and cur.tensor not in bnd:
                    found.add(cur.tensor)
                for ix in cur.indices:
                    work.append((ix, bnd))
            elif isinstance(cur, SafeIdxExpr):
                work.append((cur.expr, bnd))
            elif isinstance(cur, RandExpr):
                work.append((cur.seed, bnd))
                work.append((cur.stream, bnd))
                work.append((cur.step, bnd))
            elif isinstance(cur, PopOpExpr):
                if cur.tensor in lazy_defs and cur.tensor not in bnd:
                    found.add(cur.tensor)
                if cur.arg is not None:
                    work.append((cur.arg, bnd))
            elif isinstance(cur, (ContractExpr, OuterExpr)):
                work.append((cur.lhs, bnd))
                work.append((cur.rhs, bnd))
            elif isinstance(cur, ContractSp24Expr):
                work.append((cur.a_nz, bnd))
                work.append((cur.a_meta, bnd))
                work.append((cur.b, bnd))
            elif isinstance(cur, BlockScaleExpr):
                work.append((cur.expr, bnd))
                work.append((cur.scale, bnd))
            elif isinstance(cur, SliceRange):
                if cur.start is not None:
                    work.append((cur.start, bnd))
                if cur.stop is not None:
                    work.append((cur.stop, bnd))
                if cur.step is not None:
                    work.append((cur.step, bnd))
            elif isinstance(cur, SortExpr):
                work.append((cur.expr, bnd))
            elif isinstance(cur, OracleCallExpr):
                work.append((cur.arg, bnd))
            elif isinstance(cur, TupleExpr):
                for el in cur.elems:
                    work.append((el, bnd))
            elif isinstance(cur, LetExpr):
                cur_bnd = set(bnd)
                for st in cur.stmts:
                    work.append((st.rhs, frozenset(cur_bnd)))
                    cur_bnd.update(st.targets)
                work.append((cur.result, frozenset(cur_bnd)))
        return found

    def _add_lazy_def(rhs_expr: Expr, def_depth: int) -> str:
        lvn = fresh("lv")
        deps = frozenset(_collect_free_lvs(rhs_expr))
        lazy_defs[lvn] = (LetStmt([lvn], rhs_expr), deps, def_depth, len(lazy_defs))
        return lvn

    def _spill_direct_children(rhs: Expr, def_depth: int) -> Expr:
        """Bind non-trivial direct children into `lazy_defs` (deduplicating shared objects
        by `id(child)`) so the rebuilt expression stays O(1) in size & height."""
        seen: Dict[int, str] = {}

        def sp(ch: Expr) -> Expr:
            if isinstance(ch, (NumLit, VarRef, AbsentExpr)):
                return ch
            cid = id(ch)
            if cid in seen:
                return VarRef(seen[cid])
            lvn = _add_lazy_def(ch, def_depth)
            seen[cid] = lvn
            return VarRef(lvn)

        if isinstance(rhs, UnaryOp):
            return UnaryOp(rhs.op, sp(rhs.arg))
        if isinstance(rhs, BinOp):
            # NEVER hoist the short-circuited RHS of `&&` / `||` out of its guard!
            if rhs.op in ("&&", "||"):
                return BinOp(rhs.op, sp(rhs.lhs), rhs.rhs)
            return BinOp(rhs.op, sp(rhs.lhs), sp(rhs.rhs))
        if isinstance(rhs, MaskExpr):
            # NEVER hoist lazy `true_val` / `false_val` branches out of `MaskExpr`!
            return MaskExpr(sp(rhs.cond), rhs.true_val, rhs.false_val)
        if isinstance(rhs, ClampExpr):
            return ClampExpr(sp(rhs.expr), sp(rhs.lo), sp(rhs.hi))
        if isinstance(rhs, BitOpExpr):
            return BitOpExpr(rhs.op, [sp(a_e) for a_e in rhs.args])
        if isinstance(rhs, IndexExpr):
            return IndexExpr(rhs.tensor, [None if ix is None else sp(ix) for ix in rhs.indices], rhs.transposed)
        if isinstance(rhs, GatherExpr):
            return GatherExpr(rhs.tensor, [sp(ix) for ix in rhs.indices])
        if isinstance(rhs, SafeIdxExpr):
            return SafeIdxExpr(rhs.op, sp(rhs.expr), rhs.bound_dim)
        if isinstance(rhs, RandExpr):
            return RandExpr(rhs.op, sp(rhs.seed), sp(rhs.stream), sp(rhs.step), rhs.bound_dim)
        if isinstance(rhs, PopOpExpr):
            return PopOpExpr(rhs.op, rhs.tensor, None if rhs.arg is None else sp(rhs.arg))
        if isinstance(rhs, ContractExpr):
            lhs_e = rhs.lhs
            rhs_e = rhs.rhs
            if isinstance(lhs_e, IndexExpr):
                lhs_e = IndexExpr(
                    lhs_e.tensor,
                    [
                        ix if (ix is None or isinstance(ix, SliceRange) or _is_k_gather_slice(ix)) else sp(ix)
                        for ix in lhs_e.indices
                    ],
                    lhs_e.transposed,
                )
            if isinstance(rhs_e, IndexExpr):
                rhs_e = IndexExpr(
                    rhs_e.tensor,
                    [
                        ix if (ix is None or isinstance(ix, SliceRange) or _is_k_gather_slice(ix)) else sp(ix)
                        for ix in rhs_e.indices
                    ],
                    rhs_e.transposed,
                )
            return ContractExpr(rhs.node_id, lhs_e, rhs_e)
        if isinstance(rhs, ContractSp24Expr):
            def _sp_idx(ie: Expr) -> Expr:
                if isinstance(ie, IndexExpr):
                    return IndexExpr(ie.tensor, [None if ix is None else sp(ix) for ix in ie.indices], ie.transposed)
                return ie
            return ContractSp24Expr(rhs.node_id, _sp_idx(rhs.a_nz), _sp_idx(rhs.a_meta), _sp_idx(rhs.b))
        if isinstance(rhs, SortExpr):
            return SortExpr(rhs.op, sp(rhs.expr))
        if isinstance(rhs, OracleCallExpr):
            return OracleCallExpr(rhs.oracle, sp(rhs.arg))
        if isinstance(rhs, TupleExpr):
            return TupleExpr([sp(el) for el in rhs.elems])
        return rhs

    def _rename_lv_expr(ex: Expr, rmap: Dict[str, str]) -> Expr:
        if not rmap:
            return ex
        if isinstance(ex, VarRef):
            return VarRef(rmap.get(ex.name, ex.name))
        if isinstance(ex, (NumLit, AbsentExpr, PermuteExpr)):
            return ex
        if isinstance(ex, UnaryOp):
            return UnaryOp(ex.op, _rename_lv_expr(ex.arg, rmap))
        if isinstance(ex, BinOp):
            return BinOp(ex.op, _rename_lv_expr(ex.lhs, rmap), _rename_lv_expr(ex.rhs, rmap))
        if isinstance(ex, MaskExpr):
            return MaskExpr(
                _rename_lv_expr(ex.cond, rmap),
                _rename_lv_expr(ex.true_val, rmap),
                _rename_lv_expr(ex.false_val, rmap),
            )
        if isinstance(ex, ClampExpr):
            return ClampExpr(
                _rename_lv_expr(ex.expr, rmap),
                _rename_lv_expr(ex.lo, rmap),
                _rename_lv_expr(ex.hi, rmap),
            )
        if isinstance(ex, BitOpExpr):
            return BitOpExpr(ex.op, [_rename_lv_expr(a_e, rmap) for a_e in ex.args])
        if isinstance(ex, IndexExpr):
            tn = rmap.get(ex.tensor, ex.tensor)
            return IndexExpr(tn, [None if ix is None else _rename_lv_expr(ix, rmap) for ix in ex.indices], ex.transposed)
        if isinstance(ex, GatherExpr):
            tn = rmap.get(ex.tensor, ex.tensor)
            return GatherExpr(tn, [_rename_lv_expr(ix, rmap) for ix in ex.indices])
        if isinstance(ex, SafeIdxExpr):
            return SafeIdxExpr(ex.op, _rename_lv_expr(ex.expr, rmap), ex.bound_dim)
        if isinstance(ex, RandExpr):
            return RandExpr(
                ex.op,
                _rename_lv_expr(ex.seed, rmap),
                _rename_lv_expr(ex.stream, rmap),
                _rename_lv_expr(ex.step, rmap),
                ex.bound_dim,
            )
        if isinstance(ex, PopOpExpr):
            tn = rmap.get(ex.tensor, ex.tensor)
            return PopOpExpr(ex.op, tn, None if ex.arg is None else _rename_lv_expr(ex.arg, rmap))
        if isinstance(ex, ContractExpr):
            return ContractExpr(ex.node_id, _rename_lv_expr(ex.lhs, rmap), _rename_lv_expr(ex.rhs, rmap))
        if isinstance(ex, ContractSp24Expr):
            return ContractSp24Expr(
                ex.node_id,
                _rename_lv_expr(ex.a_nz, rmap),
                _rename_lv_expr(ex.a_meta, rmap),
                _rename_lv_expr(ex.b, rmap),
            )
        if isinstance(ex, BlockScaleExpr):
            return BlockScaleExpr(_rename_lv_expr(ex.expr, rmap), _rename_lv_expr(ex.scale, rmap), ex.block_size)
        if isinstance(ex, SliceRange):
            return SliceRange(
                None if ex.start is None else _rename_lv_expr(ex.start, rmap),
                None if ex.stop is None else _rename_lv_expr(ex.stop, rmap),
                None if ex.step is None else _rename_lv_expr(ex.step, rmap),
            )
        if isinstance(ex, OuterExpr):
            return OuterExpr(_rename_lv_expr(ex.lhs, rmap), _rename_lv_expr(ex.rhs, rmap))
        if isinstance(ex, SortExpr):
            return SortExpr(ex.op, _rename_lv_expr(ex.expr, rmap))
        if isinstance(ex, OracleCallExpr):
            return OracleCallExpr(ex.oracle, _rename_lv_expr(ex.arg, rmap))
        if isinstance(ex, TupleExpr):
            return TupleExpr([_rename_lv_expr(el, rmap) for el in ex.elems])
        if isinstance(ex, LetExpr):
            inner_rmap = dict(rmap)
            new_sts: List[LetStmt] = []
            for st in ex.stmts:
                new_sts.append(LetStmt(list(st.targets), _rename_lv_expr(st.rhs, inner_rmap)))
                for tgt in st.targets:
                    inner_rmap.pop(tgt, None)
            return LetExpr(new_sts, _rename_lv_expr(ex.result, inner_rmap))
        return ex

    def _materialize_lazy(
        ex: Expr,
        min_depth: int,
        *,
        extra_depth: Optional[int] = None,
        excl_lvs: FrozenSet[str] = frozenset(),
    ) -> Expr:
        """Bind all branch-local SSA `lv_*` definitions reachable from `ex` whose depth
        qualifies into a semantics-preserving `LetExpr` (zero eager hoisting)."""
        if not lazy_defs:
            return ex
        direct = _collect_free_lvs(ex)
        if not direct:
            return ex

        def _qualifies(nm: str) -> bool:
            _, _, dd, _ = lazy_defs[nm]
            if dd >= min_depth:
                return True
            if extra_depth is not None and dd == extra_depth and nm not in excl_lvs:
                return True
            return False

        needed: Set[str] = set()
        queue: List[str] = [nm for nm in direct if _qualifies(nm)]
        while queue:
            nm = queue.pop()
            if nm in needed:
                continue
            needed.add(nm)
            _, deps, _, _ = lazy_defs[nm]
            for dep in deps:
                if dep not in needed and _qualifies(dep):
                    queue.append(dep)
        if not needed:
            return ex

        ordered = sorted(needed, key=lambda nm: lazy_defs[nm][3])
        # Guarantee globally unique SSA names if any `lv` is materialised in >1 branch
        rmap: Dict[str, str] = {}
        for nm in ordered:
            if nm in materialized_lvs:
                rmap[nm] = fresh("lv")
            else:
                materialized_lvs.add(nm)
        if rmap:
            stmts_out: List[LetStmt] = []
            for nm in ordered:
                st = lazy_defs[nm][0]
                new_nm = rmap.get(nm, nm)
                stmts_out.append(LetStmt([new_nm], _rename_lv_expr(st.rhs, rmap)))
            res_out = _rename_lv_expr(ex, rmap)
        else:
            stmts_out = [lazy_defs[nm][0] for nm in ordered]
            res_out = ex

        # Flatten directly nested `LetExpr(outer_stmts, LetExpr(inner_stmts, inner_res))`
        if isinstance(res_out, LetExpr):
            return LetExpr(stmts_out + list(res_out.stmts), res_out.result)
        return LetExpr(stmts_out, res_out)

    def _materialize_branch(branch_expr: Expr, excl_exprs: Sequence[Expr] = ()) -> Expr:
        """Materialise branch-local bindings for a lazy branch (`mask`, `&&`, `||`)."""
        if not lazy_defs:
            return branch_expr
        min_d = lazy_depth + 1
        if lazy_depth >= 1:
            excl_set: Set[str] = set()
            for ee in excl_exprs:
                excl_set.update(_collect_free_lvs(ee))
            return _materialize_lazy(
                branch_expr, min_d, extra_depth=lazy_depth, excl_lvs=frozenset(excl_set)
            )
        return _materialize_lazy(branch_expr, min_d)

    def emit_let(rhs: Expr, bank: str, dst: int, *, dim: Optional[str] = None, extra: Any = None) -> Expr:
        if lazy_depth > 0:
            # Strict lazy-scope invariant: NEVER hoist an instruction inside `lazy_depth > 0`
            # to an eager `LetStmt`, and NEVER silently drop overflowing expressions!
            # `mat`/`view` cannot live inside `LetExpr`; every other overflowing expression
            # spills into semantics-preserving branch-local SSA `lazy_defs` bindings.
            if bank in ("mat", "view"):
                return NumLit(0.0)
            if _v2_expr_within_limits(rhs, MAX_LAZY_EXPR_NODES, MAX_LAZY_EXPR_HEIGHT):
                ref: Expr = rhs
            else:
                rhs_small = _spill_direct_children(rhs, lazy_depth)
                lvn = _add_lazy_def(rhs_small, lazy_depth)
                ref = VarRef(lvn)
        else:
            rhs_mat = _materialize_lazy(rhs, min_depth=1)
            vn = fresh("v")
            stack[-1].stmts.append(LetStmt([vn], rhs_mat))
            let_defs[vn] = rhs_mat
            ref = VarRef(vn)
        if bank == "f":
            regs.f_slots[dst % max_f] = ref
        elif bank == "i":
            regs.i_slots[dst % MAX_I_SLOTS] = ref
        elif bank == "b":
            regs.b_slots[dst % max_b] = ref
        elif bank == "idx" and dim is not None:
            regs.idx_slots.setdefault(dim, {})[dst % MAX_IDX_SLOTS] = ref
            regs.i_slots[IDX_I_MIRROR_BASE + (dst % MAX_IDX_SLOTS)] = ref
        elif bank == "vec" and dim is not None:
            regs.vec_slots.setdefault(dim, {})[dst % MAX_VEC_SLOTS] = ref
        elif bank == "ivec" and dim is not None:
            regs.ivec_slots.setdefault(dim, {})[dst % MAX_VEC_SLOTS] = ref
        elif bank == "mat" and extra is not None:
            regs.mat_slots[dst % MAX_MAT_SLOTS] = (ref, extra[0], extra[1])
        elif bank == "view" and extra is not None:
            regs.view_slots[dst % MAX_VIEW_SLOTS] = (ref, extra[0], extra[1])
        elif bank == "opt" and extra is not None:
            regs.opt_slots[dst % max_opt] = (ref, extra)
        elif bank == "lse":
            regs.lse_slots[dst % max_f] = ref
        return ref

    def _build_tensor_indices(shape: List[str], sels: Sequence[int]) -> Optional[List[Expr]]:
        if not sels:
            return [] if not shape else None
        wt_b = {
            fr.wt_iter_var: fr.max_iters
            for fr in stack
            if fr.kind == "while_tile" and fr.wt_iter_var is not None
        }
        idxs: List[Expr] = []
        for ax, dsym in enumerate(shape):
            sel = sels[ax] if ax < len(sels) else sels[ax % len(sels)]
            ix = regs.get_idx(dsym, sel, wt_bounds=wt_b)
            if ix is None:
                return None
            idxs.append(ix)
        return idxs

    def _default_fold_result(fr: _V2Frame) -> Expr:
        comps = fr.monoid_comps
        elems: List[Expr] = []
        for comp in comps:
            if comp == "OnlineSoftmax":
                assert fr.monoid_vec_dim is not None
                sc = regs.get_f(0)
                ve = regs.get_vec(fr.monoid_vec_dim, 0)
                if ve is None:
                    # Try to build a slice from any input tensor whose last dim == vec_dim
                    for p in read_tensors:
                        if p.dtype in FLOAT_DTYPES and p.shape[-1] == fr.monoid_vec_dim:
                            pref = _build_tensor_indices(p.shape[:-1], (0, 0, 0, 0))
                            if pref is not None:
                                ve = IndexExpr(p.name, list(pref) + [None])
                                break
                if ve is None:
                    # Should never happen if enter_tile_fold checks vec_dim availability
                    return NumLit(0.0)
                elems.extend([UnaryOp("lift_lse", sc), ve])
            elif comp == "SumVec":
                assert fr.monoid_vec_dim is not None
                ve = regs.get_vec(fr.monoid_vec_dim, 0)
                if ve is None:
                    for p in read_tensors:
                        if p.dtype in FLOAT_DTYPES and p.shape[-1] == fr.monoid_vec_dim:
                            pref = _build_tensor_indices(p.shape[:-1], (0, 0, 0, 0))
                            if pref is not None:
                                ve = IndexExpr(p.name, list(pref) + [None])
                                break
                assert ve is not None
                elems.append(ve)
            elif comp == "OnlineLSE":
                elems.append(UnaryOp("lift_lse", regs.get_f(0)))
            else:
                elems.append(regs.get_f(0))
        return _materialize_lazy(elems[0] if len(elems) == 1 else TupleExpr(elems), min_depth=1)

    def _close_top_frame() -> None:
        nonlocal regs
        _clear_cv_state()
        if len(stack) <= 1:
            return
        fr = stack.pop()
        # Evaluate fallback fold result BEFORE restoring outer regs so the fold loop var is in scope!
        fold_res_expr: Optional[Expr] = None
        if fr.kind in ("tile_fold", "scan_fold"):
            fold_res_expr = fr.fold_result if fr.fold_result is not None else _default_fold_result(fr)
        if fr.saved_regs is not None:
            regs = fr.saved_regs

        if fr.kind == "par":
            if active_par_dims:
                active_par_dims.pop()
            if fr.stmts:
                stack[-1].stmts.append(ParStmt(fr.node_id, fr.var_name, fr.bound, fr.stmts))
        elif fr.kind == "for":
            if fr.stmts:
                stack[-1].stmts.append(ForStmt(fr.node_id, fr.var_name, fr.bound, fr.stmts))
        elif fr.kind == "if":
            assert fr.cond is not None
            tb = fr.then_stmts if fr.in_else else fr.stmts
            eb = fr.stmts if fr.in_else else []
            assert tb is not None
            if tb or eb:
                stack[-1].stmts.append(IfStmt(fr.node_id, fr.cond, tb, eb))
        elif fr.kind == "while_tile":
            assert fr.cond is not None
            if fr.wt_carry_inits:
                upds = list(fr.wt_carry_updates)
                while len(upds) < len(fr.wt_carry_inits):
                    cn = fr.wt_carry_inits[len(upds)][0]
                    upds.append((cn, VarRef(cn)))
                stack[-1].stmts.append(WhileTileStmt(
                    fr.node_id, fr.cond, max(1, fr.max_iters), fr.stmts,
                    iter_var=fr.wt_iter_var,
                    carry_inits=list(fr.wt_carry_inits),
                    carry_updates=upds,
                ))
                for cn, bank, dst_sl in fr.wt_carry_meta:
                    if bank == "i":
                        regs.i_slots[dst_sl % MAX_I_SLOTS] = VarRef(cn)
                    else:
                        regs.f_slots[dst_sl % max_f] = VarRef(cn)
            elif fr.stmts:
                stack[-1].stmts.append(WhileTileStmt(
                    fr.node_id, fr.cond, max(1, fr.max_iters), fr.stmts,
                    iter_var=fr.wt_iter_var,
                ))
        elif fr.kind in ("tile_fold", "scan_fold"):
            assert fold_res_expr is not None
            res_expr = fold_res_expr
            st_types = _monoid_state_types_for(fr.monoid_comps, fr.monoid_vec_dim)
            if fr.kind == "scan_fold":
                st_types = [f"ivec:{fr.bound}" if t == "i32" else f"vec:{fr.bound}" for t in st_types]
            tgts = [fresh("v") for _ in st_types]
            if fr.kind == "tile_fold":
                fold_expr: Expr = TileFoldExpr(
                    fr.node_id, fr.var_name, fr.bound, fr.monoid_name, fr.stmts, res_expr
                )
            else:
                fold_expr = ScanFoldExpr(
                    fr.node_id, fr.var_name, fr.bound, fr.monoid_name, fr.stmts, res_expr,
                    reset_cond=fr.fold_reset_cond,
                )
            stack[-1].stmts.append(LetStmt(tgts, fold_expr))
            # Bind outputs into outer register banks starting at `fold_dst_base`
            for off_k, (tgt, ty) in enumerate(zip(tgts, st_types)):
                ref = VarRef(tgt)
                sl = fr.fold_dst_base + off_k
                if ty == "f32":
                    regs.f_slots[sl % max_f] = ref
                elif ty == "i32":
                    regs.i_slots[sl % MAX_I_SLOTS] = ref
                elif ty.startswith("vec:"):
                    regs.vec_slots.setdefault(ty[4:], {})[sl % MAX_VEC_SLOTS] = ref
                elif ty.startswith("ivec:"):
                    regs.ivec_slots.setdefault(ty[5:], {})[sl % MAX_VEC_SLOTS] = ref

    def _can_produce_vec_dim(vdim: str, extra_dim: Optional[str] = None) -> bool:
        if regs.vec_slots.get(vdim):
            return True
        for p in read_tensors:
            if p.dtype in FLOAT_DTYPES and p.shape[-1] == vdim:
                ok = True
                for d in p.shape[:-1]:
                    if not d.isdigit() and d != extra_dim and not regs.idx_slots.get(d):
                        ok = False
                        break
                if ok:
                    return True
        return False

    # Process raw bytes in fixed 6-byte instruction words (zero stride drift!)
    raw = [int(b) & 0xFF for b in genes]
    if len(raw) % V2_WORD_BYTES != 0:
        raw.extend([0] * (V2_WORD_BYTES - (len(raw) % V2_WORD_BYTES)))

    for pos in range(0, len(raw), V2_WORD_BYTES):
        local_id, subop, dst, a, b, c = raw[pos : pos + V2_WORD_BYTES]
        entry = idict.lookup_active(local_id)
        if entry is None:
            # Preserved neutral NOP (never shifts byte offsets or other instructions!)
            continue
        op = entry.op_name

        # ---- Lazy Expression Scope & Control Flow / Reduction Frames ----
        if op == "lazy_expr":
            if (subop % 2) == 0:
                lazy_depth += 1
            else:
                lazy_depth = max(0, lazy_depth - 1)
            continue

        if op == "end_block":
            lazy_depth = 0
            if len(stack) > 1:
                _close_top_frame()
            continue

        if op == "else_branch":
            lazy_depth = 0
            _clear_cv_state()
            if len(stack) > 1 and stack[-1].kind == "if" and not stack[-1].in_else:
                fr = stack[-1]
                fr.then_stmts = fr.stmts
                fr.stmts = []
                fr.in_else = True
                assert fr.saved_regs is not None
                regs = fr.saved_regs.snapshot()
            continue

        if op == "enter_par":
            lazy_depth = 0
            _clear_cv_state()
            if not in_fold() and len(stack) - 1 < MAX_V2_NESTING and dims:
                d = dims[a % len(dims)]
                vn = fresh("p")
                saved = regs.snapshot()
                regs.idx_slots.setdefault(d, {})[dst % MAX_IDX_SLOTS] = VarRef(vn)
                regs.i_slots[b % MAX_I_SLOTS] = VarRef(vn)
                active_par_dims.append(d)
                stack.append(_V2Frame(kind="par", stmts=[], saved_regs=saved, node_id=vn, var_name=vn, bound=d))
            continue

        if op == "enter_for":
            lazy_depth = 0
            _clear_cv_state()
            if not in_fold() and len(stack) - 1 < MAX_V2_NESTING and for_bounds:
                bd = for_bounds[a % len(for_bounds)]
                vn = fresh("l")
                saved = regs.snapshot()
                if bd in dim_set:
                    regs.idx_slots.setdefault(bd, {})[dst % MAX_IDX_SLOTS] = VarRef(vn)
                regs.i_slots[b % MAX_I_SLOTS] = VarRef(vn)
                stack.append(_V2Frame(kind="for", stmts=[], saved_regs=saved, node_id=vn, var_name=vn, bound=bd))
            continue

        if op == "enter_if":
            lazy_depth = 0
            _clear_cv_state()
            if not in_fold() and len(stack) - 1 < MAX_V2_NESTING:
                cond_e = _materialize_lazy(regs.get_b(a), min_depth=1)
                saved = regs.snapshot()
                stack.append(_V2Frame(kind="if", stmts=[], saved_regs=saved, node_id=fresh("i"), cond=cond_e))
            continue

        if op == "enter_while_tile":
            lazy_depth = 0
            _clear_cv_state()
            if subop == 2:
                # Extended while_tile header: optional iter_var + carries + inner cond
                if not in_fold() and len(stack) - 1 < MAX_V2_NESTING:
                    mi = max(1, ((b & 0xFF) << 8) | (c & 0xFF))
                    saved = regs.snapshot()
                    iv_name: Optional[str] = None
                    if a & 1:
                        iv_name = fresh("wt_i")
                        regs.i_slots[dst % MAX_I_SLOTS] = VarRef(iv_name)
                    stack.append(_V2Frame(
                        kind="while_tile", stmts=[], saved_regs=saved, node_id=fresh("wt"),
                        cond=BinOp("==", NumLit(0.0), NumLit(0.0)), max_iters=mi,
                        wt_iter_var=iv_name, wt_cond_set=False,
                    ))
            elif subop == 3:
                # Declare loop-carried variable in current while_tile header
                if (
                    len(stack) > 1
                    and stack[-1].kind == "while_tile"
                    and not stack[-1].stmts
                    and not stack[-1].wt_cond_set
                    and len(stack[-1].wt_carry_inits) < 16
                    and stack[-1].saved_regs is not None
                ):
                    fr = stack[-1]
                    bank = "i" if (a % 2) == 1 else "f"
                    raw_init = fr.saved_regs.get_i(b) if bank == "i" else fr.saved_regs.get_f(b)
                    init_e = _materialize_lazy(raw_init, min_depth=1)
                    cn = fresh("wc")
                    fr.wt_carry_inits.append((cn, init_e))
                    fr.wt_carry_meta.append((cn, bank, dst))
                    if bank == "i":
                        regs.i_slots[dst % MAX_I_SLOTS] = VarRef(cn)
                    else:
                        regs.f_slots[dst % max_f] = VarRef(cn)
            elif subop == 4:
                # Bind condition inside current while_tile (sees iter_var + carry vars!)
                if len(stack) > 1 and stack[-1].kind == "while_tile" and not stack[-1].wt_cond_set:
                    fr = stack[-1]
                    fr.cond = _materialize_lazy(regs.get_b(a), min_depth=1)
                    fr.wt_cond_set = True
            elif subop == 5:
                # Record next continue_with carry update inside current while_tile
                if (
                    len(stack) > 1
                    and stack[-1].kind == "while_tile"
                    and len(stack[-1].wt_carry_updates) < len(stack[-1].wt_carry_inits)
                ):
                    fr = stack[-1]
                    c_idx = len(fr.wt_carry_updates)
                    cn, bank, _ = fr.wt_carry_meta[c_idx]
                    raw_upd = regs.get_i(a) if bank == "i" else regs.get_f(a)
                    upd_e = _materialize_lazy(raw_upd, min_depth=1)
                    fr.wt_carry_updates.append((cn, upd_e))
            else:
                if not in_fold() and len(stack) - 1 < MAX_V2_NESTING:
                    cond_e = _materialize_lazy(regs.get_b(a), min_depth=1)
                    if (subop % 2) == 0:
                        mi = (b % 64) + 1
                    else:
                        mi = max(1, ((b & 0xFF) << 8) | (c & 0xFF))
                    saved = regs.snapshot()
                    stack.append(_V2Frame(kind="while_tile", stmts=[], saved_regs=saved, node_id=fresh("wt"), cond=cond_e, max_iters=mi, wt_cond_set=True))
            continue

        if op == "enter_tile_fold":
            lazy_depth = 0
            _clear_cv_state()
            if not in_fold() and len(stack) - 1 < MAX_V2_NESTING and dims:
                bd = dims[a % len(dims)]
                m_name, m_comps, m_vdim, m_tk = _resolve_monoid_spec(subop, b, c, dims, for_scan=False)
                # Type-compatible hierarchical fallback if vector monoid dim has no accessible vec
                if m_vdim is not None and not _can_produce_vec_dim(m_vdim, extra_dim=bd):
                    m_name, m_comps, m_vdim, m_tk = "Sum", ("Sum",), None, None
                vn = fresh("f")
                saved = regs.snapshot()
                regs.idx_slots.setdefault(bd, {})[0] = VarRef(vn)
                regs.i_slots[MAX_I_SLOTS - 1] = VarRef(vn)
                stack.append(_V2Frame(
                    kind="tile_fold", stmts=[], saved_regs=saved, node_id=vn,
                    var_name=vn, bound=bd, monoid_name=m_name, monoid_comps=m_comps,
                    monoid_vec_dim=m_vdim, monoid_topk_k=m_tk, fold_dst_base=dst,
                ))
            continue

        if op == "enter_scan_fold":
            lazy_depth = 0
            _clear_cv_state()
            if not in_fold() and len(stack) - 1 < MAX_V2_NESTING and dims:
                bd = dims[a % len(dims)]
                m_name, m_comps, m_vdim, m_tk = _resolve_monoid_spec(subop & 0x07, b, c, dims, for_scan=True)
                has_reset = bool(subop & 0x80)
                vn = fresh("sf")
                saved = regs.snapshot()
                regs.idx_slots.setdefault(bd, {})[0] = VarRef(vn)
                regs.i_slots[MAX_I_SLOTS - 1] = VarRef(vn)
                rst_c = _materialize_lazy(regs.get_b(c), min_depth=1) if has_reset else None
                stack.append(_V2Frame(
                    kind="scan_fold", stmts=[], saved_regs=saved, node_id=vn,
                    var_name=vn, bound=bd, monoid_name=m_name, monoid_comps=m_comps,
                    monoid_vec_dim=m_vdim, monoid_topk_k=m_tk, fold_dst_base=dst,
                    fold_reset_cond=rst_c,
                ))
            continue

        if op == "fold_yield":
            if stack[-1].kind in ("tile_fold", "scan_fold"):
                fr = stack[-1]
                # subop == 7: scan_fold reset_cond (inlined to avoid referencing body let-vars)
                if subop == 7 and fr.kind == "scan_fold":
                    fr.fold_reset_cond = _materialize_lazy(_inline_frame_lets(regs.get_b(a), fr.stmts), min_depth=1)
                    continue
                comps = fr.monoid_comps
                # subop == 6: optional/absent-guarded result from opt_slots
                if subop == 6 and (a % max_opt) in regs.opt_slots:
                    opt_e, opt_ty = regs.opt_slots[a % max_opt]
                    if comps == ("OnlineSoftmax",) and opt_ty == f"softmax:{fr.monoid_vec_dim}":
                        fr.fold_result = _materialize_lazy(opt_e, min_depth=1)
                        continue
                    if comps == ("SumVec",) and opt_ty == f"vec:{fr.monoid_vec_dim}":
                        fr.fold_result = _materialize_lazy(opt_e, min_depth=1)
                        continue
                    if len(comps) == 1 and comps[0] == "OnlineLSE" and opt_ty == "f32":
                        fr.fold_result = _materialize_lazy(UnaryOp("lift_lse", opt_e), min_depth=1)
                        continue
                    if len(comps) == 1 and comps[0] not in ("OnlineSoftmax", "SumVec", "OnlineLSE") and opt_ty == "f32":
                        fr.fold_result = _materialize_lazy(opt_e, min_depth=1)
                        continue
                if comps == ("OnlineSoftmax",):
                    assert fr.monoid_vec_dim is not None
                    ve = regs.get_vec(fr.monoid_vec_dim, b)
                    if ve is not None:
                        if subop == 1 and (a % max_opt) in regs.opt_slots and regs.opt_slots[a % max_opt][1] == "f32":
                            sc_e: Expr = UnaryOp("lift_lse", regs.opt_slots[a % max_opt][0])
                        elif subop == 2 and (a % max_f) in regs.lse_slots:
                            sc_e = regs.lse_slots[a % max_f]
                        else:
                            sc_e = UnaryOp("lift_lse", regs.get_f(a))
                        res_t: Expr = TupleExpr([sc_e, ve])
                        if subop == 3:
                            cond_y = _materialize_lazy(regs.get_b(c), min_depth=1)
                            res_t = MaskExpr(cond_y, _materialize_lazy(res_t, min_depth=1), AbsentExpr())
                        else:
                            res_t = _materialize_lazy(res_t, min_depth=1)
                        fr.fold_result = res_t
                elif comps == ("SumVec",):
                    assert fr.monoid_vec_dim is not None
                    ve = regs.get_vec(fr.monoid_vec_dim, a)
                    if ve is not None:
                        if subop == 3:
                            fr.fold_result = MaskExpr(
                                _materialize_lazy(regs.get_b(c), min_depth=1),
                                _materialize_lazy(ve, min_depth=1),
                                AbsentExpr(),
                            )
                        else:
                            fr.fold_result = _materialize_lazy(ve, min_depth=1)
                elif len(comps) == 1:
                    if comps[0] == "OnlineLSE":
                        if subop == 2 and (a % max_f) in regs.lse_slots:
                            fr.fold_result = _materialize_lazy(regs.lse_slots[a % max_f], min_depth=1)
                        elif subop == 1 and (a % max_opt) in regs.opt_slots and regs.opt_slots[a % max_opt][1] == "f32":
                            fr.fold_result = _materialize_lazy(UnaryOp("lift_lse", regs.opt_slots[a % max_opt][0]), min_depth=1)
                        else:
                            fr.fold_result = _materialize_lazy(UnaryOp("lift_lse", regs.get_f(a)), min_depth=1)
                    else:
                        if subop == 1 and (a % max_opt) in regs.opt_slots and regs.opt_slots[a % max_opt][1] == "f32":
                            fr.fold_result = _materialize_lazy(regs.opt_slots[a % max_opt][0], min_depth=1)
                        else:
                            fr.fold_result = _materialize_lazy(regs.get_f(a), min_depth=1)
                else:
                    # N-ary Product monoid yield
                    sels = (a, b, c)
                    elems: List[Expr] = []
                    for idx_c, comp in enumerate(comps):
                        s_i = sels[idx_c % 3]
                        if comp == "OnlineLSE":
                            if (subop & (1 << idx_c)) and (s_i % max_f) in regs.lse_slots:
                                elems.append(_materialize_lazy(regs.lse_slots[s_i % max_f], min_depth=1))
                            else:
                                elems.append(_materialize_lazy(UnaryOp("lift_lse", regs.get_f(s_i)), min_depth=1))
                        else:
                            elems.append(_materialize_lazy(regs.get_f(s_i), min_depth=1))
                    fr.fold_result = TupleExpr(elems)
            continue

        if op == "lift_lse":
            if subop == 1 and (a % max_opt) in regs.opt_slots and regs.opt_slots[a % max_opt][1] == "f32":
                emit_let(UnaryOp("lift_lse", regs.opt_slots[a % max_opt][0]), "lse", dst)
            else:
                emit_let(UnaryOp("lift_lse", regs.get_f(a)), "lse", dst)
            continue

        # ---- Scalar Arithmetic ----
        if op == "add_f":
            emit_let(BinOp("+", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "sub_f":
            emit_let(BinOp("-", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "mul_f":
            emit_let(BinOp("*", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "div_f":
            emit_let(BinOp("/", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "max_f":
            emit_let(BinOp("max", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "min_f":
            emit_let(BinOp("min", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "pow_f":
            emit_let(BinOp("pow", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "clamp_f":
            emit_let(ClampExpr(regs.get_f(a), regs.get_f(b), regs.get_f(c)), "f", dst); continue
        if op == "neg_f":
            emit_let(UnaryOp("-", regs.get_f(a)), "f", dst); continue
        if op == "abs_f":
            emit_let(UnaryOp("abs", regs.get_f(a)), "f", dst); continue
        if op == "const_f":
            val = float(f_consts[a % len(f_consts)]) if (subop % 2 == 0) else _decode_inline_float(a, b)
            emit_let(NumLit(val), "f", dst); continue

        # ---- Stable Nonlinearities & Rounding ----
        _UNARY_MAP = {
            "exp_f": "exp", "log_f": "log", "log1p_f": "log1p", "expm1_f": "expm1",
            "sqrt_f": "sqrt", "rsqrt_f": "rsqrt", "tanh_f": "tanh", "sigmoid_f": "sigmoid",
            "softplus_f": "softplus", "logsigmoid_f": "logsigmoid", "erf_f": "erf",
            "sin_f": "sin", "cos_f": "cos", "floor_f": "floor", "ceil_f": "ceil",
            "round_f": "round", "trunc_f": "trunc",
            "cast_f16": "f16", "cast_bf16": "bf16", "cast_f8e4m3": "f8e4m3", "cast_f8e5m2": "f8e5m2",
            "cast_f4e2m1": "f4e2m1",
            "stop_grad": "stop_grad",
        }
        if op in _UNARY_MAP:
            emit_let(UnaryOp(_UNARY_MAP[op], regs.get_f(a)), "f", dst); continue

        if op == "cast_f32":
            src_e = regs.get_i(a) if (subop % 2 == 0) else regs.get_f(a)
            emit_let(UnaryOp("f32", src_e), "f", dst); continue
        if op == "cast_i32":
            emit_let(UnaryOp("i32", regs.get_f(a)), "i", dst); continue
        if op in ("cast_i8", "cast_u8"):
            src_e = regs.get_i(a) if (subop % 2 == 1) else regs.get_f(a)
            emit_let(UnaryOp("i8" if op == "cast_i8" else "u8", src_e), "i", dst); continue
        if op == "e8m0_scale":
            emit_let(UnaryOp("e8m0_scale", regs.get_i(a)), "f", dst); continue
        if op in ("unpack_i4_lo", "unpack_i4_hi"):
            emit_let(UnaryOp(op, regs.get_i(a)), "i", dst); continue
        if op in ("unpack_f4_lo", "unpack_f4_hi"):
            emit_let(UnaryOp(op, regs.get_i(a)), "f", dst); continue
        if op == "quant_i8":
            emit_let(BinOp("quant_i8", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op in ("quant_f8e4m3", "quant_f8e5m2", "quant_f4e2m1"):
            emit_let(BinOp(op, regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "dequant":
            lhs_dq = regs.get_i(a) if (subop % 2 == 1) else regs.get_f(a)
            emit_let(BinOp("dequant", lhs_dq, regs.get_f(b)), "f", dst); continue
        if op == "dequant_mxfp4":
            rhs_mx = regs.get_f(b) if (subop % 2 == 1) else regs.get_i(b)
            emit_let(BinOp("dequant_mxfp4", regs.get_f(a), rhs_mx), "f", dst); continue
        if op == "dequant_nvfp4":
            emit_let(BinOp("dequant_nvfp4", regs.get_f(a), regs.get_f(b)), "f", dst); continue
        if op == "pack_i4x2":
            emit_let(BinOp("pack_i4x2", regs.get_f(a), regs.get_f(b)), "i", dst); continue
        if op == "pack_f4e2m1x2":
            emit_let(BinOp("pack_f4e2m1x2", regs.get_f(a), regs.get_f(b)), "i", dst); continue
        if op == "straight_through":
            emit_let(BinOp("straight_through", regs.get_f(a), regs.get_f(b)), "f", dst); continue

        # ---- Integer & Bitwise Operations ----
        if op == "add_i":
            emit_let(UnaryOp("i32", BinOp("+", regs.get_i(a), regs.get_i(b))), "i", dst); continue
        if op == "sub_i":
            emit_let(UnaryOp("i32", BinOp("-", regs.get_i(a), regs.get_i(b))), "i", dst); continue
        if op == "mul_i":
            emit_let(UnaryOp("i32", BinOp("*", regs.get_i(a), regs.get_i(b))), "i", dst); continue
        if op == "floordiv_i":
            emit_let(BinOp("floordiv", regs.get_i(a), regs.get_i(b)), "i", dst); continue
        if op == "mod_i":
            if subop == 1 and dims:
                d = dims[b % len(dims)]
                emit_let(BinOp("mod", regs.get_i(a), VarRef(d)), "idx", dst, dim=d)
            else:
                emit_let(BinOp("mod", regs.get_i(a), regs.get_i(b)), "i", dst)
            continue
        if op in ("bit_and", "bit_or", "bit_xor", "shl", "shr"):
            emit_let(BinOp(op, regs.get_i(a), regs.get_i(b)), "i", dst); continue
        if op == "bit_not":
            emit_let(UnaryOp("bit_not", regs.get_i(a)), "i", dst); continue
        if op == "popc_u32":
            src_p = regs.get_f(a) if (subop % 2 == 1) else regs.get_i(a)
            emit_let(UnaryOp("popc", src_p), "i", dst); continue
        if op == "bfe_u32":
            if subop == 1:
                emit_let(UnaryOp("u32", regs.get_i(a)), "i", dst)
            elif subop == 2:
                emit_let(UnaryOp("u32", regs.get_f(a)), "i", dst)
            else:
                emit_let(BitOpExpr("bfe", [regs.get_i(a), regs.get_i(b), regs.get_i(c)]), "i", dst)
            continue
        if op == "bfi_u32":
            emit_let(BitOpExpr("bfi", [regs.get_i(a), regs.get_i(b), regs.get_i(c), regs.get_i(subop)]), "i", dst); continue
        if op == "fshl_u32":
            emit_let(BitOpExpr("fshl", [regs.get_i(a), regs.get_i(b), regs.get_i(c)]), "i", dst); continue
        if op == "fshr_u32":
            emit_let(BitOpExpr("fshr", [regs.get_i(a), regs.get_i(b), regs.get_i(c)]), "i", dst); continue
        if op == "warp_lut":
            if (subop % 2) == 1:
                emit_let(BitOpExpr("warp_lut", [regs.get_i(a), regs.get_i(b)]), "i", dst)
            else:
                emit_let(BitOpExpr("warp_lut", [regs.get_f(a), regs.get_i(b)]), "f", dst)
            continue
        if op == "const_i":
            ival = int(i_consts[a % len(i_consts)]) if (subop == 0) else _decode_inline_int(subop, a, b, c)
            emit_let(UnaryOp("i32", NumLit(int(ival))), "i", dst); continue

        # ---- Comparisons, Finite Checks & Boolean Logic ----
        if op == "cmp_f":
            emit_let(BinOp(CMP_OPS[subop % len(CMP_OPS)], regs.get_f(a), regs.get_f(b)), "b", dst); continue
        if op == "cmp_i":
            emit_let(BinOp(CMP_OPS[subop % len(CMP_OPS)], regs.get_i(a), regs.get_i(b)), "b", dst); continue
        if op in ("isfinite_f", "isnan_f", "isinf_f"):
            emit_let(UnaryOp(op[:-2], regs.get_f(a)), "b", dst); continue
        if op == "logic_and":
            lhs_b = regs.get_b(a)
            rhs_b = _materialize_branch(regs.get_b(b), excl_exprs=(lhs_b,))
            emit_let(BinOp("&&", lhs_b, rhs_b), "b", dst); continue
        if op == "logic_or":
            lhs_b = regs.get_b(a)
            rhs_b = _materialize_branch(regs.get_b(b), excl_exprs=(lhs_b,))
            emit_let(BinOp("||", lhs_b, rhs_b), "b", dst); continue
        if op == "logic_not":
            emit_let(UnaryOp("!", regs.get_b(a)), "b", dst); continue

        # ---- Select / Mask / Absent ----
        if op == "mask_f":
            c_e = regs.get_b(a)
            t_raw, f_raw = regs.get_f(b), regs.get_f(c)
            t_e = _materialize_branch(t_raw, excl_exprs=(c_e, f_raw))
            f_e = _materialize_branch(f_raw, excl_exprs=(c_e, t_raw))
            emit_let(MaskExpr(c_e, t_e, f_e), "f", dst); continue
        if op == "mask_i":
            c_e = regs.get_b(a)
            t_raw = UnaryOp("i32", regs.get_i(b))
            f_raw = UnaryOp("i32", regs.get_i(c))
            t_e = _materialize_branch(t_raw, excl_exprs=(c_e, f_raw))
            f_e = _materialize_branch(f_raw, excl_exprs=(c_e, t_raw))
            emit_let(MaskExpr(c_e, t_e, f_e), "i", dst); continue
        if op == "mask_vec":
            vdims = regs.available_vec_dims()
            c_e = regs.get_b(a)
            if vdims:
                vd = vdims[subop % len(vdims)]
                v1 = regs.get_vec(vd, b)
                v2 = regs.get_vec(vd, c)
                assert v1 is not None and v2 is not None
                t_e = _materialize_branch(v1, excl_exprs=(c_e, v2))
                f_e = _materialize_branch(v2, excl_exprs=(c_e, v1))
                emit_let(MaskExpr(c_e, t_e, f_e), "vec", dst, dim=vd)
            else:
                t_raw, f_raw = regs.get_f(b), regs.get_f(c)
                t_e = _materialize_branch(t_raw, excl_exprs=(c_e, f_raw))
                f_e = _materialize_branch(f_raw, excl_exprs=(c_e, t_raw))
                emit_let(MaskExpr(c_e, t_e, f_e), "f", dst)
            continue
        if op == "mask_absent":
            c_e = regs.get_b(a)
            if in_fold():
                # subop == 0: scalar f32 mask(..., absent); subop == 1: vec mask(..., absent)
                if subop == 1 and regs.available_vec_dims():
                    vd = regs.available_vec_dims()[c % len(regs.available_vec_dims())]
                    ve = regs.get_vec(vd, b)
                    assert ve is not None
                    emit_let(MaskExpr(c_e, _materialize_branch(ve, excl_exprs=(c_e,)), AbsentExpr()), "opt", dst, extra=f"vec:{vd}")
                else:
                    emit_let(MaskExpr(c_e, _materialize_branch(regs.get_f(b), excl_exprs=(c_e,)), AbsentExpr()), "opt", dst, extra="f32")
            else:
                emit_let(MaskExpr(c_e, _materialize_branch(regs.get_f(b), excl_exprs=(c_e,)), NumLit(0.0)), "f", dst)
            continue
        if op == "absent_val":
            if in_fold():
                regs.opt_slots[dst % max_opt] = (AbsentExpr(), "absent")
            continue

        # ---- Tensor Loads, Slices, Gather, Safe Indexing & Permute Views ----
        if op == "safe_idx":
            if dims:
                d = dims[b % len(dims)]
                sop = SAFE_IDX_OPS[subop % 2]
                src_e = regs.get_i(a) if ((subop >> 1) & 1) == 0 else regs.get_f(a)
                emit_let(SafeIdxExpr(sop, src_e, d), "idx", dst, dim=d)
            continue

        if op == "permute_view":
            nd_tensors = [p for p in read_tensors if len(p.shape) >= 2]
            if nd_tensors:
                p = nd_tensors[a % len(nd_tensors)]
                rk = len(p.shape)
                # Build deterministic permutation of 0..rk-1 from `b` (Lehmer code)
                avail = list(range(rk))
                perm: List[int] = []
                code = b
                for rem in range(rk, 0, -1):
                    idx_p = code % rem
                    code //= rem
                    perm.append(avail.pop(idx_p))
                emit_let(PermuteExpr(p.name, perm), "view", dst, extra=(p.name, perm))
            continue

        if op == "load_tensor":
            if subop & 0x80 and regs.view_slots:
                vkeys = sorted(regs.view_slots.keys())
                vref, base_tn, perm = regs.view_slots[vkeys[(subop & 0x7F) % len(vkeys)]]
                base_p = read_map[base_tn]
                psh = [base_p.shape[ax] for ax in perm]
                idxs = _build_tensor_indices(psh, _unpack_tensor_sels(len(psh), a, b, c))
                if idxs is not None:
                    assert isinstance(vref, VarRef)
                    bank = "f" if base_p.dtype in FLOAT_DTYPES else "i"
                    emit_let(IndexExpr(vref.name, idxs), bank, dst)
                continue
            if read_tensors:
                p = read_tensors[(subop & 0x7F) % len(read_tensors)]
                idxs = _build_tensor_indices(p.shape, _unpack_tensor_sels(len(p.shape), a, b, c))
                if idxs is not None:
                    bank = "f" if p.dtype in FLOAT_DTYPES else "i"
                    emit_let(IndexExpr(p.name, idxs), bank, dst)
            continue

        if op == "load_slice":
            fl_tensors = [p for p in read_tensors if p.dtype in FLOAT_DTYPES and len(p.shape) >= 1]
            if fl_tensors:
                p = fl_tensors[subop % len(fl_tensors)]
                pref = _build_tensor_indices(p.shape[:-1], _unpack_tensor_sels(len(p.shape) - 1, a, b, c))
                if pref is not None:
                    vdim = p.shape[-1]
                    emit_let(IndexExpr(p.name, list(pref) + [None]), "vec", dst, dim=vdim)
            continue

        if op == "gather_tensor":
            if read_tensors:
                p = read_tensors[subop % len(read_tensors)]
                idxs = _build_tensor_indices(p.shape, _unpack_tensor_sels(len(p.shape), a, b, c))
                if idxs is not None:
                    bank = "f" if p.dtype in FLOAT_DTYPES else "i"
                    emit_let(GatherExpr(p.name, idxs), bank, dst)
            continue

        # ---- Contractions, Vector/Matrix Ops & Sorting ----
        if op == "contract":
            if contract_pairs:
                ltn, rtn, _ = contract_pairs[subop % len(contract_pairs)]
                lp, rp = read_map[ltn], read_map[rtn]
                l_sels = (a & 0x0F, (a >> 4) & 0x0F, c & 0x0F, 0)
                r_sels = (b & 0x0F, (b >> 4) & 0x0F, (c >> 4) & 0x0F, 0)
                l_pref = _build_tensor_indices(lp.shape[:-1], l_sels)
                r_pref = _build_tensor_indices(rp.shape[:-1], r_sels)
                if l_pref is not None and r_pref is not None:
                    cid = fresh("c")
                    rhs_c = ContractExpr(
                        cid,
                        IndexExpr(ltn, list(l_pref) + [None]),
                        IndexExpr(rtn, list(r_pref) + [None], transposed=True),
                    )
                    emit_let(rhs_c, "f", dst)
            continue

        if op == "contract_sp24":
            if subop == 0x80:
                pending_sp24_cfg = (
                    a & 0x0F, b & 0x0F, c & 0x0F,
                    dst & 0x03, (dst >> 2) & 0x03, (dst >> 4) & 0x03,
                    bool((dst >> 6) & 1), bool((dst >> 7) & 1),
                )
                continue
            cfg_sp = pending_sp24_cfg
            pending_sp24_cfg = None
            if not sp24_triples:
                emit_let(NumLit(0.0), "f", dst)
                continue
            anz_tn, am_tn, b_tn = sp24_triples[(subop & 0x7F) % len(sp24_triples)]
            anz_p, am_p, b_p = in_map_dec[anz_tn], in_map_dec[am_tn], in_map_dec[b_tn]
            l_sels = (a & 0x0F, (a >> 4) & 0x0F, c & 0x0F, 0)
            r_sels = (b & 0x0F, (b >> 4) & 0x0F, (c >> 4) & 0x0F, 0)
            if cfg_sp is not None:
                am_sels = (cfg_sp[0], cfg_sp[1], cfg_sp[2], 0)
                anz_kax = cfg_sp[3] % len(anz_p.shape)
                am_kax = cfg_sp[4] % len(am_p.shape)
                b_kax = cfg_sp[5] % len(b_p.shape)
                b_trans = cfg_sp[6]
                anz_trans = cfg_sp[7]
            else:
                am_sels = l_sels
                anz_kax = len(anz_p.shape) - 1
                am_kax = len(am_p.shape) - 1
                b_kax = len(b_p.shape) - 1
                b_trans = True
                anz_trans = False
            anz_pref = _build_tensor_indices([d for ax, d in enumerate(anz_p.shape) if ax != anz_kax], l_sels)
            am_pref = _build_tensor_indices([d for ax, d in enumerate(am_p.shape) if ax != am_kax], am_sels)
            b_pref = _build_tensor_indices([d for ax, d in enumerate(b_p.shape) if ax != b_kax], r_sels)
            if anz_pref is not None and am_pref is not None and b_pref is not None:
                anz_idx = IndexExpr(anz_tn, list(anz_pref[:anz_kax]) + [None] + list(anz_pref[anz_kax:]), transposed=anz_trans)
                am_idx = IndexExpr(am_tn, list(am_pref[:am_kax]) + [None] + list(am_pref[am_kax:]))
                b_idx = IndexExpr(b_tn, list(b_pref[:b_kax]) + [None] + list(b_pref[b_kax:]), transposed=b_trans)
                emit_let(ContractSp24Expr(fresh("c"), anz_idx, am_idx, b_idx), "f", dst)
            else:
                emit_let(NumLit(0.0), "f", dst)
            continue

        if op == "contract_view":
            # Lossless composable operand-view builder subops (0x80..0x89)
            if subop == 0x80:
                slot_cv = dst & 0x0F
                sels_cv = ((b >> 4) & 0x0F, c & 0x0F, (c >> 4) & 0x0F)
                trans_cv = bool((b >> 3) & 1)
                if (a & 0x80) and regs.view_slots:
                    vkeys = sorted(regs.view_slots.keys())
                    vref, base_tn, perm = regs.view_slots[vkeys[(a & 0x7F) % len(vkeys)]]
                    base_p = in_map_dec.get(base_tn)
                    if isinstance(vref, VarRef) and base_p is not None and base_p.dtype in CONTRACT_DTYPES_V2 and len(perm) >= 2:
                        psh = [base_p.shape[ax] for ax in perm]
                        k_ax_cv = (b & 0x07) % len(psh)
                        pref_cv = _build_tensor_indices([d for ax, d in enumerate(psh) if ax != k_ax_cv], sels_cv)
                        if pref_cv is not None:
                            full_cv: List[Optional[Expr]] = list(pref_cv[:k_ax_cv]) + [None] + list(pref_cv[k_ax_cv:])
                            cv_slots[slot_cv] = IndexExpr(vref.name, full_cv, transposed=trans_cv)
                            cv_meta[slot_cv] = {
                                "stage": 0, "k_ax": k_ax_cv,
                                "k_dim": psh[k_ax_cv], "orig_k_dim": psh[k_ax_cv],
                                "eff_dtype": base_p.dtype,
                            }
                elif in_contract_tensors:
                    tp_cv = in_contract_tensors[(a & 0x7F) % len(in_contract_tensors)]
                    k_ax_cv = (b & 0x07) % len(tp_cv.shape)
                    pref_cv = _build_tensor_indices([d for ax, d in enumerate(tp_cv.shape) if ax != k_ax_cv], sels_cv)
                    if pref_cv is not None:
                        full_cv = list(pref_cv[:k_ax_cv]) + [None] + list(pref_cv[k_ax_cv:])
                        cv_slots[slot_cv] = IndexExpr(tp_cv.name, full_cv, transposed=trans_cv)
                        cv_meta[slot_cv] = {
                            "stage": 0, "k_ax": k_ax_cv,
                            "k_dim": tp_cv.shape[k_ax_cv], "orig_k_dim": tp_cv.shape[k_ax_cv],
                            "eff_dtype": tp_cv.dtype,
                        }
                continue
            if subop == 0x81:
                slot_cv = dst & 0x0F
                fl_sr = (dst >> 4) & 0x07
                if fl_sr and slot_cv in cv_slots and cv_meta[slot_cv]["stage"] == 0 and isinstance(cv_slots[slot_cv], IndexExpr):
                    ie_cv = cv_slots[slot_cv]
                    k_ax_cv = cv_meta[slot_cv]["k_ax"]
                    orig_kd = cv_meta[slot_cv]["orig_k_dim"]
                    orig_hi: Expr = NumLit(float(int(orig_kd))) if orig_kd.isdigit() else VarRef(orig_kd)
                    s_start_raw: Expr = regs.get_i(a) if (fl_sr & 1) else NumLit(0.0)
                    st_ok, st_val = _slice_expr_info(s_start_raw, allow_outer_for=True)
                    if not st_ok:
                        s_start: Expr = NumLit(0.0)
                    elif st_val is not None and st_val < 0:
                        s_start = NumLit(float(abs(st_val)))
                    else:
                        s_start = s_start_raw
                    s_stop_raw: Expr = regs.get_i(b) if (fl_sr & 2) else orig_hi
                    sp_ok, sp_val = _slice_expr_info(s_stop_raw, allow_outer_for=True)
                    if not sp_ok or (sp_val is not None and sp_val < 0):
                        s_stop: Expr = orig_hi
                    else:
                        s_stop = s_stop_raw
                    if fl_sr & 4:
                        s_step_raw = regs.get_i(c)
                        stp_ok, stp_val = _slice_expr_info(s_step_raw, allow_outer_for=False)
                        s_step: Optional[Expr] = None if (not stp_ok or (stp_val is not None and stp_val < 1)) else s_step_raw
                    else:
                        s_step = None
                    new_idxs = list(ie_cv.indices)
                    new_idxs[k_ax_cv] = SliceRange(start=s_start, stop=s_stop, step=s_step)
                    cv_slots[slot_cv] = IndexExpr(ie_cv.tensor, new_idxs, transposed=ie_cv.transposed)
                    cv_meta[slot_cv]["k_dim"] = orig_kd
                continue
            if subop == 0x82:
                slot_cv = dst & 0x0F
                if kg_tensors and slot_cv in cv_slots and cv_meta[slot_cv]["stage"] == 0 and isinstance(cv_slots[slot_cv], IndexExpr):
                    ie_cv = cv_slots[slot_cv]
                    k_ax_cv = cv_meta[slot_cv]["k_ax"]
                    orig_kd = cv_meta[slot_cv]["orig_k_dim"]
                    kg_p = kg_tensors[a % len(kg_tensors)]
                    new_idxs = list(ie_cv.indices)
                    new_idxs[k_ax_cv] = SafeIdxExpr("clamp_idx", IndexExpr(kg_p.name, [None]), orig_kd)
                    cv_slots[slot_cv] = IndexExpr(ie_cv.tensor, new_idxs, transposed=ie_cv.transposed)
                    cv_meta[slot_cv]["k_dim"] = kg_p.shape[0]
                continue
            if subop == 0x83:
                dst_s, src_s = dst & 0x0F, a & 0x0F
                if src_s in cv_slots and cv_meta[src_s]["stage"] <= 1:
                    c_op = _CV_CAST_OPS[b % len(_CV_CAST_OPS)]
                    cv_slots[dst_s] = UnaryOp(c_op, cv_slots[src_s])
                    cv_meta[dst_s] = {**cv_meta[src_s], "stage": 2, "eff_dtype": c_op}
                continue
            if subop == 0x84:
                dst_s, src_s, sc_s = dst & 0x0F, a & 0x0F, b & 0x0F
                if src_s in cv_slots and cv_meta[src_s]["stage"] <= 2 and sc_s in cv_scale_slots:
                    blk_sz = max(1, (((dst >> 4) & 0x0F) << 8) | c)
                    cv_slots[dst_s] = BlockScaleExpr(cv_slots[src_s], cv_scale_slots[sc_s], blk_sz)
                    cv_meta[dst_s] = {**cv_meta[src_s], "stage": 3}
                continue
            if subop == 0x85:
                if in_all_tensors:
                    sp_cv = in_all_tensors[a % len(in_all_tensors)]
                    sc_k_ax = (b & 0x07) % len(sp_cv.shape)
                    sels_sc = ((b >> 4) & 0x0F, c & 0x0F, (c >> 4) & 0x0F)
                    pref_sc = _build_tensor_indices([d for ax, d in enumerate(sp_cv.shape) if ax != sc_k_ax], sels_sc)
                    if pref_sc is not None:
                        cv_scale_slots[dst & 0x0F] = IndexExpr(
                            sp_cv.name, list(pref_sc[:sc_k_ax]) + [None] + list(pref_sc[sc_k_ax:])
                        )
                continue
            if subop == 0x86:
                dst_s = dst & 0x0F
                op_lin = _CV_LIN_OPS[(c & 0x03) % len(_CV_LIN_OPS)]
                lmode = (c >> 2) & 0x03
                if lmode == 0:
                    sa_cv, sb_cv = a & 0x0F, b & 0x0F
                    if (
                        sa_cv in cv_slots and sb_cv in cv_slots
                        and cv_meta[sa_cv]["stage"] <= 1 and cv_meta[sb_cv]["stage"] <= 1
                        and cv_meta[sa_cv]["k_dim"] == cv_meta[sb_cv]["k_dim"]
                    ):
                        cv_slots[dst_s] = BinOp(op_lin, cv_slots[sa_cv], cv_slots[sb_cv])
                        cv_meta[dst_s] = {**cv_meta[sa_cv], "stage": 1}
                elif lmode == 1:
                    sa_cv = a & 0x0F
                    if sa_cv in cv_slots and cv_meta[sa_cv]["stage"] <= 1:
                        cv_slots[dst_s] = BinOp(op_lin, cv_slots[sa_cv], regs.get_f(b))
                        cv_meta[dst_s] = {**cv_meta[sa_cv], "stage": 1}
                elif lmode == 2:
                    sb_cv = b & 0x0F
                    if sb_cv in cv_slots and cv_meta[sb_cv]["stage"] <= 1:
                        cv_slots[dst_s] = BinOp(op_lin, regs.get_f(a), cv_slots[sb_cv])
                        cv_meta[dst_s] = {**cv_meta[sb_cv], "stage": 1}
                else:
                    sa_cv = a & 0x0F
                    if sa_cv in cv_slots and cv_meta[sa_cv]["stage"] <= 1:
                        cv_slots[dst_s] = BinOp(op_lin, cv_slots[sa_cv], regs.get_i(b))
                        cv_meta[dst_s] = {**cv_meta[sa_cv], "stage": 1}
                continue
            if subop == 0x87:
                dst_s, src_s, sc_s = dst & 0x0F, a & 0x0F, (a >> 4) & 0x0F
                if src_s in cv_slots and cv_meta[src_s]["stage"] <= 3:
                    kmode = (c >> 6) & 0x03
                    if kmode in (1, 2) and sc_s in cv_scale_slots:
                        cmp_k = CMP_OPS[(c & 0x07) % len(CMP_OPS)]
                        sc_ex = cv_scale_slots[sc_s]
                        rhs_k: Expr = NumLit(0.0) if kmode == 2 else (regs.get_i(b) if ((c >> 3) & 1) else regs.get_f(b))
                        k_pred: Expr = BinOp(cmp_k, rhs_k, sc_ex) if ((c >> 4) & 1) else BinOp(cmp_k, sc_ex, rhs_k)
                    else:
                        k_pred = regs.get_b(b)
                    cv_slots[dst_s] = MaskExpr(k_pred, cv_slots[src_s], AbsentExpr())
                    cv_meta[dst_s] = {**cv_meta[src_s], "stage": 4}
                continue
            if subop == 0x88:
                ls_cv, rs_cv = a & 0x0F, b & 0x0F
                if ls_cv in cv_slots and rs_cv in cv_slots:
                    lm_cv, rm_cv = cv_meta[ls_cv], cv_meta[rs_cv]
                    if lm_cv["k_dim"] == rm_cv["k_dim"] and _dtypes_contract_compat(lm_cv["eff_dtype"], rm_cv["eff_dtype"]):
                        emit_let(ContractExpr(fresh("c"), cv_slots[ls_cv], cv_slots[rs_cv]), "f", dst)
                        continue
                emit_let(NumLit(0.0), "f", dst)
                continue
            if subop == 0x89:
                dst_s, src_s = dst & 0x0F, a & 0x0F
                if src_s in cv_slots and cv_meta[src_s]["stage"] <= 1:
                    cv_slots[dst_s] = ClampExpr(cv_slots[src_s], regs.get_f(b), regs.get_f(c))
                    cv_meta[dst_s] = {**cv_meta[src_s], "stage": 1}
                continue

            # Direct single-word operand-view modes (total evolutionary decoding for subop < 0x80 or > 0x89)
            eff_sub = subop & 0x7F
            cv_mode = (eff_sub >> 5) & 0x03
            pidx_cv = eff_sub & 0x1F
            l_sels = (a & 0x0F, (a >> 4) & 0x0F, 0, 0)
            r_sels = (b & 0x0F, (b >> 4) & 0x0F, 0, 0)
            emitted_cv = False
            if cv_mode == 0 and cv_pairs_any:
                # Explicit cast-view contraction (`f8e4m3` / `f8e5m2` / `i8` / `bf16` / `f16`)
                ltn, rtn, _ = cv_pairs_any[pidx_cv % len(cv_pairs_any)]
                lp, rp = in_map_dec[ltn], in_map_dec[rtn]
                l_pref = _build_tensor_indices(lp.shape[:-1], l_sels)
                r_pref = _build_tensor_indices(rp.shape[:-1], r_sels)
                if l_pref is not None and r_pref is not None:
                    lc_idx = (c & 0x07) % (len(_CV_CAST_OPS) + 1)
                    rc_idx = ((c >> 3) & 0x07) % (len(_CV_CAST_OPS) + 1)
                    l_cast = _CV_CAST_OPS[lc_idx - 1] if lc_idx > 0 else None
                    r_cast = _CV_CAST_OPS[rc_idx - 1] if rc_idx > 0 else None
                    eff_l = l_cast if l_cast is not None else lp.dtype
                    eff_r = r_cast if r_cast is not None else rp.dtype
                    if not _dtypes_contract_compat(eff_l, eff_r):
                        if l_cast is not None:
                            r_cast = l_cast
                        elif r_cast is not None:
                            l_cast = r_cast
                        else:
                            l_cast = r_cast = "f8e4m3"
                    lhs_e: Expr = IndexExpr(ltn, list(l_pref) + [None])
                    rhs_e: Expr = IndexExpr(rtn, list(r_pref) + [None], transposed=(((c >> 6) & 1) == 0))
                    if l_cast is not None:
                        lhs_e = UnaryOp(l_cast, lhs_e)
                    if r_cast is not None:
                        rhs_e = UnaryOp(r_cast, rhs_e)
                    emit_let(ContractExpr(fresh("c"), lhs_e, rhs_e), "f", dst)
                    emitted_cv = True
            elif cv_mode == 1 and contract_pairs:
                # Block-scaled operand-view contraction (`block_scale(..., blk_k)`)
                ltn, rtn, _ = contract_pairs[pidx_cv % len(contract_pairs)]
                lp, rp = in_map_dec[ltn], in_map_dec[rtn]
                l_pref = _build_tensor_indices(lp.shape[:-1], l_sels)
                r_pref = _build_tensor_indices(rp.shape[:-1], r_sels)
                if l_pref is not None and r_pref is not None:
                    lhs_e = IndexExpr(ltn, list(l_pref) + [None])
                    rhs_e = IndexExpr(rtn, list(r_pref) + [None], transposed=True)
                    blk_k = _CV_BLK_SIZES[c & 0x03]
                    side_b = (c >> 6) & 0x03
                    if in_all_tensors:
                        sp_s = in_all_tensors[((c >> 2) & 0x0F) % len(in_all_tensors)]
                        if side_b in (0, 2, 3):
                            sc_lp = _build_tensor_indices(sp_s.shape[:-1], l_sels)
                            if sc_lp is not None:
                                lhs_e = BlockScaleExpr(lhs_e, IndexExpr(sp_s.name, list(sc_lp) + [None]), blk_k)
                        if side_b in (1, 2, 3):
                            sc_rp = _build_tensor_indices(sp_s.shape[:-1], r_sels)
                            if sc_rp is not None:
                                rhs_e = BlockScaleExpr(rhs_e, IndexExpr(sp_s.name, list(sc_rp) + [None]), blk_k)
                    emit_let(ContractExpr(fresh("c"), lhs_e, rhs_e), "f", dst)
                    emitted_cv = True
            elif cv_mode == 2 and contract_pairs:
                # Strided/bounded `SliceRange(lo, hi, step)` contraction
                ltn, rtn, k_dim_cv = contract_pairs[pidx_cv % len(contract_pairs)]
                lp, rp = in_map_dec[ltn], in_map_dec[rtn]
                l_pref = _build_tensor_indices(lp.shape[:-1], l_sels)
                r_pref = _build_tensor_indices(rp.shape[:-1], r_sels)
                if l_pref is not None and r_pref is not None:
                    stride_v = max(1, (c & 0x03) + 1)
                    lo_mode = (c >> 2) & 0x03
                    if lo_mode == 1:
                        lo_sel = (c >> 4) & 0x0F
                        lo_e: Expr = NumLit(float(abs(int(i_consts[lo_sel % len(i_consts)]))))
                    elif lo_mode == 3:
                        lo_e = NumLit(float((c >> 4) & 0x07))
                    else:
                        lo_e = NumLit(0.0)
                    hi_e: Expr = NumLit(float(int(k_dim_cv))) if k_dim_cv.isdigit() else VarRef(k_dim_cv)
                    step_e: Optional[Expr] = NumLit(float(stride_v)) if stride_v > 1 else None
                    sl_r = SliceRange(start=lo_e, stop=hi_e, step=step_e)
                    emit_let(
                        ContractExpr(
                            fresh("c"),
                            IndexExpr(ltn, list(l_pref) + [sl_r]),
                            IndexExpr(rtn, list(r_pref) + [sl_r], transposed=True),
                        ),
                        "f",
                        dst,
                    )
                    emitted_cv = True
            elif cv_mode == 3 and kg_pairs:
                # `k_gather` contraction (`SafeIdxExpr('clamp_idx', IndexExpr(idx_t, [None]), bound)`)
                ltn, l_kg, rtn, r_kg, _ = kg_pairs[pidx_cv % len(kg_pairs)]
                lp, rp = in_map_dec[ltn], in_map_dec[rtn]
                l_pref = _build_tensor_indices(lp.shape[:-1], l_sels)
                r_pref = _build_tensor_indices(rp.shape[:-1], r_sels)
                if l_pref is not None and r_pref is not None:
                    l_kix: Optional[Expr] = SafeIdxExpr("clamp_idx", IndexExpr(l_kg, [None]), lp.shape[-1]) if l_kg is not None else None
                    r_kix: Optional[Expr] = SafeIdxExpr("clamp_idx", IndexExpr(r_kg, [None]), rp.shape[-1]) if r_kg is not None else None
                    emit_let(
                        ContractExpr(
                            fresh("c"),
                            IndexExpr(ltn, list(l_pref) + [l_kix]),
                            IndexExpr(rtn, list(r_pref) + [r_kix], transposed=True),
                        ),
                        "f",
                        dst,
                    )
                    emitted_cv = True
            elif contract_pairs:
                # Fallback to standard contraction when kg_pairs empty
                ltn, rtn, _ = contract_pairs[pidx_cv % len(contract_pairs)]
                lp, rp = in_map_dec[ltn], in_map_dec[rtn]
                l_pref = _build_tensor_indices(lp.shape[:-1], l_sels)
                r_pref = _build_tensor_indices(rp.shape[:-1], r_sels)
                if l_pref is not None and r_pref is not None:
                    emit_let(
                        ContractExpr(
                            fresh("c"),
                            IndexExpr(ltn, list(l_pref) + [None]),
                            IndexExpr(rtn, list(r_pref) + [None], transposed=True),
                        ),
                        "f",
                        dst,
                    )
                    emitted_cv = True
            if not emitted_cv:
                emit_let(NumLit(0.0), "f", dst)
            continue

        if op == "vec_binop":
            vdims = regs.available_vec_dims()
            if vdims:
                vd = vdims[c % len(vdims)]
                v1 = regs.get_vec(vd, a)
                v2 = regs.get_vec(vd, b)
                assert v1 is not None and v2 is not None
                emit_let(BinOp(VEC_BINOPS[subop % len(VEC_BINOPS)], v1, v2), "vec", dst, dim=vd)
            else:
                emit_let(BinOp(VEC_BINOPS[subop % len(VEC_BINOPS)], regs.get_f(a), regs.get_f(b)), "f", dst)
            continue

        if op == "vec_unop":
            vdims = regs.available_vec_dims()
            if vdims:
                vd = vdims[c % len(vdims)]
                v1 = regs.get_vec(vd, a)
                assert v1 is not None
                emit_let(UnaryOp(VEC_UNOPS[subop % len(VEC_UNOPS)], v1), "vec", dst, dim=vd)
            else:
                emit_let(UnaryOp(VEC_UNOPS[subop % len(VEC_UNOPS)], regs.get_f(a)), "f", dst)
            continue

        if op == "vec_scale":
            vdims = regs.available_vec_dims()
            if vdims:
                vd = vdims[c % len(vdims)]
                v1 = regs.get_vec(vd, b)
                assert v1 is not None
                sc = regs.get_f(a)
                rhs_s = BinOp("*", sc, v1) if (subop % 2 == 0) else BinOp("/", v1, sc)
                emit_let(rhs_s, "vec", dst, dim=vd)
            else:
                emit_let(BinOp("*", regs.get_f(a), regs.get_f(b)), "f", dst)
            continue

        if op == "vec_scalar_op":
            vdims = regs.available_vec_dims()
            n_ops = len(VEC_EXT_BINOPS)
            mode = subop % (2 * n_ops)
            if vdims:
                vd = vdims[c % len(vdims)]
                v1 = regs.get_vec(vd, b)
                assert v1 is not None
                sc = regs.get_f(a)
                if mode < n_ops:
                    rhs_s = BinOp(VEC_EXT_BINOPS[mode], v1, sc)
                else:
                    rhs_s = BinOp(VEC_EXT_BINOPS[mode - n_ops], sc, v1)
                emit_let(rhs_s, "vec", dst, dim=vd)
            else:
                bop = VEC_EXT_BINOPS[mode % n_ops]
                emit_let(BinOp(bop, regs.get_f(a), regs.get_f(b)), "f", dst)
            continue

        if op == "vec_binop_ext":
            vdims = regs.available_vec_dims()
            bop = VEC_EXT_BINOPS[subop % len(VEC_EXT_BINOPS)]
            if vdims:
                vd = vdims[c % len(vdims)]
                v1 = regs.get_vec(vd, a)
                v2 = regs.get_vec(vd, b)
                assert v1 is not None and v2 is not None
                emit_let(BinOp(bop, v1, v2), "vec", dst, dim=vd)
            else:
                emit_let(BinOp(bop, regs.get_f(a), regs.get_f(b)), "f", dst)
            continue

        if op == "vec_unop_ext":
            vdims = regs.available_vec_dims()
            uop = VEC_EXT_UNOPS[subop % len(VEC_EXT_UNOPS)]
            if vdims:
                vd = vdims[c % len(vdims)]
                v1 = regs.get_vec(vd, a)
                assert v1 is not None
                emit_let(UnaryOp(uop, v1), "vec", dst, dim=vd)
            else:
                emit_let(UnaryOp(uop, regs.get_f(a)), "f", dst)
            continue

        if op == "vec_clamp":
            vdims = regs.available_vec_dims()
            if vdims:
                vd = vdims[subop % len(vdims)]
                v1 = regs.get_vec(vd, a)
                assert v1 is not None
                emit_let(ClampExpr(v1, regs.get_f(b), regs.get_f(c)), "vec", dst, dim=vd)
            else:
                emit_let(ClampExpr(regs.get_f(a), regs.get_f(b), regs.get_f(c)), "f", dst)
            continue

        if op == "vec_index":
            # subop bit 7 selects ivec vs vec
            if (subop & 0x80) and any(regs.ivec_slots.values()):
                idims = [d for d in sorted(regs.ivec_slots.keys()) if regs.ivec_slots[d]]
                vd = idims[(subop & 0x7F) % len(idims)]
                ve = regs.get_ivec(vd, a)
                ix = regs.get_idx(vd, b)
                if isinstance(ve, VarRef) and ix is not None:
                    emit_let(IndexExpr(ve.name, [ix]), "i", dst)
            else:
                vdims = regs.available_vec_dims()
                if vdims:
                    vd = vdims[(subop & 0x7F) % len(vdims)]
                    ve = regs.get_vec(vd, a)
                    ix = regs.get_idx(vd, b)
                    if isinstance(ve, VarRef) and ix is not None:
                        emit_let(IndexExpr(ve.name, [ix]), "f", dst)
            continue

        if op == "outer_prod":
            vdims = regs.available_vec_dims()
            if vdims:
                d1 = vdims[subop % len(vdims)]
                d2 = vdims[c % len(vdims)]
                u = regs.get_vec(d1, a)
                v = regs.get_vec(d2, b)
                assert u is not None and v is not None
                emit_let(OuterExpr(u, v), "mat", dst, extra=(d1, d2))
            continue

        if op == "mat_index":
            if regs.mat_slots:
                mkeys = sorted(regs.mat_slots.keys())
                mref, d1, d2 = regs.mat_slots[mkeys[subop % len(mkeys)]]
                i0 = regs.get_idx(d1, a)
                i1 = regs.get_idx(d2, b)
                if isinstance(mref, VarRef) and i0 is not None and i1 is not None:
                    emit_let(IndexExpr(mref.name, [i0, i1]), "f", dst)
            continue

        if op == "sort_vec":
            vdims = regs.available_vec_dims()
            if vdims:
                vd = vdims[b % len(vdims)]
                ve = regs.get_vec(vd, a)
                assert ve is not None
                sop = SORT_OPS[subop % len(SORT_OPS)]
                bank = "ivec" if sop.startswith("argsort") else "vec"
                emit_let(SortExpr(sop, ve), bank, dst, dim=vd)
            continue

        # ---- Stores & Scatter ----
        if op in ("store_out", "scatter_add_out"):
            if not in_fold():
                out_p = outputs[subop % len(outputs)]
                idxs = _build_tensor_indices(out_p.shape, _unpack_tensor_sels(len(out_p.shape), a, b, c))
                if idxs is not None:
                    idxs = [_materialize_lazy(ix, min_depth=1) for ix in idxs]
                    val_e = _materialize_lazy(
                        regs.get_f(dst) if out_p.dtype in FLOAT_DTYPES else regs.get_i(dst),
                        min_depth=1,
                    )
                    is_at = (op == "scatter_add_out")
                    stack[-1].stmts.append(StoreStmt(fresh("s"), out_p.name, idxs, val_e, is_atomic=is_at))
                    written_outputs.add(out_p.name)
            continue

        if op == "scatter_state":
            if not in_fold() and state_tensors:
                st_p = state_tensors[(subop & 0x7F) % len(state_tensors)]
                idxs = _build_tensor_indices(st_p.shape, _unpack_tensor_sels(len(st_p.shape), a, b, c))
                if idxs is not None:
                    idxs = [_materialize_lazy(ix, min_depth=1) for ix in idxs]
                    val_e = _materialize_lazy(
                        regs.get_f(dst) if st_p.dtype in FLOAT_DTYPES else regs.get_i(dst),
                        min_depth=1,
                    )
                    is_at = bool(subop & 0x80)
                    stack[-1].stmts.append(StoreStmt(fresh("s"), st_p.name, idxs, val_e, is_atomic=is_at))
            continue

        # ---- Seeded Randomness, Population Ops & External Oracles ----
        if op in ("rand_u01", "rand_norm"):
            emit_let(RandExpr(op, regs.get_i(a), regs.get_i(b), regs.get_i(c), None), "f", dst); continue

        if op == "rand_idx":
            if dims:
                d = dims[subop % len(dims)]
                emit_let(RandExpr("rand_idx", regs.get_i(a), regs.get_i(b), regs.get_i(c), d), "idx", dst, dim=d)
            continue

        if op == "pop_op":
            if pop1d_tensors:
                pt = pop1d_tensors[a % len(pop1d_tensors)]
                pdim = pt.shape[0]
                pop_name = POP_OPS[subop % len(POP_OPS)]
                if pop_name in ("argmin", "argmax"):
                    emit_let(PopOpExpr(pop_name, pt.name, None), "idx", dst, dim=pdim)
                elif pop_name == "rank_of":
                    ix = regs.get_idx(pdim, b)
                    if ix is not None:
                        emit_let(PopOpExpr("rank_of", pt.name, ix), "i", dst)
                else:
                    emit_let(PopOpExpr(pop_name, pt.name, None), "f", dst)
            continue

        if op == "oracle_eval":
            if ors:
                odecl = ors[subop % len(ors)]
                ve = regs.get_vec(odecl.arg_dim, a)
                if ve is not None:
                    emit_let(OracleCallExpr(odecl.name, ve), "f", dst)
            continue

    # Deterministically close any remaining open control/fold blocks
    while len(stack) > 1:
        _close_top_frame()

    root_stmts = stack[0].stmts

    # Total output coverage guarantee: if any declared output was not written, emit a valid minimal write!
    for out_p in outputs:
        if out_p.name in written_outputs:
            continue
        is_alg_sig = bool(sts or ors)
        val_e = _materialize_lazy(
            regs.get_f(0) if out_p.dtype in FLOAT_DTYPES else regs.get_i(0),
            min_depth=1,
        )
        sym_axes: List[Tuple[str, str]] = []
        idxs: List[Expr] = []
        for dsym in out_p.shape:
            if dsym.isdigit():
                idxs.append(NumLit(0.0))
            else:
                v = fresh("l" if is_alg_sig else "p")
                sym_axes.append((v, dsym))
                idxs.append(VarRef(v))
        cur_s: Stmt = StoreStmt(fresh("s"), out_p.name, idxs, val_e, is_atomic=False)
        for v, dsym in reversed(sym_axes):
            cur_s = ForStmt(v, v, dsym, [cur_s]) if is_alg_sig else ParStmt(v, v, dsym, [cur_s])
        root_stmts.append(cur_s)

    return BeanProgram(
        name=name, inputs=inputs, outputs=outputs, body=root_stmts, states=sts, oracles=ors,
        assumptions=list(assumptions or ()),
    )


# ============================================================================
# 4. Lossless `.bean` -> `.gbean` v2 Encoder
# ============================================================================

def _collect_expr_var_refs(e: Expr, out: Set[str]) -> None:
    if isinstance(e, VarRef):
        out.add(e.name)
    elif isinstance(e, (NumLit, AbsentExpr)):
        return
    elif isinstance(e, UnaryOp):
        _collect_expr_var_refs(e.arg, out)
    elif isinstance(e, BinOp):
        _collect_expr_var_refs(e.lhs, out)
        _collect_expr_var_refs(e.rhs, out)
    elif isinstance(e, MaskExpr):
        _collect_expr_var_refs(e.cond, out)
        _collect_expr_var_refs(e.true_val, out)
        _collect_expr_var_refs(e.false_val, out)
    elif isinstance(e, ClampExpr):
        _collect_expr_var_refs(e.expr, out)
        _collect_expr_var_refs(e.lo, out)
        _collect_expr_var_refs(e.hi, out)
    elif isinstance(e, BitOpExpr):
        for a_e in e.args:
            _collect_expr_var_refs(a_e, out)
    elif isinstance(e, IndexExpr):
        out.add(e.tensor)
        for ix in e.indices:
            if ix is not None:
                _collect_expr_var_refs(ix, out)
    elif isinstance(e, GatherExpr):
        out.add(e.tensor)
        for ix in e.indices:
            _collect_expr_var_refs(ix, out)
    elif isinstance(e, ContractExpr):
        _collect_expr_var_refs(e.lhs, out)
        _collect_expr_var_refs(e.rhs, out)
    elif isinstance(e, ContractSp24Expr):
        _collect_expr_var_refs(e.a_nz, out)
        _collect_expr_var_refs(e.a_meta, out)
        _collect_expr_var_refs(e.b, out)
    elif isinstance(e, BlockScaleExpr):
        _collect_expr_var_refs(e.expr, out)
        _collect_expr_var_refs(e.scale, out)
    elif isinstance(e, SliceRange):
        if e.start is not None:
            _collect_expr_var_refs(e.start, out)
        if e.stop is not None:
            _collect_expr_var_refs(e.stop, out)
        if e.step is not None:
            _collect_expr_var_refs(e.step, out)
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            _collect_expr_var_refs(el, out)
    elif isinstance(e, SafeIdxExpr):
        _collect_expr_var_refs(e.expr, out)
    elif isinstance(e, RandExpr):
        _collect_expr_var_refs(e.seed, out)
        _collect_expr_var_refs(e.stream, out)
        _collect_expr_var_refs(e.step, out)
    elif isinstance(e, PopOpExpr):
        out.add(e.tensor)
        if e.arg is not None:
            _collect_expr_var_refs(e.arg, out)
    elif isinstance(e, OracleCallExpr):
        _collect_expr_var_refs(e.arg, out)
    elif isinstance(e, OuterExpr):
        _collect_expr_var_refs(e.lhs, out)
        _collect_expr_var_refs(e.rhs, out)
    elif isinstance(e, PermuteExpr):
        out.add(e.tensor)
    elif isinstance(e, SortExpr):
        _collect_expr_var_refs(e.expr, out)
    elif isinstance(e, LetExpr):
        bound_local: Set[str] = set()
        for st in e.stmts:
            sub_refs: Set[str] = set()
            _collect_expr_var_refs(st.rhs, sub_refs)
            out.update(sub_refs - bound_local)
            bound_local.update(st.targets)
        res_refs: Set[str] = set()
        _collect_expr_var_refs(e.result, res_refs)
        out.update(res_refs - bound_local)
    elif isinstance(e, (TileFoldExpr, ScanFoldExpr)):
        inner: Set[str] = set()
        if isinstance(e, ScanFoldExpr) and e.reset_cond is not None:
            _collect_expr_var_refs(e.reset_cond, inner)
        _collect_stmts_var_refs(e.body_stmts, inner)
        _collect_expr_var_refs(e.result, inner)
        inner.discard(e.var)
        out.update(inner)


def _collect_stmts_var_refs(stmts: Sequence[Stmt], out: Set[str]) -> None:
    for st in stmts:
        if isinstance(st, LetStmt):
            _collect_expr_var_refs(st.rhs, out)
        elif isinstance(st, StoreStmt):
            for ix in st.indices:
                _collect_expr_var_refs(ix, out)
            _collect_expr_var_refs(st.rhs, out)
        elif isinstance(st, (ParStmt, ForStmt)):
            inner: Set[str] = set()
            _collect_stmts_var_refs(st.body, inner)
            inner.discard(st.var)
            out.update(inner)
        elif isinstance(st, IfStmt):
            _collect_expr_var_refs(st.cond, out)
            _collect_stmts_var_refs(st.then_body, out)
            _collect_stmts_var_refs(st.else_body, out)
        elif isinstance(st, WhileTileStmt):
            for _, ce in st.carry_inits:
                _collect_expr_var_refs(ce, out)
            inner_wt: Set[str] = set()
            _collect_expr_var_refs(st.cond, inner_wt)
            _collect_stmts_var_refs(st.body, inner_wt)
            for _, ue in st.carry_updates:
                _collect_expr_var_refs(ue, inner_wt)
            if st.iter_var is not None:
                inner_wt.discard(st.iter_var)
            for cn, _ in st.carry_inits:
                inner_wt.discard(cn)
            out.update(inner_wt)


def encode_bean_to_gbean_v2(
    prog: BeanProgram,
    *,
    schedules: Optional[Dict[str, List[int]]] = None,
    use_full_dict: bool = False,
    reg_banks: Optional[Tuple[int, int, int]] = None,
) -> Dict[str, Any]:
    """Losslessly compile ANY valid `BeanProgram` AST into `.gbean` v2 components:
    `(isa_dict, const_pool, int_const_pool, genes, schedules, reg_banks)`.

    Uses a compact genome-local `ISADictionary` containing only the opcodes actually needed
    by `prog` (unless `use_full_dict=True`), with exact constant pools and fixed-width 6B words.
    Fails closed (`BeanCompileError`) if register bank capacity, constant pool capacity,
    tensor rank/index packing, or control-flow nesting depth (`MAX_V2_NESTING`) is exceeded.
    """
    max_f, max_b, max_opt = _normalize_v2_banks(reg_banks)
    all_params = prog.all_params()
    dims = prog.dim_symbols()
    dim_set = set(dims)
    read_tensors = [p for p in prog.inputs + prog.states if p.shape]
    state_tensors = [p for p in prog.states if p.shape]
    pop1d_tensors = [p for p in read_tensors if len(p.shape) == 1 and p.dtype in FLOAT_DTYPES]
    scalar_i32_inputs = [p.name for p in prog.inputs if not p.shape and p.dtype in ("i32", "u32")]
    for_bounds = list(dims) + [s for s in scalar_i32_inputs if s not in dims]
    contract_pairs = _discover_contract_pairs_nd(prog.inputs)
    in_map_enc = {p.name: p for p in prog.inputs}
    in_contract_tensors = [p for p in prog.inputs if len(p.shape) >= 2 and p.dtype in CONTRACT_DTYPES_V2]
    in_all_tensors = [p for p in prog.inputs if len(p.shape) >= 1]
    kg_tensors = [p for p in prog.inputs if len(p.shape) == 1 and p.dtype == "i32"]
    sp24_triples = _discover_sp24_triples(prog.inputs)
    read_map = {p.name: p for p in read_tensors}

    f_consts: List[float] = list(DEFAULT_V2_F_CONSTS)
    i_consts: List[int] = list(DEFAULT_V2_I_CONSTS)

    idict = ISADictionary.full_universal() if use_full_dict else ISADictionary()
    words: List[int] = []

    def get_op_id(op_name: str) -> int:
        lid = idict.find_local_id(op_name, active_only=True)
        if lid is not None:
            return lid
        return idict.add_entry(op_name, active=True)

    def emit_word(op_name: str, subop: int = 0, dst: int = 0, a: int = 0, b: int = 0, c: int = 0) -> None:
        lid = get_op_id(op_name)
        words.extend([lid & 0xFF, subop & 0xFF, dst & 0xFF, a & 0xFF, b & 0xFF, c & 0xFF])

    # Liveness-aware per-bank register allocator (reuses dead slots; raises explicit
    # BeanCompileError if simultaneously live values exceed bank capacity — NEVER silently clobbers!)
    f_slots_by_expr: Dict[str, int] = {}
    i_slots_by_expr: Dict[str, int] = {}
    vec_next: Dict[str, int] = {}   # keys mirror decoder's `regs.vec_slots.keys()` order
    ivec_next: Dict[str, int] = {}  # keys mirror decoder's `regs.ivec_slots.keys()` order
    active_mat_slots: Set[int] = set()   # mirrors decoder's `regs.mat_slots.keys()`
    active_view_slots: Set[int] = set()  # mirrors decoder's `regs.view_slots.keys()`

    # Seed base slots identically to `decode_gbean_v2`
    idx_f = 0
    for c_v in f_consts[:8]:
        idx_f += 1
    for p in prog.inputs:
        if not p.shape and p.dtype in FLOAT_DTYPES:
            f_slots_by_expr[f"var:{p.name}"] = idx_f
            idx_f += 1
    for d in dims:
        f_slots_by_expr[f"f32dim:{d}"] = idx_f
        idx_f += 1

    idx_i = 0
    for _ in i_consts[:4]:
        idx_i += 1
    for p in prog.inputs:
        if not p.shape and p.dtype in ("i32", "u32"):
            i_slots_by_expr[f"var:{p.name}"] = idx_i
            idx_i += 1
    for d in dims:
        i_slots_by_expr[f"var:{d}"] = idx_i
        idx_i += 1

    # Variable env: var_name -> (bank, slot, extra_dim_or_info)
    env: Dict[str, Tuple[str, int, Any]] = {}
    pinned_names: Set[str] = set()
    for p in prog.inputs:
        if not p.shape:
            pinned_names.add(p.name)
            if p.dtype in FLOAT_DTYPES:
                env[p.name] = ("f", f_slots_by_expr[f"var:{p.name}"], None)
            else:
                env[p.name] = ("i", i_slots_by_expr[f"var:{p.name}"], None)
    for d in dims:
        pinned_names.add(d)
        env[d] = ("i", i_slots_by_expr[f"var:{d}"], None)
    for p in pop1d_tensors:
        pinned_names.add(p.name)
        vd = p.shape[0]
        sl = vec_next.get(vd, 0)
        vec_next[vd] = sl + 1
        env[p.name] = ("vec", sl, vd)

    f_pinned = idx_f
    i_pinned = idx_i

    cur_env_ref: List[Dict[str, Tuple[str, int, Any]]] = [env]
    stmt_temps: Dict[Tuple[str, Optional[str]], Set[int]] = {}

    def _busy_slots(bank: str, dim: Optional[str] = None, env_override: Optional[Dict[str, Tuple[str, int, Any]]] = None) -> Set[int]:
        c_env = cur_env_ref[0] if env_override is None else env_override
        busy: Set[int] = set(stmt_temps.get((bank, dim), set()))
        for info in c_env.values():
            bk, sl, ex = info
            if bk == bank:
                if dim is None:
                    busy.add(sl)
                else:
                    ex_dim = ex[0] if isinstance(ex, tuple) else ex
                    if ex_dim == dim:
                        busy.add(sl)
            elif bank == "i" and bk == "idx" and isinstance(ex, tuple) and len(ex) >= 2:
                busy.add(int(ex[1]))
        return busy

    def _alloc_slot(bank: str, lo: int, hi: int, dim: Optional[str] = None) -> int:
        busy = _busy_slots(bank, dim)
        for s in range(lo, hi):
            if s not in busy:
                stmt_temps.setdefault((bank, dim), set()).add(s)
                return s
        label = f"{bank}:{dim}" if dim else bank
        raise BeanCompileError(
            f"v2 encoder register bank '{label}' exhausted: >{hi - lo} simultaneously live values "
            f"(refusing to overwrite a live register)"
        )

    def alloc_f() -> int:
        return _alloc_slot("f", f_pinned, max_f)

    def alloc_i() -> int:
        # Reserve [0..i_pinned-1] for scalar inputs/dims and [IDX_I_MIRROR_BASE..MAX_I_SLOTS-1] for idx mirrors & fold var
        return _alloc_slot("i", i_pinned, IDX_I_MIRROR_BASE)

    def _to_i_slot(bank: str, sl: int, extra: Any) -> int:
        if bank == "idx":
            if isinstance(extra, tuple) and len(extra) >= 2:
                return int(extra[1])
            return IDX_I_MIRROR_BASE + (sl % MAX_IDX_SLOTS)
        return sl

    def alloc_b() -> int:
        return _alloc_slot("b", 2, max_b)

    def alloc_idx(dim: str) -> int:
        return _alloc_slot("idx", 0, MAX_IDX_SLOTS, dim=dim)

    def alloc_vec(dim: str) -> int:
        sl = _alloc_slot("vec", 0, MAX_VEC_SLOTS, dim=dim)
        vec_next[dim] = max(vec_next.get(dim, 0), sl + 1)
        return sl

    def alloc_ivec(dim: str) -> int:
        sl = _alloc_slot("ivec", 0, MAX_VEC_SLOTS, dim=dim)
        ivec_next[dim] = max(ivec_next.get(dim, 0), sl + 1)
        return sl

    def alloc_opt() -> int:
        return _alloc_slot("opt", 0, max_opt)

    def alloc_lse() -> int:
        return _alloc_slot("lse", 0, max_f)

    def alloc_mat() -> int:
        return _alloc_slot("mat", 0, MAX_MAT_SLOTS)

    def alloc_view() -> int:
        return _alloc_slot("view", 0, MAX_VIEW_SLOTS)

    def ensure_f_const(val: float) -> int:
        for i_c, cv in enumerate(f_consts):
            if cv == val and math.copysign(1.0, cv) == math.copysign(1.0, val):
                return i_c
        if len(f_consts) >= 256:
            raise BeanCompileError(
                f"v2 encoder float constant pool overflow: >256 distinct float constants "
                f"(const_f 1-byte pool index cannot address index {len(f_consts)})"
            )
        f_consts.append(float(val))
        return len(f_consts) - 1

    def ensure_i_const(val: int) -> int:
        for i_c, cv in enumerate(i_consts):
            if cv == val:
                return i_c
        if len(i_consts) >= 256:
            raise BeanCompileError(
                f"v2 encoder integer constant pool overflow: >256 distinct integer constants "
                f"(const_i 1-byte pool index cannot address index {len(i_consts)})"
            )
        i_consts.append(int(val))
        return len(i_consts) - 1

    def _exact_int_lit(e: Expr) -> Optional[int]:
        if (
            isinstance(e, NumLit)
            and math.isfinite(e.value)
            and e.value == int(e.value)
            and -2147483648 <= int(e.value) <= 2147483647
        ):
            return int(e.value)
        if (
            isinstance(e, UnaryOp)
            and e.op == "-"
            and isinstance(e.arg, NumLit)
            and math.isfinite(e.arg.value)
            and e.arg.value == int(e.arg.value)
        ):
            nv = -int(e.arg.value)
            if -2147483648 <= nv <= 2147483647:
                return nv
        return None

    def _is_int_lit_i32(e: Expr) -> bool:
        return _exact_int_lit(e) is not None

    def _needs_lazy(e: Expr) -> bool:
        return not isinstance(e, (VarRef, NumLit, AbsentExpr))

    def _emit_const_i(iv: int) -> int:
        dst = alloc_i()
        if -32768 <= iv <= 32767:
            emit_word("const_i", 1, dst, (iv >> 8) & 0xFF, iv & 0xFF, 0)
        else:
            ci = ensure_i_const(iv)
            emit_word("const_i", 0, dst, ci, 0, 0)
        return dst

    def _is_int_ast(e: Expr, cur_env: Dict[str, Tuple[str, int, Any]]) -> bool:
        """True iff `e` is strictly integer-typed (`i32` or `idx:D`) — NOT a float expression."""
        if isinstance(e, VarRef):
            info = cur_env.get(e.name)
            return info is not None and info[0] in ("i", "idx")
        if isinstance(e, SafeIdxExpr):
            return True
        if isinstance(e, UnaryOp) and e.op in ("i32", "u32", "popc", "i8", "u8", "bit_not", "unpack_i4_lo", "unpack_i4_hi"):
            return True
        if isinstance(e, BitOpExpr):
            if e.op in ("bfe", "bfi", "fshl", "fshr"):
                return True
            if e.op == "warp_lut":
                return _is_int_ast(e.args[0], cur_env)
        if isinstance(e, BinOp) and e.op in (
            "floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr",
            "pack_i4x2", "pack_f4e2m1x2",
        ):
            return True
        if isinstance(e, IndexExpr):
            p = read_map.get(e.tensor)
            if p is not None and p.dtype not in FLOAT_DTYPES:
                return True
            info = cur_env.get(e.tensor)
            if info is not None and info[0] == "ivec":
                return True
            if info is not None and info[0] == "view":
                base_p = read_map.get(info[2][0])
                if base_p is not None and base_p.dtype not in FLOAT_DTYPES:
                    return True
        if isinstance(e, GatherExpr):
            p = read_map.get(e.tensor)
            return p is not None and p.dtype not in FLOAT_DTYPES
        if isinstance(e, PopOpExpr) and e.op in ("argmin", "argmax", "rank_of"):
            return True
        if isinstance(e, RandExpr) and e.op == "rand_idx":
            return True
        if isinstance(e, MaskExpr) and not isinstance(e.true_val, AbsentExpr) and not isinstance(e.false_val, AbsentExpr):
            return _is_int_ast(e.true_val, cur_env) and _is_int_ast(e.false_val, cur_env)
        if isinstance(e, LetExpr):
            # Track local bindings conservatively as int vs non-int
            lenv_t = dict(cur_env)
            for st in e.stmts:
                lenv_t[st.targets[0]] = ("i", 0, None) if _is_int_ast(st.rhs, lenv_t) else ("f", 0, None)
            return _is_int_ast(e.result, lenv_t)
        return False

    def _is_exact_int_operand(e: Expr, cur_env: Dict[str, Tuple[str, int, Any]]) -> bool:
        """True iff `e` can be encoded directly in the `i` bank without float rounding."""
        if _is_int_ast(e, cur_env) or _is_int_lit_i32(e):
            return True
        if isinstance(e, UnaryOp) and e.op == "-":
            return _is_exact_int_operand(e.arg, cur_env)
        if isinstance(e, BinOp) and e.op in ("+", "-", "*"):
            return _is_exact_int_operand(e.lhs, cur_env) and _is_exact_int_operand(e.rhs, cur_env)
        if isinstance(e, LetExpr):
            lenv_t = dict(cur_env)
            for st in e.stmts:
                lenv_t[st.targets[0]] = ("i", 0, None) if _is_exact_int_operand(st.rhs, lenv_t) else ("f", 0, None)
            return _is_exact_int_operand(e.result, lenv_t)
        return False

    def _collect_inner_fold_bounds(st_list: Sequence[Stmt]) -> Set[str]:
        out_b: Set[str] = set()
        for s in st_list:
            if isinstance(s, LetStmt) and isinstance(s.rhs, (TileFoldExpr, ScanFoldExpr)):
                out_b.add(s.rhs.bound)
            elif isinstance(s, (ParStmt, ForStmt)):
                out_b.update(_collect_inner_fold_bounds(s.body))
            elif isinstance(s, IfStmt):
                out_b.update(_collect_inner_fold_bounds(s.then_body))
                out_b.update(_collect_inner_fold_bounds(s.else_body))
            elif isinstance(s, WhileTileStmt):
                out_b.update(_collect_inner_fold_bounds(s.body))
        return out_b

    # Reserve idx slot 0 whenever a dimension is used by an inner fold in the program
    fold_reserved_dims: Set[str] = _collect_inner_fold_bounds(prog.body)

    def encode_as_f(expr: Expr, cur_env: Dict[str, Tuple[str, int, Any]]) -> int:
        bk, sl, ex = encode_expr(expr, cur_env, prefer_bank="f")
        if bk == "f":
            return sl
        if bk in ("i", "idx"):
            dst_f = alloc_f()
            emit_word("cast_f32", 0, dst_f, _to_i_slot(bk, sl, ex), 0, 0)
            return dst_f
        raise BeanCompileError(f"v2 encoder: expected scalar float-convertible operand for {expr}, got bank {bk!r}")

    def encode_as_i(
        expr: Expr,
        cur_env: Dict[str, Tuple[str, int, Any]],
        *,
        allow_float_trunc: bool = False,
    ) -> int:
        bk, sl, ex = encode_expr(expr, cur_env, prefer_bank="i")
        if bk == "i":
            return sl
        if bk == "idx":
            return _to_i_slot(bk, sl, ex)
        if bk == "f" and allow_float_trunc:
            dst_i = alloc_i()
            emit_word("cast_i32", 0, dst_i, sl, 0, 0)
            return dst_i
        raise BeanCompileError(f"v2 encoder: expected integer operand for {expr}, got bank {bk!r}")

    def encode_as_b(expr: Expr, cur_env: Dict[str, Tuple[str, int, Any]]) -> int:
        bk, sl, _ = encode_expr(expr, cur_env, prefer_bank="b")
        if bk == "b":
            return sl
        raise BeanCompileError(f"v2 encoder: expected bool operand for {expr}, got bank {bk!r}")

    def encode_as_vec(expr: Expr, cur_env: Dict[str, Tuple[str, int, Any]]) -> Tuple[int, str]:
        bk, sl, ex = encode_expr(expr, cur_env, prefer_bank="vec")
        if bk == "vec" and isinstance(ex, str):
            return (sl, ex)
        raise BeanCompileError(f"v2 encoder: expected vec operand for {expr}, got bank {bk!r}")

    def alloc_idx_for_dim(dim: str, *, allow_zero: bool = True) -> int:
        lo = 0 if (allow_zero and dim not in fold_reserved_dims) else 1
        return _alloc_slot("idx", lo, MAX_IDX_SLOTS, dim=dim)

    def encode_idx_expr(ix: Expr, dim_sym: str, cur_env: Dict[str, Tuple[str, int, Any]]) -> int:
        if dim_sym.isdigit():
            if isinstance(ix, NumLit):
                return int(ix.value)
            if isinstance(ix, VarRef) and ix.name in cur_env:
                info_i = cur_env[ix.name]
                if info_i[0] == "i" and isinstance(info_i[2], tuple) and len(info_i[2]) == 2 and info_i[2][0] == "wt_bound":
                    if 0 < int(info_i[2][1]) <= int(dim_sym) and 0 <= info_i[1] < 64:
                        return 128 + int(info_i[1])
            raise BeanCompileError(f"Expected static int literal or bounded while_tile iter var for dim {dim_sym!r}, got {ix}")
        bank, slot, ex = encode_expr(ix, cur_env, prefer_bank="idx", expect_dim=dim_sym)
        if bank == "idx":
            ex_dim = ex[0] if isinstance(ex, tuple) else ex
            if ex_dim != dim_sym:
                raise BeanCompileError(f"Expected idx:{dim_sym} encoding for {ix}, got idx:{ex_dim}")
            return slot
        raise BeanCompileError(f"Expected idx:{dim_sym} encoding for {ix}, got {bank}")

    def _monoid_encode_params(monoid_str: str) -> Tuple[int, int, int, List[str]]:
        from bean_typecheck import parse_monoid_info
        mi = parse_monoid_info(monoid_str)
        if len(mi.components) == 1:
            c0 = mi.components[0]
            if c0 in SCALAR_MONOIDS:
                return SCALAR_MONOIDS.index(c0), 0, 0, list(mi.state_types)
            if c0 == "OnlineSoftmax":
                assert mi.vec_dim is not None
                return MON_ONLINE_SOFTMAX, dims.index(mi.vec_dim), 0, list(mi.state_types)
            if c0 == "SumVec":
                assert mi.vec_dim is not None
                return MON_SUM_VEC, dims.index(mi.vec_dim), 0, list(mi.state_types)
            if c0.startswith("TopK(") and mi.topk_k is not None:
                return MON_TOPK, mi.topk_k - 1, 0, list(mi.state_types)
        if len(mi.components) == 2 and all(c in SCALAR_MONOIDS for c in mi.components):
            return MON_PRODUCT2, SCALAR_MONOIDS.index(mi.components[0]), SCALAR_MONOIDS.index(mi.components[1]), list(mi.state_types)
        if len(mi.components) == 3 and all(c in SCALAR_MONOIDS for c in mi.components):
            b_v = SCALAR_MONOIDS.index(mi.components[0])
            c_v = (SCALAR_MONOIDS.index(mi.components[1]) << 4) | SCALAR_MONOIDS.index(mi.components[2])
            return MON_PRODUCT3, b_v, c_v, list(mi.state_types)
        raise BeanCompileError(f"Unsupported monoid for v2 encoder: {monoid_str!r}")

    _UNARY_OP_TO_V2 = {
        "-": "neg_f", "abs": "abs_f", "exp": "exp_f", "log": "log_f", "log1p": "log1p_f",
        "expm1": "expm1_f", "sqrt": "sqrt_f", "rsqrt": "rsqrt_f", "tanh": "tanh_f",
        "sigmoid": "sigmoid_f", "softplus": "softplus_f", "logsigmoid": "logsigmoid_f",
        "erf": "erf_f", "sin": "sin_f", "cos": "cos_f", "floor": "floor_f",
        "ceil": "ceil_f", "round": "round_f", "trunc": "trunc_f",
        "f16": "cast_f16", "bf16": "cast_bf16", "f8e4m3": "cast_f8e4m3", "f8e5m2": "cast_f8e5m2",
        "f4e2m1": "cast_f4e2m1", "cast_f4e2m1": "cast_f4e2m1",
        "stop_grad": "stop_grad",
    }
    _BINOP_F_TO_V2 = {
        "+": "add_f", "-": "sub_f", "*": "mul_f", "/": "div_f",
        "max": "max_f", "min": "min_f", "pow": "pow_f",
        "quant_i8": "quant_i8", "quant_f8e4m3": "quant_f8e4m3", "quant_f8e5m2": "quant_f8e5m2",
        "quant_f4e2m1": "quant_f4e2m1", "dequant_nvfp4": "dequant_nvfp4",
        "straight_through": "straight_through",
    }
    _BINOP_I_TO_V2 = {
        "+": "add_i", "-": "sub_i", "*": "mul_i", "floordiv": "floordiv_i",
        "bit_and": "bit_and", "bit_or": "bit_or", "bit_xor": "bit_xor", "shl": "shl", "shr": "shr",
    }

    def encode_expr(
        e: Expr,
        cur_env: Dict[str, Tuple[str, int, Any]],
        *,
        prefer_bank: Optional[str] = None,
        expect_dim: Optional[str] = None,
    ) -> Tuple[str, int, Any]:
        # Sethi-Ullman temporary-slot recycling: once a compound subexpression produces its
        # result slot, every intermediate temp slot allocated solely for its children is dead
        # and immediately released, so deep/wide trees (e.g. 511-node binary trees or 128-deep
        # unary chains) encode in O(height) registers instead of O(nodes).
        if isinstance(e, (UnaryOp, BinOp, BitOpExpr, MaskExpr, ClampExpr, SafeIdxExpr, RandExpr, GatherExpr, ContractExpr, ContractSp24Expr, SortExpr, OracleCallExpr, LetExpr)):
            snap = {k: set(v) for k, v in stmt_temps.items()}
            res = _encode_expr_impl(e, cur_env, prefer_bank=prefer_bank, expect_dim=expect_dim)
            stmt_temps.clear()
            for tk, tv in snap.items():
                stmt_temps[tk] = tv
            rbk, rsl, rex = res
            rdim = (rex[0] if isinstance(rex, tuple) else rex) if rbk in ("idx", "vec", "ivec") else None
            stmt_temps.setdefault((rbk, rdim), set()).add(rsl)
            return res
        return _encode_expr_impl(e, cur_env, prefer_bank=prefer_bank, expect_dim=expect_dim)

    def _encode_expr_impl(
        e: Expr,
        cur_env: Dict[str, Tuple[str, int, Any]],
        *,
        prefer_bank: Optional[str] = None,
        expect_dim: Optional[str] = None,
    ) -> Tuple[str, int, Any]:
        if isinstance(e, AbsentExpr):
            dst = alloc_opt()
            emit_word("absent_val", 0, dst, 0, 0, 0)
            return ("opt", dst, "absent")

        if isinstance(e, NumLit):
            if prefer_bank == "i" and _is_int_lit_i32(e):
                return ("i", _emit_const_i(int(e.value)), None)
            ci = ensure_f_const(float(e.value))
            dst = alloc_f()
            emit_word("const_f", 0, dst, ci, 0, 0)
            return ("f", dst, None)

        if isinstance(e, VarRef):
            info = cur_env[e.name]
            if prefer_bank == "f" and info[0] in ("i", "idx"):
                i_sl = _to_i_slot(info[0], info[1], info[2])
                dst = alloc_f()
                emit_word("cast_f32", 0, dst, i_sl, 0, 0)
                return ("f", dst, None)
            if prefer_bank == "i" and info[0] == "idx":
                return ("i", _to_i_slot(info[0], info[1], info[2]), None)
            return info

        if isinstance(e, UnaryOp):
            if e.op == "!":
                sa = encode_as_b(e.arg, cur_env)
                dst = alloc_b()
                emit_word("logic_not", 0, dst, sa, 0, 0)
                return ("b", dst, None)
            if e.op in ("isfinite", "isnan", "isinf"):
                sa = encode_as_f(e.arg, cur_env)
                dst = alloc_b()
                emit_word(f"{e.op}_f", 0, dst, sa, 0, 0)
                return ("b", dst, None)
            if e.op == "bit_not":
                sa = encode_as_i(e.arg, cur_env)
                dst = alloc_i()
                emit_word("bit_not", 0, dst, sa, 0, 0)
                return ("i", dst, None)
            if e.op == "-" and prefer_bank == "i":
                neg_iv = _exact_int_lit(e)
                if neg_iv is not None:
                    return ("i", _emit_const_i(neg_iv), None)
                if _is_exact_int_operand(e.arg, cur_env):
                    z_sl = _emit_const_i(0)
                    a_sl = encode_as_i(e.arg, cur_env)
                    dst = alloc_i()
                    emit_word("sub_i", 0, dst, z_sl, a_sl, 0)
                    return ("i", dst, None)
            if e.op == "f32":
                bk, sa, ex = encode_expr(e.arg, cur_env, prefer_bank="i" if _is_int_ast(e.arg, cur_env) else None)
                if bk == "vec":
                    vdims = sorted(d for d in vec_next.keys())
                    dst = alloc_vec(ex)
                    emit_word("vec_unop_ext", VEC_EXT_UNOPS.index("f32"), dst, sa, 0, vdims.index(ex))
                    return ("vec", dst, ex)
                dst = alloc_f()
                if bk in ("i", "idx"):
                    emit_word("cast_f32", 0, dst, _to_i_slot(bk, sa, ex), 0, 0)
                elif bk == "f":
                    emit_word("cast_f32", 1, dst, sa, 0, 0)
                else:
                    raise BeanCompileError(f"v2 encoder: f32() unsupported bank {bk!r}")
                return ("f", dst, None)
            if e.op == "i32":
                if _is_exact_int_operand(e.arg, cur_env):
                    return ("i", encode_as_i(e.arg, cur_env), None)
                sa = encode_as_f(e.arg, cur_env)
                dst = alloc_i()
                emit_word("cast_i32", 0, dst, sa, 0, 0)
                return ("i", dst, None)
            if e.op == "u32":
                bk_u, sa_u, ex_u = encode_expr(e.arg, cur_env, prefer_bank="i" if _is_exact_int_operand(e.arg, cur_env) else None)
                dst = alloc_i()
                if bk_u in ("i", "idx"):
                    emit_word("bfe_u32", 1, dst, _to_i_slot(bk_u, sa_u, ex_u), 0, 0)
                else:
                    emit_word("bfe_u32", 2, dst, sa_u, 0, 0)
                return ("i", dst, None)
            if e.op == "popc":
                bk_p, sa_p, ex_p = encode_expr(e.arg, cur_env, prefer_bank="i" if _is_exact_int_operand(e.arg, cur_env) else None)
                dst = alloc_i()
                if bk_p in ("i", "idx"):
                    emit_word("popc_u32", 0, dst, _to_i_slot(bk_p, sa_p, ex_p), 0, 0)
                else:
                    emit_word("popc_u32", 1, dst, sa_p, 0, 0)
                return ("i", dst, None)
            if e.op in ("i8", "u8"):
                bk_u, sa_u, ex_u = encode_expr(e.arg, cur_env)
                dst = alloc_i()
                if bk_u in ("i", "idx"):
                    emit_word("cast_i8" if e.op == "i8" else "cast_u8", 1, dst, _to_i_slot(bk_u, sa_u, ex_u), 0, 0)
                else:
                    emit_word("cast_i8" if e.op == "i8" else "cast_u8", 0, dst, sa_u, 0, 0)
                return ("i", dst, None)
            if e.op == "e8m0_scale":
                sa_e = encode_as_i(e.arg, cur_env, allow_float_trunc=True)
                dst = alloc_f()
                emit_word("e8m0_scale", 0, dst, sa_e, 0, 0)
                return ("f", dst, None)
            if e.op in ("unpack_i4_lo", "unpack_i4_hi"):
                sa_p = encode_as_i(e.arg, cur_env, allow_float_trunc=True)
                dst = alloc_i()
                emit_word(e.op, 0, dst, sa_p, 0, 0)
                return ("i", dst, None)
            if e.op in ("unpack_f4_lo", "unpack_f4_hi"):
                sa_p = encode_as_i(e.arg, cur_env, allow_float_trunc=True)
                dst = alloc_f()
                emit_word(e.op, 0, dst, sa_p, 0, 0)
                return ("f", dst, None)
            if e.op == "lift_lse":
                bk, sa, ex = encode_expr(e.arg, cur_env)
                if bk in ("i", "idx"):
                    sa_f = alloc_f()
                    emit_word("cast_f32", 0, sa_f, _to_i_slot(bk, sa, ex), 0, 0)
                    bk, sa = "f", sa_f
                if bk not in ("f", "opt"):
                    raise BeanCompileError(f"v2 encoder: lift_lse() unsupported bank {bk!r}")
                dst = alloc_lse()
                emit_word("lift_lse", 1 if bk == "opt" else 0, dst, sa, 0, 0)
                return ("lse", dst, ex)
            bk, sa, ex = encode_expr(e.arg, cur_env)
            if bk == "vec":
                vdims = sorted(d for d in vec_next.keys())
                dst = alloc_vec(ex)
                if e.op in VEC_UNOPS:
                    emit_word("vec_unop", VEC_UNOPS.index(e.op), dst, sa, 0, vdims.index(ex))
                elif e.op in VEC_EXT_UNOPS:
                    emit_word("vec_unop_ext", VEC_EXT_UNOPS.index(e.op), dst, sa, 0, vdims.index(ex))
                else:
                    raise BeanCompileError(f"v2 encoder: unsupported vector unary op {e.op!r}")
                return ("vec", dst, ex)
            if bk in ("i", "idx"):
                sa_f = alloc_f()
                emit_word("cast_f32", 0, sa_f, _to_i_slot(bk, sa, ex), 0, 0)
                sa = sa_f
            elif bk != "f":
                raise BeanCompileError(f"v2 encoder: unary op {e.op!r} unsupported bank {bk!r}")
            dst = alloc_f()
            emit_word(_UNARY_OP_TO_V2[e.op], 0, dst, sa, 0, 0)
            return ("f", dst, None)

        if isinstance(e, BitOpExpr):
            if e.op == "bfe":
                sx = encode_as_i(e.args[0], cur_env, allow_float_trunc=True)
                sp = encode_as_i(e.args[1], cur_env, allow_float_trunc=True)
                sw = encode_as_i(e.args[2], cur_env, allow_float_trunc=True)
                dst = alloc_i()
                emit_word("bfe_u32", 0, dst, sx, sp, sw)
                return ("i", dst, None)
            if e.op == "bfi":
                sd = encode_as_i(e.args[0], cur_env, allow_float_trunc=True)
                ss = encode_as_i(e.args[1], cur_env, allow_float_trunc=True)
                sp = encode_as_i(e.args[2], cur_env, allow_float_trunc=True)
                sw = encode_as_i(e.args[3], cur_env, allow_float_trunc=True)
                dst = alloc_i()
                emit_word("bfi_u32", sw, dst, sd, ss, sp)
                return ("i", dst, None)
            if e.op in ("fshl", "fshr"):
                shi = encode_as_i(e.args[0], cur_env, allow_float_trunc=True)
                slo = encode_as_i(e.args[1], cur_env, allow_float_trunc=True)
                ssh = encode_as_i(e.args[2], cur_env, allow_float_trunc=True)
                dst = alloc_i()
                emit_word(f"{e.op}_u32", 0, dst, shi, slo, ssh)
                return ("i", dst, None)
            if e.op == "warp_lut":
                sl = encode_as_i(e.args[1], cur_env, allow_float_trunc=True)
                if _is_int_ast(e.args[0], cur_env):
                    sv = encode_as_i(e.args[0], cur_env, allow_float_trunc=True)
                    dst = alloc_i()
                    emit_word("warp_lut", 1, dst, sv, sl, 0)
                    return ("i", dst, None)
                sv = encode_as_f(e.args[0], cur_env)
                dst = alloc_f()
                emit_word("warp_lut", 0, dst, sv, sl, 0)
                return ("f", dst, None)
            raise BeanCompileError(f"v2 encoder: unsupported BitOpExpr {e.op!r}")

        if isinstance(e, ClampExpr):
            bk_x, sx, ex_x = encode_expr(e.expr, cur_env)
            slo = encode_as_f(e.lo, cur_env)
            shi = encode_as_f(e.hi, cur_env)
            if bk_x == "vec":
                vdims = sorted(d for d in vec_next.keys())
                dst = alloc_vec(ex_x)
                emit_word("vec_clamp", vdims.index(ex_x), dst, sx, slo, shi)
                return ("vec", dst, ex_x)
            if bk_x in ("i", "idx"):
                sx_f = alloc_f()
                emit_word("cast_f32", 0, sx_f, _to_i_slot(bk_x, sx, ex_x), 0, 0)
                sx = sx_f
            elif bk_x != "f":
                raise BeanCompileError(f"v2 encoder: clamp() unsupported bank {bk_x!r}")
            dst = alloc_f()
            emit_word("clamp_f", 0, dst, sx, slo, shi)
            if prefer_bank == "i":
                dst_i = alloc_i()
                emit_word("cast_i32", 0, dst_i, dst, 0, 0)
                return ("i", dst_i, None)
            return ("f", dst, None)

        if isinstance(e, SafeIdxExpr):
            if _is_exact_int_operand(e.expr, cur_env):
                sa = encode_as_i(e.expr, cur_env)
                sub = SAFE_IDX_OPS.index(e.op)
            else:
                sa = encode_as_f(e.expr, cur_env)
                sub = SAFE_IDX_OPS.index(e.op) | 2
            dst = alloc_idx_for_dim(e.bound_dim)
            emit_word("safe_idx", sub, dst, sa, dims.index(e.bound_dim), 0)
            return ("idx", dst, e.bound_dim)

        if isinstance(e, PermuteExpr):
            nd_tensors = [p for p in read_tensors if len(p.shape) >= 2]
            t_idx = next(i for i, p in enumerate(nd_tensors) if p.name == e.tensor)
            if t_idx >= 256:
                raise BeanCompileError(f"v2 encoder: permute_view tensor index {t_idx} exceeds 255")
            # Encode permutation as Lehmer code
            avail = list(range(len(e.perm)))
            code = 0
            mult = 1
            for ax in e.perm:
                pos_a = avail.index(ax)
                avail.pop(pos_a)
                code += pos_a * mult
                mult *= (len(avail) + 1)
            if code >= 256:
                raise BeanCompileError(f"v2 encoder: permute({e.tensor}, {e.perm}) Lehmer code {code} exceeds 255")
            dst = alloc_view()
            active_view_slots.add(dst)
            emit_word("permute_view", 0, dst, t_idx, code, 0)
            return ("view", dst, (e.tensor, list(e.perm)))

        if isinstance(e, OuterExpr):
            su, d1 = encode_as_vec(e.lhs, cur_env)
            sv, d2 = encode_as_vec(e.rhs, cur_env)
            vdims = sorted(d for d in vec_next.keys())
            dst = alloc_mat()
            active_mat_slots.add(dst)
            emit_word("outer_prod", vdims.index(d1), dst, su, sv, vdims.index(d2))
            return ("mat", dst, (d1, d2))

        if isinstance(e, SortExpr):
            sv, vd = encode_as_vec(e.expr, cur_env)
            vdims = sorted(d for d in vec_next.keys())
            if e.op.startswith("argsort"):
                dst = alloc_ivec(vd)
                emit_word("sort_vec", SORT_OPS.index(e.op), dst, sv, vdims.index(vd), 0)
                return ("ivec", dst, vd)
            dst = alloc_vec(vd)
            emit_word("sort_vec", SORT_OPS.index(e.op), dst, sv, vdims.index(vd), 0)
            return ("vec", dst, vd)

        if isinstance(e, IndexExpr):
            # Local vector / ivec / mat / view indexing
            if e.tensor in cur_env:
                bk, sl, ex = cur_env[e.tensor]
                if bk == "vec":
                    if len(e.indices) == 1 and e.indices[0] is None:
                        return ("vec", sl, ex)
                    ix_s = encode_idx_expr(e.indices[0], ex, cur_env)  # type: ignore[arg-type]
                    vdims = sorted(d for d in vec_next.keys())
                    dst = alloc_f()
                    emit_word("vec_index", vdims.index(ex), dst, sl, ix_s, 0)
                    return ("f", dst, None)
                if bk == "ivec":
                    ix_s = encode_idx_expr(e.indices[0], ex, cur_env)  # type: ignore[arg-type]
                    idims = sorted(d for d in ivec_next.keys())
                    dst = alloc_i()
                    emit_word("vec_index", 0x80 | idims.index(ex), dst, sl, ix_s, 0)
                    return ("i", dst, None)
                if bk == "mat":
                    d1, d2 = ex
                    i0 = encode_idx_expr(e.indices[0], d1, cur_env)  # type: ignore[arg-type]
                    i1 = encode_idx_expr(e.indices[1], d2, cur_env)  # type: ignore[arg-type]
                    mpos = sorted(active_mat_slots).index(sl)
                    dst = alloc_f()
                    emit_word("mat_index", mpos, dst, i0, i1, 0)
                    return ("f", dst, None)
                if bk == "view":
                    if e.indices and e.indices[-1] is None:
                        raise BeanCompileError(
                            f"v2 encoder: slice indexing `:` on permuted view {e.tensor!r} is not supported"
                        )
                    base_tn, perm = ex
                    base_p = read_map[base_tn]
                    psh = [base_p.shape[ax] for ax in perm]
                    sels = [encode_idx_expr(ix, dsym, cur_env) for ix, dsym in zip(e.indices, psh)]  # type: ignore[arg-type]
                    a_b, b_b, c_b = _pack_tensor_sels(psh, sels, ctx=f"view load {e.tensor}")
                    vpos = sorted(active_view_slots).index(sl)
                    out_bk = "f" if base_p.dtype in FLOAT_DTYPES else "i"
                    dst = alloc_f() if out_bk == "f" else alloc_i()
                    emit_word("load_tensor", 0x80 | vpos, dst, a_b, b_b, c_b)
                    return (out_bk, dst, None)

            p = read_map[e.tensor]
            if e.indices[-1] is None:
                fl_tensors = [t for t in read_tensors if t.dtype in FLOAT_DTYPES and len(t.shape) >= 1]
                t_idx = next(i for i, t in enumerate(fl_tensors) if t.name == e.tensor)
                if t_idx >= 256:
                    raise BeanCompileError(f"v2 encoder: load_slice tensor index {t_idx} exceeds 255")
                sels = [encode_idx_expr(ix, dsym, cur_env) for ix, dsym in zip(e.indices[:-1], p.shape[:-1])]  # type: ignore[arg-type]
                a_b, b_b, c_b = _pack_tensor_sels(p.shape[:-1], sels, ctx=f"load_slice {e.tensor}")
                vdim = p.shape[-1]
                dst = alloc_vec(vdim)
                emit_word("load_slice", t_idx, dst, a_b, b_b, c_b)
                return ("vec", dst, vdim)
            t_idx = next(i for i, t in enumerate(read_tensors) if t.name == e.tensor)
            if t_idx >= 128:
                raise BeanCompileError(f"v2 encoder: load_tensor index {t_idx} exceeds 127")
            sels = [encode_idx_expr(ix, dsym, cur_env) for ix, dsym in zip(e.indices, p.shape)]  # type: ignore[arg-type]
            a_b, b_b, c_b = _pack_tensor_sels(p.shape, sels, ctx=f"load_tensor {e.tensor}")
            out_bk = "f" if p.dtype in FLOAT_DTYPES else "i"
            dst = alloc_f() if out_bk == "f" else alloc_i()
            emit_word("load_tensor", t_idx, dst, a_b, b_b, c_b)
            return (out_bk, dst, None)

        if isinstance(e, GatherExpr):
            p = read_map[e.tensor]
            t_idx = next(i for i, t in enumerate(read_tensors) if t.name == e.tensor)
            if t_idx >= 256:
                raise BeanCompileError(f"v2 encoder: gather_tensor index {t_idx} exceeds 255")
            sels = [encode_idx_expr(ix, dsym, cur_env) for ix, dsym in zip(e.indices, p.shape)]
            a_b, b_b, c_b = _pack_tensor_sels(p.shape, sels, ctx=f"gather_tensor {e.tensor}")
            out_bk = "f" if p.dtype in FLOAT_DTYPES else "i"
            dst = alloc_f() if out_bk == "f" else alloc_i()
            emit_word("gather_tensor", t_idx, dst, a_b, b_b, c_b)
            return (out_bk, dst, None)

        if isinstance(e, ContractSp24Expr):
            if not (isinstance(e.a_nz, IndexExpr) and isinstance(e.a_meta, IndexExpr) and isinstance(e.b, IndexExpr)):
                raise BeanCompileError("v2 encoder: contract_sp24 operands must be IndexExpr slices")
            anz_p = in_map_enc[e.a_nz.tensor]
            am_p = in_map_enc[e.a_meta.tensor]
            b_p = in_map_enc[e.b.tensor]
            if len(anz_p.shape) - 1 > 3 or len(am_p.shape) - 1 > 3 or len(b_p.shape) - 1 > 3:
                raise BeanCompileError(
                    f"v2 encoder: contract_sp24 operands ({anz_p.name}, {am_p.name}, {b_p.name}) exceed 4D limit"
                )
            t_idx = next(
                i for i, (at, mt, bt) in enumerate(sp24_triples)
                if at == anz_p.name and mt == am_p.name and bt == b_p.name
            )
            if t_idx >= 128:
                raise BeanCompileError(f"v2 encoder: contract_sp24 triple index {t_idx} exceeds 127")
            anz_kax = e.a_nz.indices.index(None)
            am_kax = e.a_meta.indices.index(None)
            b_kax = e.b.indices.index(None)
            ls = [encode_idx_expr(ix, ds, cur_env) for ax, (ix, ds) in enumerate(zip(e.a_nz.indices, anz_p.shape)) if ax != anz_kax]  # type: ignore[arg-type]
            ms = [encode_idx_expr(ix, ds, cur_env) for ax, (ix, ds) in enumerate(zip(e.a_meta.indices, am_p.shape)) if ax != am_kax]  # type: ignore[arg-type]
            rs = [encode_idx_expr(ix, ds, cur_env) for ax, (ix, ds) in enumerate(zip(e.b.indices, b_p.shape)) if ax != b_kax]  # type: ignore[arg-type]
            if any(not (0 <= s < 16) for s in ls + ms + rs):
                raise BeanCompileError("v2 encoder: contract_sp24 operand index selector exceeds 4-bit range 0..15")
            while len(ls) < 3:
                ls.append(0)
            while len(ms) < 3:
                ms.append(0)
            while len(rs) < 3:
                rs.append(0)
            needs_cfg = (
                anz_kax != len(anz_p.shape) - 1
                or am_kax != len(am_p.shape) - 1
                or b_kax != len(b_p.shape) - 1
                or ms != ls
                or not e.b.transposed
                or e.a_nz.transposed
            )
            if needs_cfg:
                cfg_dst = (
                    (anz_kax & 0x03)
                    | ((am_kax & 0x03) << 2)
                    | ((b_kax & 0x03) << 4)
                    | ((1 if e.b.transposed else 0) << 6)
                    | ((1 if e.a_nz.transposed else 0) << 7)
                )
                emit_word("contract_sp24", 0x80, cfg_dst, ms[0] & 0x0F, ms[1] & 0x0F, ms[2] & 0x0F)
            a_b = (ls[0] & 0x0F) | ((ls[1] & 0x0F) << 4)
            b_b = (rs[0] & 0x0F) | ((rs[1] & 0x0F) << 4)
            c_b = (ls[2] & 0x0F) | ((rs[2] & 0x0F) << 4)
            dst = alloc_f()
            emit_word("contract_sp24", t_idx, dst, a_b, b_b, c_b)
            return ("f", dst, None)

        if isinstance(e, ContractExpr):
            def _is_plain_contract_enc(ce: ContractExpr) -> bool:
                if not (isinstance(ce.lhs, IndexExpr) and isinstance(ce.rhs, IndexExpr)):
                    return False
                if ce.lhs.tensor not in in_map_enc or ce.rhs.tensor not in in_map_enc:
                    return False
                if ce.lhs.tensor in cur_env or ce.rhs.tensor in cur_env:
                    return False
                lp_c, rp_c = in_map_enc[ce.lhs.tensor], in_map_enc[ce.rhs.tensor]
                if len(ce.lhs.indices) != len(lp_c.shape) or len(ce.rhs.indices) != len(rp_c.shape):
                    return False
                if ce.lhs.indices[-1] is not None or ce.rhs.indices[-1] is not None:
                    return False
                if any(ix is None or isinstance(ix, SliceRange) or _is_k_gather_slice(ix) for ix in ce.lhs.indices[:-1]):
                    return False
                if any(ix is None or isinstance(ix, SliceRange) or _is_k_gather_slice(ix) for ix in ce.rhs.indices[:-1]):
                    return False
                return (lp_c.name, rp_c.name, lp_c.shape[-1]) in contract_pairs

            if _is_plain_contract_enc(e):
                assert isinstance(e.lhs, IndexExpr) and isinstance(e.rhs, IndexExpr)
                lp = read_map[e.lhs.tensor]
                rp = read_map[e.rhs.tensor]
                if len(lp.shape) - 1 > 3 or len(rp.shape) - 1 > 3:
                    raise BeanCompileError(
                        f"v2 encoder: contract operands ({lp.name} rank {len(lp.shape)}, "
                        f"{rp.name} rank {len(rp.shape)}) exceed 4D contract limit"
                    )
                p_idx = next(
                    i for i, (lt, rt, kd) in enumerate(contract_pairs)
                    if lt == lp.name and rt == rp.name and kd == lp.shape[-1]
                )
                if p_idx >= 256:
                    raise BeanCompileError(f"v2 encoder: contract pair index {p_idx} exceeds 255")
                ls = [encode_idx_expr(ix, ds, cur_env) for ix, ds in zip(e.lhs.indices[:-1], lp.shape[:-1])]  # type: ignore[arg-type]
                rs = [encode_idx_expr(ix, ds, cur_env) for ix, ds in zip(e.rhs.indices[:-1], rp.shape[:-1])]  # type: ignore[arg-type]
                if any(not (0 <= s < 16) for s in ls + rs):
                    raise BeanCompileError("v2 encoder: contract operand index selector exceeds 4-bit range 0..15")
                while len(ls) < 3:
                    ls.append(0)
                while len(rs) < 3:
                    rs.append(0)
                a_b = (ls[0] & 0x0F) | ((ls[1] & 0x0F) << 4)
                b_b = (rs[0] & 0x0F) | ((rs[1] & 0x0F) << 4)
                c_b = (ls[2] & 0x0F) | ((rs[2] & 0x0F) << 4)
                dst = alloc_f()
                emit_word("contract", p_idx, dst, a_b, b_b, c_b)
                return ("f", dst, None)

            # Extended v0.5.2 operand-view / SliceRange / k_gather / BlockScale / K-mask contraction via `contract_view`
            next_cv = [0]
            next_sc = [0]

            def _alloc_cv_sl() -> int:
                s = next_cv[0]
                if s >= 16:
                    raise BeanCompileError("v2 encoder: contract_view operand slot bank (16) exhausted")
                next_cv[0] = s + 1
                return s

            def _alloc_sc_sl() -> int:
                s = next_sc[0]
                if s >= 16:
                    raise BeanCompileError("v2 encoder: contract_view scale/mask slot bank (16) exhausted")
                next_sc[0] = s + 1
                return s

            def _cv_has_slice(x: Expr) -> bool:
                if isinstance(x, IndexExpr):
                    return x.is_slice
                if isinstance(x, UnaryOp):
                    return _cv_has_slice(x.arg)
                if isinstance(x, BinOp):
                    return _cv_has_slice(x.lhs) or _cv_has_slice(x.rhs)
                if isinstance(x, ClampExpr):
                    return _cv_has_slice(x.expr)
                if isinstance(x, BlockScaleExpr):
                    return _cv_has_slice(x.expr)
                if isinstance(x, MaskExpr):
                    return _cv_has_slice(x.true_val) or _cv_has_slice(x.false_val)
                return False

            def _encode_cv_scale_slice(sc_ie: IndexExpr) -> int:
                sp_s = in_map_enc[sc_ie.tensor]
                t_idx_s = next(i for i, p in enumerate(in_all_tensors) if p.name == sp_s.name)
                if t_idx_s >= 256:
                    raise BeanCompileError(f"v2 encoder: contract_view scale tensor index {t_idx_s} exceeds 255")
                if len(sp_s.shape) - 1 > 3:
                    raise BeanCompileError(f"v2 encoder: contract_view scale tensor {sp_s.name} rank exceeds 4D limit")
                sc_kax = sc_ie.indices.index(None)
                sels_s = [
                    encode_idx_expr(ix, ds, cur_env)  # type: ignore[arg-type]
                    for ax, (ix, ds) in enumerate(zip(sc_ie.indices, sp_s.shape))
                    if ax != sc_kax
                ]
                if any(not (0 <= sv < 16) for sv in sels_s):
                    raise BeanCompileError("v2 encoder: contract_view scale index selector exceeds 4-bit range 0..15")
                while len(sels_s) < 3:
                    sels_s.append(0)
                sc_sl = _alloc_sc_sl()
                b_sc = (sc_kax & 0x07) | ((sels_s[0] & 0x0F) << 4)
                c_sc = (sels_s[1] & 0x0F) | ((sels_s[2] & 0x0F) << 4)
                emit_word("contract_view", 0x85, sc_sl, t_idx_s, b_sc, c_sc)
                return sc_sl

            def _encode_cv_operand(op_e: Expr) -> int:
                if isinstance(op_e, MaskExpr) and isinstance(op_e.false_val, AbsentExpr):
                    in_sl = _encode_cv_operand(op_e.true_val)
                    cond_e = op_e.cond
                    if isinstance(cond_e, BinOp) and cond_e.op in CMP_OPS:
                        if isinstance(cond_e.lhs, IndexExpr) and cond_e.lhs.is_slice:
                            sc_sl = _encode_cv_scale_slice(cond_e.lhs)
                            if _is_exact_int_operand(cond_e.rhs, cur_env):
                                s_v = encode_as_i(cond_e.rhs, cur_env)
                                is_i_f = 1
                            else:
                                s_v = encode_as_f(cond_e.rhs, cur_env)
                                is_i_f = 0
                            dst_sl = _alloc_cv_sl()
                            c_km = (1 << 6) | (0 << 4) | (is_i_f << 3) | CMP_OPS.index(cond_e.op)
                            emit_word("contract_view", 0x87, dst_sl, (in_sl & 0x0F) | ((sc_sl & 0x0F) << 4), s_v, c_km)
                            return dst_sl
                        if isinstance(cond_e.rhs, IndexExpr) and cond_e.rhs.is_slice:
                            sc_sl = _encode_cv_scale_slice(cond_e.rhs)
                            if _is_exact_int_operand(cond_e.lhs, cur_env):
                                s_v = encode_as_i(cond_e.lhs, cur_env)
                                is_i_f = 1
                            else:
                                s_v = encode_as_f(cond_e.lhs, cur_env)
                                is_i_f = 0
                            dst_sl = _alloc_cv_sl()
                            c_km = (1 << 6) | (1 << 4) | (is_i_f << 3) | CMP_OPS.index(cond_e.op)
                            emit_word("contract_view", 0x87, dst_sl, (in_sl & 0x0F) | ((sc_sl & 0x0F) << 4), s_v, c_km)
                            return dst_sl
                    if not _cv_has_slice(cond_e):
                        b_sl = encode_as_b(cond_e, cur_env)
                        dst_sl = _alloc_cv_sl()
                        emit_word("contract_view", 0x87, dst_sl, in_sl & 0x0F, b_sl, 0)
                        return dst_sl
                    raise BeanCompileError(f"v2 encoder: unsupported contract_view K-mask predicate {cond_e}")

                if isinstance(op_e, BlockScaleExpr):
                    if not isinstance(op_e.scale, IndexExpr):
                        raise BeanCompileError("v2 encoder: block_scale scale operand must be an IndexExpr slice")
                    if not (1 <= op_e.block_size <= 4095):
                        raise BeanCompileError(f"v2 encoder: block_scale block_size {op_e.block_size} out of 1..4095")
                    in_sl = _encode_cv_operand(op_e.expr)
                    sc_sl = _encode_cv_scale_slice(op_e.scale)
                    dst_sl = _alloc_cv_sl()
                    hi_blk = (op_e.block_size >> 8) & 0x0F
                    lo_blk = op_e.block_size & 0xFF
                    emit_word("contract_view", 0x84, (dst_sl & 0x0F) | (hi_blk << 4), in_sl, sc_sl, lo_blk)
                    return dst_sl

                if isinstance(op_e, UnaryOp) and op_e.op in _CV_CAST_OPS:
                    in_sl = _encode_cv_operand(op_e.arg)
                    dst_sl = _alloc_cv_sl()
                    emit_word("contract_view", 0x83, dst_sl, in_sl, _CV_CAST_OPS.index(op_e.op), 0)
                    return dst_sl

                if isinstance(op_e, UnaryOp) and op_e.op == "-" and _cv_has_slice(op_e.arg):
                    in_sl = _encode_cv_operand(op_e.arg)
                    z_sl = encode_as_f(NumLit(0.0), cur_env)
                    dst_sl = _alloc_cv_sl()
                    emit_word("contract_view", 0x86, dst_sl, z_sl, in_sl, (2 << 2) | _CV_LIN_OPS.index("-"))
                    return dst_sl

                if isinstance(op_e, ClampExpr) and _cv_has_slice(op_e.expr):
                    if _cv_has_slice(op_e.lo) or _cv_has_slice(op_e.hi):
                        raise BeanCompileError("v2 encoder: contract_view clamp() bounds must be scalar expressions")
                    in_sl = _encode_cv_operand(op_e.expr)
                    snap_cl = {k: set(v) for k, v in stmt_temps.items()}
                    lo_f = encode_as_f(op_e.lo, cur_env)
                    hi_f = encode_as_f(op_e.hi, cur_env)
                    stmt_temps.clear()
                    for tk, tv in snap_cl.items():
                        stmt_temps[tk] = tv
                    dst_sl = _alloc_cv_sl()
                    emit_word("contract_view", 0x89, dst_sl, in_sl, lo_f, hi_f)
                    return dst_sl

                if isinstance(op_e, BinOp) and op_e.op in _CV_LIN_OPS and _cv_has_slice(op_e):
                    l_has = _cv_has_slice(op_e.lhs)
                    r_has = _cv_has_slice(op_e.rhs)
                    op_c = _CV_LIN_OPS.index(op_e.op)
                    if l_has and r_has:
                        ls_sl = _encode_cv_operand(op_e.lhs)
                        rs_sl = _encode_cv_operand(op_e.rhs)
                        dst_sl = _alloc_cv_sl()
                        emit_word("contract_view", 0x86, dst_sl, ls_sl, rs_sl, (0 << 2) | op_c)
                        return dst_sl
                    if l_has:
                        ls_sl = _encode_cv_operand(op_e.lhs)
                        rs_f = encode_as_f(op_e.rhs, cur_env)
                        dst_sl = _alloc_cv_sl()
                        emit_word("contract_view", 0x86, dst_sl, ls_sl, rs_f, (1 << 2) | op_c)
                        return dst_sl
                    ls_f = encode_as_f(op_e.lhs, cur_env)
                    rs_sl = _encode_cv_operand(op_e.rhs)
                    dst_sl = _alloc_cv_sl()
                    emit_word("contract_view", 0x86, dst_sl, ls_f, rs_sl, (2 << 2) | op_c)
                    return dst_sl

                if isinstance(op_e, IndexExpr) and op_e.is_slice:
                    s_axes = op_e.slice_axes
                    if len(s_axes) != 1:
                        raise BeanCompileError(f"v2 encoder: contract_view operand must have exactly 1 slice axis, got {len(s_axes)}")
                    k_ax_o = s_axes[0]
                    k_ix_o = op_e.indices[k_ax_o]
                    if op_e.tensor in cur_env and cur_env[op_e.tensor][0] == "view":
                        _, v_sl, (base_tn, perm) = cur_env[op_e.tensor]
                        base_p = in_map_enc[base_tn]
                        eff_shape = [base_p.shape[ax] for ax in perm]
                        vpos = sorted(active_view_slots).index(v_sl)
                        if vpos >= 128:
                            raise BeanCompileError(f"v2 encoder: contract_view view index {vpos} exceeds 127")
                        a_sl = 0x80 | vpos
                    else:
                        tp_o = in_map_enc[op_e.tensor]
                        eff_shape = list(tp_o.shape)
                        t_idx_o = next(i for i, p in enumerate(in_contract_tensors) if p.name == tp_o.name)
                        if t_idx_o >= 128:
                            raise BeanCompileError(f"v2 encoder: contract_view tensor index {t_idx_o} exceeds 127")
                        a_sl = t_idx_o
                    if len(eff_shape) - 1 > 3 or k_ax_o >= 8:
                        raise BeanCompileError(f"v2 encoder: contract_view tensor {op_e.tensor} exceeds 4D limit")
                    sels_o = [
                        encode_idx_expr(ix, ds, cur_env)  # type: ignore[arg-type]
                        for ax, (ix, ds) in enumerate(zip(op_e.indices, eff_shape))
                        if ax != k_ax_o
                    ]
                    if any(not (0 <= sv < 16) for sv in sels_o):
                        raise BeanCompileError("v2 encoder: contract_view operand index selector exceeds 4-bit range 0..15")
                    while len(sels_o) < 3:
                        sels_o.append(0)
                    dst_sl = _alloc_cv_sl()
                    b_sl = (k_ax_o & 0x07) | ((1 if op_e.transposed else 0) << 3) | ((sels_o[0] & 0x0F) << 4)
                    c_sl = (sels_o[1] & 0x0F) | ((sels_o[2] & 0x0F) << 4)
                    emit_word("contract_view", 0x80, dst_sl, a_sl, b_sl, c_sl)
                    if isinstance(k_ix_o, SliceRange):
                        fl_sr = 0
                        sa_sr, sb_sr, sc_sr = 0, 0, 0
                        if k_ix_o.start is not None:
                            sa_sr = encode_as_i(k_ix_o.start, cur_env, allow_float_trunc=True)
                            fl_sr |= 1
                        if k_ix_o.stop is not None:
                            sb_sr = encode_as_i(k_ix_o.stop, cur_env, allow_float_trunc=True)
                            fl_sr |= 2
                        if k_ix_o.step is not None:
                            sc_sr = encode_as_i(k_ix_o.step, cur_env, allow_float_trunc=True)
                            fl_sr |= 4
                        if fl_sr:
                            emit_word("contract_view", 0x81, (dst_sl & 0x0F) | (fl_sr << 4), sa_sr, sb_sr, sc_sr)
                    elif _is_k_gather_slice(k_ix_o):
                        assert isinstance(k_ix_o, SafeIdxExpr) and isinstance(k_ix_o.expr, IndexExpr)
                        kg_idx = next(i for i, p in enumerate(kg_tensors) if p.name == k_ix_o.expr.tensor)
                        if kg_idx >= 256:
                            raise BeanCompileError(f"v2 encoder: contract_view k_gather index {kg_idx} exceeds 255")
                        emit_word("contract_view", 0x82, dst_sl, kg_idx, 0, 0)
                    return dst_sl

                raise BeanCompileError(f"v2 encoder: unsupported contract_view operand {op_e}")

            lhs_cv = _encode_cv_operand(e.lhs)
            rhs_cv = _encode_cv_operand(e.rhs)
            dst = alloc_f()
            emit_word("contract_view", 0x88, dst, lhs_cv, rhs_cv, 0)
            return ("f", dst, None)

        if isinstance(e, BinOp):
            if e.op in ("&&", "||"):
                sl = encode_as_b(e.lhs, cur_env)
                lazy_rhs = _needs_lazy(e.rhs)
                if lazy_rhs:
                    emit_word("lazy_expr", 0)
                sr = encode_as_b(e.rhs, cur_env)
                if lazy_rhs:
                    emit_word("lazy_expr", 1)
                dst = alloc_b()
                emit_word("logic_and" if e.op == "&&" else "logic_or", 0, dst, sl, sr, 0)
                return ("b", dst, None)
            if e.op in CMP_OPS:
                # Use exact `cmp_i` ONLY when BOTH operands are exact integer expressions/i32 literals!
                # Mixed int/float comparisons (e.g. `i < 1.5`, `i < X[i]`) MUST use `cmp_f` via float coercion!
                l_int = _is_exact_int_operand(e.lhs, cur_env)
                r_int = _is_exact_int_operand(e.rhs, cur_env)
                if l_int and r_int and (_is_int_ast(e.lhs, cur_env) or _is_int_ast(e.rhs, cur_env)):
                    sl = encode_as_i(e.lhs, cur_env)
                    sr = encode_as_i(e.rhs, cur_env)
                    dst = alloc_b()
                    emit_word("cmp_i", CMP_OPS.index(e.op), dst, sl, sr, 0)
                    return ("b", dst, None)
                sl = encode_as_f(e.lhs, cur_env)
                sr = encode_as_f(e.rhs, cur_env)
                dst = alloc_b()
                emit_word("cmp_f", CMP_OPS.index(e.op), dst, sl, sr, 0)
                return ("b", dst, None)
            if e.op == "mod":
                sl = encode_as_i(e.lhs, cur_env, allow_float_trunc=True)
                if isinstance(e.rhs, VarRef) and e.rhs.name in dim_set:
                    dst = alloc_idx_for_dim(e.rhs.name)
                    emit_word("mod_i", 1, dst, sl, dims.index(e.rhs.name), 0)
                    return ("idx", dst, e.rhs.name)
                sr = encode_as_i(e.rhs, cur_env, allow_float_trunc=True)
                dst = alloc_i()
                emit_word("mod_i", 0, dst, sl, sr, 0)
                return ("i", dst, None)
            if e.op in ("floordiv", "bit_and", "bit_or", "bit_xor", "shl", "shr") or (
                prefer_bank == "i"
                and e.op in ("+", "-", "*")
                and _is_exact_int_operand(e.lhs, cur_env)
                and _is_exact_int_operand(e.rhs, cur_env)
            ):
                allow_f = e.op == "floordiv"
                # Detect `floordiv(idx:D, k>=1)` which has type `idx:D` in Bean's type system!
                # Skip wrapping in a redundant `safe_idx` when the caller already requests the `i` bank
                # (e.g., `clamp_idx(floordiv(q, 64), Q_blks)`).
                fdiv_idx_dim: Optional[str] = None
                if e.op == "floordiv" and prefer_bank != "i" and _is_int_lit_i32(e.rhs) and int(e.rhs.value) >= 1:
                    bk_l, sl_l, ex_l = encode_expr(e.lhs, cur_env)
                    if bk_l == "idx":
                        fdiv_idx_dim = ex_l[0] if isinstance(ex_l, tuple) else ex_l
                        sl = _to_i_slot(bk_l, sl_l, ex_l)
                    elif bk_l == "i":
                        sl = sl_l
                    elif bk_l == "f":
                        sl = alloc_i()
                        emit_word("cast_i32", 0, sl, sl_l, 0, 0)
                    else:
                        raise BeanCompileError(f"v2 encoder: floordiv expected numeric lhs, got bank {bk_l!r}")
                else:
                    sl = encode_as_i(e.lhs, cur_env, allow_float_trunc=allow_f)
                sr = encode_as_i(e.rhs, cur_env, allow_float_trunc=allow_f)
                dst = alloc_i()
                emit_word(_BINOP_I_TO_V2[e.op], 0, dst, sl, sr, 0)
                if fdiv_idx_dim is not None:
                    idx_d = alloc_idx_for_dim(fdiv_idx_dim)
                    emit_word("safe_idx", 0, idx_d, dst, dims.index(fdiv_idx_dim), 0)
                    return ("idx", idx_d, fdiv_idx_dim)
                return ("i", dst, None)
            if e.op == "dequant":
                bk_dq, sl_dq, ex_dq = encode_expr(e.lhs, cur_env)
                sr_dq = encode_as_f(e.rhs, cur_env)
                dst = alloc_f()
                if bk_dq in ("i", "idx"):
                    emit_word("dequant", 1, dst, _to_i_slot(bk_dq, sl_dq, ex_dq), sr_dq, 0)
                elif bk_dq == "f":
                    emit_word("dequant", 0, dst, sl_dq, sr_dq, 0)
                else:
                    raise BeanCompileError(f"v2 encoder: dequant unsupported lhs bank {bk_dq!r}")
                return ("f", dst, None)
            if e.op == "dequant_mxfp4":
                sl_mx = encode_as_f(e.lhs, cur_env)
                bk_mx, sr_mx, ex_mx = encode_expr(e.rhs, cur_env)
                dst = alloc_f()
                if bk_mx in ("i", "idx"):
                    emit_word("dequant_mxfp4", 0, dst, sl_mx, _to_i_slot(bk_mx, sr_mx, ex_mx), 0)
                elif bk_mx == "f":
                    emit_word("dequant_mxfp4", 1, dst, sl_mx, sr_mx, 0)
                else:
                    raise BeanCompileError(f"v2 encoder: dequant_mxfp4 unsupported rhs bank {bk_mx!r}")
                return ("f", dst, None)
            if e.op == "pack_i4x2":
                sl_p = encode_as_f(e.lhs, cur_env)
                sr_p = encode_as_f(e.rhs, cur_env)
                dst = alloc_i()
                emit_word("pack_i4x2", 0, dst, sl_p, sr_p, 0)
                return ("i", dst, None)
            if e.op == "pack_f4e2m1x2":
                sl_p = encode_as_f(e.lhs, cur_env)
                sr_p = encode_as_f(e.rhs, cur_env)
                dst = alloc_i()
                emit_word("pack_f4e2m1x2", 0, dst, sl_p, sr_p, 0)
                return ("i", dst, None)
            # Check vector ops / vector-scalar broadcasting (preserving BOTH operand orders!)
            bl, sl, exl = encode_expr(e.lhs, cur_env)
            br, sr, exr = encode_expr(e.rhs, cur_env)
            if bl == "vec" and br == "vec":
                vdims = sorted(d for d in vec_next.keys())
                dst = alloc_vec(exl)
                if e.op in VEC_BINOPS:
                    emit_word("vec_binop", VEC_BINOPS.index(e.op), dst, sl, sr, vdims.index(exl))
                elif e.op in VEC_EXT_BINOPS:
                    emit_word("vec_binop_ext", VEC_EXT_BINOPS.index(e.op), dst, sl, sr, vdims.index(exl))
                else:
                    raise BeanCompileError(f"v2 encoder: unsupported vector binary op {e.op!r}")
                return ("vec", dst, exl)
            if bl == "vec" and br != "vec":
                if br in ("i", "idx"):
                    sr_f = alloc_f(); emit_word("cast_f32", 0, sr_f, _to_i_slot(br, sr, exr), 0, 0); sr = sr_f
                elif br != "f":
                    raise BeanCompileError(f"v2 encoder: invalid vec-scalar rhs bank {br!r} for {e.op!r}")
                vdims = sorted(d for d in vec_next.keys())
                dst = alloc_vec(exl)
                if e.op == "*":
                    emit_word("vec_scale", 0, dst, sr, sl, vdims.index(exl))
                elif e.op == "/":
                    emit_word("vec_scale", 1, dst, sr, sl, vdims.index(exl))
                elif e.op in VEC_EXT_BINOPS:
                    emit_word("vec_scalar_op", VEC_EXT_BINOPS.index(e.op), dst, sr, sl, vdims.index(exl))
                else:
                    raise BeanCompileError(f"v2 encoder: unsupported vector-scalar op {e.op!r}")
                return ("vec", dst, exl)
            if br == "vec" and bl != "vec":
                if bl in ("i", "idx"):
                    sl_f = alloc_f(); emit_word("cast_f32", 0, sl_f, _to_i_slot(bl, sl, exl), 0, 0); sl = sl_f
                elif bl != "f":
                    raise BeanCompileError(f"v2 encoder: invalid scalar-vec lhs bank {bl!r} for {e.op!r}")
                vdims = sorted(d for d in vec_next.keys())
                dst = alloc_vec(exr)
                if e.op == "*":
                    emit_word("vec_scale", 0, dst, sl, sr, vdims.index(exr))
                elif e.op in VEC_EXT_BINOPS:
                    emit_word(
                        "vec_scalar_op",
                        len(VEC_EXT_BINOPS) + VEC_EXT_BINOPS.index(e.op),
                        dst, sl, sr, vdims.index(exr),
                    )
                else:
                    raise BeanCompileError(f"v2 encoder: unsupported scalar-vector op {e.op!r}")
                return ("vec", dst, exr)
            if bl in ("i", "idx"):
                sl_f = alloc_f(); emit_word("cast_f32", 0, sl_f, _to_i_slot(bl, sl, exl), 0, 0); sl = sl_f
            elif bl != "f":
                raise BeanCompileError(f"v2 encoder: scalar binop {e.op!r} unsupported lhs bank {bl!r}")
            if br in ("i", "idx"):
                sr_f = alloc_f(); emit_word("cast_f32", 0, sr_f, _to_i_slot(br, sr, exr), 0, 0); sr = sr_f
            elif br != "f":
                raise BeanCompileError(f"v2 encoder: scalar binop {e.op!r} unsupported rhs bank {br!r}")
            dst = alloc_f()
            emit_word(_BINOP_F_TO_V2[e.op], 0, dst, sl, sr, 0)
            return ("f", dst, None)

        if isinstance(e, MaskExpr):
            sc = encode_as_b(e.cond, cur_env)
            if isinstance(e.false_val, AbsentExpr) or isinstance(e.true_val, AbsentExpr):
                if isinstance(e.true_val, AbsentExpr) and isinstance(e.false_val, AbsentExpr):
                    dst = alloc_opt()
                    emit_word("absent_val", 0, dst, 0, 0, 0)
                    return ("opt", dst, "absent")
                val_e = e.true_val if isinstance(e.false_val, AbsentExpr) else e.false_val
                if isinstance(e.true_val, AbsentExpr):
                    sc_not = alloc_b()
                    emit_word("logic_not", 0, sc_not, sc, 0, 0)
                    sc = sc_not
                lazy_val = _needs_lazy(val_e)
                if lazy_val:
                    emit_word("lazy_expr", 0)
                bt, st_s, ext = encode_expr(val_e, cur_env)
                dst = alloc_opt()
                if bt == "vec":
                    if lazy_val:
                        emit_word("lazy_expr", 1)
                    vdims = sorted(d for d in vec_next.keys())
                    emit_word("mask_absent", 1, dst, sc, st_s, vdims.index(ext))
                    return ("opt", dst, f"vec:{ext}")
                if bt in ("i", "idx"):
                    st_f = alloc_f()
                    emit_word("cast_f32", 0, st_f, _to_i_slot(bt, st_s, ext), 0, 0)
                    st_s = st_f
                elif bt != "f":
                    raise BeanCompileError(f"v2 encoder: mask(..., absent) unsupported bank {bt!r}")
                if lazy_val:
                    emit_word("lazy_expr", 1)
                emit_word("mask_absent", 0, dst, sc, st_s, 0)
                return ("opt", dst, "f32")
            lazy_br = _needs_lazy(e.true_val) or _needs_lazy(e.false_val)
            int_mask = (
                _is_exact_int_operand(e.true_val, cur_env)
                and _is_exact_int_operand(e.false_val, cur_env)
                and (prefer_bank == "i" or _is_int_ast(e.true_val, cur_env) or _is_int_ast(e.false_val, cur_env))
            )
            pref_t = "i" if (int_mask and not _is_int_ast(e.true_val, cur_env)) else None
            pref_f = "i" if (int_mask and not _is_int_ast(e.false_val, cur_env)) else None
            if lazy_br:
                emit_word("lazy_expr", 0)
            bt, st_s, ext = encode_expr(e.true_val, cur_env, prefer_bank=pref_t)
            bf, sf_s, exf = encode_expr(e.false_val, cur_env, prefer_bank=pref_f)
            if bt == "vec" and bf == "vec":
                if lazy_br:
                    emit_word("lazy_expr", 1)
                vdims = sorted(d for d in vec_next.keys())
                dst = alloc_vec(ext)
                emit_word("mask_vec", vdims.index(ext), dst, sc, st_s, sf_s)
                return ("vec", dst, ext)
            if bt in ("i", "idx") and bf in ("i", "idx"):
                if lazy_br:
                    emit_word("lazy_expr", 1)
                dst = alloc_i()
                emit_word("mask_i", 0, dst, sc, _to_i_slot(bt, st_s, ext), _to_i_slot(bf, sf_s, exf))
                if bt == "idx" and bf == "idx":
                    dt = ext[0] if isinstance(ext, tuple) else ext
                    df = exf[0] if isinstance(exf, tuple) else exf
                    if dt == df and isinstance(dt, str):
                        idx_d = alloc_idx_for_dim(dt)
                        emit_word("safe_idx", 0, idx_d, dst, dims.index(dt), 0)
                        return ("idx", idx_d, dt)
                return ("i", dst, None)
            if bt in ("i", "idx"):
                t_f = alloc_f(); emit_word("cast_f32", 0, t_f, _to_i_slot(bt, st_s, ext), 0, 0); st_s = t_f
            elif bt != "f":
                raise BeanCompileError(f"v2 encoder: mask() unsupported true branch bank {bt!r}")
            if bf in ("i", "idx"):
                f_f = alloc_f(); emit_word("cast_f32", 0, f_f, _to_i_slot(bf, sf_s, exf), 0, 0); sf_s = f_f
            elif bf != "f":
                raise BeanCompileError(f"v2 encoder: mask() unsupported false branch bank {bf!r}")
            if lazy_br:
                emit_word("lazy_expr", 1)
            dst = alloc_f()
            emit_word("mask_f", 0, dst, sc, st_s, sf_s)
            return ("f", dst, None)

        if isinstance(e, RandExpr):
            s0 = encode_as_i(e.seed, cur_env, allow_float_trunc=True)
            s1 = encode_as_i(e.stream, cur_env, allow_float_trunc=True)
            s2 = encode_as_i(e.step, cur_env, allow_float_trunc=True)
            if e.op == "rand_idx":
                assert e.bound_dim is not None
                dst = alloc_idx_for_dim(e.bound_dim)
                emit_word("rand_idx", dims.index(e.bound_dim), dst, s0, s1, s2)
                return ("idx", dst, e.bound_dim)
            dst = alloc_f()
            emit_word(e.op, 0, dst, s0, s1, s2)
            return ("f", dst, None)

        if isinstance(e, PopOpExpr):
            pt_idx = next(i for i, p in enumerate(pop1d_tensors) if p.name == e.tensor)
            if pt_idx >= 256:
                raise BeanCompileError(f"v2 encoder: pop_op tensor index {pt_idx} exceeds 255")
            pdim = pop1d_tensors[pt_idx].shape[0]
            op_idx = POP_OPS.index(e.op)
            if e.op in ("argmin", "argmax"):
                dst = alloc_idx_for_dim(pdim)
                emit_word("pop_op", op_idx, dst, pt_idx, 0, 0)
                return ("idx", dst, pdim)
            if e.op == "rank_of":
                assert e.arg is not None
                ix_s = encode_idx_expr(e.arg, pdim, cur_env)
                dst = alloc_i()
                emit_word("pop_op", op_idx, dst, pt_idx, ix_s, 0)
                return ("i", dst, None)
            dst = alloc_f()
            emit_word("pop_op", op_idx, dst, pt_idx, 0, 0)
            return ("f", dst, None)

        if isinstance(e, LetExpr):
            prev_env_ref = cur_env_ref[0]
            saved_temps = {k: set(v) for k, v in stmt_temps.items()}
            lenv = dict(cur_env)
            cur_env_ref[0] = lenv
            n_ls = len(e.stmts)
            live_after_l: List[Set[str]] = [set() for _ in range(n_ls)]
            running_l: Set[str] = set()
            _collect_expr_var_refs(e.result, running_l)
            for k in range(n_ls - 1, -1, -1):
                live_after_l[k] = set(running_l)
                st_k = e.stmts[k]
                for t in st_k.targets:
                    running_l.discard(t)
                _collect_expr_var_refs(st_k.rhs, running_l)
            try:
                for k, st_k in enumerate(e.stmts):
                    stmt_temps.clear()
                    for tk, tv in saved_temps.items():
                        stmt_temps[tk] = set(tv)
                    info_k = encode_expr(st_k.rhs, lenv)
                    lenv[st_k.targets[0]] = info_k
                    for nm in list(lenv.keys()):
                        if nm not in cur_env and nm not in live_after_l[k]:
                            del lenv[nm]
                stmt_temps.clear()
                for tk, tv in saved_temps.items():
                    stmt_temps[tk] = set(tv)
                res_info = encode_expr(e.result, lenv, prefer_bank=prefer_bank, expect_dim=expect_dim)
            finally:
                cur_env_ref[0] = prev_env_ref
            # Protect the returned register slot from being overwritten by sibling operands!
            rbk, rsl, rex = res_info
            rdim = (rex[0] if isinstance(rex, tuple) else rex) if rbk in ("idx", "vec", "ivec") else None
            stmt_temps.setdefault((rbk, rdim), set()).add(rsl)
            return res_info

        if isinstance(e, OracleCallExpr):
            o_idx = next(i for i, o in enumerate(prog.oracles) if o.name == e.oracle)
            sv, _ = encode_as_vec(e.arg, cur_env)
            dst = alloc_f()
            emit_word("oracle_eval", o_idx, dst, sv, 0, 0)
            return ("f", dst, None)

        raise BeanCompileError(f"Unsupported expr in v2 encoder: {type(e).__name__}")

    def _active_idx_dims(cur_env: Dict[str, Tuple[str, int, Any]]) -> Set[str]:
        out_d: Set[str] = set()
        for info in cur_env.values():
            if info[0] == "idx":
                out_d.add(info[2][0] if isinstance(info[2], tuple) else info[2])
        return out_d

    def _alloc_fold_dst_base(st_types: List[str], live_outer_env: Dict[str, Tuple[str, int, Any]]) -> int:
        """Find the lowest `dst_base` where every fold output slot `dst_base + off_k` is free
        across its target bank in `live_outer_env`."""
        bank_specs: List[Tuple[str, Optional[str], int, int]] = []
        for ty in st_types:
            if ty == "f32":
                bank_specs.append(("f", None, f_pinned, max_f))
            elif ty == "i32":
                bank_specs.append(("i", None, i_pinned, IDX_I_MIRROR_BASE))
            elif ty.startswith("vec:"):
                bank_specs.append(("vec", ty[4:], 0, MAX_VEC_SLOTS))
            elif ty.startswith("ivec:"):
                bank_specs.append(("ivec", ty[5:], 0, MAX_VEC_SLOTS))
        busy_by_key = {(bk, dm): _busy_slots(bk, dm, env_override=live_outer_env) for bk, dm, _, _ in bank_specs}
        for cand in range(0, 256):
            ok = True
            for off_k, (bk, dm, lo_k, hi_k) in enumerate(bank_specs):
                mod_sz = MAX_VEC_SLOTS if bk in ("vec", "ivec") else (MAX_I_SLOTS if bk == "i" else max_f)
                sl = (cand + off_k) % mod_sz
                if sl < lo_k or sl >= hi_k or sl in busy_by_key[(bk, dm)]:
                    ok = False
                    break
            if ok:
                return cand
        raise BeanCompileError(f"v2 encoder: cannot allocate contiguous fold outputs for {st_types}")

    def encode_stmts(
        stmts: List[Stmt],
        cur_env: Dict[str, Tuple[str, int, Any]],
        outer_live: Optional[Set[str]] = None,
        *,
        depth: int = 0,
        inside_fold: bool = False,
    ) -> None:
        # Backward liveness analysis: `live_after[k]` = vars needed after `stmts[k]` completes
        n_st = len(stmts)
        live_after: List[Set[str]] = [set() for _ in range(n_st)]
        running_live: Set[str] = set(outer_live) if outer_live is not None else set()
        for k in range(n_st - 1, -1, -1):
            live_after[k] = set(running_live)
            st_k = stmts[k]
            if isinstance(st_k, LetStmt):
                for t in st_k.targets:
                    running_live.discard(t)
                _collect_expr_var_refs(st_k.rhs, running_live)
            elif isinstance(st_k, WhileTileStmt):
                for cn, _ in st_k.carry_inits:
                    running_live.discard(cn)
                _collect_stmts_var_refs([st_k], running_live)
            else:
                _collect_stmts_var_refs([st_k], running_live)

        def _check_block_entry(kind: str) -> None:
            if inside_fold:
                raise BeanCompileError(
                    f"v2 encoder: nested `{kind}` inside `tile_fold`/`scan_fold` is not supported "
                    f"by the v2 decoder (refusing to silently flatten semantics)"
                )
            if depth >= MAX_V2_NESTING:
                raise BeanCompileError(
                    f"v2 encoder: control-flow nesting depth {depth + 1} (`{kind}`) exceeds "
                    f"v2 decoder limit MAX_V2_NESTING={MAX_V2_NESTING} "
                    f"(refusing to silently drop nested block)"
                )

        prev_env_ref = cur_env_ref[0]
        cur_env_ref[0] = cur_env
        try:
            for idx_st, st in enumerate(stmts):
                stmt_temps.clear()
                if isinstance(st, ParStmt):
                    _check_block_entry("par")
                    d_idx = dims.index(st.bound)
                    idx_s = alloc_idx_for_dim(st.bound)
                    i_sl = alloc_i()
                    emit_word("enter_par", 0, idx_s, d_idx, i_sl, 0)
                    inner_env = dict(cur_env)
                    inner_env[st.var] = ("idx", idx_s, (st.bound, i_sl))
                    snap_v = (dict(vec_next), dict(ivec_next), set(active_mat_slots), set(active_view_slots))
                    encode_stmts(st.body, inner_env, outer_live={st.var}, depth=depth + 1, inside_fold=inside_fold)
                    emit_word("end_block")
                    vec_next.clear(); vec_next.update(snap_v[0])
                    ivec_next.clear(); ivec_next.update(snap_v[1])
                    active_mat_slots.clear(); active_mat_slots.update(snap_v[2])
                    active_view_slots.clear(); active_view_slots.update(snap_v[3])
                elif isinstance(st, ForStmt):
                    _check_block_entry("for")
                    if st.bound not in for_bounds:
                        raise BeanCompileError(
                            f"v2 encoder: for-loop bound {st.bound!r} is not a declared dimension or i32 scalar input"
                        )
                    b_idx = for_bounds.index(st.bound)
                    i_sl = alloc_i()
                    if st.bound in dim_set:
                        sl = alloc_idx_for_dim(st.bound)
                    else:
                        sl = i_sl
                    emit_word("enter_for", 0, sl, b_idx, i_sl, 0)
                    inner_env = dict(cur_env)
                    inner_env[st.var] = ("idx", sl, (st.bound, i_sl)) if st.bound in dim_set else ("i", i_sl, None)
                    snap_v = (dict(vec_next), dict(ivec_next), set(active_mat_slots), set(active_view_slots))
                    encode_stmts(st.body, inner_env, outer_live={st.var}, depth=depth + 1, inside_fold=inside_fold)
                    emit_word("end_block")
                    vec_next.clear(); vec_next.update(snap_v[0])
                    ivec_next.clear(); ivec_next.update(snap_v[1])
                    active_mat_slots.clear(); active_mat_slots.update(snap_v[2])
                    active_view_slots.clear(); active_view_slots.update(snap_v[3])
                elif isinstance(st, IfStmt):
                    _check_block_entry("if")
                    sc = encode_as_b(st.cond, cur_env)
                    emit_word("enter_if", 0, 0, sc, 0, 0)
                    snap_v = (dict(vec_next), dict(ivec_next), set(active_mat_slots), set(active_view_slots))
                    encode_stmts(st.then_body, dict(cur_env), outer_live=set(), depth=depth + 1, inside_fold=inside_fold)
                    if st.else_body:
                        emit_word("else_branch")
                        vec_next.clear(); vec_next.update(snap_v[0])
                        ivec_next.clear(); ivec_next.update(snap_v[1])
                        active_mat_slots.clear(); active_mat_slots.update(snap_v[2])
                        active_view_slots.clear(); active_view_slots.update(snap_v[3])
                        encode_stmts(st.else_body, dict(cur_env), outer_live=set(), depth=depth + 1, inside_fold=inside_fold)
                    emit_word("end_block")
                    vec_next.clear(); vec_next.update(snap_v[0])
                    ivec_next.clear(); ivec_next.update(snap_v[1])
                    active_mat_slots.clear(); active_mat_slots.update(snap_v[2])
                    active_view_slots.clear(); active_view_slots.update(snap_v[3])
                elif isinstance(st, WhileTileStmt):
                    _check_block_entry("while_tile")
                    if st.max_iters < 1 or st.max_iters > 65535:
                        raise BeanCompileError(
                            f"v2 encoder: while_tile max_iters {st.max_iters} must be in 1..65535"
                        )
                    if st.iter_var is None and not st.carry_inits:
                        emit_word("lazy_expr", 0)
                        sc = encode_as_b(st.cond, cur_env)
                        emit_word("lazy_expr", 1)
                        if st.max_iters <= 64:
                            emit_word("enter_while_tile", 0, 0, sc, st.max_iters - 1, 0)
                        else:
                            emit_word("enter_while_tile", 1, 0, sc, (st.max_iters >> 8) & 0xFF, st.max_iters & 0xFF)
                        snap_v = (dict(vec_next), dict(ivec_next), set(active_mat_slots), set(active_view_slots))
                        encode_stmts(st.body, dict(cur_env), outer_live=set(), depth=depth + 1, inside_fold=inside_fold)
                        emit_word("end_block")
                        vec_next.clear(); vec_next.update(snap_v[0])
                        ivec_next.clear(); ivec_next.update(snap_v[1])
                        active_mat_slots.clear(); active_mat_slots.update(snap_v[2])
                        active_view_slots.clear(); active_view_slots.update(snap_v[3])
                    else:
                        if len(st.carry_inits) > 16:
                            raise BeanCompileError(
                                f"v2 encoder: while_tile carry count {len(st.carry_inits)} exceeds limit 16"
                            )
                        # 1. Encode carry initializers in outer scope (pinning init slots so they don't collide)
                        init_specs: List[Tuple[str, str, int]] = []
                        for cn, ce in st.carry_inits:
                            if _is_int_ast(ce, cur_env):
                                s_init = encode_as_i(ce, cur_env)
                                bk_c = "i"
                            else:
                                s_init = encode_as_f(ce, cur_env)
                                bk_c = "f"
                            stmt_temps.setdefault((bk_c, None), set()).add(s_init)
                            init_specs.append((cn, bk_c, s_init))

                        # 2. Allocate post-loop surviving register slots for carry variables
                        #    WITHOUT clobbering any outer variable live INSIDE or AFTER while_tile!
                        wt_inner_refs: Set[str] = set()
                        _collect_expr_var_refs(st.cond, wt_inner_refs)
                        _collect_stmts_var_refs(st.body, wt_inner_refs)
                        for _, u_expr in st.carry_updates:
                            _collect_expr_var_refs(u_expr, wt_inner_refs)
                        keep_after_wt = live_after[idx_st] | pinned_names | wt_inner_refs
                        surviving_env = {k: v for k, v in cur_env.items() if k in keep_after_wt}
                        busy_f = _busy_slots("f", None, env_override=surviving_env) | set(stmt_temps.get(("f", None), set()))
                        busy_i = _busy_slots("i", None, env_override=surviving_env) | set(stmt_temps.get(("i", None), set()))
                        carry_alloc: List[Tuple[str, str, int, int]] = []
                        for cn, bk_c, s_init in init_specs:
                            if bk_c == "i":
                                dst_c = next((s for s in range(i_pinned, IDX_I_MIRROR_BASE) if s not in busy_i), None)
                                if dst_c is None:
                                    raise BeanCompileError(f"v2 encoder: out of i-slots for while_tile carry {cn!r}")
                                busy_i.add(dst_c)
                            else:
                                dst_c = next((s for s in range(f_pinned, max_f) if s not in busy_f), None)
                                if dst_c is None:
                                    raise BeanCompileError(f"v2 encoder: out of f-slots for while_tile carry {cn!r}")
                                busy_f.add(dst_c)
                            carry_alloc.append((cn, bk_c, s_init, dst_c))

                        # 3. Allocate iter_var slot if present & emit extended enter_while_tile (subop=2)
                        iter_sl = 0
                        if st.iter_var is not None:
                            iter_sl = next((s for s in range(i_pinned, IDX_I_MIRROR_BASE) if s not in busy_i), None)
                            if iter_sl is None:
                                raise BeanCompileError(f"v2 encoder: out of i-slots for while_tile iter_var {st.iter_var!r}")
                            busy_i.add(iter_sl)
                        emit_word(
                            "enter_while_tile", 2, iter_sl,
                            1 if st.iter_var is not None else 0,
                            (st.max_iters >> 8) & 0xFF, st.max_iters & 0xFF,
                        )

                        # 4. Declare carries inside frame header (subop=3)
                        wenv = dict(cur_env)
                        if st.iter_var is not None:
                            wenv[st.iter_var] = ("i", iter_sl, ("wt_bound", st.max_iters))
                        for cn, bk_c, s_init, dst_c in carry_alloc:
                            emit_word("enter_while_tile", 3, dst_c, 1 if bk_c == "i" else 0, s_init, 0)
                            wenv[cn] = (bk_c, dst_c, None)

                        # 5. Encode condition lazily inside frame (subop=4) so it sees iter_var + carries!
                        prev_ref_wt = cur_env_ref[0]
                        cur_env_ref[0] = wenv
                        stmt_temps.clear()
                        emit_word("lazy_expr", 0)
                        sc = encode_as_b(st.cond, wenv)
                        emit_word("lazy_expr", 1)
                        emit_word("enter_while_tile", 4, 0, sc, 0, 0)

                        # 6. Encode body keeping vars needed by carry_updates alive
                        upd_live: Set[str] = set()
                        for _, ue in st.carry_updates:
                            _collect_expr_var_refs(ue, upd_live)
                        if st.iter_var is not None:
                            upd_live.add(st.iter_var)
                        for cn, _, _, _ in carry_alloc:
                            upd_live.add(cn)
                        snap_v = (dict(vec_next), dict(ivec_next), set(active_mat_slots), set(active_view_slots))
                        encode_stmts(st.body, wenv, outer_live=upd_live, depth=depth + 1, inside_fold=inside_fold)

                        # 7. Encode carry updates lazily (subop=5)
                        cur_env_ref[0] = wenv
                        for (cn, bk_c, _, _), (_, ue) in zip(carry_alloc, st.carry_updates):
                            stmt_temps.clear()
                            emit_word("lazy_expr", 0)
                            su = encode_as_i(ue, wenv, allow_float_trunc=True) if bk_c == "i" else encode_as_f(ue, wenv)
                            emit_word("lazy_expr", 1)
                            emit_word("enter_while_tile", 5, 0, su, 0, 0)

                        # 8. Close frame & expose carry variables into outer cur_env!
                        emit_word("end_block")
                        cur_env_ref[0] = prev_ref_wt
                        vec_next.clear(); vec_next.update(snap_v[0])
                        ivec_next.clear(); ivec_next.update(snap_v[1])
                        active_mat_slots.clear(); active_mat_slots.update(snap_v[2])
                        active_view_slots.clear(); active_view_slots.update(snap_v[3])
                        for cn, bk_c, _, dst_c in carry_alloc:
                            cur_env[cn] = (bk_c, dst_c, None)
                elif isinstance(st, LetStmt) and isinstance(st.rhs, (TileFoldExpr, ScanFoldExpr)):
                    fl = st.rhs
                    is_scan = isinstance(fl, ScanFoldExpr)
                    _check_block_entry("scan_fold" if is_scan else "tile_fold")
                    m_sub, m_b, m_c, st_types = _monoid_encode_params(fl.monoid)
                    if is_scan:
                        st_types = [f"ivec:{fl.bound}" if t == "i32" else f"vec:{fl.bound}" for t in st_types]
                    keep_after_fold = live_after[idx_st] | pinned_names
                    surviving_env = {k: v for k, v in cur_env.items() if k in keep_after_fold}
                    dst_base = _alloc_fold_dst_base(st_types, surviving_env)
                    # Verify no live outer variable in `cur_env` is clobbered at `idx_slots[fl.bound][0]`
                    for k_out, info_out in cur_env.items():
                        if info_out[0] == "idx":
                            d_out = info_out[2][0] if isinstance(info_out[2], tuple) else info_out[2]
                            if d_out == fl.bound and info_out[1] == 0:
                                raise BeanCompileError(
                                    f"v2 encoder: fold variable {fl.var!r} over {fl.bound!r} collides with live outer "
                                    f"idx slot 0 ({k_out!r})"
                                )
                    emit_word(
                        "enter_scan_fold" if is_scan else "enter_tile_fold",
                        m_sub, dst_base, dims.index(fl.bound), m_b, m_c,
                    )
                    snap_v = (dict(vec_next), dict(ivec_next), set(active_mat_slots), set(active_view_slots))
                    fenv = dict(cur_env)
                    fenv[fl.var] = ("idx", 0, (fl.bound, MAX_I_SLOTS - 1))
                    fold_res_refs: Set[str] = {fl.var}
                    _collect_expr_var_refs(fl.result, fold_res_refs)
                    cur_env_ref[0] = fenv
                    if is_scan and fl.reset_cond is not None:
                        rc_s = encode_as_b(fl.reset_cond, fenv)
                        emit_word("fold_yield", 7, 0, rc_s, 0, 0)
                        stmt_temps.clear()
                    encode_stmts(fl.body_stmts, fenv, outer_live=fold_res_refs, depth=depth + 1, inside_fold=True)
                    cur_env_ref[0] = fenv
                    stmt_temps.clear()
                    # Encode fold result yield (strict bank coercion!)
                    res = fl.result
                    if (
                        isinstance(res, MaskExpr)
                        and (isinstance(res.false_val, AbsentExpr) or isinstance(res.true_val, AbsentExpr))
                        and isinstance(res.true_val if isinstance(res.false_val, AbsentExpr) else res.false_val, TupleExpr)
                    ):
                        sc_b = encode_as_b(res.cond, fenv)
                        tup_e = res.true_val if isinstance(res.false_val, AbsentExpr) else res.false_val
                        assert isinstance(tup_e, TupleExpr)
                        if isinstance(res.true_val, AbsentExpr):
                            sc_not = alloc_b()
                            emit_word("logic_not", 0, sc_not, sc_b, 0, 0)
                            sc_b = sc_not
                        el0 = tup_e.elems[0]
                        el0_inner = el0.arg if isinstance(el0, UnaryOp) and el0.op == "lift_lse" else el0
                        lazy_tup = _needs_lazy(el0_inner) or _needs_lazy(tup_e.elems[1])
                        if lazy_tup:
                            emit_word("lazy_expr", 0)
                        s0 = encode_as_f(el0_inner, fenv)
                        s1, _ = encode_as_vec(tup_e.elems[1], fenv)
                        if lazy_tup:
                            emit_word("lazy_expr", 1)
                        emit_word("fold_yield", 3, 0, s0, s1, sc_b)
                    elif isinstance(res, TupleExpr):
                        bs: List[Tuple[str, int, Any]] = []
                        for el in res.elems:
                            bk_e, s_e, ex_e = encode_expr(el, fenv)
                            if bk_e in ("i", "idx"):
                                sf = alloc_f()
                                emit_word("cast_f32", 0, sf, _to_i_slot(bk_e, s_e, ex_e), 0, 0)
                                bs.append(("f", sf, None))
                            else:
                                bs.append((bk_e, s_e, ex_e))
                        if len(bs) == 2 and bs[1][0] == "vec":
                            y_sub = 2 if bs[0][0] == "lse" else (1 if bs[0][0] == "opt" else 0)
                            emit_word("fold_yield", y_sub, 0, bs[0][1], bs[1][1], 0)
                        else:
                            flags = 0
                            for idx_e, (bk_e, _, _) in enumerate(bs):
                                if bk_e == "lse":
                                    flags |= (1 << idx_e)
                                elif bk_e != "f":
                                    raise BeanCompileError(
                                        f"v2 encoder: fold_yield tuple component {idx_e} bank {bk_e!r} "
                                        f"is not supported in N-ary Product fold"
                                    )
                            s0 = bs[0][1]
                            s1 = bs[1][1] if len(bs) > 1 else 0
                            s2 = bs[2][1] if len(bs) > 2 else 0
                            emit_word("fold_yield", flags, 0, s0, s1, s2)
                    else:
                        bk_r, sr, ex_r = encode_expr(res, fenv)
                        if bk_r in ("i", "idx"):
                            sf = alloc_f()
                            emit_word("cast_f32", 0, sf, _to_i_slot(bk_r, sr, ex_r), 0, 0)
                            bk_r, sr = "f", sf
                        if bk_r == "opt":
                            if ex_r == "absent":
                                raise BeanCompileError(
                                    "v2 encoder: bare `absent` fold yield is not supported (wrap in mask/lift_lse)"
                                )
                            y_sub = 6
                        elif bk_r == "lse":
                            y_sub = 2
                        elif bk_r in ("f", "vec"):
                            y_sub = 0
                        else:
                            raise BeanCompileError(f"v2 encoder: unsupported fold_yield bank {bk_r!r}")
                        emit_word("fold_yield", y_sub, 0, sr, 0, 0)
                    emit_word("end_block")
                    cur_env_ref[0] = cur_env
                    vec_next.clear(); vec_next.update(snap_v[0])
                    ivec_next.clear(); ivec_next.update(snap_v[1])
                    active_mat_slots.clear(); active_mat_slots.update(snap_v[2])
                    active_view_slots.clear(); active_view_slots.update(snap_v[3])
                    for off_k, (tgt, ty) in enumerate(zip(st.targets, st_types)):
                        sl = dst_base + off_k
                        if ty == "f32":
                            cur_env[tgt] = ("f", sl % max_f, None)
                        elif ty == "i32":
                            cur_env[tgt] = ("i", sl % MAX_I_SLOTS, None)
                        elif ty.startswith("vec:"):
                            vd = ty[4:]
                            cur_env[tgt] = ("vec", sl % MAX_VEC_SLOTS, vd)
                            vec_next[vd] = max(vec_next.get(vd, 0), (sl % MAX_VEC_SLOTS) + 1)
                        elif ty.startswith("ivec:"):
                            vd = ty[5:]
                            cur_env[tgt] = ("ivec", sl % MAX_VEC_SLOTS, vd)
                            ivec_next[vd] = max(ivec_next.get(vd, 0), (sl % MAX_VEC_SLOTS) + 1)
                elif isinstance(st, LetStmt):
                    info = encode_expr(st.rhs, cur_env)
                    cur_env[st.targets[0]] = info
                elif isinstance(st, StoreStmt):
                    if inside_fold:
                        raise BeanCompileError(
                            "v2 encoder: store inside `tile_fold`/`scan_fold` is not supported by the v2 decoder"
                        )
                    if st.target in {p.name for p in prog.outputs}:
                        o_idx = next(i for i, p in enumerate(prog.outputs) if p.name == st.target)
                        if o_idx >= 256:
                            raise BeanCompileError(f"v2 encoder: output tensor index {o_idx} exceeds 255")
                        op_p = prog.outputs[o_idx]
                        sels = [encode_idx_expr(ix, dsym, cur_env) for ix, dsym in zip(st.indices, op_p.shape)]
                        a_b, b_b, c_b = _pack_tensor_sels(op_p.shape, sels, ctx=f"store_out {st.target}")
                        sv = (
                            encode_as_f(st.rhs, cur_env)
                            if op_p.dtype in FLOAT_DTYPES
                            else encode_as_i(st.rhs, cur_env, allow_float_trunc=True)
                        )
                        emit_word("scatter_add_out" if st.is_atomic else "store_out", o_idx, sv, a_b, b_b, c_b)
                    else:
                        s_idx = next(i for i, p in enumerate(state_tensors) if p.name == st.target)
                        if s_idx >= 128:
                            raise BeanCompileError(f"v2 encoder: state tensor index {s_idx} exceeds 127")
                        st_p = state_tensors[s_idx]
                        sels = [encode_idx_expr(ix, dsym, cur_env) for ix, dsym in zip(st.indices, st_p.shape)]
                        a_b, b_b, c_b = _pack_tensor_sels(st_p.shape, sels, ctx=f"scatter_state {st.target}")
                        sv = (
                            encode_as_f(st.rhs, cur_env)
                            if st_p.dtype in FLOAT_DTYPES
                            else encode_as_i(st.rhs, cur_env, allow_float_trunc=True)
                        )
                        emit_word("scatter_state", s_idx | (0x80 if st.is_atomic else 0), sv, a_b, b_b, c_b)

                # Release all dead non-pinned variables after statement `idx_st`!
                keep_now = live_after[idx_st] | pinned_names
                for dead_k in [k for k in cur_env if k not in keep_now]:
                    del cur_env[dead_k]
                stmt_temps.clear()
        finally:
            cur_env_ref[0] = prev_env_ref

    encode_stmts(prog.body, env)
    return {
        "version": 2,
        "isa_dict": idict,
        "const_pool": f_consts,
        "int_const_pool": i_consts,
        "genes": words,
        "schedules": dict(schedules or {}),
        "reg_banks": None if (max_f, max_b, max_opt) == CANONICAL_V2_BANKS else (max_f, max_b, max_opt),
        "assumptions": tuple(prog.assumptions),
    }


# ============================================================================
# 5. Generic Type-Compatible Dataflow Analysis & Evolutionary Mutation Operators
# ============================================================================

# Static typed port signatures for universal ISA v2 ops:
# op_name -> (out_bank_or_None, tuple of (word_byte_pos, in_bank))
# Byte layout of each 6-byte word: [0:local_id, 1:subop, 2:dst, 3:a, 4:b, 5:c]
_V2_UNARY_F_OPS: Tuple[str, ...] = (
    "neg_f", "abs_f", "exp_f", "log_f", "log1p_f", "expm1_f", "sqrt_f", "rsqrt_f",
    "tanh_f", "sigmoid_f", "softplus_f", "logsigmoid_f", "erf_f", "sin_f", "cos_f",
    "floor_f", "ceil_f", "round_f", "trunc_f", "cast_f16", "cast_bf16", "stop_grad",
)
_V2_BINARY_F_OPS: Tuple[str, ...] = (
    "add_f", "sub_f", "mul_f", "div_f", "max_f", "min_f", "pow_f", "quant_i8", "straight_through",
)
_V2_BINARY_I_OPS: Tuple[str, ...] = (
    "add_i", "sub_i", "mul_i", "floordiv_i", "mod_i", "bit_and", "bit_or", "bit_xor", "shl", "shr",
)

_V2_OP_PORTS: Dict[str, Tuple[Optional[str], Tuple[Tuple[int, str], ...]]] = {}
for _op in _V2_UNARY_F_OPS:
    _V2_OP_PORTS[_op] = ("f", ((3, "f"),))
for _op in _V2_BINARY_F_OPS:
    _V2_OP_PORTS[_op] = ("f", ((3, "f"), (4, "f")))
_V2_OP_PORTS["clamp_f"] = ("f", ((3, "f"), (4, "f"), (5, "f")))
_V2_OP_PORTS["mask_f"] = ("f", ((3, "b"), (4, "f"), (5, "f")))
_V2_OP_PORTS["const_f"] = ("f", ())
_V2_OP_PORTS["cast_f32"] = ("f", ((3, "i"),))
_V2_OP_PORTS["load_tensor"] = ("f", ())
_V2_OP_PORTS["gather_tensor"] = ("f", ())
_V2_OP_PORTS["vec_index"] = ("f", ())
_V2_OP_PORTS["mat_index"] = ("f", ())
_V2_OP_PORTS["contract"] = ("f", ())
_V2_OP_PORTS["contract_view"] = ("f", ())
_V2_OP_PORTS["contract_sp24"] = ("f", ())
_V2_OP_PORTS["rand_u01"] = ("f", ((3, "i"), (4, "i"), (5, "i")))
_V2_OP_PORTS["rand_norm"] = ("f", ((3, "i"), (4, "i"), (5, "i")))
_V2_OP_PORTS["oracle_eval"] = ("f", ((3, "vec"),))
for _op in _V2_BINARY_I_OPS:
    _V2_OP_PORTS[_op] = ("i", ((3, "i"), (4, "i")))
_V2_OP_PORTS["bit_not"] = ("i", ((3, "i"),))
_V2_OP_PORTS["cast_i32"] = ("i", ((3, "f"),))
_V2_OP_PORTS["const_i"] = ("i", ())
_V2_OP_PORTS["mask_i"] = ("i", ((3, "b"), (4, "i"), (5, "i")))
_V2_OP_PORTS["cmp_f"] = ("b", ((3, "f"), (4, "f")))
_V2_OP_PORTS["cmp_i"] = ("b", ((3, "i"), (4, "i")))
_V2_OP_PORTS["isfinite_f"] = ("b", ((3, "f"),))
_V2_OP_PORTS["isnan_f"] = ("b", ((3, "f"),))
_V2_OP_PORTS["isinf_f"] = ("b", ((3, "f"),))
_V2_OP_PORTS["logic_and"] = ("b", ((3, "b"), (4, "b")))
_V2_OP_PORTS["logic_or"] = ("b", ((3, "b"), (4, "b")))
_V2_OP_PORTS["logic_not"] = ("b", ((3, "b"),))
_V2_OP_PORTS["vec_unop"] = ("vec", ((3, "vec"),))
_V2_OP_PORTS["vec_binop"] = ("vec", ((3, "vec"), (4, "vec")))
_V2_OP_PORTS["vec_scale"] = ("vec", ((3, "f"), (4, "vec")))
_V2_OP_PORTS["vec_scalar_op"] = ("vec", ((3, "f"), (4, "vec")))
_V2_OP_PORTS["vec_binop_ext"] = ("vec", ((3, "vec"), (4, "vec")))
_V2_OP_PORTS["vec_unop_ext"] = ("vec", ((3, "vec"),))
_V2_OP_PORTS["vec_clamp"] = ("vec", ((3, "vec"), (4, "f"), (5, "f")))
_V2_OP_PORTS["mask_vec"] = ("vec", ((3, "b"), (4, "vec"), (5, "vec")))
_V2_OP_PORTS["load_slice"] = ("vec", ())
_V2_OP_PORTS["store_out"] = (None, ((2, "f"),))
_V2_OP_PORTS["scatter_add_out"] = (None, ((2, "f"),))
_V2_OP_PORTS["scatter_state"] = (None, ((2, "f"),))
_V2_OP_PORTS["enter_if"] = (None, ((3, "b"),))
_V2_OP_PORTS["fold_yield"] = (None, ((3, "f"),))
_V2_OP_PORTS["lift_lse"] = ("lse", ((3, "f"),))
_V2_OP_PORTS["cast_f8e4m3"] = ("f", ((3, "f"),))
_V2_OP_PORTS["cast_f8e5m2"] = ("f", ((3, "f"),))
_V2_OP_PORTS["cast_f4e2m1"] = ("f", ((3, "f"),))
_V2_OP_PORTS["cast_i8"] = ("i", ((3, "f"),))
_V2_OP_PORTS["cast_u8"] = ("i", ((3, "f"),))
_V2_OP_PORTS["e8m0_scale"] = ("f", ((3, "i"),))
_V2_OP_PORTS["unpack_i4_lo"] = ("i", ((3, "i"),))
_V2_OP_PORTS["unpack_i4_hi"] = ("i", ((3, "i"),))
_V2_OP_PORTS["unpack_f4_lo"] = ("f", ((3, "i"),))
_V2_OP_PORTS["unpack_f4_hi"] = ("f", ((3, "i"),))
_V2_OP_PORTS["dequant"] = ("f", ((3, "f"), (4, "f")))
_V2_OP_PORTS["quant_f8e4m3"] = ("f", ((3, "f"), (4, "f")))
_V2_OP_PORTS["quant_f8e5m2"] = ("f", ((3, "f"), (4, "f")))
_V2_OP_PORTS["quant_f4e2m1"] = ("f", ((3, "f"), (4, "f")))
_V2_OP_PORTS["dequant_mxfp4"] = ("f", ((3, "f"), (4, "i")))
_V2_OP_PORTS["dequant_nvfp4"] = ("f", ((3, "f"), (4, "f")))
_V2_OP_PORTS["pack_i4x2"] = ("i", ((3, "f"), (4, "f")))
_V2_OP_PORTS["pack_f4e2m1x2"] = ("i", ((3, "f"), (4, "f")))
_V2_OP_PORTS["popc_u32"] = ("i", ((3, "i"),))
_V2_OP_PORTS["bfe_u32"] = ("i", ((3, "i"), (4, "i"), (5, "i")))
_V2_OP_PORTS["bfi_u32"] = ("i", ((1, "i"), (3, "i"), (4, "i"), (5, "i")))
_V2_OP_PORTS["fshl_u32"] = ("i", ((3, "i"), (4, "i"), (5, "i")))
_V2_OP_PORTS["fshr_u32"] = ("i", ((3, "i"), (4, "i"), (5, "i")))
_V2_OP_PORTS["warp_lut"] = ("f", ((3, "f"), (4, "i")))
_V2_OP_PORTS["enter_while_tile"] = (None, ((3, "b"),))

_BANK_SLOT_LIMITS: Dict[str, Tuple[int, int]] = {
    "f": (0, MAX_F_SLOTS),
    "i": (0, IDX_I_MIRROR_BASE),
    "b": (0, MAX_B_SLOTS),
    "vec": (0, MAX_VEC_SLOTS),
    "lse": (0, MAX_F_SLOTS),
}


def _weighted_choice_entry(entries: List[ISADictEntry], rng: random.Random) -> ISADictEntry:
    ws = [max(1e-6, e.weight) for e in entries]
    r = rng.random() * sum(ws)
    acc = 0.0
    for e, w in zip(entries, ws):
        acc += w
        if r <= acc:
            return e
    return entries[-1]


def _analyze_v2_dataflow(
    word_list: List[List[int]],
    isa_dict: ISADictionary,
) -> Dict[str, Any]:
    """Static forward + backward dataflow pass over 6-byte v2 instruction words."""
    op_names: List[Optional[str]] = []
    frame_stack: List[Tuple[str, Dict[str, Dict[int, int]]]] = []
    cur_prods: Dict[str, Dict[int, int]] = {
        "f": {s: -1 for s in range(8)},
        "i": {s: -1 for s in range(4)},
        "b": {0: -1, 1: -1},
        "vec": {},
        "lse": {},
    }
    avail_at: List[Dict[str, Dict[int, int]]] = []
    in_fold_at: List[bool] = []
    depth_at: List[int] = []
    fold_enters: List[int] = []

    for idx, w in enumerate(word_list):
        e = isa_dict.lookup_active(w[0])
        op = e.op_name if e is not None else None
        op_names.append(op)
        avail_at.append({bk: dict(mp) for bk, mp in cur_prods.items()})
        in_fold_at.append(any(fk in ("tile_fold", "scan_fold") for fk, _ in frame_stack))
        depth_at.append(len(frame_stack))

        if op is None:
            continue
        if op in ("enter_par", "enter_for", "enter_if", "enter_while_tile", "enter_tile_fold", "enter_scan_fold"):
            kind = op[len("enter_"):]
            snap = {bk: dict(mp) for bk, mp in cur_prods.items()}
            frame_stack.append((kind, snap))
            if kind in ("tile_fold", "scan_fold"):
                fold_enters.append(idx)
                cur_prods["i"][MAX_I_SLOTS - 1] = idx
            elif kind in ("par", "for"):
                cur_prods["i"][w[4] % MAX_I_SLOTS] = idx
        elif op == "else_branch":
            if frame_stack and frame_stack[-1][0] == "if":
                cur_prods = {bk: dict(mp) for bk, mp in frame_stack[-1][1].items()}
        elif op == "end_block":
            if frame_stack:
                fk, snap = frame_stack.pop()
                cur_prods = {bk: dict(mp) for bk, mp in snap.items()}
                if fk in ("tile_fold", "scan_fold") and fold_enters:
                    fe_idx = fold_enters.pop()
                    dst_base = word_list[fe_idx][2]
                    if fk == "tile_fold":
                        cur_prods["f"][dst_base % MAX_F_SLOTS] = fe_idx
                    else:
                        cur_prods["vec"][dst_base % MAX_VEC_SLOTS] = fe_idx
        else:
            sig = _V2_OP_PORTS.get(op)
            if sig is not None and sig[0] is not None:
                out_bk = sig[0]
                _, hi = _BANK_SLOT_LIMITS.get(out_bk, (0, MAX_F_SLOTS))
                sl = w[2] % hi
                if out_bk in cur_prods:
                    cur_prods[out_bk][sl] = idx

    live_words: Set[int] = set()
    worklist: List[int] = []
    for idx, op in enumerate(op_names):
        if op in ("store_out", "scatter_add_out", "scatter_state", "fold_yield", "enter_if"):
            live_words.add(idx)
            worklist.append(idx)

    while worklist:
        ci = worklist.pop()
        op = op_names[ci]
        if op is None:
            continue
        sig = _V2_OP_PORTS.get(op)
        if sig is None:
            continue
        w = word_list[ci]
        for bpos, bk in sig[1]:
            _, hi = _BANK_SLOT_LIMITS.get(bk, (0, MAX_F_SLOTS))
            sl = w[bpos] % hi
            prod_i = avail_at[ci].get(bk, {}).get(sl, -1)
            if prod_i >= 0 and prod_i not in live_words:
                live_words.add(prod_i)
                worklist.append(prod_i)

    live_edges: List[Tuple[int, int, str, int]] = []
    for ci in sorted(live_words):
        op = op_names[ci]
        if op is None:
            continue
        sig = _V2_OP_PORTS.get(op)
        if sig is None:
            continue
        w = word_list[ci]
        for bpos, bk in sig[1]:
            _, hi = _BANK_SLOT_LIMITS.get(bk, (0, MAX_F_SLOTS))
            sl = w[bpos] % hi
            live_edges.append((ci, bpos, bk, sl))

    return {
        "op_names": op_names,
        "avail_at": avail_at,
        "in_fold_at": in_fold_at,
        "depth_at": depth_at,
        "live_words": live_words,
        "live_edges": live_edges,
    }


def _pick_free_slot(
    bank: str,
    used_slots: Set[int],
    rng: random.Random,
    *,
    prefer_lo: int = 10,
) -> int:
    lo, hi = _BANK_SLOT_LIMITS.get(bank, (0, MAX_F_SLOTS))
    start = min(max(lo, prefer_lo), hi - 1)
    free = [s for s in range(start, hi) if s not in used_slots]
    if free:
        return free[0]
    return rng.randrange(start, hi)


def _apply_dataflow_mutation(
    word_list: List[List[int]],
    d: ISADictionary,
    rng: random.Random,
    max_words: int,
) -> bool:
    """Apply ONE generic, type-compatible, dataflow-aware structural mutation in place."""
    if not word_list:
        return False
    info = _analyze_v2_dataflow(word_list, d)
    op_names: List[Optional[str]] = info["op_names"]
    avail_at: List[Dict[str, Dict[int, int]]] = info["avail_at"]
    in_fold_at: List[bool] = info["in_fold_at"]
    depth_at: List[int] = info["depth_at"]
    live_words: Set[int] = info["live_words"]
    live_edges: List[Tuple[int, int, str, int]] = info["live_edges"]

    if not live_edges and not live_words:
        return False

    active = d.active_entries()
    if not active:
        return False

    ops_menu: List[str] = []
    if live_edges and len(word_list) < max_words:
        ops_menu.extend(["live_edge_insert", "live_edge_insert", "live_edge_insert"])
    live_compute = [
        wi for wi in sorted(live_words)
        if op_names[wi] in _V2_OP_PORTS and _V2_OP_PORTS[op_names[wi]][0] is not None and _V2_OP_PORTS[op_names[wi]][1]  # type: ignore[index]
    ]
    if live_compute:
        ops_menu.extend(["op_substitute", "op_substitute"])
    if live_edges:
        ops_menu.append("operand_rewire")
    if live_compute and len(word_list) + 2 <= max_words:
        ops_menu.append("subexpr_dup")
    has_fold = any(op_names[i] in ("enter_tile_fold", "enter_scan_fold") for i in range(len(word_list)))
    can_insert_fold = (
        d.find_local_id("enter_tile_fold") is not None
        and d.find_local_id("fold_yield") is not None
        and d.find_local_id("end_block") is not None
        and len(word_list) + 4 <= max_words
    )
    if has_fold or (can_insert_fold and any(bk == "f" and not in_fold_at[ci] and depth_at[ci] >= 1 for ci, _, bk, _ in live_edges)):
        ops_menu.append("structural_reduction")

    if not ops_menu:
        return False
    choice = rng.choice(ops_menu)

    if choice == "live_edge_insert":
        non_const_edges = [
            ed for ed in live_edges
            if avail_at[ed[0]].get(ed[2], {}).get(ed[3], -1) >= 0
        ]
        ci, bpos, bk, old_sl = rng.choice(non_const_edges if non_const_edges else live_edges)
        cands = [
            e for e in active
            if e.op_name in _V2_OP_PORTS
            and _V2_OP_PORTS[e.op_name][0] == bk
            and any(pb == bk for _, pb in _V2_OP_PORTS[e.op_name][1])
        ]
        if not cands:
            return False
        picked = _weighted_choice_entry(cands, rng)
        in_ports = _V2_OP_PORTS[picked.op_name][1]
        used_in_bank = set(avail_at[ci].get(bk, {}).keys()) | {old_sl}
        new_sl = _pick_free_slot(bk, used_in_bank, rng, prefer_lo=12 if bk == "f" else 6)
        new_w = [picked.local_id, 0, new_sl, 0, 0, 0]
        matching_ports = [p for p, pb in in_ports if pb == bk]
        wire_port = rng.choice(matching_ports)
        for p_idx, p_bk in in_ports:
            if p_idx == wire_port:
                new_w[p_idx] = old_sl
            else:
                avail_slots = sorted(avail_at[ci].get(p_bk, {}).keys())
                new_w[p_idx] = rng.choice(avail_slots) if avail_slots else rng.randrange(8)
        word_list.insert(ci, new_w)
        word_list[ci + 1][bpos] = new_sl
        return True

    if choice == "op_substitute":
        wi = rng.choice(live_compute)
        old_op = op_names[wi]
        assert old_op is not None
        out_bk, old_ports = _V2_OP_PORTS[old_op]
        cands = [
            e for e in active
            if e.op_name != old_op
            and e.op_name in _V2_OP_PORTS
            and _V2_OP_PORTS[e.op_name][0] == out_bk
            and len(_V2_OP_PORTS[e.op_name][1]) >= 1
        ]
        if not cands:
            if old_op in ("cmp_f", "cmp_i"):
                word_list[wi][1] = (word_list[wi][1] + rng.randint(1, len(CMP_OPS) - 1)) % len(CMP_OPS)
                return True
            return False
        picked = _weighted_choice_entry(cands, rng)
        new_ports = _V2_OP_PORTS[picked.op_name][1]
        old_port_map = {p_idx: (word_list[wi][p_idx], p_bk) for p_idx, p_bk in old_ports}
        word_list[wi][0] = picked.local_id
        word_list[wi][1] = 0
        for p_idx, p_bk in new_ports:
            if p_idx in old_port_map and old_port_map[p_idx][1] == p_bk:
                continue
            avail_slots = sorted(avail_at[wi].get(p_bk, {}).keys())
            word_list[wi][p_idx] = rng.choice(avail_slots) if avail_slots else rng.randrange(8)
        return True

    if choice == "operand_rewire":
        rewirable = [
            (ci, bpos, bk, sl) for (ci, bpos, bk, sl) in live_edges
            if len(avail_at[ci].get(bk, {})) >= 2
        ]
        if not rewirable:
            return False
        ci, bpos, bk, old_sl = rng.choice(rewirable)
        alt_slots = [s for s in sorted(avail_at[ci][bk].keys()) if s != old_sl]
        if not alt_slots:
            return False
        word_list[ci][bpos] = rng.choice(alt_slots)
        return True

    if choice == "subexpr_dup":
        pi = rng.choice(live_compute)
        op_p = op_names[pi]
        assert op_p is not None
        out_bk, ports_p = _V2_OP_PORTS[op_p]
        assert out_bk is not None
        old_sl = word_list[pi][2]
        consumers = [(ci, bpos) for (ci, bpos, bk, sl) in live_edges if ci > pi and bk == out_bk and sl == old_sl]
        used_slots = set(avail_at[pi].get(out_bk, {}).keys()) | {old_sl}
        dup_sl = _pick_free_slot(out_bk, used_slots, rng, prefer_lo=12 if out_bk == "f" else 6)
        dup_w = list(word_list[pi])
        dup_w[2] = dup_sl
        alt_ops = [
            e for e in active
            if e.op_name != op_p and e.op_name in _V2_OP_PORTS
            and _V2_OP_PORTS[e.op_name][0] == out_bk
            and _V2_OP_PORTS[e.op_name][1] == ports_p
        ]
        if alt_ops:
            dup_w[0] = _weighted_choice_entry(alt_ops, rng).local_id
        word_list.insert(pi + 1, dup_w)
        if consumers and len(word_list) < max_words:
            ci, bpos = rng.choice(consumers)
            ci_shifted = ci + 1
            bin_cands = [
                e for e in active
                if e.op_name in _V2_OP_PORTS
                and _V2_OP_PORTS[e.op_name][0] == out_bk
                and len(_V2_OP_PORTS[e.op_name][1]) == 2
                and all(pb == out_bk for _, pb in _V2_OP_PORTS[e.op_name][1])
            ]
            if bin_cands:
                comb_e = _weighted_choice_entry(bin_cands, rng)
                comb_sl = _pick_free_slot(out_bk, used_slots | {dup_sl}, rng, prefer_lo=12 if out_bk == "f" else 6)
                word_list.insert(ci_shifted, [comb_e.local_id, 0, comb_sl, old_sl, dup_sl, 0])
                word_list[ci_shifted + 1][bpos] = comb_sl
            else:
                word_list[ci_shifted][bpos] = dup_sl
        return True

    if choice == "structural_reduction":
        fold_idxs = [i for i in range(len(word_list)) if op_names[i] in ("enter_tile_fold", "enter_scan_fold")]
        if fold_idxs and (not can_insert_fold or rng.random() < 0.65):
            fi = rng.choice(fold_idxs)
            word_list[fi][1] = rng.choice([MON_SUM, MON_MAX, MON_MIN])
            return True
        if can_insert_fold:
            cands_e = [ed for ed in live_edges if ed[2] == "f" and not in_fold_at[ed[0]] and depth_at[ed[0]] >= 1]
            if not cands_e:
                return False
            ci, bpos, _, old_sl = rng.choice(cands_e)
            lid_ef = d.find_local_id("enter_tile_fold")
            lid_fy = d.find_local_id("fold_yield")
            lid_eb = d.find_local_id("end_block")
            assert lid_ef is not None and lid_fy is not None and lid_eb is not None
            used_f = set(avail_at[ci].get("f", {}).keys()) | {old_sl}
            fold_dst = _pick_free_slot("f", used_f, rng, prefer_lo=14)
            mon_tag = rng.choice([MON_SUM, MON_MAX, MON_MIN])
            body_words: List[List[int]] = [[lid_ef, mon_tag, fold_dst, rng.randrange(4), 0, 0]]
            lid_lt = d.find_local_id("load_tensor")
            yield_sl = old_sl
            if lid_lt is not None:
                body_sl = _pick_free_slot("f", used_f | {fold_dst}, rng, prefer_lo=14)
                body_words.append([lid_lt, 0, body_sl, 0, 0, 0])
                yield_sl = body_sl
            body_words.append([lid_fy, 0, 0, yield_sl, 0, 0])
            body_words.append([lid_eb, 0, 0, 0, 0, 0])
            bin_f = [e for e in active if e.op_name in _V2_BINARY_F_OPS]
            if bin_f and len(word_list) + len(body_words) + 1 <= max_words:
                comb_e = _weighted_choice_entry(bin_f, rng)
                comb_sl = _pick_free_slot("f", used_f | {fold_dst}, rng, prefer_lo=14)
                body_words.append([comb_e.local_id, 0, comb_sl, old_sl, fold_dst, 0])
                final_sl = comb_sl
            else:
                final_sl = fold_dst
            word_list[ci:ci] = body_words
            word_list[ci + len(body_words)][bpos] = final_sl
            return True

    return False


def mutate_int_const_pool(
    int_const_pool: Sequence[int],
    rng: random.Random,
) -> List[int]:
    """Mutate one non-anchor entry (`idx >= 2`) of an integer constant pool (`iconsts`).

    Preserves `0, 1` anchors at indices `0, 1`. Chooses randomly among:
      1. `±1` step
      2. `×2` scaling (or `2` when `0`)
      3. `//2` truncation toward zero
      4. Power-of-two jump (`1 << 1..10`) or bit-shift (`<< 1` / `>> 1`)
    Clamped to the 24-bit signed inline int range `[-8388608, 8388607]`.
    """
    icp = [int(x) for x in int_const_pool]
    if len(icp) <= 2:
        return icp
    idx_i = rng.randrange(2, len(icp))  # preserve 0, 1 anchors
    val = icp[idx_i]
    mode = rng.randrange(4)
    if mode == 0:
        new_v = val + rng.choice((-1, 1))
    elif mode == 1:
        new_v = (val * 2) if val != 0 else 2
    elif mode == 2:
        new_v = int(val / 2)
    else:
        if rng.random() < 0.5:
            new_v = 1 << rng.randint(1, 10)
        else:
            new_v = (val << 1) if rng.random() < 0.5 else (val >> 1)
    icp[idx_i] = max(-8388608, min(8388607, int(new_v)))
    return icp


def mutate_v2_genome(
    genes: Sequence[int],
    isa_dict: ISADictionary,
    const_pool: Sequence[float],
    rng: random.Random,
    cfg: Optional[DictMutationConfig] = None,
    *,
    allowed_expand_ops: Optional[Sequence[str]] = None,
    int_const_pool: Optional[Sequence[int]] = None,
) -> Union[
    Tuple[List[int], ISADictionary, List[float]],
    Tuple[List[int], ISADictionary, List[float], List[int]],
]:
    """Apply one evolutionary mutation step to a `.gbean` v2 genome + local ISA dictionary.

    - Proposals use `isa_dict.sample_active_local_id(rng)` weighted by entry proposal weights.
    - Rare dictionary expansion adds an op from `UNIVERSAL_ISA_V2` at a fresh unused `local_id`
      (NEVER shifting or reinterpreting existing instructions!).
    - Rare dictionary contraction deactivates an entry (preserving neutral genetic material!).
    - Backward compatibility: returns the exact 3-tuple `(g, d, cp)` when `int_const_pool is None`,
      and the 4-tuple `(g, d, cp, icp)` when `int_const_pool` is provided.
    """
    mc = cfg if cfg is not None else DictMutationConfig()
    g = [int(b) & 0xFF for b in genes]
    if len(g) % V2_WORD_BYTES != 0:
        g.extend([0] * (V2_WORD_BYTES - (len(g) % V2_WORD_BYTES)))
    d = isa_dict.copy()
    cp = [float(x) for x in const_pool] if const_pool else list(DEFAULT_V2_F_CONSTS)
    icp: Optional[List[int]] = None
    if int_const_pool is not None:
        icp = [int(x) for x in int_const_pool] if int_const_pool else list(DEFAULT_V2_I_CONSTS)

    # 1. Rare genome-local dictionary mutations (expansion / contraction / toggle / reweight)
    if mc.allow_dict_mutation:
        if rng.random() < mc.p_dict_expand:
            pool = list(allowed_expand_ops) if allowed_expand_ops is not None else list(UNIVERSAL_ISA_V2.keys())
            inactive_existing = [e for e in d.entries.values() if not e.active and e.op_name in pool]
            missing = [op for op in pool if op not in d.active_op_names()]
            if inactive_existing and rng.random() < 0.5:
                rng.choice(inactive_existing).active = True
            elif missing and d.next_unused_local_id() is not None:
                d.add_entry(rng.choice(missing), active=True)
        if rng.random() < mc.p_dict_contract and len(d.active_entries()) > 3:
            victim = rng.choice(d.active_entries())
            victim.active = False  # preserves local_id & neutral genes in `g`!
        if rng.random() < mc.p_dict_toggle and d.entries:
            e = rng.choice(list(d.entries.values()))
            if e.active and len(d.active_entries()) > 2:
                e.active = False
            elif not e.active:
                e.active = True
        if rng.random() < mc.p_dict_reweight and d.active_entries():
            e = rng.choice(d.active_entries())
            e.weight = max(0.05, min(20.0, e.weight * math.exp(rng.gauss(0.0, 0.35))))

    # 2. Multi-scale float constant pool perturbation (preserving 0.0, 1.0 anchors)
    if rng.random() < mc.p_const_mut and len(cp) > 2:
        idx_c = rng.randrange(2, len(cp))  # preserve 0.0, 1.0 anchors
        val = cp[idx_c]
        if abs(val) > 1e-12 and rng.random() < mc.p_const_log_scale:
            log_step = max(-20.0, min(20.0, rng.gauss(0.0, mc.const_log_sigma)))
            new_val = val * math.exp(log_step)
            if rng.random() < 0.05:
                new_val = -new_val
        else:
            scale = 0.25 if val == 0.0 else max(abs(val) * 0.25, 1e-6)
            new_val = val + rng.gauss(0.0, scale)
        if not math.isfinite(new_val):
            new_val = val if math.isfinite(val) else 0.0
        cp[idx_c] = float(max(-1e30, min(1e30, new_val)))

    # 2b. Integer constant pool evolution (when `int_const_pool` is supplied)
    if icp is not None and rng.random() < mc.p_int_const_mut:
        icp = mutate_int_const_pool(icp, rng)

    # 3. Generic dataflow-aware structural mutation (when enabled)
    n_words = len(g) // V2_WORD_BYTES
    if mc.dataflow_aware and n_words > 0 and rng.random() < mc.p_dataflow_mut:
        word_list = [g[k * V2_WORD_BYTES : (k + 1) * V2_WORD_BYTES] for k in range(n_words)]
        if _apply_dataflow_mutation(word_list, d, rng, mc.max_words):
            out_g: List[int] = []
            for w in word_list:
                out_g.extend(int(b) & 0xFF for b in w)
            if icp is not None:
                return out_g, d, cp, icp
            return out_g, d, cp

    # 4. Unrestricted random-byte / word mutation sampled from the active genome-local dictionary
    r = rng.random()
    if n_words == 0 or (r < mc.p_instr_insert and n_words < mc.max_words):
        lid = d.sample_active_local_id(rng)
        if lid is None:
            lid = rng.randrange(256)
        new_word = [lid, rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.randrange(256)]
        ins_at = rng.randrange(n_words + 1) * V2_WORD_BYTES
        g[ins_at:ins_at] = new_word
    elif r < mc.p_instr_insert + mc.p_instr_delete and n_words > 1:
        del_at = rng.randrange(n_words) * V2_WORD_BYTES
        del g[del_at : del_at + V2_WORD_BYTES]
    elif r < mc.p_instr_insert + mc.p_instr_delete + mc.p_instr_op_mut:
        w_idx = rng.randrange(n_words) * V2_WORD_BYTES
        lid = d.sample_active_local_id(rng)
        if lid is not None:
            g[w_idx] = lid
    else:
        w_idx = rng.randrange(n_words) * V2_WORD_BYTES
        byte_off = rng.randrange(1, V2_WORD_BYTES)
        g[w_idx + byte_off] = rng.randrange(256)

    if icp is not None:
        return g, d, cp, icp
    return g, d, cp


def mutate_v2_genome_full(
    genes: Sequence[int],
    isa_dict: ISADictionary,
    const_pool: Sequence[float],
    int_const_pool: Sequence[int],
    rng: random.Random,
    cfg: Optional[DictMutationConfig] = None,
    *,
    allowed_expand_ops: Optional[Sequence[str]] = None,
) -> Tuple[List[int], ISADictionary, List[float], List[int]]:
    """Dedicated 4-tuple evolutionary mutation helper returning `(genes, isa_dict, const_pool, int_const_pool)`."""
    res = mutate_v2_genome(
        genes,
        isa_dict,
        const_pool,
        rng,
        cfg=cfg,
        allowed_expand_ops=allowed_expand_ops,
        int_const_pool=int_const_pool,
    )
    return res  # type: ignore[return-value]


def count_neutral_v2_words(genes: Sequence[int], isa_dict: ISADictionary) -> Tuple[int, int]:
    """Return `(neutral_nop_words, total_words)` for inspecting preserved neutral genetic material."""
    raw = [int(b) & 0xFF for b in genes]
    n_words = len(raw) // V2_WORD_BYTES
    neutral = sum(1 for k in range(n_words) if isa_dict.lookup_active(raw[k * V2_WORD_BYTES]) is None)
    return neutral, n_words
