"""Bean v0.6 Part 6 — Dependency-Aware Incremental Compilation & Verification (`bean_incremental.py`).

Hardened for v0.6 release soundness:
  1. Content-addressed AST / stage / IR subgraph fingerprinting (`SubgraphFingerprint`).
  2. Strict `CompilerDepsKey` binding assumptions, arithmetic semantics, layouts/dtypes,
     tensor bindings, schedules, target architecture, compiler version, verifier version,
     AND a live cryptographic Lean workspace fingerprint (`compute_lean_env_fingerprint`).
  3. **Authenticated Persistent Verification Cache (`bean_inc_cache_v2`)**:
     - NEVER trusts unauthenticated `bool(cached["ok"])` verdicts!
     - Enforces strict schema & exact Python types (`type(v) is bool`, rejecting string `"false"` etc.).
     - Persists the FULL serialized `EquivalenceCertificate` alongside a SHA-256 record envelope.
     - Revalidates every cache hit's cryptographic bindings against the live `(ref, cand, model,
       assumptions, lean_env_fingerprint)` (or independently re-checks the certificate in Lean 4
       when `verify_evidence_mode="lean_recheck"`).
     - Uses atomic temp-file + `os.fsync` + `os.replace` writes guarded by `fcntl.flock` locks.
  4. **Sound Whole-Program Proof Composition (`validate_whole_program_composition`)**:
     - Explicitly checks exact I/O signature & ordering equality, absence of cross-stage state/oracle
       mutations, exact top-level assumption equality, non-empty 1-to-1 stage alignment, disjoint
       write sets (no WAW clobbering or aliasing), identical acyclic producer-consumer DAG topology,
       identical output tensor coverage, and absence of hidden cross-stage side effects.
     - Whenever whole-program composition cannot be formally justified, NEVER emits a stage-wise
       global `ok=True`; instead falls back to whole-program Lean verification (`fallback_whole_program=True`)
       or returns `ok=False` with `status="UNKNOWN"` and explicit `composition_violations`.
  5. Incremental type & shape checking, partial lowering/CUDA codegen, and batched parallel Lean 4
     verification with bounded in-memory LRU caches.

Zero external dependencies (100% Python stdlib core).
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import tempfile
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import bean_ast as ast
import bean_equiv as eq
from bean_emit import emit_cuda
from bean_gbean import format_bean
from bean_kir import KernelModule
from bean_lean_runner import resolve_lean_dir
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import TypedProgram, typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


COMPILER_SEMANTICS_VERSION = "bean-compiler-v0.6.1"
VERIFIER_SEMANTICS_VERSION = "bean-verifier-v0.6.1"
CACHE_SCHEMA_VERSION = "bean_inc_cache_v2"

_LEAN_FINGERPRINT_FILES: Tuple[str, ...] = (
    "lean-toolchain",
    "lakefile.toml",
    "Bean/Verified/Val.lean",
    "Bean/Verified/SrcAST.lean",
    "Bean/Verified/FPRefinement.lean",
    "Bean/Verified/OptSound.lean",
    "Bean/Verified/CuTeLayout.lean",
    "Bean/Verified/EquivCert.lean",
    "Bean/Verified/CostAlgebra.lean",
)


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_lean_env_fingerprint(lean_dir: Optional[Union[str, Path]] = None) -> str:
    """Compute a deterministic SHA-256 fingerprint of the active Lean workspace sources,
    toolchain, and lakefile. Any modification to Lean verification sources or `BEAN_LEAN_DIR`
    immediately changes this fingerprint and invalidates cached verification records."""
    try:
        ldir = resolve_lean_dir(lean_dir)
    except Exception as exc:
        return _sha256_json({"error": str(exc)})
    h = hashlib.sha256()
    h.update(f"lean_dir_schema:v1\n".encode("utf-8"))
    for rel in _LEAN_FINGERPRINT_FILES:
        fp = ldir / rel
        if fp.is_file():
            data = fp.read_bytes()
            h.update(f"FILE:{rel}:{len(data)}:".encode("utf-8"))
            h.update(hashlib.sha256(data).hexdigest().encode("utf-8"))
            h.update(b"\n")
        else:
            h.update(f"MISSING:{rel}\n".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Dependency Key & Content-Addressed Subgraph Fingerprinting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompilerDepsKey:
    """Explicit dependency vector bound to EVERY cached compilation & verification artifact.
    Modifying ANY field changes `deps_hash` and invalidates affected cached evidence."""

    target: str = "cuda"
    arithmetic_model: str = "real_algebraic"
    fp_contract: str = "ieee754_strict"
    assumptions: Tuple[str, ...] = ()
    layouts: Tuple[Tuple[str, str], ...] = ()         # (tensor_name, layout_desc)
    bindings: Tuple[Tuple[str, str], ...] = ()        # (param_name, dtype:shape)
    schedule_sig: str = "default"
    compiler_version: str = COMPILER_SEMANTICS_VERSION
    verifier_version: str = VERIFIER_SEMANTICS_VERSION

    @property
    def deps_hash(self) -> str:
        return _sha256_json({
            "target": self.target,
            "arithmetic_model": self.arithmetic_model,
            "fp_contract": self.fp_contract,
            "assumptions": list(self.assumptions),
            "layouts": [list(x) for x in self.layouts],
            "bindings": [list(x) for x in self.bindings],
            "schedule_sig": self.schedule_sig,
            "compiler_version": self.compiler_version,
            "verifier_version": self.verifier_version,
        })

    def diff_fields(self, other: "CompilerDepsKey") -> List[str]:
        changed: List[str] = []
        for fld in (
            "target", "arithmetic_model", "fp_contract", "assumptions",
            "layouts", "bindings", "schedule_sig", "compiler_version", "verifier_version",
        ):
            if getattr(self, fld) != getattr(other, fld):
                changed.append(fld)
        return changed


def _collect_referenced_tensors_expr(e: ast.Expr, out: set) -> None:
    if isinstance(e, (ast.IndexExpr, ast.GatherExpr)):
        out.add(e.tensor)
        for ix in e.indices:
            if ix is not None:
                _collect_referenced_tensors_expr(ix, out)
    elif isinstance(e, ast.UnaryOp):
        _collect_referenced_tensors_expr(e.arg, out)
    elif isinstance(e, ast.BinOp):
        _collect_referenced_tensors_expr(e.lhs, out)
        _collect_referenced_tensors_expr(e.rhs, out)
    elif isinstance(e, ast.MaskExpr):
        _collect_referenced_tensors_expr(e.cond, out)
        _collect_referenced_tensors_expr(e.true_val, out)
        _collect_referenced_tensors_expr(e.false_val, out)
    elif isinstance(e, ast.ClampExpr):
        _collect_referenced_tensors_expr(e.arg, out)
        _collect_referenced_tensors_expr(e.lo, out)
        _collect_referenced_tensors_expr(e.hi, out)
    elif isinstance(e, ast.SafeIdxExpr):
        _collect_referenced_tensors_expr(e.expr, out)
    elif isinstance(e, ast.BitOpExpr):
        for a in e.args:
            _collect_referenced_tensors_expr(a, out)
    elif isinstance(e, ast.ContractExpr):
        _collect_referenced_tensors_expr(e.lhs, out)
        _collect_referenced_tensors_expr(e.rhs, out)
    elif isinstance(e, ast.TupleExpr):
        for el in e.elems:
            _collect_referenced_tensors_expr(el, out)


def _collect_referenced_tensors_stmt(
    st: ast.Stmt, reads: set, writes: set, flags: Optional[Dict[str, bool]] = None
) -> None:
    if isinstance(st, (ast.ParStmt, ast.ForStmt)):
        if isinstance(st, ast.ForStmt) and flags is not None:
            flags["has_for"] = True
        for sub in st.body:
            _collect_referenced_tensors_stmt(sub, reads, writes, flags)
    elif isinstance(st, ast.WhileTileStmt):
        if flags is not None:
            flags["has_while"] = True
        for sub in st.body:
            _collect_referenced_tensors_stmt(sub, reads, writes, flags)
    elif isinstance(st, ast.IfStmt):
        _collect_referenced_tensors_expr(st.cond, reads)
        for sub in st.then_body:
            _collect_referenced_tensors_stmt(sub, reads, writes, flags)
        for sub in st.else_body:
            _collect_referenced_tensors_stmt(sub, reads, writes, flags)
    elif isinstance(st, ast.LetStmt):
        if isinstance(st.rhs, (ast.TileFoldExpr, ast.ScanFoldExpr)):
            for sub in st.rhs.body_stmts:
                _collect_referenced_tensors_stmt(sub, reads, writes, flags)
            _collect_referenced_tensors_expr(st.rhs.result, reads)
        elif isinstance(st.rhs, ast.OracleCallExpr):
            if flags is not None:
                flags["has_oracle"] = True
            for a in st.rhs.args:
                _collect_referenced_tensors_expr(a, reads)
        else:
            _collect_referenced_tensors_expr(st.rhs, reads)
    elif isinstance(st, ast.StoreStmt):
        writes.add(st.target)
        if st.is_atomic and flags is not None:
            flags["has_atomic"] = True
        for ix in st.indices:
            _collect_referenced_tensors_expr(ix, reads)
        _collect_referenced_tensors_expr(st.rhs, reads)


@dataclass(frozen=True)
class StageSubgraph:
    """An independently fingerprintable, compilable, and verifiable stage subgraph
    extracted from a multi-stage `BeanProgram`."""

    stage_index: int
    stage_name: str
    sub_program: ast.BeanProgram
    bean_source: str
    read_tensors: Tuple[str, ...]
    write_tensors: Tuple[str, ...]
    content_hash: str
    stage_bindings: Tuple[Tuple[str, str], ...]
    has_atomic: bool = False
    has_side_effect_ctrl: bool = False


def extract_stage_subgraphs(prog: Union[str, ast.BeanProgram]) -> List[StageSubgraph]:
    """Decompose a `BeanProgram` into content-addressed stage subgraphs (one per top-level
    statement / `par` stage), binding ONLY the tensors read/written by that stage so
    mutations to unrelated stages leave unaffected stage hashes 100% invariant!"""
    p = ast.parse_bean_source(prog) if isinstance(prog, str) else prog
    all_params: Dict[str, ast.Param] = {
        param.name: param for param in (list(p.inputs) + list(p.states) + list(p.outputs))
    }
    st_names = {param.name for param in p.states}
    out_names = {param.name for param in p.outputs}

    stages: List[StageSubgraph] = []
    for idx, stmt in enumerate(p.body):
        reads: set = set()
        writes: set = set()
        flags: Dict[str, bool] = {"has_for": False, "has_while": False, "has_oracle": False, "has_atomic": False}
        _collect_referenced_tensors_stmt(stmt, reads, writes, flags)

        stage_inputs: List[ast.Param] = []
        stage_outputs: List[ast.Param] = []
        stage_states: List[ast.Param] = []
        for nm in sorted(reads | writes):
            if nm not in all_params:
                continue
            pr = all_params[nm]
            if nm in writes and nm in out_names:
                stage_outputs.append(pr)
            elif nm in writes and nm in st_names:
                stage_states.append(pr)
            elif nm in writes:
                stage_outputs.append(pr)
            else:
                stage_inputs.append(pr)
        if not stage_inputs and p.inputs:
            stage_inputs.append(p.inputs[0])
        if not stage_outputs and p.outputs:
            stage_outputs.append(p.outputs[0])

        anon_prog = ast.BeanProgram(
            name="__stage__",
            inputs=stage_inputs,
            outputs=stage_outputs,
            states=stage_states,
            body=[stmt],
            assumptions=list(p.assumptions),
        )
        anon_src = format_bean(anon_prog)
        bindings = tuple(
            (pr.name, f"{pr.dtype}:{','.join(str(s) for s in pr.shape)}")
            for pr in (stage_inputs + stage_states + stage_outputs)
        )
        ch = _sha256_json({
            "anon_src": anon_src,
            "bindings": [list(b) for b in bindings],
            "assumptions": [str(a) for a in p.assumptions],
        })
        stage_prog = replace(anon_prog, name=f"bean_stage_{ch[:12]}")
        src = format_bean(stage_prog)
        stages.append(
            StageSubgraph(
                stage_index=idx,
                stage_name=stage_prog.name,
                sub_program=stage_prog,
                bean_source=src,
                read_tensors=tuple(sorted(reads)),
                write_tensors=tuple(sorted(writes)),
                content_hash=ch,
                stage_bindings=bindings,
                has_atomic=flags["has_atomic"],
                has_side_effect_ctrl=flags["has_for"] or flags["has_while"] or flags["has_oracle"],
            )
        )
    return stages


# ---------------------------------------------------------------------------
# 2. Whole-Program Proof Composition Validator (P0-2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompositionCertificate:
    """Independently checkable whole-program proof composition certificate.

    Establishes that verifying each stage `(ref_stage[i] == cand_stage[i])` for
    `i = 0..k-1` soundly implies whole-program semantic equivalence `ref == cand`."""

    composable: bool
    violations: Tuple[str, ...] = ()
    stage_count: int = 0
    input_sig: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = ()
    output_sig: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = ()
    stage_write_targets: Tuple[Tuple[str, ...], ...] = ()
    dag_edges: Tuple[Tuple[int, int, str], ...] = ()  # (producer_stage, consumer_stage, tensor_name)
    composition_sha256: str = ""


def _param_sig(params: Sequence[ast.Param]) -> Tuple[Tuple[str, str, Tuple[str, ...]], ...]:
    return tuple((p.name, p.dtype, tuple(str(s) for s in p.shape)) for p in params)


def validate_whole_program_composition(
    ref_prog: ast.BeanProgram,
    cand_prog: ast.BeanProgram,
    ref_stages: Sequence[StageSubgraph],
    cand_stages: Sequence[StageSubgraph],
    deps: Optional[CompilerDepsKey] = None,
) -> CompositionCertificate:
    """Strictly verify all structural, dataflow, aliasing, ownership, and ordering
    preconditions required for per-stage equivalence proofs to compose into
    whole-program equivalence.

    Any violation sets `composable = False` and lists every violation explicitly."""
    violations: List[str] = []

    ref_in = _param_sig(ref_prog.inputs)
    cand_in = _param_sig(cand_prog.inputs)
    ref_out = _param_sig(ref_prog.outputs)
    cand_out = _param_sig(cand_prog.outputs)
    ref_st = _param_sig(ref_prog.states)
    cand_st = _param_sig(cand_prog.states)

    # 1. Original input/output signatures AND EXACT ORDERING
    if ref_in != cand_in:
        violations.append("input_signature_or_order_mismatch")
    if ref_out != cand_out:
        violations.append("output_signature_or_order_mismatch")

    # 2. State ownership & oracle purity
    if ref_st != cand_st:
        violations.append("state_signature_or_order_mismatch")
    if ref_prog.states or cand_prog.states:
        violations.append("mutable_state_cross_stage_unsupported")
    if ref_prog.oracles or cand_prog.oracles:
        violations.append("oracle_side_effects_unsupported")

    # 3. Top-level assumptions equality
    if [str(a) for a in ref_prog.assumptions] != [str(a) for a in cand_prog.assumptions]:
        violations.append("top_level_assumptions_mismatch")

    # 4. Stage count, non-empty, pure top-level ParStmt structure
    if not ref_prog.body or not cand_prog.body:
        violations.append("empty_program_body")
    if len(ref_stages) != len(cand_stages):
        violations.append(f"stage_count_mismatch:{len(ref_stages)}!={len(cand_stages)}")

    for i, st in enumerate(ref_prog.body):
        if not isinstance(st, ast.ParStmt):
            violations.append(f"ref_stage_{i}_not_pure_par:{type(st).__name__}")
    for i, st in enumerate(cand_prog.body):
        if not isinstance(st, ast.ParStmt):
            violations.append(f"cand_stage_{i}_not_pure_par:{type(st).__name__}")

    # 5. Per-stage write targets, aliasing, disjointness, WAW/WAR/RAW producer-consumer DAG
    out_names = {p.name for p in ref_prog.outputs}
    in_names = {p.name for p in ref_prog.inputs}
    if out_names & in_names:
        violations.append("input_output_tensor_aliasing")

    def _analyze_dag(
        stages: Sequence[StageSubgraph], side: str
    ) -> Tuple[List[Tuple[str, ...]], List[Tuple[int, int, str]], Set[str]]:
        written_by: Dict[str, int] = {}
        write_seq: List[Tuple[str, ...]] = []
        edges: List[Tuple[int, int, str]] = []
        for idx, sg in enumerate(stages):
            write_seq.append(sg.write_tensors)
            if not sg.write_tensors:
                violations.append(f"{side}_stage_{idx}_writes_nothing")
            if sg.has_side_effect_ctrl:
                violations.append(f"{side}_stage_{idx}_side_effect_control_flow")
            if sg.has_atomic:
                violations.append(f"{side}_stage_{idx}_atomic_write_cross_stage_unsupported")
            # Check reads BEFORE recording this stage's writes (detects self-read/in-place mutation!)
            for rt in sg.read_tensors:
                if rt in sg.write_tensors:
                    violations.append(f"{side}_stage_{idx}_in_place_read_write_aliasing:{rt}")
                elif rt in written_by:
                    edges.append((written_by[rt], idx, rt))
                elif rt not in in_names:
                    # Reading an output tensor BEFORE any stage has written it (WAR / uninitialized read!)
                    violations.append(f"{side}_stage_{idx}_reads_uninitialized_or_later_written_tensor:{rt}")
            # Record writes and forbid duplicate writes (WAW clobbering across stages!)
            for wt in sg.write_tensors:
                if wt not in out_names:
                    violations.append(f"{side}_stage_{idx}_writes_non_output_tensor:{wt}")
                if wt in written_by:
                    violations.append(f"{side}_stage_{idx}_duplicate_write_WAW:{wt}_also_written_by_{written_by[wt]}")
                else:
                    written_by[wt] = idx
        return write_seq, edges, set(written_by.keys())

    ref_writes, ref_edges, ref_written_all = _analyze_dag(ref_stages, "ref")
    cand_writes, cand_edges, cand_written_all = _analyze_dag(cand_stages, "cand")

    # 6. Exact 1-to-1 stage write-target alignment (forbids omitted, duplicated, or reordered stages!)
    if len(ref_writes) == len(cand_writes):
        for i, (rw, cw) in enumerate(zip(ref_writes, cand_writes)):
            if rw != cw:
                violations.append(f"stage_{i}_write_target_mismatch:{rw}!={cw}")

    # 7. Exact producer-consumer DAG topology equality
    if sorted(ref_edges) != sorted(cand_edges):
        violations.append(f"producer_consumer_dag_mismatch:{ref_edges}!={cand_edges}")

    # 8. Exact output coverage (every declared output written identically)
    if ref_written_all != cand_written_all:
        violations.append(f"written_output_set_mismatch:{sorted(ref_written_all)}!={sorted(cand_written_all)}")
    unwritten = out_names - ref_written_all
    if unwritten:
        violations.append(f"unwritten_declared_outputs:{sorted(unwritten)}")

    # 9. Cross-stage tensor binding consistency across ref & cand stages
    if len(ref_stages) == len(cand_stages):
        for i, (rs, cs) in enumerate(zip(ref_stages, cand_stages)):
            if rs.stage_bindings != cs.stage_bindings:
                # Stage read sets may differ if e.g. dead input dropped, which is safe ONLY if
                # every shared tensor has identical dtype:shape and stage proof validates full sigs;
                # check that no tensor changes dtype/shape!
                rm = dict(rs.stage_bindings)
                cm = dict(cs.stage_bindings)
                for k in set(rm) & set(cm):
                    if rm[k] != cm[k]:
                        violations.append(f"stage_{i}_tensor_type_mismatch:{k}:{rm[k]}!={cm[k]}")

    composable = len(violations) == 0
    payload = {
        "composable": composable,
        "stage_count": len(ref_stages),
        "input_sig": [list(x[:2]) + [list(x[2])] for x in ref_in],
        "output_sig": [list(x[:2]) + [list(x[2])] for x in ref_out],
        "stage_write_targets": [list(w) for w in ref_writes],
        "dag_edges": [list(e) for e in sorted(ref_edges)],
        "deps_hash": deps.deps_hash if deps is not None else "",
    }
    return CompositionCertificate(
        composable=composable,
        violations=tuple(violations),
        stage_count=len(ref_stages),
        input_sig=ref_in,
        output_sig=ref_out,
        stage_write_targets=tuple(ref_writes),
        dag_edges=tuple(sorted(ref_edges)),
        composition_sha256=_sha256_json(payload),
    )


# ---------------------------------------------------------------------------
# 3. Reports & Authenticated Cache Records (P0-1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InvalidationReport:
    stage_count: int
    cache_hits: int
    cache_misses: int
    hit_stages: Tuple[int, ...]
    recomputed_stages: Tuple[int, ...]
    invalidation_reasons: Tuple[str, ...]
    elapsed_ms: float

    @property
    def hit_rate(self) -> float:
        return (self.cache_hits / self.stage_count) if self.stage_count > 0 else 0.0


@dataclass(frozen=True)
class IncrementalTypecheckResult:
    typed_stages: Tuple[TypedProgram, ...]
    full_typed_program: TypedProgram
    report: InvalidationReport


@dataclass(frozen=True)
class CompiledStageArtifact:
    stage_index: int
    stage_name: str
    cache_key: str
    cuda_source: str
    kernel_name: str
    block_dims: Tuple[int, int, int]
    dynamic_smem_bytes: int
    from_cache: bool


@dataclass(frozen=True)
class IncrementalCompileResult:
    artifacts: Tuple[CompiledStageArtifact, ...]
    report: InvalidationReport


@dataclass(frozen=True)
class StageEquivEvidence:
    stage_index: int
    ok: bool
    status: str
    cert_sha256: str
    axioms: Tuple[str, ...]
    from_cache: bool
    error: str = ""
    trust_boundary: str = "lean_machine_checked"  # | "in_process_lean_verified" | "lean_rechecked_from_cache" | "trusted_local_hmac_cache" | "rejected"
    authoritative: bool = True


@dataclass(frozen=True)
class IncrementalVerifyResult:
    ok: bool
    stage_evidence: Tuple[StageEquivEvidence, ...]
    report: InvalidationReport
    status: str = "PROVED"
    composition: Optional[CompositionCertificate] = None
    used_whole_program_fallback: bool = False
    authoritative: bool = True


def _compute_record_hmac(body: Dict[str, Any], hmac_key: bytes) -> str:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(hmac_key, raw, hashlib.sha256).hexdigest()


def _make_verify_cache_record(
    *,
    cache_key: str,
    lean_env_fingerprint: str,
    cert: eq.EquivalenceCertificate,
    hmac_key: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Construct a strictly typed cache record containing the complete independently
    checkable `EquivalenceCertificate`, an accidental-corruption SHA-256 checksum, and
    (when `hmac_key` is provided) a keyed HMAC-SHA256 local provenance MAC."""
    body = {
        "schema": CACHE_SCHEMA_VERSION,
        "cache_key": cache_key,
        "lean_env_fingerprint": lean_env_fingerprint,
        "ok": True,
        "status": eq.EquivalenceStatus.PROVED.value,
        "cert_sha256": cert.certificate_sha256,
        "axioms": list(cert.lean_axioms),
        "certificate": cert.to_dict(),
    }
    rec = dict(body)
    rec["record_sha256"] = _sha256_json(body)
    if hmac_key is not None:
        rec["record_hmac_sha256"] = _compute_record_hmac(body, hmac_key)
    return rec


def _validate_verify_cache_record(
    rec: Any,
    *,
    expected_cache_key: str,
    expected_lean_env_fp: str,
    ref_stage: StageSubgraph,
    cand_stage: StageSubgraph,
    arithmetic_model: eq.ArithmeticModel,
    assumptions: eq.EquivalenceAssumptions,
    verify_evidence_mode: str,
    in_process_verified: bool = False,
    hmac_key: Optional[bytes] = None,
    lean_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Optional[StageEquivEvidence], str]:
    """Strictly validate a cached verification record with explicit trust-boundary enforcement:

      - `'authoritative'` (default): in-process entries verified by Lean 4 in THIS live process
        reuse directly (`authoritative=True`); ANY disk-loaded entry MUST be independently
        replayed through Lean 4 (`verify_equivalence_certificate`) before returning `ok=True`!
        Unkeyed self-consistent SHA-256 disk forgeries are 100% REJECTED.
      - `'lean_recheck'`: zero cache trust — ALWAYS independently replays in Lean 4 (`authoritative=True`).
      - `'trusted_local_cache'` (alias `'revalidate_binding'`): opt-in fast local disk cache;
        REQUIRES a valid keyed HMAC-SHA256 under the local workspace secret key (strictly
        rejecting unkeyed SHA-256 forgeries or externally supplied caches) and explicitly marks
        disk hits `authoritative=False, trust_boundary='trusted_local_hmac_cache'`.
    """
    if not isinstance(rec, dict):
        return None, "record_not_dict"
    if rec.get("schema") != CACHE_SCHEMA_VERSION:
        return None, f"schema_mismatch:{rec.get('schema')!r}"

    # Strict exact type checks (NO truthy coercion!)
    raw_ok = rec.get("ok")
    if type(raw_ok) is not bool or raw_ok is not True:
        return None, f"invalid_ok_type_or_value:{type(raw_ok).__name__}:{raw_ok!r}"
    if type(rec.get("status")) is not str or rec.get("status") != eq.EquivalenceStatus.PROVED.value:
        return None, f"invalid_status:{rec.get('status')!r}"
    if type(rec.get("cache_key")) is not str or rec["cache_key"] != expected_cache_key:
        return None, "cache_key_mismatch"
    if type(rec.get("lean_env_fingerprint")) is not str or rec["lean_env_fingerprint"] != expected_lean_env_fp:
        return None, "stale_lean_environment_fingerprint"
    if type(rec.get("cert_sha256")) is not str or len(rec["cert_sha256"]) != 64:
        return None, "invalid_cert_sha256"
    if not isinstance(rec.get("axioms"), list) or not all(type(a) is str for a in rec["axioms"]):
        return None, "invalid_axioms_field"
    if not (set(rec["axioms"]) <= ALLOWED_LEAN_AXIOMS):
        return None, f"disallowed_axioms:{rec['axioms']}"
    if type(rec.get("record_sha256")) is not str or len(rec["record_sha256"]) != 64:
        return None, "missing_record_sha256"
    if not isinstance(rec.get("certificate"), dict):
        return None, "missing_serialized_certificate"

    # Accidental-corruption check over canonical body (excludes checksum & MAC fields)
    body_copy = {k: v for k, v in rec.items() if k not in ("record_sha256", "record_hmac_sha256")}
    if _sha256_json(body_copy) != rec["record_sha256"]:
        return None, "record_sha256_tampered"

    # Reconstruct full EquivalenceCertificate & validate ALL bindings against LIVE programs!
    try:
        cert = eq.EquivalenceCertificate.from_dict(rec["certificate"])
    except Exception as exc:
        return None, f"malformed_certificate:{exc}"

    if cert.certificate_sha256 != rec["cert_sha256"]:
        return None, "cert_sha256_mismatch_with_certificate"
    if cert.compute_digest() != cert.certificate_sha256:
        return None, "certificate_digest_tampered"
    if cert.verifier_version != eq.EQUIV_VERIFIER_VERSION:
        return None, "stale_equiv_verifier_version"
    if cert.compiler_semantics_version != eq.COMPILER_SEMANTICS_VERSION:
        return None, "stale_equiv_compiler_semantics_version"
    if cert.arithmetic_model != arithmetic_model:
        return None, "certificate_arithmetic_model_mismatch"
    if cert.relation_kind in (eq.RelationKind.STRUCTURAL_SAFETY_ONLY, eq.RelationKind.EMPIRICAL_NUMERICAL_ONLY):
        return None, f"disallowed_relation_kind:{cert.relation_kind.value}"
    if not eq._relation_matches_model(arithmetic_model, cert.relation_kind, assumptions):
        return None, "certificate_relation_not_allowed_for_assumptions"
    if not (set(cert.lean_axioms) <= ALLOWED_LEAN_AXIOMS):
        return None, "certificate_disallowed_axioms"

    # Recompute live hashes of reference stage, candidate stage, assumptions, and proof witness
    try:
        ref_norm = eq._normalize_input(ref_stage.sub_program)
        cand_norm = eq._normalize_input(cand_stage.sub_program)
    except Exception as exc:
        return None, f"live_program_normalization_failed:{exc}"

    if cert.reference_sha256 != ref_norm.digest:
        return None, "certificate_reference_sha256_mismatch"
    if cert.candidate_sha256 != cand_norm.digest:
        return None, "certificate_candidate_sha256_mismatch"
    expected_assump_sha = eq._sha256_text(eq._canonical_json(assumptions.to_dict()))
    if cert.assumptions_sha256 != expected_assump_sha:
        return None, "certificate_assumptions_sha256_mismatch"
    expected_witness_sha = eq._sha256_text(eq._canonical_json(cert.proof_witness))
    if cert.proof_witness_sha256 != expected_witness_sha:
        return None, "certificate_witness_sha256_tampered"

    # Mode-dependent provenance & authoritative verification enforcement:
    must_lean_recheck = (
        verify_evidence_mode == "lean_recheck"
        or (verify_evidence_mode == "authoritative" and not in_process_verified)
    )
    if must_lean_recheck:
        # Independent machine-checked Lean 4 re-verification (zero cache trust!)
        recheck = eq.verify_equivalence_certificate(
            ref_stage.sub_program, cand_stage.sub_program, cert, lean_dir=lean_dir
        )
        if not recheck.ok:
            return None, f"lean_recheck_failed:{recheck.error}"
        return (
            StageEquivEvidence(
                stage_index=ref_stage.stage_index,
                ok=True,
                status=eq.EquivalenceStatus.PROVED.value,
                cert_sha256=cert.certificate_sha256,
                axioms=tuple(recheck.axioms),
                from_cache=True,
                trust_boundary="lean_rechecked_from_cache",
                authoritative=True,
            ),
            "",
        )

    if in_process_verified:
        return (
            StageEquivEvidence(
                stage_index=ref_stage.stage_index,
                ok=True,
                status=eq.EquivalenceStatus.PROVED.value,
                cert_sha256=cert.certificate_sha256,
                axioms=tuple(cert.lean_axioms),
                from_cache=True,
                trust_boundary="in_process_lean_verified",
                authoritative=True,
            ),
            "",
        )

    # Trusted local disk cache mode (`trusted_local_cache` / deprecated alias `revalidate_binding`):
    # NEVER accepts unkeyed SHA-256 self-consistent records — requires keyed HMAC-SHA256!
    if hmac_key is None:
        return None, "missing_local_hmac_key_for_disk_cache"
    rec_mac = rec.get("record_hmac_sha256")
    if type(rec_mac) is not str or len(rec_mac) != 64:
        return None, "missing_or_unkeyed_record_hmac_sha256"
    expected_mac = _compute_record_hmac(body_copy, hmac_key)
    if not hmac.compare_digest(rec_mac, expected_mac):
        return None, "record_hmac_sha256_mismatch"

    return (
        StageEquivEvidence(
            stage_index=ref_stage.stage_index,
            ok=True,
            status=eq.EquivalenceStatus.PROVED.value,
            cert_sha256=cert.certificate_sha256,
            axioms=tuple(cert.lean_axioms),
            from_cache=True,
            trust_boundary="trusted_local_hmac_cache",
            authoritative=False,
        ),
        "",
    )


def verify_external_evidence(
    reference: Union[str, ast.BeanProgram],
    candidate: Union[str, ast.BeanProgram],
    evidence: Union[eq.EquivalenceCertificate, Mapping[str, Any]],
    *,
    lean_dir: Optional[Union[str, Path]] = None,
) -> eq.EquivalenceResult:
    """Authoritative boundary for untrusted externally supplied evidence.

    NEVER trusts stored `ok`/`status` flags, unkeyed SHA-256 checksums, or external
    cache envelopes: extracts the `EquivalenceCertificate` and independently replays
    its proof witness in Lean 4 via `bean_equiv.verify_equivalence_certificate`.
    """
    if isinstance(evidence, eq.EquivalenceCertificate):
        cert = evidence
    elif isinstance(evidence, Mapping):
        cert_dict = evidence.get("certificate") if "certificate" in evidence else evidence
        if not isinstance(cert_dict, Mapping):
            raise ValueError("External evidence must be an EquivalenceCertificate or dict containing one.")
        cert = eq.EquivalenceCertificate.from_dict(dict(cert_dict))
    else:
        raise TypeError(f"Unsupported external evidence type: {type(evidence).__name__}")
    return eq.verify_equivalence_certificate(reference, candidate, cert, lean_dir=lean_dir)


def _validate_compile_cache_record(rec: Any, expected_cache_key: str) -> Optional[Dict[str, Any]]:
    if not isinstance(rec, dict):
        return None
    if rec.get("schema") != CACHE_SCHEMA_VERSION:
        return None
    if type(rec.get("cache_key")) is not str or rec["cache_key"] != expected_cache_key:
        return None
    if type(rec.get("cuda_source")) is not str or type(rec.get("kernel_name")) is not str:
        return None
    bdims = rec.get("block_dims")
    if not (isinstance(bdims, list) and len(bdims) == 3 and all(type(x) is int for x in bdims)):
        return None
    if type(rec.get("dynamic_smem_bytes")) is not int:
        return None
    if type(rec.get("record_sha256")) is not str or len(rec["record_sha256"]) != 64:
        return None
    check_copy = {k: v for k, v in rec.items() if k != "record_sha256"}
    if _sha256_json(check_copy) != rec["record_sha256"]:
        return None
    return rec


# ---------------------------------------------------------------------------
# 4. Persistent Atomic Locked LRU `IncrementalEngine`
# ---------------------------------------------------------------------------

class IncrementalEngine:
    """Content-addressed incremental typechecking, partial lowering/compilation,
    and batched Lean 4 verification engine with authenticated persistent caching,
    atomic concurrency-safe persistence, strict dependency invalidation, and
    sound whole-program proof composition."""

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        *,
        max_memory_entries: int = 2048,
        cache_hmac_key: Optional[bytes] = None,
    ) -> None:
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_memory_entries = max(16, int(max_memory_entries))

        self._hmac_key: bytes = self._init_hmac_key(cache_hmac_key)
        self._tc_cache: OrderedDict[str, TypedProgram] = OrderedDict()
        self._compile_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._verify_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._in_process_verified_keys: Set[str] = set()
        self._last_deps: Optional[CompilerDepsKey] = None
        self.corrupted_cache_files_rejected: int = 0
        self.rejected_cache_entries: List[str] = []

        if self.cache_dir is not None:
            self._load_disk_cache()

    def _init_hmac_key(self, explicit_key: Optional[bytes]) -> bytes:
        if explicit_key is not None:
            if not isinstance(explicit_key, (bytes, bytearray)) or len(explicit_key) < 16:
                raise ValueError("cache_hmac_key must be bytes of length >= 16.")
            return bytes(explicit_key)
        if self.cache_dir is None:
            return secrets.token_bytes(32)
        key_path = self.cache_dir / ".bean_inc_hmac_key"
        with self._disk_lock("hmac_key", exclusive=True):
            if key_path.is_file():
                raw = key_path.read_bytes()
                if len(raw) >= 16:
                    return raw
            key = secrets.token_bytes(32)
            fd, tmp = tempfile.mkstemp(prefix=".tmp_key_", dir=str(self.cache_dir))
            try:
                os.chmod(tmp, 0o600)
                with os.fdopen(fd, "wb") as tf:
                    tf.write(key)
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(tmp, key_path)
                os.chmod(key_path, 0o600)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            return key

    def _lru_put(self, store: OrderedDict, key: str, val: Any) -> None:
        if key in store:
            store.move_to_end(key)
            store[key] = val
            return
        store[key] = val
        while len(store) > self.max_memory_entries:
            store.popitem(last=False)

    def _lru_get(self, store: OrderedDict, key: str) -> Any:
        if key not in store:
            return None
        store.move_to_end(key)
        return store[key]

    def _disk_path(self, kind: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"bean_inc_{kind}_v2.json"

    @contextmanager
    def _disk_lock(self, kind: str, exclusive: bool) -> Iterator[None]:
        if self.cache_dir is None:
            yield
            return
        lock_path = self.cache_dir / f".bean_inc_{kind}_v2.lock"
        with open(lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _load_disk_cache(self) -> None:
        for kind, store in (("compile", self._compile_cache), ("verify", self._verify_cache)):
            p = self._disk_path(kind)
            if p is None or not p.exists():
                continue
            with self._disk_lock(kind, exclusive=False):
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if (
                        not isinstance(raw, dict)
                        or raw.get("schema") != CACHE_SCHEMA_VERSION
                        or not isinstance(raw.get("entries"), dict)
                    ):
                        self.corrupted_cache_files_rejected += 1
                        continue
                    for k, v in raw["entries"].items():
                        if isinstance(k, str) and isinstance(v, dict):
                            self._lru_put(store, k, v)
                except Exception:
                    self.corrupted_cache_files_rejected += 1

    def _save_disk_cache(self, kind: str, store: OrderedDict) -> None:
        p = self._disk_path(kind)
        if p is None:
            return
        with self._disk_lock(kind, exclusive=True):
            # Merge with any valid entries written concurrently by another process
            merged: Dict[str, Any] = {}
            if p.exists():
                try:
                    existing = json.loads(p.read_text(encoding="utf-8"))
                    if (
                        isinstance(existing, dict)
                        and existing.get("schema") == CACHE_SCHEMA_VERSION
                        and isinstance(existing.get("entries"), dict)
                    ):
                        merged.update(existing["entries"])
                except Exception:
                    # Corrupted existing file is cleanly replaced by atomic write
                    pass
            merged.update(dict(store))
            # Enforce bounded disk size too
            if len(merged) > self.max_memory_entries:
                keys = list(merged.keys())[-self.max_memory_entries:]
                merged = {k: merged[k] for k in keys}
            envelope = {"schema": CACHE_SCHEMA_VERSION, "entries": merged}
            data = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")

            # Atomic temp-file write + fsync + os.replace (resilient to interrupted writes!)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_{kind}_", dir=str(p.parent))
            try:
                with os.fdopen(fd, "wb") as tf:
                    tf.write(data)
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(tmp_name, p)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    def _stage_deps(self, base: CompilerDepsKey, stage: StageSubgraph) -> CompilerDepsKey:
        rel = set(stage.read_tensors) | set(stage.write_tensors)
        rel_layouts = tuple((k, v) for k, v in base.layouts if k in rel or k == "*")
        rel_bindings = tuple(
            sorted(set(stage.stage_bindings) | {(k, v) for k, v in base.bindings if k in rel})
        )
        return replace(base, layouts=rel_layouts, bindings=rel_bindings)

    def _record_dep_reasons(self, deps: CompilerDepsKey) -> List[str]:
        reasons: List[str] = []
        if self._last_deps is not None:
            changed = self._last_deps.diff_fields(deps)
            if changed:
                reasons.append(f"deps_changed:{','.join(changed)}")
        self._last_deps = deps
        return reasons

    # --- 4a. Incremental Type & Shape Checking ---

    def incremental_typecheck(
        self,
        prog: Union[str, ast.BeanProgram],
        deps: Optional[CompilerDepsKey] = None,
    ) -> IncrementalTypecheckResult:
        t0 = time.perf_counter()
        p = ast.parse_bean_source(prog) if isinstance(prog, str) else prog
        dkey = deps or CompilerDepsKey()
        reasons = self._record_dep_reasons(dkey)
        stages = extract_stage_subgraphs(p)

        typed_stages: List[TypedProgram] = []
        hit_idx: List[int] = []
        miss_idx: List[int] = []

        for st in stages:
            sd = self._stage_deps(dkey, st)
            ckey = _sha256_json({"kind": "tc", "stage": st.content_hash, "deps": sd.deps_hash})
            cached = self._lru_get(self._tc_cache, ckey)
            if cached is not None:
                typed_stages.append(cached)
                hit_idx.append(st.stage_index)
            else:
                tp_s = typecheck_program(st.sub_program)
                self._lru_put(self._tc_cache, ckey, tp_s)
                typed_stages.append(tp_s)
                miss_idx.append(st.stage_index)

        full_tp = _merge_typed_stages(p, typed_stages)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rep = InvalidationReport(
            stage_count=len(stages),
            cache_hits=len(hit_idx),
            cache_misses=len(miss_idx),
            hit_stages=tuple(hit_idx),
            recomputed_stages=tuple(miss_idx),
            invalidation_reasons=tuple(reasons),
            elapsed_ms=elapsed_ms,
        )
        return IncrementalTypecheckResult(
            typed_stages=tuple(typed_stages),
            full_typed_program=full_tp,
            report=rep,
        )

    # --- 4b. Partial Lowering & CUDA Codegen ---

    def incremental_compile(
        self,
        prog: Union[str, ast.BeanProgram],
        deps: Optional[CompilerDepsKey] = None,
        *,
        schedule_vec_by_stage: Optional[Mapping[int, List[int]]] = None,
    ) -> IncrementalCompileResult:
        t0 = time.perf_counter()
        p = ast.parse_bean_source(prog) if isinstance(prog, str) else prog
        dkey = deps or CompilerDepsKey()
        reasons = self._record_dep_reasons(dkey)
        stages = extract_stage_subgraphs(p)

        artifacts: List[CompiledStageArtifact] = []
        hit_idx: List[int] = []
        miss_idx: List[int] = []
        dirty_disk = False

        for st in stages:
            svec = (schedule_vec_by_stage or {}).get(st.stage_index)
            sd = self._stage_deps(dkey, st)
            if svec is not None:
                sd = replace(sd, schedule_sig=f"{sd.schedule_sig}:svec={svec}")
            ckey = _sha256_json({"kind": "compile", "stage": st.content_hash, "deps": sd.deps_hash})
            raw_cached = self._lru_get(self._compile_cache, ckey)
            cached = _validate_compile_cache_record(raw_cached, ckey) if raw_cached is not None else None
            if raw_cached is not None and cached is None:
                self._compile_cache.pop(ckey, None)
                reasons.append(f"compile_cache_rejected:stage_{st.stage_index}")

            if cached is not None:
                hit_idx.append(st.stage_index)
                artifacts.append(
                    CompiledStageArtifact(
                        stage_index=st.stage_index,
                        stage_name=st.stage_name,
                        cache_key=ckey,
                        cuda_source=cached["cuda_source"],
                        kernel_name=cached["kernel_name"],
                        block_dims=tuple(cached["block_dims"]),
                        dynamic_smem_bytes=int(cached["dynamic_smem_bytes"]),
                        from_cache=True,
                    )
                )
            else:
                tp_s = typecheck_program(st.sub_program)
                target_backend = "cuda" if sd.target.startswith("cuda") else sd.target
                sc = derive_schedule_schema(tp_s, target_backend)
                sched = sc.unpack(svec if svec is not None else sc.default_vector())
                km: KernelModule = lower_typed_program(tp_s, target_backend, sched, [])
                kname = f"bean_stage_{st.content_hash[:12]}"
                cuda_src = emit_cuda(km, kname)
                rec: Dict[str, Any] = {
                    "schema": CACHE_SCHEMA_VERSION,
                    "cache_key": ckey,
                    "cuda_source": cuda_src,
                    "kernel_name": kname,
                    "block_dims": [int(x) for x in km.launch.block_dims],
                    "dynamic_smem_bytes": int(km.launch.dynamic_smem_bytes),
                }
                rec["record_sha256"] = _sha256_json(rec)
                self._lru_put(self._compile_cache, ckey, rec)
                dirty_disk = True
                miss_idx.append(st.stage_index)
                artifacts.append(
                    CompiledStageArtifact(
                        stage_index=st.stage_index,
                        stage_name=st.stage_name,
                        cache_key=ckey,
                        cuda_source=cuda_src,
                        kernel_name=kname,
                        block_dims=tuple(km.launch.block_dims),
                        dynamic_smem_bytes=int(km.launch.dynamic_smem_bytes),
                        from_cache=False,
                    )
                )

        if dirty_disk:
            self._save_disk_cache("compile", self._compile_cache)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rep = InvalidationReport(
            stage_count=len(stages),
            cache_hits=len(hit_idx),
            cache_misses=len(miss_idx),
            hit_stages=tuple(hit_idx),
            recomputed_stages=tuple(miss_idx),
            invalidation_reasons=tuple(reasons),
            elapsed_ms=elapsed_ms,
        )
        return IncrementalCompileResult(artifacts=tuple(artifacts), report=rep)

    # --- 4c. Sound Compositional Incremental Lean 4 Verification (P0-1 + P0-2) ---

    def incremental_verify_equivalence(
        self,
        reference: Union[str, ast.BeanProgram],
        candidate: Union[str, ast.BeanProgram],
        deps: Optional[CompilerDepsKey] = None,
        *,
        arithmetic_model: Union[eq.ArithmeticModel, str] = eq.ArithmeticModel.REAL_ALGEBRAIC,
        assumptions: Optional[eq.EquivalenceAssumptions] = None,
        lean_dir: Optional[Union[str, Path]] = None,
        max_workers: int = 4,
        verify_evidence_mode: str = "authoritative",
        fallback_whole_program: bool = True,
    ) -> IncrementalVerifyResult:
        """Stage-wise incremental Lean-4-checked equivalence verification with explicit
        separation of trust boundaries:

        `verify_evidence_mode`:
          - `'authoritative'` (default): in-process stages verified by Lean 4 in THIS live
            process reuse in O(1) (`authoritative=True`); ANY entry loaded from persistent
            disk is independently replayed in Lean 4 (`verify_equivalence_certificate`,
            skipping proof search while never trusting disk verdicts or unkeyed hashes).
          - `'lean_recheck'`: zero cache trust — independently replays EVERY cached stage
            certificate in Lean 4 (`authoritative=True`).
          - `'trusted_local_cache'` (alias `'revalidate_binding'`): opt-in fast local
            performance cache requiring a valid keyed HMAC-SHA256 under the local workspace
            secret key (rejects unkeyed SHA-256 forgeries and foreign caches); marks disk
            hits explicitly as `authoritative=False, trust_boundary='trusted_local_hmac_cache'`.
        """
        if verify_evidence_mode not in ("authoritative", "lean_recheck", "trusted_local_cache", "revalidate_binding"):
            raise ValueError(f"Unsupported verify_evidence_mode: {verify_evidence_mode!r}")

        t0 = time.perf_counter()
        ref_prog = ast.parse_bean_source(reference) if isinstance(reference, str) else reference
        cand_prog = ast.parse_bean_source(candidate) if isinstance(candidate, str) else candidate
        am = eq.ArithmeticModel(arithmetic_model) if isinstance(arithmetic_model, str) else arithmetic_model
        assump = assumptions if assumptions is not None else eq._default_assumptions_for_model(am)
        base_deps = deps or CompilerDepsKey(arithmetic_model=am.value)
        lean_env_fp = compute_lean_env_fingerprint(lean_dir)

        eff_deps = replace(
            base_deps,
            arithmetic_model=am.value,
            assumptions=tuple(sorted(set(base_deps.assumptions) | {
                f"eq_assumptions={json.dumps(assump.to_dict(), sort_keys=True)}",
                f"lean_env_fp={lean_env_fp}",
            })),
        )
        reasons = self._record_dep_reasons(eff_deps)

        ref_stages = extract_stage_subgraphs(ref_prog)
        cand_stages = extract_stage_subgraphs(cand_prog)

        # P0-2: Validate whole-program proof composition preconditions FIRST!
        comp = validate_whole_program_composition(ref_prog, cand_prog, ref_stages, cand_stages, eff_deps)
        if not comp.composable:
            reasons.extend(f"composition_blocked:{v}" for v in comp.violations)
            if fallback_whole_program:
                whole_res = eq.prove_equivalence(
                    ref_prog, cand_prog, arithmetic_model=am, assumptions=assump, lean_dir=lean_dir
                )
                cert_sha = whole_res.certificate.certificate_sha256 if whole_res.certificate is not None else ""
                ev = StageEquivEvidence(
                    stage_index=0,
                    ok=whole_res.ok,
                    status=whole_res.status.value,
                    cert_sha256=cert_sha,
                    axioms=tuple(whole_res.axioms),
                    from_cache=False,
                    error=whole_res.error,
                    trust_boundary="lean_machine_checked" if whole_res.ok else "rejected",
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return IncrementalVerifyResult(
                    ok=whole_res.ok,
                    stage_evidence=(ev,),
                    report=InvalidationReport(
                        stage_count=max(len(ref_stages), len(cand_stages), 1),
                        cache_hits=0,
                        cache_misses=max(len(ref_stages), len(cand_stages), 1),
                        hit_stages=(),
                        recomputed_stages=tuple(range(max(len(ref_stages), len(cand_stages), 1))),
                        invalidation_reasons=tuple(reasons),
                        elapsed_ms=elapsed_ms,
                    ),
                    status=whole_res.status.value,
                    composition=comp,
                    used_whole_program_fallback=True,
                )
            else:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return IncrementalVerifyResult(
                    ok=False,
                    stage_evidence=(),
                    report=InvalidationReport(
                        stage_count=max(len(ref_stages), len(cand_stages)),
                        cache_hits=0,
                        cache_misses=max(len(ref_stages), len(cand_stages)),
                        hit_stages=(),
                        recomputed_stages=tuple(range(max(len(ref_stages), len(cand_stages)))),
                        invalidation_reasons=tuple(reasons),
                        elapsed_ms=elapsed_ms,
                    ),
                    status=eq.EquivalenceStatus.UNKNOWN.value,
                    composition=comp,
                    used_whole_program_fallback=False,
                )

        results: Dict[int, StageEquivEvidence] = {}
        hit_idx: List[int] = []
        miss_jobs: List[Tuple[int, str, StageSubgraph, StageSubgraph]] = []

        for rs, cs in zip(ref_stages, cand_stages):
            sd_r = self._stage_deps(eff_deps, rs)
            sd_c = self._stage_deps(eff_deps, cs)
            ckey = _sha256_json({
                "kind": "verify_equiv_v2",
                "ref_stage": rs.content_hash,
                "cand_stage": cs.content_hash,
                "ref_deps": sd_r.deps_hash,
                "cand_deps": sd_c.deps_hash,
                "lean_env_fp": lean_env_fp,
            })
            raw_cached = self._lru_get(self._verify_cache, ckey)
            if raw_cached is not None:
                valid_ev, rej_reason = _validate_verify_cache_record(
                    raw_cached,
                    expected_cache_key=ckey,
                    expected_lean_env_fp=lean_env_fp,
                    ref_stage=rs,
                    cand_stage=cs,
                    arithmetic_model=am,
                    assumptions=assump,
                    verify_evidence_mode=verify_evidence_mode,
                    in_process_verified=(ckey in self._in_process_verified_keys),
                    hmac_key=self._hmac_key,
                    lean_dir=lean_dir,
                )
                if valid_ev is not None:
                    if valid_ev.authoritative:
                        self._in_process_verified_keys.add(ckey)
                    hit_idx.append(rs.stage_index)
                    results[rs.stage_index] = valid_ev
                    continue
                # Cache entry failed strict validation -> evict & recompute!
                self._verify_cache.pop(ckey, None)
                self._in_process_verified_keys.discard(ckey)
                msg = f"cache_rejected:stage_{rs.stage_index}:{rej_reason}"
                reasons.append(msg)
                self.rejected_cache_entries.append(msg)

            miss_jobs.append((rs.stage_index, ckey, rs, cs))

        def _verify_one(
            job: Tuple[int, str, StageSubgraph, StageSubgraph]
        ) -> Tuple[int, str, StageEquivEvidence, Optional[Dict[str, Any]]]:
            idx, ckey, rs, cs = job
            eq_res = eq.prove_equivalence(
                rs.sub_program,
                cs.sub_program,
                arithmetic_model=am,
                assumptions=assump,
                lean_dir=lean_dir,
            )
            cert_sha = eq_res.certificate.certificate_sha256 if eq_res.certificate is not None else ""
            ev = StageEquivEvidence(
                stage_index=idx,
                ok=eq_res.ok,
                status=eq_res.status.value,
                cert_sha256=cert_sha,
                axioms=tuple(eq_res.axioms),
                from_cache=False,
                error=eq_res.error,
                trust_boundary="lean_machine_checked" if eq_res.ok else "rejected",
                authoritative=bool(eq_res.ok),
            )
            # ONLY persist authenticated positive Lean-verified certificates!
            rec: Optional[Dict[str, Any]] = None
            if eq_res.ok and eq_res.certificate is not None:
                rec = _make_verify_cache_record(
                    cache_key=ckey,
                    lean_env_fingerprint=lean_env_fp,
                    cert=eq_res.certificate,
                    hmac_key=self._hmac_key,
                )
            return idx, ckey, ev, rec

        dirty_disk = False
        if len(miss_jobs) == 1:
            idx, ckey, ev, rec = _verify_one(miss_jobs[0])
            results[idx] = ev
            if rec is not None:
                self._lru_put(self._verify_cache, ckey, rec)
                self._in_process_verified_keys.add(ckey)
                dirty_disk = True
        elif len(miss_jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(miss_jobs))) as pool:
                for idx, ckey, ev, rec in pool.map(_verify_one, miss_jobs):
                    results[idx] = ev
                    if rec is not None:
                        self._lru_put(self._verify_cache, ckey, rec)
                        self._in_process_verified_keys.add(ckey)
                        dirty_disk = True

        if dirty_disk:
            self._save_disk_cache("verify", self._verify_cache)

        ordered = tuple(results[i] for i in range(len(ref_stages)))
        all_ok = all(ev.ok for ev in ordered)
        all_auth = all(ev.authoritative for ev in ordered) if ordered else False
        overall_status = eq.EquivalenceStatus.PROVED.value if all_ok else (
            next((ev.status for ev in ordered if not ev.ok), eq.EquivalenceStatus.UNKNOWN.value)
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rep = InvalidationReport(
            stage_count=len(ref_stages),
            cache_hits=len(hit_idx),
            cache_misses=len(miss_jobs),
            hit_stages=tuple(sorted(hit_idx)),
            recomputed_stages=tuple(sorted(j[0] for j in miss_jobs)),
            invalidation_reasons=tuple(reasons),
            elapsed_ms=elapsed_ms,
        )
        return IncrementalVerifyResult(
            ok=all_ok,
            stage_evidence=ordered,
            report=rep,
            status=overall_status,
            composition=comp,
            used_whole_program_fallback=False,
            authoritative=all_auth,
        )


def _merge_typed_stages(full_prog: ast.BeanProgram, typed_stages: Sequence[TypedProgram]) -> TypedProgram:
    """Assemble a full `TypedProgram` by merging cached per-stage typing maps."""
    dims = set()
    contracts: Dict[str, Any] = {}
    monoids: Dict[str, Any] = {}
    input_map = {p.name: p for p in full_prog.inputs}
    output_map = {p.name: p for p in full_prog.outputs}
    state_map = {p.name: p for p in full_prog.states}
    oracle_map = {o.name: o for o in full_prog.oracles}
    for p in list(full_prog.inputs) + list(full_prog.states) + list(full_prog.outputs):
        for s in p.shape:
            if isinstance(s, str) and not s.isdigit():
                dims.add(s)
    for ts in typed_stages:
        dims.update(ts.dims)
        contracts.update(ts.contracts)
        monoids.update(ts.monoids)
    return TypedProgram(
        program=full_prog,
        input_map=input_map,
        output_map=output_map,
        dims=dims,
        contracts=contracts,
        monoids=monoids,
        state_map=state_map,
        oracle_map=oracle_map,
        assumptions=tuple(full_prog.assumptions),
    )


__all__ = [
    "COMPILER_SEMANTICS_VERSION",
    "VERIFIER_SEMANTICS_VERSION",
    "CACHE_SCHEMA_VERSION",
    "compute_lean_env_fingerprint",
    "CompilerDepsKey",
    "StageSubgraph",
    "extract_stage_subgraphs",
    "CompositionCertificate",
    "validate_whole_program_composition",
    "InvalidationReport",
    "IncrementalTypecheckResult",
    "CompiledStageArtifact",
    "IncrementalCompileResult",
    "StageEquivEvidence",
    "IncrementalVerifyResult",
    "verify_external_evidence",
    "IncrementalEngine",
]
