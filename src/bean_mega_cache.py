"""Bean v0.4 Content-Addressed Incremental Compilation & Proof Cache (`bean_mega_cache.py`).

Reuses unchanged per-tile Lean 4 certificates and compiled CUDA device-tile
artefacts across megakernel schedule/graph mutations while preserving full
soundness:
  - Transitive dependency hashing covers `.bean`/`.gbean` spec bytes,
    `dtype_map`, schedule vector, `MegaEnvelope`, hardware contract, FP
    contract, toolchain versions (`nvcc`, `lean`), and compiler/verifier
    source hashes.
  - Every cache entry stores a SHA-256 integrity digest verified on load;
    any tampered or stale entry is rejected and recomputed.
  - Mandatory final linked-kernel composition & resource check: even with
    100% tile cache hits, the complete megakernel composition proof and
    linked resource envelope are verified against the exact emitted artefact.
  - Reports hit rates, compile latency, proof latency, and candidate throughput.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


CACHE_SCHEMA_VERSION: int = 2
_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_DEP_FILES: Tuple[str, ...] = (
    "src/bean_emit.py",
    "src/bean_lower.py",
    "src/bean_sched.py",
    "src/bean_sched_ir.py",
    "src/bean_verify_strict.py",
    "src/bean_mega_ir.py",
    "src/bean_mega_emit.py",
    "src/bean_mega_verify.py",
    "src/bean_mega_genome.py",
    "src/bean_mega_splitk.py",
    "src/bean_p4_attn_opt.py",
    "src/bean_fp8_tc.py",
    "src/bean_fp4.py",
    "src/bean_multigpu.py",
    "lean/Bean/Verified/MegaSound.lean",
    "lean/Bean/Verified/KernelValidator.lean",
    "lean/Bean/Verified/TargetValidator.lean",
)

VERIFICATION_MODE_STRICT: str = "strict_v1"
VERIFICATION_MODE_UNVERIFIED: str = "unverified"


def _canonicalize_v04_params(
    *,
    dims: Optional[Dict[str, Any]] = None,
    dtype_map: Optional[Dict[str, str]] = None,
    hw_contract: Optional[Dict[str, Any]] = None,
    target_arch: Optional[str] = None,
    split_k_mode: Optional[str] = None,
    split_k_factors: Optional[Dict[str, int]] = None,
    smem_handoff_policy: Optional[str] = None,
    two_phase_causal: Optional[bool] = None,
    pair_bias_smem: Optional[bool] = None,
    pair_bias_stages: Optional[int] = None,
    fp8_contract: Optional[Dict[str, Any]] = None,
    fp8_scale_granularity: Optional[str] = None,
    fp8_epilogue_mode: Optional[str] = None,
    hopper_blackwell_isa: Optional[Dict[str, Any]] = None,
    multigpu_config: Optional[Dict[str, Any]] = None,
    verification_mode: Optional[str] = None,
    extra_v04: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a canonical deterministic dict binding all Bean v0.4 compilation parameters."""
    out: Dict[str, Any] = {}
    if dims is not None:
        out["dims"] = {str(k): int(v) for k, v in sorted(dims.items())}
    if dtype_map is not None:
        out["dtype_map"] = {str(k): str(v) for k, v in sorted(dtype_map.items())}
    if hw_contract is not None:
        out["hw_contract"] = dict(sorted(hw_contract.items()))
    if target_arch is not None:
        out["target_arch"] = str(target_arch)
    if split_k_mode is not None:
        out["split_k_mode"] = str(split_k_mode)
    if split_k_factors is not None:
        out["split_k_factors"] = {str(k): int(v) for k, v in sorted(split_k_factors.items())}
    if smem_handoff_policy is not None:
        out["smem_handoff_policy"] = str(smem_handoff_policy)
    if two_phase_causal is not None:
        out["two_phase_causal"] = bool(two_phase_causal)
    if pair_bias_smem is not None:
        out["pair_bias_smem"] = bool(pair_bias_smem)
    if pair_bias_stages is not None:
        out["pair_bias_stages"] = int(pair_bias_stages)
    if fp8_contract is not None:
        out["fp8_contract"] = dict(sorted(fp8_contract.items()))
    if fp8_scale_granularity is not None:
        out["fp8_scale_granularity"] = str(fp8_scale_granularity)
    if fp8_epilogue_mode is not None:
        out["fp8_epilogue_mode"] = str(fp8_epilogue_mode)
    if hopper_blackwell_isa is not None:
        out["hopper_blackwell_isa"] = dict(sorted(hopper_blackwell_isa.items()))
    if multigpu_config is not None:
        out["multigpu_config"] = dict(sorted(multigpu_config.items()))
    if verification_mode is not None:
        out["verification_mode"] = str(verification_mode)
    if extra_v04:
        out["extra_v04"] = dict(sorted(extra_v04.items()))
    return out


def compute_mega_cache_key(
    *,
    graph_fingerprint: str,
    dims: Dict[str, Any],
    dtype_map: Optional[Dict[str, str]] = None,
    envelope_dict: Optional[Dict[str, Any]] = None,
    hw_contract: Optional[Dict[str, Any]] = None,
    target_arch: str = "",
    split_k_mode: str = "workspace",
    split_k_factors: Optional[Dict[str, int]] = None,
    smem_handoff_policy: str = "auto",
    two_phase_causal: bool = False,
    pair_bias_smem: bool = False,
    pair_bias_stages: int = 1,
    fp8_contract: Optional[Dict[str, Any]] = None,
    fp8_scale_granularity: str = "tensor",
    fp8_epilogue_mode: str = "f32",
    hopper_blackwell_isa: Optional[Dict[str, Any]] = None,
    multigpu_config: Optional[Dict[str, Any]] = None,
    emitted_cuda: str = "",
    verification_mode: str = VERIFICATION_MODE_UNVERIFIED,
    compiler_fp: Optional[str] = None,
    tile_keys: Optional[Dict[str, str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Compute a cryptographic SHA-256 cache key binding ALL Bean v0.4 parameters,
    exact emitted CUDA source hash, hardware contract, and verification mode.
    """
    payload: Dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "compiler_fp": compiler_fp if compiler_fp is not None else compute_compiler_fingerprint(),
        "graph_fingerprint": str(graph_fingerprint),
        "dims": {str(k): int(v) for k, v in sorted((dims or {}).items())},
        "dtype_map": {str(k): str(v) for k, v in sorted((dtype_map or {}).items())},
        "envelope": envelope_dict,
        "hw_contract": dict(sorted((hw_contract or {}).items())),
        "target_arch": str(target_arch),
        "split_k_mode": str(split_k_mode),
        "split_k_factors": {str(k): int(v) for k, v in sorted((split_k_factors or {}).items())},
        "smem_handoff_policy": str(smem_handoff_policy),
        "two_phase_causal": bool(two_phase_causal),
        "pair_bias_smem": bool(pair_bias_smem),
        "pair_bias_stages": int(pair_bias_stages),
        "fp8_contract": dict(sorted((fp8_contract or {}).items())),
        "fp8_scale_granularity": str(fp8_scale_granularity),
        "fp8_epilogue_mode": str(fp8_epilogue_mode),
        "hopper_blackwell_isa": dict(sorted((hopper_blackwell_isa or {}).items())),
        "multigpu_config": dict(sorted((multigpu_config or {}).items())),
        "emitted_cuda_sha256": _sha256_str(emitted_cuda),
        "verification_mode": str(verification_mode),
        "tile_keys": dict(sorted((tile_keys or {}).items())),
    }
    if extra:
        payload["extra"] = dict(sorted(extra.items()))
    return _sha256_str(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_str(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _tool_version_string(cmd: Sequence[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        out = (r.stdout or r.stderr or "").strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "unavailable"


def compute_compiler_fingerprint(extra_files: Sequence[str] = ()) -> str:
    """Hash relevant compiler & Lean verifier sources + toolchain versions."""
    h = hashlib.sha256()
    h.update(f"schema:{CACHE_SCHEMA_VERSION}\n".encode("utf-8"))
    for rel in list(_COMPILER_DEP_FILES) + list(extra_files):
        p = _REPO_ROOT / rel
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(b":")
            h.update(_sha256_bytes(p.read_bytes()).encode("utf-8"))
            h.update(b"\n")
    h.update(f"nvcc:{_tool_version_string(['nvcc', '--version'])}\n".encode("utf-8"))
    h.update(f"lean:{_tool_version_string(['lean', '--version'])}\n".encode("utf-8"))
    return h.hexdigest()[:24]


@dataclass
class TileCacheEntry:
    cache_key: str
    op_name: str
    spec_hash: str
    kir_fingerprint: str
    tile_cu_source: str
    tile_cu_sha256: str
    tile_contract: Dict[str, Any]
    strict_verified: bool
    strict_cert_hash: str
    compile_ms: float
    verify_ms: float
    compiler_fp: str
    verification_mode: str = VERIFICATION_MODE_UNVERIFIED
    v04_params: Dict[str, Any] = field(default_factory=dict)
    entry_sha256: str = ""

    def compute_integrity_hash(self) -> str:
        payload = {
            "cache_key": self.cache_key,
            "op_name": self.op_name,
            "spec_hash": self.spec_hash,
            "kir_fingerprint": self.kir_fingerprint,
            "tile_cu_sha256": _sha256_str(self.tile_cu_source),
            "tile_contract": self.tile_contract,
            "strict_verified": self.strict_verified,
            "strict_cert_hash": self.strict_cert_hash,
            "verification_mode": self.verification_mode,
            "v04_params": self.v04_params,
            "compiler_fp": self.compiler_fp,
        }
        return _sha256_str(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    def verify_integrity(self) -> bool:
        if _sha256_str(self.tile_cu_source) != self.tile_cu_sha256:
            return False
        if self.strict_verified and (not self.strict_cert_hash.strip() or self.verification_mode != VERIFICATION_MODE_STRICT):
            return False
        return self.entry_sha256 == self.compute_integrity_hash()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": self.cache_key,
            "op_name": self.op_name,
            "spec_hash": self.spec_hash,
            "kir_fingerprint": self.kir_fingerprint,
            "tile_cu_source": self.tile_cu_source,
            "tile_cu_sha256": self.tile_cu_sha256,
            "tile_contract": self.tile_contract,
            "strict_verified": self.strict_verified,
            "strict_cert_hash": self.strict_cert_hash,
            "verification_mode": self.verification_mode,
            "v04_params": self.v04_params,
            "compile_ms": self.compile_ms,
            "verify_ms": self.verify_ms,
            "compiler_fp": self.compiler_fp,
            "entry_sha256": self.entry_sha256,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Optional["TileCacheEntry"]:
        if int(d.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
            return None
        try:
            strict_v = bool(d["strict_verified"])
            v_mode = str(d.get("verification_mode", VERIFICATION_MODE_STRICT if strict_v else VERIFICATION_MODE_UNVERIFIED))
            entry = cls(
                cache_key=str(d["cache_key"]),
                op_name=str(d["op_name"]),
                spec_hash=str(d["spec_hash"]),
                kir_fingerprint=str(d["kir_fingerprint"]),
                tile_cu_source=str(d["tile_cu_source"]),
                tile_cu_sha256=str(d["tile_cu_sha256"]),
                tile_contract=dict(d["tile_contract"]),
                strict_verified=strict_v,
                strict_cert_hash=str(d["strict_cert_hash"]),
                compile_ms=float(d["compile_ms"]),
                verify_ms=float(d["verify_ms"]),
                compiler_fp=str(d["compiler_fp"]),
                verification_mode=v_mode,
                v04_params=dict(d.get("v04_params", {})),
                entry_sha256=str(d.get("entry_sha256", "")),
            )
        except Exception:
            return None
        if not entry.verify_integrity():
            return None
        return entry


@dataclass
class CompositionCacheEntry:
    cache_key: str
    graph_fingerprint: str
    tile_keys: Dict[str, str]
    mega_cu_sha256: str
    composition_verified: bool
    composition_cert_hash: str
    envelope_report: Dict[str, Any]
    verify_ms: float
    compiler_fp: str
    strict_verified: bool = False
    verification_mode: str = VERIFICATION_MODE_UNVERIFIED
    v04_params: Dict[str, Any] = field(default_factory=dict)
    entry_sha256: str = ""

    def compute_integrity_hash(self) -> str:
        payload = {
            "cache_key": self.cache_key,
            "graph_fingerprint": self.graph_fingerprint,
            "tile_keys": dict(sorted(self.tile_keys.items())),
            "mega_cu_sha256": self.mega_cu_sha256,
            "composition_verified": self.composition_verified,
            "composition_cert_hash": self.composition_cert_hash,
            "strict_verified": self.strict_verified,
            "verification_mode": self.verification_mode,
            "v04_params": self.v04_params,
            "envelope_report": self.envelope_report,
            "compiler_fp": self.compiler_fp,
        }
        return _sha256_str(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    def verify_integrity(self) -> bool:
        if self.strict_verified and (
            not self.composition_verified
            or not self.composition_cert_hash.strip()
            or self.verification_mode != VERIFICATION_MODE_STRICT
        ):
            return False
        return self.entry_sha256 == self.compute_integrity_hash()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": self.cache_key,
            "graph_fingerprint": self.graph_fingerprint,
            "tile_keys": dict(sorted(self.tile_keys.items())),
            "mega_cu_sha256": self.mega_cu_sha256,
            "composition_verified": self.composition_verified,
            "composition_cert_hash": self.composition_cert_hash,
            "strict_verified": self.strict_verified,
            "verification_mode": self.verification_mode,
            "v04_params": self.v04_params,
            "envelope_report": self.envelope_report,
            "verify_ms": self.verify_ms,
            "compiler_fp": self.compiler_fp,
            "entry_sha256": self.entry_sha256,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Optional["CompositionCacheEntry"]:
        if int(d.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
            return None
        try:
            strict_v = bool(d.get("strict_verified", False))
            v_mode = str(d.get("verification_mode", VERIFICATION_MODE_STRICT if strict_v else VERIFICATION_MODE_UNVERIFIED))
            entry = cls(
                cache_key=str(d["cache_key"]),
                graph_fingerprint=str(d["graph_fingerprint"]),
                tile_keys=dict(d["tile_keys"]),
                mega_cu_sha256=str(d["mega_cu_sha256"]),
                composition_verified=bool(d["composition_verified"]),
                composition_cert_hash=str(d["composition_cert_hash"]),
                envelope_report=dict(d["envelope_report"]),
                verify_ms=float(d["verify_ms"]),
                compiler_fp=str(d["compiler_fp"]),
                strict_verified=strict_v,
                verification_mode=v_mode,
                v04_params=dict(d.get("v04_params", {})),
                entry_sha256=str(d.get("entry_sha256", "")),
            )
        except Exception:
            return None
        if not entry.verify_integrity():
            return None
        return entry


@dataclass
class CacheMetrics:
    tile_hits: int = 0
    tile_misses: int = 0
    tile_corrupt_rejections: int = 0
    comp_hits: int = 0
    comp_misses: int = 0
    comp_corrupt_rejections: int = 0
    strict_policy_rejections: int = 0
    total_compile_ms: float = 0.0
    total_verify_ms: float = 0.0
    saved_compile_ms: float = 0.0
    saved_verify_ms: float = 0.0
    candidates_evaluated: int = 0

    @property
    def tile_hit_rate(self) -> float:
        tot = self.tile_hits + self.tile_misses
        return (self.tile_hits / float(tot)) if tot > 0 else 0.0

    @property
    def comp_hit_rate(self) -> float:
        tot = self.comp_hits + self.comp_misses
        return (self.comp_hits / float(tot)) if tot > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tile_hits": self.tile_hits,
            "tile_misses": self.tile_misses,
            "tile_hit_rate": round(self.tile_hit_rate, 6),
            "tile_corrupt_rejections": self.tile_corrupt_rejections,
            "comp_hits": self.comp_hits,
            "comp_misses": self.comp_misses,
            "comp_hit_rate": round(self.comp_hit_rate, 6),
            "comp_corrupt_rejections": self.comp_corrupt_rejections,
            "strict_policy_rejections": self.strict_policy_rejections,
            "total_compile_ms": round(self.total_compile_ms, 3),
            "total_verify_ms": round(self.total_verify_ms, 3),
            "saved_compile_ms": round(self.saved_compile_ms, 3),
            "saved_verify_ms": round(self.saved_verify_ms, 3),
            "candidates_evaluated": self.candidates_evaluated,
        }


class MegaArtifactCache:
    """Content-addressed disk + memory cache for device tiles and megakernel proofs."""

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        *,
        compiler_fingerprint: Optional[str] = None,
    ) -> None:
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            (self.cache_dir / "tiles").mkdir(parents=True, exist_ok=True)
            (self.cache_dir / "compositions").mkdir(parents=True, exist_ok=True)
        self.compiler_fp: str = compiler_fingerprint or compute_compiler_fingerprint()
        self._mem_tiles: Dict[str, TileCacheEntry] = {}
        self._mem_comps: Dict[str, CompositionCacheEntry] = {}
        self.metrics = CacheMetrics()

    def compute_tile_key(
        self,
        *,
        op_name: str,
        bean_source: str,
        dtype_map: Dict[str, str],
        sched_q: Optional[Sequence[int]],
        sched_overrides: Dict[str, Any],
        envelope_dict: Optional[Dict[str, Any]],
        hw_contract: Dict[str, Any],
        fp_contract: str,
        inline_policy: str,
        require_strict: bool,
        dims: Optional[Dict[str, Any]] = None,
        target_arch: Optional[str] = None,
        split_k_mode: Optional[str] = None,
        smem_handoff_policy: Optional[str] = None,
        two_phase_causal: Optional[bool] = None,
        pair_bias_smem: Optional[bool] = None,
        pair_bias_stages: Optional[int] = None,
        fp8_contract: Optional[Dict[str, Any]] = None,
        fp8_scale_granularity: Optional[str] = None,
        fp8_epilogue_mode: Optional[str] = None,
        hopper_blackwell_isa: Optional[Dict[str, Any]] = None,
        multigpu_config: Optional[Dict[str, Any]] = None,
        verification_mode: Optional[str] = None,
        extra_v04: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        """Return `(cache_key, spec_hash)` incorporating all transitive & v0.4 dependencies."""
        spec_hash = _sha256_str(bean_source)[:24]
        eff_vmode = (
            verification_mode
            if verification_mode is not None
            else (VERIFICATION_MODE_STRICT if require_strict else VERIFICATION_MODE_UNVERIFIED)
        )
        v04_bound = _canonicalize_v04_params(
            dims=dims,
            target_arch=target_arch,
            split_k_mode=split_k_mode,
            smem_handoff_policy=smem_handoff_policy,
            two_phase_causal=two_phase_causal,
            pair_bias_smem=pair_bias_smem,
            pair_bias_stages=pair_bias_stages,
            fp8_contract=fp8_contract,
            fp8_scale_granularity=fp8_scale_granularity,
            fp8_epilogue_mode=fp8_epilogue_mode,
            hopper_blackwell_isa=hopper_blackwell_isa,
            multigpu_config=multigpu_config,
            verification_mode=eff_vmode,
            extra_v04=extra_v04,
        )
        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "compiler_fp": self.compiler_fp,
            "op_name": op_name,
            "spec_hash": spec_hash,
            "dtype_map": dict(sorted(dtype_map.items())),
            "sched_q": list(sched_q) if sched_q is not None else None,
            "sched_overrides": dict(sorted(sched_overrides.items())),
            "envelope": envelope_dict,
            "hw_contract": dict(sorted(hw_contract.items())),
            "fp_contract": fp_contract,
            "inline_policy": inline_policy,
            "require_strict": bool(require_strict),
            "verification_mode": eff_vmode,
            "v04_params": v04_bound,
        }
        key = _sha256_str(json.dumps(payload, sort_keys=True, separators=(",", ":")))[:32]
        return key, spec_hash

    def compute_composition_key(
        self,
        *,
        graph_fingerprint: str,
        tile_keys: Dict[str, str],
        mega_cu_source: str,
        envelope_dict: Optional[Dict[str, Any]],
        scheduling_mode: str,
        num_ctas: int,
        dims: Optional[Dict[str, Any]] = None,
        dtype_map: Optional[Dict[str, str]] = None,
        hw_contract: Optional[Dict[str, Any]] = None,
        target_arch: Optional[str] = None,
        split_k_mode: Optional[str] = None,
        split_k_factors: Optional[Dict[str, int]] = None,
        smem_handoff_policy: Optional[str] = None,
        two_phase_causal: Optional[bool] = None,
        pair_bias_smem: Optional[bool] = None,
        pair_bias_stages: Optional[int] = None,
        fp8_contract: Optional[Dict[str, Any]] = None,
        fp8_scale_granularity: Optional[str] = None,
        fp8_epilogue_mode: Optional[str] = None,
        hopper_blackwell_isa: Optional[Dict[str, Any]] = None,
        multigpu_config: Optional[Dict[str, Any]] = None,
        require_strict: bool = False,
        verification_mode: Optional[str] = None,
        extra_v04: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        """Return `(comp_key, mega_cu_sha256)` bound to the exact emitted artefact & all v0.4 parameters."""
        cu_sha = _sha256_str(mega_cu_source)
        eff_vmode = (
            verification_mode
            if verification_mode is not None
            else (VERIFICATION_MODE_STRICT if require_strict else VERIFICATION_MODE_UNVERIFIED)
        )
        v04_bound = _canonicalize_v04_params(
            dims=dims,
            dtype_map=dtype_map,
            hw_contract=hw_contract,
            target_arch=target_arch,
            split_k_mode=split_k_mode,
            split_k_factors=split_k_factors,
            smem_handoff_policy=smem_handoff_policy,
            two_phase_causal=two_phase_causal,
            pair_bias_smem=pair_bias_smem,
            pair_bias_stages=pair_bias_stages,
            fp8_contract=fp8_contract,
            fp8_scale_granularity=fp8_scale_granularity,
            fp8_epilogue_mode=fp8_epilogue_mode,
            hopper_blackwell_isa=hopper_blackwell_isa,
            multigpu_config=multigpu_config,
            verification_mode=eff_vmode,
            extra_v04=extra_v04,
        )
        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "compiler_fp": self.compiler_fp,
            "graph_fingerprint": graph_fingerprint,
            "tile_keys": dict(sorted(tile_keys.items())),
            "mega_cu_sha256": cu_sha,
            "envelope": envelope_dict,
            "scheduling_mode": scheduling_mode,
            "num_ctas": int(num_ctas),
            "require_strict": bool(require_strict),
            "verification_mode": eff_vmode,
            "v04_params": v04_bound,
        }
        key = _sha256_str(json.dumps(payload, sort_keys=True, separators=(",", ":")))[:32]
        return key, cu_sha

    def _tile_path(self, key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "tiles" / f"{key}.json"

    def _comp_path(self, key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "compositions" / f"{key}.json"

    def get_tile(
        self,
        key: str,
        *,
        require_strict: bool = False,
        expected_cu_sha256: Optional[str] = None,
    ) -> Optional[TileCacheEntry]:
        entry = self._mem_tiles.get(key)
        if entry is None:
            p = self._tile_path(key)
            if p is not None and p.is_file():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    entry = TileCacheEntry.from_dict(raw)
                except Exception:
                    entry = None
                if entry is None:
                    self.metrics.tile_corrupt_rejections += 1
                    return None
                self._mem_tiles[key] = entry
        if entry is None:
            return None
        if (
            not entry.verify_integrity()
            or entry.compiler_fp != self.compiler_fp
            or entry.cache_key != key
            or (expected_cu_sha256 is not None and entry.tile_cu_sha256 != expected_cu_sha256)
        ):
            self.metrics.tile_corrupt_rejections += 1
            self._mem_tiles.pop(key, None)
            return None
        if require_strict and (
            not entry.strict_verified
            or entry.verification_mode != VERIFICATION_MODE_STRICT
            or not entry.strict_cert_hash.strip()
        ):
            self.metrics.strict_policy_rejections += 1
            return None
        self.metrics.tile_hits += 1
        self.metrics.saved_compile_ms += entry.compile_ms
        self.metrics.saved_verify_ms += entry.verify_ms
        return entry

    def put_tile(self, entry: TileCacheEntry) -> TileCacheEntry:
        entry.tile_cu_sha256 = _sha256_str(entry.tile_cu_source)
        entry.compiler_fp = self.compiler_fp
        if entry.strict_verified and entry.strict_cert_hash.strip():
            entry.verification_mode = VERIFICATION_MODE_STRICT
        else:
            entry.strict_verified = False
            entry.verification_mode = VERIFICATION_MODE_UNVERIFIED
        entry.entry_sha256 = entry.compute_integrity_hash()
        self._mem_tiles[entry.cache_key] = entry
        p = self._tile_path(entry.cache_key)
        if p is not None:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(entry.to_dict(), sort_keys=True), encoding="utf-8")
            os.replace(tmp, p)
        return entry

    def get_or_build_tile(
        self,
        *,
        op_name: str,
        bean_source: str,
        dtype_map: Dict[str, str],
        sched_q: Optional[Sequence[int]],
        sched_overrides: Dict[str, Any],
        envelope_dict: Optional[Dict[str, Any]],
        hw_contract: Dict[str, Any],
        fp_contract: str,
        inline_policy: str,
        require_strict: bool,
        builder: Callable[[], Tuple[str, str, Dict[str, Any], bool, str, float, float]],
        dims: Optional[Dict[str, Any]] = None,
        target_arch: Optional[str] = None,
        split_k_mode: Optional[str] = None,
        smem_handoff_policy: Optional[str] = None,
        two_phase_causal: Optional[bool] = None,
        pair_bias_smem: Optional[bool] = None,
        pair_bias_stages: Optional[int] = None,
        fp8_contract: Optional[Dict[str, Any]] = None,
        fp8_scale_granularity: Optional[str] = None,
        fp8_epilogue_mode: Optional[str] = None,
        hopper_blackwell_isa: Optional[Dict[str, Any]] = None,
        multigpu_config: Optional[Dict[str, Any]] = None,
        extra_v04: Optional[Dict[str, Any]] = None,
    ) -> Tuple[TileCacheEntry, bool]:
        """Look up tile by content key; on miss, invoke `builder()` and persist."""
        eff_vmode = VERIFICATION_MODE_STRICT if require_strict else VERIFICATION_MODE_UNVERIFIED
        key, spec_hash = self.compute_tile_key(
            op_name=op_name,
            bean_source=bean_source,
            dtype_map=dtype_map,
            sched_q=sched_q,
            sched_overrides=sched_overrides,
            envelope_dict=envelope_dict,
            hw_contract=hw_contract,
            fp_contract=fp_contract,
            inline_policy=inline_policy,
            require_strict=require_strict,
            dims=dims,
            target_arch=target_arch,
            split_k_mode=split_k_mode,
            smem_handoff_policy=smem_handoff_policy,
            two_phase_causal=two_phase_causal,
            pair_bias_smem=pair_bias_smem,
            pair_bias_stages=pair_bias_stages,
            fp8_contract=fp8_contract,
            fp8_scale_granularity=fp8_scale_granularity,
            fp8_epilogue_mode=fp8_epilogue_mode,
            hopper_blackwell_isa=hopper_blackwell_isa,
            multigpu_config=multigpu_config,
            verification_mode=eff_vmode,
            extra_v04=extra_v04,
        )
        hit = self.get_tile(key, require_strict=require_strict)
        if hit is not None:
            return hit, True
        self.metrics.tile_misses += 1
        kir_fp, cu_src, contract_d, strict_ok, cert_hash, comp_ms, ver_ms = builder()
        self.metrics.total_compile_ms += comp_ms
        self.metrics.total_verify_ms += ver_ms
        is_strict_valid = bool(strict_ok and bool(str(cert_hash).strip()))
        v04_bound = _canonicalize_v04_params(
            dims=dims,
            target_arch=target_arch,
            split_k_mode=split_k_mode,
            smem_handoff_policy=smem_handoff_policy,
            two_phase_causal=two_phase_causal,
            pair_bias_smem=pair_bias_smem,
            pair_bias_stages=pair_bias_stages,
            fp8_contract=fp8_contract,
            fp8_scale_granularity=fp8_scale_granularity,
            fp8_epilogue_mode=fp8_epilogue_mode,
            hopper_blackwell_isa=hopper_blackwell_isa,
            multigpu_config=multigpu_config,
            verification_mode=(VERIFICATION_MODE_STRICT if is_strict_valid else VERIFICATION_MODE_UNVERIFIED),
            extra_v04=extra_v04,
        )
        entry = TileCacheEntry(
            cache_key=key,
            op_name=op_name,
            spec_hash=spec_hash,
            kir_fingerprint=kir_fp,
            tile_cu_source=cu_src,
            tile_cu_sha256=_sha256_str(cu_src),
            tile_contract=contract_d,
            strict_verified=is_strict_valid,
            strict_cert_hash=str(cert_hash),
            compile_ms=comp_ms,
            verify_ms=ver_ms,
            compiler_fp=self.compiler_fp,
            verification_mode=(VERIFICATION_MODE_STRICT if is_strict_valid else VERIFICATION_MODE_UNVERIFIED),
            v04_params=v04_bound,
        )
        self.put_tile(entry)
        return entry, False

    def get_composition(
        self,
        key: str,
        *,
        expected_cu_sha256: str,
        require_strict: bool = False,
    ) -> Optional[CompositionCacheEntry]:
        entry = self._mem_comps.get(key)
        if entry is None:
            p = self._comp_path(key)
            if p is not None and p.is_file():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    entry = CompositionCacheEntry.from_dict(raw)
                except Exception:
                    entry = None
                if entry is None:
                    self.metrics.comp_corrupt_rejections += 1
                    return None
                self._mem_comps[key] = entry
        if entry is None:
            return None
        if (
            not entry.verify_integrity()
            or entry.compiler_fp != self.compiler_fp
            or entry.cache_key != key
            or entry.mega_cu_sha256 != expected_cu_sha256
        ):
            self.metrics.comp_corrupt_rejections += 1
            self._mem_comps.pop(key, None)
            return None
        if require_strict and (
            not entry.strict_verified
            or not entry.composition_verified
            or entry.verification_mode != VERIFICATION_MODE_STRICT
            or not entry.composition_cert_hash.strip()
        ):
            self.metrics.strict_policy_rejections += 1
            return None
        self.metrics.comp_hits += 1
        self.metrics.saved_verify_ms += entry.verify_ms
        return entry

    def put_composition(self, entry: CompositionCacheEntry) -> CompositionCacheEntry:
        entry.compiler_fp = self.compiler_fp
        if entry.strict_verified and entry.composition_verified and entry.composition_cert_hash.strip():
            entry.verification_mode = VERIFICATION_MODE_STRICT
        else:
            entry.strict_verified = False
            entry.verification_mode = VERIFICATION_MODE_UNVERIFIED
        entry.entry_sha256 = entry.compute_integrity_hash()
        self._mem_comps[entry.cache_key] = entry
        p = self._comp_path(entry.cache_key)
        if p is not None:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(entry.to_dict(), sort_keys=True), encoding="utf-8")
            os.replace(tmp, p)
        return entry

    def verify_or_load_composition(
        self,
        *,
        graph_fingerprint: str,
        tile_keys: Dict[str, str],
        mega_cu_source: str,
        envelope_dict: Optional[Dict[str, Any]],
        scheduling_mode: str,
        num_ctas: int,
        force_recheck: bool = False,
        verifier: Callable[[], Tuple[bool, str, Dict[str, Any], float]],
        require_strict: bool = False,
        dims: Optional[Dict[str, Any]] = None,
        dtype_map: Optional[Dict[str, str]] = None,
        hw_contract: Optional[Dict[str, Any]] = None,
        target_arch: Optional[str] = None,
        split_k_mode: Optional[str] = None,
        split_k_factors: Optional[Dict[str, int]] = None,
        smem_handoff_policy: Optional[str] = None,
        two_phase_causal: Optional[bool] = None,
        pair_bias_smem: Optional[bool] = None,
        pair_bias_stages: Optional[int] = None,
        fp8_contract: Optional[Dict[str, Any]] = None,
        fp8_scale_granularity: Optional[str] = None,
        fp8_epilogue_mode: Optional[str] = None,
        hopper_blackwell_isa: Optional[Dict[str, Any]] = None,
        multigpu_config: Optional[Dict[str, Any]] = None,
        extra_v04: Optional[Dict[str, Any]] = None,
    ) -> Tuple[CompositionCacheEntry, bool]:
        """Mandatory final composition & resource check bound to the exact emitted artefact."""
        self.metrics.candidates_evaluated += 1
        eff_vmode = VERIFICATION_MODE_STRICT if require_strict else VERIFICATION_MODE_UNVERIFIED
        key, cu_sha = self.compute_composition_key(
            graph_fingerprint=graph_fingerprint,
            tile_keys=tile_keys,
            mega_cu_source=mega_cu_source,
            envelope_dict=envelope_dict,
            scheduling_mode=scheduling_mode,
            num_ctas=num_ctas,
            dims=dims,
            dtype_map=dtype_map,
            hw_contract=hw_contract,
            target_arch=target_arch,
            split_k_mode=split_k_mode,
            split_k_factors=split_k_factors,
            smem_handoff_policy=smem_handoff_policy,
            two_phase_causal=two_phase_causal,
            pair_bias_smem=pair_bias_smem,
            pair_bias_stages=pair_bias_stages,
            fp8_contract=fp8_contract,
            fp8_scale_granularity=fp8_scale_granularity,
            fp8_epilogue_mode=fp8_epilogue_mode,
            hopper_blackwell_isa=hopper_blackwell_isa,
            multigpu_config=multigpu_config,
            require_strict=require_strict,
            verification_mode=eff_vmode,
            extra_v04=extra_v04,
        )
        if not force_recheck:
            hit = self.get_composition(key, expected_cu_sha256=cu_sha, require_strict=require_strict)
            if hit is not None:
                return hit, True
        self.metrics.comp_misses += 1
        comp_ok, cert_hash, env_rep, ver_ms = verifier()
        self.metrics.total_verify_ms += ver_ms
        is_strict_valid = bool(require_strict and comp_ok and bool(str(cert_hash).strip()))
        stored_vmode = VERIFICATION_MODE_STRICT if is_strict_valid else VERIFICATION_MODE_UNVERIFIED
        v04_bound = _canonicalize_v04_params(
            dims=dims,
            dtype_map=dtype_map,
            hw_contract=hw_contract,
            target_arch=target_arch,
            split_k_mode=split_k_mode,
            split_k_factors=split_k_factors,
            smem_handoff_policy=smem_handoff_policy,
            two_phase_causal=two_phase_causal,
            pair_bias_smem=pair_bias_smem,
            pair_bias_stages=pair_bias_stages,
            fp8_contract=fp8_contract,
            fp8_scale_granularity=fp8_scale_granularity,
            fp8_epilogue_mode=fp8_epilogue_mode,
            hopper_blackwell_isa=hopper_blackwell_isa,
            multigpu_config=multigpu_config,
            verification_mode=stored_vmode,
            extra_v04=extra_v04,
        )
        entry = CompositionCacheEntry(
            cache_key=key,
            graph_fingerprint=graph_fingerprint,
            tile_keys=dict(sorted(tile_keys.items())),
            mega_cu_sha256=cu_sha,
            composition_verified=bool(comp_ok),
            composition_cert_hash=str(cert_hash),
            envelope_report=env_rep,
            verify_ms=ver_ms,
            compiler_fp=self.compiler_fp,
            strict_verified=is_strict_valid,
            verification_mode=stored_vmode,
            v04_params=v04_bound,
        )
        self.put_composition(entry)
        return entry, False


# Public alias for v0.4 evolution & compilation workflows
MegaCompileCache = MegaArtifactCache
