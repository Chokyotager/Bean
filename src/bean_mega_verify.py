"""Bean v0.4 Compositional Megakernel Lean 4 Verifier & Resource Auditor (`bean_mega_verify.py`).

Bridges `MegaGraph`, certified per-tile `TileContract`s, emitted persistent CUDA
megakernels, and post-compilation `nvcc --ptxas-options=-v` resource metrics into
machine-checked `Bean.Verified.MegaSound.validateMegaEndToEnd` proofs in Lean 4.

Key guarantees:
  - Fail-closed: any missing tile certificate, uniform-envelope mismatch,
    undrained async copy, unsafe early return, missing/duplicate task, deadlock
    cycle, missing release/acquire fence, stale counter epoch, data race,
    overlapping scratch lifetime, register spill, or tampered CUDA source causes
    rejection.
  - Zero `sorry`, zero `native_decide`, standard axioms only
    (`{propext, Classical.choice, Quot.sound}`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bean_lean_runner import run_lean
from bean_mega_ir import MegaBuffer, MegaEdge, MegaGraph, MegaNode


_REPO_ROOT = Path(__file__).resolve().parent.parent
_LEAN_DIR = _REPO_ROOT / "lean"
_ALLOWED_AXIOMS: Set[str] = {"propext", "Classical.choice", "Quot.sound"}


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _lean_str(s: str) -> str:
    esc = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{esc}"'


def _lean_bool(b: bool) -> str:
    return "true" if b else "false"


# ============================================================================
# 1. Post-Compilation `nvcc --ptxas-options=-v` Resource Inspector
# ============================================================================

@dataclass(frozen=True)
class PtxasResourceReport:
    compiled: bool
    arch: str
    kernel_name: str
    registers: int = 0
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    smem_static_bytes: int = 0
    cmem_bytes: int = 0
    raw_ptxas_log: str = ""
    error: str = ""

    @property
    def total_spill_bytes(self) -> int:
        return self.spill_stores_bytes + self.spill_loads_bytes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compiled": self.compiled,
            "arch": self.arch,
            "kernel_name": self.kernel_name,
            "registers": self.registers,
            "spill_stores_bytes": self.spill_stores_bytes,
            "spill_loads_bytes": self.spill_loads_bytes,
            "total_spill_bytes": self.total_spill_bytes,
            "smem_static_bytes": self.smem_static_bytes,
            "cmem_bytes": self.cmem_bytes,
            "error": self.error,
        }


def inspect_cuda_ptxas_resources(
    cu_src: str,
    kernel_name: str,
    *,
    arch: str = "sm_86",
    maxrregcount: Optional[int] = None,
    timeout_s: float = 60.0,
) -> PtxasResourceReport:
    """Compile `cu_src` with `nvcc --ptxas-options=-v -cubin` and parse exact PTXAS metrics."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return PtxasResourceReport(
            compiled=False, arch=arch, kernel_name=kernel_name, error="nvcc not found on PATH"
        )
    with tempfile.TemporaryDirectory(prefix="bean_ptxas_") as td:
        cu_path = Path(td) / "kernel.cu"
        cubin_path = Path(td) / "kernel.cubin"
        cu_path.write_text(cu_src, encoding="utf-8")
        cmd = [
            nvcc,
            "-std=c++17",
            "-O3",
            f"-arch={arch}",
            "-cubin",
            "--ptxas-options=-v",
        ]
        if maxrregcount is not None and maxrregcount > 0:
            cmd.append(f"-maxrregcount={int(maxrregcount)}")
        cmd.extend([str(cu_path), "-o", str(cubin_path)])
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except Exception as exc:
            return PtxasResourceReport(
                compiled=False, arch=arch, kernel_name=kernel_name, error=str(exc)
            )
        log = (pr.stderr or "") + "\n" + (pr.stdout or "")
        if pr.returncode != 0:
            return PtxasResourceReport(
                compiled=False,
                arch=arch,
                kernel_name=kernel_name,
                raw_ptxas_log=log,
                error=log.strip()[-800:],
            )

        # Parse ptxas output for the entry function matching `kernel_name` (or max across entries)
        blocks = re.split(r"ptxas info\s*:\s*Compiling entry function\s+", log)
        chosen_block = ""
        for blk in blocks[1:]:
            if f"'{kernel_name}'" in blk or kernel_name in blk.splitlines()[0]:
                chosen_block = blk
                break
        if not chosen_block and len(blocks) > 1:
            chosen_block = blocks[-1]

        regs = 0
        spill_st = 0
        spill_ld = 0
        smem_st = 0
        cmem = 0

        m_reg = re.search(r"Used\s+(\d+)\s+registers", chosen_block)
        if m_reg:
            regs = int(m_reg.group(1))
        m_sp = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", chosen_block)
        if m_sp:
            spill_st = int(m_sp.group(1))
            spill_ld = int(m_sp.group(2))
        m_sm = re.search(r"(\d+)\s+bytes\s+smem", chosen_block)
        if m_sm:
            smem_st = int(m_sm.group(1))
        m_cm = re.search(r"(\d+)\s+bytes\s+cmem\[0\]", chosen_block)
        if m_cm:
            cmem = int(m_cm.group(1))

        return PtxasResourceReport(
            compiled=True,
            arch=arch,
            kernel_name=kernel_name,
            registers=regs,
            spill_stores_bytes=spill_st,
            spill_loads_bytes=spill_ld,
            smem_static_bytes=smem_st,
            cmem_bytes=cmem,
            raw_ptxas_log=log,
        )


# ============================================================================
# 2. Structural Source Auditor for Emitted Device Tiles & Persistent Megakernel
# ============================================================================

@dataclass(frozen=True)
class EmittedMegaAudit:
    emitted_sha256: str
    has_release_fence: bool
    has_acquire_wait: bool
    has_monotonic_epoch: bool
    tile_audits: Dict[str, Dict[str, Any]]
    issues: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


def _extract_brace_body(src: str, start_idx: int) -> Optional[str]:
    """Extract balanced `{ ... }` body starting from the first `{` at or after `start_idx`."""
    brace = src.find("{", start_idx)
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[brace : i + 1]
    return None


def audit_emitted_mega_cuda(
    cu_src: str,
    expected_tile_names: Sequence[str],
    *,
    require_cross_cta_sync: bool = False,
) -> EmittedMegaAudit:
    """Independently inspect emitted CUDA megakernel source before Lean certification."""
    issues: List[str] = []
    tile_audits: Dict[str, Dict[str, Any]] = {}

    for op_name in expected_tile_names:
        fn_name = op_name if op_name.endswith("_tile") else f"{op_name}_tile"
        pat = re.compile(rf"__device__[^{{;]*\bvoid\s+{re.escape(fn_name)}\s*\(")
        m = pat.search(cu_src)
        if m is None:
            issues.append(f"Missing __device__ tile definition {fn_name}")
            tile_audits[op_name] = {
                "found": False,
                "early_returns_eliminated": False,
                "uses_async": False,
                "async_drained": False,
                "target_sha256": "",
            }
            continue
        body = _extract_brace_body(cu_src, m.end())
        if body is None:
            issues.append(f"Unbalanced braces in {fn_name}")
            continue
        # Strip inline lambdas `[&]() -> ... { ... return ...; }()` before checking raw tile returns
        body_no_lambdas = re.sub(r"\[\s*&\s*\]\s*\(\s*\)\s*->[^{]*\{[^}]*\}", "", body)
        has_raw_return = bool(re.search(r"\breturn\s*;", body_no_lambdas))
        uses_async = ("bean_cp_async_cg" in body) or ("cp.async" in body)
        async_drained = (not uses_async) or (
            "bean_cp_async_wait<0>()" in body and "__syncthreads();" in body
        )
        # Ensure tile does not bypass caller SMEM with raw static __shared__ arrays
        has_static_smem = bool(re.search(r"\b__shared__\b", body))
        if has_static_smem:
            issues.append(f"Tile {fn_name} declares raw __shared__ instead of using smem_base")
        if has_raw_return:
            issues.append(f"Tile {fn_name} contains raw early return")
        if uses_async and not async_drained:
            issues.append(f"Tile {fn_name} uses cp.async without draining wait_group<0> + __syncthreads()")

        tile_audits[op_name] = {
            "found": True,
            "early_returns_eliminated": (not has_raw_return),
            "uses_async": uses_async,
            "async_drained": async_drained,
            "uses_static_smem": has_static_smem,
            "target_sha256": _sha256_str(body),
        }

    # Check GPU-scope release/acquire sync primitives in emitted persistent kernel
    has_release_fence = (
        ("__threadfence();" in cu_src and "atomicAdd(" in cu_src)
        or ("red.release.gpu" in cu_src)
        or ("st.release.gpu" in cu_src)
    )
    has_acquire_wait = (
        ("atomicAdd(" in cu_src and ", 0)" in cu_src)
        or ("ld.acquire.gpu" in cu_src)
        or ("bean_mega_wait_counter(" in cu_src and "__threadfence();" in cu_src)
    )
    has_monotonic_epoch = (
        "bean_mega_signal_counter(" in cu_src
        or "epoch" in cu_src
        or not require_cross_cta_sync
    )
    if require_cross_cta_sync:
        if not has_release_fence:
            issues.append("Emitted megakernel lacks GPU-scope release fence (__threadfence + atomicAdd)")
        if not has_acquire_wait:
            issues.append("Emitted megakernel lacks GPU-scope acquire wait on completion counter")

    return EmittedMegaAudit(
        emitted_sha256=_sha256_str(cu_src),
        has_release_fence=has_release_fence,
        has_acquire_wait=has_acquire_wait,
        has_monotonic_epoch=has_monotonic_epoch,
        tile_audits=tile_audits,
        issues=tuple(issues),
    )


# ============================================================================
# 3. Lean 4 `Bean.Verified.MegaSound` Certificate Builder & Runner
# ============================================================================

@dataclass
class MegaVerifyResult:
    passed: bool
    lean_verified: bool
    axioms_clean: bool
    axioms: Tuple[str, ...]
    emitted_sha256: str
    graph_fingerprint: str
    cert_sha256: str
    elapsed_ms: float
    errors: List[str] = field(default_factory=list)
    lean_stdout: str = ""
    lean_stderr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "lean_verified": self.lean_verified,
            "axioms_clean": self.axioms_clean,
            "axioms": list(self.axioms),
            "emitted_sha256": self.emitted_sha256,
            "graph_fingerprint": self.graph_fingerprint,
            "cert_sha256": self.cert_sha256,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "errors": list(self.errors),
        }


def _compute_ranks_and_hb(
    num_tasks: int,
    deps: Sequence[Dict[str, Any]],
    tasks: Sequence[Dict[str, Any]],
    scheduling_mode: str,
) -> Tuple[List[int], List[Tuple[int, int]], bool]:
    """Compute topological rank witness over `(deps ∪ static_worker_order)` and transitive HB pairs.

    Returns `(ranks, hb_pairs, acyclic)`. If a cycle exists, returns a trivial rank
    vector so Lean's `validateMegaEndToEnd` explicitly rejects the cyclic schedule!
    """
    adj: List[Set[int]] = [set() for _ in range(num_tasks)]
    indeg: List[int] = [0] * num_tasks

    def _add_edge(u: int, v: int) -> None:
        if 0 <= u < num_tasks and 0 <= v < num_tasks and v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1

    for e in deps:
        _add_edge(int(e["prod_task"]), int(e["cons_task"]))

    if scheduling_mode == "static":
        by_worker: Dict[int, List[Tuple[int, int]]] = {}
        for t in tasks:
            by_worker.setdefault(int(t["worker_id"]), []).append((int(t["worker_order"]), int(t["task_id"])))
        for wlist in by_worker.values():
            wlist.sort()
            for i in range(len(wlist) - 1):
                _add_edge(wlist[i][1], wlist[i + 1][1])

    # Kahn topological sort
    q = [i for i in range(num_tasks) if indeg[i] == 0]
    topo: List[int] = []
    while q:
        u = q.pop(0)
        topo.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != num_tasks:
        return [0] * num_tasks, [], False

    ranks = [0] * num_tasks
    for r, tid in enumerate(topo):
        ranks[tid] = r

    # Compute full reachability in reverse topological order (compact for megakernel tile counts)
    reach: List[Set[int]] = [set() for _ in range(num_tasks)]
    for u in reversed(topo):
        ru = reach[u]
        for v in adj[u]:
            ru.add(v)
            ru.update(reach[v])

    hb_pairs: List[Tuple[int, int]] = []
    for u in range(num_tasks):
        for v in sorted(reach[u]):
            hb_pairs.append((u, v))
    return ranks, hb_pairs, True


def build_mega_lean_cert(
    *,
    graph_fingerprint: str,
    emitted_sha256: str,
    scheduling_mode: str,
    envelope: Dict[str, Any],
    tile_certs: Sequence[Dict[str, Any]],
    tasks: Sequence[Dict[str, Any]],
    expected_task_count: int,
    deps: Sequence[Dict[str, Any]],
    counters: Sequence[Dict[str, Any]],
    accesses: Sequence[Dict[str, Any]],
    layer_spec: Optional[Dict[str, Any]] = None,
    counter_reset_monotonic: bool = True,
    ranks_override: Optional[Sequence[int]] = None,
    hb_pairs_override: Optional[Sequence[Tuple[int, int]]] = None,
) -> str:
    """Serialize a compositional megakernel certificate into Lean 4 syntax."""
    mode_map = {
        "static": ".static",
        "dynamic_ready": ".dynamicReady",
        "work_steal": ".workSteal",
        "fallback_multikernel": ".fallbackMultiKernel",
    }
    if scheduling_mode not in mode_map:
        raise ValueError(f"Unsupported scheduling_mode: {scheduling_mode!r}")

    if ranks_override is not None and hb_pairs_override is not None:
        ranks = [int(x) for x in ranks_override]
        hb_pairs = [(int(a), int(b)) for a, b in hb_pairs_override]
    else:
        ranks, all_hb, _ = _compute_ranks_and_hb(len(tasks), deps, tasks, scheduling_mode)
        # Keep ONLY transitive HB pairs actually required to certify conflicting access pairs
        # (plus direct intermediate hops along a shortest path), avoiding O(N^2) bloat in Lean `by decide`.
        direct_set: Set[Tuple[int, int]] = set()
        for e in deps:
            direct_set.add((int(e["prod_task"]), int(e["cons_task"])))
        if scheduling_mode == "static":
            by_w: Dict[int, List[Tuple[int, int]]] = {}
            for t in tasks:
                by_w.setdefault(int(t["worker_id"]), []).append((int(t["worker_order"]), int(t["task_id"])))
            for wl in by_w.values():
                wl.sort()
                for i in range(len(wl)):
                    for j in range(i + 1, len(wl)):
                        direct_set.add((wl[i][1], wl[j][1]))
        all_hb_set = set(all_hb)
        # Build minimal parent pointer per node for shortest HB chains
        out_adj: Dict[int, List[int]] = {}
        for u, v in direct_set:
            out_adj.setdefault(u, []).append(v)

        needed_hb: Set[Tuple[int, int]] = set()
        def _add_chain(u: int, v: int) -> None:
            if (u, v) in direct_set or (u, v) in needed_hb:
                return
            # BFS from u to v in out_adj respecting rank order
            parent: Dict[int, int] = {u: -1}
            queue = [u]
            found = False
            while queue and not found:
                cur = queue.pop(0)
                for nxt in out_adj.get(cur, ()):
                    if nxt not in parent and ranks[nxt] <= ranks[v]:
                        parent[nxt] = cur
                        if nxt == v:
                            found = True
                            break
                        queue.append(nxt)
            if not found:
                return
            path: List[int] = []
            cur = v
            while cur != -1:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            # Include (path[0], path[1]) base step so checkHBPairsSound verifies every prefix!
            for k in range(1, len(path)):
                needed_hb.add((path[0], path[k]))

        for i in range(len(accesses)):
            ai = accesses[i]
            for j in range(i + 1, len(accesses)):
                aj = accesses[j]
                if ai["task_id"] == aj["task_id"]:
                    continue
                if ai["phys_buf_id"] != aj["phys_buf_id"]:
                    continue
                if not (ai["byte_start"] < aj["byte_end"] and aj["byte_start"] < ai["byte_end"]):
                    continue
                if not (ai["is_write"] or aj["is_write"]):
                    continue
                if ai.get("is_atomic", False) and aj.get("is_atomic", False):
                    continue
                u, v = int(ai["task_id"]), int(aj["task_id"])
                if (u, v) in all_hb_set:
                    _add_chain(u, v)
                elif (v, u) in all_hb_set:
                    _add_chain(v, u)
        hb_pairs = sorted(needed_hb)

    def _fmt_tile(tc: Dict[str, Any]) -> str:
        return (
            "{ "
            f"opName := {_lean_str(str(tc['op_name']))}, "
            f"specHash := {_lean_str(str(tc['spec_hash']))}, "
            f"kirFingerprint := {_lean_str(str(tc['kir_fingerprint']))}, "
            f"targetSha256 := {_lean_str(str(tc['target_sha256']))}, "
            f"blockThreads := {int(tc['block_threads'])}, "
            f"smemBytes := {int(tc['smem_bytes'])}, "
            f"smemAlign := {int(tc['smem_align'])}, "
            f"usesAsync := {_lean_bool(bool(tc['uses_async']))}, "
            f"asyncDrainedBeforeExit := {_lean_bool(bool(tc['async_drained_before_exit']))}, "
            f"earlyReturnsEliminated := {_lean_bool(bool(tc['early_returns_eliminated']))}, "
            f"uniformCollectives := {_lean_bool(bool(tc['uniform_collectives']))}, "
            f"strictV1Passed := {_lean_bool(bool(tc['strict_v1_passed']))}"
            " }"
        )

    def _fmt_task(t: Dict[str, Any]) -> str:
        return (
            "{ "
            f"taskId := {int(t['task_id'])}, "
            f"nodeIdx := {int(t['node_idx'])}, "
            f"opName := {_lean_str(str(t['op_name']))}, "
            f"layerIdx := {int(t.get('layer_idx', 0))}, "
            f"tileX := {int(t.get('tile_x', 0))}, "
            f"tileY := {int(t.get('tile_y', 0))}, "
            f"tileZ := {int(t.get('tile_z', 0))}, "
            f"workerId := {int(t.get('worker_id', 0))}, "
            f"workerOrder := {int(t.get('worker_order', 0))}, "
            f"stage := {int(t.get('stage', 0))}"
            " }"
        )

    def _fmt_dep(d: Dict[str, Any]) -> str:
        return (
            "{ "
            f"prodTask := {int(d['prod_task'])}, "
            f"consTask := {int(d['cons_task'])}, "
            f"isTileLocal := {_lean_bool(bool(d['is_tile_local']))}, "
            f"bufId := {int(d.get('buf_id', 0))}, "
            f"version := {int(d.get('version', 0))}, "
            f"counterId := {int(d.get('counter_id', 0))}, "
            f"epoch := {int(d.get('epoch', 1))}"
            " }"
        )

    def _fmt_ctr(c: Dict[str, Any]) -> str:
        return (
            "{ "
            f"counterId := {int(c['counter_id'])}, "
            f"expectedCount := {int(c['expected_count'])}, "
            f"epoch := {int(c['epoch'])}, "
            f"hasReleaseFence := {_lean_bool(bool(c['has_release_fence']))}, "
            f"hasAcquireWait := {_lean_bool(bool(c['has_acquire_wait']))}"
            " }"
        )

    def _fmt_acc(a: Dict[str, Any]) -> str:
        return (
            "{ "
            f"taskId := {int(a['task_id'])}, "
            f"physBufId := {int(a['phys_buf_id'])}, "
            f"isWrite := {_lean_bool(bool(a['is_write']))}, "
            f"isAtomic := {_lean_bool(bool(a.get('is_atomic', False)))}, "
            f"byteStart := {int(a['byte_start'])}, "
            f"byteEnd := {int(a['byte_end'])}"
            " }"
        )

    env_s = (
        "{ "
        f"blockThreads := {int(envelope['block_threads'])}, "
        f"maxRegs := {int(envelope['max_regs'])}, "
        f"maxSmemBytes := {int(envelope['max_smem_bytes'])}, "
        f"numCtas := {int(envelope['num_ctas'])}, "
        f"maxResidentCtas := {int(envelope['max_resident_ctas'])}, "
        f"zeroSpill := {_lean_bool(bool(envelope.get('zero_spill', True)))}, "
        f"actualRegs := {int(envelope.get('actual_regs', 0))}, "
        f"actualSpillBytes := {int(envelope.get('actual_spill_bytes', 0))}, "
        f"actualSmemBytes := {int(envelope.get('actual_smem_bytes', 0))}"
        " }"
    )

    if layer_spec is None:
        layer_s = "none"
    else:
        layer_s = (
            "some { "
            f"numLayers := {int(layer_spec['num_layers'])}, "
            f"nodesPerLayer := {int(layer_spec['nodes_per_layer'])}, "
            f"tasksPerLayer := {int(layer_spec['tasks_per_layer'])}, "
            f"usesEpochCounters := {_lean_bool(bool(layer_spec.get('uses_epoch_counters', True)))}"
            " }"
        )

    lines = [
        "import Bean.Verified.MegaSound",
        "open Bean.Verified.MegaSound",
        "set_option maxRecDepth 500000",
        "set_option maxHeartbeats 2000000",
        "",
        "def cert : MegaCert := {",
        f"  graphFingerprint := {_lean_str(graph_fingerprint)},",
        f"  emittedSha256 := {_lean_str(emitted_sha256)},",
        f"  schedulingMode := {mode_map[scheduling_mode]},",
        f"  envelope := {env_s},",
        "  tileCerts := [" + ", ".join(_fmt_tile(tc) for tc in tile_certs) + "],",
        "  tasks := [" + ", ".join(_fmt_task(t) for t in tasks) + "],",
        f"  expectedTaskCount := {int(expected_task_count)},",
        "  deps := [" + ", ".join(_fmt_dep(d) for d in deps) + "],",
        "  counters := [" + ", ".join(_fmt_ctr(c) for c in counters) + "],",
        "  accesses := [" + ", ".join(_fmt_acc(a) for a in accesses) + "],",
        "  ranks := [" + ", ".join(str(r) for r in ranks) + "],",
        "  hbPairs := [" + ", ".join(f"({u}, {v})" for u, v in hb_pairs) + "],",
        f"  layerSpec := {layer_s},",
        f"  counterResetMonotonic := {_lean_bool(counter_reset_monotonic)}",
        "}",
        "",
        "theorem mega_cert_ok : validateMegaEndToEnd cert = true := by decide",
        "set_option linter.defProp false in",
        "def mega_cert_sound := validateMegaEndToEnd_sound cert mega_cert_ok",
        "#print axioms mega_cert_sound",
        "",
    ]
    return "\n".join(lines)


def verify_mega_lean_cert(
    lean_cert_src: str,
    *,
    graph_fingerprint: str,
    emitted_sha256: str,
    timeout_s: float = 90.0,
) -> MegaVerifyResult:
    """Independently check a compositional megakernel certificate with Lean 4."""
    t0 = time.perf_counter()
    cert_sha = _sha256_str(lean_cert_src)
    errors: List[str] = []
    try:
        pr = run_lean(["--stdin"], _LEAN_DIR, input_text=lean_cert_src, timeout_s=timeout_s)
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return MegaVerifyResult(
            passed=False,
            lean_verified=False,
            axioms_clean=False,
            axioms=(),
            emitted_sha256=emitted_sha256,
            graph_fingerprint=graph_fingerprint,
            cert_sha256=cert_sha,
            elapsed_ms=elapsed,
            errors=[f"Lean invocation failed: {exc}"],
        )

    elapsed = (time.perf_counter() - t0) * 1000.0
    lean_ok = (pr.returncode == 0)
    axioms: Tuple[str, ...] = ()
    axioms_clean = False
    if lean_ok:
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", pr.stdout or "")
        if m:
            raw_ax = [x.strip() for x in m.group(1).split(",") if x.strip()]
            axioms = tuple(raw_ax)
            axioms_clean = set(raw_ax).issubset(_ALLOWED_AXIOMS)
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
        emitted_sha256=emitted_sha256,
        graph_fingerprint=graph_fingerprint,
        cert_sha256=cert_sha,
        elapsed_ms=elapsed,
        errors=errors,
        lean_stdout=pr.stdout or "",
        lean_stderr=pr.stderr or "",
    )
