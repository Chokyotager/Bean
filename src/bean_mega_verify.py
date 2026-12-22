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
from bean_mega_ir import MegaBuffer, MegaEdge, MegaGraph, MegaLayerLoop, MegaNode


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


def _check_sync_helper_branches(helper_body: Optional[str], *, kind: str) -> bool:
    """Verify GPU-scope release (`signal`) or acquire (`wait`) semantics across ALL
    architecture `#if ... #else ... #endif` branches (never accepting a broken `<sm_70` `#else` branch!)."""
    if helper_body is None or "__syncthreads();" not in helper_body:
        return False

    def _branch_ok(seg: str) -> bool:
        if kind == "signal":
            return (
                ("red.release.gpu" in seg)
                or ("st.release.gpu" in seg)
                or ("__threadfence();" in seg and "atomicAdd(" in seg)
            )
        # kind == "wait"
        return (
            ("ld.acquire.gpu" in seg and ">=" in seg)
            or ("atomicAdd(" in seg and "__threadfence();" in seg and "<" in seg)
        )

    m_dual = re.search(r"#if[^\n]*\n(.*?)#else\s*\n(.*?)#endif", helper_body, flags=re.DOTALL)
    if m_dual is not None:
        return _branch_ok(m_dual.group(1)) and _branch_ok(m_dual.group(2))
    return _branch_ok(helper_body)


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
    # (when `bean_mega_signal_counter`/`bean_mega_wait_counter` use `#if ... #else ...`,
    # BOTH architecture branches MUST preserve GPU-scope release/acquire semantics!).
    clean_audit = _strip_cpp_comments(cu_src)
    sig_m = re.search(r"void\s+bean_mega_signal_counter\s*\([^)]*\)", clean_audit)
    sig_body = _extract_brace_body(clean_audit, sig_m.end()) if sig_m else None
    wait_m = re.search(r"(?:unsigned\s+long\s+long|void)\s+bean_mega_wait_counter\s*\([^)]*\)", clean_audit)
    wait_body = _extract_brace_body(clean_audit, wait_m.end()) if wait_m else None

    if sig_body is not None and "#else" in sig_body:
        has_release_fence = _check_sync_helper_branches(sig_body, kind="signal")
    else:
        has_release_fence = (
            ("__threadfence();" in clean_audit and "atomicAdd(" in clean_audit)
            or ("red.release.gpu" in clean_audit)
            or ("st.release.gpu" in clean_audit)
        )

    if wait_body is not None and "#else" in wait_body:
        has_acquire_wait = _check_sync_helper_branches(wait_body, kind="wait")
    else:
        has_acquire_wait = (
            ("atomicAdd(" in clean_audit and ", 0)" in clean_audit)
            or ("atomicAdd(" in clean_audit and ", 0u)" in clean_audit)
            or ("ld.acquire.gpu" in clean_audit)
            or ("bean_mega_wait_counter(" in clean_audit and "__threadfence();" in clean_audit)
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
    timed_out: bool = False
    infra_error: bool = False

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
            "timed_out": self.timed_out,
            "infra_error": self.infra_error,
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
            if u < 0 or v < 0 or u >= len(ranks) or v >= len(ranks):
                return
            # BFS from u to v in out_adj respecting rank order
            parent: Dict[int, int] = {u: -1}
            queue = [u]
            found = False
            while queue and not found:
                cur = queue.pop(0)
                for nxt in out_adj.get(cur, ()):
                    if nxt not in parent and 0 <= nxt < len(ranks) and ranks[nxt] <= ranks[v]:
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
    except subprocess.TimeoutExpired as exc:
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
            errors=[f"Lean watchdog timeout after {timeout_s}s: {exc}"],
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
            emitted_sha256=emitted_sha256,
            graph_fingerprint=graph_fingerprint,
            cert_sha256=cert_sha,
            elapsed_ms=elapsed,
            errors=[f"Lean invocation failed: {exc}"],
            timed_out=is_to,
            infra_error=(not is_to),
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


# ============================================================================
# 4. Independent Executable CUDA Parser & End-to-End Symbolic Verifier (P0-1 / P1-7)
# ============================================================================

def _strip_cpp_comments(src: str) -> str:
    """Strip `//...` and `/*...*/` comments so spoofed waits/signals in comments are ignored."""
    out = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    out = re.sub(r"//[^\n]*", "", out)
    return out


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _split_top_level_args(arg_str: str) -> List[str]:
    """Split a C++ function argument list at top-level commas, respecting `()`, `[]`, `{}`."""
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_str:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def _extract_balanced_parens(src: str, open_idx: int) -> Optional[Tuple[str, int]]:
    """Given index of `(`, return `(inner_text, close_idx)`."""
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != "(":
        return None
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : i], i
    return None


def _extract_top_level_brace_blocks(body_inner: str) -> List[Tuple[int, int, str]]:
    """Extract all direct top-level `{ ... }` blocks inside `body_inner` (depth 0 -> 1 -> 0)."""
    blocks: List[Tuple[int, int, str]] = []
    depth = 0
    start = -1
    for i, ch in enumerate(body_inner):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                blocks.append((start, i + 1, body_inner[start : i + 1]))
                start = -1
    return blocks


# ============================================================================
# Structured C++ Expression Parser & Control-Flow Guard Auditor (P0-3)
# ============================================================================

_CPP_TOK_RE = re.compile(
    r"\s*(?:"
    r"(?P<NUM>0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*)"
    r"|(?P<ID>[A-Za-z_]\w*)"
    r"|(?P<OP><<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%&|^~!<>=?:(),;])"
    r"|(?P<BAD>\S)"
    r")"
)

_CPP_TYPE_WORDS: Set[str] = {"unsigned", "signed", "int", "long", "short", "char", "size_t", "uint32_t", "uint64_t", "int32_t", "int64_t"}


def _tokenize_cpp_expr(expr: str) -> Optional[List[Tuple[str, str]]]:
    toks: List[Tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _CPP_TOK_RE.match(expr, pos)
        if m is None or m.lastgroup == "BAD":
            return None
        toks.append((m.lastgroup or "", m.group(0).strip()))
        pos = m.end()
    return toks


def _parse_cpp_expr(expr: str) -> Optional[Any]:
    """Strict recursive-descent parser for C++ integer/arithmetic expressions (P0-3).

    Returns a canonical tuple AST (`('num', int)`, `('id', str)`, `('cast', type_str, sub)`,
    `('call', name, args_tuple)`, `('unop', op, sub)`, `('binop', op, lhs, rhs)`, `('tern', c, t, f)`),
    or `None` on any syntax error / unexpected tokens.
    """
    toks = _tokenize_cpp_expr(expr)
    if not toks:
        return None
    idx = 0
    n = len(toks)

    def _peek() -> Tuple[str, str]:
        return toks[idx] if idx < n else ("EOF", "")

    def _eat(expected: Optional[str] = None) -> Optional[Tuple[str, str]]:
        nonlocal idx
        if idx >= n:
            return None
        t = toks[idx]
        if expected is not None and t[1] != expected:
            return None
        idx += 1
        return t

    def _parse_ternary() -> Optional[Any]:
        c = _parse_log_or()
        if c is None:
            return None
        if _peek()[1] == "?":
            _eat("?")
            t = _parse_ternary()
            if t is None or _eat(":") is None:
                return None
            f = _parse_ternary()
            if f is None:
                return None
            return ("tern", c, t, f)
        return c

    def _parse_bin_left(next_fn, ops: Set[str]) -> Optional[Any]:
        lhs = next_fn()
        if lhs is None:
            return None
        while _peek()[1] in ops:
            op = _eat()[1]  # type: ignore[index]
            rhs = next_fn()
            if rhs is None:
                return None
            lhs = ("binop", op, lhs, rhs)
        return lhs

    def _parse_log_or():
        return _parse_bin_left(_parse_log_and, {"||"})

    def _parse_log_and():
        return _parse_bin_left(_parse_bit_or, {"&&"})

    def _parse_bit_or():
        return _parse_bin_left(_parse_bit_xor, {"|"})

    def _parse_bit_xor():
        return _parse_bin_left(_parse_bit_and, {"^"})

    def _parse_bit_and():
        return _parse_bin_left(_parse_eq, {"&"})

    def _parse_eq():
        return _parse_bin_left(_parse_rel, {"==", "!="})

    def _parse_rel():
        return _parse_bin_left(_parse_shift, {"<", "<=", ">", ">="})

    def _parse_shift():
        return _parse_bin_left(_parse_add, {"<<", ">>"})

    def _parse_add():
        return _parse_bin_left(_parse_mul, {"+", "-"})

    def _parse_mul():
        return _parse_bin_left(_parse_unary, {"*", "/", "%"})

    def _parse_unary() -> Optional[Any]:
        nonlocal idx
        kind, val = _peek()
        if val in ("+", "-", "!", "~"):
            _eat()
            sub = _parse_unary()
            if sub is None:
                return None
            if val == "+":
                return sub
            return ("unop", val, sub)
        # Check for C-style cast `(unsigned int) expr`
        if val == "(":
            save = idx
            _eat("(")
            type_parts: List[str] = []
            while _peek()[0] == "ID" and _peek()[1] in _CPP_TYPE_WORDS:
                type_parts.append(_eat()[1])  # type: ignore[index]
            if type_parts and _peek()[1] == ")":
                _eat(")")
                sub = _parse_unary()
                if sub is not None:
                    return ("cast", " ".join(type_parts), sub)
            idx = save
        return _parse_primary()

    def _parse_primary() -> Optional[Any]:
        kind, val = _peek()
        if kind == "NUM":
            _eat()
            cleaned = val.rstrip("uUlL")
            try:
                return ("num", int(cleaned, 0))
            except ValueError:
                return None
        if kind == "ID":
            _eat()
            if _peek()[1] == "(":
                _eat("(")
                args: List[Any] = []
                if _peek()[1] != ")":
                    while True:
                        a = _parse_ternary()
                        if a is None:
                            return None
                        args.append(a)
                        if _peek()[1] == ",":
                            _eat(",")
                        else:
                            break
                if _eat(")") is None:
                    return None
                return ("call", val, tuple(args))
            return ("id", val)
        if val == "(":
            _eat("(")
            sub = _parse_ternary()
            if sub is None or _eat(")") is None:
                return None
            return sub
        return None

    ast = _parse_ternary()
    if ast is None or idx != n:
        return None
    return ast


def _strip_u32_cast(ast: Any) -> Any:
    if isinstance(ast, tuple) and ast[0] == "cast" and ast[1] in ("unsigned int", "int", "unsigned", "uint32_t"):
        return _strip_u32_cast(ast[2])
    return ast


def _cpp_ast_eq(a: Any, b: Any) -> bool:
    """Structural AST equivalence (allowing only exact commutativity of `*` and `+` on identical factors)."""
    if a == b:
        return True
    if not (isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0]):
        return False
    tag = a[0]
    if tag == "cast":
        return a[1] == b[1] and _cpp_ast_eq(a[2], b[2])
    if tag == "unop":
        return a[1] == b[1] and _cpp_ast_eq(a[2], b[2])
    if tag == "call":
        return a[1] == b[1] and len(a[2]) == len(b[2]) and all(_cpp_ast_eq(x, y) for x, y in zip(a[2], b[2]))
    if tag == "binop":
        op = a[1]
        if op != b[1]:
            return False
        if _cpp_ast_eq(a[2], b[2]) and _cpp_ast_eq(a[3], b[3]):
            return True
        if op in ("+", "*"):
            return _cpp_ast_eq(a[2], b[3]) and _cpp_ast_eq(a[3], b[2])
        return False
    return False


def _cpp_wait_target_matches(target_str: str, expected_mult_str: str, expected_tiles_str: str) -> bool:
    """Verify `target_str` parses cleanly as `(unsigned int)(expected_mult) * (unsigned int)(expected_tiles)`
    with ZERO extra factors (`* 0`, `/ 2`, `+ 1`, ternary spoofing, etc.)!"""
    t_ast = _parse_cpp_expr(target_str)
    m_ast = _parse_cpp_expr(expected_mult_str)
    g_ast = _parse_cpp_expr(expected_tiles_str)
    if t_ast is None or m_ast is None or g_ast is None:
        return False
    # Exact canonical product `(unsigned int)(mult) * (unsigned int)(tiles)` (or commuted)
    if not (isinstance(t_ast, tuple) and t_ast[0] == "binop" and t_ast[1] == "*"):
        return False
    lhs_s = _strip_u32_cast(t_ast[2])
    rhs_s = _strip_u32_cast(t_ast[3])
    m_s = _strip_u32_cast(m_ast)
    g_s = _strip_u32_cast(g_ast)
    return (
        (_cpp_ast_eq(lhs_s, m_s) and _cpp_ast_eq(rhs_s, g_s))
        or (_cpp_ast_eq(lhs_s, g_s) and _cpp_ast_eq(rhs_s, m_s))
    )


def _has_spurious_control_guard_before(container: str, target_pos: int, *, allow_telemetry_if: bool = False) -> bool:
    """Return True iff `container[target_pos]` is enclosed inside or directly prefixed by
    ANY unapproved control-flow statement (`if`, `else`, `while`, `for`, `switch`, `do`).

    Kills `if (false) { prod_tile(...); }`, `if (0) prod_tile(...);`, `while (false) { ... }`,
    `if (blockIdx.x == 0) { bean_mega_signal_counter(...); }`, etc. (P0-3).
    """
    prefix = container[:target_pos]

    # 1. Track all currently-open `{` braces at `target_pos` and inspect the statement header right before each `{`
    open_braces: List[int] = []
    for i, ch in enumerate(prefix):
        if ch == "{":
            open_braces.append(i)
        elif ch == "}":
            if open_braces:
                open_braces.pop()

    ctrl_hdr_re = re.compile(r"(?:^|[;{}])\s*(if|else|while|for|switch|do)\b(.*)$", flags=re.DOTALL)
    for b_idx in open_braces:
        # Look back from `b_idx` to the previous `;`, `{`, or `}`
        seg_start = max(prefix.rfind(";", 0, b_idx), prefix.rfind("{", 0, b_idx), prefix.rfind("}", 0, b_idx))
        hdr = prefix[seg_start + 1 : b_idx].strip()
        if not hdr:
            continue  # Plain unconditional `{ ... }` scoping block
        m = re.match(r"^(if|else|while|for|switch|do)\b", hdr)
        if m is not None:
            kw = m.group(1)
            if allow_telemetry_if and kw == "if" and "__mega_enable_telemetry" in hdr:
                continue
            return True
        # Any other non-empty text immediately before `{` (e.g. `else if (...)`) is suspicious
        return True

    # 2. Check the current statement immediately preceding `target_pos` (after the last `;`, `{`, `}`)
    #    for unbraced single-statement guards such as `if (false) prod_tile(...);` or `if (0) __wait_cyc += ...;`
    stmt_start = max(prefix.rfind(";"), prefix.rfind("{"), prefix.rfind("}"))
    stmt_prefix = prefix[stmt_start + 1 :].strip()
    if re.match(r"^(if|else|while|for|switch|do)\b", stmt_prefix):
        return True
    # Also detect `?:` ternary short-circuiting the call (e.g. `false ? prod_tile(...) : ...`)
    if "?" in stmt_prefix or "&&" in stmt_prefix or "||" in stmt_prefix:
        return True
    return False


def reconstruct_standalone_from_extracted_tile(
    cu_src: str,
    op_name: str,
    km: Any,
) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Extract the ACTUAL `<op_name>_tile(...)` definition directly from `cu_src` and
    invert ONLY the mechanical device-tile wrapper into a standalone `__global__` CUDA
    kernel so `verify_ml_strict` verifies the EXACT arithmetic/loops/stores inside `cu_src`!

    Returns `(reconstructed_global_cuda, extracted_body_sha256, issues)`.
    """
    issues: List[str] = []
    clean_src = _strip_cpp_comments(cu_src)
    fn_name = op_name if op_name.endswith("_tile") else f"{op_name}_tile"
    pat = re.compile(rf"__device__[^{{;]*\bvoid\s+{re.escape(fn_name)}\s*\(")
    m = pat.search(clean_src)
    if m is None:
        return None, None, [f"Missing __device__ tile definition {fn_name} in emitted CUDA"]
    open_paren = m.end() - 1
    par_res = _extract_balanced_parens(clean_src, open_paren)
    if par_res is None:
        return None, None, [f"Malformed parameter list for {fn_name}"]
    param_inner, close_paren = par_res
    body_braced = _extract_brace_body(clean_src, close_paren + 1)
    if body_braced is None:
        return None, None, [f"Unbalanced braces in {fn_name}"]

    body_sha = _sha256_str(body_braced)

    # Verify tile safety invariants on the ACTUAL extracted body
    body_no_lambdas = re.sub(r"\[\s*&\s*\]\s*\(\s*\)\s*->[^{]*\{[^}]*\}", "", body_braced)
    if re.search(r"\breturn\s*;", body_no_lambdas):
        issues.append(f"Extracted tile {fn_name} contains raw early return")
    if re.search(r"\b__shared__\b", body_braced):
        issues.append(f"Extracted tile {fn_name} declares raw __shared__ instead of smem_base")
    uses_async = ("bean_cp_async_cg" in body_braced) or ("cp.async" in body_braced)
    if uses_async and not ("bean_cp_async_wait<0>()" in body_braced and "__syncthreads();" in body_braced):
        issues.append(f"Extracted tile {fn_name} uses cp.async without draining wait<0> + __syncthreads()")

    # Strip the 4 mechanical tile-ABI trailing parameters (tile_x, tile_y, tile_z, smem_base)
    raw_params = _split_top_level_args(param_inner)
    if len(raw_params) < 4:
        return None, body_sha, issues + [f"Tile {fn_name} missing (tile_x, tile_y, tile_z, smem_base) ABI params"]
    tail4 = [_norm_ws(x) for x in raw_params[-4:]]
    if not (
        tail4[0].endswith("tile_x")
        and tail4[1].endswith("tile_y")
        and tail4[2].endswith("tile_z")
        and "smem_base" in tail4[3]
    ):
        return None, body_sha, issues + [f"Tile {fn_name} trailing ABI params mismatch: {tail4}"]
    orig_params = raw_params[:-4]

    # Work on inner body lines (strip outer `{` and `}`)
    inner = body_braced[1:-1]

    # 1. Restore tile_{x,y,z} -> blockIdx.{x,y,z} (whole-word only, NEVER touching arithmetic!)
    inner = re.sub(r"\btile_x\b", "blockIdx.x", inner)
    inner = re.sub(r"\btile_y\b", "blockIdx.y", inner)
    inner = re.sub(r"\btile_z\b", "blockIdx.z", inner)

    # 1b. Verify & invert mechanical `__bean_tile_grid_{x,y,z}` declarations emitted by
    #     `emit_cuda_device_tile` for grid-stride tiles -> restore `gridDim.{x,y,z}`!
    from bean_emit import _grid_expr_to_cuda
    for ax_i, ax_nm in enumerate(("x", "y", "z")):
        gvar = f"__bean_tile_grid_{ax_nm}"
        if gvar in inner:
            exp_ge = _norm_ws(_grid_expr_to_cuda(km.launch.grid_expr[ax_i]))
            decl_re = re.compile(rf"const\s+int\s+{gvar}\s*=\s*([^;]+);")
            dm = decl_re.search(inner)
            if dm is None or _norm_ws(dm.group(1)) != exp_ge:
                issues.append(
                    f"Extracted tile {fn_name} has mismatched {gvar} declaration "
                    f"(got {dm.group(1).strip() if dm else None!r}, expected {exp_ge!r})"
                )
            else:
                inner = inner[: dm.start()] + inner[dm.end() :]
                inner = re.sub(rf"\b{gvar}\b", f"gridDim.{ax_nm}", inner)

    # 2. Restore caller-supplied SMEM pointer slices back to `__shared__ T sm_name[elems];`
    smem_decls: Dict[str, Tuple[str, int]] = {}
    def _collect_smem_decls(stmts: Sequence[Any]) -> None:
        from bean_kir import KDeclSmem, KIf, KLoop
        for st in stmts:
            if isinstance(st, KDeclSmem):
                ct = "float" if st.dtype == "f32" else ("int" if st.dtype == "i32" else "unsigned short")
                smem_decls[st.name] = (ct, int(st.elems_per_stage) * max(1, int(st.stages)))
            elif isinstance(st, KLoop):
                _collect_smem_decls(st.body)
            elif isinstance(st, KIf):
                _collect_smem_decls(st.then_body)
                _collect_smem_decls(st.else_body)
    _collect_smem_decls(km.body)

    def _repl_smem(match: re.Match) -> str:
        ctype, nm = match.group(1).strip(), match.group(2).strip()
        if nm in smem_decls:
            _, total_elems = smem_decls[nm]
            return f"__shared__ {ctype} {nm}[{total_elems}];"
        return match.group(0)

    inner = re.sub(
        r"(\b(?:float|int|unsigned\s+short|unsigned\s+char)\b)\s*\*\s*(\w+)\s*=\s*reinterpret_cast<[^;]+>\(\s*smem_base\s*\+\s*\d+\s*\)\s*;",
        _repl_smem,
        inner,
    )

    # 2.5 Normalize mechanical tile-barrier fence `__syncthreads(); asm volatile("" ::: "memory");` -> `__syncthreads();`
    inner = inner.replace('__syncthreads(); asm volatile("" ::: "memory");', "__syncthreads();")

    # 3. Unwrap top-level CTA early-return guard `if ((!((COND)))) { ... }` -> `if ((COND)) return; ...`
    #    ONLY matching the exact mechanical `emit_cuda_device_tile` wrapper pattern.
    lines_in = inner.splitlines()
    # Strip the exact mechanical tile-exit SMEM-reuse barrier emitted by `emit_cuda_device_tile`
    while lines_in and not lines_in[-1].strip():
        lines_in.pop()
    if smem_decls and lines_in and lines_in[-1].strip() == "__syncthreads();":
        lines_in.pop()
    # Also handle KBlockReduce implicit SMEM where tile exit added trailing `__syncthreads();` outside guard
    if not smem_decls and lines_in and lines_in[-1].strip() == "__syncthreads();" and "smem_base" in body_braced:
        lines_in.pop()

    # Re-join and check for exact `if ((!((...)))) {` early-return wrapper
    joined = "\n".join(lines_in)
    m_guard = re.search(r"if\s*\(\s*\(\s*!\s*\(", joined)
    if m_guard is not None:
        # Locate balanced `if (COND_OUTER) { BODY }`
        if_open = joined.find("(", m_guard.start())
        cond_res = _extract_balanced_parens(joined, if_open)
        if cond_res is not None:
            cond_outer, cond_close = cond_res
            rest_after = joined[cond_close + 1 :].lstrip()
            if rest_after.startswith("{"):
                brace_start = joined.find("{", cond_close + 1)
                guard_blk = _extract_brace_body(joined, brace_start)
                if guard_blk is not None:
                    trailing = joined[brace_start + len(guard_blk) :].strip()
                    # Only unwrap if this `if` wraps the remainder of the tile function!
                    if not trailing:
                        # cond_outer is `(!(<inner_cond>))`
                        co_s = cond_outer.strip()
                        if co_s.startswith("(") and co_s.endswith(")"):
                            co_s = co_s[1:-1].strip()
                        if co_s.startswith("!"):
                            orig_cond = co_s[1:].strip()
                            prefix = joined[: m_guard.start()]
                            unwrapped = guard_blk[1:-1]
                            joined = f"{prefix}if ({orig_cond}) return;\n{unwrapped}"

    block_threads = int(km.launch.threads_per_cta or 128)
    from bean_emit import cuda_device_helpers_header
    reconstructed = (
        cuda_device_helpers_header()
        + "\n"
        + f'extern "C" __global__ void __launch_bounds__({block_threads})\n'
        + f"{op_name}(\n    "
        + ",\n    ".join(orig_params)
        + ")\n{\n"
        + joined
        + "\n}\n"
    )
    return reconstructed, body_sha, issues


@dataclass(frozen=True)
class ParsedMegaCudaResult:
    ok: bool
    emitted_sha256: str
    kernel_found: bool
    block_threads: int
    has_release_fence: bool
    has_acquire_wait: bool
    parsed_stages: List[Dict[str, Any]]
    layer_loop_parsed: Optional[Dict[str, Any]]
    layer_loops_parsed: List[Dict[str, Any]]
    issues: Tuple[str, ...]


def parse_emitted_mega_cuda(
    cu_src: str,
    graph: MegaGraph,
    tile_modules: Dict[str, Any],
    resolved_grids: Dict[str, Tuple[Any, Any, Any]],
    *,
    scheduling_mode: str = "static",
    expected_block_threads: Optional[int] = None,
    effective_edges: Optional[Sequence[MegaEdge]] = None,
) -> ParsedMegaCudaResult:
    """Independently parse the ACTUAL emitted CUDA persistent megakernel source (P0-1..P0-4).

    Extracts and verifies against `graph` using structured AST & control-flow analysis:
      - `bean_mega_signal_counter` & `bean_mega_wait_counter` helper semantics across ALL `#if/#else` branches,
      - persistent `__global__ void bean_mega_<name>_kernel` launch bounds,
      - ALL sequential bounded `for (int <lv> = 0; <lv> < <num_layers_dim>; ++<lv>)` layer loops
        and exact AST-parsed cross-layer barrier waits,
      - every stage block's `__gx/__gy/__gz/__ntiles` (against BOTH resolved and required lowered grids!),
        unguarded tile-dispatch loop coverage, exact `(__tx, __ty, __tz, __bean_mega_smem)` coordinates,
        exact call arguments, ZERO spurious `if (false)` / `while (false)` control-flow guards around
        waits/tile-calls/signals, exact AST-parsed `bean_mega_wait_counter` target expressions
        with producer-context `wait_mult_kind`, unguarded `bean_mega_signal_counter` calls,
        and matching per-node fallback kernels `bean_mega_fb_<graph.name>_<nid>`.
    """
    issues: List[str] = []
    emitted_sha = _sha256_str(cu_src)
    clean = _strip_cpp_comments(cu_src)
    topo = graph.validate()
    nmap = graph.node_map()
    bmap = graph.buffer_map()
    edges_use = list(effective_edges) if effective_edges is not None else list(graph.edges)

    from bean_mega_emit import (
        _edge_wait_context,
        _emit_tile_call_args,
        _required_node_grid_exprs,
        _validate_layer_loops_structure,
    )

    try:
        loop_by_node, loop_order, ordered_loops = _validate_layer_loops_structure(graph, topo)
    except Exception as exc:
        issues.append(f"Invalid MegaLayerLoop structure: {exc}")
        return ParsedMegaCudaResult(
            ok=False, emitted_sha256=emitted_sha, kernel_found=False, block_threads=0,
            has_release_fence=False, has_acquire_wait=False,
            parsed_stages=[], layer_loop_parsed=None, layer_loops_parsed=[], issues=tuple(issues),
        )

    req_grids = _required_node_grid_exprs(graph, tile_modules)

    # 1. Inspect helper definitions (`bean_mega_signal_counter` & `bean_mega_wait_counter`)
    sig_m = re.search(r"void\s+bean_mega_signal_counter\s*\([^)]*\)", clean)
    sig_body = _extract_brace_body(clean, sig_m.end()) if sig_m else None
    has_release_fence = _check_sync_helper_branches(sig_body, kind="signal")
    wait_m = re.search(r"unsigned\s+long\s+long\s+bean_mega_wait_counter\s*\([^)]*\)", clean)
    wait_body = _extract_brace_body(clean, wait_m.end()) if wait_m else None
    has_acquire_wait = bool(
        wait_body is not None
        and ("target" in wait_body)
        and _check_sync_helper_branches(wait_body, kind="wait")
    )

    # 2. Locate persistent __global__ kernel body
    kname = f"bean_mega_{graph.name}_kernel"
    km_re = re.search(
        rf"__global__\s+void\s+__launch_bounds__\(\s*(\d+)\s*\)\s*{re.escape(kname)}\s*\(",
        clean,
    )
    if km_re is None:
        issues.append(f"Missing persistent __global__ kernel {kname}")
        return ParsedMegaCudaResult(
            ok=False,
            emitted_sha256=emitted_sha,
            kernel_found=False,
            block_threads=0,
            has_release_fence=has_release_fence,
            has_acquire_wait=has_acquire_wait,
            parsed_stages=[],
            layer_loop_parsed=None,
            layer_loops_parsed=[],
            issues=tuple(issues),
        )
    parsed_bt = int(km_re.group(1))
    if expected_block_threads is not None and parsed_bt != int(expected_block_threads):
        issues.append(f"Kernel launch_bounds {parsed_bt} != expected block_threads {expected_block_threads}")
    kpar = _extract_balanced_parens(clean, km_re.end() - 1)
    if kpar is None:
        issues.append(f"Malformed parameter list on {kname}")
        return ParsedMegaCudaResult(
            ok=False, emitted_sha256=emitted_sha, kernel_found=False, block_threads=parsed_bt,
            has_release_fence=has_release_fence, has_acquire_wait=has_acquire_wait,
            parsed_stages=[], layer_loop_parsed=None, layer_loops_parsed=[], issues=tuple(issues),
        )
    kbody_braced = _extract_brace_body(clean, kpar[1] + 1)
    if kbody_braced is None:
        issues.append(f"Unbalanced braces in {kname}")
        return ParsedMegaCudaResult(
            ok=False, emitted_sha256=emitted_sha, kernel_found=False, block_threads=parsed_bt,
            has_release_fence=has_release_fence, has_acquire_wait=has_acquire_wait,
            parsed_stages=[], layer_loop_parsed=None, layer_loops_parsed=[], issues=tuple(issues),
        )
    kbody = kbody_braced[1:-1]

    def _c_grid(v: Any) -> str:
        return _norm_ws(str(v).strip().replace("cdiv(", "bean_mega_cdiv("))

    # Build expected counter -> (producer_nid, producer_grid_expr, producer_loop) map
    cid_by_key: Dict[str, int] = {}
    cid_expected_grid_expr: Dict[int, str] = {}
    cid_prod_loop: Dict[int, Optional[MegaLayerLoop]] = {}
    for e in edges_use:
        if e.kind == "tile_dep":
            key = f"{e.src_node}:{e.buffer}:{e.version}"
            if key not in cid_by_key:
                cid_by_key[key] = len(cid_by_key)
            cid = cid_by_key[key]
            g = resolved_grids[e.src_node]
            cid_expected_grid_expr[cid] = _norm_ws(f"(({_c_grid(g[0])}) * ({_c_grid(g[1])}) * ({_c_grid(g[2])}))")
            cid_prod_loop[cid] = loop_by_node.get(e.src_node)

    # Parse ALL sequential layer loops (0, 1, or N loops) and partition `kbody` into ordered containers!
    layer_loops_parsed: List[Dict[str, Any]] = []
    stage_containers: List[Tuple[str, bool, Optional[str], Optional[MegaLayerLoop]]] = []

    if ordered_loops:
        cursor = 0
        for lp_idx, lp in enumerate(ordered_loops):
            carried_buf = lp.carried_out_buffer or lp.carried_in_buffer
            key = f"__layer_end_{lp.loop_id}:{carried_buf or 'carry'}:0"
            if key not in cid_by_key:
                cid_by_key[key] = len(cid_by_key)
            l_cid = cid_by_key[key]
            ordered_body = [nid for nid in topo if nid in set(lp.body_node_ids)]
            last_g = resolved_grids[ordered_body[-1]]
            l_exp = _norm_ws(f"(({_c_grid(last_g[0])}) * ({_c_grid(last_g[1])}) * ({_c_grid(last_g[2])}))")

            lv = lp.layer_var
            nl = lp.num_layers_dim
            lp_re = re.search(
                rf"for\s*\(\s*int\s+{re.escape(lv)}\s*=\s*0\s*;\s*{re.escape(lv)}\s*<\s*{re.escape(nl)}\s*;\s*\+\+\s*{re.escape(lv)}\s*\)",
                kbody[cursor:],
            )
            if lp_re is None:
                issues.append(f"Missing bounded layer loop {lp.loop_id!r} for({lv}=0; {lv}<{nl}; ++{lv})")
                layer_loops_parsed.append({
                    "loop_idx": lp_idx,
                    "loop_id": lp.loop_id,
                    "emitted_loop_present": False,
                    "emitted_layer_barrier_wait": False,
                    "emitted_layer_barrier_signal": False,
                    "barrier_counter_id": l_cid,
                })
                continue

            abs_lp_start = cursor + lp_re.start()
            abs_lp_end_hdr = cursor + lp_re.end()
            # Ensure the layer loop itself is NOT enclosed in `if (false)`!
            if _has_spurious_control_guard_before(kbody, abs_lp_start):
                issues.append(f"Layer loop {lp.loop_id!r} is enclosed in a spurious control-flow guard")
            lbody_braced = _extract_brace_body(kbody, abs_lp_end_hdr)
            if lbody_braced is None:
                issues.append(f"Unbalanced braces in layer loop {lp.loop_id!r}")
                layer_loops_parsed.append({
                    "loop_idx": lp_idx,
                    "loop_id": lp.loop_id,
                    "emitted_loop_present": False,
                    "emitted_layer_barrier_wait": False,
                    "emitted_layer_barrier_signal": False,
                    "barrier_counter_id": l_cid,
                })
                continue

            brace_open_abs = kbody.find("{", abs_lp_end_hdr)
            abs_lp_close = brace_open_abs + len(lbody_braced)

            # Any top-level stages between previous cursor and this loop
            seg_before = kbody[cursor:abs_lp_start]
            if seg_before.strip():
                stage_containers.append((seg_before, False, None, None))

            lbody = lbody_braced[1:-1]
            # Verify cross-layer barrier wait with EXACT AST parser!
            lb_wait_ok = False
            if_re = re.search(rf"if\s*\(\s*{re.escape(lv)}\s*>\s*0\s*\)", lbody)
            lbody_stages = lbody
            if if_re is not None and not _has_spurious_control_guard_before(lbody, if_re.start()):
                if_blk = _extract_brace_body(lbody, if_re.end())
                if if_blk is not None:
                    if_inner = if_blk[1:-1]
                    wm = re.search(r"bean_mega_wait_counter\s*\(", if_inner)
                    if wm is not None and not _has_spurious_control_guard_before(if_inner, wm.start()):
                        wpar = _extract_balanced_parens(if_inner, wm.end() - 1)
                        if wpar is not None:
                            wargs = _split_top_level_args(wpar[0])
                            if (
                                len(wargs) == 3
                                and _norm_ws(wargs[0]) == "__mega_counters"
                                and wargs[1].strip().isdigit()
                                and int(wargs[1].strip()) == l_cid
                                and _cpp_wait_target_matches(wargs[2], lv, l_exp)
                            ):
                                lb_wait_ok = True
                    b_start = lbody.find("{", if_re.end())
                    lbody_stages = lbody[: if_re.start()] + lbody[b_start + len(if_blk) :]

            layer_loops_parsed.append({
                "loop_idx": lp_idx,
                "loop_id": lp.loop_id,
                "emitted_loop_present": (not _has_spurious_control_guard_before(kbody, abs_lp_start)),
                "emitted_layer_barrier_wait": lb_wait_ok,
                "emitted_layer_barrier_signal": False,
                "barrier_counter_id": l_cid,
            })
            stage_containers.append((lbody_stages, True, lv, lp))
            cursor = abs_lp_close

        seg_after = kbody[cursor:]
        if seg_after.strip():
            stage_containers.append((seg_after, False, None, None))
    else:
        stage_containers.append((kbody, False, None, None))

    layer_loop_parsed: Optional[Dict[str, Any]] = layer_loops_parsed[0] if layer_loops_parsed else None

    # 3. Pre-audit per-node fallback kernels `bean_mega_fb_<graph.name>_<nid>`
    fallback_valid_by_nid: Dict[str, bool] = {}
    for nid in topo:
        n = nmap[nid]
        fb_re = re.search(
            rf"__global__\s+void\s+__launch_bounds__\(\s*(\d+)\s*\)\s*bean_mega_fb_{re.escape(graph.name)}_{re.escape(nid)}\s*\(",
            clean,
        )
        fb_ok = False
        if fb_re is not None and int(fb_re.group(1)) == parsed_bt:
            fb_par = _extract_balanced_parens(clean, fb_re.end() - 1)
            if fb_par is not None:
                fb_blk = _extract_brace_body(clean, fb_par[1] + 1)
                if fb_blk is not None:
                    fb_in = fb_blk[1:-1]
                    cm_fb = re.search(rf"\b{re.escape(n.op_name)}_tile\s*\(", fb_in)
                    if cm_fb is not None and not _has_spurious_control_guard_before(fb_in, cm_fb.start()):
                        fb_ok = True
        fallback_valid_by_nid[nid] = fb_ok

    # 4. Parse every stage block and every tile invocation inside it!
    expected_nodes_by_sig: Dict[Tuple[str, str], List[str]] = {}
    for nid in topo:
        n = nmap[nid]
        _, km = tile_modules[n.op_name]
        lp_n = loop_by_node.get(nid)
        lv = lp_n.layer_var if lp_n is not None else None
        full_expected = _emit_tile_call_args(n, km, bmap, lv, "__tx", "__ty", "__tz", "__bean_mega_smem")
        exp_args = [_norm_ws(a) for a in _split_top_level_args(full_expected)]
        sig_key = (n.op_name, "|".join(exp_args[:-4]))
        expected_nodes_by_sig.setdefault(sig_key, []).append(nid)

    parsed_stages: List[Dict[str, Any]] = []
    matched_nids: Set[str] = set()
    exec_order = 0

    for cont_src, in_lp, lv, cur_lp in stage_containers:
        for bs, _be, blk in _extract_top_level_brace_blocks(cont_src):
            stage_guarded = _has_spurious_control_guard_before(cont_src, bs)
            blk_inner = blk[1:-1]
            m_gx = re.search(r"const\s+int\s+__gx\s*=\s*([^;]+);", blk_inner)
            m_gy = re.search(r"const\s+int\s+__gy\s*=\s*([^;]+);", blk_inner)
            m_gz = re.search(r"const\s+int\s+__gz\s*=\s*([^;]+);", blk_inner)
            m_nt = re.search(r"const\s+int\s+__ntiles\s*=\s*__gx\s*\*\s*__gy\s*\*\s*__gz\s*;", blk_inner)
            if not (m_gx and m_gy and m_gz and m_nt):
                continue
            gx_s, gy_s, gz_s = _norm_ws(m_gx.group(1)), _norm_ws(m_gy.group(1)), _norm_ws(m_gz.group(1))

            # Locate the tile dispatch loop
            if scheduling_mode in ("static", "fallback_multikernel"):
                loop_m = re.search(
                    r"for\s*\(\s*int\s+__tlin\s*=\s*\(\s*int\s*\)\s*blockIdx\.x\s*;\s*__tlin\s*<\s*__ntiles\s*;\s*__tlin\s*\+=\s*\(\s*int\s*\)\s*gridDim\.x\s*\)",
                    blk_inner,
                )
            else:
                loop_m = re.search(r"for\s*\(\s*;\s*;\s*\)", blk_inner)

            if loop_m is None:
                issues.append(f"Stage block {exec_order} missing valid tile dispatch loop for mode={scheduling_mode}")
                continue
            dispatch_guarded = stage_guarded or _has_spurious_control_guard_before(blk_inner, loop_m.start())
            loop_body_braced = _extract_brace_body(blk_inner, loop_m.end())
            if loop_body_braced is None:
                issues.append(f"Stage block {exec_order} unbalanced tile loop braces")
                continue
            pre_loop = blk_inner[: loop_m.start()]
            loop_body = loop_body_braced[1:-1]

            tile_loop_ok = (not dispatch_guarded)
            if scheduling_mode in ("dynamic_ready", "work_steal"):
                if not (
                    "atomicAdd(&__mega_work_cursors[" in loop_body
                    and "if (__tlin >= __ntiles) break;" in _norm_ws(loop_body)
                    and "__syncthreads();" in loop_body
                ):
                    tile_loop_ok = False

            norm_lb = _norm_ws(loop_body)
            coords_unpack_ok = (
                "const int __tx = __tlin % __gx;" in norm_lb
                and "const int __ty = (__tlin / __gx) % __gy;" in norm_lb
                and "const int __tz = __tlin / (__gx * __gy);" in norm_lb
            )

            # Parse ALL `bean_mega_wait_counter(__mega_counters, cid, target)` calls in `pre_loop`
            # using STRICT AST equivalence AND unguarded-call verification (P0-3 & P0-4)!
            emitted_waits: List[Tuple[int, str]] = []
            for wm in re.finditer(r"bean_mega_wait_counter\s*\(", pre_loop):
                if _has_spurious_control_guard_before(pre_loop, wm.start()):
                    issues.append(f"Stage block {exec_order} wraps bean_mega_wait_counter in spurious control guard")
                    continue
                wpar = _extract_balanced_parens(pre_loop, wm.end() - 1)
                if wpar is None:
                    continue
                wargs = _split_top_level_args(wpar[0])
                if len(wargs) != 3 or _norm_ws(wargs[0]) != "__mega_counters":
                    continue
                if not wargs[1].strip().isdigit():
                    continue
                cid = int(wargs[1].strip())
                exp_g = cid_expected_grid_expr.get(cid)
                if exp_g is None:
                    continue
                prod_lp = cid_prod_loop.get(cid)
                # Classify exact AST match against the three valid producer-context multipliers!
                if _cpp_wait_target_matches(wargs[2], "1", exp_g):
                    emitted_waits.append((cid, "one"))
                elif in_lp and lv and _cpp_wait_target_matches(wargs[2], f"({lv} + 1)", exp_g):
                    emitted_waits.append((cid, "layer_plus_one"))
                elif prod_lp is not None and _cpp_wait_target_matches(wargs[2], str(prod_lp.num_layers_dim), exp_g):
                    emitted_waits.append((cid, "prev_loop_total"))
                else:
                    issues.append(
                        f"Stage block {exec_order} wait counter {cid} has invalid target expression: {wargs[2]!r}"
                    )

            # Extract each inner `{ ... }` node execution block inside `loop_body`
            inner_blocks = _extract_top_level_brace_blocks(loop_body)
            for ibs, _ibe, iblk in inner_blocks:
                ib_guarded = dispatch_guarded or _has_spurious_control_guard_before(loop_body, ibs)
                ib_inner = iblk[1:-1]
                # Find `<op>_tile(...)` invocation
                cm = re.search(r"\b([A-Za-z_]\w*)_tile\s*\(", ib_inner)
                if cm is None:
                    continue
                op_called = cm.group(1)
                call_guarded = ib_guarded or _has_spurious_control_guard_before(ib_inner, cm.start())
                if call_guarded:
                    issues.append(f"Tile call {op_called}_tile in stage {exec_order} is enclosed in a spurious control guard")
                cpar = _extract_balanced_parens(ib_inner, cm.end() - 1)
                if cpar is None:
                    continue
                call_args = [_norm_ws(a) for a in _split_top_level_args(cpar[0])]
                if len(call_args) < 4:
                    issues.append(f"Tile call {op_called}_tile has fewer than 4 args")
                    continue
                prefix_args = call_args[:-4]
                tail4 = call_args[-4:]
                coords_ok = coords_unpack_ok and (tail4 == ["__tx", "__ty", "__tz", "__bean_mega_smem"])

                sig_key = (op_called, "|".join(prefix_args))
                cand_nids = [nid for nid in expected_nodes_by_sig.get(sig_key, []) if nid not in matched_nids]
                call_args_ok = True
                if cand_nids:
                    nid = cand_nids[0]
                else:
                    op_cands = [nid for nid in topo if nmap[nid].op_name == op_called and nid not in matched_nids]
                    if not op_cands:
                        issues.append(f"Unmatched tile invocation {op_called}_tile in stage {exec_order}")
                        continue
                    nid = op_cands[0]
                    call_args_ok = False

                matched_nids.add(nid)
                # Verify grid expressions match BOTH resolved grid AND required lowered grid!
                exp_g = resolved_grids[nid]
                req_g = req_grids[nid]
                node_tile_loop_ok = tile_loop_ok
                if gx_s != _c_grid(exp_g[0]) or gy_s != _c_grid(exp_g[1]) or gz_s != _c_grid(exp_g[2]):
                    node_tile_loop_ok = False
                    issues.append(f"Node {nid} grid mismatch in emitted CUDA: ({gx_s},{gy_s},{gz_s}) != {exp_g}")
                if _parse_cpp_expr(gx_s) is None or _parse_cpp_expr(gy_s) is None or _parse_cpp_expr(gz_s) is None:
                    node_tile_loop_ok = False
                    issues.append(f"Node {nid} malformed grid expression in emitted CUDA: ({gx_s},{gy_s},{gz_s})")

                # Verify unguarded `__syncthreads();` and unguarded `bean_mega_signal_counter` AFTER call!
                after_call = ib_inner[cpar[1] + 1 :]
                sync_m = re.search(r"__syncthreads\s*\(\s*\)\s*;", after_call)
                if sync_m is None or _has_spurious_control_guard_before(after_call, sync_m.start()):
                    node_tile_loop_ok = False
                    call_guarded = True

                emitted_signals: List[int] = []
                for sm in re.finditer(r"bean_mega_signal_counter\s*\(", after_call):
                    if _has_spurious_control_guard_before(after_call, sm.start()):
                        call_guarded = True
                        issues.append(f"Node {nid} wraps bean_mega_signal_counter in spurious control guard")
                        continue
                    spar = _extract_balanced_parens(after_call, sm.end() - 1)
                    if spar is None:
                        continue
                    sargs = _split_top_level_args(spar[0])
                    if len(sargs) == 2 and _norm_ws(sargs[0]) == "__mega_counters" and sargs[1].strip().isdigit():
                        emitted_signals.append(int(sargs[1].strip()))

                for lp_p in layer_loops_parsed:
                    if lp_p["barrier_counter_id"] in emitted_signals and cur_lp is not None and lp_p["loop_id"] == cur_lp.loop_id:
                        lp_p["emitted_layer_barrier_signal"] = True

                parsed_stages.append({
                    "exec_order": exec_order,
                    "node_id": nid,
                    "op_name": op_called,
                    "in_layer_loop": in_lp,
                    "tile_loop_covers_all_tiles": node_tile_loop_ok,
                    "coords_match_tile_lin": coords_ok,
                    "call_args_match_graph": call_args_ok,
                    "no_spurious_control_guards": (not call_guarded),
                    "fallback_kernel_valid": bool(fallback_valid_by_nid.get(nid, False)),
                    "emitted_waits": emitted_waits,
                    "emitted_signals": emitted_signals,
                })
                exec_order += 1

    if len(parsed_stages) != len(topo):
        missing = sorted(set(topo) - matched_nids)
        issues.append(f"Emitted CUDA missing stages for graph nodes: {missing}")

    return ParsedMegaCudaResult(
        ok=(len(issues) == 0),
        emitted_sha256=emitted_sha,
        kernel_found=True,
        block_threads=parsed_bt,
        has_release_fence=has_release_fence,
        has_acquire_wait=has_acquire_wait,
        parsed_stages=parsed_stages,
        layer_loop_parsed=layer_loop_parsed,
        layer_loops_parsed=layer_loops_parsed,
        issues=tuple(issues),
    )


def _compute_sym_ranks_and_hb(
    num_stages: int,
    sym_edges: Sequence[Dict[str, Any]],
    parsed_stages: Sequence[Dict[str, Any]],
    node_idx_by_id: Dict[str, int],
) -> Tuple[List[int], List[Tuple[int, int]], bool]:
    """Compute stage-level topological rank witness over `(edges ∪ parsed_exec_order)` & transitive HB pairs."""
    adj_all: List[Set[int]] = [set() for _ in range(num_stages)]
    adj_dep: List[Set[int]] = [set() for _ in range(num_stages)]
    indeg: List[int] = [0] * num_stages

    def _add(u: int, v: int, is_dep: bool) -> None:
        if 0 <= u < num_stages and 0 <= v < num_stages:
            if is_dep:
                adj_dep[u].add(v)
            if v not in adj_all[u]:
                adj_all[u].add(v)
                indeg[v] += 1

    for e in sym_edges:
        _add(int(e["prod_node"]), int(e["cons_node"]), True)

    ordered_ps = sorted(parsed_stages, key=lambda p: int(p["exec_order"]))
    for i in range(len(ordered_ps) - 1):
        u = node_idx_by_id.get(ordered_ps[i]["node_id"], -1)
        v = node_idx_by_id.get(ordered_ps[i + 1]["node_id"], -1)
        if u >= 0 and v >= 0 and u != v:
            _add(u, v, False)

    q = [i for i in range(num_stages) if indeg[i] == 0]
    topo: List[int] = []
    while q:
        u = q.pop(0)
        topo.append(u)
        for v in sorted(adj_all[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != num_stages:
        return [0] * num_stages, [], False

    ranks = [0] * num_stages
    for r, nid in enumerate(topo):
        ranks[nid] = r

    # Transitive closure ONLY over genuine dependency edges `adj_dep`!
    reach: List[Set[int]] = [set() for _ in range(num_stages)]
    for u in reversed(topo):
        ru = reach[u]
        for v in adj_dep[u]:
            ru.add(v)
            ru.update(reach[v])

    hb_pairs: List[Tuple[int, int]] = []
    for u in range(num_stages):
        for v in sorted(reach[u]):
            hb_pairs.append((u, v))
    return ranks, hb_pairs, True


def build_symbolic_mega_lean_cert(
    *,
    graph_fingerprint: str,
    emitted_sha256: str,
    scheduling_mode: str,
    envelope: Dict[str, Any],
    tile_certs: Sequence[Dict[str, Any]],
    sym_stages: Sequence[Dict[str, Any]],
    sym_edges: Sequence[Dict[str, Any]],
    sym_counters: Sequence[Dict[str, Any]],
    sym_footprints: Sequence[Dict[str, Any]],
    parsed_stages: Sequence[Dict[str, Any]],
    emitted_has_release_fence: bool,
    emitted_has_acquire_wait: bool,
    sym_layer_spec: Optional[Dict[str, Any]] = None,
    layer_loop_parsed: Optional[Dict[str, Any]] = None,
    sym_layer_loops: Optional[Sequence[Dict[str, Any]]] = None,
    layer_loops_parsed: Optional[Sequence[Dict[str, Any]]] = None,
    required_buf_param_counts: Optional[Dict[int, int]] = None,
    structural_only: bool = False,
) -> str:
    """Serialize a compact O(|V| + |E|) `SymbolicMegaCert` into Lean 4 syntax."""
    mode_map = {
        "static": ".static",
        "dynamic_ready": ".dynamicReady",
        "work_steal": ".workSteal",
        "fallback_multikernel": ".fallbackMultiKernel",
    }
    if scheduling_mode not in mode_map:
        raise ValueError(f"Unsupported scheduling_mode: {scheduling_mode!r}")

    wmult_map = {
        "one": ".one",
        "layer_plus_one": ".layerPlusOne",
        "prev_loop_total": ".prevLoopTotal",
    }

    # Normalize layer loops list (supporting both legacy single `sym_layer_spec` and multi-loop `sym_layer_loops`)
    if sym_layer_loops is not None:
        loops_list = list(sym_layer_loops)
    elif sym_layer_spec is not None:
        loops_list = list(sym_layer_spec["loops"]) if "loops" in sym_layer_spec else [sym_layer_spec]
    else:
        loops_list = []

    if layer_loops_parsed is not None:
        parsed_loops_by_id = {str(p.get("loop_id", i)): p for i, p in enumerate(layer_loops_parsed)}
    elif layer_loop_parsed is not None and loops_list:
        parsed_loops_by_id = {str(loops_list[0].get("loop_id", 0)): layer_loop_parsed}
    else:
        parsed_loops_by_id = {}

    loop_idx_by_id = {str(lp.get("loop_id", i)): i for i, lp in enumerate(loops_list)}

    node_idx_by_id = {str(s["node_id"]): int(s["node_idx"]) for s in sym_stages}
    ranks, hb_pairs, _ = _compute_sym_ranks_and_hb(
        len(sym_stages), sym_edges, parsed_stages, node_idx_by_id
    )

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

    def _fmt_stage(s: Dict[str, Any]) -> str:
        nidx = int(s["node_idx"])
        req_cnt = (
            int(required_buf_param_counts[nidx])
            if (required_buf_param_counts and nidx in required_buf_param_counts)
            else max(1, int(s.get("required_buf_param_count", 1)))
        )
        gx, gy, gz = int(s["grid_x"]), int(s["grid_y"]), int(s["grid_z"])
        rgx = int(s.get("required_grid_x", gx))
        rgy = int(s.get("required_grid_y", gy))
        rgz = int(s.get("required_grid_z", gz))
        g_ok = bool(s.get("grid_matches_lowered", gx == rgx and gy == rgy and gz == rgz))
        lp_id = s.get("loop_id")
        if lp_id is not None and str(lp_id) in loop_idx_by_id:
            lp_opt = f"some {loop_idx_by_id[str(lp_id)]}"
        elif bool(s.get("layer_scoped", False)) and loops_list:
            lp_opt = "some 0"
        else:
            lp_opt = "none"
        return (
            "{ "
            f"nodeIdx := {nidx}, "
            f"nodeId := {_lean_str(str(s['node_id']))}, "
            f"opName := {_lean_str(str(s['op_name']))}, "
            f"gridX := {gx}, "
            f"gridY := {gy}, "
            f"gridZ := {gz}, "
            f"requiredGridX := {rgx}, "
            f"requiredGridY := {rgy}, "
            f"requiredGridZ := {rgz}, "
            f"gridMatchesLowered := {_lean_bool(g_ok)}, "
            f"requiredBufParamCount := {req_cnt}, "
            f"intraNodeWritesDisjoint := {_lean_bool(bool(s['intra_node_writes_disjoint']))}, "
            f"inLayerLoop := {_lean_bool(bool(s['layer_scoped']))}, "
            f"loopIdx := {lp_opt}"
            " }"
        )

    def _fmt_edge(e: Dict[str, Any]) -> str:
        wmk = wmult_map.get(str(e.get("wait_mult_kind", "one")), ".one")
        return (
            "{ "
            f"prodNode := {int(e['prod_node'])}, "
            f"consNode := {int(e['cons_node'])}, "
            f"isTileLocal := {_lean_bool(bool(e['is_tile_local']))}, "
            f"tileLocalLocalityProven := {_lean_bool(bool(e.get('tile_local_locality_proven', True)))}, "
            f"physBufId := {int(e['phys_buf_id'])}, "
            f"version := {int(e['version'])}, "
            f"counterId := {int(e['counter_id'])}, "
            f"waitMultKind := {wmk}"
            " }"
        )

    def _fmt_ctr(c: Dict[str, Any]) -> str:
        return (
            "{ "
            f"counterId := {int(c['counter_id'])}, "
            f"prodNode := {int(c['prod_node'])}, "
            f"expectedTilesPerLayer := {int(c['expected_tiles_per_layer'])}, "
            f"usesLayerEpochMult := {_lean_bool(bool(c['uses_layer_epoch_mult']))}, "
            f"isLayerBarrier := {_lean_bool(bool(c.get('is_layer_barrier', False)))}, "
            f"hasReleaseFence := {_lean_bool(bool(c['has_release_fence']))}, "
            f"hasAcquireWait := {_lean_bool(bool(c['has_acquire_wait']))}"
            " }"
        )

    def _fmt_fp(fp: Dict[str, Any]) -> str:
        return (
            "{ "
            f"nodeIdx := {int(fp['node_idx'])}, "
            f"paramName := {_lean_str(str(fp['param_name']))}, "
            f"physBufId := {int(fp['phys_buf_id'])}, "
            f"isWrite := {_lean_bool(bool(fp['is_write']))}, "
            f"isAtomic := {_lean_bool(bool(fp['is_atomic']))}, "
            f"byteStart := {int(fp['byte_start'])}, "
            f"byteEnd := {int(fp['byte_end'])}, "
            f"isConservativeOverapprox := {_lean_bool(bool(fp['is_conservative_overapprox']))}, "
            f"intraNodeTileDisjoint := {_lean_bool(bool(fp['intra_node_tile_disjoint']))}"
            " }"
        )

    def _fmt_wait_entry(w: Tuple[Any, Any]) -> str:
        cid, wk = w
        if isinstance(wk, bool):
            wk_s = ".layerPlusOne" if wk else ".one"
        else:
            wk_s = wmult_map.get(str(wk), ".one")
        return f"({int(cid)}, {wk_s})"

    def _fmt_ps(ps: Dict[str, Any]) -> str:
        waits_s = ", ".join(_fmt_wait_entry(w) for w in ps["emitted_waits"])
        sigs_s = ", ".join(str(int(cid)) for cid in ps["emitted_signals"])
        return (
            "{ "
            f"execOrder := {int(ps['exec_order'])}, "
            f"nodeId := {_lean_str(str(ps['node_id']))}, "
            f"opName := {_lean_str(str(ps['op_name']))}, "
            f"inLayerLoop := {_lean_bool(bool(ps['in_layer_loop']))}, "
            f"tileLoopCoversAllTiles := {_lean_bool(bool(ps['tile_loop_covers_all_tiles']))}, "
            f"coordsMatchTileLin := {_lean_bool(bool(ps['coords_match_tile_lin']))}, "
            f"callArgsMatchGraph := {_lean_bool(bool(ps['call_args_match_graph']))}, "
            f"noSpuriousControlGuards := {_lean_bool(bool(ps.get('no_spurious_control_guards', True)))}, "
            f"fallbackKernelValid := {_lean_bool(bool(ps.get('fallback_kernel_valid', True)))}, "
            f"emittedWaits := [{waits_s}], "
            f"emittedSignals := [{sigs_s}]"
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
        f"actualSmemBytes := {int(envelope.get('actual_smem_bytes', 0))}, "
        f"ptxasInspected := {_lean_bool(bool(envelope.get('ptxas_inspected', True)))}"
        " }"
    )

    def _fmt_loop(li: int, lp: Dict[str, Any]) -> str:
        lid = str(lp.get("loop_id", li))
        lp_p = parsed_loops_by_id.get(lid, {})
        bidxs = ", ".join(str(int(i)) for i in lp["body_node_indices"])
        return (
            "{ "
            f"loopIdx := {li}, "
            f"numLayers := {int(lp['num_layers'])}, "
            f"bodyNodeIndices := [{bidxs}], "
            f"firstNodeIdx := {int(lp['first_node_idx'])}, "
            f"lastNodeIdx := {int(lp['last_node_idx'])}, "
            f"barrierCounterId := {int(lp['barrier_counter_id'])}, "
            f"barrierExpectedTiles := {int(lp['barrier_expected_tiles'])}, "
            f"emittedLoopPresent := {_lean_bool(bool(lp_p.get('emitted_loop_present', False)))}, "
            f"emittedLayerBarrierWait := {_lean_bool(bool(lp_p.get('emitted_layer_barrier_wait', False)))}, "
            f"emittedLayerBarrierSignal := {_lean_bool(bool(lp_p.get('emitted_layer_barrier_signal', False)))}"
            " }"
        )

    loops_s = "[" + ", ".join(_fmt_loop(i, lp) for i, lp in enumerate(loops_list)) + "]"

    lines = [
        "import Bean.Verified.MegaSound",
        "open Bean.Verified.MegaSound",
        "set_option maxRecDepth 500000",
        "set_option maxHeartbeats 2000000",
        "",
        "def symCert : SymbolicMegaCert := {",
        f"  graphFingerprint := {_lean_str(graph_fingerprint)},",
        f"  emittedSha256 := {_lean_str(emitted_sha256)},",
        f"  schedulingMode := {mode_map[scheduling_mode]},",
        f"  envelope := {env_s},",
        "  tileCerts := [" + ", ".join(_fmt_tile(tc) for tc in tile_certs) + "],",
        "  stages := [" + ", ".join(_fmt_stage(s) for s in sym_stages) + "],",
        "  edges := [" + ", ".join(_fmt_edge(e) for e in sym_edges) + "],",
        "  counters := [" + ", ".join(_fmt_ctr(c) for c in sym_counters) + "],",
        "  footprints := [" + ", ".join(_fmt_fp(fp) for fp in sym_footprints) + "],",
        "  parsedStages := [" + ", ".join(_fmt_ps(ps) for ps in parsed_stages) + "],",
        f"  emittedHasReleaseFence := {_lean_bool(emitted_has_release_fence)},",
        f"  emittedHasAcquireWait := {_lean_bool(emitted_has_acquire_wait)},",
        "  stageRanks := [" + ", ".join(str(r) for r in ranks) + "],",
        "  stageHBPairs := [" + ", ".join(f"({u}, {v})" for u, v in hb_pairs) + "],",
        f"  layerLoops := {loops_s}",
        "}",
        "",
    ]
    if structural_only:
        lines.extend([
            "theorem sym_mega_cert_ok : validateSymbolicMegaStructural symCert = true := by decide",
            "set_option linter.defProp false in",
            "def mega_cert_sound := sym_mega_cert_ok",
            "#print axioms mega_cert_sound",
            "",
        ])
    else:
        lines.extend([
            "theorem sym_mega_cert_ok : validateSymbolicMegaEndToEnd symCert = true := by decide",
            "set_option linter.defProp false in",
            "def mega_cert_sound := validateSymbolicMegaEndToEnd_sound symCert sym_mega_cert_ok",
            "#print axioms mega_cert_sound",
            "",
        ])
    return "\n".join(lines)


@dataclass
class MegaEndToEndVerifyResult:
    """Authoritative result of independent end-to-end executable megakernel verification."""

    passed: bool
    lean_verified: bool
    axioms_clean: bool
    axioms: Tuple[str, ...]
    emitted_sha256: str
    graph_fingerprint: str
    cert_sha256: str
    elapsed_ms: float
    strict_complete: bool = False
    verification_scope: str = "failed"
    per_tile_strict_v1: Dict[str, bool] = field(default_factory=dict)
    ptxas_report: Optional[Dict[str, Any]] = None
    parsed_stage_count: int = 0
    sym_stage_count: int = 0
    sym_edge_count: int = 0
    sym_footprint_count: int = 0
    errors: List[str] = field(default_factory=list)
    lean_stdout: str = ""
    lean_stderr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "strict_complete": self.strict_complete,
            "verification_scope": self.verification_scope,
            "lean_verified": self.lean_verified,
            "axioms_clean": self.axioms_clean,
            "axioms": list(self.axioms),
            "emitted_sha256": self.emitted_sha256,
            "graph_fingerprint": self.graph_fingerprint,
            "cert_sha256": self.cert_sha256,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "per_tile_strict_v1": dict(self.per_tile_strict_v1),
            "ptxas_report": self.ptxas_report,
            "parsed_stage_count": self.parsed_stage_count,
            "sym_stage_count": self.sym_stage_count,
            "sym_edge_count": self.sym_edge_count,
            "sym_footprint_count": self.sym_footprint_count,
            "errors": list(self.errors),
        }


def verify_mega_end_to_end_strict(
    graph: MegaGraph,
    cu_src: str,
    dims: Dict[str, int],
    envelope: Any,
    *,
    scheduling_mode: str = "static",
    num_ctas: int = 8,
    arch: str = "sm_86",
    max_resident_ctas: Optional[int] = None,
    run_ptxas: bool = True,
    verify_tiles_strict_v1: bool = True,
    allow_partial: bool = False,
    timeout_s: float = 90.0,
) -> MegaEndToEndVerifyResult:
    """Authoritative, fail-closed end-to-end verifier binding `MegaGraph` directly to ACTUAL `cu_src`.

    NEVER trusts caller-supplied verification booleans, tile hashes, task lists,
    dependency lists, access lists, or resource metrics:
      1. Independently lowers `graph` under `envelope`, checks execution-grid completeness (P0-1),
         universal intra-node write disjointness (Addendum A/B/C), and universal `tile_local` locality (P0-2).
      2. Independently extracts EVERY `<op>_tile` body directly from `cu_src` and verifies THAT
         EXACT EXTRACTED BODY with Lean `verify_ml_strict` (NEVER forging `strictV1Passed = true`
         when `verify_tiles_strict_v1=False`!).
      3. Independently parses the persistent `__global__` body in `cu_src` using structured AST
         and control-flow guard checks (P0-3) and producer-context cross-loop epoch rules (P0-4).
      4. Independently compiles `cu_src` with `nvcc --ptxas-options=-v` to measure actual
         registers, spills, and static SMEM (NEVER forging `ptxasInspected = true` when skipped!).
      5. Generates and runs Lean 4 `Bean.Verified.MegaSound.validateSymbolicMegaEndToEnd`
         (fail-closed unless `allow_partial=True` explicitly requests non-certifying structural check,
         in which case `strict_complete` is ALWAYS `False` and `verification_scope` starts with `"partial_"`!).
    """
    from concurrent.futures import ThreadPoolExecutor
    from bean_mega_emit import _build_symbolic_stage_tables, _lower_unique_ops, _resolve_node_grid_exprs
    from bean_verify_strict import verify_ml_strict

    t0 = time.perf_counter()
    graph_fp = graph.canonical_fingerprint()
    emitted_sha = _sha256_str(cu_src)
    errors: List[str] = []

    try:
        topo = graph.validate()
        tile_modules, _expected_tile_srcs, tile_contracts, tile_kir_fps = _lower_unique_ops(
            graph, envelope, arch=arch
        )
        resolved_grids = _resolve_node_grid_exprs(graph, tile_modules)
        (
            sym_stages,
            sym_edges,
            sym_counters,
            sym_footprints,
            sym_layer_spec,
            _total_tasks,
            _est_cart,
        ) = _build_symbolic_stage_tables(graph, dims, tile_modules, resolved_grids)
    except Exception as exc:
        return MegaEndToEndVerifyResult(
            passed=False,
            strict_complete=False,
            verification_scope="failed",
            lean_verified=False,
            axioms_clean=False,
            axioms=(),
            emitted_sha256=emitted_sha,
            graph_fingerprint=graph_fp,
            cert_sha256="",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            errors=[f"Graph lowering/footprint extraction failed: {exc}"],
        )

    sym_layer_loops: List[Dict[str, Any]] = []
    if sym_layer_spec is not None:
        sym_layer_loops = list(sym_layer_spec["loops"]) if "loops" in sym_layer_spec else [sym_layer_spec]

    # Check P0-1 execution-grid completeness & P0-2 universal tile_local locality directly on symbolic tables
    for st in sym_stages:
        if not st.get("grid_matches_lowered", False):
            errors.append(
                f"Execution-grid completeness violation on node {st['node_id']!r}: "
                f"({st['grid_x']},{st['grid_y']},{st['grid_z']}) != required "
                f"({st['required_grid_x']},{st['required_grid_y']},{st['required_grid_z']})"
            )
        if not st.get("intra_node_writes_disjoint", False):
            errors.append(
                f"Node {st['node_id']!r} footprint safety failed ({st.get('footprint_proof_status')}): "
                f"{'; '.join(st.get('intra_node_disjoint_issues', ()))}"
            )
    for se in sym_edges:
        if se["is_tile_local"] and not se.get("tile_local_locality_proven", False):
            errors.append(
                f"tile_local edge {se['edge_id']!r} failed universal locality proof "
                f"({se.get('tile_local_proof_status')}): {'; '.join(se.get('tile_local_issues', ()))}"
            )

    # 1. Parse ACTUAL emitted CUDA persistent megakernel
    parsed = parse_emitted_mega_cuda(
        cu_src,
        graph,
        tile_modules,
        resolved_grids,
        scheduling_mode=scheduling_mode,
        expected_block_threads=int(envelope.block_threads),
    )
    errors.extend(parsed.issues)

    # 2. Extract ACTUAL `<op>_tile` bodies from `cu_src` and run `verify_ml_strict` directly on them!
    unique_ops = graph.unique_op_nodes()
    extracted_tiles: Dict[str, Tuple[Optional[str], Optional[str], List[str]]] = {}
    for op_name in sorted(unique_ops.keys()):
        _, km = tile_modules[op_name]
        recon_cu, body_sha, t_issues = reconstruct_standalone_from_extracted_tile(cu_src, op_name, km)
        extracted_tiles[op_name] = (recon_cu, body_sha, t_issues)
        errors.extend(t_issues)

    per_tile_strict: Dict[str, bool] = {}
    if verify_tiles_strict_v1:
        def _run_tile_strict(op_name: str) -> Tuple[str, bool, str]:
            prog, km = tile_modules[op_name]
            recon_cu, _bsha, t_iss = extracted_tiles[op_name]
            if recon_cu is None or t_iss:
                return op_name, False, "; ".join(t_iss) or "Tile extraction failed"
            res = verify_ml_strict(prog, km, recon_cu, kernel_name=op_name)
            return op_name, bool(res.ok), str(res.error or "")

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(unique_ops)))) as pool:
            for op_name, ok, err in pool.map(_run_tile_strict, sorted(unique_ops.keys())):
                per_tile_strict[op_name] = ok
                if not ok:
                    errors.append(f"Tile {op_name} extracted from emitted CUDA failed strict_v1: {err[:240]}")
    else:
        # NEVER fabricate `strictV1Passed = True` when per-tile verification was skipped (P0-3)!
        for op_name in sorted(unique_ops.keys()):
            per_tile_strict[op_name] = False
        if not allow_partial:
            errors.append(
                "Per-tile strict_v1 verification was skipped (verify_tiles_strict_v1=False); "
                "strict end-to-end verification fails closed"
            )

    # 3. Independently inspect post-compile PTXAS resources on ACTUAL `cu_src`
    kname = f"bean_mega_{graph.name}_kernel"
    ptx_dict: Optional[Dict[str, Any]] = None
    actual_regs = 0
    actual_spill = 0
    required_smem = max((int(c["smem_bytes"]) for c in tile_contracts.values()), default=0)
    required_smem = ((required_smem + 127) // 128) * 128
    actual_smem = required_smem
    ptxas_inspected = False
    if run_ptxas:
        ptx = inspect_cuda_ptxas_resources(cu_src, kname, arch=arch, timeout_s=timeout_s)
        ptx_dict = ptx.to_dict()
        if not ptx.compiled:
            errors.append(f"nvcc ptxas compilation failed on emitted CUDA: {ptx.error[:300]}")
            actual_regs = int(envelope.max_regs) + 1  # fail closed in Lean too!
            actual_spill = 1
            ptxas_inspected = False
        else:
            actual_regs = int(ptx.registers)
            actual_spill = int(ptx.total_spill_bytes)
            actual_smem = max(required_smem, int(ptx.smem_static_bytes))
            ptxas_inspected = True
    else:
        if not allow_partial:
            errors.append(
                "PTXAS resource inspection was skipped (run_ptxas=False); "
                "strict end-to-end verification fails closed"
            )

    # 4. Build independently derived TileCertRecords bound to extracted body SHA-256 & genuine strict_v1 results
    tile_certs: List[Dict[str, Any]] = []
    for op_name in sorted(unique_ops.keys()):
        node = unique_ops[op_name]
        c = tile_contracts[op_name]
        _recon, body_sha, t_iss = extracted_tiles[op_name]
        spec_text = node.bean_source or (Path(node.bean_path).read_text(encoding="utf-8") if node.bean_path else "")
        tile_certs.append({
            "op_name": op_name,
            "spec_hash": _sha256_str(spec_text),
            "kir_fingerprint": tile_kir_fps[op_name],
            "target_sha256": body_sha or "",
            "block_threads": int(c["block_threads"]),
            "smem_bytes": int(c["smem_bytes"]),
            "smem_align": int(c["smem_align"]),
            "uses_async": bool(c["uses_async"]),
            "async_drained_before_exit": bool(c["async_drained_before_exit"]) and not any("cp.async" in x for x in t_iss),
            "early_returns_eliminated": bool(c["early_returns_eliminated"]) and not any("early return" in x for x in t_iss),
            "uniform_collectives": bool(c["uniform_collectives"]),
            "strict_v1_passed": bool(per_tile_strict.get(op_name, False)),
        })

    nmap = graph.node_map()
    req_param_counts: Dict[int, int] = {}
    for idx, nid in enumerate(topo):
        n = nmap[nid]
        req_param_counts[idx] = max(1, len(n.input_bindings) + len(n.output_bindings))

    if max_resident_ctas is not None:
        eff_max_res = int(max_resident_ctas)
    else:
        sm_cnt = int(getattr(envelope, "sm_count", 0) or 82)
        eff_max_res = max(int(num_ctas), sm_cnt)

    env_dict = {
        "block_threads": int(envelope.block_threads),
        "max_regs": int(envelope.max_regs),
        "max_smem_bytes": int(envelope.max_smem_bytes),
        "num_ctas": int(num_ctas),
        "max_resident_ctas": eff_max_res,
        "zero_spill": bool(getattr(envelope, "zero_spill", True)),
        "actual_regs": actual_regs,
        "actual_spill_bytes": actual_spill,
        "actual_smem_bytes": actual_smem,
        "ptxas_inspected": ptxas_inspected,
    }

    is_partial_mode = allow_partial and ((not verify_tiles_strict_v1) or (not ptxas_inspected))

    # 5. Build and run Lean 4 `Bean.Verified.MegaSound` proof
    lean_src = build_symbolic_mega_lean_cert(
        graph_fingerprint=graph_fp,
        emitted_sha256=emitted_sha,
        scheduling_mode=scheduling_mode,
        envelope=env_dict,
        tile_certs=tile_certs,
        sym_stages=sym_stages,
        sym_edges=sym_edges,
        sym_counters=sym_counters,
        sym_footprints=sym_footprints,
        parsed_stages=parsed.parsed_stages,
        emitted_has_release_fence=parsed.has_release_fence,
        emitted_has_acquire_wait=parsed.has_acquire_wait,
        sym_layer_loops=sym_layer_loops,
        layer_loops_parsed=parsed.layer_loops_parsed,
        required_buf_param_counts=req_param_counts,
        structural_only=is_partial_mode,
    )
    lean_res = verify_mega_lean_cert(
        lean_src,
        graph_fingerprint=graph_fp,
        emitted_sha256=emitted_sha,
        timeout_s=timeout_s,
    )
    if not lean_res.passed:
        errors.extend(lean_res.errors)

    elapsed = (time.perf_counter() - t0) * 1000.0
    all_tiles_ok = bool(per_tile_strict) and all(per_tile_strict.values())
    if is_partial_mode:
        passed = (
            lean_res.passed
            and lean_res.lean_verified
            and lean_res.axioms_clean
            and parsed.ok
            and (all_tiles_ok if verify_tiles_strict_v1 else True)
            and len(errors) == 0
        )
        strict_complete = False
        if not passed:
            scope = "failed"
        elif (not verify_tiles_strict_v1) and (not ptxas_inspected):
            scope = "partial_no_tiles_no_ptxas"
        elif not verify_tiles_strict_v1:
            scope = "partial_no_tiles"
        else:
            scope = "partial_no_ptxas"
    else:
        passed = (
            lean_res.passed
            and lean_res.lean_verified
            and lean_res.axioms_clean
            and parsed.ok
            and all_tiles_ok
            and ptxas_inspected
            and len(errors) == 0
        )
        strict_complete = passed
        scope = "full_strict" if passed else "failed"

    return MegaEndToEndVerifyResult(
        passed=passed,
        strict_complete=strict_complete,
        verification_scope=scope,
        lean_verified=lean_res.lean_verified,
        axioms_clean=lean_res.axioms_clean,
        axioms=lean_res.axioms,
        emitted_sha256=emitted_sha,
        graph_fingerprint=graph_fp,
        cert_sha256=lean_res.cert_sha256,
        elapsed_ms=elapsed,
        per_tile_strict_v1=per_tile_strict,
        ptxas_report=ptx_dict,
        parsed_stage_count=len(parsed.parsed_stages),
        sym_stage_count=len(sym_stages),
        sym_edge_count=len(sym_edges),
        sym_footprint_count=len(sym_footprints),
        errors=errors,
        lean_stdout=lean_res.lean_stdout,
        lean_stderr=lean_res.lean_stderr,
    )
